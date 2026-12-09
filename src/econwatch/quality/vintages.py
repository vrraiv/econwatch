"""Backfill verified ALFRED point-in-time historical vintages for exact-parity Eurozone Eurostat GDP series."""

from __future__ import annotations

import calendar
import uuid
from datetime import date, timedelta
from typing import Any

import httpx
import numpy as np

from econwatch.config import Settings, get_settings
from econwatch.db.connection import connect_warehouse

# Exact-parity Eurostat CLV10_MEUR (chained 2010 EUR millions) series mirrored in ALFRED (`scale = 0.001` -> EUR Bn)
EUROSTAT_ALFRED_GDP_MIRRORS: dict[str, str] = {
    "DEU": "CLVMNACSCAB1GQDE",
    "FRA": "CLVMNACSCAB1GQFR",
    "ITA": "CLVMNACSCAB1GQIT",
    "ESP": "CLVMNACSCAB1GQES",
    "NLD": "CLVMNACSCAB1GQNL",
    "BEL": "CLVMNACSCAB1GQBE",
    "AUT": "CLVMNACSCAB1GQAT",
    "FIN": "CLVMNACSCAB1GQFI",
    "PRT": "CLVMNACSCAB1GQPT",
}


def _quarter_end_from_iso(obs_start: str) -> tuple[date, str]:
    yr, mo, _ = map(int, obs_start.split("-"))
    q = (mo - 1) // 3 + 1
    end_mo = q * 3
    return date(yr, end_mo, calendar.monthrange(yr, end_mo)[1]), f"{yr}-Q{q}"


def backfill_eurostat_alfred_vintages(
    settings: Settings | None = None,
    *,
    obs_start: date = date(2024, 1, 1),
    realtime_start: date = date(2025, 1, 1),
) -> list[dict[str, Any]]:
    """Seed historical ALFRED vintages strictly prior to each Eurozone series' earliest live Eurostat vintage.

    Guardrails:
    - Only runs on active `EUROSTAT_DIRECT` `GDP_REAL` series in `EUROSTAT_ALFRED_GDP_MIRRORS`.
    - Verifies strict unit/base-year parity (`0.995 <= median_ratio <= 1.005`) before inserting.
    - Never overwrites authoritative `EUROSTAT_DIRECT` latest values; strictly inserts older vintages (`< live_vdt`).
    - Fully idempotent via primary-key `INSERT OR IGNORE`.
    """
    cfg = settings or get_settings()
    api_key = (cfg.fred_api_key or "").strip()
    if not api_key:
        return []

    results: list[dict[str, Any]] = []
    run_id = f"alfred-vintage-backfill-{uuid.uuid4().hex[:8]}"

    with connect_warehouse(cfg, read_only=False) as conn, httpx.Client(timeout=20.0) as client:
        for iso, alfred_sid in EUROSTAT_ALFRED_GDP_MIRRORS.items():
            cid = f"{iso}.GDP_REAL"
            meta = conn.execute(
                """
                SELECT r.series_uid, r.provider
                FROM v_selected_series s
                JOIN series_registry r ON s.series_uid = r.series_uid
                WHERE r.canonical_id = ?
                """,
                [cid],
            ).fetchone()
            if not meta or meta[1] != "EUROSTAT_DIRECT":
                continue
            series_uid = str(meta[0])

            existing_rows = conn.execute(
                """
                SELECT obs_date, period_label, vintage_date, value_raw, value_canonical
                FROM observations
                WHERE series_uid = ?
                  AND quality_status != 'QUARANTINED'
                  AND obs_date >= ?
                ORDER BY obs_date ASC, vintage_date ASC
                """,
                [series_uid, obs_start],
            ).fetchall()
            if not existing_rows:
                continue

            real_vints = sorted({r[2] for r in existing_rows if r[2] >= date(2000, 1, 1)})
            if not real_vints:
                continue
            live_vdt = real_vints[0]
            cutoff_rt_end = live_vdt - timedelta(days=1)
            if cutoff_rt_end < realtime_start:
                continue

            # Latest Eurostat value per obs_date for parity check
            euro_latest: dict[date, tuple[str, float, float]] = {}
            for odt, plbl, _vdt, v_raw, v_can in existing_rows:
                euro_latest[odt] = (plbl, float(v_raw), float(v_can))

            resp = client.get(
                "https://api.stlouisfed.org/fred/series/observations",
                params={
                    "series_id": alfred_sid,
                    "api_key": api_key,
                    "file_type": "json",
                    "observation_start": obs_start.isoformat(),
                    "realtime_start": realtime_start.isoformat(),
                    "realtime_end": cutoff_rt_end.isoformat(),
                },
            )
            if resp.status_code != 200:
                results.append({"canonicalId": cid, "status": f"HTTP_{resp.status_code}", "inserted": 0})
                continue

            raw_obs = resp.json().get("observations", [])
            alfred_rows: list[tuple[date, str, date, float, float]] = []
            alfred_latest_by_odt: dict[date, float] = {}
            for o in raw_obs:
                val_s = o.get("value")
                if not val_s or val_s == ".":
                    continue
                try:
                    val_mn = float(val_s)
                except ValueError:
                    continue
                odt, plbl = _quarter_end_from_iso(o["date"])
                vdt = date.fromisoformat(o["realtime_start"])
                if vdt >= live_vdt:
                    continue
                val_bn = round(val_mn * 0.001, 6)
                alfred_rows.append((odt, plbl, vdt, val_mn, val_bn))
                alfred_latest_by_odt[odt] = val_bn

            # Strict unit/base-year parity gate across overlapping quarters
            ratios = [
                alfred_latest_by_odt[odt] / euro_latest[odt][2]
                for odt in sorted(set(alfred_latest_by_odt).intersection(euro_latest))
                if abs(euro_latest[odt][2]) > 1e-9
            ]
            if len(ratios) < 4:
                results.append({"canonicalId": cid, "status": "INSUFFICIENT_OVERLAP", "inserted": 0})
                continue
            med_ratio = float(np.median(ratios))
            if not (0.995 <= med_ratio <= 1.005):
                results.append(
                    {
                        "canonicalId": cid,
                        "status": f"PARITY_SKIP_{med_ratio:.5f}",
                        "inserted": 0,
                    }
                )
                continue

            conn.execute("BEGIN TRANSACTION;")
            try:
                # Promote 1900-01-01 baseline rows (>= obs_start) to `live_vdt` so authoritative
                # Eurostat values stay strictly newer than historical ALFRED vintages (< live_vdt).
                for odt, (plbl, v_raw, v_can) in euro_latest.items():
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO observations (
                            series_uid, canonical_id, obs_date, period_label, vintage_date,
                            value_raw, value_canonical, is_latest_vintage, is_provisional,
                            quality_status, run_id, ingested_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, TRUE, FALSE, 'OK', ?, CURRENT_TIMESTAMP)
                        """,
                        [series_uid, cid, odt, plbl, live_vdt, v_raw, v_can, run_id],
                    )
                conn.execute(
                    """
                    DELETE FROM observations
                    WHERE series_uid = ? AND obs_date >= ? AND vintage_date = DATE '1900-01-01'
                    """,
                    [series_uid, obs_start],
                )

                # Insert historical ALFRED vintages (< live_vdt)
                if alfred_rows:
                    conn.executemany(
                        """
                        INSERT OR IGNORE INTO observations (
                            series_uid, canonical_id, obs_date, period_label, vintage_date,
                            value_raw, value_canonical, is_latest_vintage, is_provisional,
                            quality_status, run_id, ingested_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, FALSE, FALSE, 'OK', ?, CURRENT_TIMESTAMP)
                        """,
                        [
                            [series_uid, cid, odt, plbl, vdt, v_raw, v_can, run_id]
                            for odt, plbl, vdt, v_raw, v_can in alfred_rows
                        ],
                    )

                # Recompute `is_latest_vintage` cleanly for this series
                conn.execute(
                    """
                    UPDATE observations AS o
                    SET is_latest_vintage = (o.vintage_date = best.chosen_vintage)
                    FROM (
                        SELECT
                            series_uid,
                            obs_date,
                            COALESCE(
                                MAX(vintage_date) FILTER (WHERE quality_status != 'QUARANTINED'),
                                MAX(vintage_date)
                            ) AS chosen_vintage
                        FROM observations
                        WHERE series_uid = ?
                        GROUP BY series_uid, obs_date
                    ) AS best
                    WHERE o.series_uid = best.series_uid
                      AND o.obs_date = best.obs_date
                    """,
                    [series_uid],
                )
                conn.execute("COMMIT;")
                results.append(
                    {
                        "canonicalId": cid,
                        "status": "OK",
                        "alfredSeries": alfred_sid,
                        "parityRatio": round(med_ratio, 5),
                        "liveVintage": live_vdt.isoformat(),
                        "alfredRows": len(alfred_rows),
                    }
                )
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    return results
