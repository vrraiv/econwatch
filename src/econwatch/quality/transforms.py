"""Vectorized macro transformations, Z-scores, percentiles, and release-event derivation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import duckdb
import numpy as np

_YOY_LAG: dict[str, int] = {"Q": 4, "M": 12, "W": 52, "D": 252, "A": 1}
_WINDOW_5Y: dict[str, int] = {"Q": 20, "M": 60, "W": 260, "D": 1260, "A": 5}
_WINDOW_10Y: dict[str, int] = {"Q": 40, "M": 120, "W": 520, "D": 2520, "A": 10}
_STEP_DAYS: dict[str, int] = {"Q": 91, "M": 30, "W": 7, "D": 1, "A": 365}


@dataclass(slots=True)
class SeriesAnalyticsSummary:
    canonical_id: str
    latest_obs_date: date
    latest_period_label: str
    latest_level: float
    latest_display_value: float
    prior_display_value: float | None
    yoy_value: float | None
    seq_value: float | None
    zscore_5y: float | None
    percentile_10y: float | None
    display_unit_label: str


def compute_transformed_series(
    values: np.ndarray,
    *,
    frequency: str,
    transform: str,
    units: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Compute (primary_display_series, yoy_series, sequential_series, display_unit_label)."""
    n = len(values)
    yoy = np.full(n, np.nan, dtype=float)
    seq = np.full(n, np.nan, dtype=float)
    yoy_k = _YOY_LAG.get(frequency, 12)

    is_rate_or_level = units in {"PCT", "BPS"} or transform in {
        "LEVEL",
        "DIFF_BPS",
        "YOY_DIFF_PP",
        "MOM_DIFF",
    }

    if n > 1:
        if is_rate_or_level:
            seq[1:] = values[1:] - values[:-1]
        else:
            prev = values[:-1]
            with np.errstate(divide="ignore", invalid="ignore"):
                if frequency == "Q" and transform == "QOQ_SAAR":
                    ratio = np.where(prev > 0, values[1:] / prev, np.nan)
                    seq[1:] = (np.power(ratio, 4.0) - 1.0) * 100.0
                else:
                    seq[1:] = np.where(np.abs(prev) > 1e-12, (values[1:] / prev - 1.0) * 100.0, np.nan)

    if n > yoy_k:
        prev_y = values[:-yoy_k]
        if is_rate_or_level:
            yoy[yoy_k:] = values[yoy_k:] - prev_y
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                yoy[yoy_k:] = np.where(
                    np.abs(prev_y) > 1e-12,
                    (values[yoy_k:] / prev_y - 1.0) * 100.0,
                    np.nan,
                )

    if transform == "YOY_PCT":
        display = yoy
        unit_label = "% YoY"
    elif transform == "QOQ_SAAR":
        if frequency == "Q":
            display = seq
            unit_label = "% QoQ SAAR"
        else:
            display = yoy
            unit_label = "% YoY"
    elif transform in {"MOM_PCT", "QOQ_PCT"}:
        display = seq
        unit_label = "% MoM" if frequency == "M" else "% QoQ"
    elif transform == "MOM_DIFF":
        display = seq
        unit_label = f"Chg ({units})"
    else:
        display = values.copy()
        unit_Map = {
            "PCT": "%",
            "BPS": "bps",
            "USD_BN": "USD Bn",
            "LCU_BN": "LCU Bn",
            "INDEX": "Index",
            "THOUSANDS": "Thousands",
            "RATIO": "Spot",
        }
        unit_label = unit_Map.get(units, units)

    return display, yoy, seq, unit_label


def summarize_series(
    canonical_id: str,
    dates: list[date],
    labels: list[str],
    values: np.ndarray,
    *,
    frequency: str,
    transform: str,
    units: str,
) -> SeriesAnalyticsSummary | None:
    """Summarize latest reading, YoY/sequential change, 5Y Z-score, and 10Y percentile."""
    if len(values) == 0:
        return None

    display, yoy, seq, unit_label = compute_transformed_series(
        values, frequency=frequency, transform=transform, units=units
    )

    valid_idx = np.where(np.isfinite(display))[0]
    if len(valid_idx) == 0:
        latest_i = len(values) - 1
        latest_disp = float(values[latest_i])
        prior_disp = float(values[latest_i - 1]) if latest_i >= 1 else None
    else:
        latest_i = int(valid_idx[-1])
        latest_disp = float(display[latest_i])
        prior_disp = float(display[valid_idx[-2]]) if len(valid_idx) >= 2 else None

    valid_disp = display[valid_idx] if len(valid_idx) > 0 else values
    w5 = _WINDOW_5Y.get(frequency, 60)
    w10 = _WINDOW_10Y.get(frequency, 120)

    z5: float | None = None
    tail5 = valid_disp[-w5:]
    if len(tail5) >= 8:
        sd = float(np.std(tail5, ddof=1))
        if sd > 1e-10:
            z5 = round((latest_disp - float(np.mean(tail5))) / sd, 2)

    pct10: float | None = None
    tail10 = valid_disp[-w10:]
    if len(tail10) >= 8:
        pct10 = round(float(np.mean(tail10 <= latest_disp) * 100.0), 1)

    yoy_val = float(yoy[latest_i]) if np.isfinite(yoy[latest_i]) else None
    seq_val = float(seq[latest_i]) if np.isfinite(seq[latest_i]) else None

    return SeriesAnalyticsSummary(
        canonical_id=canonical_id,
        latest_obs_date=dates[latest_i],
        latest_period_label=labels[latest_i],
        latest_level=round(float(values[latest_i]), 4),
        latest_display_value=round(latest_disp, 3),
        prior_display_value=round(prior_disp, 3) if prior_disp is not None else None,
        yoy_value=round(yoy_val, 3) if yoy_val is not None else None,
        seq_value=round(seq_val, 3) if seq_val is not None else None,
        zscore_5y=z5,
        percentile_10y=pct10,
        display_unit_label=unit_label,
    )


def _clean_rev_num(val: float, decimals: int = 4) -> float | None:
    if not np.isfinite(val):
        return None
    return round(float(val), decimals)


def build_series_revision_summary(
    obs_vintages: list[tuple[date, str, date, float]],
    *,
    frequency: str,
    transform: str,
    units: str,
) -> dict[str, Any] | None:
    """Compare the latest revision vintage against the immediately prior vintage snapshot.

    Reconstructs consistent point-in-time series (`vintage_date < latest_vdt` vs `<= latest_vdt`)
    so historical/benchmark revisions are captured cleanly in both growth rates (e.g. QoQ SAAR / YoY)
    and level % differences across the last 3 periods and the prior calendar year.
    """
    if not obs_vintages:
        return None

    by_odt: dict[date, list[tuple[str, date, float]]] = {}
    for odt, plbl, vdt, val in obs_vintages:
        by_odt.setdefault(odt, []).append((plbl, vdt, float(val)))

    baseline_cutoff = date(2000, 1, 1)
    rev_vdates: set[date] = set()
    for vlist in by_odt.values():
        vlist.sort(key=lambda x: x[1])
        for i in range(1, len(vlist)):
            if vlist[i][1] >= baseline_cutoff and abs(vlist[i][2] - vlist[i - 1][2]) > 1e-8:
                rev_vdates.add(vlist[i][1])

    if not rev_vdates:
        return None

    latest_vdt = max(rev_vdates)
    all_odts = sorted(by_odt.keys())

    prior_vdt_seen: date | None = None
    prior_map: dict[date, float] = {}
    latest_map: dict[date, float] = {}
    lbl_map: dict[date, str] = {}

    for odt in all_odts:
        vlist = by_odt[odt]
        lbl_map[odt] = vlist[-1][0]
        p_cand = [x for x in vlist if x[1] < latest_vdt]
        l_cand = [x for x in vlist if x[1] <= latest_vdt]
        if p_cand:
            prior_map[odt] = p_cand[-1][2]
            if p_cand[-1][1] >= baseline_cutoff and (
                prior_vdt_seen is None or p_cand[-1][1] > prior_vdt_seen
            ):
                prior_vdt_seen = p_cand[-1][1]
        if l_cand:
            latest_map[odt] = l_cand[-1][2]

    l_dates = sorted(latest_map.keys())
    p_dates = sorted(prior_map.keys())
    if not l_dates:
        return None

    max_odt_at_vdt = l_dates[-1]
    hist_revised = sum(
        1
        for odt in l_dates
        if odt < max_odt_at_vdt
        and odt in prior_map
        and abs(latest_map[odt] - prior_map[odt]) > 1e-8
    )

    p_disp_map: dict[date, float] = {}
    if p_dates:
        p_disp, _, _, _ = compute_transformed_series(
            np.array([prior_map[d] for d in p_dates], dtype=float),
            frequency=frequency,
            transform=transform,
            units=units,
        )
        p_disp_map = dict(zip(p_dates, p_disp))

    l_disp, _, _, unit_label = compute_transformed_series(
        np.array([latest_map[d] for d in l_dates], dtype=float),
        frequency=frequency,
        transform=transform,
        units=units,
    )
    l_disp_map = dict(zip(l_dates, l_disp))

    is_rate_or_level = units in {"PCT", "BPS"} or transform in {
        "LEVEL",
        "DIFF_BPS",
        "YOY_DIFF_PP",
        "MOM_DIFF",
    }

    summary_rows: list[dict[str, Any]] = []
    for odt in l_dates[-3:][::-1]:
        pg_raw = p_disp_map.get(odt)
        lg_raw = l_disp_map.get(odt)
        pg = _clean_rev_num(pg_raw, 2) if pg_raw is not None else None
        lg = _clean_rev_num(lg_raw, 2) if lg_raw is not None else None
        g_delta = (
            round(float(lg_raw) - float(pg_raw), 2)
            if (pg_raw is not None and lg_raw is not None and np.isfinite(pg_raw) and np.isfinite(lg_raw))
            else None
        )
        pl = prior_map.get(odt)
        ll = latest_map.get(odt)
        lvl_diff = round(ll - pl, 4) if (pl is not None and ll is not None) else None
        lvl_pct = (
            round(((ll / pl) - 1.0) * 100.0, 2)
            if (
                not is_rate_or_level
                and pl is not None
                and ll is not None
                and abs(pl) > 1e-9
            )
            else None
        )
        summary_rows.append(
            {
                "period": lbl_map[odt],
                "kind": "period",
                "growthUnit": unit_label,
                "priorGrowth": pg,
                "latestGrowth": lg,
                "growthDelta": g_delta,
                "priorLevel": round(pl, 4) if pl is not None else None,
                "latestLevel": round(ll, 4) if ll is not None else None,
                "levelDiff": lvl_diff,
                "levelPctDiff": lvl_pct,
            }
        )

    # Prior calendar year summary (full-year comparison for Q/M/A series)
    if frequency in {"Q", "M", "A"}:
        prior_yr = max_odt_at_vdt.year - 1
        req_n = 4 if frequency == "Q" else (12 if frequency == "M" else 1)
        p_py = [prior_map[d] for d in p_dates if d.year == prior_yr]
        l_py = [latest_map[d] for d in l_dates if d.year == prior_yr]
        if len(p_py) >= req_n and len(l_py) >= req_n:
            pl_y = float(np.mean(p_py))
            ll_y = float(np.mean(l_py))
            lvl_diff_y = round(ll_y - pl_y, 4)
            lvl_pct_y = (
                round(((ll_y / pl_y) - 1.0) * 100.0, 2)
                if (not is_rate_or_level and abs(pl_y) > 1e-9)
                else None
            )
            if is_rate_or_level:
                pg_y = round(pl_y, 2)
                lg_y = round(ll_y, 2)
                g_delta_y = round(ll_y - pl_y, 2)
                fy_unit = unit_label
            else:
                p_py0 = [prior_map[d] for d in p_dates if d.year == prior_yr - 1]
                l_py0 = [latest_map[d] for d in l_dates if d.year == prior_yr - 1]
                if len(p_py0) >= req_n and len(l_py0) >= req_n:
                    base_p = float(np.mean(p_py0))
                    base_l = float(np.mean(l_py0))
                    pg_y_raw = ((pl_y / base_p) - 1.0) * 100.0 if abs(base_p) > 1e-9 else float("nan")
                    lg_y_raw = ((ll_y / base_l) - 1.0) * 100.0 if abs(base_l) > 1e-9 else float("nan")
                    pg_y = _clean_rev_num(pg_y_raw, 2)
                    lg_y = _clean_rev_num(lg_y_raw, 2)
                    g_delta_y = (
                        round(lg_y_raw - pg_y_raw, 2)
                        if (np.isfinite(pg_y_raw) and np.isfinite(lg_y_raw))
                        else None
                    )
                else:
                    pg_y, lg_y, g_delta_y = None, None, None
                fy_unit = "% YoY"

            summary_rows.append(
                {
                    "period": f"{prior_yr} (FY)",
                    "kind": "prior_year",
                    "growthUnit": fy_unit,
                    "priorGrowth": pg_y,
                    "latestGrowth": lg_y,
                    "growthDelta": g_delta_y,
                    "priorLevel": round(pl_y, 4),
                    "latestLevel": round(ll_y, 4),
                    "levelDiff": lvl_diff_y,
                    "levelPctDiff": lvl_pct_y,
                }
            )

    return {
        "latestVintageDate": latest_vdt.isoformat(),
        "priorVintageDate": prior_vdt_seen.isoformat() if prior_vdt_seen else None,
        "historicalPeriodsRevised": hist_revised,
        "hasHistoricalRevision": hist_revised > 0,
        "rows": summary_rows,
    }


def refresh_release_events(
    conn: duckdb.DuckDBPyConnection,
    *,
    as_of: date | None = None,
) -> int:
    """Rebuild `release_events` for active canonical macro & market series (with forecast surprise join)."""
    from econwatch.forecasting.panel import date_to_quarter_end, is_native_yoy

    meta_rows = conn.execute(
        """
        SELECT
            s.series_uid,
            r.canonical_id,
            r.frequency,
            r.transform,
            r.units,
            r.expected_release_lag_days
        FROM v_selected_series s
        JOIN series_registry r ON s.series_uid = r.series_uid
        WHERE s.obs_count > 0
        """
    ).fetchall()

    # Preload multi-vintage histories once for revised selected series so release_events
    # reports growth-rate revisions in the exact same display units as actual_transform_value.
    mv_params: list[object] = []
    mv_as_of_clause = ""
    if as_of is not None:
        mv_as_of_clause = "AND o.obs_date <= ?"
        mv_params = [as_of, as_of]
    mv_rows = conn.execute(
        f"""
        WITH revised_uids AS (
            SELECT DISTINCT o.series_uid
            FROM observations o
            JOIN v_selected_series s ON o.series_uid = s.series_uid
            WHERE o.quality_status != 'QUARANTINED'
              {mv_as_of_clause}
            GROUP BY o.series_uid, o.obs_date
            HAVING COUNT(DISTINCT o.vintage_date) >= 2
               AND MAX(o.vintage_date) >= DATE '2000-01-01'
               AND MAX(o.value_canonical) - MIN(o.value_canonical) > 1e-8
        )
        SELECT o.series_uid, o.obs_date, o.period_label, o.vintage_date, o.value_canonical
        FROM observations o
        JOIN revised_uids r ON o.series_uid = r.series_uid
        WHERE o.quality_status != 'QUARANTINED'
          {mv_as_of_clause}
        ORDER BY o.series_uid, o.obs_date ASC, o.vintage_date ASC
        """,
        mv_params,
    ).fetchall()
    mv_by_uid: dict[str, list[tuple[date, str, date, float]]] = {}
    for uid_m, odt_m, plbl_m, vdt_m, val_m in mv_rows:
        mv_by_uid.setdefault(uid_m, []).append((odt_m, plbl_m, vdt_m, float(val_m)))

    events_to_insert: list[list[object]] = []
    today = as_of or date.today()

    for series_uid, canonical_id, freq, transform, units, lag_days in meta_rows:
        obs_params: list[object] = [series_uid]
        obs_as_of = ""
        if as_of is not None:
            obs_as_of = "AND obs_date <= ?"
            obs_params.append(as_of)
        pts = conn.execute(
            f"""
            SELECT obs_date, period_label, vintage_date, value_canonical
            FROM observations
            WHERE series_uid = ?
              AND is_latest_vintage = TRUE
              AND quality_status != 'QUARANTINED'
              {obs_as_of}
            ORDER BY obs_date ASC
            """,
            obs_params,
        ).fetchall()
        if not pts:
            continue

        dates = [p[0] for p in pts]
        labels = [p[1] for p in pts]
        vintages = [p[2] for p in pts]
        vals = np.array([float(p[3]) for p in pts], dtype=float)

        summary = summarize_series(
            canonical_id,
            dates,
            labels,
            vals,
            frequency=freq,
            transform=transform,
            units=units,
        )
        if summary is None:
            continue

        latest_obs_dt = summary.latest_obs_date
        v_dt = vintages[-1]
        if v_dt and v_dt.year >= 2000:
            rel_dt = v_dt
            rel_src = "ALFRED_OR_DETECTED_VINTAGE"
        else:
            est_rel = latest_obs_dt + timedelta(days=int(lag_days))
            rel_dt = min(est_rel, today)
            rel_src = "ESTIMATED_LAG_CALENDAR"

        # Compute point-in-time revision on the latest period in the SAME display units (e.g. QoQ SAAR pp)
        revision_delta: float | None = None
        if series_uid in mv_by_uid:
            rev_summary = build_series_revision_summary(
                mv_by_uid[series_uid],
                frequency=freq,
                transform=transform,
                units=units,
            )
            if rev_summary is not None:
                for rrow in rev_summary["rows"]:
                    if rrow["kind"] == "period" and rrow["period"] == summary.latest_period_label:
                        if rrow["growthDelta"] is not None:
                            revision_delta = round(float(rrow["growthDelta"]), 3)
                        break

        # Join against surviving pre-release EconWatch forecast matching target quarter & transform.
        # Score quarterly releases only (monthly prints are not comparable to quarter-average forecasts).
        # Target-aware delete in runner.py preserves the newest pre-release forecast row for any published
        # target_date, so matching on quarter-end target_date finds the exact final pre-release expectation.
        model_exp: float | None = None
        surprise_z: float | None = None
        if freq == "Q":
            use_saar_fcst = (
                transform == "QOQ_SAAR" and canonical_id.endswith(".GDP_REAL")
            )
            fcst_cid = f"{canonical_id}_QOQ_SAAR" if use_saar_fcst else canonical_id
            target_q_end = date_to_quarter_end(latest_obs_dt)
            fcst_rows = conn.execute(
                """
                SELECT point_forecast, std_error, target_transform
                FROM forecasts
                WHERE canonical_id = ?
                  AND is_backtest = FALSE
                  AND target_date = ?
                  AND model_id IN ('ENSEMBLE_STACKED', 'BVAR_GLP_SV_GLOBAL')
                ORDER BY
                    CASE WHEN model_id = 'ENSEMBLE_STACKED' THEN 0 ELSE 1 END ASC,
                    origin_date DESC,
                    created_at DESC
                LIMIT 1
                """,
                [fcst_cid, target_q_end],
            ).fetchall()
            fcst_row = fcst_rows[0] if fcst_rows else None
            if fcst_row is not None:
                model_exp = float(fcst_row[0])
                se = float(fcst_row[1]) if fcst_row[1] and fcst_row[1] > 1e-9 else None
                fcst_tfm = str(fcst_row[2] or "")
                native_yoy = is_native_yoy(units, transform)
                comparable_actual = (
                    summary.seq_value
                    if fcst_tfm == "QOQ_SAAR"
                    else (
                        (summary.latest_level if native_yoy else summary.yoy_value)
                        if fcst_tfm == "YOY_PCT"
                        else (
                            summary.latest_level
                            if fcst_tfm == "LEVEL"
                            else summary.latest_display_value
                        )
                    )
                )
                if se is not None and comparable_actual is not None:
                    surprise_z = round((comparable_actual - model_exp) / se, 2)

        next_period_end = latest_obs_dt + timedelta(days=_STEP_DAYS.get(freq, 30))
        next_expected_rel = next_period_end + timedelta(days=int(lag_days))
        if next_expected_rel < today:
            next_expected_rel = today + timedelta(days=max(1, int(lag_days) // 3))

        event_id = hashlib.sha1(
            f"{canonical_id}:{latest_obs_dt.isoformat()}:{rel_dt.isoformat()}".encode()
        ).hexdigest()[:20]

        events_to_insert.append(
            [
                event_id,
                canonical_id,
                latest_obs_dt,
                summary.latest_period_label,
                rel_dt,
                rel_src,
                summary.latest_display_value,
                summary.prior_display_value,
                revision_delta,
                model_exp,
                surprise_z,
                next_expected_rel,
            ]
        )

    conn.execute("BEGIN TRANSACTION;")
    try:
        conn.execute("DELETE FROM release_events;")
        if events_to_insert:
            conn.executemany(
                """
                INSERT INTO release_events (
                    event_id, canonical_id, obs_date, period_label, release_date,
                    release_source, actual_transform_value, prior_period_value,
                    prior_vintage_revision, model_expected_value, surprise_zscore,
                    next_expected_release_date
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                events_to_insert,
            )
        conn.execute("COMMIT;")
    except Exception:
        conn.execute("ROLLBACK;")
        raise

    return len(events_to_insert)
