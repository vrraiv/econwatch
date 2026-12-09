"""Vectorized macro transformations, Z-scores, percentiles, and release-event derivation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date, timedelta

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


def refresh_release_events(conn: duckdb.DuckDBPyConnection) -> int:
    """Rebuild `release_events` for active canonical macro & market series (with forecast surprise join)."""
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

    events_to_insert: list[list[object]] = []
    today = date.today()

    for series_uid, canonical_id, freq, transform, units, lag_days in meta_rows:
        pts = conn.execute(
            """
            SELECT obs_date, period_label, vintage_date, value_canonical
            FROM observations
            WHERE series_uid = ?
              AND is_latest_vintage = TRUE
              AND quality_status != 'QUARANTINED'
            ORDER BY obs_date ASC
            """,
            [series_uid],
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

        # Compute prior vintage revision on latest or previous period if multi-vintage history exists
        rev_rows = conn.execute(
            """
            SELECT value_canonical
            FROM observations
            WHERE series_uid = ? AND obs_date = ?
            ORDER BY vintage_date ASC
            """,
            [series_uid, latest_obs_dt],
        ).fetchall()
        revision_delta: float | None = None
        if len(rev_rows) >= 2:
            revision_delta = round(float(rev_rows[-1][0]) - float(rev_rows[0][0]), 4)

        # Join against pre-release EconWatch forecast matching target transform (origin_date < rel_dt).
        # For quarterly QOQ_SAAR GDP series, match `<ISO>.GDP_REAL_QOQ_SAAR` so actual and expected share exact units.
        use_saar_fcst = (
            transform == "QOQ_SAAR" and freq == "Q" and canonical_id.endswith(".GDP_REAL")
        )
        fcst_cid = f"{canonical_id}_QOQ_SAAR" if use_saar_fcst else canonical_id
        fcst_rows = conn.execute(
            """
            SELECT point_forecast, std_error, target_transform
            FROM forecasts
            WHERE canonical_id = ?
              AND target_date = ?
              AND origin_date < ?
              AND model_id IN ('ENSEMBLE_STACKED', 'BVAR_GLP_SV_GLOBAL')
            ORDER BY
                CASE WHEN model_id = 'ENSEMBLE_STACKED' THEN 0 ELSE 1 END ASC,
                origin_date DESC
            LIMIT 1
            """,
            [fcst_cid, latest_obs_dt, rel_dt],
        ).fetchall()
        fcst_row = fcst_rows[0] if fcst_rows else None
        model_exp: float | None = None
        surprise_z: float | None = None
        if fcst_row is not None:
            model_exp = float(fcst_row[0])
            se = float(fcst_row[1]) if fcst_row[1] and fcst_row[1] > 1e-9 else None
            fcst_tfm = str(fcst_row[2] or "")
            comparable_actual = (
                summary.seq_value
                if fcst_tfm == "QOQ_SAAR"
                else (
                    summary.yoy_value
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
