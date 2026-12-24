"""Automated data hygiene checks: staleness, MAD innovation spikes, and unit/base-shift quarantine."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from datetime import date

import duckdb
import numpy as np

from econwatch.config import CompiledRegistryRow, FrequencyType
from econwatch.connectors.base import RawObservation

_PERIOD_DAYS: dict[FrequencyType, int] = {
    "D": 1,
    "W": 7,
    "M": 31,
    "Q": 92,
    "A": 366,
}


@dataclass(slots=True)
class QualityFlagRecord:
    flag_id: str
    run_id: str
    series_uid: str
    canonical_id: str
    obs_date: date | None
    check_type: str
    severity: str  # 'INFO' | 'WARNING' | 'CRITICAL_QUARANTINE'
    observed_value: float | None
    reference_value: float | None
    metric_score: float | None
    threshold_value: float | None
    resolution_status: str
    details: str


@dataclass(slots=True)
class EvaluatedObservation:
    raw: RawObservation
    vintage_date: date
    value_canonical: float
    quality_status: str  # 'OK' | 'WARN_ANOMALY' | 'QUARANTINED'


def _use_multiplicative_innovations(row: CompiledRegistryRow, values: np.ndarray) -> bool:
    if row.units in {"PCT", "BPS"}:
        return False
    if row.transform in {"LEVEL", "DIFF_BPS", "YOY_DIFF_PP", "MOM_DIFF"}:
        return False
    return bool(np.all(values > 0.0))


def evaluate_series_hygiene(
    row: CompiledRegistryRow,
    incoming: list[RawObservation],
    stored_history: dict[date, float],
    *,
    run_id: str,
    ingestion_date: date,
    allow_rebase: bool = False,
) -> tuple[list[EvaluatedObservation], list[QualityFlagRecord]]:
    """Evaluate incoming observations for overlap base/unit shifts and stationary MAD spikes.

    Returns:
        (evaluated_observations, raised_quality_flags)
    """
    if not incoming:
        return [], []

    flags: list[QualityFlagRecord] = []

    # Sort incoming observations chronologically; keep latest vintage per obs_date for time-series check
    sorted_inc = sorted(
        incoming,
        key=lambda o: (o.obs_date, o.vintage_date or date(1900, 1, 1)),
    )

    latest_by_date: dict[date, float] = {}
    for o in sorted_inc:
        latest_by_date[o.obs_date] = o.value_raw * row.scale_multiplier

    dates_sorted = sorted(latest_by_date.keys())

    # -------------------------------------------------------------------------
    # Check 1: Historical Overlap Unit / Base-Year Shift Check
    # Compare historical overlap points (excluding the 3 most recent revision-prone periods)
    # -------------------------------------------------------------------------
    quarantine_entire_pull = False
    if stored_history and not allow_rebase:
        stored_dates_sorted = sorted(stored_history.keys())
        cutoff_idx = max(0, len(stored_dates_sorted) - 3)
        stable_stored_dates = set(stored_dates_sorted[:cutoff_idx])
        overlap_dates = sorted(stable_stored_dates.intersection(latest_by_date.keys()))[-12:]

        if len(overlap_dates) >= 4:
            ratios: list[float] = []
            for d in overlap_dates:
                old_v = stored_history[d]
                new_v = latest_by_date[d]
                if abs(old_v) > 1e-9 and (old_v * new_v) > 0:
                    ratios.append(abs(new_v / old_v))

            if len(ratios) >= 4:
                med_ratio = float(np.median(ratios))
                # Uniform >15% multiplicative shift across supposedly frozen historical overlap
                if abs(math.log(max(med_ratio, 1e-9))) > math.log(1.15):
                    quarantine_entire_pull = True
                    sample_dt = overlap_dates[-1]
                    flags.append(
                        QualityFlagRecord(
                            flag_id=str(uuid.uuid4()),
                            run_id=run_id,
                            series_uid=row.series_uid,
                            canonical_id=row.canonical_id,
                            obs_date=sample_dt,
                            check_type="UNIT_OR_BASE_SHIFT",
                            severity="CRITICAL_QUARANTINE",
                            observed_value=latest_by_date[sample_dt],
                            reference_value=stored_history[sample_dt],
                            metric_score=round(med_ratio, 4),
                            threshold_value=1.15,
                            resolution_status="OPEN",
                            details=(
                                f"Historical overlap shifted by median factor {med_ratio:.4f}x "
                                f"across {len(ratios)} stable periods; pull quarantined."
                            ),
                        )
                    )

    # -------------------------------------------------------------------------
    # Check 2: Stationary Innovation MAD Z-Score & Single-Tick Unit-Jump Gate
    # Merge stored history with incoming series so incremental 1-point pulls have context!
    # -------------------------------------------------------------------------
    point_status_by_date: dict[date, str] = {}
    if not quarantine_entire_pull:
        merged_map = dict(stored_history)
        merged_map.update(latest_by_date)
        m_dates = sorted(merged_map.keys())
        m_vals = np.array([merged_map[d] for d in m_dates], dtype=float)

        if len(m_vals) >= 12:
            is_mult = _use_multiplicative_innovations(row, m_vals)
            if is_mult:
                diffs = np.diff(np.log(m_vals))
            else:
                diffs = np.diff(m_vals)

            med_diff = float(np.median(diffs))
            mad = float(np.median(np.abs(diffs - med_diff)))
            robust_sigma = 1.4826 * mad

            # Fallback to trimmed IQR scale if >=50% of diffs are 0 (e.g., flat policy rates)
            if robust_sigma < 1e-10:
                q75, q25 = np.percentile(diffs, [75, 25])
                robust_sigma = float((q75 - q25) / 1.349)

            if robust_sigma > 1e-10:
                incoming_date_set = set(dates_sorted)
                # Inspect recent tail (last 6 incoming observations) for live anomalies/unit errors
                tail_incoming = set(dates_sorted[-6:])
                for i in range(len(diffs)):
                    curr_dt = m_dates[i + 1]
                    if curr_dt not in incoming_date_set or curr_dt not in tail_incoming:
                        continue

                    delta = float(diffs[i])
                    z_mad = abs(delta - med_diff) / robust_sigma
                    prev_val = float(m_vals[i])
                    curr_val = float(m_vals[i + 1])

                    # Extreme single-period multiplicative jump (>4.5x on positive growth/level series)
                    # combined with massive MAD outlier => unit shift quarantine!
                    is_unit_jump = is_mult and abs(delta) >= math.log(4.5) and z_mad >= (
                        row.anomaly_mad_threshold * 2.0
                    )

                    if is_unit_jump:
                        point_status_by_date[curr_dt] = "QUARANTINED"
                        flags.append(
                            QualityFlagRecord(
                                flag_id=str(uuid.uuid4()),
                                run_id=run_id,
                                series_uid=row.series_uid,
                                canonical_id=row.canonical_id,
                                obs_date=curr_dt,
                                check_type="UNIT_OR_BASE_SHIFT",
                                severity="CRITICAL_QUARANTINE",
                                observed_value=curr_val,
                                reference_value=prev_val,
                                metric_score=round(z_mad, 2),
                                threshold_value=row.anomaly_mad_threshold * 2.0,
                                resolution_status="OPEN",
                                details=(
                                    f"Extreme step jump ({prev_val:.4g} -> {curr_val:.4g}, "
                                    f"MAD Z={z_mad:.1f}) quarantined as probable unit error."
                                ),
                            )
                        )
                    elif z_mad >= row.anomaly_mad_threshold:
                        point_status_by_date[curr_dt] = "WARN_ANOMALY"
                        flags.append(
                            QualityFlagRecord(
                                flag_id=str(uuid.uuid4()),
                                run_id=run_id,
                                series_uid=row.series_uid,
                                canonical_id=row.canonical_id,
                                obs_date=curr_dt,
                                check_type="MAD_ZSCORE_SPIKE",
                                severity="WARNING",
                                observed_value=curr_val,
                                reference_value=prev_val,
                                metric_score=round(z_mad, 2),
                                threshold_value=row.anomaly_mad_threshold,
                                resolution_status="OPEN",
                                details=(
                                    f"Large innovation on {curr_dt.isoformat()} "
                                    f"({prev_val:.4g} -> {curr_val:.4g}, MAD Z={z_mad:.1f})."
                                ),
                            )
                        )

    # Build evaluated observation rows with proper vintage_date resolution
    evaluated: list[EvaluatedObservation] = []
    for o in sorted_inc:
        val_can = o.value_raw * row.scale_multiplier
        if o.vintage_date is not None:
            # Skip unchanged non-vintage daily market points (prevents float-jitter DB churn)
            if (
                row.provider == "YFINANCE"
                and o.obs_date in stored_history
                and abs(stored_history[o.obs_date] - val_can) <= 1e-5
            ):
                continue
            v_dt = o.vintage_date
        elif o.obs_date not in stored_history:
            # Initial historical backfill gets baseline epoch unless it's a recent release
            days_old = (ingestion_date - o.obs_date).days
            v_dt = ingestion_date if days_old <= 120 else date(1900, 1, 1)
        elif abs(stored_history[o.obs_date] - val_can) > 1e-8:
            # Value revised relative to stored latest vintage!
            v_dt = ingestion_date
        else:
            # Unchanged point: keep existing baseline without creating redundant vintage noise
            continue

        status = (
            "QUARANTINED"
            if quarantine_entire_pull
            else point_status_by_date.get(o.obs_date, "OK")
        )
        evaluated.append(
            EvaluatedObservation(
                raw=o,
                vintage_date=v_dt,
                value_canonical=val_can,
                quality_status=status,
            )
        )

    return evaluated, flags


def run_staleness_audit(
    conn: duckdb.DuckDBPyConnection,
    *,
    run_id: str,
    as_of_date: date | None = None,
    tier_filter: str | None = None,
) -> list[QualityFlagRecord]:
    """Audit active selected series for staleness exceeding period + release_lag + buffer."""
    ref_date = as_of_date or date.today()

    where_clause = ""
    params: list[object] = []
    if tier_filter:
        where_clause = "AND r.country_tier = ?"
        params.append(tier_filter)

    rows = conn.execute(
        f"""
        SELECT
            r.series_uid,
            r.canonical_id,
            r.frequency,
            r.expected_release_lag_days,
            r.staleness_buffer_days,
            s.obs_count,
            s.latest_obs_date
        FROM v_selected_series s
        JOIN series_registry r ON s.series_uid = r.series_uid
        WHERE r.is_active = TRUE
          AND r.publication_status = 'ACTIVE'
          {where_clause}
        """,
        params,
    ).fetchall()

    # Clear prior open STALENESS flags for audited series AND any deselected/retired series
    audited_uids = [r[0] for r in rows]
    if tier_filter is None:
        conn.execute("DELETE FROM data_quality_flags WHERE check_type = 'STALENESS'")
    else:
        for uid in audited_uids:
            conn.execute(
                "DELETE FROM data_quality_flags WHERE series_uid = ? AND check_type = 'STALENESS'",
                [uid],
            )
        conn.execute(
            """
            DELETE FROM data_quality_flags
            WHERE check_type = 'STALENESS'
              AND series_uid NOT IN (SELECT series_uid FROM v_selected_series)
            """
        )

    flags: list[QualityFlagRecord] = []
    for uid, canonical_id, freq, lag_days, buffer_days, obs_count, latest_dt in rows:
        if obs_count == 0 or latest_dt is None:
            continue
        period_days = _PERIOD_DAYS.get(freq, 31)
        max_age_days = period_days + int(lag_days) + int(buffer_days)
        age_days = (ref_date - latest_dt).days

        if age_days > max_age_days:
            overdue = age_days - max_age_days
            flag = QualityFlagRecord(
                flag_id=str(uuid.uuid4()),
                run_id=run_id,
                series_uid=uid,
                canonical_id=canonical_id,
                obs_date=latest_dt,
                check_type="STALENESS",
                severity="WARNING",
                observed_value=float(age_days),
                reference_value=float(max_age_days),
                metric_score=float(overdue),
                threshold_value=float(max_age_days),
                resolution_status="OPEN",
                details=(
                    f"Latest observation is {latest_dt.isoformat()} ({age_days}d ago; "
                    f"expected <= {max_age_days}d = {period_days}d period + {lag_days}d lag + {buffer_days}d buffer)."
                ),
            )
            flags.append(flag)

    if flags:
        conn.executemany(
            """
            INSERT INTO data_quality_flags (
                flag_id, run_id, series_uid, canonical_id, obs_date, check_type,
                severity, observed_value, reference_value, metric_score,
                threshold_value, resolution_status, details
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                [
                    f.flag_id,
                    f.run_id,
                    f.series_uid,
                    f.canonical_id,
                    f.obs_date,
                    f.check_type,
                    f.severity,
                    f.observed_value,
                    f.reference_value,
                    f.metric_score,
                    f.threshold_value,
                    f.resolution_status,
                    f.details,
                ]
                for f in flags
            ],
        )

    return flags
