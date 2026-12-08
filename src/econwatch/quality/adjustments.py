"""Silver-layer STL seasonal adjustment for NSA EM fallbacks and historical series splicing."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

from econwatch.connectors.base import RawObservation


def compute_stl_adjusted_map(
    raw_by_date: dict[date, float],
    *,
    frequency: str,
) -> dict[date, float]:
    """Fit STL on a complete regular calendar grid (interpolating internal gaps) and return SA map.

    Requires at least 3 full seasonal cycles; returns raw_by_date unchanged otherwise.
    """
    period = 12 if frequency == "M" else (4 if frequency == "Q" else 0)
    if period == 0 or len(raw_by_date) < period * 3:
        return dict(raw_by_date)

    s_raw = pd.Series(
        [raw_by_date[d] for d in sorted(raw_by_date)],
        index=pd.DatetimeIndex([pd.Timestamp(d) for d in sorted(raw_by_date)]),
        dtype=float,
    )
    freq_alias = "ME" if frequency == "M" else "QE"
    full_grid = pd.date_range(s_raw.index.min(), s_raw.index.max(), freq=freq_alias)
    s_grid = s_raw.reindex(full_grid)

    # Guard against excessive sparsity (>20% missing interior grid points)
    if len(full_grid) < period * 3 or float(s_grid.isna().mean()) > 0.20:
        return dict(raw_by_date)

    s_interp = s_grid.interpolate(method="linear", limit_area="inside").dropna()
    if len(s_interp) < period * 3:
        return dict(raw_by_date)

    vals = s_interp.to_numpy(dtype=float)
    use_log = bool(np.all(vals > 0.0))
    try:
        series_in = np.log(vals) if use_log else vals
        stl = STL(series_in, period=period, robust=True).fit()
        sa_in = series_in - stl.seasonal
        sa_vals = np.exp(sa_in) if use_log else sa_in
    except Exception:
        return dict(raw_by_date)

    sa_full = {
        ts.date(): float(v) for ts, v in zip(s_interp.index, sa_vals) if np.isfinite(v)
    }
    return {d: sa_full.get(d, raw_by_date[d]) for d in raw_by_date}


def apply_stl_seasonal_adjustment(
    observations: list[RawObservation],
    *,
    frequency: str,
    stored_raw_history: dict[date, float] | None = None,
) -> list[RawObservation]:
    """Seasonally adjust an NSA Monthly (`period=12`) or Quarterly (`period=4`) series via STL.

    Combines `stored_raw_history` with incoming observations on a complete regular calendar grid
    so incremental pulls (<3 seasonal cycles) never write raw NSA onto an SA history, and only
    adjusts the latest vintage per `obs_date` (preserving older historical vintages untouched).
    """
    period = 12 if frequency == "M" else (4 if frequency == "Q" else 0)
    if period == 0 or not observations:
        return observations

    # Identify latest incoming vintage per obs_date and combine with stored raw NSA history
    ordered = sorted(observations, key=lambda o: (o.obs_date, o.vintage_date or date(1900, 1, 1)))
    latest_v_by_date: dict[date, date | None] = {}
    combined_raw: dict[date, float] = dict(stored_raw_history or {})
    for o in ordered:
        latest_v_by_date[o.obs_date] = o.vintage_date
        combined_raw[o.obs_date] = float(o.value_raw)

    if len(combined_raw) < period * 3:
        return observations

    sa_map = compute_stl_adjusted_map(combined_raw, frequency=frequency)
    adjusted: list[RawObservation] = []
    for o in ordered:
        # Never mutate historical older vintages with newly re-estimated seasonal factors
        if o.vintage_date != latest_v_by_date.get(o.obs_date):
            adjusted.append(o)
            continue
        new_val = sa_map.get(o.obs_date, o.value_raw)
        adjusted.append(
            RawObservation(
                series_uid=o.series_uid,
                canonical_id=o.canonical_id,
                obs_date=o.obs_date,
                period_label=o.period_label,
                value_raw=round(new_val, 6),
                vintage_date=o.vintage_date,
                official_release_date=o.official_release_date,
                is_provisional=o.is_provisional,
            )
        )
    return adjusted


def splice_series_backwards(
    primary_points: list[tuple[date, float]],
    historical_points: list[tuple[date, float]],
) -> list[tuple[date, float]]:
    """Backwards-chain an older discontinued series onto a newer primary series via overlap ratio.

    Preserves exact growth rates of `historical_points` prior to `primary_points`'s start date
    while keeping `primary_points` completely unaltered from its start date forward.
    """
    if not primary_points or not historical_points:
        return primary_points or historical_points

    p_map = dict(sorted(primary_points))
    h_map = dict(sorted(historical_points))
    p_start = min(p_map.keys())

    overlaps = sorted(set(p_map.keys()).intersection(h_map.keys()))
    if not overlaps:
        return sorted(p_map.items())

    anchor_dt = overlaps[0]
    h_anchor = h_map[anchor_dt]
    p_anchor = p_map[anchor_dt]

    merged = dict(p_map)
    if abs(h_anchor) > 1e-12 and (h_anchor * p_anchor) > 0:
        scale = p_anchor / h_anchor
        for dt, val in h_map.items():
            if dt < p_start:
                merged[dt] = round(val * scale, 6)
    else:
        shift = p_anchor - h_anchor
        for dt, val in h_map.items():
            if dt < p_start:
                merged[dt] = round(val + shift, 6)

    return sorted(merged.items())
