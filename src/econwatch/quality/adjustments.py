"""Silver-layer STL seasonal adjustment for NSA EM fallbacks and historical series splicing."""

from __future__ import annotations

from datetime import date

import numpy as np
from statsmodels.tsa.seasonal import STL

from econwatch.connectors.base import RawObservation


def apply_stl_seasonal_adjustment(
    observations: list[RawObservation],
    *,
    frequency: str,
) -> list[RawObservation]:
    """Seasonally adjust an NSA Monthly (`period=12`) or Quarterly (`period=4`) series via STL.

    Uses log-additive STL for strictly positive series (indexes, levels) and additive STL
    when values can be zero or negative. Requires at least 3 full seasonal cycles; otherwise
    returns observations unchanged.
    """
    period = 12 if frequency == "M" else (4 if frequency == "Q" else 0)
    if period == 0 or len(observations) < period * 3:
        return observations

    # Work on latest vintage per obs_date sorted chronologically
    ordered = sorted(observations, key=lambda o: (o.obs_date, o.vintage_date or date(1900, 1, 1)))
    by_date: dict[date, RawObservation] = {}
    for o in ordered:
        by_date[o.obs_date] = o

    dates_sorted = sorted(by_date.keys())
    if len(dates_sorted) < period * 3:
        return observations

    vals = np.array([by_date[d].value_raw for d in dates_sorted], dtype=float)
    use_log = bool(np.all(vals > 0.0))

    try:
        series_in = np.log(vals) if use_log else vals
        stl = STL(series_in, period=period, robust=True).fit()
        sa_in = series_in - stl.seasonal
        sa_vals = np.exp(sa_in) if use_log else sa_in
    except Exception:
        return observations

    sa_map = {d: float(v) for d, v in zip(dates_sorted, sa_vals) if np.isfinite(v)}
    adjusted: list[RawObservation] = []
    for o in ordered:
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
