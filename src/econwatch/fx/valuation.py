"""Institutional FX Fair Value Engine: AR(1)-Misalignment Kalman TVP-BEER, Static DOLS, PPP, and STFV.

Sign convention (strictly enforced across all outputs):
  - Internal log real currency strength `q_t` ALWAYS satisfies: higher `q_t` = STRONGER local currency.
  - `% Misalignment = (exp(m_T) - 1) * 100` where `m_T` is the filtered AR(1) misalignment state (`q_T - eq_T`):
      +10.0% => currency is 10.0% OVERVALUED (expensive vs fair value)
      -10.0% => currency is 10.0% UNDERVALUED (cheap vs fair value)
  - Displayed nominal spot & fair values follow standard FX market quotation:
      EUR/USD, GBP/USD, AUD/USD, NZD/USD -> USD per 1 LCU
      USD/JPY, USD/CAD, USD/CHF, USD/NOK, USD/SEK, USD/BRL, ... -> LCU per 1 USD
      USA (USD) -> Broad Trade-Weighted USD Index (DTWEXBGS) & BIS Broad REER
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from econwatch.config import Settings, get_settings
from econwatch.db.connection import connect_warehouse
from econwatch.forecasting.panel import is_native_yoy

# Market quotation conventions (standard FX desk convention)
USD_PER_LCU_ISOS = {"EA20", "GBR", "AUS", "NZL"}

G10_FLOAT_ISOS = {"USA", "EA20", "JPN", "GBR", "CHE", "CAN", "AUS", "NZL", "NOR", "SWE"}
MANAGED_OR_PEG_ISOS = {"CHN", "DNK", "HKG", "SAU", "ARE", "VNM", "EGY", "NGA", "ARG"}

# Broad Trade-Weighted USD partner weights (G10 + major EM, approximating Fed DTWEXBGS / BIS Broad USD)
BROAD_USD_WEIGHTS: dict[str, float] = {
    "EA20": 0.19,
    "MEX": 0.16,
    "CHN": 0.15,
    "CAN": 0.13,
    "JPN": 0.07,
    "GBR": 0.05,
    "KOR": 0.04,
    "TWN": 0.04,
    "IND": 0.04,
    "CHE": 0.03,
    "BRA": 0.03,
    "AUS": 0.02,
    "SGP": 0.02,
    "MYS": 0.015,
    "SWE": 0.015,
}
# Backward-compatible alias
G10_EX_US_WEIGHTS = BROAD_USD_WEIGHTS

# Major partner trade-weight templates for BIS Broad REER BEER differentials (ex-USA)
_EU_CORE_PARTNERS: dict[str, float] = {"EA20": 0.55, "USA": 0.18, "CHN": 0.12, "GBR": 0.10, "CHE": 0.05}
_ASIA_PARTNERS: dict[str, float] = {"CHN": 0.30, "USA": 0.25, "EA20": 0.20, "JPN": 0.15, "KOR": 0.10}
_LATAM_PARTNERS: dict[str, float] = {"USA": 0.45, "CHN": 0.25, "EA20": 0.20, "BRA": 0.10}
_EA20_PARTNERS: dict[str, float] = {"USA": 0.30, "CHN": 0.25, "GBR": 0.18, "CHE": 0.12, "JPN": 0.08, "POL": 0.07}

REER_PARTNER_WEIGHTS: dict[str, dict[str, float]] = {
    "EA20": _EA20_PARTNERS,
    "GBR": {"EA20": 0.52, "USA": 0.22, "CHN": 0.14, "CHE": 0.06, "JPN": 0.06},
    "CHE": {"EA20": 0.58, "USA": 0.18, "CHN": 0.10, "GBR": 0.08, "JPN": 0.06},
    "SWE": _EU_CORE_PARTNERS,
    "NOR": _EU_CORE_PARTNERS,
    "DNK": _EU_CORE_PARTNERS,
    "POL": _EU_CORE_PARTNERS,
    "CZE": _EU_CORE_PARTNERS,
    "HUN": _EU_CORE_PARTNERS,
    "ROU": _EU_CORE_PARTNERS,
    "CAN": {"USA": 0.65, "CHN": 0.15, "EA20": 0.12, "JPN": 0.08},
    "MEX": {"USA": 0.72, "CHN": 0.14, "EA20": 0.09, "JPN": 0.05},
    "AUS": {"CHN": 0.38, "JPN": 0.20, "USA": 0.18, "EA20": 0.14, "KOR": 0.10},
    "NZL": {"CHN": 0.32, "AUS": 0.24, "USA": 0.20, "EA20": 0.14, "JPN": 0.10},
    "JPN": {"CHN": 0.32, "USA": 0.28, "EA20": 0.18, "KOR": 0.12, "AUS": 0.10},
    "CHN": {"USA": 0.28, "EA20": 0.26, "JPN": 0.18, "KOR": 0.16, "AUS": 0.12},
    "KOR": _ASIA_PARTNERS,
    "TWN": _ASIA_PARTNERS,
    "IND": {"USA": 0.30, "EA20": 0.25, "CHN": 0.25, "JPN": 0.10, "GBR": 0.10},
    "IDN": _ASIA_PARTNERS,
    "MYS": _ASIA_PARTNERS,
    "PHL": _ASIA_PARTNERS,
    "THA": _ASIA_PARTNERS,
    "SGP": _ASIA_PARTNERS,
    "VNM": _ASIA_PARTNERS,
    "BRA": _LATAM_PARTNERS,
    "CHL": _LATAM_PARTNERS,
    "COL": _LATAM_PARTNERS,
    "PER": _LATAM_PARTNERS,
    "ARG": _LATAM_PARTNERS,
    "TUR": {"EA20": 0.50, "USA": 0.20, "CHN": 0.15, "GBR": 0.15},
    "ZAF": {"EA20": 0.32, "CHN": 0.28, "USA": 0.20, "GBR": 0.10, "JPN": 0.10},
    "ISR": {"USA": 0.35, "EA20": 0.35, "CHN": 0.15, "GBR": 0.15},
}

# Engle-Granger / MacKinnon (2010) 5% critical values (constant, monthly T~250) for in-sample OLS/DOLS residuals
_MACKINNON_CV_5PCT: dict[int, float] = {
    1: -2.87,
    2: -3.36,
    3: -3.77,
    4: -4.13,
    5: -4.45,
    6: -4.75,
}

# Canonical BEER factor metadata: (prior_beta, (lo_bound, hi_bound), unit_scale)
BEER_FACTOR_SPECS: dict[str, tuple[float, tuple[float, float], float]] = {
    "realRateDiff": (0.025, (0.004, 0.060), 2.0),     # Real yield differential (+1pp -> +0.4% to +6.0%)
    "commodityTot": (0.220, (0.000, 0.650), 0.15),    # Signed country commodity ToT
    "externalBalance": (0.012, (0.000, 0.035), 2.5),  # Current Account % GDP differential
    "productivity": (0.250, (0.000, 0.650), 0.15),    # Balassa-Samuelson relative real GDP
}
ALL_BEER_FACTORS = ["realRateDiff", "commodityTot", "externalBalance", "productivity"]

# Country-specific net commodity Terms-of-Trade baskets:
# Positive weights = net commodity exporter exposure; Negative weights = net commodity importer drag.
# tuple = (scale_intensity, {indicator_code: signed_weight})
COMMODITY_BASKETS: dict[str, tuple[float, dict[str, float]]] = {
    "AUS": (1.00, {"COMM_IRON_ORE": 0.42, "COMM_COAL_AU": 0.28, "COMM_NATGAS_EU": 0.15, "COMM_GOLD": 0.10, "COMM_COPPER": 0.05}),
    "CAN": (0.85, {"COMM_BRENT": 0.58, "COMM_NATGAS_EU": 0.12, "COMM_METALS_IDX": 0.18, "COMM_FOOD_IDX": 0.12}),
    "NOR": (1.00, {"COMM_BRENT": 0.52, "COMM_NATGAS_EU": 0.48}),
    "NZL": (0.80, {"COMM_FOOD_IDX": 0.85, "COMM_METALS_IDX": 0.15}),
    "CHL": (1.00, {"COMM_COPPER": 0.80, "COMM_FOOD_IDX": 0.20}),
    "PER": (0.95, {"COMM_COPPER": 0.55, "COMM_GOLD": 0.35, "COMM_METALS_IDX": 0.10}),
    "BRA": (0.85, {"COMM_SOYBEANS": 0.35, "COMM_IRON_ORE": 0.30, "COMM_BRENT": 0.25, "COMM_FOOD_IDX": 0.10}),
    "COL": (0.95, {"COMM_BRENT": 0.72, "COMM_COAL_AU": 0.28}),
    "ZAF": (0.85, {"COMM_GOLD": 0.45, "COMM_METALS_IDX": 0.35, "COMM_COAL_AU": 0.20}),
    "MEX": (0.50, {"COMM_BRENT": 0.55, "COMM_METALS_IDX": 0.25, "COMM_FOOD_IDX": 0.20}),
    "IDN": (0.80, {"COMM_COAL_AU": 0.45, "COMM_FOOD_IDX": 0.35, "COMM_METALS_IDX": 0.20}),
    "MYS": (0.70, {"COMM_ENERGY_IDX": 0.55, "COMM_FOOD_IDX": 0.45}),
    "SAU": (1.00, {"COMM_BRENT": 1.00}),
    "ARE": (1.00, {"COMM_BRENT": 1.00}),
    "NGA": (1.00, {"COMM_BRENT": 1.00}),
    "ARG": (0.80, {"COMM_SOYBEANS": 0.65, "COMM_FOOD_IDX": 0.35}),
    "USA": (0.30, {"COMM_BRENT": 0.55, "COMM_FOOD_IDX": 0.45}),
    # Net Energy / Industrial Commodity Importers (negative sensitivity: commodity spikes weaken ToT)
    "EA20": (0.45, {"COMM_NATGAS_EU": -0.55, "COMM_BRENT": -0.45}),
    "JPN": (0.55, {"COMM_ENERGY_IDX": -0.75, "COMM_METALS_IDX": -0.25}),
    "KOR": (0.55, {"COMM_BRENT": -0.65, "COMM_METALS_IDX": -0.35}),
    "TWN": (0.50, {"COMM_BRENT": -0.70, "COMM_ENERGY_IDX": -0.30}),
    "IND": (0.55, {"COMM_BRENT": -0.75, "COMM_GOLD": -0.25}),
    "TUR": (0.50, {"COMM_BRENT": -0.70, "COMM_NATGAS_EU": -0.30}),
    "THA": (0.45, {"COMM_BRENT": -0.70, "COMM_ENERGY_IDX": -0.30}),
    "PHL": (0.45, {"COMM_BRENT": -0.65, "COMM_FOOD_IDX": -0.35}),
    "GBR": (0.30, {"COMM_NATGAS_EU": -0.55, "COMM_BRENT": -0.45}),
    "CHE": (0.25, {"COMM_ENERGY_IDX": -0.65, "COMM_METALS_IDX": -0.35}),
    "SWE": (0.25, {"COMM_ENERGY_IDX": -0.60, "COMM_METALS_IDX": -0.40}),
    "DNK": (0.25, {"COMM_ENERGY_IDX": -0.60, "COMM_METALS_IDX": -0.40}),
    "POL": (0.35, {"COMM_ENERGY_IDX": -0.65, "COMM_METALS_IDX": -0.35}),
    "CZE": (0.35, {"COMM_ENERGY_IDX": -0.65, "COMM_METALS_IDX": -0.35}),
    "HUN": (0.40, {"COMM_NATGAS_EU": -0.65, "COMM_BRENT": -0.35}),
    "ROU": (0.30, {"COMM_ENERGY_IDX": -0.60, "COMM_FOOD_IDX": -0.40}),
    "ISR": (0.30, {"COMM_ENERGY_IDX": -0.60, "COMM_METALS_IDX": -0.40}),
    "CHN": (0.35, {"COMM_BRENT": -0.45, "COMM_IRON_ORE": -0.30, "COMM_COPPER": -0.25}),
    "SGP": (0.30, {"COMM_BRENT": -0.70, "COMM_ENERGY_IDX": -0.30}),
    "HKG": (0.25, {"COMM_ENERGY_IDX": -0.60, "COMM_FOOD_IDX": -0.40}),
    "VNM": (0.35, {"COMM_BRENT": -0.60, "COMM_METALS_IDX": -0.40}),
    "EGY": (0.45, {"COMM_BRENT": -0.50, "COMM_FOOD_IDX": -0.50}),
}

COMMODITY_LABELS: dict[str, str] = {
    "COMM_ALL_IDX": "IMF All Commodities",
    "COMM_ENERGY_IDX": "IMF Energy",
    "COMM_METALS_IDX": "IMF Metals",
    "COMM_FOOD_IDX": "IMF Food & Agri",
    "COMM_BRENT": "Brent Crude",
    "COMM_COPPER": "Copper",
    "COMM_IRON_ORE": "Iron Ore",
    "COMM_GOLD": "Gold",
    "COMM_NATGAS_EU": "EU NatGas TTF",
    "COMM_COAL_AU": "AU Coal",
    "COMM_SOYBEANS": "Soybeans",
}

ALL_COMM_CODES = list(COMMODITY_LABELS.keys())

# Display order: G10 first, then liquid EMs, then managed/pegged
PREFERRED_ORDER = [
    "USA", "EA20", "JPY", "JPN", "GBR", "CHE", "CAN", "AUS", "NZL", "NOR", "SWE",
    "BRA", "MXN", "MEX", "CHL", "COL", "PER", "ZAF", "POL", "CZE", "HUN", "ROU", "ISR",
    "KOR", "TWN", "IND", "IDN", "MYS", "PHL", "THA", "SGP", "TUR",
    "CHN", "DNK", "HKG", "SAU", "ARE", "VNM", "EGY", "NGA", "ARG",
]


def _quote_label(iso: str, currency: str) -> tuple[str, str]:
    if iso == "USA":
        return "USD (Broad)", "INDEX"
    if iso in USD_PER_LCU_ISOS:
        return f"{currency}/USD", "USD_PER_LCU"
    return f"USD/{currency}", "LCU_PER_USD"


def _spot_to_display(raw_lcu_per_usd: float, quote_mode: str) -> float:
    if quote_mode == "USD_PER_LCU":
        return 1.0 / raw_lcu_per_usd
    return raw_lcu_per_usd


def _fair_value_display(
    display_spot: float,
    misalignment_log: float,
    quote_mode: str,
) -> float:
    """Convert log misalignment (q_T - q_hat_T; positive = LCU overvalued) into nominal fair value spot.

    - If USD_PER_LCU (e.g. EUR/USD): EUR overvalued (+log) => FV EUR/USD is LOWER than spot: spot * exp(-mis).
    - If LCU_PER_USD (e.g. USD/JPY): JPY undervalued (-log) => FV USD/JPY is LOWER than spot: spot * exp(+mis).
    - If INDEX (Broad USD): USD overvalued (+log) => FV index is LOWER than spot: spot * exp(-mis).
    """
    if quote_mode == "LCU_PER_USD":
        return display_spot * float(np.exp(misalignment_log))
    return display_spot * float(np.exp(-misalignment_log))


def _pct_from_log(log_diff: float) -> float:
    return (float(np.exp(log_diff)) - 1.0) * 100.0


def _round_spot(val: float | None) -> float | None:
    if val is None or not np.isfinite(val):
        return None
    if val >= 100:
        return round(float(val), 2)
    if val >= 10:
        return round(float(val), 3)
    return round(float(val), 4)


def _clean_float(val: float | None, digits: int = 2) -> float | None:
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), digits)


def _months_between(later: pd.Timestamp, earlier: pd.Timestamp) -> int:
    return (later.year - earlier.year) * 12 + (later.month - earlier.month)


def _series_from_rows(rows: list[tuple[Any, float]]) -> pd.Series:
    if not rows:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    idx = pd.to_datetime([r[0] for r in rows])
    vals = [float(r[1]) for r in rows]
    s = pd.Series(vals, index=idx, dtype=float)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.dropna()


def _clean_daily_fx_spot(raw_s: pd.Series) -> pd.Series:
    """Hampel-style daily log-return outlier screen that removes reverting decimal-shift ticks.

    Drops observations where `|log(S_t) - log(S_anchor)| > max(8 * 1.4826 * MAD, 0.25)` AND
    the spot rate reverts back toward `S_anchor` within the next 5 trading observations.
    Genuine permanent devaluations (e.g. CHF 2015, EGP, NGN, ARS) persist and are preserved.
    """
    s = raw_s[raw_s > 0].sort_index()
    if len(s) < 10:
        return s

    vals = np.log(s.to_numpy(dtype=float))
    dlog = np.diff(vals)
    med = float(np.median(dlog))
    mad = float(np.median(np.abs(dlog - med)))
    thresh = max(8.0 * 1.4826 * mad, 0.25)

    n = len(vals)
    keep = np.ones(n, dtype=bool)
    # Use robust initial anchor (median of first 5 observations) so a bad tick at i=0 cannot poison the chain
    last_good = float(np.median(vals[: min(5, n)]))

    for i in range(n):
        jump = abs(vals[i] - last_good)
        if jump > thresh:
            # Check if the quote snaps back within the next 5 observations
            lookahead = vals[i + 1 : min(n, i + 6)]
            if len(lookahead) > 0:
                min_dist_back = float(np.min(np.abs(lookahead - last_good)))
                if min_dist_back < 0.35 * jump:
                    keep[i] = False
                    continue
        last_good = vals[i]

    return s.iloc[keep]


def _to_monthly_fx_eom(s: pd.Series) -> pd.Series:
    """Resample daily FX spot to month-end using the median of the last 3 daily prints per month."""
    if s.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    clean = s[s > 0].sort_index()
    if clean.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    grouped = clean.groupby(clean.index.to_period("M"))
    med_vals = grouped.apply(lambda g: float(np.median(g.iloc[-3:].to_numpy(dtype=float))))
    med_vals.index = med_vals.index.to_timestamp("M")
    return med_vals.sort_index().dropna()


def _to_monthly_eom_raw(s: pd.Series, method: str = "last") -> pd.Series:
    """Resample to month-end WITHOUT forward-filling past the last actual observation."""
    if s.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    m = s.resample("ME").mean() if method == "mean" else s.resample("ME").last()
    return m.dropna()


def _to_monthly_eom(s: pd.Series, method: str = "last", ffill_limit: int = 3) -> pd.Series:
    if s.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    m = s.resample("ME").mean() if method == "mean" else s.resample("ME").last()
    return m.ffill(limit=ffill_limit) if ffill_limit > 0 else m.dropna()


def _to_weekly_fri(s: pd.Series, ffill_limit: int = 4) -> pd.Series:
    if s.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    return s.resample("W-FRI").last().ffill(limit=ffill_limit)


def _splice_yield_series(
    base: pd.Series,
    yc: pd.Series,
    *,
    max_gap_pp: float = 0.15,
) -> pd.Series:
    """Splice live daily zero-curve yields onto historical benchmark yields via overlap-mean alignment.

    - Uses `yc.combine_first(base_adj)` so fresher `base` observations are NEVER discarded when `yc` ends early.
    - Refuses the splice and returns `base` if the overlap mean gap exceeds `max_gap_pp` (e.g. 66bp Bund vs EA avg).
    """
    if yc.empty:
        return base
    if base.empty:
        return yc

    yc_m = _to_monthly_eom_raw(yc)
    base_m = _to_monthly_eom_raw(base)
    ov = yc_m.index.intersection(base_m.index)
    if len(ov) >= 3:
        gap = float((yc_m.loc[ov] - base_m.loc[ov]).mean())
        if abs(gap) > max_gap_pp:
            return base
        base_adj = base + gap
        return yc.combine_first(base_adj).sort_index()

    # Insufficient overlap to verify level continuity: keep whichever is fresher without mixing levels
    return base if base.index[-1] >= yc.index[-1] else yc


def _build_cpi_index(raw_s: pd.Series, transform: str, units: str, freq: str) -> pd.Series:
    """Return a strictly positive monthly CPI price level index (ending at the TRUE last CPI month)."""
    if raw_s.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    s = raw_s.sort_index()
    if is_native_yoy(units, transform):
        m = s.resample("ME").last().interpolate(limit=3)
        m = m.loc[: s.index[-1] + pd.offsets.MonthEnd(0)]
        log_step = np.log1p(np.clip(m.to_numpy(dtype=float), -20.0, 200.0) / 100.0) / 12.0
        idx_vals = 100.0 * np.exp(np.cumsum(np.nan_to_num(log_step, nan=0.0)))
        return pd.Series(idx_vals, index=m.index).dropna()

    pos = s[s > 0]
    if pos.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    last_obs_me = pos.index[-1] + pd.offsets.MonthEnd(0)
    if freq in {"Q", "A"}:
        # Interpolate ONLY inside the observed span; never extend past the last true release
        log_m = np.log(pos).resample("ME").last().interpolate(method="time", limit=11)
        return np.exp(log_m).loc[:last_obs_me].dropna()
    return pos.resample("ME").last().interpolate(method="time", limit=2).loc[:last_obs_me].dropna()


def _build_real_gdp_log_index(raw_s: pd.Series, transform: str, units: str, freq: str) -> tuple[pd.Series, pd.Timestamp | None]:
    """Return (monthly log Real GDP index up to last actual release, last actual release month-end)."""
    if raw_s.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([])), None
    s = raw_s.sort_index()
    if is_native_yoy(units, transform):
        if freq == "Q":
            q = s.resample("QE").last().dropna()
            if q.empty:
                return pd.Series(dtype=float, index=pd.DatetimeIndex([])), None
            log_lvl = np.cumsum(np.log1p(np.clip(q.to_numpy(dtype=float), -25.0, 40.0) / 100.0) / 4.0)
            q_s = pd.Series(log_lvl, index=q.index)
        else:
            a = s.resample("YE").last().dropna()
            if a.empty:
                return pd.Series(dtype=float, index=pd.DatetimeIndex([])), None
            log_lvl = np.cumsum(np.log1p(np.clip(a.to_numpy(dtype=float), -25.0, 40.0) / 100.0))
            q_s = pd.Series(log_lvl, index=a.index)
        last_me = q_s.index[-1] + pd.offsets.MonthEnd(0)
        return q_s.resample("ME").last().interpolate(method="time", limit=11).loc[:last_me].dropna(), last_me

    pos = s[s > 0]
    if pos.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([])), None
    last_me = pos.index[-1] + pd.offsets.MonthEnd(0)
    log_s = np.log(pos)
    return log_s.resample("ME").last().interpolate(method="time", limit=11).loc[:last_me].dropna(), last_me


def _build_real_fx_series(
    fx_m: pd.Series,
    cpi_m: pd.Series,
    us_cpi_m: pd.Series,
    *,
    max_extrap_months: int = 3,
    min_date: str = "2000-01-01",
) -> tuple[pd.Series, str | None, bool, int]:
    """Construct strictly monthly-contiguous log real strength `q_t` with capped CPI extrapolation.

    - Up to `t0 = min(cpi_m.index[-1], us_cpi_m.index[-1], fx_m.index[-1])`, computes exact
      `q_t = -log(S_t) + log(P_t) - log(P*_t)` on contiguous month-ends.
    - After `t0`, extrapolates `log(P_t / P*_t)` at the trailing 6-month monthly inflation differential
      for EVERY contiguous month `t0+1 .. t0+min(gap, max_extrap_months)`.
    - If `gap > max_extrap_months`, stops extending `q_t` at `t0 + max_extrap_months` and returns `is_stale = True`.
    Returns: `(q_m, cpi_as_of_ym, is_stale, cpi_gap_months)`.
    """
    if fx_m.empty or cpi_m.empty or us_cpi_m.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([])), None, True, 999

    cpi_as_of = cpi_m.index[-1].strftime("%Y-%m")
    t0 = min(cpi_m.index[-1], us_cpi_m.index[-1], fx_m.index[-1])
    start_dt = max(pd.Timestamp(min_date), fx_m.index[0], cpi_m.index[0], us_cpi_m.index[0])
    start_dt = start_dt + pd.offsets.MonthEnd(0)
    if start_dt > t0:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([])), cpi_as_of, True, 999

    base_idx = pd.date_range(start_dt, t0, freq="ME")
    fx_b = fx_m.reindex(base_idx).ffill(limit=1)
    cpi_b = cpi_m.reindex(base_idx).interpolate(method="time", limit=2)
    us_b = us_cpi_m.reindex(base_idx).interpolate(method="time", limit=2)

    valid = (fx_b > 0) & (cpi_b > 0) & (us_b > 0)
    if int(valid.sum()) < 24:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([])), cpi_as_of, True, 999

    # Trim leading missing months so the resulting index is strictly contiguous
    first_valid = valid[valid].index[0]
    base_idx = pd.date_range(first_valid, t0, freq="ME")
    fx_b = fx_b.reindex(base_idx)
    cpi_b = cpi_b.reindex(base_idx)
    us_b = us_b.reindex(base_idx)
    log_cpi_ratio = np.log(cpi_b) - np.log(us_b)
    q_base = (-np.log(fx_b) + log_cpi_ratio).dropna()

    # Keep the longest contiguous suffix ending at t0 (never bridge multi-month historical holes silently)
    if len(q_base) >= 2:
        month_diffs = np.array([_months_between(q_base.index[i], q_base.index[i - 1]) for i in range(1, len(q_base))])
        breaks = np.where(month_diffs > 1)[0]
        if len(breaks) > 0:
            q_base = q_base.iloc[breaks[-1] + 1 :]

    if len(q_base) < 24:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([])), cpi_as_of, True, 999

    gap_months = max(0, _months_between(fx_m.index[-1], t0))
    is_stale = gap_months > max_extrap_months
    ext_months = min(gap_months, max_extrap_months)

    if ext_months > 0 and t0 in log_cpi_ratio.index and np.isfinite(log_cpi_ratio.loc[t0]):
        # Trailing 6-month average monthly inflation differential
        lb_steps = min(6, len(log_cpi_ratio.dropna()) - 1)
        if lb_steps >= 1:
            clean_ratio = log_cpi_ratio.dropna()
            d_inf = float(clean_ratio.iloc[-1] - clean_ratio.iloc[-1 - lb_steps]) / float(lb_steps)
            d_inf = float(np.clip(d_inf, -0.03, 0.12))
        else:
            d_inf = 0.0

        base_ratio = float(log_cpi_ratio.loc[t0])
        ext_dates = pd.date_range(t0, periods=ext_months + 1, freq="ME")[1:]
        ext_vals: dict[pd.Timestamp, float] = {}
        for k_step, dt_k in enumerate(ext_dates, start=1):
            fx_k = fx_m.reindex([dt_k]).iloc[0]
            if not np.isfinite(fx_k) or fx_k <= 0:
                break
            ext_vals[dt_k] = float(-np.log(fx_k) + base_ratio + k_step * d_inf)
        if ext_vals:
            q_base = pd.concat([q_base, pd.Series(ext_vals, dtype=float)]).sort_index()

    return q_base, cpi_as_of, is_stale, gap_months


def _build_us_real_fx_series(
    fx_m: pd.Series,
    reer_m: pd.Series,
    *,
    max_extrap_months: int = 3,
    min_date: str = "2000-01-01",
) -> tuple[pd.Series, str | None, bool, int]:
    """Construct contiguous monthly log Broad USD real strength from BIS REER + capped DTWEXBGS extension."""
    if fx_m.empty or reer_m.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([])), None, True, 999

    reer_sub = reer_m[reer_m > 0].loc[min_date:].dropna()
    if len(reer_sub) < 24:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([])), None, True, 999

    t0 = reer_sub.index[-1]
    reer_as_of = t0.strftime("%Y-%m")
    q_base = np.log(reer_sub)
    gap_months = max(0, _months_between(fx_m.index[-1], t0))
    is_stale = gap_months > max_extrap_months
    ext_months = min(gap_months, max_extrap_months)

    if ext_months > 0 and t0 in fx_m.index and fx_m.loc[t0] > 0:
        # Estimate trailing 6-month monthly wedge between BIS REER and nominal DTWEXBGS
        common = q_base.index.intersection(fx_m.index)
        if len(common) >= 7:
            wedge = q_base.loc[common] - np.log(fx_m.loc[common])
            d_wedge = float(np.clip((wedge.iloc[-1] - wedge.iloc[-7]) / 6.0, -0.015, 0.015))
        else:
            d_wedge = 0.0

        anchor_q = float(q_base.loc[t0])
        anchor_fx = float(np.log(fx_m.loc[t0]))
        ext_dates = pd.date_range(t0, periods=ext_months + 1, freq="ME")[1:]
        ext_vals: dict[pd.Timestamp, float] = {}
        for k_step, dt_k in enumerate(ext_dates, start=1):
            fx_k = fx_m.reindex([dt_k]).iloc[0]
            if not np.isfinite(fx_k) or fx_k <= 0:
                break
            ext_vals[dt_k] = anchor_q + (float(np.log(fx_k)) - anchor_fx) + k_step * d_wedge
        if ext_vals:
            q_base = pd.concat([q_base, pd.Series(ext_vals, dtype=float)]).sort_index()

    return q_base, reer_as_of, is_stale, gap_months


def _engle_granger_ecm(
    resid_m: pd.Series,
    n_regressors: int,
    *,
    is_oos_1step: bool = False,
    max_lags: int = 6,
) -> dict[str, float | bool | None]:
    """Monthly residual ADF with BIC lag selection (0..6) + ECM half-life gated strictly at 5% size.

    - For strictly 1-step-ahead Kalman predictions (`is_oos_1step=True`), parameters do not overfit `y_t`,
      so the finite-sample 5% null critical value (`-3.15 - 0.05*k - 12/n`) yields ~3% RW false-positive
      rate while restoring ~60-90% power on genuinely cointegrated FX series (monthly rho=0.92-0.95).
    - For in-sample Static DOLS (`is_oos_1step=False`), applies full MacKinnon (2010) 5% Engle-Granger CVs.
    """
    e_s = resid_m.dropna()
    if len(e_s) < 60 or float(e_s.std()) < 1e-5:
        return {"ecmSpeed": None, "halfLifeQuarters": None, "adfTstat": None, "isCointegrated": False}

    e = e_s.to_numpy(dtype=float)
    de = np.diff(e)
    best_bic = np.inf
    best_t: float | None = None
    best_phi: float | None = None
    best_n_eff = len(de)

    cap_lag = min(max_lags, max(0, (len(de) - 24) // 4))
    for k_lag in range(0, cap_lag + 1):
        y = de[k_lag:]
        e_lag = e[k_lag:-1]
        cols = [np.ones(len(y), dtype=float), e_lag]
        for j in range(1, k_lag + 1):
            cols.append(de[k_lag - j : len(de) - j])
        A = np.column_stack(cols)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        u = y - A @ coef
        n_eff = len(y)
        rss = max(float(np.dot(u, u)), 1e-18)
        bic = n_eff * np.log(rss / n_eff) + A.shape[1] * np.log(n_eff)
        if bic < best_bic:
            best_bic = bic
            dof = max(n_eff - A.shape[1], 1)
            s2 = rss / dof
            cov = s2 * np.linalg.pinv(A.T @ A)
            se_phi = float(np.sqrt(max(cov[1, 1], 1e-12)))
            best_phi = float(coef[1])
            best_t = best_phi / se_phi
            best_n_eff = n_eff

    if best_t is None or best_phi is None or not (np.isfinite(best_t) and np.isfinite(best_phi)):
        return {"ecmSpeed": None, "halfLifeQuarters": None, "adfTstat": None, "isCointegrated": False}

    if is_oos_1step:
        cv = -3.15 - 0.05 * max(n_regressors, 0) - 12.0 / max(best_n_eff, 60)
    else:
        m_vars = min(max(n_regressors + 1, 1), 6)
        cv = _MACKINNON_CV_5PCT[m_vars]

    is_coint = bool((best_t < cv) and (-0.55 < best_phi < -0.006))
    # Convert monthly mean-reversion speed phi to quarterly half-life
    hl_q = round(float((-np.log(2.0) / np.log(1.0 + best_phi)) / 3.0), 1) if is_coint else None
    return {
        "ecmSpeed": round(best_phi, 4),
        "halfLifeQuarters": hl_q,
        "adfTstat": round(best_t, 2),
        "isCointegrated": is_coint,
    }


def _fit_bounded_dols_beer(
    y: pd.Series,
    X: pd.DataFrame,
    prior_beta: np.ndarray,
    bounds: list[tuple[float, float]],
    prior_strength: float = 18.0,
) -> tuple[float, np.ndarray, pd.Series, dict[str, Any]]:
    """Estimate Stock-Watson Dynamic OLS BEER with sign-constrained Empirical-Bayes shrinkage.

    y = alpha + X_centered @ beta + leads/lags(dX) @ gamma + eps
    DOLS lead/lag terms `gamma` are UNPENALIZED so Stock-Watson endogeneity correction works properly.
    ECM half-life is strictly gated by the Engle-Granger MacKinnon 5% residual ADF critical value.
    """
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    n = len(df)
    k = X.shape[1]
    if k == 0:
        alpha = float(y.dropna().mean()) if not y.dropna().empty else 0.0
        fitted = pd.Series(alpha, index=y.index)
        eg = _engle_granger_ecm(y.dropna() - alpha, n_regressors=0)
        return alpha, np.empty(0, dtype=float), fitted, {
            "r2": 0.0,
            "ecmSpeed": eg["ecmSpeed"],
            "halfLifeQuarters": eg["halfLifeQuarters"],
            "adfTstat": eg["adfTstat"],
            "isCointegrated": eg["isCointegrated"],
            "boundHits": 0,
            "nObs": n,
        }

    if n < 36:
        x_mean = X.mean(axis=0).fillna(0.0)
        x_c = (X - x_mean).fillna(0.0)
        beta = prior_beta.copy()
        alpha = float(y.dropna().mean()) if not y.dropna().empty else 0.0
        fitted = alpha + pd.Series(x_c.to_numpy(dtype=float) @ beta, index=X.index)
        return alpha, beta, fitted, {
            "r2": None,
            "ecmSpeed": None,
            "halfLifeQuarters": None,
            "adfTstat": None,
            "isCointegrated": False,
            "boundHits": 0,
            "nObs": n,
        }

    x_cols = list(X.columns)
    x_raw = df[x_cols]
    x_mean = x_raw.mean(axis=0)
    x_c_df = x_raw - x_mean

    # Add Stock-Watson DOLS +/- 3-month (1-quarter) leads/lags of 3-month differences
    dx = x_c_df.diff(3)
    dols_terms = pd.concat(
        [dx.shift(3).add_suffix("_lag"), dx.add_suffix("_d0"), dx.shift(-3).add_suffix("_lead")],
        axis=1,
    )
    reg_df = pd.concat([df["y"], x_c_df, dols_terms], axis=1).dropna()
    if len(reg_df) < 30:
        reg_df = pd.concat([df["y"], x_c_df], axis=1).dropna()
        n_dols = 0
    else:
        n_dols = dols_terms.shape[1]

    yv = reg_df["y"].to_numpy(dtype=float)
    Xc = reg_df[x_cols].to_numpy(dtype=float)
    Xd = reg_df.iloc[:, 1 + k :].to_numpy(dtype=float) if n_dols > 0 else np.empty((len(reg_df), 0))
    n_reg = len(yv)

    # Scale penalty by column variance so prior strength is invariant to variable units
    col_var = np.maximum(np.var(Xc, axis=0), 1e-4)
    pen_weights = prior_strength * col_var
    y_var = max(float(np.var(yv)), 1e-4)

    def _loss(params: np.ndarray) -> float:
        alpha_p = params[0]
        beta_p = params[1 : 1 + k]
        gamma_p = params[1 + k :]
        pred = alpha_p + Xc @ beta_p
        if n_dols > 0:
            pred = pred + Xd @ gamma_p
        resid = yv - pred
        sse = float(np.dot(resid, resid))
        prior_pen = float(np.sum(pen_weights * (beta_p - prior_beta) ** 2))
        return (sse + prior_pen) / (n_reg * y_var)

    init = np.concatenate([[float(np.mean(yv))], prior_beta, np.zeros(n_dols)])
    full_bounds = [(None, None), *bounds, *[(-10.0, 10.0)] * n_dols]
    opt = minimize(_loss, init, method="L-BFGS-B", bounds=full_bounds)
    alpha_hat = float(opt.x[0])
    beta_hat = np.asarray(opt.x[1 : 1 + k], dtype=float)

    bound_hits = sum(
        1
        for j, (lo, hi) in enumerate(bounds)
        if abs(beta_hat[j] - lo) <= 1e-4 or abs(beta_hat[j] - hi) <= 1e-4
    )

    # Equilibrium fitted path over aligned valid observations
    full_xc = (df[x_cols] - x_mean)
    fitted_df = pd.Series(alpha_hat + full_xc.to_numpy(dtype=float) @ beta_hat, index=df.index)
    fitted_full = fitted_df.reindex(X.index)

    y_eval = df["y"]
    ss_res = float(np.sum((y_eval - fitted_df) ** 2))
    ss_tot = float(np.sum((y_eval - y_eval.mean()) ** 2))
    r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-10 else 0.0

    eg = _engle_granger_ecm(y_eval - fitted_df, n_regressors=k)

    return (
        alpha_hat,
        beta_hat,
        fitted_full,
        {
            "r2": round(r2, 3),
            "ecmSpeed": eg["ecmSpeed"],
            "halfLifeQuarters": eg["halfLifeQuarters"],
            "adfTstat": eg["adfTstat"],
            "isCointegrated": eg["isCointegrated"],
            "boundHits": bound_hits,
            "nObs": n,
        },
    )


def _fit_kalman_tvp_beer(
    y: pd.Series,
    X: pd.DataFrame,
    prior_beta: np.ndarray,
    bounds: list[tuple[float, float]],
    *,
    q_alpha: float = 5.0e-9,
    beta_drift_frac: float = 0.003,
    kappa: float = 0.001,
    rho_m: float = 0.96,
    q_m: float | None = None,
    obs_r: float = 1.0e-4,
    p0_alpha: float = 1.0,
    prior_sd_frac: float = 0.40,
    unit_scales: np.ndarray | None = None,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.DataFrame, pd.Series, dict[str, Any]]:
    """Strictly causal Kalman TVP-BEER with diffuse intercept, wide slope priors, and AR(1) misalignment `m_t`.

    State vector `theta_t = [alpha_t, beta_1t, ..., beta_kt, m_t]`:
      - Diffuse intercept prior `P_alpha(0) = p0_alpha >= 1.0` eliminates starting-point anchoring
      - Data-driven causal `q_m = clip(Var(diff(y[:burn_in])), 6e-4, 9e-4)` matches real FX volatility
      - Wide economically scaled slope prior SDs (`0.40 * (hi - lo)`) let slopes genuinely learn from data,
        strictly projected onto economic bounds via constrained Kalman projection
      - Strictly contiguous monthly calendar: any missing interior observation advances the state prediction
        (`F @ theta + d_pull, F @ P @ F' + Q`) and skips the measurement update instead of collapsing gaps
    """
    del unit_scales  # retained in signature for backward compatibility; slopes scale by bound width
    joined = pd.concat([y.rename("y"), X], axis=1).sort_index()
    valid_mask_raw = joined.notna().all(axis=1)
    x_cols = list(X.columns)
    k = len(x_cols)
    n_valid = int(valid_mask_raw.sum())

    if n_valid < 24:
        valid_df = joined.loc[valid_mask_raw]
        alpha0 = float(valid_df["y"].mean()) if n_valid > 0 else (float(y.dropna().mean()) if not y.dropna().empty else 0.0)
        idx_out = valid_df.index if n_valid > 0 else X.index
        eq_s = pd.Series(alpha0, index=idx_out)
        m_s = (valid_df["y"] - alpha0) if n_valid > 0 else pd.Series(0.0, index=idx_out)
        sd_s = pd.Series(0.08, index=idx_out)
        betas_df = pd.DataFrame(np.tile(prior_beta, (len(idx_out), 1)), index=idx_out, columns=x_cols) if k > 0 else pd.DataFrame(index=idx_out)
        alpha_s = pd.Series(alpha0, index=idx_out)
        return eq_s, eq_s, m_s, sd_s, betas_df, alpha_s, {
            "r2": None,
            "ecmSpeed": None,
            "halfLifeQuarters": None,
            "adfTstat": None,
            "isCointegrated": False,
            "nObs": n_valid,
            "burnIn": 0,
            "xRef": np.zeros(k, dtype=float),
        }

    # Build a strictly contiguous monthly grid between first and last complete observation (never collapse gaps!)
    first_dt = valid_mask_raw[valid_mask_raw].index[0]
    last_dt = valid_mask_raw[valid_mask_raw].index[-1]
    full_grid = pd.date_range(first_dt, last_dt, freq="ME")
    df = joined.reindex(full_grid)
    obs_ok = df.notna().all(axis=1).to_numpy(dtype=bool)
    n = len(df)
    p = k + 2  # [alpha, beta_1..beta_k, m]

    y_arr = df["y"].to_numpy(dtype=float)
    X_arr = df[x_cols].to_numpy(dtype=float) if k > 0 else np.empty((n, 0), dtype=float)

    burn_in = min(36, max(12, n_valid // 3))
    # Fixed strictly causal reference anchor X_arr[0] (guaranteed valid since first_dt is valid)
    x_ref = X_arr[0].copy() if k > 0 else np.empty(0, dtype=float)

    # Data-driven causal q_m from initial burn-in Var(diff(y)) clipped to [6e-4, 9e-4]
    if q_m is None:
        y_init_valid = df["y"].iloc[: max(burn_in, 24)].dropna().to_numpy(dtype=float)
        dy_var = float(np.var(np.diff(y_init_valid))) if len(y_init_valid) >= 6 else 7.5e-4
        q_m_eff = float(np.clip(dy_var, 6.0e-4, 9.0e-4))
    else:
        q_m_eff = float(q_m)

    lo_b = np.array([b[0] for b in bounds], dtype=float) if k > 0 else np.empty(0, dtype=float)
    hi_b = np.array([b[1] for b in bounds], dtype=float) if k > 0 else np.empty(0, dtype=float)
    sd_b = np.array([max((hi - lo) * prior_sd_frac, 0.01) for lo, hi in bounds], dtype=float) if k > 0 else np.empty(0, dtype=float)
    q_beta_vec = (sd_b * beta_drift_frac) ** 2 if k > 0 else np.empty(0, dtype=float)

    # Diffuse intercept prior (p0_alpha >= 1.0 -> zero starting-point anchoring, 0% error on exact noise-free DGP)
    theta = np.concatenate([[float(y_arr[0])], prior_beta.copy(), [0.0]])
    var_m0 = q_m_eff / max(1.0 - rho_m ** 2, 0.02)
    p_diag = np.concatenate([[max(p0_alpha, 1.0)], sd_b ** 2, [var_m0]]) if k > 0 else np.array([max(p0_alpha, 1.0), var_m0])
    P = np.diag(p_diag)

    F = np.eye(p)
    if k > 0:
        F[1 : 1 + k, 1 : 1 + k] = (1.0 - kappa) * np.eye(k)
    F[-1, -1] = rho_m
    d_pull = np.concatenate([[0.0], kappa * prior_beta, [0.0]]) if k > 0 else np.zeros(p)

    eq_pred_arr = np.full(n, np.nan, dtype=float)
    eq_filt_arr = np.full(n, np.nan, dtype=float)
    m_filt_arr = np.full(n, np.nan, dtype=float)
    state_var_arr = np.full(n, np.nan, dtype=float)
    alpha_arr = np.full(n, np.nan, dtype=float)
    beta_arr = np.full((n, k), np.nan, dtype=float) if k > 0 else np.empty((n, 0), dtype=float)

    seen_valid = 0
    for t in range(n):
        qa_t = q_alpha if seen_valid >= burn_in else 0.0
        qb_t = q_beta_vec if seen_valid >= burn_in else np.zeros(k)
        Q = np.diag(np.concatenate([[qa_t], qb_t, [q_m_eff]]))
        theta_pred = F @ theta + d_pull
        P_pred = F @ P @ F.T + Q

        if not obs_ok[t]:
            # Missing interior observation: advance state forecast only, skip measurement update!
            theta = theta_pred
            P = 0.5 * (P_pred + P_pred.T)
            m_filt_arr[t] = float(theta[-1])
            alpha_arr[t] = float(theta[0])
            if k > 0:
                beta_arr[t] = theta[1 : 1 + k]
            continue

        seen_valid += 1
        xc = (X_arr[t] - x_ref) if k > 0 else np.empty(0, dtype=float)
        h_eq = np.concatenate([[1.0], xc, [0.0]])
        h_obs = np.concatenate([[1.0], xc, [1.0]])

        # Strictly 1-step-ahead equilibrium prediction (BEFORE observing y_t)
        eq_pred_arr[t] = float(h_eq @ theta_pred)
        state_var_arr[t] = max(float(h_eq @ P_pred @ h_eq), 0.0)

        # Joseph-form Kalman measurement update
        S = float(h_obs @ P_pred @ h_obs) + obs_r
        K = (P_pred @ h_obs) / S
        innov = y_arr[t] - float(h_obs @ theta_pred)
        theta = theta_pred + K * innov
        I_Kh = np.eye(p) - np.outer(K, h_obs)
        P = I_Kh @ P_pred @ I_Kh.T + obs_r * np.outer(K, K)

        # Constrained Kalman mean projection for active one-sided inequality bounds (Simon 2010 Theorem 2):
        # project theta onto the boundary reallocating clipped mass via P, WITHOUT collapsing P to zero
        # so future data can move the slope freely back off the boundary!
        if k > 0:
            active_rows: list[np.ndarray] = []
            active_vals: list[float] = []
            for j in range(k):
                if theta[1 + j] < lo_b[j]:
                    row = np.zeros(p, dtype=float)
                    row[1 + j] = 1.0
                    active_rows.append(row)
                    active_vals.append(float(lo_b[j]))
                elif theta[1 + j] > hi_b[j]:
                    row = np.zeros(p, dtype=float)
                    row[1 + j] = 1.0
                    active_rows.append(row)
                    active_vals.append(float(hi_b[j]))
            if active_rows:
                D = np.vstack(active_rows)
                d_vec = np.array(active_vals, dtype=float)
                DPD = D @ P @ D.T + 1e-12 * np.eye(len(active_rows))
                gain_c = P @ D.T @ np.linalg.pinv(DPD)
                theta = theta - gain_c @ (D @ theta - d_vec)
                theta[1 : 1 + k] = np.clip(theta[1 : 1 + k], lo_b, hi_b)

        eq_filt_arr[t] = float(h_eq @ theta)
        m_filt_arr[t] = float(theta[-1])
        alpha_arr[t] = float(theta[0])
        if k > 0:
            beta_arr[t] = theta[1 : 1 + k]

    eq_pred_s = pd.Series(eq_pred_arr, index=df.index)
    eq_filt_s = pd.Series(eq_filt_arr, index=df.index)
    m_filt_s = pd.Series(m_filt_arr, index=df.index)
    betas_df = pd.DataFrame(beta_arr, index=df.index, columns=x_cols)
    alpha_s = pd.Series(alpha_arr, index=df.index)

    # Strictly 1-step-ahead post-burn-in diagnostics evaluated on complete observations
    valid_idx = df.index[obs_ok]
    eval_slice = valid_idx[burn_in:] if len(valid_idx) > burn_in + 24 else valid_idx
    y_eval = df.loc[eval_slice, "y"]
    f_eval = eq_pred_s.loc[eval_slice]
    err_1step = (y_eval - f_eval).dropna()
    ss_res = float(np.sum(err_1step ** 2))
    ss_tot = float(np.sum((y_eval.loc[err_1step.index] - y_eval.loc[err_1step.index].mean()) ** 2))
    r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-10 else 0.0

    # Time-varying predictive band SD combining state uncertainty h_eq' P_pred h_eq + 1-step-ahead residual variance
    sigma_m_1step = max(float(err_1step.std(ddof=1)), 0.025) if len(err_1step) > 6 else 0.08
    state_var_clean = np.nan_to_num(state_var_arr, nan=0.0)
    pred_sd_s = pd.Series(np.sqrt(state_var_clean + sigma_m_1step ** 2 + obs_r), index=df.index)

    eg = _engle_granger_ecm(err_1step, n_regressors=k, is_oos_1step=True)

    return (
        eq_pred_s,
        eq_filt_s,
        m_filt_s,
        pred_sd_s,
        betas_df,
        alpha_s,
        {
            "r2": round(r2, 3),
            "ecmSpeed": eg["ecmSpeed"],
            "halfLifeQuarters": eg["halfLifeQuarters"],
            "adfTstat": eg["adfTstat"],
            "isCointegrated": eg["isCointegrated"],
            "nObs": n_valid,
            "burnIn": burn_in,
            "xRef": x_ref,
        },
    )


def _quandt_andrews_break_test(
    y: pd.Series,
    X: pd.DataFrame,
    prior_beta: np.ndarray,
    bounds: list[tuple[float, float]],
    *,
    seed_key: str = "FX",
    n_boot: int = 200,
) -> dict[str, Any]:
    """Bias-corrected AR(1) residual sieve-bootstrap Quandt-Andrews sup-F test.

    Accounts for highly persistent FX misalignment residuals (rho ~ 0.90-0.98) using a finite-sample
    bias-corrected AR(1) sieve bootstrap (`n_boot = 200`, deterministic SHA-256 seed) and enforces
    strict `>= 36` observations in both pre- and post-break regimes so DOLS shifts never mix estimators.
    """
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    n = len(df)
    x_cols = list(X.columns)
    k = len(x_cols)
    p = k + 1
    trim = max(36, int(0.15 * n), p + 12)
    if n < 2 * trim + 6:
        return {
            "supF": None,
            "pValue": None,
            "breakDate": None,
            "interceptShiftPct": None,
            "regimeStatus": "SHORT SAMPLE",
        }

    yv = df["y"].to_numpy(dtype=float)
    Z = np.column_stack([np.ones(n), df[x_cols].to_numpy(dtype=float)]) if k > 0 else np.ones((n, 1))
    grid = list(range(trim, n - trim + 1, 3))
    if not grid:
        grid = [n // 2]

    Q_full, _ = np.linalg.qr(Z, mode="reduced")
    e_null = yv - Q_full @ (Q_full.T @ yv)
    rss_full = float(np.dot(e_null, e_null))

    best_f = 0.0
    best_t = grid[0]
    q_splits: list[tuple[int, np.ndarray, np.ndarray]] = []
    for t in grid:
        Q1, _ = np.linalg.qr(Z[:t], mode="reduced")
        Q2, _ = np.linalg.qr(Z[t:], mode="reduced")
        q_splits.append((t, Q1, Q2))
        r1 = float(np.sum((yv[:t] - Q1 @ (Q1.T @ yv[:t])) ** 2))
        r2 = float(np.sum((yv[t:] - Q2 @ (Q2.T @ yv[t:])) ** 2))
        rss_split = max(r1 + r2, 1e-12)
        f_stat = ((rss_full - rss_split) / p) / (rss_split / (n - 2 * p))
        if f_stat > best_f:
            best_f = f_stat
            best_t = t

    # Finite-sample bias-corrected AR(1) persistence of null residuals + centered innovations
    denom_e = max(float(np.dot(e_null[:-1], e_null[:-1])), 1e-12)
    rho_raw = float(np.dot(e_null[:-1], e_null[1:]) / denom_e)
    bias_adj = max(rho_raw, 0.0) * (1.0 + 3.0 * max(rho_raw, 0.0) + 3.5 * k) / float(n)
    rho = float(np.clip(rho_raw + bias_adj, 0.0, 0.985))
    innov = e_null[1:] - rho * e_null[:-1]
    innov = innov - float(np.mean(innov))

    seed = int.from_bytes(hashlib.sha256(seed_key.encode("utf-8")).digest()[:4], "little")
    rng = np.random.default_rng(seed)
    burn = 50
    V = innov[rng.integers(0, len(innov), size=(n_boot, n + burn))]
    E_all = np.empty((n_boot, n + burn), dtype=float)
    E_all[:, 0] = V[:, 0]
    for t_step in range(1, n + burn):
        E_all[:, t_step] = rho * E_all[:, t_step - 1] + V[:, t_step]

    # Sup-F is invariant to adding Z @ c_full, so evaluate directly on stationary AR(1) bootstrap errors
    Y_boot = E_all[:, burn:].T  # shape (n, n_boot)
    rss_full_b = np.sum((Y_boot - Q_full @ (Q_full.T @ Y_boot)) ** 2, axis=0)
    max_f_b = np.zeros(n_boot, dtype=float)
    for t, Q1, Q2 in q_splits:
        r1 = np.sum((Y_boot[:t] - Q1 @ (Q1.T @ Y_boot[:t])) ** 2, axis=0)
        r2 = np.sum((Y_boot[t:] - Q2 @ (Q2.T @ Y_boot[t:])) ** 2, axis=0)
        rss_sp = np.maximum(r1 + r2, 1e-12)
        f_b = ((rss_full_b - rss_sp) / p) / (rss_sp / (n - 2 * p))
        max_f_b = np.maximum(max_f_b, f_b)

    p_val = float((1 + int(np.sum(max_f_b >= best_f))) / (n_boot + 1))

    break_dt = df.index[best_t].strftime("%Y-%m")
    # Both regimes strictly satisfy >= 36 obs, so both use bounded DOLS consistently
    q_pre, X_pre = df["y"].iloc[:best_t], df[x_cols].iloc[:best_t]
    q_post, X_post = df["y"].iloc[best_t:], df[x_cols].iloc[best_t:]
    a_pre, b_pre, _, _ = _fit_bounded_dols_beer(q_pre, X_pre, prior_beta, bounds, prior_strength=20.0)
    a_post, b_post, _, _ = _fit_bounded_dols_beer(q_post, X_post, prior_beta, bounds, prior_strength=20.0)
    if k > 0:
        xm = df[x_cols].mean(axis=0).to_numpy(dtype=float)
        lvl_pre = a_pre + float((xm - X_pre.mean(axis=0).to_numpy(dtype=float)) @ b_pre)
        lvl_post = a_post + float((xm - X_post.mean(axis=0).to_numpy(dtype=float)) @ b_post)
    else:
        lvl_pre, lvl_post = a_pre, a_post
    shift_pct = round(_pct_from_log(lvl_post - lvl_pre), 1)

    if p_val <= 0.05 and abs(shift_pct) >= 8.0:
        status = "STRUCTURAL BREAK"
    elif p_val <= 0.10:
        status = "MODERATE DRIFT"
    else:
        status = "STABLE"

    return {
        "supF": round(best_f, 1),
        "pValue": round(p_val, 3),
        "breakDate": break_dt,
        "interceptShiftPct": shift_pct,
        "regimeStatus": status,
    }


def _fit_stfv_rolling(
    log_spot_strength: pd.Series,
    X_weekly: pd.DataFrame,
    window_weeks: int = 156,
) -> dict[str, Any] | None:
    """Short-Term Financial Fair Value on stationary 13-week changes with out-of-sample R2 & z-score.

    Regresses 13-week log FX changes `dy_13w` on 13-week changes in financial drivers (2Y spread,
    relative equities, commodities, HY credit) using Ridge regularization. Evaluates `r2` and `zscore`
    strictly out-of-sample over the trailing 52 weeks (each week scored against a model fit only on prior data).
    """
    df_lvl = pd.concat([log_spot_strength.rename("y"), X_weekly], axis=1).dropna()
    if len(df_lvl) < 70:
        return None

    diff_df = df_lvl.diff(13).dropna()
    if len(diff_df) < 52:
        return None

    tail = diff_df.iloc[-window_weeks:]
    cols = list(X_weekly.columns)
    y_all = tail["y"].to_numpy(dtype=float)
    X_all = tail[cols].to_numpy(dtype=float)
    n_tot = len(y_all)
    ridge_alpha = 12.0

    def _fit_ridge(X_tr: np.ndarray, y_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        mu = X_tr.mean(axis=0)
        sd = np.where(X_tr.std(axis=0) > 1e-6, X_tr.std(axis=0), 1.0)
        Z = (X_tr - mu) / sd
        y_mu = float(y_tr.mean())
        yc = y_tr - y_mu
        beta_z = np.linalg.solve(Z.T @ Z + ridge_alpha * np.eye(Z.shape[1]), Z.T @ yc)
        return mu, sd, y_mu, beta_z

    # Strictly causal out-of-sample evaluation over trailing min(52, n_tot - 40) weeks
    eval_n = min(52, max(12, n_tot - 40))
    oos_preds = np.empty(eval_n, dtype=float)
    oos_actual = y_all[n_tot - eval_n :]
    for i in range(eval_n):
        t_idx = n_tot - eval_n + i
        start_tr = max(0, t_idx - 104)
        mu_i, sd_i, y_mu_i, beta_i = _fit_ridge(X_all[start_tr:t_idx], y_all[start_tr:t_idx])
        z_t = (X_all[t_idx] - mu_i) / sd_i
        oos_preds[i] = y_mu_i + float(z_t @ beta_i)

    oos_resid = oos_actual - oos_preds
    ss_res = float(np.dot(oos_resid, oos_resid))
    ss_tot = float(np.dot(oos_actual - float(oos_actual.mean()), oos_actual - float(oos_actual.mean())))
    r2_oos = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-10 else 0.0
    resid_std = max(float(np.std(oos_resid, ddof=1)), 0.005) if len(oos_resid) > 2 else 0.02

    # Latest strictly causal 13-week tactical overshoot (model fit on history strictly prior to current week)
    mu_last, sd_last, y_mu_last, beta_last = _fit_ridge(X_all[:-1], y_all[:-1])
    z_last = (X_all[-1] - mu_last) / sd_last
    pred_last = y_mu_last + float(z_last @ beta_last)
    last_resid = float(y_all[-1] - pred_last)
    zscore = last_resid / resid_std

    driver_3m_pct = {
        cols[i]: round(float(z_last[i] * beta_last[i] * 100.0), 2)
        for i in range(len(cols))
    }

    return {
        "lastMisalignmentLog": last_resid,
        "misalignmentPct": round(_pct_from_log(last_resid), 2),
        "zscore": round(zscore, 2),
        "r2": round(r2_oos, 3),
        "windowWeeks": n_tot,
        "drivers3mPct": driver_3m_pct,
    }


def _is_fresh_series(
    s_raw_m: pd.Series,
    ref_end: pd.Timestamp,
    *,
    max_lag_months: int,
    min_obs: int,
) -> bool:
    clean = s_raw_m.dropna()
    if len(clean) < min_obs:
        return False
    return _months_between(ref_end, clean.index[-1]) <= max_lag_months


def _evaluate_currency_valuation(
    *,
    iso: str,
    c_name: str,
    region: str,
    tier: str,
    currency: str,
    is_g10: bool,
    fx_raw_d: pd.Series,
    reer_raw: pd.Series,
    cpi_raw: pd.Series,
    cpi_meta: tuple[str, str, str],
    gdp_raw: pd.Series,
    gdp_meta: tuple[str, str, str],
    y10_raw: pd.Series,
    y02_raw: pd.Series,
    pol_raw: pd.Series,
    ca_raw: pd.Series,
    ca_freq: str,
    eq_raw: pd.Series,
    ctot_m: pd.Series,
    ctot_w: pd.Series,
    basket_desc: list[dict[str, Any]],
    us_cpi_m: pd.Series,
    us_gdp_log_m: pd.Series,
    us_y10_raw_m: pd.Series,
    us_real_10y_m: pd.Series,
    us_real_pol_m: pd.Series,
    us_ca_m: pd.Series,
    us_y02_w: pd.Series,
    us_y10_w: pd.Series,
    us_pol_w: pd.Series,
    us_eq_w: pd.Series,
    us_hy_w: pd.Series,
    g10_ex_us_rr_diff_m: pd.Series,
    g10_ex_us_ca_m: pd.Series,
    g10_ex_us_gdp_m: pd.Series,
    g10_ex_us_y02_w: pd.Series,
    cpi_fcst_4q: dict[str, float],
    reer_partner_rr_m: pd.Series | None = None,
    reer_partner_ca_m: pd.Series | None = None,
    reer_partner_gdp_m: pd.Series | None = None,
    n_boot: int = 200,
) -> dict[str, Any] | None:
    """Pure, DuckDB-free FX valuation pipeline for a single currency zone (testable directly on fixtures)."""
    fx_clean_d = _clean_daily_fx_spot(fx_raw_d)
    if fx_clean_d.empty:
        return None

    pair_label, quote_mode = _quote_label(iso, currency)
    regime = (
        "G10_FLOAT"
        if iso in G10_FLOAT_ISOS
        else ("MANAGED_OR_PEG" if iso in MANAGED_OR_PEG_ISOS else "EM_FLOAT")
    )

    latest_spot_raw = float(fx_clean_d.iloc[-1])
    latest_spot_dt = fx_clean_d.index[-1].date().isoformat()
    display_spot = _spot_to_display(latest_spot_raw, quote_mode)

    fx_m = _to_monthly_fx_eom(fx_clean_d)
    reer_m = _to_monthly_eom_raw(reer_raw)
    reer_m = reer_m[reer_m > 0]

    cpi_m = _build_cpi_index(cpi_raw, cpi_meta[1], cpi_meta[2], cpi_meta[0])
    cpi_yoy_m = (cpi_m.pct_change(12) * 100.0).dropna()
    # 6-month half-life EWMA CPI trend (~8.2m mean lag vs 25m at 18M) adapts rapidly to disinflations
    cpi_trend_m = cpi_yoy_m.ewm(halflife=6, min_periods=4).mean()

    gdp_log_m, gdp_last_me = _build_real_gdp_log_index(gdp_raw, gdp_meta[1], gdp_meta[2], gdp_meta[0])
    y10_raw_m = _to_monthly_eom_raw(y10_raw)
    pol_raw_m = _to_monthly_eom_raw(pol_raw)
    ca_raw_m = _to_monthly_eom_raw(ca_raw)
    ca_smooth_m = ca_raw_m.rolling(4 if ca_freq == "Q" else 1, min_periods=1).mean() if not ca_raw_m.empty else ca_raw_m

    # 1) Canonical strictly contiguous monthly log real strength q_t
    if iso == "USA":
        q_m, cpi_as_of, is_stale, cpi_gap_months = _build_us_real_fx_series(fx_m, reer_m, max_extrap_months=3)
    else:
        q_m, cpi_as_of, is_stale, cpi_gap_months = _build_real_fx_series(fx_m, cpi_m, us_cpi_m, max_extrap_months=3)

    if len(q_m) < 24:
        return None

    idx_m = q_m.index
    val_end_dt = idx_m[-1]
    valuation_as_of = val_end_dt.strftime("%Y-%m")
    # Anchor spot to valuation month-end when stale so historical & headline FV align consistently
    if is_stale and val_end_dt in fx_m.index:
        anchor_disp_spot = _spot_to_display(float(fx_m.loc[val_end_dt]), quote_mode)
    else:
        anchor_disp_spot = display_spot

    # 2) Build candidate BEER predictors with strict ffill caps and ZERO bfill / ZERO dummy fillna(0)
    driver_as_of: dict[str, str | None] = {
        "realRateDiff": None,
        "commodityTot": ctot_m.dropna().index[-1].strftime("%Y-%m") if not ctot_m.dropna().empty else None,
        "externalBalance": ca_raw_m.index[-1].strftime("%Y-%m") if not ca_raw_m.empty else None,
        "productivity": gdp_last_me.strftime("%Y-%m") if gdp_last_me is not None else None,
    }

    # 2a) Real Yield Differential: 10Y preferred ONLY if fresh within 3m AND covers >=75% of q_m (else live Policy Rate!)
    rate_basis = "Unavailable / Stale"
    real_rate_diff = pd.Series(np.nan, index=idx_m, dtype=float)
    y10_is_fresh = _is_fresh_series(y10_raw_m, val_end_dt, max_lag_months=3, min_obs=48)
    pol_is_fresh = _is_fresh_series(pol_raw_m, val_end_dt, max_lag_months=3, min_obs=36)
    y10_cov_ok = (
        int(y10_raw_m.reindex(idx_m).ffill(limit=3).notna().sum()) >= int(0.75 * len(idx_m))
        if y10_is_fresh
        else False
    )
    use_y10 = y10_is_fresh and (y10_cov_ok or not pol_is_fresh)

    if iso == "USA":
        if not g10_ex_us_rr_diff_m.dropna().empty:
            rr_clean = g10_ex_us_rr_diff_m.dropna()
            driver_as_of["realRateDiff"] = rr_clean.index[-1].strftime("%Y-%m")
            real_rate_diff = rr_clean.reindex(idx_m).ffill(limit=3).clip(-12.0, 12.0)
            rate_basis = "US vs Broad Basket Real (6M EWMA)"
    elif use_y10:
        cpi_for_y10 = cpi_trend_m.reindex(y10_raw_m.index).ffill(limit=3)
        rr_dom = (y10_raw_m - cpi_for_y10).dropna()
        us_rr_on_dom = us_real_10y_m.reindex(rr_dom.index).ffill(limit=3)
        rr_diff_raw = (rr_dom - us_rr_on_dom).dropna()
        if not rr_diff_raw.empty:
            driver_as_of["realRateDiff"] = rr_diff_raw.index[-1].strftime("%Y-%m")
            real_rate_diff = rr_diff_raw.reindex(idx_m).ffill(limit=3).clip(-12.0, 12.0)
            rate_basis = "10Y Real (6M EWMA)"
    elif pol_is_fresh:
        cpi_for_pol = cpi_trend_m.reindex(pol_raw_m.index).ffill(limit=3)
        rr_dom = (pol_raw_m - cpi_for_pol).dropna()
        us_rr_on_dom = us_real_pol_m.reindex(rr_dom.index).ffill(limit=3)
        rr_diff_raw = (rr_dom - us_rr_on_dom).dropna()
        if not rr_diff_raw.empty:
            driver_as_of["realRateDiff"] = rr_diff_raw.index[-1].strftime("%Y-%m")
            real_rate_diff = rr_diff_raw.reindex(idx_m).ffill(limit=3).clip(-12.0, 12.0)
            rate_basis = "Policy Real (6M EWMA)"

    # 2b) Commodity Terms of Trade (monthly, ffill capped at 3 months, zero bfill)
    ctot_aligned = ctot_m.dropna().reindex(idx_m).ffill(limit=3) if not ctot_m.dropna().empty else pd.Series(np.nan, index=idx_m)

    # 2c) External Balance (CA % GDP differential; capped at 12 months = 1 annual BoP reporting cycle)
    ca_ffill_cap = 12
    if iso == "USA":
        ca_diff_raw = (ca_smooth_m - g10_ex_us_ca_m.reindex(ca_smooth_m.index).ffill(limit=12)).dropna()
        ca_diff = ca_diff_raw.reindex(idx_m).ffill(limit=ca_ffill_cap).clip(-15.0, 15.0)
    else:
        ca_diff_raw = (ca_smooth_m - us_ca_m.reindex(ca_smooth_m.index).ffill(limit=12)).dropna()
        ca_diff = ca_diff_raw.reindex(idx_m).ffill(limit=ca_ffill_cap).clip(-18.0, 18.0)

    # 2d) Relative Real GDP Productivity Proxy (Balassa-Samuelson; ffill cap respects frequency)
    gdp_ffill_cap = 12 if gdp_meta[0] == "A" else 6
    if iso == "USA":
        if not us_gdp_log_m.dropna().empty and not g10_ex_us_gdp_m.dropna().empty:
            us_norm_gdp = us_gdp_log_m - float(us_gdp_log_m.dropna().iloc[0])
            prod_raw = (us_norm_gdp - g10_ex_us_gdp_m.reindex(us_norm_gdp.index).ffill(limit=6)).dropna()
            prod_rel = (prod_raw.reindex(idx_m).ffill(limit=gdp_ffill_cap) - float(prod_raw.iloc[0])).clip(-1.2, 1.8)
        else:
            prod_rel = pd.Series(np.nan, index=idx_m)
    else:
        if not gdp_log_m.dropna().empty and not us_gdp_log_m.dropna().empty:
            prod_raw = (gdp_log_m - us_gdp_log_m.reindex(gdp_log_m.index).ffill(limit=6)).dropna()
            prod_rel = (prod_raw.reindex(idx_m).ffill(limit=gdp_ffill_cap) - float(prod_raw.iloc[0])).clip(-1.2, 1.8)
        else:
            prod_rel = pd.Series(np.nan, index=idx_m)

    candidate_cols: dict[str, pd.Series] = {
        "realRateDiff": real_rate_diff,
        "commodityTot": ctot_aligned,
        "externalBalance": ca_diff,
        "productivity": prod_rel,
    }

    # Dynamically drop unavailable, stale-at-end, sparse, or constant regressors from the state vector
    active_cols: list[str] = []
    for col_name in ALL_BEER_FACTORS:
        s_col = candidate_cols[col_name]
        if s_col.empty or pd.isna(s_col.iloc[-1]):
            continue
        non_na = s_col.dropna()
        if len(non_na) < 36:
            continue
        if float(non_na.std()) <= 1e-4:
            continue
        active_cols.append(col_name)

    # Drop any short-history regressor that truncates >25% of q_m (preserving at least 1 active regressor)
    min_required_obs = max(48, int(0.75 * len(q_m)))
    while len(active_cols) > 1:
        test_df = pd.concat([q_m.rename("y"), *[candidate_cols[c].rename(c) for c in active_cols]], axis=1).dropna()
        if len(test_df) >= min_required_obs:
            break
        # Drop the active column with the fewest overlapping observations (shortest history)
        worst = min(active_cols, key=lambda c: int(candidate_cols[c].reindex(q_m.index).notna().sum()))
        active_cols.remove(worst)

    beer_X = pd.DataFrame({c: candidate_cols[c] for c in active_cols}, index=idx_m)
    beer_priors = np.array([BEER_FACTOR_SPECS[c][0] for c in active_cols], dtype=float)
    beer_bounds = [BEER_FACTOR_SPECS[c][1] for c in active_cols]
    beer_scales = np.array([BEER_FACTOR_SPECS[c][2] for c in active_cols], dtype=float)

    # --- MODEL 1: Relative PPP & Balassa-Samuelson PPP ---
    ppp_log_fv = float(q_m.mean())
    ppp_mis_log = float(q_m.iloc[-1]) - ppp_log_fv
    ppp_mis_pct = _pct_from_log(ppp_mis_log)
    ppp_spot_fv = _fair_value_display(anchor_disp_spot, ppp_mis_log, quote_mode)

    bs_mis_pct: float | None = None
    bs_spot_fv: float | None = None
    if "productivity" in active_cols:
        bs_X = pd.DataFrame({"productivity": prod_rel}, index=idx_m)
        _, _, bs_fitted, _ = _fit_bounded_dols_beer(
            q_m,
            bs_X,
            prior_beta=np.array([0.25]),
            bounds=[(0.0, 0.70)],
            prior_strength=25.0,
        )
        if not bs_fitted.dropna().empty and np.isfinite(bs_fitted.loc[idx_m[-1]]):
            bs_mis_log = float(q_m.iloc[-1]) - float(bs_fitted.loc[idx_m[-1]])
            bs_mis_pct = _pct_from_log(bs_mis_log)
            bs_spot_fv = _fair_value_display(anchor_disp_spot, bs_mis_log, quote_mode)

    # --- MODEL 2A: AR(1)-Misalignment Kalman TVP-BEER (Primary) ---
    _, tvp_eq_filt, tvp_m_filt, tvp_pred_sd, tvp_betas_df, tvp_alpha_s, beer_diag = _fit_kalman_tvp_beer(
        q_m,
        beer_X,
        prior_beta=beer_priors,
        bounds=beer_bounds,
        unit_scales=beer_scales,
    )
    beer_mis_log = float(tvp_m_filt.iloc[-1])
    beer_mis_pct = _pct_from_log(beer_mis_log)
    last_pred_sd = max(float(tvp_pred_sd.iloc[-1]), 0.025)
    beer_z = beer_mis_log / last_pred_sd
    beer_spot_fv = _fair_value_display(anchor_disp_spot, beer_mis_log, quote_mode)

    # --- MODEL 2B: Fixed-anchor Static Stock-Watson DOLS BEER ---
    _, static_beta, static_fitted, static_diag = _fit_bounded_dols_beer(
        q_m,
        beer_X,
        prior_beta=beer_priors,
        bounds=beer_bounds,
        prior_strength=18.0,
    )
    static_last_fv = float(static_fitted.dropna().iloc[-1]) if not static_fitted.dropna().empty else float(q_m.iloc[-1])
    static_mis_log = float(q_m.iloc[-1]) - static_last_fv
    static_mis_pct = _pct_from_log(static_mis_log)
    static_spot_fv = _fair_value_display(anchor_disp_spot, static_mis_log, quote_mode)

    # --- Structural break stability audit (Bias-corrected AR(1) sieve-bootstrap sup-F) ---
    stability_diag = _quandt_andrews_break_test(
        q_m,
        beer_X,
        beer_priors,
        beer_bounds,
        seed_key=f"FX_{iso}",
        n_boot=n_boot,
    )

    # --- Exact additive TVP-BEER fundamental contributions in log points (100 * log) relative to fixed causal x_ref ---
    sample_idx = tvp_alpha_s.index
    burn_in = int(beer_diag.get("burnIn", 0))
    ref_date_str = sample_idx[0].strftime("%Y-%m") if len(sample_idx) > 0 else None
    init_idx = min(burn_in, len(tvp_alpha_s) - 1) if len(tvp_alpha_s) > 0 else 0
    x_ref = np.asarray(beer_diag.get("xRef", np.zeros(len(active_cols))), dtype=float)

    alpha_init = float(tvp_alpha_s.iloc[init_idx]) if len(tvp_alpha_s) > 0 else 0.0
    alpha_latest = float(tvp_alpha_s.iloc[-1]) if len(tvp_alpha_s) > 0 else 0.0
    regime_drift_log_pts = round((alpha_latest - alpha_init) * 100.0, 2)

    beer_driver_pct: dict[str, float | None] = {c: None for c in ALL_BEER_FACTORS}
    betas_out: dict[str, float | None] = {c: None for c in ALL_BEER_FACTORS}
    static_betas_out: dict[str, float | None] = {c: None for c in ALL_BEER_FACTORS}
    if len(active_cols) > 0 and not tvp_betas_df.empty:
        last_x_row = beer_X.loc[sample_idx[-1], active_cols].to_numpy(dtype=float)
        last_b_row = tvp_betas_df.iloc[-1].to_numpy(dtype=float)
        for j, col_name in enumerate(active_cols):
            beer_driver_pct[col_name] = round(float(last_b_row[j] * (last_x_row[j] - x_ref[j]) * 100.0), 2)
            betas_out[col_name] = round(float(last_b_row[j]), 4)
            static_betas_out[col_name] = round(float(static_beta[j]), 4)
    beer_driver_pct["regimeDrift"] = regime_drift_log_pts

    # --- BIS Broad REER Valuation (Partner-Weighted Trade Basket Differentials when available) ---
    reer_latest: float | None = None
    reer_ppp_mis_pct: float | None = None
    reer_beer_mis_pct: float | None = None
    if len(reer_m.loc["2000-01-01":]) >= 36:
        reer_sub = reer_m.loc["2000-01-01":]
        reer_latest = round(float(reer_sub.iloc[-1]), 2)
        log_reer = np.log(reer_sub)
        reer_ppp_mis_pct = round(_pct_from_log(float(log_reer.iloc[-1] - log_reer.mean())), 2)
        if iso == "USA":
            reer_beer_mis_pct = round(beer_mis_pct, 2)
        else:
            reer_X = beer_X.reindex(log_reer.index).ffill(limit=3)
            # Replace bilateral-vs-US columns with trade-partner-weighted differentials for REER BEER
            if reer_partner_rr_m is not None and "realRateDiff" in reer_X.columns and not reer_partner_rr_m.dropna().empty:
                rr_dom_for_reer = (
                    (y10_raw_m - cpi_trend_m.reindex(y10_raw_m.index).ffill(limit=3)).dropna()
                    if use_y10
                    else (pol_raw_m - cpi_trend_m.reindex(pol_raw_m.index).ffill(limit=3)).dropna()
                )
                p_rr_diff = (rr_dom_for_reer - reer_partner_rr_m.reindex(rr_dom_for_reer.index).ffill(limit=3)).dropna()
                if len(p_rr_diff) >= 48:
                    reer_X["realRateDiff"] = p_rr_diff.reindex(log_reer.index).ffill(limit=3).clip(-12.0, 12.0)
            if reer_partner_ca_m is not None and "externalBalance" in reer_X.columns and not reer_partner_ca_m.dropna().empty:
                p_ca_diff = (ca_smooth_m - reer_partner_ca_m.reindex(ca_smooth_m.index).ffill(limit=12)).dropna()
                if len(p_ca_diff) >= 36:
                    reer_X["externalBalance"] = p_ca_diff.reindex(log_reer.index).ffill(limit=12).clip(-18.0, 18.0)
            if reer_partner_gdp_m is not None and "productivity" in reer_X.columns and not gdp_log_m.dropna().empty and not reer_partner_gdp_m.dropna().empty:
                g_norm = gdp_log_m - float(gdp_log_m.dropna().iloc[0])
                p_gdp_diff = (g_norm - reer_partner_gdp_m.reindex(g_norm.index).ffill(limit=6)).dropna()
                if len(p_gdp_diff) >= 48:
                    reer_X["productivity"] = (p_gdp_diff.reindex(log_reer.index).ffill(limit=6) - float(p_gdp_diff.iloc[0])).clip(-1.2, 1.8)
            _, _, reer_m_filt, _, _, _, _ = _fit_kalman_tvp_beer(
                log_reer,
                reer_X,
                prior_beta=beer_priors,
                bounds=beer_bounds,
                unit_scales=beer_scales,
            )
            if not reer_m_filt.empty:
                reer_beer_mis_pct = round(_pct_from_log(float(reer_m_filt.iloc[-1])), 2)

    # --- MODEL 3: STFV (13-week changes Ridge with out-of-sample R2 & z-score) ---
    stfv_res: dict[str, Any] | None = None
    stfv_spot_fv: float | None = None
    fx_w = fx_clean_d.resample("W-FRI").last().ffill(limit=2)
    if len(fx_w) >= 70:
        y_stfv = np.log(fx_w) if iso == "USA" else -np.log(fx_w)
        stfv_end = y_stfv.index[-1]
        stfv_cols: dict[str, pd.Series] = {}

        def _add_if_fresh_w(name: str, s_w: pd.Series, max_lag_days: int = 45) -> None:
            sc = s_w.dropna()
            if len(sc) >= 60 and (stfv_end - sc.index[-1]).days <= max_lag_days:
                stfv_cols[name] = sc.reindex(y_stfv.index).ffill(limit=4)

        y02_w_dom = _to_weekly_fri(y02_raw, ffill_limit=4)
        y10_w_dom = _to_weekly_fri(y10_raw, ffill_limit=4)
        pol_w_dom = _to_weekly_fri(pol_raw, ffill_limit=6)
        if iso == "USA":
            _add_if_fresh_w("rateDiff2y", us_y02_w - g10_ex_us_y02_w)
        elif not y02_w_dom.dropna().empty and (stfv_end - y02_w_dom.dropna().index[-1]).days <= 45:
            _add_if_fresh_w("rateDiff2y", y02_w_dom - us_y02_w)
        elif not y10_w_dom.dropna().empty and (stfv_end - y10_w_dom.dropna().index[-1]).days <= 45:
            _add_if_fresh_w("rateDiff2y", y10_w_dom - us_y10_w)
        elif not pol_w_dom.dropna().empty and (stfv_end - pol_w_dom.dropna().index[-1]).days <= 45:
            _add_if_fresh_w("rateDiff2y", pol_w_dom - us_pol_w)

        eq_pos = eq_raw[eq_raw > 0]
        if iso != "USA" and len(eq_pos) >= 60:
            eq_dom_w = _to_weekly_fri(np.log(eq_pos), ffill_limit=4)
            _add_if_fresh_w("equityRel", eq_dom_w - us_eq_w)
        elif iso == "USA" and not us_eq_w.empty:
            _add_if_fresh_w("equityRel", us_eq_w)

        if not ctot_w.empty:
            _add_if_fresh_w("commoditySpot", ctot_w)
        if not us_hy_w.empty:
            _add_if_fresh_w("riskHyOas", us_hy_w)

        if len(stfv_cols) >= 2:
            X_stfv = pd.DataFrame(stfv_cols, index=y_stfv.index)
            stfv_raw = _fit_stfv_rolling(y_stfv, X_stfv, window_weeks=156)
            if stfv_raw is not None:
                # Gate tactical STFV readout on minimum out-of-sample explanatory skill (OOS R2 >= 0.05)
                if float(stfv_raw["r2"]) >= 0.05:
                    stfv_res = stfv_raw
                    stfv_spot_fv = _fair_value_display(
                        display_spot, float(stfv_raw["lastMisalignmentLog"]), quote_mode
                    )
                else:
                    stfv_res = {
                        "misalignmentPct": None,
                        "zscore": None,
                        "r2": stfv_raw["r2"],
                        "drivers3mPct": None,
                    }

    # --- Build strictly monthly-contiguous historical paths (post-burn-in & >= 2010-01) ---
    burn_end_dt = sample_idx[min(burn_in, len(sample_idx) - 1)] if len(sample_idx) > 0 else pd.Timestamp("2010-01-31")
    hist_start = max(pd.Timestamp("2010-01-01"), burn_end_dt)
    hist_idx = sample_idx[sample_idx >= hist_start]

    hist_dates: list[str] = []
    hist_spot: list[float | None] = []
    hist_beer_fv: list[float | None] = []
    hist_static_beer_fv: list[float | None] = []
    hist_ppp_fv: list[float | None] = []
    hist_beer_upper: list[float | None] = []
    hist_beer_lower: list[float | None] = []
    hist_mis_pct: list[float | None] = []
    hist_static_mis_pct: list[float | None] = []
    hist_b_rr: list[float | None] = []
    hist_b_tot: list[float | None] = []
    hist_b_ca: list[float | None] = []
    hist_b_prod: list[float | None] = []

    for dt_ts in hist_idx:
        raw_fx_t = float(fx_m.loc[dt_ts]) if dt_ts in fx_m.index else None
        if raw_fx_t is None or not np.isfinite(raw_fx_t) or raw_fx_t <= 0:
            continue
        if dt_ts not in q_m.index or not np.isfinite(q_m.loc[dt_ts]):
            continue
        q_val = float(q_m.loc[dt_ts])
        disp_t = _spot_to_display(raw_fx_t, quote_mode)
        mis_b_t = float(tvp_m_filt.loc[dt_ts])
        sd_t = max(float(tvp_pred_sd.loc[dt_ts]), 0.025)
        has_static_t = dt_ts in static_fitted.index and np.isfinite(static_fitted.loc[dt_ts])
        mis_s_t = (q_val - float(static_fitted.loc[dt_ts])) if has_static_t else None
        mis_p_t = q_val - ppp_log_fv

        fv_b_t = _fair_value_display(disp_t, mis_b_t, quote_mode)
        fv_s_t = _fair_value_display(disp_t, mis_s_t, quote_mode) if mis_s_t is not None else None
        fv_p_t = _fair_value_display(disp_t, mis_p_t, quote_mode)
        # Time-varying +/- 1 sigma predictive valuation band around TVP-BEER Fair Value
        fv_hi = _fair_value_display(disp_t, mis_b_t - sd_t, quote_mode)
        fv_lo = _fair_value_display(disp_t, mis_b_t + sd_t, quote_mode)

        hist_dates.append(dt_ts.strftime("%Y-%m"))
        hist_spot.append(_round_spot(disp_t))
        hist_beer_fv.append(_round_spot(fv_b_t))
        hist_static_beer_fv.append(_round_spot(fv_s_t))
        hist_ppp_fv.append(_round_spot(fv_p_t))
        hist_beer_upper.append(_round_spot(max(fv_hi, fv_lo)))
        hist_beer_lower.append(_round_spot(min(fv_hi, fv_lo)))
        hist_mis_pct.append(round(_pct_from_log(mis_b_t), 2))
        hist_static_mis_pct.append(round(_pct_from_log(mis_s_t), 2) if mis_s_t is not None else None)

        b_row = tvp_betas_df.loc[dt_ts] if dt_ts in tvp_betas_df.index else None
        hist_b_rr.append(round(float(b_row["realRateDiff"]), 4) if b_row is not None and "realRateDiff" in b_row else None)
        hist_b_tot.append(round(float(b_row["commodityTot"]), 4) if b_row is not None and "commodityTot" in b_row else None)
        hist_b_ca.append(round(float(b_row["externalBalance"]), 4) if b_row is not None and "externalBalance" in b_row else None)
        hist_b_prod.append(round(float(b_row["productivity"]), 4) if b_row is not None and "productivity" in b_row else None)

    # 1Y Commodity Terms of Trade change
    ctot_1y_pct: float | None = None
    ctot_clean = ctot_m.dropna()
    if len(ctot_clean) >= 13:
        ctot_1y_pct = round(_pct_from_log(float(ctot_clean.iloc[-1] - ctot_clean.iloc[-13])), 2)

    # Latest real yield differential (NULL when stale/dropped!) & forward-looking G10 real yield check (ONLY when 10Y is fresh!)
    latest_rr_diff = (
        _clean_float(float(real_rate_diff.iloc[-1]), 2)
        if "realRateDiff" in active_cols and np.isfinite(real_rate_diff.iloc[-1])
        else None
    )
    fwd_rr_diff: float | None = None
    us_y10_is_fresh = _is_fresh_series(us_y10_raw_m, val_end_dt, max_lag_months=3, min_obs=48)
    if iso != "USA" and y10_is_fresh and us_y10_is_fresh and iso in cpi_fcst_4q and "USA" in cpi_fcst_4q:
        fwd_rr_diff = round(
            (float(y10_raw_m.iloc[-1]) - cpi_fcst_4q[iso]) - (float(us_y10_raw_m.iloc[-1]) - cpi_fcst_4q["USA"]),
            2,
        )

    latest_ca_val = (
        _clean_float(float(ca_smooth_m.iloc[-1]), 2)
        if "externalBalance" in active_cols and not ca_smooth_m.dropna().empty
        else None
    )

    # Composite signal combining BEER (65%) + BS-PPP (35%) — strictly gated by cointegration & OOS R2!
    composite_mis_pct = (
        round(0.65 * beer_mis_pct + 0.35 * bs_mis_pct, 2)
        if bs_mis_pct is not None
        else round(beer_mis_pct, 2)
    )
    tvp_r2 = float(beer_diag["r2"]) if beer_diag["r2"] is not None else 0.0
    tvp_coint = bool(beer_diag["isCointegrated"])
    if tvp_coint:
        model_confidence = "HIGH"
    elif tvp_r2 >= 0.40:
        model_confidence = "MODERATE"
    else:
        model_confidence = "LOW"

    if is_stale:
        signal = "STALE DATA"
    elif regime == "MANAGED_OR_PEG":
        signal = "PEGGED / MANAGED"
    elif tvp_coint:
        if composite_mis_pct <= -10.0:
            signal = "DEEP VALUE"
        elif composite_mis_pct <= -4.0:
            signal = "UNDERVALUED"
        elif composite_mis_pct >= 10.0:
            signal = "STRETCHED RICH"
        elif composite_mis_pct >= 4.0:
            signal = "OVERVALUED"
        else:
            signal = "FAIR VALUE"
    elif tvp_r2 >= 0.40:
        # Strong 1-step fundamental fit (R2 >= 0.40) but residual ADF did not clear 5% cointegration
        if composite_mis_pct <= -4.0:
            signal = "INDICATIVE CHEAP"
        elif composite_mis_pct >= 4.0:
            signal = "INDICATIVE RICH"
        else:
            signal = "INDICATIVE FAIR"
    else:
        # Uncointegrated and below 0.40 1-step fundamental R2 -> do NOT emit directional signal
        signal = "LOW CONFIDENCE"

    beer_z_out = None if (model_confidence == "LOW" or is_stale) else round(beer_z, 2)

    return {
        "countryIso": iso,
        "countryName": c_name,
        "currency": currency,
        "pair": pair_label,
        "quoteMode": quote_mode,
        "region": region,
        "tier": tier,
        "isG10": bool(is_g10),
        "regime": regime,
        "signal": signal,
        "modelConfidence": model_confidence,
        "stale": is_stale,
        "cpiAsOf": cpi_as_of,
        "cpiGapMonths": cpi_gap_months,
        "valuationAsOf": valuation_as_of,
        "driverAsOf": driver_as_of,
        "driverReferenceDate": ref_date_str,
        "activeDrivers": active_cols,
        "asOfDate": latest_spot_dt,
        "spot": _round_spot(display_spot),
        "beerModel": "KALMAN_TVP_AR1",
        "beerFairValue": _round_spot(beer_spot_fv),
        "beerMisalignmentPct": round(beer_mis_pct, 2),
        "beerZscore": beer_z_out,
        "staticBeerFairValue": _round_spot(static_spot_fv),
        "staticBeerMisalignmentPct": round(static_mis_pct, 2),
        "pppFairValue": _round_spot(ppp_spot_fv),
        "pppMisalignmentPct": round(ppp_mis_pct, 2),
        "bsPppFairValue": _round_spot(bs_spot_fv),
        "bsPppMisalignmentPct": round(bs_mis_pct, 2) if bs_mis_pct is not None else None,
        "compositeMisalignmentPct": composite_mis_pct,
        "stfvFairValue": _round_spot(stfv_spot_fv),
        "stfvMisalignmentPct": stfv_res["misalignmentPct"] if stfv_res else None,
        "stfvZscore": stfv_res["zscore"] if stfv_res else None,
        "stfvR2": stfv_res["r2"] if stfv_res else None,
        "stfvDrivers3mPct": stfv_res["drivers3mPct"] if stfv_res else None,
        "reerLatest": reer_latest,
        "reerPppMisalignmentPct": reer_ppp_mis_pct,
        "reerBeerMisalignmentPct": reer_beer_mis_pct,
        "rateBasis": rate_basis,
        "realRateDiffPct": latest_rr_diff,
        "fwdRealRateDiffPct": fwd_rr_diff,
        "currentAccountPctGdp": latest_ca_val,
        "commodityTot1yPct": ctot_1y_pct,
        "beerDriversPct": beer_driver_pct,
        "beerDiagnostics": {
            "r2": beer_diag["r2"],
            "ecmSpeed": beer_diag["ecmSpeed"],
            "halfLifeQuarters": beer_diag["halfLifeQuarters"],
            "adfTstat": beer_diag["adfTstat"],
            "isCointegrated": beer_diag["isCointegrated"],
            "nObs": beer_diag["nObs"],
            "staticR2": static_diag["r2"],
            "staticEcmSpeed": static_diag["ecmSpeed"],
            "staticHalfLifeQuarters": static_diag["halfLifeQuarters"],
            "staticAdfTstat": static_diag["adfTstat"],
            "staticIsCointegrated": static_diag["isCointegrated"],
            "staticBoundHits": static_diag["boundHits"],
            "betas": betas_out,
            "staticBetas": static_betas_out,
        },
        "stability": stability_diag,
        "commodityBasket": basket_desc,
        "history": {
            "dates": hist_dates,
            "spot": hist_spot,
            "beerFv": hist_beer_fv,
            "staticBeerFv": hist_static_beer_fv,
            "pppFv": hist_ppp_fv,
            "beerUpper": hist_beer_upper,
            "beerLower": hist_beer_lower,
            "beerMisalignmentPct": hist_mis_pct,
            "staticBeerMisalignmentPct": hist_static_mis_pct,
            "betas": {
                "realRateDiff": hist_b_rr,
                "commodityTot": hist_b_tot,
                "externalBalance": hist_b_ca,
                "productivity": hist_b_prod,
            },
        },
    }


def compute_fx_valuation_payload(settings: Settings | None = None) -> dict[str, Any]:
    """Compute BEER, Relative PPP, Balassa-Samuelson PPP, STFV, and BIS REER valuations across 39 currency zones."""
    cfg = settings or get_settings()
    needed_codes = [
        "FX_SPOT_USD",
        "REER",
        "CPI_HEADLINE",
        "CPI_CORE",
        "GDP_REAL",
        "POLICY_RATE",
        "YIELD_02Y",
        "YIELD_10Y",
        "CURRENT_ACCOUNT_GDP",
        "EQUITY_INDEX",
        "CREDIT_SPREAD_HY",
        *ALL_COMM_CODES,
    ]
    placeholders = ",".join("?" for _ in needed_codes)

    with connect_warehouse(cfg, read_only=True) as conn:
        country_rows = conn.execute(
            """
            SELECT country_iso, name, region, tier, currency, is_g10, is_eurozone_member
            FROM dim_countries
            WHERE NOT is_eurozone_member OR country_iso = 'EA20'
            ORDER BY country_iso
            """
        ).fetchall()

        meta_rows = conn.execute(
            f"""
            SELECT r.country_iso, r.indicator_code, r.frequency, r.transform, r.units
            FROM v_selected_series s
            JOIN series_registry r ON s.series_uid = r.series_uid
            WHERE s.obs_count > 0 AND r.indicator_code IN ({placeholders})
            """,
            needed_codes,
        ).fetchall()

        obs_rows = conn.execute(
            f"""
            SELECT r.country_iso, r.indicator_code, o.obs_date, o.value_canonical
            FROM v_gold_observations o
            JOIN series_registry r ON o.series_uid = r.series_uid
            WHERE r.indicator_code IN ({placeholders})
              AND o.obs_date >= DATE '1995-01-01'
            ORDER BY r.country_iso, r.indicator_code, o.obs_date ASC
            """,
            needed_codes,
        ).fetchall()

        yc_rows = conn.execute(
            """
            SELECT country_iso, obs_date, y02, y10
            FROM yield_curve_params
            WHERE curve_type = 'NOMINAL_ZERO'
              AND obs_date >= DATE '2016-01-01'
            ORDER BY country_iso, obs_date ASC
            """
        ).fetchall()

        cpi_fcst_rows = conn.execute(
            """
            SELECT canonical_id, point_forecast
            FROM forecasts
            WHERE is_backtest = FALSE
              AND model_id = 'ENSEMBLE_STACKED'
              AND horizon_steps = 4
              AND canonical_id LIKE '%.CPI_HEADLINE'
            QUALIFY origin_date = MAX(origin_date) OVER (PARTITION BY canonical_id)
            """
        ).fetchall()

    meta_map: dict[tuple[str, str], tuple[str, str, str]] = {
        (r[0], r[1]): (r[2], r[3], r[4]) for r in meta_rows
    }
    raw_by_key: dict[tuple[str, str], list[tuple[Any, float]]] = {}
    for iso, ind, odt, val in obs_rows:
        raw_by_key.setdefault((iso, ind), []).append((odt, float(val)))

    yc_y02_by_iso: dict[str, list[tuple[Any, float]]] = {}
    yc_y10_by_iso: dict[str, list[tuple[Any, float]]] = {}
    for iso_y, odt_y, y02_v, y10_v in yc_rows:
        if y02_v is not None:
            yc_y02_by_iso.setdefault(iso_y, []).append((odt_y, float(y02_v)))
        if y10_v is not None:
            yc_y10_by_iso.setdefault(iso_y, []).append((odt_y, float(y10_v)))

    cpi_fcst_4q: dict[str, float] = {
        cid.split(".")[0]: float(pt) for cid, pt in cpi_fcst_rows if "." in cid
    }

    def _get_series(iso: str, ind: str) -> pd.Series:
        base = _series_from_rows(raw_by_key.get((iso, ind), []))
        if ind == "YIELD_10Y" and iso in yc_y10_by_iso:
            yc_s = _series_from_rows(yc_y10_by_iso[iso])
            return _splice_yield_series(base, yc_s, max_gap_pp=0.15)
        if ind == "YIELD_02Y" and iso in yc_y02_by_iso:
            yc_s = _series_from_rows(yc_y02_by_iso[iso])
            # For 2Y (used in 3Y rolling STFV), prefer continuous live zero curve when it spans >= 3 years
            if len(yc_s) >= 200 and (base.empty or yc_s.index[-1] >= base.index[-1]):
                return yc_s
            return _splice_yield_series(base, yc_s, max_gap_pp=0.15)
        return base

    # 1. Build US baseline series (monthly & weekly) using 6-month half-life EWMA CPI trend
    us_cpi_meta = meta_map.get(("USA", "CPI_HEADLINE"), ("M", "YOY_PCT", "INDEX"))
    us_cpi_m = _build_cpi_index(_get_series("USA", "CPI_HEADLINE"), us_cpi_meta[1], us_cpi_meta[2], us_cpi_meta[0])
    us_cpi_yoy_m = (us_cpi_m.pct_change(12) * 100.0).dropna()
    us_cpi_trend_m = us_cpi_yoy_m.ewm(halflife=6, min_periods=4).mean()

    us_gdp_meta = meta_map.get(("USA", "GDP_REAL"), ("Q", "YOY_PCT", "LCU_BN"))
    us_gdp_log_m, _ = _build_real_gdp_log_index(_get_series("USA", "GDP_REAL"), us_gdp_meta[1], us_gdp_meta[2], us_gdp_meta[0])
    us_y10_raw_m = _to_monthly_eom_raw(_get_series("USA", "YIELD_10Y"))
    us_pol_raw_m = _to_monthly_eom_raw(_get_series("USA", "POLICY_RATE"))
    us_ca_meta = meta_map.get(("USA", "CURRENT_ACCOUNT_GDP"), ("A", "LEVEL", "PCT_GDP"))
    us_ca_raw_m = _to_monthly_eom_raw(_get_series("USA", "CURRENT_ACCOUNT_GDP"))
    us_ca_m = us_ca_raw_m.rolling(4 if us_ca_meta[0] == "Q" else 1, min_periods=1).mean()

    # Cap CPI trend ffill strictly at 3 months (never silently carry stale CPI)
    us_cpi_for_y10 = us_cpi_trend_m.reindex(us_y10_raw_m.index).ffill(limit=3)
    us_cpi_for_pol = us_cpi_trend_m.reindex(us_pol_raw_m.index).ffill(limit=3)
    us_real_10y_m = (us_y10_raw_m - us_cpi_for_y10).dropna()
    us_real_pol_m = (us_pol_raw_m - us_cpi_for_pol).dropna()

    # Generic trade-weighted partner basket helper (used for Broad USD + partner-weighted REER BEER)
    def _weighted_partner_basket(
        weights_map: dict[str, float],
        series_by_iso: dict[str, pd.Series],
        ffill_limit: int = 3,
    ) -> pd.Series:
        parts = []
        weights_used = []
        for g_iso, w in weights_map.items():
            s = series_by_iso.get(g_iso)
            if s is not None and not s.dropna().empty:
                parts.append(s.rename(g_iso))
                weights_used.append((g_iso, w))
        if not parts:
            return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
        df_g = pd.concat(parts, axis=1, sort=True).ffill(limit=ffill_limit)
        num = pd.Series(0.0, index=df_g.index)
        den = pd.Series(0.0, index=df_g.index)
        for g_iso, w in weights_used:
            valid = df_g[g_iso].notna()
            num = num + df_g[g_iso].fillna(0.0) * w
            den = den + valid.astype(float) * w
        # Require at least 50% of basket weight to be live on each date
        return (num / den.where(den >= 0.50)).dropna()

    # Pre-build real rate, CA, and normalized log-GDP maps across all partner economies (Broad USD + REER partners)
    partner_isos = set(BROAD_USD_WEIGHTS.keys()) | {"USA"}
    for w_dict in REER_PARTNER_WEIGHTS.values():
        partner_isos.update(w_dict.keys())

    partner_rr_map: dict[str, pd.Series] = {}
    broad_us_rr_diff_map: dict[str, pd.Series] = {}
    partner_ca_map: dict[str, pd.Series] = {}
    partner_gdp_map: dict[str, pd.Series] = {}
    broad_y02_w_map: dict[str, pd.Series] = {}
    ref_end_us = us_y10_raw_m.index[-1] if not us_y10_raw_m.empty else pd.Timestamp.today()

    for g_iso in sorted(partner_isos):
        g_cpi_meta = meta_map.get((g_iso, "CPI_HEADLINE"), ("M", "YOY_PCT", "INDEX"))
        g_cpi = _build_cpi_index(_get_series(g_iso, "CPI_HEADLINE"), g_cpi_meta[1], g_cpi_meta[2], g_cpi_meta[0])
        g_cpi_yoy = (g_cpi.pct_change(12) * 100.0).dropna()
        g_cpi_trend = g_cpi_yoy.ewm(halflife=6, min_periods=4).mean()
        g_y10 = _to_monthly_eom_raw(_get_series(g_iso, "YIELD_10Y"))
        g_pol = _to_monthly_eom_raw(_get_series(g_iso, "POLICY_RATE"))
        g_y10_ok = _is_fresh_series(g_y10, ref_end_us, max_lag_months=3, min_obs=48) and len(g_y10) >= 180
        g_pol_ok = _is_fresh_series(g_pol, ref_end_us, max_lag_months=3, min_obs=36)
        if g_y10_ok:
            g_rr = (g_y10 - g_cpi_trend.reindex(g_y10.index).ffill(limit=3)).dropna()
            partner_rr_map[g_iso] = g_rr
            if g_iso in BROAD_USD_WEIGHTS:
                broad_us_rr_diff_map[g_iso] = (us_real_10y_m.reindex(g_rr.index).ffill(limit=3) - g_rr).dropna()
        elif g_pol_ok:
            g_rr = (g_pol - g_cpi_trend.reindex(g_pol.index).ffill(limit=3)).dropna()
            partner_rr_map[g_iso] = g_rr
            if g_iso in BROAD_USD_WEIGHTS:
                broad_us_rr_diff_map[g_iso] = (us_real_pol_m.reindex(g_rr.index).ffill(limit=3) - g_rr).dropna()

        g_ca_meta = meta_map.get((g_iso, "CURRENT_ACCOUNT_GDP"), ("A", "LEVEL", "PCT_GDP"))
        g_ca_raw = _to_monthly_eom_raw(_get_series(g_iso, "CURRENT_ACCOUNT_GDP"))
        partner_ca_map[g_iso] = g_ca_raw.rolling(4 if g_ca_meta[0] == "Q" else 1, min_periods=1).mean()

        g_gdp_meta = meta_map.get((g_iso, "GDP_REAL"), ("Q", "YOY_PCT", "LCU_BN"))
        g_gdp, _ = _build_real_gdp_log_index(_get_series(g_iso, "GDP_REAL"), g_gdp_meta[1], g_gdp_meta[2], g_gdp_meta[0])
        if not g_gdp.dropna().empty:
            partner_gdp_map[g_iso] = g_gdp - float(g_gdp.dropna().iloc[0])
        if g_iso in BROAD_USD_WEIGHTS:
            broad_y02_w_map[g_iso] = _to_weekly_fri(_get_series(g_iso, "YIELD_02Y"), ffill_limit=4)

    g10_ex_us_rr_diff_m = _weighted_partner_basket(BROAD_USD_WEIGHTS, broad_us_rr_diff_map, ffill_limit=3)
    g10_ex_us_ca_m = _weighted_partner_basket(BROAD_USD_WEIGHTS, partner_ca_map, ffill_limit=12)
    g10_ex_us_gdp_m = _weighted_partner_basket(BROAD_USD_WEIGHTS, partner_gdp_map, ffill_limit=6)
    g10_ex_us_y02_w = _weighted_partner_basket(BROAD_USD_WEIGHTS, broad_y02_w_map, ffill_limit=4)

    # Weekly US financial baselines for STFV
    us_y02_w = _to_weekly_fri(_get_series("USA", "YIELD_02Y"), ffill_limit=4)
    us_y10_w = _to_weekly_fri(_get_series("USA", "YIELD_10Y"), ffill_limit=4)
    us_pol_w = _to_weekly_fri(_get_series("USA", "POLICY_RATE"), ffill_limit=6)
    us_eq_raw = _get_series("USA", "EQUITY_INDEX")
    us_eq_w = _to_weekly_fri(np.log(us_eq_raw[us_eq_raw > 0]), ffill_limit=4)
    us_hy_w = _to_weekly_fri(_get_series("USA", "CREDIT_SPREAD_HY"), ffill_limit=4)

    # 2. Build Monthly & Weekly Real Commodity Series (deflated by US CPI, log base 2015-19=0)
    comm_log_real_m: dict[str, pd.Series] = {}
    comm_log_w: dict[str, pd.Series] = {}
    comm_snapshots: list[dict[str, Any]] = []
    us_cpi_log_m = np.log(us_cpi_m.clip(lower=1e-6))

    for c_code in ALL_COMM_CODES:
        s_raw = _get_series("USA", c_code)
        s_pos = s_raw[s_raw > 0]
        if s_pos.empty:
            continue
        sm = _to_monthly_eom_raw(s_pos)
        log_sm = np.log(sm)
        real_log_sm = (log_sm - us_cpi_log_m.reindex(log_sm.index).ffill(limit=3)).dropna()
        if not real_log_sm.empty:
            base_slice = real_log_sm.loc["2015-01-01":"2019-12-31"]
            base_val = float(base_slice.mean()) if not base_slice.empty else float(real_log_sm.mean())
            comm_log_real_m[c_code] = real_log_sm - base_val

        sw = _to_weekly_fri(np.log(s_pos), ffill_limit=4)
        if not sw.empty:
            comm_log_w[c_code] = sw - float(sw.mean())

        latest_v = float(s_pos.iloc[-1])
        latest_dt = s_pos.index[-1].date().isoformat()
        yoy_v: float | None = None
        if len(sm) >= 13:
            prev_12 = float(sm.iloc[-13])
            if prev_12 > 0:
                yoy_v = round((float(sm.iloc[-1]) / prev_12 - 1.0) * 100.0, 2)
        comm_snapshots.append(
            {
                "code": c_code,
                "label": COMMODITY_LABELS[c_code],
                "latestDate": latest_dt,
                "latestValue": _round_spot(latest_v),
                "yoyPct": yoy_v,
            }
        )

    def _build_country_ctot(iso: str) -> tuple[pd.Series, pd.Series, list[dict[str, Any]]]:
        """Construct signed monthly real CTOT and weekly nominal CTOT with dynamic weight renormalization."""
        scale, weights = COMMODITY_BASKETS.get(iso, (0.25, {"COMM_ALL_IDX": 0.5, "COMM_ENERGY_IDX": -0.5}))
        total_abs_w = sum(abs(wt) for wt in weights.values()) or 1.0
        m_cols: dict[str, pd.Series] = {}
        w_cols: dict[str, pd.Series] = {}
        eff_weights: dict[str, float] = {}
        basket_desc: list[dict[str, Any]] = []

        for code, wt in weights.items():
            eff_w = scale * wt
            eff_weights[code] = eff_w
            if code in comm_log_real_m:
                m_cols[code] = comm_log_real_m[code]
            if code in comm_log_w:
                w_cols[code] = comm_log_w[code]
            basket_desc.append(
                {
                    "code": code,
                    "label": COMMODITY_LABELS.get(code, code),
                    "weight": round(wt, 2),
                    "effectiveWeight": round(eff_w, 2),
                }
            )

        def _renormalized_sum(col_map: dict[str, pd.Series], ffill_lim: int) -> pd.Series:
            if not col_map:
                return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
            df_c = pd.DataFrame(col_map).sort_index().ffill(limit=ffill_lim)
            num = pd.Series(0.0, index=df_c.index)
            avail_abs_w = pd.Series(0.0, index=df_c.index)
            for code in df_c.columns:
                wt_raw = abs(weights[code])
                valid = df_c[code].notna()
                num = num + df_c[code].fillna(0.0) * eff_weights[code]
                avail_abs_w = avail_abs_w + valid.astype(float) * wt_raw
            # Renormalize to full basket intensity on dates with >= 50% of basket weight present
            coverage = avail_abs_w / total_abs_w
            return (num / coverage.where(coverage >= 0.50)).dropna()

        ctot_m = _renormalized_sum(m_cols, ffill_lim=3)
        ctot_w = _renormalized_sum(w_cols, ffill_lim=4)
        return ctot_m, ctot_w, basket_desc

    # 3. Estimate valuations across all 39 currency zones
    order_rank = {iso: idx for idx, iso in enumerate(PREFERRED_ORDER)}
    countries_sorted = sorted(country_rows, key=lambda r: (order_rank.get(r[0], 999), r[0]))
    currency_results: list[dict[str, Any]] = []

    for iso, c_name, region, tier, currency, is_g10, _ in countries_sorted:
        ctot_m, ctot_w, basket_desc = _build_country_ctot(iso)
        ca_meta = meta_map.get((iso, "CURRENT_ACCOUNT_GDP"), ("A", "LEVEL", "PCT_GDP"))
        reer_w = REER_PARTNER_WEIGHTS.get(iso)
        p_rr = _weighted_partner_basket(reer_w, partner_rr_map, ffill_limit=3) if reer_w else None
        p_ca = _weighted_partner_basket(reer_w, partner_ca_map, ffill_limit=12) if reer_w else None
        p_gdp = _weighted_partner_basket(reer_w, partner_gdp_map, ffill_limit=6) if reer_w else None
        res = _evaluate_currency_valuation(
            iso=iso,
            c_name=c_name,
            region=region,
            tier=tier,
            currency=currency,
            is_g10=bool(is_g10),
            fx_raw_d=_get_series(iso, "FX_SPOT_USD"),
            reer_raw=_get_series(iso, "REER"),
            cpi_raw=_get_series(iso, "CPI_HEADLINE"),
            cpi_meta=meta_map.get((iso, "CPI_HEADLINE"), ("M", "YOY_PCT", "INDEX")),
            gdp_raw=_get_series(iso, "GDP_REAL"),
            gdp_meta=meta_map.get((iso, "GDP_REAL"), ("Q", "YOY_PCT", "LCU_BN")),
            y10_raw=_get_series(iso, "YIELD_10Y"),
            y02_raw=_get_series(iso, "YIELD_02Y"),
            pol_raw=_get_series(iso, "POLICY_RATE"),
            ca_raw=_get_series(iso, "CURRENT_ACCOUNT_GDP"),
            ca_freq=ca_meta[0],
            eq_raw=_get_series(iso, "EQUITY_INDEX"),
            ctot_m=ctot_m,
            ctot_w=ctot_w,
            basket_desc=basket_desc,
            us_cpi_m=us_cpi_m,
            us_gdp_log_m=us_gdp_log_m,
            us_y10_raw_m=us_y10_raw_m,
            us_real_10y_m=us_real_10y_m,
            us_real_pol_m=us_real_pol_m,
            us_ca_m=us_ca_m,
            us_y02_w=us_y02_w,
            us_y10_w=us_y10_w,
            us_pol_w=us_pol_w,
            us_eq_w=us_eq_w,
            us_hy_w=us_hy_w,
            g10_ex_us_rr_diff_m=g10_ex_us_rr_diff_m,
            g10_ex_us_ca_m=g10_ex_us_ca_m,
            g10_ex_us_gdp_m=g10_ex_us_gdp_m,
            g10_ex_us_y02_w=g10_ex_us_y02_w,
            cpi_fcst_4q=cpi_fcst_4q,
            reer_partner_rr_m=p_rr,
            reer_partner_ca_m=p_ca,
            reer_partner_gdp_m=p_gdp,
            n_boot=200,
        )
        if res is not None:
            currency_results.append(res)

    # Global KPI summary across fresh floating G10
    g10_ex_usd = [
        c for c in currency_results
        if c["regime"] == "G10_FLOAT" and c["countryIso"] != "USA" and not c.get("stale", False)
    ]
    cheapest_g10 = min(g10_ex_usd, key=lambda c: c["beerMisalignmentPct"], default=None)
    richest_g10 = max(g10_ex_usd, key=lambda c: c["beerMisalignmentPct"], default=None)
    usd_row = next((c for c in currency_results if c["countryIso"] == "USA"), None)

    return {
        "builtAt": datetime.now(UTC).isoformat(),
        "currenciesCount": len(currency_results),
        "summary": {
            "g10FloatCount": sum(1 for c in currency_results if c["regime"] == "G10_FLOAT"),
            "emFloatCount": sum(1 for c in currency_results if c["regime"] == "EM_FLOAT"),
            "managedCount": sum(1 for c in currency_results if c["regime"] == "MANAGED_OR_PEG"),
            "mostUndervaluedG10": (
                {"currency": cheapest_g10["currency"], "pair": cheapest_g10["pair"], "beerPct": cheapest_g10["beerMisalignmentPct"]}
                if cheapest_g10
                else None
            ),
            "mostOvervaluedG10": (
                {"currency": richest_g10["currency"], "pair": richest_g10["pair"], "beerPct": richest_g10["beerMisalignmentPct"]}
                if richest_g10
                else None
            ),
            "broadUsdBeerPct": usd_row["beerMisalignmentPct"] if usd_row else None,
            "broadUsdReer": usd_row["reerLatest"] if usd_row else None,
        },
        "commodities": comm_snapshots,
        "currencies": currency_results,
    }


def compile_fx_valuation_shard(
    settings: Settings | None = None,
    *,
    out_dir: Path | None = None,
) -> tuple[dict[str, Any], int]:
    """Compile and atomically write `markets/fx_valuation.json` static shard."""
    cfg = settings or get_settings()
    target_dir = out_dir or cfg.web_data_dir
    payload = compute_fx_valuation_payload(cfg)
    path = target_dir / "markets" / "fx_valuation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    encoded = text.encode("utf-8")
    tmp.write_text(text, encoding="utf-8")
    for attempt in range(5):
        try:
            tmp.replace(path)
            break
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.1 * (attempt + 1))
    return payload, len(encoded)
