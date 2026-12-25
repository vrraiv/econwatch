"""Layer 1: Strictly Causal Weekly 6-Block Financial Conditions & Stress Index (FCI)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from econwatch.gar import (
    CISS_ISOS,
    COMMODITY_TOT_WEIGHTS,
    FCI_BLOCK_WEIGHTS,
    FULL_WINDOW_CURVE_ISOS,
    GAR_G10_ISOS,
    HIGH_INFL_RATE_ISOS,
    PEGGED_USD_ISOS,
    SOVCISS_ISOS,
    USD_ETF_EQUITY_ISOS,
)
from econwatch.gar.panel import (
    GarWarehouseCache,
    causal_robust_zscore,
    filter_series_as_of,
    get_domestic_as_of,
    get_global_as_of,
    week_ending_friday,
)

# 13-week truncated causal EWMA weights (halflife = 4 weeks, normalized to sum to 1)
_EWMA_HL = 4.0
_EWMA_RAW = np.array([0.5 ** (k / _EWMA_HL) for k in range(13)], dtype=float)  # k=0 is newest
EWMA13_WEIGHTS: np.ndarray = _EWMA_RAW / _EWMA_RAW.sum()

FCI_MIN_BURN_IN_WEEKS = 156  # 3 years
FCI_MAX_WINDOW_WEEKS = 520   # 10 years (prevents secular pre-2008 level drift)
FCI_MIN_COVERAGE = 0.55
VOL_WINSOR_MAD_MULT = 10.0   # ±10 * 1.4826 * MAD preserves 2008-10 and 2020-03 crash days


def _phi_log(s: pd.Series) -> pd.Series:
    """Symmetric log compression for high-inflation economies (ARG, TUR)."""
    return np.sign(s) * np.log1p(np.abs(s) / 2.0) * 2.0


def _to_ns(idx: pd.DatetimeIndex) -> np.ndarray:
    """Convert any pandas DatetimeIndex (s/ms/us/ns in pandas 2/3) to int64 nanoseconds."""
    return idx.astype("datetime64[ns]").asi8


def _causal_weekly_3close_median(daily: pd.Series, grid: pd.DatetimeIndex) -> pd.Series:
    """Strictly causal week-ending level: median of the last 3 trading closes `<= w` (within 14d)."""
    if daily.empty:
        return pd.Series(index=grid, dtype=float)
    s = daily.dropna().sort_index()
    idx_ns = _to_ns(s.index)
    grid_ns = _to_ns(grid)
    vals = s.to_numpy(dtype=float)
    out = np.full(len(grid), np.nan, dtype=float)
    max_stale_ns = 14 * 86_400 * 1_000_000_000

    for i, t_ns in enumerate(grid_ns):
        pos = int(np.searchsorted(idx_ns, t_ns, side="right"))
        if pos == 0:
            continue
        if t_ns - idx_ns[pos - 1] > max_stale_ns:
            continue
        lo = max(0, pos - 3)
        out[i] = float(np.median(vals[lo:pos]))
    return pd.Series(out, index=grid)


def causal_winsorized_realized_vol(
    daily: pd.Series,
    grid: pd.DatetimeIndex,
    *,
    vol_window: int = 21,
    mad_window: int = 252,
    mad_mult: float = VOL_WINSOR_MAD_MULT,
) -> pd.Series:
    """Strictly causal 21d annualized realized vol with trailing 252d ±10*1.4826*MAD return winsorization."""
    if len(daily) < vol_window + 10:
        return pd.Series(index=grid, dtype=float)
    s = daily.dropna().sort_index()
    s = s[s > 0]
    if len(s) < vol_window + 10:
        return pd.Series(index=grid, dtype=float)

    dlog = np.log(s / s.shift(1)).dropna()
    r = dlog.to_numpy(dtype=float)
    n = len(r)
    r_win = r.copy()
    for i in range(20, n):
        lo = max(0, i - mad_window + 1)
        hist = r[lo : i + 1]
        med = float(np.median(hist))
        mad_s = float(np.median(np.abs(hist - med))) * 1.4826
        if mad_s > 1e-6:
            cap = mad_mult * mad_s
            r_win[i] = float(np.clip(r[i], med - cap, med + cap))

    r_series = pd.Series(r_win, index=dlog.index)
    rvol = r_series.rolling(vol_window, min_periods=max(10, vol_window // 2)).std(ddof=1) * np.sqrt(252.0) * 100.0
    rvol = rvol.dropna()
    if rvol.empty:
        return pd.Series(index=grid, dtype=float)

    # Sample causally on W-FRI grid (latest obs <= w within 14d)
    idx_ns = _to_ns(rvol.index)
    grid_ns = _to_ns(grid)
    vals = rvol.to_numpy(dtype=float)
    out = np.full(len(grid), np.nan, dtype=float)
    max_stale_ns = 14 * 86_400 * 1_000_000_000
    for i, t_ns in enumerate(grid_ns):
        pos = int(np.searchsorted(idx_ns, t_ns, side="right"))
        if pos == 0 or (t_ns - idx_ns[pos - 1]) > max_stale_ns:
            continue
        out[i] = vals[pos - 1]
    return pd.Series(out, index=grid)


def _sample_causal_on_grid(
    s: pd.Series,
    grid: pd.DatetimeIndex,
    max_stale_days: int,
) -> pd.Series:
    """Strictly causal last-observation-carried-forward onto `grid` with hard staleness expiry."""
    if s.empty:
        return pd.Series(index=grid, dtype=float)
    clean = s.dropna().sort_index()
    idx_ns = _to_ns(clean.index)
    grid_ns = _to_ns(grid)
    vals = clean.to_numpy(dtype=float)
    out = np.full(len(grid), np.nan, dtype=float)
    max_stale_ns = int(max_stale_days * 86_400 * 1_000_000_000)
    for i, t_ns in enumerate(grid_ns):
        pos = int(np.searchsorted(idx_ns, t_ns, side="right"))
        if pos == 0 or (t_ns - idx_ns[pos - 1]) > max_stale_ns:
            continue
        out[i] = vals[pos - 1]
    return pd.Series(out, index=grid)


def _z_feature(
    s: pd.Series,
    *,
    min_periods: int = FCI_MIN_BURN_IN_WEEKS,
    max_window: int = FCI_MAX_WINDOW_WEEKS,
    clip: float = 4.5,
) -> pd.Series:
    return causal_robust_zscore(s, min_periods=min_periods, max_window=max_window, clip=clip)


def _combine_z_features(features: list[tuple[float, pd.Series]], grid: pd.DatetimeIndex) -> pd.Series:
    """Weighted average of already-standardized features, renormalizing cleanly across available legs."""
    if not features:
        return pd.Series(index=grid, dtype=float)
    num = np.zeros(len(grid), dtype=float)
    den = np.zeros(len(grid), dtype=float)
    for w, feat in features:
        aligned = feat.reindex(grid).to_numpy(dtype=float)
        ok = np.isfinite(aligned)
        num[ok] += w * aligned[ok]
        den[ok] += w
    out = np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), np.nan)
    return pd.Series(out, index=grid)


def _fci_regime_label(val: float) -> str:
    if val >= 1.5:
        return "Stressed"
    if val >= 0.5:
        return "Tight"
    if val <= -0.5:
        return "Loose"
    return "Normal"


def _apply_ewma13(arr: np.ndarray) -> np.ndarray:
    """Apply causal 13-week truncated EWMA (halflife=4w, renormalized if partial early history)."""
    n = len(arr)
    out = np.full(n, np.nan, dtype=float)
    for i in range(n):
        if not np.isfinite(arr[i]):
            continue
        lo = max(0, i - 12)
        seg = arr[lo : i + 1][::-1]  # newest first
        wts = EWMA13_WEIGHTS[: len(seg)]
        ok = np.isfinite(seg)
        if not np.any(ok):
            continue
        out[i] = float(np.sum(wts[ok] * seg[ok]) / np.sum(wts[ok]))
    return out


@dataclass
class CountryFciResult:
    country_iso: str
    fci_tier: str
    df: pd.DataFrame  # indexed by week-ending Friday obs_date
    latest_components: dict[str, Any]


def compute_country_fci(
    cache: GarWarehouseCache,
    iso3: str,
    as_of: date,
    *,
    include_revising: bool = False,
) -> CountryFciResult:
    """Compute strictly causal weekly 6-block FCI (`fci_spot_1w` and `fci_ewma13w`) through `as_of`."""
    end_fri = week_ending_friday(as_of)
    grid = pd.date_range("1995-01-06", pd.Timestamp(end_fri), freq="W-FRI")

    # Track actual latest trading date inside each week for `data_through_date` & `is_partial`
    eq_daily = get_domestic_as_of(cache, iso3, "EQUITY_INDEX", as_of)
    fx_daily = get_domestic_as_of(cache, iso3, "FX_SPOT_USD", as_of)
    latest_mkt_dt = as_of
    for s_m in (eq_daily, fx_daily):
        if not s_m.empty:
            d_m = s_m.index[-1].date()
            if d_m <= as_of:
                latest_mkt_dt = d_m
                break

    # CPI YoY (strictly lagged published series; asfreq('ME') ensures quarterly CPI shifts 12 calendar months, not 12 quarters!)
    cpi_loc = get_domestic_as_of(cache, iso3, "CPI_HEADLINE", as_of)
    cpi_meta = cache.domestic_meta.get((iso3, "CPI_HEADLINE"))
    cpi_lag_days = int(cpi_meta.gar_pub_lag_days) if cpi_meta is not None else 35
    if not cpi_loc.empty:
        cpi_loc_m = cpi_loc.resample("ME").last().asfreq("ME")
        cpi_yoy_loc = ((cpi_loc_m / cpi_loc_m.shift(12) - 1.0) * 100.0).dropna()
    else:
        cpi_yoy_loc = pd.Series(dtype=float)
    if not cpi_yoy_loc.empty and cpi_lag_days > 0:
        cpi_yoy_loc = cpi_yoy_loc.copy()
        cpi_yoy_loc.index = cpi_yoy_loc.index + pd.Timedelta(days=cpi_lag_days)
    cpi_yoy_w = _sample_causal_on_grid(cpi_yoy_loc, grid, max_stale_days=140)

    # ------------------------------------------------------------------
    # Block 1: rates_short (0.18) — daily BIS policy rate (backstopped pre/post by monthly POLICY_RATE)
    # ------------------------------------------------------------------
    pol_daily = get_domestic_as_of(cache, iso3, "POLICY_RATE_DAILY", as_of)
    pol_monthly = get_domestic_as_of(cache, iso3, "POLICY_RATE", as_of)
    if not pol_daily.empty:
        # Backstop pre-daily history AND any fresher post-daily monthly prints (e.g. IND)
        d0 = pol_daily.index[0]
        d1 = pol_daily.index[-1]
        parts_pol = [pol_daily]
        if not pol_monthly.empty:
            pre = pol_monthly.loc[pol_monthly.index < d0]
            post = pol_monthly.loc[pol_monthly.index > d1]
            if not pre.empty:
                parts_pol.insert(0, pre)
            if not post.empty:
                parts_pol.append(post)
        pol_comb = pd.concat(parts_pol).sort_index()
        pol_w = _sample_causal_on_grid(pol_comb, grid, max_stale_days=95)
    else:
        pol_w = _sample_causal_on_grid(pol_monthly, grid, max_stale_days=120)

    rates_feats: list[tuple[float, pd.Series]] = []
    if pol_w.notna().sum() >= FCI_MIN_BURN_IN_WEEKS + 52:
        d52 = pol_w - pol_w.shift(52)
        if iso3 in HIGH_INFL_RATE_ISOS:
            d52 = _phi_log(d52)
        rates_feats.append((0.65, _z_feature(d52)))
        # Deviation of real policy rate from trailing 5Y (260w) causal median (removes secular r* drift)
        real_pol = pol_w - cpi_yoy_w
        if iso3 in HIGH_INFL_RATE_ISOS:
            real_pol = _phi_log(real_pol)
        real_pol_dev = real_pol - real_pol.rolling(260, min_periods=104).median()
        if real_pol_dev.notna().sum() >= FCI_MIN_BURN_IN_WEEKS:
            rates_feats.append((0.35, _z_feature(real_pol_dev)))
    b_rates = _combine_z_features(rates_feats, grid)

    # ------------------------------------------------------------------
    # Block 2: term_curve (0.17)
    #   - 8 full-window daily-curve economies: unspliced daily -(y10 - y02) + 0.5*26w Δy10
    #     (using EA20_ALL for EA20, + sovereign spread for FRA/ITA/EA20)
    #   - AUS, NOR, + 9 monthly-yield economies: unspliced -(10Y - same-month avg policy rate)
    #   - SAU, ARG, TUR, IDN: omitted & renormalized
    # ------------------------------------------------------------------
    term_feats: list[tuple[float, pd.Series]] = []
    fci_tier = "SHORT_RATE_5LEG"
    if iso3 in FULL_WINDOW_CURVE_ISOS:
        curve_key = "EA20_ALL" if iso3 == "EA20" and ("EA20_ALL", "y10") in cache.curves else iso3
        y10_d = filter_series_as_of(cache.curves.get((curve_key, "y10")), as_of, lag_days=0)
        y02_d = filter_series_as_of(cache.curves.get((curve_key, "y02")), as_of, lag_days=0)
        # Fallback for EA20_ALL y02 -> EA20 y02 if needed
        if y02_d.empty and iso3 == "EA20":
            y02_d = filter_series_as_of(cache.curves.get(("EA20", "y02")), as_of, lag_days=0)
        y10_w = _sample_causal_on_grid(y10_d, grid, max_stale_days=35)
        y02_w = _sample_causal_on_grid(y02_d, grid, max_stale_days=35)
        if y10_w.notna().sum() >= FCI_MIN_BURN_IN_WEEKS and y02_w.notna().sum() >= FCI_MIN_BURN_IN_WEEKS:
            fci_tier = "DAILY_CURVE_6LEG"
            inv_slope = -(y10_w - y02_w)  # Positive = flatter/inverted = tighter
            dy10_26 = y10_w - y10_w.shift(26)
            term_feats.append((0.60, _z_feature(inv_slope)))
            term_feats.append((0.30, _z_feature(dy10_26)))
            if iso3 in {"FRA", "ITA"}:
                deu10 = _sample_causal_on_grid(
                    filter_series_as_of(cache.curves.get(("DEU", "y10")), as_of, lag_days=0),
                    grid,
                    max_stale_days=35,
                )
                term_feats.append((0.15, _z_feature(y10_w - deu10)))
            elif iso3 == "EA20" and ("EA20", "y10") in cache.curves:
                ea_aaa = _sample_causal_on_grid(
                    filter_series_as_of(cache.curves.get(("EA20", "y10")), as_of, lag_days=0),
                    grid,
                    max_stale_days=35,
                )
                term_feats.append((0.15, _z_feature(y10_w - ea_aaa)))
    elif iso3 not in {"SAU", "ARG", "TUR", "IDN"}:
        # Monthly 10Y minus same-month average policy rate (zero splice, zero mid-month policy artifact!)
        y10_m_raw = get_domestic_as_of(cache, iso3, "YIELD_10Y", as_of)
        if not y10_m_raw.empty:
            y10_m = y10_m_raw.resample("ME").mean().dropna()
            # Same-month average of policy rate
            pol_src = pol_daily if not pol_daily.empty else pol_monthly
            pol_m = pol_src.resample("ME").mean().dropna() if not pol_src.empty else pd.Series(dtype=float)
            if not pol_m.empty:
                aligned = pd.concat([y10_m.rename("y10"), pol_m.rename("pol")], axis=1).dropna()
                if len(aligned) >= 36:
                    fci_tier = "MONTHLY_YIELD_6LEG"
                    # Stamp monthly 10Y onto publication availability date so historical weeks also obey pub lag
                    y10_meta = cache.domestic_meta.get((iso3, "YIELD_10Y"))
                    y10_lag_days = int(y10_meta.gar_pub_lag_days) if y10_meta is not None else 45
                    inv_slope_m = -(aligned["y10"] - aligned["pol"])
                    dy10_6m = aligned["y10"] - aligned["y10"].shift(6)
                    if y10_lag_days > 0:
                        inv_slope_m = inv_slope_m.copy()
                        inv_slope_m.index = inv_slope_m.index + pd.Timedelta(days=y10_lag_days)
                        dy10_6m = dy10_6m.copy()
                        dy10_6m.index = dy10_6m.index + pd.Timedelta(days=y10_lag_days)
                    inv_slope_w = _sample_causal_on_grid(inv_slope_m, grid, max_stale_days=110)
                    dy10_w = _sample_causal_on_grid(dy10_6m, grid, max_stale_days=110)
                    term_feats.append((0.65, _z_feature(inv_slope_w)))
                    term_feats.append((0.35, _z_feature(dy10_w)))
                    if iso3 == "ITA":
                        deu10 = _sample_causal_on_grid(
                            filter_series_as_of(cache.curves.get(("DEU", "y10")), as_of, lag_days=0),
                            grid,
                            max_stale_days=35,
                        )
                        y10_ita_avail = aligned["y10"].copy()
                        if y10_lag_days > 0:
                            y10_ita_avail.index = y10_ita_avail.index + pd.Timedelta(days=y10_lag_days)
                        y10_w_ita = _sample_causal_on_grid(y10_ita_avail, grid, max_stale_days=110)
                        term_feats.append((0.15, _z_feature(y10_w_ita - deu10)))
    b_term = _combine_z_features(term_feats, grid)

    # ------------------------------------------------------------------
    # Block 3: credit_stress (0.25) — strictly credit-only (no VIX double-counting!)
    # ------------------------------------------------------------------
    cred_feats: list[tuple[float, pd.Series]] = []
    baa = get_global_as_of(cache, "US_BAA10Y", as_of, allow_revising=False)
    aaa = get_global_as_of(cache, "US_AAA10Y", as_of, allow_revising=False)
    baa_w = _sample_causal_on_grid(baa, grid, max_stale_days=21)
    aaa_w = _sample_causal_on_grid(aaa, grid, max_stale_days=21)
    qual_w = baa_w - aaa_w

    credit_source = "GLOBAL_US_BAA_QUAL"
    if iso3 in CISS_ISOS:
        ciss = get_global_as_of(cache, f"ECB_CISS_{iso3}", as_of, allow_revising=False)
        ciss_w = _sample_causal_on_grid(ciss, grid, max_stale_days=21)
        if ciss_w.notna().sum() >= FCI_MIN_BURN_IN_WEEKS:
            credit_source = f"ECB_CISS_{iso3}"
            cred_feats.append((0.65, _z_feature(ciss_w)))
        if iso3 in SOVCISS_ISOS:
            sov = get_global_as_of(cache, f"ECB_SOVCISS_{iso3}", as_of, allow_revising=False)
            sov_w = _sample_causal_on_grid(sov, grid, max_stale_days=21)
            if sov_w.notna().sum() >= FCI_MIN_BURN_IN_WEEKS:
                cred_feats.append((0.35, _z_feature(sov_w)))
        if baa_w.notna().sum() >= FCI_MIN_BURN_IN_WEEKS:
            # Backstop pre-CISS years (e.g. CHN < 2006)
            cred_feats.append((0.20, _z_feature(baa_w)))
    else:
        if baa_w.notna().sum() >= FCI_MIN_BURN_IN_WEEKS:
            cred_feats.append((0.60, _z_feature(baa_w)))
        if qual_w.notna().sum() >= FCI_MIN_BURN_IN_WEEKS:
            cred_feats.append((0.40, _z_feature(qual_w)))

    if include_revising:
        # Optional ablation with revising indices (OFR_FSI, NFCI_CREDIT, US_EBP)
        if iso3 == "USA":
            nfci_c = _sample_causal_on_grid(
                get_global_as_of(cache, "US_NFCI_CREDIT", as_of, allow_revising=True), grid, 28
            )
            ebp = _sample_causal_on_grid(
                get_global_as_of(cache, "US_EBP", as_of, allow_revising=True), grid, 95
            )
            if nfci_c.notna().sum() >= FCI_MIN_BURN_IN_WEEKS:
                cred_feats.append((0.25, _z_feature(nfci_c)))
            if ebp.notna().sum() >= FCI_MIN_BURN_IN_WEEKS:
                cred_feats.append((0.25, _z_feature(ebp)))
        else:
            ofr_key = "OFR_FSI_OAE" if iso3 in GAR_G10_ISOS else "OFR_FSI_EM"
            ofr = _sample_causal_on_grid(
                get_global_as_of(cache, ofr_key, as_of, allow_revising=True), grid, 21
            )
            if ofr.notna().sum() >= FCI_MIN_BURN_IN_WEEKS:
                cred_feats.append((0.30, _z_feature(ofr)))
    b_credit = _combine_z_features(cred_feats, grid)

    # ------------------------------------------------------------------
    # Block 4: equity_price (0.18) — real (CPI-deflated) 26w return + 52w drawdown
    # ------------------------------------------------------------------
    eq_w = _causal_weekly_3close_median(eq_daily, grid)
    eq_feats: list[tuple[float, pd.Series]] = []
    if eq_w.notna().sum() >= FCI_MIN_BURN_IN_WEEKS + 26:
        # Deflate by lagged local CPI (or US CPI for USD-denominated country ETFs)
        cpi_def_iso = "USA" if iso3 in USD_ETF_EQUITY_ISOS else iso3
        cpi_def = get_domestic_as_of(cache, cpi_def_iso, "CPI_HEADLINE", as_of)
        cpi_def_meta = cache.domestic_meta.get((cpi_def_iso, "CPI_HEADLINE"))
        cpi_def_lag = int(cpi_def_meta.gar_pub_lag_days) if cpi_def_meta is not None else 35
        if not cpi_def.empty:
            cpi_def_m = cpi_def.resample("ME").last().dropna()
            if cpi_def_lag > 0:
                cpi_def_m = cpi_def_m.copy()
                cpi_def_m.index = cpi_def_m.index + pd.Timedelta(days=cpi_def_lag)
            cpi_w = _sample_causal_on_grid(cpi_def_m, grid, max_stale_days=120)
            eq_real = (eq_w / cpi_w).where((eq_w > 0) & (cpi_w > 0))
            if eq_real.notna().sum() >= FCI_MIN_BURN_IN_WEEKS + 26:
                eq_use = eq_real
            else:
                eq_use = eq_w.where(eq_w > 0)
        else:
            eq_use = eq_w.where(eq_w > 0)

        ret26_neg = -np.log(eq_use / eq_use.shift(26)) * 100.0
        roll_hi52 = eq_use.rolling(52, min_periods=26).max()
        dd52_neg = -np.log(eq_use / roll_hi52) * 100.0  # >= 0, higher = deeper drawdown = tighter
        eq_feats.append((0.50, _z_feature(ret26_neg)))
        eq_feats.append((0.50, _z_feature(dd52_neg)))
    b_equity = _combine_z_features(eq_feats, grid)

    # ------------------------------------------------------------------
    # Block 5: market_vol (0.12) — 21d winsorized equity vol + FX vol + VIX/VXEEM
    # ------------------------------------------------------------------
    vol_feats: list[tuple[float, pd.Series]] = []
    eq_rvol = causal_winsorized_realized_vol(eq_daily, grid)
    if eq_rvol.notna().sum() >= FCI_MIN_BURN_IN_WEEKS:
        vol_feats.append((0.45, _z_feature(eq_rvol)))
    if iso3 not in PEGGED_USD_ISOS:
        fx_rvol = causal_winsorized_realized_vol(fx_daily, grid)
        if fx_rvol.notna().sum() >= FCI_MIN_BURN_IN_WEEKS:
            vol_feats.append((0.25, _z_feature(fx_rvol)))
    vix_w = _sample_causal_on_grid(get_global_as_of(cache, "US_VIX", as_of, allow_revising=False), grid, 21)
    if iso3 not in GAR_G10_ISOS:
        vxeem_w = _sample_causal_on_grid(get_global_as_of(cache, "EM_VXEEM", as_of, allow_revising=False), grid, 21)
        if vix_w.notna().sum() >= FCI_MIN_BURN_IN_WEEKS:
            vol_feats.append((0.15, _z_feature(vix_w)))
        if vxeem_w.notna().sum() >= FCI_MIN_BURN_IN_WEEKS:
            vol_feats.append((0.15, _z_feature(vxeem_w)))
    else:
        if vix_w.notna().sum() >= FCI_MIN_BURN_IN_WEEKS:
            vol_feats.append((0.30, _z_feature(vix_w)))
    b_vol = _combine_z_features(vol_feats, grid)

    # ------------------------------------------------------------------
    # Block 6: external_fx (0.10) — FX depreciation tightening + commodity ToT shock
    # ------------------------------------------------------------------
    ext_feats: list[tuple[float, pd.Series]] = []
    fx_w = _causal_weekly_3close_median(fx_daily, grid)
    if fx_w.notna().sum() >= FCI_MIN_BURN_IN_WEEKS + 26 and iso3 not in PEGGED_USD_ISOS:
        fx_pos = fx_w.where(fx_w > 0)
        fx_ret26 = np.log(fx_pos / fx_pos.shift(26)) * 100.0
        # USA FX_SPOT_USD is DTWEXBGS (+ = stronger USD = tighter US FCI).
        # Non-US FX_SPOT_USD is LCU/USD (+ = local depreciation = tighter EM/open-economy FCI).
        kappa = 1.0 if (iso3 == "USA" or iso3 not in GAR_G10_ISOS) else 0.45
        ext_feats.append((0.65 * kappa, _z_feature(fx_ret26)))

    w_br, w_cu, w_au = COMMODITY_TOT_WEIGHTS.get(iso3, (0.0, 0.0, 0.0))
    tot_parts: list[tuple[float, pd.Series]] = []
    for cw, cind in ((w_br, "COMM_BRENT"), (w_cu, "COMM_COPPER"), (w_au, "COMM_GOLD")):
        if abs(cw) < 1e-6:
            continue
        cs = filter_series_as_of(cache.commodities.get(cind), as_of, lag_days=0)
        cw_ser = _causal_weekly_3close_median(cs, grid).where(lambda x: x > 0)
        if cw_ser.notna().sum() >= FCI_MIN_BURN_IN_WEEKS + 26:
            # Negative sign: price drop hurts net exporter (+tighter); price surge hurts net importer (+tighter)
            tot_shock = -np.sign(cw) * np.log(cw_ser / cw_ser.shift(26)) * 100.0
            tot_parts.append((abs(cw), _z_feature(tot_shock)))
    if tot_parts:
        ext_feats.append((0.35, _combine_z_features(tot_parts, grid)))
    b_ext = _combine_z_features(ext_feats, grid)

    # ------------------------------------------------------------------
    # Combine 6 blocks -> raw composite, causal 15Y MAD scaling, and 13w EWMA
    # ------------------------------------------------------------------
    blocks = {
        "rates_short": b_rates,
        "term_curve": b_term,
        "credit_stress": b_credit,
        "equity_price": b_equity,
        "market_vol": b_vol,
        "external_fx": b_ext,
    }
    n = len(grid)
    block_mat = {k: v.reindex(grid).to_numpy(dtype=float) for k, v in blocks.items()}
    cov_w = np.zeros(n, dtype=float)
    raw_comp = np.zeros(n, dtype=float)
    eff_weights: dict[str, np.ndarray] = {k: np.zeros(n, dtype=float) for k in blocks}

    for k, w0 in FCI_BLOCK_WEIGHTS.items():
        ok = np.isfinite(block_mat[k])
        cov_w[ok] += w0

    valid_mask = cov_w >= FCI_MIN_COVERAGE
    for k, w0 in FCI_BLOCK_WEIGHTS.items():
        ok = valid_mask & np.isfinite(block_mat[k])
        eff_w = np.where(ok, w0 / np.where(valid_mask, cov_w, 1.0), 0.0)
        eff_weights[k] = eff_w
        raw_comp += np.where(ok, eff_w * block_mat[k], 0.0)

    raw_comp = np.where(valid_mask, raw_comp, np.nan)

    # Apply causal 13w truncated EWMA (hl=4w) to each weighted block contribution BEFORE final scaling
    # so sum(ewma_contrib_k) == raw_ewma_comp identically!
    raw_ewma_blocks: dict[str, np.ndarray] = {}
    for k in blocks:
        # Weighted block series (0 when missing on valid rows, NaN on invalid rows)
        wb = np.where(valid_mask, eff_weights[k] * np.nan_to_num(block_mat[k], nan=0.0), np.nan)
        raw_ewma_blocks[k] = _apply_ewma13(wb)
    raw_ewma_comp = np.where(
        valid_mask,
        sum(np.nan_to_num(raw_ewma_blocks[k], nan=0.0) for k in blocks),
        np.nan,
    )

    # Causal 10Y (520w) centering + MAD scaling on both spot and EWMA13w:
    # Centering each weighted block by its own causal trailing mean guarantees:
    #   (a) level-stationary zero-centered FCI (eliminating pre-2009 level drift), AND
    #   (b) exact additive block identity: sum_k contrib_k(w) == fci_ewma13w(w) identically!
    scale_spot = np.full(n, np.nan, dtype=float)
    scale_ewma = np.full(n, np.nan, dtype=float)
    fci_spot = np.full(n, np.nan, dtype=float)
    fci_ewma = np.full(n, np.nan, dtype=float)
    fci_pct = np.full(n, np.nan, dtype=float)
    centered_ewma_blocks: dict[str, np.ndarray] = {k: np.full(n, np.nan, dtype=float) for k in blocks}

    for i in range(n):
        if not np.isfinite(raw_comp[i]):
            continue
        lo = max(0, i - FCI_MAX_WINDOW_WEEKS + 1)
        w_sp = raw_comp[lo : i + 1]
        w_sp = w_sp[np.isfinite(w_sp)]
        if len(w_sp) >= 52:
            mean_sp = float(np.mean(w_sp))
            med_sp = float(np.median(w_sp))
            mad_sp = float(np.median(np.abs(w_sp - med_sp))) * 1.4826
            s_sp = max(mad_sp, 0.35)
        else:
            mean_sp = 0.0
            s_sp = 0.50
        scale_spot[i] = s_sp
        fci_spot[i] = (raw_comp[i] - mean_sp) / s_sp

        w_ew_mask = np.isfinite(raw_ewma_comp[lo : i + 1])
        w_ew = raw_ewma_comp[lo : i + 1][w_ew_mask]
        if len(w_ew) >= 52:
            med_ew = float(np.median(w_ew))
            mad_ew = float(np.median(np.abs(w_ew - med_ew))) * 1.4826
            s_ew = max(mad_ew, 0.35)
            # Center every block on the exact same valid indices so sum(b_k - mean(b_k)) == C - mean(C)
            sum_centered = 0.0
            for k in blocks:
                bk_win = np.nan_to_num(raw_ewma_blocks[k][lo : i + 1][w_ew_mask], nan=0.0)
                bk_c = float(np.nan_to_num(raw_ewma_blocks[k][i], nan=0.0)) - float(np.mean(bk_win))
                centered_ewma_blocks[k][i] = bk_c
                sum_centered += bk_c
        else:
            s_ew = 0.50
            sum_centered = 0.0
            for k in blocks:
                bk_c = float(np.nan_to_num(raw_ewma_blocks[k][i], nan=0.0))
                centered_ewma_blocks[k][i] = bk_c
                sum_centered += bk_c
        scale_ewma[i] = s_ew
        fci_ewma[i] = sum_centered / s_ew
        if len(w_ew) >= 26:
            fci_pct[i] = float(np.mean(w_ew <= raw_ewma_comp[i]) * 100.0)

    out_data: dict[str, Any] = {
        "fci_ewma13w": fci_ewma,
        "fci_spot_1w": fci_spot,
        "fci_percentile": fci_pct,
        "coverage_weight": cov_w,
        "fci_scale_s": scale_ewma,
    }
    for k in blocks:
        # Exact additive EWMA13w block contribution: sum_k contrib_k == fci_ewma13w
        out_data[f"{k}_contrib"] = np.where(
            np.isfinite(scale_ewma),
            centered_ewma_blocks[k] / np.where(np.isfinite(scale_ewma), scale_ewma, 1.0),
            np.nan,
        )
        out_data[f"{k}_z"] = block_mat[k]
        out_data[f"{k}_w"] = eff_weights[k]

    df = pd.DataFrame(out_data, index=grid)
    df = df.dropna(subset=["fci_ewma13w"]).copy()
    if df.empty:
        return CountryFciResult(country_iso=iso3, fci_tier=fci_tier, df=df, latest_components={})

    df["chg_1w"] = df["fci_ewma13w"] - df["fci_ewma13w"].shift(1)
    df["chg_4w"] = df["fci_ewma13w"] - df["fci_ewma13w"].shift(4)
    df["chg_13w"] = df["fci_ewma13w"] - df["fci_ewma13w"].shift(13)
    df["regime_label"] = [_fci_regime_label(float(v)) for v in df["fci_ewma13w"]]
    df["data_through_date"] = [
        min(ts.date(), latest_mkt_dt) if ts.date() == end_fri else ts.date()
        for ts in df.index
    ]
    df["is_partial"] = [
        bool(ts.date() == end_fri and latest_mkt_dt < end_fri)
        for ts in df.index
    ]

    last = df.iloc[-1]
    latest_components: dict[str, Any] = {
        "creditSource": credit_source,
        "usdEtfProxy": iso3 in USD_ETF_EQUITY_ISOS,
        "activeWeights": {k: round(float(last[f"{k}_w"]), 4) for k in blocks},
        "blockZ": {k: (round(float(last[f"{k}_z"]), 3) if np.isfinite(last[f"{k}_z"]) else None) for k in blocks},
        "blockContrib": {
            k: (round(float(last[f"{k}_contrib"]), 4) if np.isfinite(last[f"{k}_contrib"]) else None)
            for k in blocks
        },
        "fciScaleS": round(float(last["fci_scale_s"]), 4),
    }

    return CountryFciResult(
        country_iso=iso3,
        fci_tier=fci_tier,
        df=df,
        latest_components=latest_components,
    )


def compute_fci_delta_attribution(
    fci_df: pd.DataFrame,
    week_idx: int,
    delta_weeks: int,
) -> dict[str, float]:
    """Exact frozen-scale additive attribution of `fci_ewma13w[w] - fci_ewma13w[w - delta]`.

    Freezes `fci_scale_s` at `w - delta` for the 6 block deltas and isolates scale/weight drift
    in `scale_composition_adj` so `sum(bars) == fci_ewma13w[w] - fci_ewma13w[w - delta]` identically.
    """
    if week_idx < delta_weeks or week_idx >= len(fci_df):
        return {}
    cur = fci_df.iloc[week_idx]
    prev = fci_df.iloc[week_idx - delta_weeks]
    total_delta = float(cur["fci_ewma13w"] - prev["fci_ewma13w"])
    s_cur = float(cur["fci_scale_s"])
    s_prev = float(prev["fci_scale_s"])

    bars: dict[str, float] = {}
    sum_blocks = 0.0
    for k in FCI_BLOCK_WEIGHTS:
        # Raw EWMA weighted block value at cur & prev
        raw_cur = float(cur[f"{k}_contrib"]) * s_cur
        raw_prev = float(prev[f"{k}_contrib"]) * s_prev
        # Evaluate raw block change at frozen prior scale `s_prev`
        d_k = (raw_cur - raw_prev) / max(s_prev, 1e-6)
        bars[k] = round(d_k, 5)
        sum_blocks += d_k
    bars["scale_composition_adj"] = round(total_delta - sum_blocks, 5)
    return bars
