"""Layer 3: Slow-Moving 4-Pillar Macro-Prudential Early Warning System (EWS) Thermometer."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from econwatch.forecasting.panel import date_to_quarter_end, quarter_label
from econwatch.gar import EWS_PILLAR_WEIGHTS
from econwatch.gar.panel import (
    GarWarehouseCache,
    _effective_lag_days,
    get_domestic_as_of,
)

EWS_MIN_COVERAGE = 0.50
EWS_MAX_STALE_DAYS = 550  # Allow up to ~6 quarters of pub lag before expiring discontinued series


def _sample_availability_on_qgrid(
    s_q: pd.Series,
    lag_days: int,
    q_grid: pd.DatetimeIndex,
    as_of: date,
) -> pd.Series:
    """Stamp quarterly values onto `obs_date + lag_days` and sample causally onto `q_grid`.

    For every historical quarter-end `q_t` in `q_grid`, takes the latest observation whose
    availability date `obs_date + lag_days <= min(q_t, as_of)` within `EWS_MAX_STALE_DAYS`.
    This guarantees strict publication-lag causality across the entire history AND a single
    common as-of quarter across all economies.
    """
    if s_q.empty:
        return pd.Series(index=q_grid, dtype=float)
    clean = s_q.dropna().sort_index()
    if clean.empty:
        return pd.Series(index=q_grid, dtype=float)
    avail_dates = [d.date() + pd.Timedelta(days=int(lag_days)) for d in clean.index]
    avail_ns = pd.DatetimeIndex(avail_dates).astype("datetime64[ns]").asi8
    vals = clean.to_numpy(dtype=float)

    # Effective cutoff date at each grid point: historical quarter-end, clamped by `as_of` on final row
    eff_grid = pd.DatetimeIndex([min(ts.date(), as_of) for ts in q_grid]).astype("datetime64[ns]").asi8
    max_stale_ns = EWS_MAX_STALE_DAYS * 86_400 * 1_000_000_000

    out = np.full(len(q_grid), np.nan, dtype=float)
    for i, t_ns in enumerate(eff_grid):
        pos = int(np.searchsorted(avail_ns, t_ns, side="right"))
        if pos == 0:
            continue
        if t_ns - avail_ns[pos - 1] > max_stale_ns:
            continue
        out[i] = vals[pos - 1]
    return pd.Series(out, index=q_grid)


def _to_quarterly_last(s: pd.Series) -> pd.Series:
    if s.empty:
        return pd.Series(dtype=float)
    q = s.copy()
    q.index = pd.DatetimeIndex([pd.Timestamp(date_to_quarter_end(d.date())) for d in q.index])
    return q[~q.index.duplicated(keep="last")].sort_index()


def _ews_regime_label(score_0_100: float) -> str:
    if score_0_100 >= 80.0:
        return "High"
    if score_0_100 >= 65.0:
        return "Elevated"
    if score_0_100 >= 35.0:
        return "Moderate"
    return "Low"


def _asof_pooled_z(panel: pd.DataFrame, *, clip: float = 4.0, min_obs: int = 40) -> pd.DataFrame:
    """Strictly causal pooled cross-sectional + time-series robust standardization up to each quarter `q`.

    Uses ONLY observations `<= q` across all economies so zero future dispersion leaks into historical EWS.
    """
    out = pd.DataFrame(index=panel.index, columns=panel.columns, dtype=float)
    vals = panel.to_numpy(dtype=float)
    for i in range(len(panel)):
        hist = vals[: i + 1].ravel()
        hist = hist[np.isfinite(hist)]
        if len(hist) < min_obs:
            continue
        med = float(np.median(hist))
        mad = float(np.median(np.abs(hist - med))) * 1.4826
        scale = max(mad, float(np.std(hist, ddof=1)) if len(hist) > 2 else 0.5, 0.25)
        row = vals[i]
        out.iloc[i] = np.where(np.isfinite(row), np.clip((row - med) / scale, -clip, clip), np.nan)
    return out


def _asof_pooled_scale_zero_centered(panel: pd.DataFrame, *, clip: float = 4.0, min_obs: int = 40) -> pd.DataFrame:
    """Scale already-demeaned / hinge-centered panel by causal as-of pooled MAD/SD."""
    out = pd.DataFrame(index=panel.index, columns=panel.columns, dtype=float)
    vals = panel.to_numpy(dtype=float)
    for i in range(len(panel)):
        hist = vals[: i + 1].ravel()
        hist = hist[np.isfinite(hist)]
        if len(hist) < min_obs:
            continue
        mad = float(np.median(np.abs(hist - np.median(hist)))) * 1.4826
        scale = max(mad, float(np.std(hist, ddof=1)) if len(hist) > 2 else 0.5, 0.25)
        row = vals[i]
        out.iloc[i] = np.where(np.isfinite(row), np.clip(row / scale, -clip, clip), np.nan)
    return out


@dataclass
class EwsPanelResult:
    # country_iso -> DataFrame indexed by quarterly obs_date
    by_country: dict[str, pd.DataFrame]
    latest_pillars: dict[str, dict[str, Any]]


def compute_ews_panel(
    cache: GarWarehouseCache,
    as_of: date,
) -> EwsPanelResult:
    """Compute strictly causal 4-pillar EWS vulnerability thermometer across all cached economies."""
    isos = list(cache.economies)
    q_end = date_to_quarter_end(as_of)
    q_grid = pd.date_range("1995-03-31", pd.Timestamp(q_end), freq="QE")

    # Collect raw quarterly panels across all economies (enforcing per-series empirical pub lags)
    gap_raw = pd.DataFrame(index=q_grid, columns=isos, dtype=float)
    cred_3y = pd.DataFrame(index=q_grid, columns=isos, dtype=float)
    dsr_dem = pd.DataFrame(index=q_grid, columns=isos, dtype=float)
    dsr_raw = pd.DataFrame(index=q_grid, columns=isos, dtype=float)

    rhp_3y = pd.DataFrame(index=q_grid, columns=isos, dtype=float)
    rhp_dev20 = pd.DataFrame(index=q_grid, columns=isos, dtype=float)

    ca_raw = pd.DataFrame(index=q_grid, columns=isos, dtype=float)
    ca_d4 = pd.DataFrame(index=q_grid, columns=isos, dtype=float)

    reer_dev20 = pd.DataFrame(index=q_grid, columns=isos, dtype=float)

    pillar_asof: dict[str, dict[str, str | None]] = {iso: {} for iso in isos}

    for iso in isos:
        def _lag(ind_code: str, _iso: str = iso) -> int:
            meta = cache.domestic_meta.get((_iso, ind_code))
            return _effective_lag_days(_iso, ind_code, meta, cache.empirical_ca_lag_days)

        # Pillar 1: BIS Credit Gap + 3Y Credit Ratio Change + Private DSR (availability-stamped!)
        s_gap = _to_quarterly_last(get_domestic_as_of(cache, iso, "CREDIT_TO_GDP_GAP", as_of))
        if not s_gap.empty:
            gap_raw[iso] = _sample_availability_on_qgrid(s_gap, _lag("CREDIT_TO_GDP_GAP"), q_grid, as_of)
            pillar_asof[iso]["creditGap"] = quarter_label(s_gap.index[-1].date())
        else:
            pillar_asof[iso]["creditGap"] = None

        s_rat = _to_quarterly_last(get_domestic_as_of(cache, iso, "CREDIT_TO_GDP_RATIO", as_of))
        if len(s_rat) >= 13:
            reg = s_rat.asfreq("QE")
            d12 = (reg - reg.shift(12)).dropna()
            cred_3y[iso] = _sample_availability_on_qgrid(d12, _lag("CREDIT_TO_GDP_RATIO"), q_grid, as_of)
            pillar_asof[iso]["creditRatio"] = quarter_label(s_rat.index[-1].date())
        else:
            pillar_asof[iso]["creditRatio"] = None

        s_dsr = _to_quarterly_last(get_domestic_as_of(cache, iso, "PRIVATE_DSR", as_of))
        if len(s_dsr) >= 12:
            dsr_lag = _lag("PRIVATE_DSR")
            dsr_raw[iso] = _sample_availability_on_qgrid(s_dsr, dsr_lag, q_grid, as_of)
            # Causal country-demeaning (expanding mean up to t, min 12Q)
            exp_mean = s_dsr.expanding(min_periods=12).mean()
            dsr_dem[iso] = _sample_availability_on_qgrid((s_dsr - exp_mean).dropna(), dsr_lag, q_grid, as_of)
            pillar_asof[iso]["privateDsr"] = quarter_label(s_dsr.index[-1].date())
        else:
            pillar_asof[iso]["privateDsr"] = None

        # Pillar 2: Real Property Prices (CPI-deflated; 3Y growth + 20Q moving-average deviation)
        s_hp = _to_quarterly_last(get_domestic_as_of(cache, iso, "PROPERTY_PRICES", as_of))
        s_cpi = _to_quarterly_last(get_domestic_as_of(cache, iso, "CPI_HEADLINE", as_of))
        if len(s_hp) >= 13 and not s_cpi.empty:
            hp_lag = max(_lag("PROPERTY_PRICES"), _lag("CPI_HEADLINE"))
            hp_reg = s_hp.asfreq("QE")
            cpi_reg = s_cpi.asfreq("QE").ffill(limit=1)
            rhp = (hp_reg / cpi_reg).where((hp_reg > 0) & (cpi_reg > 0))
            ln_rhp = np.log(rhp) * 100.0
            rhp_3y[iso] = _sample_availability_on_qgrid((ln_rhp - ln_rhp.shift(12)).dropna(), hp_lag, q_grid, as_of)
            ma20 = ln_rhp.rolling(20, min_periods=12).mean()
            rhp_dev20[iso] = _sample_availability_on_qgrid((ln_rhp - ma20).dropna(), hp_lag, q_grid, as_of)
            pillar_asof[iso]["housing"] = quarter_label(s_hp.index[-1].date())
        else:
            pillar_asof[iso]["housing"] = None

        # Pillar 3: Current Account Deficit Hinge + 4Q deterioration
        s_ca = _to_quarterly_last(get_domestic_as_of(cache, iso, "CURRENT_ACCOUNT_GDP", as_of))
        if not s_ca.empty:
            ca_lag = _lag("CURRENT_ACCOUNT_GDP")
            ca_reg = s_ca.asfreq("QE")
            ca_raw[iso] = _sample_availability_on_qgrid(ca_reg.dropna(), ca_lag, q_grid, as_of)
            ca_d4[iso] = _sample_availability_on_qgrid((-(ca_reg - ca_reg.shift(4))).dropna(), ca_lag, q_grid, as_of)
            pillar_asof[iso]["currentAccount"] = quarter_label(s_ca.index[-1].date())
        else:
            pillar_asof[iso]["currentAccount"] = None

        # Pillar 4: REER Overvaluation (deviation of ln(REER) from causal trailing 20Q mean)
        s_reer = _to_quarterly_last(get_domestic_as_of(cache, iso, "REER", as_of))
        if len(s_reer) >= 13:
            reer_lag = _lag("REER")
            reer_reg = s_reer.asfreq("QE").where(lambda x: x > 0)
            ln_r = np.log(reer_reg) * 100.0
            ma20_r = ln_r.rolling(20, min_periods=12).mean()
            reer_dev20[iso] = _sample_availability_on_qgrid((ln_r - ma20_r).dropna(), reer_lag, q_grid, as_of)
            pillar_asof[iso]["reer"] = quarter_label(s_reer.index[-1].date())
        else:
            pillar_asof[iso]["reer"] = None

    # --- Pillar 1: Credit Boom (non-degenerate absolute Basel pp scale + pooled 3Y ratio + DSR) ---
    gap_scaled = np.clip((gap_raw + 2.0) / 6.0, 0.0, 3.0) - 0.5
    cred_3y_z = _asof_pooled_z(cred_3y)
    dsr_z = _asof_pooled_scale_zero_centered(dsr_dem)
    p_credit = pd.DataFrame(index=q_grid, columns=isos, dtype=float)
    for iso in isos:
        comp = pd.concat([gap_scaled[iso], cred_3y_z[iso], dsr_z[iso]], axis=1)
        p_credit[iso] = comp.mean(axis=1)

    # --- Pillar 2: Housing Valuation ---
    rhp_3y_z = _asof_pooled_z(rhp_3y)
    rhp_dev_z = _asof_pooled_z(rhp_dev20)
    p_housing = (rhp_3y_z.add(rhp_dev_z, fill_value=np.nan)) * 0.5
    # Where only one leg exists, fall back cleanly
    p_housing = p_housing.fillna(rhp_3y_z).fillna(rhp_dev_z)

    # --- Pillar 3: External Deficit Hinge ---
    ca_hinge = np.maximum(-0.5, (-ca_raw - 1.5) / 2.5)
    ca_d4_z = _asof_pooled_z(ca_d4)
    p_external = ca_hinge.add(0.35 * ca_d4_z.fillna(0.0))
    p_external = p_external.where(ca_raw.notna())

    # --- Pillar 4: REER Overvaluation ---
    p_reer = _asof_pooled_z(reer_dev20)

    # Combine 4 pillars with active-weight renormalization
    pillar_panels = {
        "credit_boom": p_credit,
        "housing_val": p_housing,
        "external_deficit": p_external,
        "reer_overval": p_reer,
    }
    raw_comp = pd.DataFrame(0.0, index=q_grid, columns=isos, dtype=float)
    cov_df = pd.DataFrame(0.0, index=q_grid, columns=isos, dtype=float)
    for pname, pw in EWS_PILLAR_WEIGHTS.items():
        p = pillar_panels[pname]
        ok = p.notna()
        cov_df = cov_df + ok.astype(float) * pw
        raw_comp = raw_comp + p.fillna(0.0) * pw

    raw_comp = raw_comp.where(cov_df >= EWS_MIN_COVERAGE) / cov_df.where(cov_df >= EWS_MIN_COVERAGE)
    # Re-standardize composite using strictly causal as-of pooled dispersion
    ews_z_panel = _asof_pooled_z(raw_comp, clip=3.5, min_obs=30)

    by_country: dict[str, pd.DataFrame] = {}
    latest_pillars: dict[str, dict[str, Any]] = {}

    for iso in isos:
        df = pd.DataFrame(
            {
                "ews_zscore": ews_z_panel[iso],
                "coverage_weight": cov_df[iso],
                "credit_boom_z": p_credit[iso],
                "housing_val_z": p_housing[iso],
                "external_deficit_z": p_external[iso],
                "reer_overval_z": p_reer[iso],
                "credit_gap_pp": gap_raw[iso],
                "credit_3y_chg_pp": cred_3y[iso],
                "private_dsr_pct": dsr_raw[iso],
                "real_house_3y_pct": rhp_3y[iso],
                "ca_gdp_pct": ca_raw[iso],
                "reer_misalign_pct": reer_dev20[iso],
            },
            index=q_grid,
        ).dropna(subset=["ews_zscore"])

        if not df.empty:
            scores = np.round(100.0 * norm.cdf(df["ews_zscore"].to_numpy(dtype=float)), 1)
            df["ews_score_0_100"] = scores
            df["regime_label"] = [_ews_regime_label(float(s)) for s in scores]
            last = df.iloc[-1]
            latest_pillars[iso] = {
                "asOfPeriods": pillar_asof[iso],
                "pillars": {
                    "credit_boom": {
                        "z": round(float(last["credit_boom_z"]), 2) if np.isfinite(last["credit_boom_z"]) else None,
                        "score": round(float(100.0 * norm.cdf(last["credit_boom_z"])), 1) if np.isfinite(last["credit_boom_z"]) else None,
                        "creditGapPp": round(float(last["credit_gap_pp"]), 1) if np.isfinite(last["credit_gap_pp"]) else None,
                        "credit3yChgPp": round(float(last["credit_3y_chg_pp"]), 1) if np.isfinite(last["credit_3y_chg_pp"]) else None,
                        "privateDsrPct": round(float(last["private_dsr_pct"]), 1) if np.isfinite(last["private_dsr_pct"]) else None,
                        "asOf": pillar_asof[iso].get("creditGap") or pillar_asof[iso].get("creditRatio"),
                    },
                    "housing_val": {
                        "z": round(float(last["housing_val_z"]), 2) if np.isfinite(last["housing_val_z"]) else None,
                        "score": round(float(100.0 * norm.cdf(last["housing_val_z"])), 1) if np.isfinite(last["housing_val_z"]) else None,
                        "realHouse3yPct": round(float(last["real_house_3y_pct"]), 1) if np.isfinite(last["real_house_3y_pct"]) else None,
                        "asOf": pillar_asof[iso].get("housing"),
                    },
                    "external_deficit": {
                        "z": round(float(last["external_deficit_z"]), 2) if np.isfinite(last["external_deficit_z"]) else None,
                        "score": round(float(100.0 * norm.cdf(last["external_deficit_z"])), 1) if np.isfinite(last["external_deficit_z"]) else None,
                        "caGdpPct": round(float(last["ca_gdp_pct"]), 1) if np.isfinite(last["ca_gdp_pct"]) else None,
                        "asOf": pillar_asof[iso].get("currentAccount"),
                    },
                    "reer_overval": {
                        "z": round(float(last["reer_overval_z"]), 2) if np.isfinite(last["reer_overval_z"]) else None,
                        "score": round(float(100.0 * norm.cdf(last["reer_overval_z"])), 1) if np.isfinite(last["reer_overval_z"]) else None,
                        "reerMisalignPct": round(float(last["reer_misalign_pct"]), 1) if np.isfinite(last["reer_misalign_pct"]) else None,
                        "asOf": pillar_asof[iso].get("reer"),
                    },
                },
            }
        by_country[iso] = df

    return EwsPanelResult(by_country=by_country, latest_pillars=latest_pillars)
