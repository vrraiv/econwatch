"""Publication-lag-aware expanding-window OOS backtester, nested stacked ensemble & split-conformal bands."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from econwatch.forecasting.models.ar_benchmark import (
    fit_ar_forecast,
    fit_random_walk_yield_forecast,
)
from econwatch.forecasting.models.base import ForecastOutput, horizon_bucket_for_quarter
from econwatch.forecasting.models.bottom_up_gdp import fit_bottom_up_gdp_forecast
from econwatch.forecasting.models.bvar_glp import fit_glp_bvar_forecast
from econwatch.forecasting.models.dfm_nowcast import fit_dfm_nowcast
from econwatch.forecasting.models.dra_macro_dns import fit_dra_macro_dns_forecast
from econwatch.forecasting.models.local_projections import fit_nonlinear_lp_forecast
from econwatch.forecasting.panel import CountryForecastPanel, add_quarters

_COL_FOR_INDICATOR: dict[str, str] = {
    "GDP_REAL": "GDP_YOY",
    "GDP_REAL_QOQ_SAAR": "GDP_QOQ_SAAR",
    "CPI_HEADLINE": "CPI_YOY",
    "CPI_CORE": "CORE_CPI_YOY",
    "UNEMPLOYMENT_RATE": "UNEMP",
    "POLICY_RATE": "POLICY_RATE",
    "YIELD_02Y": "YIELD_02Y",
    "YIELD_05Y": "YC_Y05",
    "YIELD_10Y": "YIELD_10Y",
    "YIELD_30Y": "YC_Y30",
    "SLOPE_2S10S": "SLOPE_2S10S",
}

# Real-time financial/market columns known immediately at quarter-end origin;
# National accounts (GDP) lag by 1 full quarter; monthly real/price indicators lag by ~1 month.
_NATIONAL_ACCOUNTS_COLS = {"GDP_LEVEL", "GDP_YOY", "GDP_QOQ_SAAR", "GDP_QOQ_LOG"}
_LAGGED_QUARTERLY_MACRO_COLS = {
    "GDP_LEVEL",
    "GDP_YOY",
    "GDP_QOQ_SAAR",
    "GDP_QOQ_LOG",
    "CPI_YOY",
    "CORE_CPI_YOY",
    "UNEMP",
    "IND_PROD_YOY",
    "CLI",
}
_REALTIME_MARKET_MONTHLY_COLS = {
    "POLICY_RATE",
    "YIELD_02Y",
    "YIELD_10Y",
    "CREDIT_SPREAD_HY",
    "EQUITY_INDEX_YOY",
    "EQUITY_INDEX_MOM",
    "EQUITY_INDEX_LOG_MOM",
    "FX_SPOT_USD_YOY",
    "FX_SPOT_USD_MOM",
    "FX_SPOT_USD_LOG_MOM",
}


@dataclass(slots=True)
class BacktestMetricRow:
    country_iso: str
    canonical_id: str
    model_family: str
    model_id: str
    horizon_steps: int
    n_eval_origins: int
    rmse: float
    mae: float
    crps: float
    rmse_ratio_vs_benchmark: float | None
    directional_hit_rate: float | None
    ensemble_weight: float | None = None


def _gaussian_crps(y_true: float, mu: float, sigma: float) -> float:
    """Closed-form Continuous Ranked Probability Score for Gaussian predictive distribution."""
    s = max(float(sigma), 1e-4)
    z = (y_true - mu) / s
    return float(s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi)))


def _truncate_panel(
    panel: CountryForecastPanel,
    origin_dt: date,
    *,
    simulate_pub_lags: bool = True,
) -> CountryForecastPanel:
    """Strictly truncate panel at historical `origin_dt` enforcing realistic publication lags.

    Matches the live information set at quarter-end `origin_dt`:
    - Real GDP & National Accounts components are observed only through `origin_dt - 1Q` (GDP nowcast lag).
    - Non-market monthly activity/CPI series are observed through `origin_dt - 1 month`.
    - Financial market & policy rate series are observed through `origin_dt`.
    """
    cut_ts = pd.Timestamp(origin_dt)
    q_core = (
        panel.quarterly_core[panel.quarterly_core.index <= cut_ts].copy()
        if not panel.quarterly_core.empty
        else panel.quarterly_core.copy()
    )
    comp_lvl = (
        panel.gdp_components_level[panel.gdp_components_level.index <= cut_ts].copy()
        if not panel.gdp_components_level.empty
        else panel.gdp_components_level.copy()
    )
    comp_yoy = (
        panel.gdp_components_yoy[panel.gdp_components_yoy.index <= cut_ts].copy()
        if not panel.gdp_components_yoy.empty
        else panel.gdp_components_yoy.copy()
    )
    m_ind = (
        panel.monthly_indicators[panel.monthly_indicators.index <= cut_ts].copy()
        if not panel.monthly_indicators.empty
        else panel.monthly_indicators.copy()
    )

    if simulate_pub_lags:
        gdp_cut_ts = pd.Timestamp(add_quarters(origin_dt, -1))
        for col in _LAGGED_QUARTERLY_MACRO_COLS:
            if col in q_core.columns:
                q_core.loc[q_core.index > gdp_cut_ts, col] = np.nan
        if not comp_lvl.empty:
            comp_lvl = comp_lvl[comp_lvl.index <= gdp_cut_ts]
        if not comp_yoy.empty:
            comp_yoy = comp_yoy[comp_yoy.index <= gdp_cut_ts]

        # Monthly activity & price releases lag ~1 month behind quarter-end
        m_lag_ts = pd.Timestamp(origin_dt - timedelta(days=28))
        for col in m_ind.columns:
            if col not in _REALTIME_MARKET_MONTHLY_COLS:
                m_ind.loc[m_ind.index > m_lag_ts, col] = np.nan

    return CountryForecastPanel(
        country_iso=panel.country_iso,
        as_of_date=origin_dt,
        quarterly_core=q_core,
        gdp_components_level=comp_lvl,
        gdp_components_yoy=comp_yoy,
        monthly_indicators=m_ind,
        latest_curve_meta=dict(panel.latest_curve_meta),
        gdp_is_native_yoy=panel.gdp_is_native_yoy,
    )


def _solve_convex_stacking_weights(
    err_matrix: np.ndarray,
    *,
    ridge_shrink: float = 0.04,
) -> np.ndarray:
    """Solve min_{w>=0, sum(w)=1} mean((E @ w)^2) + ridge * ||w - 1/M||^2 with scale-normalized fallback."""
    n_obs, m = err_matrix.shape
    if m == 1:
        return np.array([1.0], dtype=float)
    w_eq = np.full(m, 1.0 / m, dtype=float)
    if n_obs < 3:
        return w_eq

    col_rmses = np.sqrt(np.mean(err_matrix**2, axis=0))
    scale = max(float(np.median(col_rmses)), 1e-4)
    E_s = err_matrix / scale

    def obj(w: np.ndarray) -> float:
        comb = E_s @ w
        return float(np.mean(comb**2) + ridge_shrink * np.sum((w - w_eq) ** 2))

    res = minimize(
        obj,
        w_eq,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
    )
    if res.success and np.all(np.isfinite(res.x)):
        w = np.clip(res.x, 0.0, 1.0)
        if w.sum() > 0:
            return w / w.sum()

    inv_sq = 1.0 / np.maximum(col_rmses, 1e-3) ** 2
    return inv_sq / inv_sq.sum()


_LAGGED_MACRO_INDS = {
    "GDP_REAL",
    "GDP_REAL_QOQ_SAAR",
    "CPI_HEADLINE",
    "CPI_CORE",
    "UNEMPLOYMENT_RATE",
}


def _obs_cutoff_for_indicator(cid: str, origin_dt: date) -> date:
    """Return latest target_date whose realized actual is known at `origin_dt` under publication lags."""
    ind_code = cid.split(".", 1)[-1]
    return add_quarters(origin_dt, -1) if ind_code in _LAGGED_MACRO_INDS else origin_dt


def _split_conformal_quantiles(
    pt_forecast: float,
    oos_signed_resids: np.ndarray,
    se_fallback: float,
    *,
    horizon_scale: float = 1.0,
) -> tuple[float, float, float, float, float, bool]:
    """Compute finite-sample split-conformal [q10, q25, q50, q75, q90] strictly from OOS residuals.

    Residual convention: r_k = actual_k - pred_k, so future actual lies in pt + [q_lo, q_hi].
    `horizon_scale` (>= 1.0) widens bands by sqrt(h / nh) when extrapolating beyond the longest
    evaluated backtest horizon (e.g. h=6, 8 borrowing nh=4 residuals).
    """
    r = oos_signed_resids[np.isfinite(oos_signed_resids)] * max(horizon_scale, 1.0)
    n = len(r)
    if n < 5:
        q10 = pt_forecast - 1.2816 * se_fallback
        q25 = pt_forecast - 0.6745 * se_fallback
        q75 = pt_forecast + 0.6745 * se_fallback
        q90 = pt_forecast + 1.2816 * se_fallback
        return (round(q10, 4), round(q25, 4), round(pt_forecast, 4), round(q75, 4), round(q90, 4), False)

    if n >= 8:
        # Exact finite-sample order-statistic levels for asymmetric two-sided split conformal
        lvl_10 = max(0.0, min(1.0, math.floor((n + 1) * 0.10) / n))
        lvl_25 = max(0.0, min(1.0, math.floor((n + 1) * 0.25) / n))
        lvl_75 = max(0.0, min(1.0, math.ceil((n + 1) * 0.75) / n))
        lvl_90 = max(0.0, min(1.0, math.ceil((n + 1) * 0.90) / n))
        r10 = float(np.quantile(r, lvl_10, method="lower"))
        r25 = float(np.quantile(r, lvl_25, method="lower"))
        r75 = float(np.quantile(r, lvl_75, method="higher"))
        r90 = float(np.quantile(r, lvl_90, method="higher"))
        # If OOS residuals are strictly one-sided (e.g. a boom regime where r10 >= 0 or r90 <= 0),
        # asymmetric quantiles would collapse one wing of the fan chart onto pt_forecast; fall back
        # to symmetric split conformal which preserves >=80%/50% finite-sample coverage coherently.
        if r10 < 0.0 and r25 < 0.0 and r75 > 0.0 and r90 > 0.0:
            q10 = pt_forecast + r10
            q25 = pt_forecast + r25
            q75 = pt_forecast + r75
            q90 = pt_forecast + r90
            q10 = min(q10, q25, pt_forecast)
            q90 = max(q90, q75, pt_forecast)
            return (round(q10, 4), round(q25, 4), round(pt_forecast, 4), round(q75, 4), round(q90, 4), True)

    # 5 <= n < 8: exact finite-sample symmetric split conformal (no coverage-breaking parametric blend!)
    abs_r = np.abs(r)
    lvl_80 = min(1.0, math.ceil((n + 1) * 0.80) / n)
    lvl_50 = min(1.0, math.ceil((n + 1) * 0.50) / n)
    half_80 = float(np.quantile(abs_r, lvl_80, method="higher"))
    half_50 = min(half_80, float(np.quantile(abs_r, lvl_50, method="higher")))
    return (
        round(pt_forecast - half_80, 4),
        round(pt_forecast - half_50, 4),
        round(pt_forecast, 4),
        round(pt_forecast + half_50, 4),
        round(pt_forecast + half_80, 4),
        True,
    )


def run_country_backtest_and_stack(
    panel: CountryForecastPanel,
    live_forecasts: list[ForecastOutput],
    *,
    us_exog_history: pd.DataFrame | None = None,
    us_panel_full: CountryForecastPanel | None = None,
    us_bvar_cache: dict[date, pd.DataFrame] | None = None,
    n_origins: int = 16,
    eval_horizons: tuple[int, ...] = (0, 1, 2, 4),
    include_dfm_backtest: bool = True,
) -> tuple[list[ForecastOutput], list[BacktestMetricRow]]:
    """Run publication-lag-aware expanding backtest, nested OOS stacking, and finite-sample conformal bands.

    Zero lookahead:
    - At every origin `o_dt`, national accounts lag 1Q and non-market monthly series lag 1M (matching live!).
    - For `ENSEMBLE_STACKED`, leaderboard metrics and split-conformal bands are computed strictly on
      **nested out-of-sample** errors where stacking weights at origin `o_k` are fit ONLY on errors
      whose targets were already realized by `o_k` (`target_dt <= o_k`).
    """
    q_core = panel.quarterly_core
    if q_core.empty or "GDP_YOY" not in q_core.columns:
        return live_forecasts, []

    gdp_dates = sorted(q_core["GDP_YOY"].dropna().index)
    if len(gdp_dates) < 36:
        return live_forecasts, []

    # Expanding quarter-end origins where h=0 (current quarter GDP) has realized truth available
    max_origin_idx = len(gdp_dates) - 1
    min_origin_idx = max(28, max_origin_idx - n_origins)
    eval_origins = [d.date() for d in gdp_dates[min_origin_idx:max_origin_idx]]
    if len(eval_origins) < 6:
        return live_forecasts, []

    # Record tuple: (origin_dt, target_dt, pred, actual, origin_anchor_val, se, family)
    bt_records: dict[
        tuple[str, str, int], list[tuple[date, date, float, float, float, float, str]]
    ] = {}

    def _lookup_actual(ind_code: str, target_dt: date) -> float | None:
        col = _COL_FOR_INDICATOR.get(ind_code)
        if not col or col not in q_core.columns:
            return None
        ts = pd.Timestamp(target_dt)
        if ts not in q_core.index:
            return None
        val = q_core.loc[ts, col]
        if pd.isna(val):
            return None
        if ind_code == "SLOPE_2S10S":
            return float(val) * 100.0
        return float(val)

    def _record_list(fcsts: list[ForecastOutput], origin_dt: date, sub_q: pd.DataFrame) -> None:
        for f in fcsts:
            actual = _lookup_actual(f.indicator_code, f.target_date)
            if actual is None:
                continue
            col = _COL_FOR_INDICATOR.get(f.indicator_code)
            # Anchor directional hit rate against the last value actually KNOWN at origin_dt!
            if col and col in sub_q.columns and sub_q[col].notna().any():
                origin_val = float(sub_q[col].dropna().iloc[-1])
            else:
                origin_val = actual
            if f.indicator_code == "SLOPE_2S10S":
                origin_val *= 100.0
            key = (f.canonical_id, f.model_id, f.horizon_steps)
            bt_records.setdefault(key, []).append(
                (origin_dt, f.target_date, f.point_forecast, actual, origin_val, f.std_error, f.model_family)
            )

    h_list = list(eval_horizons)
    h_yield_list = [h for h in h_list if h >= 1]
    h_nowcast_list = [h for h in h_list if h <= 2]

    for o_dt in eval_origins:
        sub_panel = _truncate_panel(panel, o_dt, simulate_pub_lags=True)
        us_sub: pd.DataFrame | None = None
        us_fut_sub: pd.DataFrame | None = None
        if panel.country_iso != "USA" and us_exog_history is not None and not us_exog_history.empty:
            exog_cols = list(us_exog_history.columns)
            # Enforce identical publication lags on US exogenous predictors (no origin-quarter US GDP leak!)
            if us_panel_full is not None:
                us_trunc = _truncate_panel(us_panel_full, o_dt, simulate_pub_lags=True)
                keep_us = [c for c in exog_cols if c in us_trunc.quarterly_core.columns]
                us_sub = us_trunc.quarterly_core[keep_us].copy()
                if us_bvar_cache is not None:
                    if o_dt not in us_bvar_cache:
                        _, us_p = fit_glp_bvar_forecast(
                            us_trunc.quarterly_core,
                            country_iso="USA",
                            origin_date=o_dt,
                            horizons=[0, 1, 2, 3, 4],
                            n_draws=60,
                            is_backtest=True,
                        )
                        us_bvar_cache[o_dt] = us_p
                    us_fut_sub = us_bvar_cache.get(o_dt)
            else:
                us_sub = us_exog_history[us_exog_history.index <= pd.Timestamp(o_dt)].copy()
                us_lag_cut = pd.Timestamp(add_quarters(o_dt, -1))
                for c in _LAGGED_QUARTERLY_MACRO_COLS:
                    if c in us_sub.columns:
                        us_sub.loc[us_sub.index > us_lag_cut, c] = np.nan

        # 1. Benchmarks (skip h=0 for real-time POLICY_RATE which is already observed at origin_dt)
        for col_name, (ind_code, tfm) in [
            ("GDP_YOY", ("GDP_REAL", "YOY_PCT")),
            ("GDP_QOQ_SAAR", ("GDP_REAL_QOQ_SAAR", "QOQ_SAAR")),
            ("CPI_YOY", ("CPI_HEADLINE", "YOY_PCT")),
            ("CORE_CPI_YOY", ("CPI_CORE", "YOY_PCT")),
            ("UNEMP", ("UNEMPLOYMENT_RATE", "LEVEL")),
            ("POLICY_RATE", ("POLICY_RATE", "LEVEL")),
        ]:
            if col_name in sub_panel.quarterly_core.columns:
                ar_hs = h_yield_list if col_name == "POLICY_RATE" else h_list
                _record_list(
                    fit_ar_forecast(
                        sub_panel.quarterly_core[col_name],
                        country_iso=panel.country_iso,
                        indicator_code=ind_code,
                        target_transform=tfm,
                        origin_date=o_dt,
                        horizons=ar_hs,
                        is_backtest=True,
                    ),
                    o_dt,
                    sub_panel.quarterly_core,
                )

        for col_name, ind_code, tfm in [
            ("YIELD_02Y", "YIELD_02Y", "LEVEL"),
            ("YC_Y05", "YIELD_05Y", "LEVEL"),
            ("YIELD_10Y", "YIELD_10Y", "LEVEL"),
            ("YC_Y30", "YIELD_30Y", "LEVEL"),
        ]:
            if col_name in sub_panel.quarterly_core.columns and h_yield_list:
                _record_list(
                    fit_random_walk_yield_forecast(
                        sub_panel.quarterly_core[col_name],
                        country_iso=panel.country_iso,
                        indicator_code=ind_code,
                        target_transform=tfm,
                        origin_date=o_dt,
                        horizons=h_yield_list,
                        is_backtest=True,
                    ),
                    o_dt,
                    sub_panel.quarterly_core,
                )

        # 2. GLP Empirical-Bayes BVAR with COVID SV, Ragged-Edge Conditioning & US Spillover Conditioning
        bvar_fcsts, _ = fit_glp_bvar_forecast(
            sub_panel.quarterly_core,
            country_iso=panel.country_iso,
            origin_date=o_dt,
            horizons=h_list,
            us_exog_history=us_sub,
            us_exog_future=us_fut_sub,
            n_draws=100,
            is_backtest=True,
        )
        _record_list(bvar_fcsts, o_dt, sub_panel.quarterly_core)

        # 3. State-Dependent Nonlinear Local Projections
        lp_fcsts = fit_nonlinear_lp_forecast(
            sub_panel.quarterly_core,
            country_iso=panel.country_iso,
            origin_date=o_dt,
            horizons=h_list,
            us_exog_history=us_sub,
            is_backtest=True,
        )
        _record_list(lp_fcsts, o_dt, sub_panel.quarterly_core)

        # 4. Bottom-Up GDP Expenditure Bridge (Nowcast h=0..2Q)
        if h_nowcast_list:
            bu_fcsts = fit_bottom_up_gdp_forecast(
                sub_panel,
                origin_date=o_dt,
                horizons=h_nowcast_list,
                is_backtest=True,
            )
            _record_list(bu_fcsts, o_dt, sub_panel.quarterly_core)

        # 5. DRA Fixed-Tau Macro-DNS Yield Curve Model
        if h_yield_list:
            dns_fcsts = fit_dra_macro_dns_forecast(
                sub_panel,
                origin_date=o_dt,
                horizons=h_yield_list,
                n_draws=100,
                is_backtest=True,
            )
            _record_list(dns_fcsts, o_dt, sub_panel.quarterly_core)

        # 6. DynamicFactorMQ Nowcaster (run on EVERY origin so sample size matches other models!)
        if include_dfm_backtest and h_nowcast_list:
            dfm_fcsts = fit_dfm_nowcast(
                sub_panel,
                origin_date=o_dt,
                horizons=h_nowcast_list,
                is_backtest=True,
                compute_news=False,
            )
            _record_list(dfm_fcsts, o_dt, sub_panel.quarterly_core)

    # Aggregate individual-model backtest metrics per (canonical_id, model_id, horizon_steps)
    metrics_rows: list[BacktestMetricRow] = []
    rmse_lookup: dict[tuple[str, str, int], float] = {}

    bench_rmse: dict[tuple[str, int], float] = {}
    for (cid, mid, h), recs in bt_records.items():
        if mid in {"AR_BENCHMARK", "RW_YIELD"} and len(recs) >= 3:
            errs = np.array([p - a for _, _, p, a, _, _, _ in recs], dtype=float)
            bench_rmse[(cid, h)] = float(np.sqrt(np.mean(errs**2)))

    for (cid, mid, h), recs in sorted(bt_records.items()):
        if len(recs) < 3:
            continue
        preds = np.array([p for _, _, p, _, _, _, _ in recs], dtype=float)
        actuals = np.array([a for _, _, _, a, _, _, _ in recs], dtype=float)
        origs = np.array([o for _, _, _, _, o, _, _ in recs], dtype=float)
        ses = np.array([s for _, _, _, _, _, s, _ in recs], dtype=float)
        family = recs[0][6]

        errs = preds - actuals
        rmse = float(np.sqrt(np.mean(errs**2)))
        mae = float(np.mean(np.abs(errs)))
        crps = float(np.mean([_gaussian_crps(a, p, s) for a, p, s in zip(actuals, preds, ses)]))

        pred_dir = np.sign(preds - origs)
        act_dir = np.sign(actuals - origs)
        nz = act_dir != 0
        hit_rate = float(np.mean(pred_dir[nz] == act_dir[nz]) * 100.0) if nz.any() else None

        b_r = bench_rmse.get((cid, h))
        ratio = round(rmse / b_r, 3) if (b_r is not None and b_r > 1e-6) else None

        rmse_lookup[(cid, mid, h)] = rmse
        metrics_rows.append(
            BacktestMetricRow(
                country_iso=panel.country_iso,
                canonical_id=cid,
                model_family=family,
                model_id=mid,
                horizon_steps=h,
                n_eval_origins=len(recs),
                rmse=round(rmse, 4),
                mae=round(mae, 4),
                crps=round(crps, 4),
                rmse_ratio_vs_benchmark=ratio,
                directional_hit_rate=round(hit_rate, 1) if hit_rate is not None else None,
            )
        )

    def _nearest_eval_h(h: int) -> int:
        return min(eval_horizons, key=lambda eh: abs(eh - h))

    ratio_map = {
        (m.canonical_id, m.model_id, m.horizon_steps): m.rmse_ratio_vs_benchmark
        for m in metrics_rows
    }
    for f in live_forecasts:
        nh = _nearest_eval_h(f.horizon_steps)
        r_val = ratio_map.get((f.canonical_id, f.model_id, nh))
        if r_val is not None:
            f.backtest_rmse_ratio_vs_ar = r_val

    # Group ALL live models (including AR_BENCHMARK / RW_YIELD so stack can incorporate benchmark discipline!)
    by_cid_target: dict[tuple[str, date], list[ForecastOutput]] = {}
    for f in live_forecasts:
        if f.model_id != "ENSEMBLE_STACKED":
            by_cid_target.setdefault((f.canonical_id, f.target_date), []).append(f)

    ensemble_outputs: list[ForecastOutput] = []
    saved_weights: dict[tuple[str, str, int], float] = {}
    nested_oos_cache: dict[tuple[str, int, tuple[str, ...]], tuple[np.ndarray, float | None]] = {}
    ens_metrics_added: set[tuple[str, int]] = set()

    for (cid, tgt_dt), candidates in sorted(by_cid_target.items()):
        if not candidates:
            continue
        ref = candidates[0]
        h = ref.horizon_steps
        nh = _nearest_eval_h(h)
        b_ref = bench_rmse.get((cid, nh))

        # Exclude any severely diverged candidate (>4x benchmark RMSE) from stacking
        healthy_candidates: list[ForecastOutput] = []
        # Map mid -> {target_dt: (origin_dt, pred, actual, origin_val)}
        rec_by_model: dict[str, dict[date, tuple[date, float, float, float]]] = {}
        for cand in candidates:
            mid = cand.model_id
            m_rmse = rmse_lookup.get((cid, mid, nh))
            if b_ref is not None and m_rmse is not None and m_rmse > max(4.0 * b_ref, 8.0):
                continue
            healthy_candidates.append(cand)
            recs = bt_records.get((cid, mid, nh), [])
            if recs:
                rec_by_model[mid] = {t_d: (o_d, p, a, ov) for o_d, t_d, p, a, ov, _, _ in recs}

        if healthy_candidates:
            candidates = healthy_candidates
        model_ids = [c.model_id for c in candidates]
        models_with_bt = [m for m in model_ids if m in rec_by_model]

        common_dates: list[date] = []
        if models_with_bt:
            common_dates = sorted(set.intersection(*(set(rec_by_model[m].keys()) for m in models_with_bt)))

        # 1. Fit LIVE stacking weights on ALL completed past backtest targets
        weights_map: dict[str, float] = {}
        if len(models_with_bt) >= 2 and len(common_dates) >= 4:
            E_full = np.column_stack(
                [
                    [rec_by_model[m][d][1] - rec_by_model[m][d][2] for d in common_dates]
                    for m in models_with_bt
                ]
            )
            w_live = _solve_convex_stacking_weights(E_full)
            for m, wv in zip(models_with_bt, w_live):
                weights_map[m] = float(wv)
            missing_m = [m for m in model_ids if m not in weights_map]
            if missing_m:
                share = 0.10 / len(missing_m)
                for m in weights_map:
                    weights_map[m] *= 0.90
                for m in missing_m:
                    weights_map[m] = share
        else:
            inv_scores = []
            for m in model_ids:
                r = rmse_lookup.get((cid, m, nh))
                inv_scores.append(1.0 / max(r, 0.1) ** 2 if r is not None else 1.0)
            tot = sum(inv_scores)
            for m, sc in zip(model_ids, inv_scores):
                weights_map[m] = sc / tot

        # Record weights cleanly per exact evaluated horizon `nh` (only on matching exact h == nh to avoid overwrite!)
        if h == nh:
            for m, wv in weights_map.items():
                saved_weights[(cid, m, nh)] = round(wv, 3)

        pt_ens = sum(weights_map[c.model_id] * c.point_forecast for c in candidates)
        se_blend = float(
            np.sqrt(
                sum(
                    weights_map[c.model_id]
                    * (c.std_error**2 + (c.point_forecast - pt_ens) ** 2)
                    for c in candidates
                )
            )
        )

        # 2. TRUE NESTED OUT-OF-SAMPLE EVALUATION keyed by (cid, nh, model_set) with strict pub-lag cutoff!
        cache_key = (cid, nh, tuple(models_with_bt))
        if cache_key not in nested_oos_cache:
            nested_resids: list[float] = []  # signed actual - pred
            nested_preds: list[float] = []
            nested_acts: list[float] = []
            nested_origs: list[float] = []
            eval_dts_nested: list[date] = []

            if len(models_with_bt) >= 2 and len(common_dates) >= 6:
                ref_m = models_with_bt[0]
                for d_eval in common_dates:
                    o_eval = rec_by_model[ref_m][d_eval][0]
                    # Strictly past training targets known at origin o_eval under publication lags,
                    # AND strictly before d_eval so h=0 never trains on its own evaluation target!
                    obs_cutoff = _obs_cutoff_for_indicator(cid, o_eval)
                    past_dts = [d for d in common_dates if d <= obs_cutoff and d < d_eval]
                    if len(past_dts) < 4:
                        continue
                    E_past = np.column_stack(
                        [
                            [rec_by_model[m][d][1] - rec_by_model[m][d][2] for d in past_dts]
                            for m in models_with_bt
                        ]
                    )
                    w_k = _solve_convex_stacking_weights(E_past)
                    pred_k = float(
                        sum(w_k[j] * rec_by_model[m][d_eval][1] for j, m in enumerate(models_with_bt))
                    )
                    act_k = float(rec_by_model[ref_m][d_eval][2])
                    orig_k = float(rec_by_model[ref_m][d_eval][3])
                    eval_dts_nested.append(d_eval)
                    nested_preds.append(pred_k)
                    nested_acts.append(act_k)
                    nested_origs.append(orig_k)
                    nested_resids.append(act_k - pred_k)

            res_arr = np.array(nested_resids, dtype=float)
            ens_oos_ratio: float | None = None
            if len(res_arr) >= 4:
                ens_rmse = float(np.sqrt(np.mean(res_arr**2)))
                ens_mae = float(np.mean(np.abs(res_arr)))
                # Compare against benchmark RMSE over the EXACT SAME nested OOS evaluation dates!
                bench_mid = "RW_YIELD" if any(m == "RW_YIELD" for m in models_with_bt) else "AR_BENCHMARK"
                if bench_mid in rec_by_model and len(eval_dts_nested) >= 4:
                    b_errs = np.array(
                        [rec_by_model[bench_mid][d][1] - rec_by_model[bench_mid][d][2] for d in eval_dts_nested],
                        dtype=float,
                    )
                    b_r_nested = float(np.sqrt(np.mean(b_errs**2)))
                else:
                    b_r_nested = b_ref
                if b_r_nested and b_r_nested > 1e-6:
                    ens_oos_ratio = round(ens_rmse / b_r_nested, 3)

                if h == nh and (cid, nh) not in ens_metrics_added:
                    ens_metrics_added.add((cid, nh))
                    p_arr = np.array(nested_preds, dtype=float)
                    a_arr = np.array(nested_acts, dtype=float)
                    o_arr = np.array(nested_origs, dtype=float)
                    p_dir = np.sign(p_arr - o_arr)
                    a_dir = np.sign(a_arr - o_arr)
                    nz_e = a_dir != 0
                    ens_hit = float(np.mean(p_dir[nz_e] == a_dir[nz_e]) * 100.0) if nz_e.any() else None
                    oos_sd = max(float(np.std(res_arr, ddof=1)), 0.10)
                    ens_crps = float(
                        np.mean([_gaussian_crps(a, p, oos_sd) for a, p in zip(a_arr, p_arr)])
                    )
                    metrics_rows.append(
                        BacktestMetricRow(
                            country_iso=panel.country_iso,
                            canonical_id=cid,
                            model_family="ENSEMBLE",
                            model_id="ENSEMBLE_STACKED",
                            horizon_steps=nh,
                            n_eval_origins=len(res_arr),
                            rmse=round(ens_rmse, 4),
                            mae=round(ens_mae, 4),
                            crps=round(ens_crps, 4),
                            rmse_ratio_vs_benchmark=ens_oos_ratio,
                            directional_hit_rate=round(ens_hit, 1) if ens_hit is not None else None,
                            ensemble_weight=1.0,
                        )
                    )
            nested_oos_cache[cache_key] = (res_arr, ens_oos_ratio)

        oos_res_arr, ens_oos_ratio = nested_oos_cache[cache_key]
        h_scale = math.sqrt(h / nh) if (h > nh and nh > 0) else 1.0
        q10, q25, q50, q75, q90, is_conformal = _split_conformal_quantiles(
            pt_ens, oos_res_arr, se_blend, horizon_scale=h_scale
        )

        ensemble_outputs.append(
            ForecastOutput(
                canonical_id=cid,
                country_iso=ref.country_iso,
                indicator_code=ref.indicator_code,
                model_family="ENSEMBLE",
                model_id="ENSEMBLE_STACKED",
                model_version="2.0",
                origin_date=ref.origin_date,
                target_date=tgt_dt,
                target_period_label=ref.target_period_label,
                horizon_steps=h,
                horizon_unit="Q",
                horizon_bucket=horizon_bucket_for_quarter(h),
                target_transform=ref.target_transform,
                point_forecast=round(pt_ens, 4),
                q10=q10,
                q25=q25,
                q50=q50,
                q75=q75,
                q90=q90,
                std_error=round(max(float(np.std(oos_res_arr, ddof=1)) if len(oos_res_arr) >= 5 else se_blend, 0.05), 4),
                is_backtest=False,
                backtest_rmse_ratio_vs_ar=ens_oos_ratio,
                drivers={
                    "stacking_weights": {m: round(w, 3) for m, w in sorted(weights_map.items())},
                    "conformalized_bands": is_conformal,
                    "nested_oos_n": int(len(oos_res_arr)),
                },
            )
        )

    # Attach exact-horizon learned ensemble weights onto backtest metric leaderboard rows
    for m_row in metrics_rows:
        w = saved_weights.get((m_row.canonical_id, m_row.model_id, m_row.horizon_steps))
        if w is not None:
            m_row.ensemble_weight = w

    return [*live_forecasts, *ensemble_outputs], metrics_rows
