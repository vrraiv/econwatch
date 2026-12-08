"""Expanding-window pseudo-out-of-sample backtester, convex stacked ensemble, and conformalized bands."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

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
from econwatch.forecasting.panel import CountryForecastPanel

_COL_FOR_INDICATOR: dict[str, str] = {
    "GDP_REAL": "GDP_YOY",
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


def _truncate_panel(panel: CountryForecastPanel, cutoff_dt: date) -> CountryForecastPanel:
    cut_ts = pd.Timestamp(cutoff_dt)
    return CountryForecastPanel(
        country_iso=panel.country_iso,
        as_of_date=cutoff_dt,
        quarterly_core=panel.quarterly_core[panel.quarterly_core.index <= cut_ts].copy(),
        gdp_components_level=panel.gdp_components_level[
            panel.gdp_components_level.index <= cut_ts
        ].copy(),
        gdp_components_yoy=panel.gdp_components_yoy[panel.gdp_components_yoy.index <= cut_ts].copy(),
        monthly_indicators=panel.monthly_indicators[panel.monthly_indicators.index <= cut_ts].copy(),
        latest_curve_meta=dict(panel.latest_curve_meta),
    )


def _solve_convex_stacking_weights(
    err_matrix: np.ndarray,
    *,
    ridge_shrink: float = 0.03,
) -> np.ndarray:
    """Solve min_{w>=0, sum(w)=1} mean((E @ w)^2) + ridge * ||w - 1/M||^2 with scale-normalized fallback."""
    n_obs, m = err_matrix.shape
    if m == 1:
        return np.array([1.0], dtype=float)
    w_eq = np.full(m, 1.0 / m, dtype=float)
    if n_obs < 3:
        return w_eq

    # Scale-normalize E by median column RMSE so SLSQP gradients stay well-conditioned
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

    # Safe inverse-RMSE^2 fallback (never equal-weight an exploded model!)
    inv_sq = 1.0 / np.maximum(col_rmses, 1e-3) ** 2
    return inv_sq / inv_sq.sum()


def run_country_backtest_and_stack(
    panel: CountryForecastPanel,
    live_forecasts: list[ForecastOutput],
    *,
    us_exog_history: pd.DataFrame | None = None,
    n_origins: int = 12,
    eval_horizons: tuple[int, ...] = (1, 2, 4),
    include_dfm_backtest: bool = True,
) -> tuple[list[ForecastOutput], list[BacktestMetricRow]]:
    """Run expanding-window out-of-sample backtest, attach RMSE ratios, and compute ENSEMBLE_STACKED.

    Zero lookahead: at every historical origin `o_dt`, panels and US exogenous series are strictly
    truncated at `<= o_dt`.
    """
    q_core = panel.quarterly_core
    if q_core.empty or "GDP_YOY" not in q_core.columns:
        return live_forecasts, []

    gdp_dates = sorted(q_core["GDP_YOY"].dropna().index)
    if len(gdp_dates) < 36:
        return live_forecasts, []

    # Pick expanding origins ending at least 2 quarters before the last observed GDP quarter
    max_origin_idx = len(gdp_dates) - 2
    min_origin_idx = max(28, max_origin_idx - n_origins)
    eval_origins = [d.date() for d in gdp_dates[min_origin_idx:max_origin_idx]]
    if len(eval_origins) < 4:
        return live_forecasts, []

    # Collect backtest forecasts: key = (canonical_id, model_id, horizon_steps) -> list of (target_dt, pred, actual, origin_val, se, family)
    bt_records: dict[tuple[str, str, int], list[tuple[date, float, float, float, float, str]]] = {}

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

    def _record_list(fcsts: list[ForecastOutput], origin_dt: date) -> None:
        o_ts = pd.Timestamp(origin_dt)
        for f in fcsts:
            actual = _lookup_actual(f.indicator_code, f.target_date)
            if actual is None:
                continue
            col = _COL_FOR_INDICATOR.get(f.indicator_code)
            origin_val = (
                float(q_core.loc[o_ts, col])
                if (col and col in q_core.columns and o_ts in q_core.index and pd.notna(q_core.loc[o_ts, col]))
                else actual
            )
            if f.indicator_code == "SLOPE_2S10S":
                origin_val *= 100.0
            key = (f.canonical_id, f.model_id, f.horizon_steps)
            bt_records.setdefault(key, []).append(
                (f.target_date, f.point_forecast, actual, origin_val, f.std_error, f.model_family)
            )

    h_list = list(eval_horizons)
    for o_dt in eval_origins:
        sub_panel = _truncate_panel(panel, o_dt)
        us_sub = (
            us_exog_history[us_exog_history.index <= pd.Timestamp(o_dt)]
            if us_exog_history is not None and not us_exog_history.empty
            else None
        )

        # 1. Benchmarks
        for col_name, (ind_code, tfm) in [
            ("GDP_YOY", ("GDP_REAL", "YOY_PCT")),
            ("CPI_YOY", ("CPI_HEADLINE", "YOY_PCT")),
            ("CORE_CPI_YOY", ("CPI_CORE", "YOY_PCT")),
            ("UNEMP", ("UNEMPLOYMENT_RATE", "LEVEL")),
            ("POLICY_RATE", ("POLICY_RATE", "LEVEL")),
        ]:
            if col_name in sub_panel.quarterly_core.columns:
                _record_list(
                    fit_ar_forecast(
                        sub_panel.quarterly_core[col_name],
                        country_iso=panel.country_iso,
                        indicator_code=ind_code,
                        target_transform=tfm,
                        origin_date=o_dt,
                        horizons=h_list,
                        is_backtest=True,
                    ),
                    o_dt,
                )

        for col_name, ind_code, tfm in [
            ("YIELD_02Y", "YIELD_02Y", "LEVEL"),
            ("YC_Y05", "YIELD_05Y", "LEVEL"),
            ("YIELD_10Y", "YIELD_10Y", "LEVEL"),
            ("YC_Y30", "YIELD_30Y", "LEVEL"),
        ]:
            if col_name in sub_panel.quarterly_core.columns:
                _record_list(
                    fit_random_walk_yield_forecast(
                        sub_panel.quarterly_core[col_name],
                        country_iso=panel.country_iso,
                        indicator_code=ind_code,
                        target_transform=tfm,
                        origin_date=o_dt,
                        horizons=h_list,
                        is_backtest=True,
                    ),
                    o_dt,
                )

        # 2. GLP Empirical-Bayes BVAR with COVID SV & Global Spillovers
        bvar_fcsts, _ = fit_glp_bvar_forecast(
            sub_panel.quarterly_core,
            country_iso=panel.country_iso,
            origin_date=o_dt,
            horizons=h_list,
            us_exog_history=us_sub,
            us_exog_future=None,
            n_draws=120,
            is_backtest=True,
        )
        _record_list(bvar_fcsts, o_dt)

        # 3. State-Dependent Nonlinear Local Projections
        lp_fcsts = fit_nonlinear_lp_forecast(
            sub_panel.quarterly_core,
            country_iso=panel.country_iso,
            origin_date=o_dt,
            horizons=h_list,
            us_exog_history=us_sub,
            is_backtest=True,
        )
        _record_list(lp_fcsts, o_dt)

        # 4. Bottom-Up GDP Expenditure Bridge (short horizons 1..2Q)
        bu_fcsts = fit_bottom_up_gdp_forecast(
            sub_panel,
            origin_date=o_dt,
            horizons=[1, 2],
            is_backtest=True,
        )
        _record_list(bu_fcsts, o_dt)

        # 5. DRA Macro-DNS Yield Curve Model
        dns_fcsts = fit_dra_macro_dns_forecast(
            sub_panel,
            origin_date=o_dt,
            horizons=h_list,
            n_draws=120,
            is_backtest=True,
        )
        _record_list(dns_fcsts, o_dt)

        # 6. DynamicFactorMQ Nowcaster (sampled every 2nd origin for speed while preserving >=6 OOS origins)
        if include_dfm_backtest and (eval_origins.index(o_dt) % 2 == 0):
            dfm_fcsts = fit_dfm_nowcast(
                sub_panel,
                origin_date=o_dt,
                horizons=[1, 2],
                is_backtest=True,
                compute_news=False,
            )
            _record_list(dfm_fcsts, o_dt)

    # Aggregate backtest metrics per (canonical_id, model_id, horizon_steps)
    metrics_rows: list[BacktestMetricRow] = []
    rmse_lookup: dict[tuple[str, str, int], float] = {}
    abs_err_lookup: dict[tuple[str, str, int], np.ndarray] = {}

    # Compute benchmark RMSE first for ratio denominator
    bench_rmse: dict[tuple[str, int], float] = {}
    for (cid, mid, h), recs in bt_records.items():
        if mid in {"AR_BENCHMARK", "RW_YIELD"} and len(recs) >= 3:
            errs = np.array([p - a for _, p, a, _, _, _ in recs], dtype=float)
            bench_rmse[(cid, h)] = float(np.sqrt(np.mean(errs**2)))

    for (cid, mid, h), recs in sorted(bt_records.items()):
        if len(recs) < 3:
            continue
        preds = np.array([p for _, p, _, _, _, _ in recs], dtype=float)
        actuals = np.array([a for _, _, a, _, _, _ in recs], dtype=float)
        origs = np.array([o for _, _, _, o, _, _ in recs], dtype=float)
        ses = np.array([s for _, _, _, _, s, _ in recs], dtype=float)
        family = recs[0][5]

        errs = preds - actuals
        rmse = float(np.sqrt(np.mean(errs**2)))
        mae = float(np.mean(np.abs(errs)))
        crps = float(np.mean([_gaussian_crps(a, p, s) for a, p, s in zip(actuals, preds, ses)]))

        # Directional hit rate: did predicted sign of change match actual sign of change?
        pred_dir = np.sign(preds - origs)
        act_dir = np.sign(actuals - origs)
        nz = act_dir != 0
        hit_rate = float(np.mean(pred_dir[nz] == act_dir[nz]) * 100.0) if nz.any() else None

        b_r = bench_rmse.get((cid, h))
        ratio = round(rmse / b_r, 3) if (b_r is not None and b_r > 1e-6) else None

        rmse_lookup[(cid, mid, h)] = rmse
        abs_err_lookup[(cid, mid, h)] = np.abs(errs)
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

    # Map nearest backtest horizon ratio onto live_forecasts
    def _nearest_eval_h(h: int) -> int:
        return min(eval_horizons, key=lambda eh: abs(eh - max(h, 1)))

    ratio_map = {
        (m.canonical_id, m.model_id, m.horizon_steps): m.rmse_ratio_vs_benchmark
        for m in metrics_rows
    }
    for f in live_forecasts:
        nh = _nearest_eval_h(f.horizon_steps)
        r_val = ratio_map.get((f.canonical_id, f.model_id, nh))
        if r_val is not None:
            f.backtest_rmse_ratio_vs_ar = r_val

    # Build Conformalized Convex Stacked Ensemble (`ENSEMBLE_STACKED`) per (canonical_id, target_date)
    by_cid_target: dict[tuple[str, date], list[ForecastOutput]] = {}
    for f in live_forecasts:
        if f.model_id not in {"AR_BENCHMARK", "RW_YIELD", "ENSEMBLE_STACKED"}:
            by_cid_target.setdefault((f.canonical_id, f.target_date), []).append(f)

    ensemble_outputs: list[ForecastOutput] = []
    saved_weights: dict[tuple[str, str, int], float] = {}
    ens_metrics_added: set[tuple[str, int]] = set()

    for (cid, tgt_dt), candidates in sorted(by_cid_target.items()):
        if not candidates:
            continue
        ref = candidates[0]
        h = ref.horizon_steps
        nh = _nearest_eval_h(h)
        model_ids = [c.model_id for c in candidates]

        # Align backtest errors across candidate models on overlapping target dates,
        # excluding any numerically diverged candidate (RMSE > 5x benchmark) from the stacked ensemble
        b_ref = bench_rmse.get((cid, nh))
        err_series: dict[str, dict[date, float]] = {}
        healthy_candidates: list[ForecastOutput] = []
        for cand in candidates:
            mid = cand.model_id
            m_rmse = rmse_lookup.get((cid, mid, nh))
            if b_ref is not None and m_rmse is not None and m_rmse > max(5.0 * b_ref, 8.0):
                continue
            healthy_candidates.append(cand)
            recs = bt_records.get((cid, mid, nh), [])
            if recs:
                err_series[mid] = {t_d: p - a for t_d, p, a, _, _, _ in recs}

        if healthy_candidates:
            candidates = healthy_candidates
            model_ids = [c.model_id for c in candidates]

        common_dates: set[date] = set()
        models_with_bt = [m for m in model_ids if m in err_series]
        if models_with_bt:
            common_dates = set.intersection(*(set(err_series[m].keys()) for m in models_with_bt))

        weights_map: dict[str, float] = {}
        if len(models_with_bt) >= 2 and len(common_dates) >= 4:
            ordered_dts = sorted(common_dates)
            E = np.column_stack(
                [[err_series[m][d] for d in ordered_dts] for m in models_with_bt]
            )
            w_opt = _solve_convex_stacking_weights(E)
            for m, wv in zip(models_with_bt, w_opt):
                weights_map[m] = float(wv)
            # Small floor weight for any candidate lacking overlapping backtest points
            missing_m = [m for m in model_ids if m not in weights_map]
            if missing_m:
                share = 0.15 / len(missing_m)
                for m in weights_map:
                    weights_map[m] *= 0.85
                for m in missing_m:
                    weights_map[m] = share
        else:
            # Inverse-RMSE weighting fallback (or equal weights when no backtest exists)
            inv_scores = []
            for m in model_ids:
                r = rmse_lookup.get((cid, m, nh))
                inv_scores.append(1.0 / max(r, 0.1) ** 2 if r is not None else 1.0)
            tot = sum(inv_scores)
            for m, sc in zip(model_ids, inv_scores):
                weights_map[m] = sc / tot

        for m, wv in weights_map.items():
            saved_weights[(cid, m, nh)] = round(wv, 3)

        # Combine point forecast & conformalize prediction intervals using OOS backtest errors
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

        # Conformal calibration: compute OOS absolute error of the stacked ensemble on overlapping dates
        ens_oos_ratio: float | None = None
        if len(models_with_bt) >= 2 and len(common_dates) >= 4:
            ordered_dts = sorted(common_dates)
            w_vec = np.array([weights_map[m] for m in models_with_bt], dtype=float)
            w_vec /= max(w_vec.sum(), 1e-9)
            E = np.column_stack(
                [[err_series[m][d] for d in ordered_dts] for m in models_with_bt]
            )
            ens_errs = E @ w_vec
            ens_rmse = float(np.sqrt(np.mean(ens_errs**2)))
            ens_mae = float(np.mean(np.abs(ens_errs)))
            b_r = bench_rmse.get((cid, nh))
            if b_r and b_r > 1e-6:
                ens_oos_ratio = round(ens_rmse / b_r, 3)

            # Record ENSEMBLE_STACKED itself into the OOS Backtest Accuracy Leaderboard
            if (cid, nh) not in ens_metrics_added:
                ens_metrics_added.add((cid, nh))
                # Recover actuals & origins for directional hit rate on overlapping dates
                ref_m = models_with_bt[0]
                rec_map = {t_d: (a, o) for t_d, _, a, o, _, _ in bt_records[(cid, ref_m, nh)]}
                act_vec = np.array([rec_map[d][0] for d in ordered_dts], dtype=float)
                orig_vec = np.array([rec_map[d][1] for d in ordered_dts], dtype=float)
                pred_vec = act_vec + ens_errs
                p_dir = np.sign(pred_vec - orig_vec)
                a_dir = np.sign(act_vec - orig_vec)
                nz_e = a_dir != 0
                ens_hit = float(np.mean(p_dir[nz_e] == a_dir[nz_e]) * 100.0) if nz_e.any() else None
                ens_crps = float(
                    np.mean(
                        [_gaussian_crps(a, p, max(se_blend, 0.1)) for a, p in zip(act_vec, pred_vec)]
                    )
                )
                metrics_rows.append(
                    BacktestMetricRow(
                        country_iso=panel.country_iso,
                        canonical_id=cid,
                        model_family="ENSEMBLE",
                        model_id="ENSEMBLE_STACKED",
                        horizon_steps=nh,
                        n_eval_origins=len(ordered_dts),
                        rmse=round(ens_rmse, 4),
                        mae=round(ens_mae, 4),
                        crps=round(ens_crps, 4),
                        rmse_ratio_vs_benchmark=ens_oos_ratio,
                        directional_hit_rate=round(ens_hit, 1) if ens_hit is not None else None,
                        ensemble_weight=1.0,
                    )
                )

            # Conformal 80% / 50% empirical half-widths blended with parametric spread
            conf_80 = float(np.quantile(np.abs(ens_errs), 0.80))
            conf_50 = float(np.quantile(np.abs(ens_errs), 0.50))
            half_80 = 0.55 * conf_80 + 0.45 * (1.2816 * se_blend)
            half_50 = 0.55 * conf_50 + 0.45 * (0.6745 * se_blend)
        else:
            half_80 = 1.2816 * se_blend
            half_50 = 0.6745 * se_blend

        ensemble_outputs.append(
            ForecastOutput(
                canonical_id=cid,
                country_iso=ref.country_iso,
                indicator_code=ref.indicator_code,
                model_family="ENSEMBLE",
                model_id="ENSEMBLE_STACKED",
                model_version="1.0",
                origin_date=ref.origin_date,
                target_date=tgt_dt,
                target_period_label=ref.target_period_label,
                horizon_steps=h,
                horizon_unit="Q",
                horizon_bucket=horizon_bucket_for_quarter(h),
                target_transform=ref.target_transform,
                point_forecast=round(pt_ens, 4),
                q10=round(pt_ens - half_80, 4),
                q25=round(pt_ens - half_50, 4),
                q50=round(pt_ens, 4),
                q75=round(pt_ens + half_50, 4),
                q90=round(pt_ens + half_80, 4),
                std_error=round(max(se_blend, 0.05), 4),
                is_backtest=False,
                backtest_rmse_ratio_vs_ar=ens_oos_ratio,
                drivers={
                    "stacking_weights": {m: round(w, 3) for m, w in sorted(weights_map.items())},
                    "conformalized_bands": True,
                },
            )
        )

    # Attach learned ensemble weights onto backtest metric leaderboard rows
    for m_row in metrics_rows:
        w = saved_weights.get((m_row.canonical_id, m_row.model_id, m_row.horizon_steps))
        if w is not None:
            m_row.ensemble_weight = w

    return [*live_forecasts, *ensemble_outputs], metrics_rows
