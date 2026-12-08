"""Diebold-Rudebusch-Aruoba (2006) Joint Macro-Yield Dynamic Nelson-Siegel-Svensson Model (DRA_MACRO_DNS)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from econwatch.forecasting.models.base import (
    ForecastOutput,
    covid_scale_vector,
    horizon_bucket_for_quarter,
)
from econwatch.forecasting.models.bvar_glp import (
    _build_glp_dummy_observations,
    _build_var_matrices,
    _dampen_companion,
    _niw_log_marginal_likelihood,
)
from econwatch.forecasting.panel import CountryForecastPanel, add_quarters, quarter_label
from econwatch.markets.nss import NSSParams, eval_svensson_zero


def fit_dra_macro_dns_forecast(
    panel: CountryForecastPanel,
    *,
    origin_date: date,
    horizons: list[int],
    p: int = 2,
    n_draws: int = 400,
    is_backtest: bool = False,
) -> list[ForecastOutput]:
    """Joint Macro-Yield state-space VAR on [BETA0, BETA1, BETA2, GDP_YOY, CORE_CPI_YOY, POLICY_RATE].

    Projects coherent sovereign curves (YIELD_02Y, YIELD_05Y, YIELD_10Y, YIELD_30Y, SLOPE_2S10S)
    by mapping simulated Svensson Level/Slope/Curvature draws through `eval_svensson_zero` with
    short-end policy-rate consistency anchoring.
    """
    q = panel.quarterly_core.copy().sort_index()
    y_cols = [
        c
        for c in ("YC_Y02", "YC_Y05", "YC_Y10", "YC_Y30")
        if c in q.columns and q[c].dropna().shape[0] >= 18
    ]
    if len(y_cols) < 2:
        return []

    ref_max_ts = max(q[c].dropna().index.max() for c in y_cols)
    stale_cutoff = ref_max_ts - pd.Timedelta(days=280)

    macro_cols = [
        c
        for c in ("GDP_YOY", "CORE_CPI_YOY", "POLICY_RATE")
        if c in q.columns
        and q[c].dropna().shape[0] >= 18
        and q[c].dropna().index.max() >= stale_cutoff
    ]

    # Use collinearity-free principal zero-coupon curve points [Y02, Y05, Y10, (Y30)] jointly with macro factors
    # (equivalent to fixed-tau Diebold-Rudebusch-Aruoba 2006 factor span without time-varying Svensson beta2/beta3 blowups!)
    # Only fall back to explicit Svensson factor VAR when beta3 == 0 identically (pure 3-factor NS like NOR).
    has_pure_3factor_ns = (
        all(c in q.columns and q[c].dropna().shape[0] >= 18 for c in ("BETA0", "BETA1", "BETA2"))
        and ("BETA3" not in q.columns or float(q["BETA3"].abs().quantile(0.95)) < 1e-3)
        and float(q["BETA2"].abs().quantile(0.95)) <= 12.0
        and float(q["BETA0"].abs().quantile(0.95)) <= 15.0
    )
    beta_extreme = not has_pure_3factor_ns

    if not beta_extreme:
        state_cols = ["BETA0", "BETA1", "BETA2", *macro_cols]
        df = q[state_cols].interpolate(limit=2, limit_area="inside").dropna()
    else:
        state_cols = [*y_cols, *macro_cols]
        df = q[state_cols].interpolate(limit=2, limit_area="inside").dropna()

    if len(df) < 18:
        return []

    mat = df.to_numpy(dtype=float)
    T_all, n = mat.shape
    lag_p = 1 if T_all < 28 else p
    Y_raw, X_raw = _build_var_matrices(mat, None, lag_p)
    eff_index = df.index[lag_p:]

    ar_scales = np.array(
        [max(float(np.median(np.abs(np.diff(mat[:, j])))) * 1.4826, 0.20) for j in range(n)],
        dtype=float,
    )
    # Near-unit-root Diebold-Li / Christensen-Diebold-Rudebusch prior on sovereign yields & level factor
    # prevents spurious mean-reversion toward ZIRP sample averages during higher-for-longer regimes
    prior_rho = np.array(
        [
            0.98
            if c in {"BETA0", "YC_Y02", "YC_Y05", "YC_Y10", "YC_Y30"}
            else (0.93 if c in {"BETA1", "POLICY_RATE"} else 0.78)
            for c in state_cols
        ],
        dtype=float,
    )
    y_init_mean = np.mean(mat[-min(12, T_all) :], axis=0)

    best_ml = -1e18
    best_B = np.zeros((X_raw.shape[1], n))
    best_Sigma = np.eye(n)
    best_cscale = 3.0

    for lam in (0.08, 0.15, 0.28):
        for mu_soc in (0.25, 0.75):
            Y_d, X_d = _build_glp_dummy_observations(
                y_init_mean,
                ar_scales,
                prior_rho,
                p=lag_p,
                m_exog=0,
                lam=lam,
                mu_soc=mu_soc,
                delta_dio=0.5,
            )
            scales = covid_scale_vector(eff_index, covid_scale=3.0)
            ml, B_hat, Sigma_hat, _ = _niw_log_marginal_likelihood(
                Y_raw / scales[:, None],
                X_raw / scales[:, None],
                Y_d,
                X_d,
                scales,
            )
            if ml > best_ml:
                best_ml = ml
                best_B = B_hat
                best_Sigma = Sigma_hat

    B_stable = _dampen_companion(best_B, n, lag_p, max_eig=0.985)
    Sigma_pred = 0.5 * (best_Sigma + best_Sigma.T) + 1e-6 * np.eye(n)
    chol = np.linalg.cholesky(Sigma_pred)

    last_obs_dt = df.index[-1].date()
    step_offset = max(0, round((origin_date - last_obs_dt).days / 91.25))
    max_h = max(horizons)
    total_steps = max_h + step_offset

    rng = np.random.default_rng(abs(hash(("DRA_DNS", panel.country_iso, origin_date.isoformat()))) % (2**32))
    sim_states = np.zeros((n_draws, total_steps, n), dtype=float)
    mean_states = np.zeros((total_steps, n), dtype=float)

    hist_m = list(mat[-lag_p:])
    for s in range(total_steps):
        x_v = np.concatenate([*[hist_m[-k] for k in range(1, lag_p + 1)], [1.0]])
        yn = x_v @ B_stable
        mean_states[s] = yn
        hist_m.append(yn)

    for d in range(n_draws):
        hist_d = [v.copy() for v in mat[-lag_p:]]
        shocks = rng.standard_normal((total_steps, n)) @ chol.T
        for s in range(total_steps):
            x_v = np.concatenate([*[hist_d[-k] for k in range(1, lag_p + 1)], [1.0]])
            yn = x_v @ B_stable + shocks[s]
            sim_states[d, s] = yn
            hist_d.append(yn)

    # Reconstruct target maturity curves [2Y, 5Y, 10Y, 30Y] and 2s10s slope (bps) on every Monte Carlo draw
    meta = panel.latest_curve_meta
    tau1 = meta.get("tau1", 1.5)
    tau2 = meta.get("tau2", 6.0)
    beta3_fixed = meta.get("beta3", 0.0)
    has_30y = bool(meta.get("has_30y", 0.0) >= 0.5)
    policy_idx = state_cols.index("POLICY_RATE") if "POLICY_RATE" in state_cols else None

    target_tenors: list[tuple[str, float]] = [
        ("YIELD_02Y", 2.0),
        ("YIELD_05Y", 5.0),
        ("YIELD_10Y", 10.0),
    ]
    if has_30y and (not beta_extreme or "YC_Y30" in state_cols):
        target_tenors.append(("YIELD_30Y", 30.0))

    # Build draws dictionary: ind_code -> array(n_draws, total_steps)
    yield_draws: dict[str, np.ndarray] = {}
    yield_means: dict[str, np.ndarray] = {}

    if not beta_extreme:
        t_list = [t for _, t in target_tenors]
        for code, _ in target_tenors:
            yield_draws[code] = np.zeros((n_draws, total_steps), dtype=float)
            yield_means[code] = np.zeros(total_steps, dtype=float)

        for s in range(total_steps):
            b0_m, b1_m, b2_m = float(mean_states[s, 0]), float(mean_states[s, 1]), float(mean_states[s, 2])
            if policy_idx is not None:
                # Soft policy-rate consistency anchor on short end (beta0 + beta1 ~ policy_rate)
                r_pol = float(mean_states[s, policy_idx])
                b1_m = 0.75 * b1_m + 0.25 * (r_pol - b0_m)
            pm = NSSParams(b0_m, b1_m, b2_m, beta3_fixed, tau1, tau2, 0.0, "ECONWATCH_NSS_FIT")
            ym = eval_svensson_zero(t_list, pm)
            for k, (code, _) in enumerate(target_tenors):
                yield_means[code][s] = float(ym[k])

            for d in range(n_draws):
                b0, b1, b2 = float(sim_states[d, s, 0]), float(sim_states[d, s, 1]), float(sim_states[d, s, 2])
                if policy_idx is not None:
                    r_pol_d = float(sim_states[d, s, policy_idx])
                    b1 = 0.75 * b1 + 0.25 * (r_pol_d - b0)
                pd_nss = NSSParams(b0, b1, b2, beta3_fixed, tau1, tau2, 0.0, "ECONWATCH_NSS_FIT")
                yd = eval_svensson_zero(t_list, pd_nss)
                for k, (code, _) in enumerate(target_tenors):
                    yield_draws[code][d, s] = float(yd[k])
    else:
        col_map = {"YIELD_02Y": "YC_Y02", "YIELD_05Y": "YC_Y05", "YIELD_10Y": "YC_Y10", "YIELD_30Y": "YC_Y30"}
        for code, _ in target_tenors:
            cname = col_map[code]
            if cname in state_cols:
                j = state_cols.index(cname)
                yield_means[code] = mean_states[:, j]
                yield_draws[code] = sim_states[:, :, j]

    # Add coherent 2s10s slope (in bps)
    if "YIELD_10Y" in yield_means and "YIELD_02Y" in yield_means:
        yield_means["SLOPE_2S10S"] = (yield_means["YIELD_10Y"] - yield_means["YIELD_02Y"]) * 100.0
        yield_draws["SLOPE_2S10S"] = (yield_draws["YIELD_10Y"] - yield_draws["YIELD_02Y"]) * 100.0

    outputs: list[ForecastOutput] = []
    for ind_code, means_arr in yield_means.items():
        draws_arr = yield_draws[ind_code]
        tfm = "SPREAD_BPS" if ind_code == "SLOPE_2S10S" else "LEVEL"
        cid = f"{panel.country_iso}.{ind_code}"

        for h in horizons:
            target_dt = add_quarters(origin_date, h)
            step_idx = max(1, round((target_dt - last_obs_dt).days / 91.25)) - 1
            if step_idx < 0 or step_idx >= total_steps:
                continue
            d_h = draws_arr[:, step_idx]
            q10, q25, q50, q75, q90 = np.percentile(d_h, [10, 25, 50, 75, 90])
            pt = float(means_arr[step_idx])
            se = float(np.std(d_h, ddof=1))

            drv: dict[str, object] = {
                "representation": "macro_curve_points_var" if beta_extreme else "svensson_factor_dns",
                "macro_factors": macro_cols,
                "covid_scale": best_cscale,
            }
            if not beta_extreme:
                drv["proj_beta0_level"] = round(float(mean_states[step_idx, 0]), 3)
                drv["proj_beta1_slope"] = round(float(mean_states[step_idx, 1]), 3)
                drv["proj_beta2_curv"] = round(float(mean_states[step_idx, 2]), 3)

            outputs.append(
                ForecastOutput(
                    canonical_id=cid,
                    country_iso=panel.country_iso,
                    indicator_code=ind_code,
                    model_family="YIELD_CURVE_DNS",
                    model_id="DRA_MACRO_DNS",
                    model_version="1.0",
                    origin_date=origin_date,
                    target_date=target_dt,
                    target_period_label=quarter_label(target_dt),
                    horizon_steps=h,
                    horizon_unit="Q",
                    horizon_bucket=horizon_bucket_for_quarter(h),
                    target_transform=tfm,
                    point_forecast=round(pt, 4),
                    q10=round(float(q10), 4),
                    q25=round(float(q25), 4),
                    q50=round(float(q50), 4),
                    q75=round(float(q75), 4),
                    q90=round(float(q90), 4),
                    std_error=round(max(se, 0.05), 4),
                    is_backtest=is_backtest,
                    drivers=drv,
                )
            )

    return outputs
