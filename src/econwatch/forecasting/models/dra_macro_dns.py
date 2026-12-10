"""Diebold-Rudebusch-Aruoba (2006) Joint Macro-Yield Fixed-Tau Dynamic Nelson-Siegel Model (DRA_MACRO_DNS)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import invwishart

from econwatch.forecasting.models.base import (
    ForecastOutput,
    covid_scale_vector,
    horizon_bucket_for_quarter,
)
from econwatch.forecasting.models.bvar_glp import (
    _build_glp_dummy_observations,
    _build_var_matrices,
    _dampen_companion,
    _gaussian_ragged_edge_update,
    _niw_log_marginal_likelihood,
    deterministic_seed,
)
from econwatch.forecasting.panel import (
    FIXED_DL_TAU,
    CountryForecastPanel,
    add_quarters,
    eval_fixed_tau_diebold_li,
    quarter_diff,
    quarter_label,
)


def fit_dra_macro_dns_forecast(
    panel: CountryForecastPanel,
    *,
    origin_date: date,
    horizons: list[int],
    p: int = 2,
    n_draws: int = 400,
    is_backtest: bool = False,
) -> list[ForecastOutput]:
    """Joint Macro-Yield state-space VAR on fixed-tau Diebold-Li factors [DL_LEVEL, DL_SLOPE, DL_CURV] + Macro.

    Addresses both time-varying tau non-comparability and ragged-edge financial data loss:
    - Factors (L_t, S_t, C_t) are projected using strictly fixed tau = 1.65 yr across all quarters t.
    - Live observed Q4 curve factors & policy rates are retained via exact Schur-complement Gaussian
      conditioning rather than truncated back to GDP's publication lag.
    - Predictive intervals propagate both NIW parameter uncertainty and innovation shocks.
    """
    q = panel.quarterly_core.copy().sort_index()
    dl_cols = ["DL_LEVEL", "DL_SLOPE", "DL_CURV"]
    if not all(c in q.columns and q[c].dropna().shape[0] >= 18 for c in dl_cols):
        return []

    ref_max_ts = max(q[c].dropna().index.max() for c in dl_cols)
    # Anchor macro freshness on GDP (typical 1Q lag behind curves) so stale Core CPI doesn't truncate 3Q of history
    gdp_max_ts = (
        q["GDP_YOY"].dropna().index.max()
        if "GDP_YOY" in q.columns and q["GDP_YOY"].notna().any()
        else ref_max_ts
    )
    stale_cutoff = gdp_max_ts - pd.Timedelta(days=105)

    infl_macro_col: str | None = None
    for cand_inf in ("CORE_CPI_YOY", "CPI_YOY"):
        if (
            cand_inf in q.columns
            and q[cand_inf].dropna().shape[0] >= 18
            and q[cand_inf].dropna().index.max() >= stale_cutoff
        ):
            infl_macro_col = cand_inf
            break

    macro_cols = [
        c
        for c in ("GDP_YOY", infl_macro_col, "POLICY_RATE")
        if c is not None
        and c in q.columns
        and q[c].dropna().shape[0] >= 18
        and q[c].dropna().index.max() >= stale_cutoff
    ]

    # Drop DL_CURV if identically zero (2-point curves) so covariance stays full rank
    active_dl_cols = (
        dl_cols
        if float(q["DL_CURV"].dropna().std()) > 1e-4
        else ["DL_LEVEL", "DL_SLOPE"]
    )
    state_cols = [*active_dl_cols, *macro_cols]
    df_raw = q[state_cols].copy().sort_index()
    df = df_raw.interpolate(limit=2, limit_area="inside").dropna()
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
    # Near-unit-root Diebold-Li / Christensen-Diebold-Rudebusch persistence on level & policy rate
    prior_rho = np.array(
        [
            0.98
            if c == "DL_LEVEL"
            else (0.93 if c in {"DL_SLOPE", "POLICY_RATE"} else (0.85 if c == "DL_CURV" else 0.78))
            for c in state_cols
        ],
        dtype=float,
    )
    y_init_mean = np.mean(mat[-min(12, T_all) :], axis=0)
    y_sample_mean = np.mean(mat, axis=0)

    best_ml = -1e18
    best_B = np.zeros((X_raw.shape[1], n))
    best_Sigma = np.eye(n)
    best_Omega1 = np.eye(X_raw.shape[1]) * 1e-4
    best_Psi1 = np.eye(n)
    best_df = float(len(Y_raw) + n + 2)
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
            scales = covid_scale_vector(eff_index, covid_scale=best_cscale)
            ml, B_hat, Sigma_hat, Omega1, Psi1, df_p = _niw_log_marginal_likelihood(
                Y_raw / scales[:, None],
                X_raw / scales[:, None],
                Y_d,
                X_d,
                scales,
                ar_scales=ar_scales,
            )
            if ml > best_ml:
                best_ml = ml
                best_B = B_hat
                best_Sigma = Sigma_hat
                best_Omega1 = Omega1
                best_Psi1 = Psi1
                best_df = df_p

    B_stable = _dampen_companion(best_B, n, lag_p, max_eig=0.985, sample_mean=y_sample_mean)
    Sigma_pred = 0.5 * (best_Sigma + best_Sigma.T) + 1e-6 * np.eye(n)

    last_obs_dt = df.index[-1].date()
    step_offset = max(0, quarter_diff(origin_date, last_obs_dt))
    max_h = max(horizons)
    total_steps = max(1, max_h + step_offset)

    # Retain live ragged-edge observed yield curve factors & policy rates through origin_date!
    ragged_obs_by_step: dict[int, dict[int, float]] = {}
    for s in range(min(total_steps, step_offset + 1)):
        step_dt = add_quarters(last_obs_dt, s + 1)
        if step_dt > origin_date:
            break
        ts = pd.Timestamp(step_dt)
        if ts in df_raw.index:
            obs_s: dict[int, float] = {}
            for j, col in enumerate(state_cols):
                v = df_raw.loc[ts, col]
                if pd.notna(v) and np.isfinite(float(v)):
                    obs_s[j] = float(v)
            if obs_s:
                ragged_obs_by_step[s] = obs_s

    # Deterministic mean path conditioned on live ragged-edge curve factors
    mean_states = np.zeros((total_steps, n), dtype=float)
    hist_m = list(mat[-lag_p:])
    for s in range(total_steps):
        x_v = np.concatenate([*[hist_m[-k] for k in range(1, lag_p + 1)], [1.0]])
        yn = x_v @ B_stable
        if s in ragged_obs_by_step:
            yn, _ = _gaussian_ragged_edge_update(yn, Sigma_pred, ragged_obs_by_step[s])
        mean_states[s] = yn
        hist_m.append(yn)

    # Monte Carlo predictive draws with NIW parameter + innovation uncertainty
    rng = np.random.default_rng(deterministic_seed("DRA_DNS", panel.country_iso, origin_date.isoformat()))
    Omega1_sym = 0.5 * (best_Omega1 + best_Omega1.T) + 1e-8 * np.eye(best_Omega1.shape[0])
    try:
        L_omega = np.linalg.cholesky(Omega1_sym)
    except np.linalg.LinAlgError:
        ev, evec = np.linalg.eigh(Omega1_sym)
        L_omega = evec @ np.diag(np.sqrt(np.maximum(ev, 1e-8)))
    iw_scale = 0.5 * (best_Psi1 + best_Psi1.T) + 1e-6 * np.eye(n)
    iw_df = max(best_df, float(n + 3))
    chol_base = np.linalg.cholesky(Sigma_pred)

    sim_states = np.zeros((n_draws, total_steps, n), dtype=float)
    for d in range(n_draws):
        try:
            Sigma_d = invwishart.rvs(df=iw_df, scale=iw_scale, random_state=rng)
            Sigma_d = 0.5 * (Sigma_d + Sigma_d.T) + 1e-6 * np.eye(n)
            L_sig = np.linalg.cholesky(Sigma_d)
            B_d = _dampen_companion(
                B_stable + L_omega @ rng.standard_normal(B_stable.shape) @ L_sig.T,
                n,
                lag_p,
                max_eig=0.988,
                sample_mean=y_sample_mean,
            )
        except Exception:
            Sigma_d = Sigma_pred
            L_sig = chol_base
            B_d = B_stable

        hist_d = [v.copy() for v in mat[-lag_p:]]
        shocks = rng.standard_normal((total_steps, n)) @ L_sig.T
        for s in range(total_steps):
            x_v = np.concatenate([*[hist_d[-k] for k in range(1, lag_p + 1)], [1.0]])
            y_pred_d = x_v @ B_d
            if s in ragged_obs_by_step:
                mu_c, Sig_c = _gaussian_ragged_edge_update(y_pred_d, Sigma_d, ragged_obs_by_step[s])
                if np.max(np.diag(Sig_c)) > 1e-9:
                    ev_c, evec_c = np.linalg.eigh(Sig_c)
                    L_c = evec_c @ np.diag(np.sqrt(np.maximum(ev_c, 0.0)))
                    yn = mu_c + L_c @ rng.standard_normal(n)
                else:
                    yn = mu_c
            else:
                yn = y_pred_d + shocks[s]
            sim_states[d, s] = yn
            hist_d.append(yn)

    # Reconstruct coherent zero-coupon curve points [2Y, 5Y, 10Y, (30Y)] & 2s10s slope via exact fixed-tau DL loadings
    has_30y = bool(panel.latest_curve_meta.get("has_30y", 0.0) >= 0.5)
    target_tenors: list[tuple[str, float]] = [
        ("YIELD_02Y", 2.0),
        ("YIELD_05Y", 5.0),
        ("YIELD_10Y", 10.0),
    ]
    if has_30y:
        target_tenors.append(("YIELD_30Y", 30.0))

    t_arr = np.array([t for _, t in target_tenors], dtype=float)
    has_curv = "DL_CURV" in active_dl_cols
    yield_means: dict[str, np.ndarray] = {code: np.zeros(total_steps, dtype=float) for code, _ in target_tenors}
    yield_draws: dict[str, np.ndarray] = {
        code: np.zeros((n_draws, total_steps), dtype=float) for code, _ in target_tenors
    }

    # Compute last observed per-tenor Diebold-Li fit residual (observed_y - dl_fitted_y) and decay it
    # geometrically (0.75^h) so DNS projects observed spot yields without persistent factor-fit bias!
    tenor_to_yc_col = {
        "YIELD_02Y": "YC_Y02",
        "YIELD_05Y": "YC_Y05",
        "YIELD_10Y": "YC_Y10",
        "YIELD_30Y": "YC_Y30",
    }
    fit_resid_by_code: dict[str, float] = {}
    last_dl_ts = q["DL_LEVEL"].dropna().index.max()
    if pd.notna(last_dl_ts):
        lv_last = float(q.loc[last_dl_ts, "DL_LEVEL"])
        sl_last = float(q.loc[last_dl_ts, "DL_SLOPE"])
        cv_last = float(q.loc[last_dl_ts, "DL_CURV"]) if has_curv and pd.notna(q.loc[last_dl_ts, "DL_CURV"]) else 0.0
        fitted_last = eval_fixed_tau_diebold_li(t_arr, lv_last, sl_last, cv_last, tau=FIXED_DL_TAU)
        for k, (code, _) in enumerate(target_tenors):
            yc_c = tenor_to_yc_col.get(code)
            if yc_c and yc_c in q.columns and pd.notna(q.loc[last_dl_ts, yc_c]):
                obs_last = float(q.loc[last_dl_ts, yc_c])
                fit_resid_by_code[code] = float(np.clip(obs_last - float(fitted_last[k]), -0.75, 0.75))

    for s in range(total_steps):
        lv_m = float(mean_states[s, 0])
        sl_m = float(mean_states[s, 1])
        cv_m = float(mean_states[s, 2]) if has_curv else 0.0
        ym = eval_fixed_tau_diebold_li(t_arr, lv_m, sl_m, cv_m, tau=FIXED_DL_TAU)
        decay_s = 0.75 ** max(s - step_offset + 1, 0)
        for k, (code, _) in enumerate(target_tenors):
            adj = fit_resid_by_code.get(code, 0.0) * decay_s
            yield_means[code][s] = float(ym[k]) + adj

        lv_d = sim_states[:, s, 0]
        sl_d = sim_states[:, s, 1]
        cv_d = sim_states[:, s, 2] if has_curv else np.zeros(n_draws, dtype=float)
        x = np.maximum(t_arr / FIXED_DL_TAU, 1e-6)
        l2 = (1.0 - np.exp(-x)) / x
        l3 = l2 - np.exp(-x)
        # Vectorized evaluation across all Monte Carlo draws: (n_draws, n_tenors)
        yd = lv_d[:, None] + sl_d[:, None] * l2[None, :] + cv_d[:, None] * l3[None, :]
        for k, (code, _) in enumerate(target_tenors):
            adj = fit_resid_by_code.get(code, 0.0) * decay_s
            yield_draws[code][:, s] = yd[:, k] + adj

    yield_means["SLOPE_2S10S"] = (yield_means["YIELD_10Y"] - yield_means["YIELD_02Y"]) * 100.0
    yield_draws["SLOPE_2S10S"] = (yield_draws["YIELD_10Y"] - yield_draws["YIELD_02Y"]) * 100.0

    outputs: list[ForecastOutput] = []
    for ind_code, means_arr in yield_means.items():
        draws_arr = yield_draws[ind_code]
        tfm = "SPREAD_BPS" if ind_code == "SLOPE_2S10S" else "LEVEL"
        cid = f"{panel.country_iso}.{ind_code}"

        for h in horizons:
            target_dt = add_quarters(origin_date, h)
            raw_steps = quarter_diff(target_dt, last_obs_dt)
            if raw_steps <= 0:
                continue
            step_idx = raw_steps - 1
            if step_idx < 0 or step_idx >= total_steps:
                continue
            d_h = draws_arr[:, step_idx]
            q10, q25, q50, q75, q90 = np.percentile(d_h, [10, 25, 50, 75, 90])
            pt = float(means_arr[step_idx])
            se = float(np.std(d_h, ddof=1))

            drv: dict[str, object] = {
                "representation": "fixed_tau_diebold_li_dns",
                "fixed_tau_years": FIXED_DL_TAU,
                "macro_factors": macro_cols,
                "ragged_edge_conditioned": bool(ragged_obs_by_step),
                "proj_dl_level": round(float(mean_states[step_idx, 0]), 3),
                "proj_dl_slope": round(float(mean_states[step_idx, 1]), 3),
                "proj_dl_curv": round(float(mean_states[step_idx, 2]), 3) if has_curv else 0.0,
            }

            outputs.append(
                ForecastOutput(
                    canonical_id=cid,
                    country_iso=panel.country_iso,
                    indicator_code=ind_code,
                    model_family="YIELD_CURVE_DNS",
                    model_id="DRA_MACRO_DNS",
                    model_version="2.0",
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
