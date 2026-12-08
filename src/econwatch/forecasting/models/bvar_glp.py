"""Giannone-Lenza-Primiceri (2015) Empirical-Bayes BVAR with Lenza-Primiceri (2022) COVID SV & Global Spillovers."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from scipy.special import multigammaln

from econwatch.forecasting.models.base import (
    ForecastOutput,
    covid_scale_vector,
    horizon_bucket_for_quarter,
)
from econwatch.forecasting.panel import add_quarters, quarter_label

ENDO_TARGET_MAP: dict[str, tuple[str, str]] = {
    "GDP_YOY": ("GDP_REAL", "YOY_PCT"),
    "CORE_CPI_YOY": ("CPI_CORE", "YOY_PCT"),
    "CPI_YOY": ("CPI_HEADLINE", "YOY_PCT"),
    "UNEMP": ("UNEMPLOYMENT_RATE", "LEVEL"),
    "POLICY_RATE": ("POLICY_RATE", "LEVEL"),
    "YIELD_10Y": ("YIELD_10Y", "LEVEL"),
}


def _build_var_matrices(
    endo: np.ndarray,
    exog: np.ndarray | None,
    p: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct (Y, X) where X = [Y_{t-1}, ..., Y_{t-p}, Z_t, 1]."""
    T, n = endo.shape
    Y = endo[p:]
    lag_blocks = [endo[p - lag : T - lag] for lag in range(1, p + 1)]
    parts = [*lag_blocks]
    if exog is not None and exog.shape[1] > 0:
        parts.append(exog[p:])
    parts.append(np.ones((T - p, 1), dtype=float))
    X = np.hstack(parts)
    return Y, X


def _build_glp_dummy_observations(
    y_init_mean: np.ndarray,
    ar_scales: np.ndarray,
    prior_rho: np.ndarray,
    *,
    p: int,
    m_exog: int,
    lam: float,
    mu_soc: float,
    delta_dio: float,
    exog_init_mean: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct exact GLP (2015) Minnesota + Sum-of-Coefficients + Dummy-Initial-Observation priors."""
    n = len(y_init_mean)
    k = n * p + m_exog + 1

    # 1. Minnesota lag-decay dummies (own-lag mean = prior_rho, cross-lag mean = 0)
    y_minn_list: list[np.ndarray] = []
    x_minn_list: list[np.ndarray] = []

    # First lag
    y1 = np.diag(prior_rho * ar_scales) / lam
    x1 = np.zeros((n, k), dtype=float)
    x1[:, :n] = np.diag(ar_scales) / lam
    y_minn_list.append(y1)
    x_minn_list.append(x1)

    # Higher lags l = 2..p with quadratic decay l^2
    for lag in range(2, p + 1):
        yl = np.zeros((n, n), dtype=float)
        xl = np.zeros((n, k), dtype=float)
        xl[:, (lag - 1) * n : lag * n] = np.diag(ar_scales * (lag**2)) / lam
        y_minn_list.append(yl)
        x_minn_list.append(xl)

    # Exogenous spillover shrinkage dummies (centered at 0, disciplined by 2*lam)
    if m_exog > 0:
        ye = np.zeros((m_exog, n), dtype=float)
        xe = np.zeros((m_exog, k), dtype=float)
        xe[:, n * p : n * p + m_exog] = np.eye(m_exog) / (2.0 * lam)
        y_minn_list.append(ye)
        x_minn_list.append(xe)

    # Prior covariance scale dummies (Wishart scale diagonal = ar_scales^2)
    y_sig = np.diag(ar_scales)
    x_sig = np.zeros((n, k), dtype=float)
    y_minn_list.append(y_sig)
    x_minn_list.append(x_sig)

    # 2. Sum-of-Coefficients (Doan-Litterman-Sims) dummies
    if mu_soc > 0:
        y_soc = np.diag(y_init_mean) / mu_soc
        x_soc = np.zeros((n, k), dtype=float)
        for lag in range(p):
            x_soc[:, lag * n : (lag + 1) * n] = np.diag(y_init_mean) / mu_soc
        y_minn_list.append(y_soc)
        x_minn_list.append(x_soc)

    # 3. Dummy-Initial-Observation / Co-persistence (Sims-Zha) dummy
    if delta_dio > 0:
        y_dio = (y_init_mean / delta_dio).reshape(1, n)
        x_dio = np.zeros((1, k), dtype=float)
        for lag in range(p):
            x_dio[0, lag * n : (lag + 1) * n] = y_init_mean / delta_dio
        if m_exog > 0 and exog_init_mean is not None:
            x_dio[0, n * p : n * p + m_exog] = exog_init_mean / delta_dio
        x_dio[0, -1] = 1.0 / delta_dio
        y_minn_list.append(y_dio)
        x_minn_list.append(x_dio)

    # Weak intercept precision dummy to guarantee full rank
    y_int = np.zeros((1, n), dtype=float)
    x_int = np.zeros((1, k), dtype=float)
    x_int[0, -1] = 1e-3
    y_minn_list.append(y_int)
    x_minn_list.append(x_int)

    return np.vstack(y_minn_list), np.vstack(x_minn_list)


def _niw_log_marginal_likelihood(
    Y_w: np.ndarray,
    X_w: np.ndarray,
    Y_d: np.ndarray,
    X_d: np.ndarray,
    covid_scales_eff: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact log marginal likelihood and posterior (B_hat, Sigma_hat, XtX_inv) for conjugate NIW BVAR."""
    T, n = Y_w.shape
    d0 = n + 2.0

    # Prior precision & residual sum of squares from dummy observations
    Omega0_inv = X_d.T @ X_d + 1e-8 * np.eye(X_d.shape[1])
    B0 = np.linalg.solve(Omega0_inv, X_d.T @ Y_d)
    E0 = Y_d - X_d @ B0
    Psi0 = E0.T @ E0 + 1e-6 * np.eye(n)

    # Posterior precision & parameters
    Y_aug = np.vstack([Y_d, Y_w])
    X_aug = np.vstack([X_d, X_w])
    Omega1_inv = X_aug.T @ X_aug + 1e-8 * np.eye(X_aug.shape[1])
    B_hat = np.linalg.solve(Omega1_inv, X_aug.T @ Y_aug)
    E1 = Y_aug - X_aug @ B_hat
    Psi1 = E1.T @ E1 + 1e-6 * np.eye(n)

    sign0, logdet_Omega0_inv = np.linalg.slogdet(Omega0_inv)
    sign1, logdet_Omega1_inv = np.linalg.slogdet(Omega1_inv)
    s_p0, logdet_Psi0 = np.linalg.slogdet(Psi0)
    s_p1, logdet_Psi1 = np.linalg.slogdet(Psi1)
    if min(sign0, sign1, s_p0, s_p1) <= 0:
        return -1e18, B_hat, Psi1 / max(T, 1), np.linalg.pinv(Omega1_inv)

    # Exact conjugate NIW log marginal likelihood + Lenza-Primiceri (2022) COVID Jacobian
    log_ml = (
        -0.5 * n * T * np.log(np.pi)
        + multigammaln(0.5 * (T + d0), n)
        - multigammaln(0.5 * d0, n)
        + 0.5 * n * (logdet_Omega0_inv - logdet_Omega1_inv)
        + 0.5 * d0 * logdet_Psi0
        - 0.5 * (T + d0) * logdet_Psi1
        - float(n * np.sum(np.log(covid_scales_eff)))
    )
    Sigma_hat = Psi1 / max(T + d0 - n - 1.0, 1.0)
    return float(log_ml), B_hat, Sigma_hat, np.linalg.pinv(Omega1_inv)


def _dampen_companion(B_hat: np.ndarray, n: int, p: int, max_eig: float = 0.965) -> np.ndarray:
    """Ensure VAR companion matrix has spectral radius <= max_eig so 8Q paths stay well-behaved."""
    B = B_hat.copy()
    comp = np.zeros((n * p, n * p), dtype=float)
    comp[:n, :] = B[: n * p, :].T
    if p > 1:
        comp[n:, : n * (p - 1)] = np.eye(n * (p - 1))
    eigs = np.linalg.eigvals(comp)
    rho = float(np.max(np.abs(eigs))) if len(eigs) else 0.0
    if rho > max_eig:
        shrink = max_eig / rho
        for lag in range(p):
            B[lag * n : (lag + 1) * n, :] *= shrink ** (lag + 1)
    return B


def fit_glp_bvar_forecast(
    quarterly_core: pd.DataFrame,
    *,
    country_iso: str,
    origin_date: date,
    horizons: list[int],
    us_exog_history: pd.DataFrame | None = None,
    us_exog_future: pd.DataFrame | None = None,
    p: int = 2,
    n_draws: int = 400,
    is_backtest: bool = False,
) -> tuple[list[ForecastOutput], pd.DataFrame]:
    """Fit GLP Empirical-Bayes BVAR with COVID SV & optional US global spillover conditioning.

    Returns:
        (list_of_ForecastOutput, projected_mean_path_df)
    """
    # Select available core endogenous columns (deduplicating identical CPI/Core CPI and dropping stale series!)
    candidate_cols = ["GDP_YOY", "CORE_CPI_YOY", "CPI_YOY", "UNEMP", "POLICY_RATE", "YIELD_10Y"]
    ref_max_ts = (
        quarterly_core["GDP_YOY"].dropna().index.max()
        if "GDP_YOY" in quarterly_core.columns and quarterly_core["GDP_YOY"].notna().any()
        else pd.Timestamp(origin_date)
    )
    stale_cutoff = ref_max_ts - pd.Timedelta(days=280)

    endo_cols: list[str] = []
    for col in candidate_cols:
        if col in quarterly_core.columns and quarterly_core[col].dropna().shape[0] >= 28:
            col_max = quarterly_core[col].dropna().index.max()
            if col != "GDP_YOY" and col_max < stale_cutoff:
                # Prevent one stale secondary series (e.g. CPI ending in 2021) from truncating the entire VAR!
                continue
            if col == "CPI_YOY" and "CORE_CPI_YOY" in endo_cols:
                diff_norm = (quarterly_core["CPI_YOY"] - quarterly_core["CORE_CPI_YOY"]).abs().mean()
                if pd.isna(diff_norm) or diff_norm < 1e-4:
                    continue
            endo_cols.append(col)

    if len(endo_cols) < 3:
        return [], pd.DataFrame()

    df_endo = quarterly_core[endo_cols].copy().sort_index()
    # Cleanly interpolate internal 1-quarter gaps only (never forward-fill trailing unobserved quarters!)
    df_endo = df_endo.interpolate(limit=2, limit_area="inside").dropna()
    if len(df_endo) < 28:
        return [], pd.DataFrame()

    # Align weakly exogenous US/Global spillover block for non-US economies
    exog_cols: list[str] = []
    exog_mat: np.ndarray | None = None
    if country_iso != "USA" and us_exog_history is not None and not us_exog_history.empty:
        df_us = us_exog_history.reindex(df_endo.index).ffill().bfill()
        valid_exog = [c for c in df_us.columns if df_us[c].notna().all()]
        if valid_exog:
            exog_cols = valid_exog
            exog_mat = df_us[exog_cols].to_numpy(dtype=float)

    endo_mat = df_endo.to_numpy(dtype=float)
    T_all, n = endo_mat.shape
    m_exog = len(exog_cols)
    Y_raw, X_raw = _build_var_matrices(endo_mat, exog_mat, p)
    eff_index = df_endo.index[p:]

    # Estimate univariate AR(1) residual scales for Minnesota prior scaling
    ar_scales = np.zeros(n, dtype=float)
    for j in range(n):
        yj = endo_mat[:, j]
        dy = np.diff(yj)
        mad_sig = float(np.median(np.abs(dy - np.median(dy))) * 1.4826)
        ar_scales[j] = max(mad_sig, 0.25)

    # Prior own-lag persistence: higher for rates/unemployment, moderate for growth/inflation
    prior_rho = np.array(
        [0.92 if c in {"UNEMP", "POLICY_RATE", "YIELD_10Y"} else 0.78 for c in endo_cols],
        dtype=float,
    )
    y_init_mean = np.mean(endo_mat[: min(12, T_all)], axis=0)
    exog_init_mean = (
        np.mean(exog_mat[: min(12, T_all)], axis=0) if exog_mat is not None else None
    )

    # GLP (2015) + Lenza-Primiceri (2022) Empirical-Bayes Hyperparameter Optimization via Log Marginal Likelihood
    best_ml = -1e18
    best_tuple: tuple[float, float, float, float] = (0.25, 1.0, 1.0, 4.0)
    best_B = np.zeros((X_raw.shape[1], n))
    best_Sigma = np.eye(n)

    has_covid = bool(((eff_index >= pd.Timestamp("2020-01-01")) & (eff_index <= pd.Timestamp("2021-06-30"))).any())
    covid_grid = (1.0, 3.0, 5.5) if has_covid else (1.0,)

    for lam in (0.12, 0.25, 0.45, 0.75):
        for mu_soc in (0.5, 1.5, 4.0):
            for delta_dio in (0.5, 2.0):
                Y_d, X_d = _build_glp_dummy_observations(
                    y_init_mean,
                    ar_scales,
                    prior_rho,
                    p=p,
                    m_exog=m_exog,
                    lam=lam,
                    mu_soc=mu_soc,
                    delta_dio=delta_dio,
                    exog_init_mean=exog_init_mean,
                )
                for c_scale in covid_grid:
                    scales = covid_scale_vector(eff_index, covid_scale=c_scale)
                    Y_w = Y_raw / scales[:, None]
                    X_w = X_raw / scales[:, None]
                    ml, B_hat, Sigma_hat, _ = _niw_log_marginal_likelihood(
                        Y_w, X_w, Y_d, X_d, scales
                    )
                    if ml > best_ml:
                        best_ml = ml
                        best_tuple = (lam, mu_soc, delta_dio, c_scale)
                        best_B = B_hat
                        best_Sigma = Sigma_hat

    B_stable = _dampen_companion(best_B, n, p)

    # EWMA Stochastic Volatility covariance blend at origin T (prevents 2020 from inflating 2027 fan charts)
    scales_opt = covid_scale_vector(eff_index, covid_scale=best_tuple[3])
    resid_all = (Y_raw - X_raw @ B_stable) / scales_opt[:, None]
    tail_len = min(20, len(resid_all))
    tail_r = resid_all[-tail_len:]
    ewma_w = np.array([0.88 ** (tail_len - 1 - i) for i in range(tail_len)], dtype=float)
    ewma_w /= ewma_w.sum()
    sigma_ewma = (tail_r.T * ewma_w) @ tail_r
    Sigma_pred = 0.65 * best_Sigma + 0.35 * sigma_ewma
    # Symmetrize and ensure positive definite
    Sigma_pred = 0.5 * (Sigma_pred + Sigma_pred.T) + 1e-6 * np.eye(n)

    last_obs_dt = df_endo.index[-1].date()
    step_offset = max(0, round((origin_date - last_obs_dt).days / 91.25))
    max_h = max(horizons)
    total_steps = max_h + step_offset

    # Prepare conditioned future exogenous US spillover trajectory for non-US countries
    future_exog = np.zeros((total_steps, m_exog), dtype=float)
    if m_exog > 0:
        last_exog = exog_mat[-1]
        for s in range(total_steps):
            tgt_dt = add_quarters(last_obs_dt, s + 1)
            tgt_ts = pd.Timestamp(tgt_dt)
            if us_exog_future is not None and tgt_ts in us_exog_future.index:
                row_vals = [
                    float(us_exog_future.loc[tgt_ts, c])
                    if c in us_exog_future.columns and pd.notna(us_exog_future.loc[tgt_ts, c])
                    else float(last_exog[j])
                    for j, c in enumerate(exog_cols)
                ]
                future_exog[s, :] = row_vals
            else:
                # Mean-revert gently toward last observed if beyond US projection horizon
                future_exog[s, :] = last_exog

    # Monte Carlo predictive simulation (deterministic seed per country + origin for reproducibility)
    rng = np.random.default_rng(abs(hash((country_iso, origin_date.isoformat()))) % (2**32))
    chol = np.linalg.cholesky(Sigma_pred)
    sim_paths = np.zeros((n_draws, total_steps, n), dtype=float)
    mean_path = np.zeros((total_steps, n), dtype=float)

    # Deterministic mean path
    hist_mean = list(endo_mat[-p:])
    for s in range(total_steps):
        x_vec = np.concatenate(
            [*[hist_mean[-lag] for lag in range(1, p + 1)], future_exog[s] if m_exog > 0 else [], [1.0]]
        )
        y_next = x_vec @ B_stable
        mean_path[s] = y_next
        hist_mean.append(y_next)

    # Stochastic fan-chart draws
    for d in range(n_draws):
        hist_d = [v.copy() for v in endo_mat[-p:]]
        shocks = rng.standard_normal((total_steps, n)) @ chol.T
        for s in range(total_steps):
            x_vec = np.concatenate(
                [*[hist_d[-lag] for lag in range(1, p + 1)], future_exog[s] if m_exog > 0 else [], [1.0]]
            )
            y_next = x_vec @ B_stable + shocks[s]
            sim_paths[d, s] = y_next
            hist_d.append(y_next)

    # Build projected DataFrame for downstream US->Global conditioning
    proj_dates = [pd.Timestamp(add_quarters(last_obs_dt, s + 1)) for s in range(total_steps)]
    proj_df = pd.DataFrame(mean_path, index=pd.DatetimeIndex(proj_dates), columns=endo_cols)

    # Compute exogenous global spillover impact magnitude at 4Q for attribution
    exog_norm_by_var: dict[str, float] = {}
    if m_exog > 0:
        B_exog = B_stable[n * p : n * p + m_exog, :]
        for j, col in enumerate(endo_cols):
            exog_norm_by_var[col] = round(float(np.sum(np.abs(B_exog[:, j]))), 3)

    outputs: list[ForecastOutput] = []
    for j, col in enumerate(endo_cols):
        if col not in ENDO_TARGET_MAP:
            continue
        ind_code, tfm = ENDO_TARGET_MAP[col]
        cid = f"{country_iso}.{ind_code}"
        for h in horizons:
            target_dt = add_quarters(origin_date, h)
            raw_steps = round((target_dt - last_obs_dt).days / 91.25)
            if raw_steps <= 0:
                continue
            step_idx = raw_steps - 1
            if step_idx < 0 or step_idx >= total_steps:
                continue

            draws_h = sim_paths[:, step_idx, j]
            q10, q25, q50, q75, q90 = np.percentile(draws_h, [10, 25, 50, 75, 90])
            pt = float(mean_path[step_idx, j])
            se = float(np.std(draws_h, ddof=1))

            outputs.append(
                ForecastOutput(
                    canonical_id=cid,
                    country_iso=country_iso,
                    indicator_code=ind_code,
                    model_family="MACRO_BVAR",
                    model_id="BVAR_GLP_SV_GLOBAL",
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
                    drivers={
                        "glp_lambda": best_tuple[0],
                        "glp_mu_soc": best_tuple[1],
                        "glp_delta_dio": best_tuple[2],
                        "covid_vol_scale": best_tuple[3],
                        "global_spillover_weight": exog_norm_by_var.get(col, 0.0),
                    },
                )
            )

    return outputs, proj_df
