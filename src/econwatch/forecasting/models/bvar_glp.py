"""Giannone-Lenza-Primiceri (2015) Empirical-Bayes BVAR with Lenza-Primiceri (2022) COVID SV & Global Spillovers."""

from __future__ import annotations

import hashlib
from datetime import date

import numpy as np
import pandas as pd
from scipy.special import multigammaln
from scipy.stats import invwishart

from econwatch.forecasting.models.base import (
    ForecastOutput,
    compound_qoq_log_paths_to_yoy,
    covid_scale_vector,
    horizon_bucket_for_quarter,
    qoq_log_to_saar,
)
from econwatch.forecasting.panel import add_quarters, quarter_diff, quarter_label

ENDO_TARGET_MAP: dict[str, tuple[str, str]] = {
    "GDP_YOY": ("GDP_REAL", "YOY_PCT"),
    "GDP_QOQ_SAAR": ("GDP_REAL_QOQ_SAAR", "QOQ_SAAR"),
    "CORE_CPI_YOY": ("CPI_CORE", "YOY_PCT"),
    "CPI_YOY": ("CPI_HEADLINE", "YOY_PCT"),
    "UNEMP": ("UNEMPLOYMENT_RATE", "LEVEL"),
    "POLICY_RATE": ("POLICY_RATE", "LEVEL"),
    "YIELD_10Y": ("YIELD_10Y", "LEVEL"),
}


def deterministic_seed(*parts: str) -> int:
    """Process-independent deterministic 32-bit seed (avoids Python salted hash())."""
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def _build_var_matrices(
    endo: np.ndarray,
    exog: np.ndarray | None,
    p: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct (Y, X) where X = [Y_{t-1}, ..., Y_{t-p}, Z_t, 1]."""
    T, _n = endo.shape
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
    exog_scales: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct GLP (2015) regression dummy observations (Minnesota + SOC + DIO) for NIW prior.

    Note: The Wishart scale matrix Psi0 = diag(ar_scales^2) is kept strictly separate and
    hyperparameter-independent inside `_niw_log_marginal_likelihood`.
    """
    n = len(y_init_mean)
    k = n * p + m_exog + 1

    y_minn_list: list[np.ndarray] = []
    x_minn_list: list[np.ndarray] = []

    # 1. Minnesota lag-decay dummies (own-lag mean = prior_rho, cross-lag mean = 0)
    y1 = np.diag(prior_rho * ar_scales) / lam
    x1 = np.zeros((n, k), dtype=float)
    x1[:, :n] = np.diag(ar_scales) / lam
    y_minn_list.append(y1)
    x_minn_list.append(x1)

    for lag in range(2, p + 1):
        yl = np.zeros((n, n), dtype=float)
        xl = np.zeros((n, k), dtype=float)
        xl[:, (lag - 1) * n : lag * n] = np.diag(ar_scales * (lag**2)) / lam
        y_minn_list.append(yl)
        x_minn_list.append(xl)

    # Exogenous spillover shrinkage dummies (scaled by exogenous innovation volatility to match Minnesota lags)
    if m_exog > 0:
        ye = np.zeros((m_exog, n), dtype=float)
        xe = np.zeros((m_exog, k), dtype=float)
        e_sc = (
            np.maximum(np.asarray(exog_scales, dtype=float), 0.25)
            if exog_scales is not None and len(exog_scales) == m_exog
            else np.ones(m_exog, dtype=float)
        )
        xe[:, n * p : n * p + m_exog] = np.diag(e_sc) / (1.5 * lam)
        y_minn_list.append(ye)
        x_minn_list.append(xe)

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
    ar_scales: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact conjugate NIW log marginal likelihood & posterior with fixed hyperparameter-independent Psi0.

    Returns:
        (log_ml, B_hat, Sigma_hat, Omega1_inv_pinv, Psi1, df_post)
    """
    T, n = Y_w.shape
    d0 = float(n + 2)

    # Fixed hyperparameter-independent Wishart scale Psi0 = (d0 - n - 1) * diag(ar_scales^2) = diag(ar_scales^2)
    if ar_scales is not None:
        Psi0 = np.diag(np.maximum(ar_scales, 0.15) ** 2) + 1e-6 * np.eye(n)
    else:
        Psi0 = np.eye(n)

    # Prior precision & mean from regression dummies
    Omega0_inv = X_d.T @ X_d + 1e-8 * np.eye(X_d.shape[1])
    B0 = np.linalg.solve(Omega0_inv, X_d.T @ Y_d)

    # Exact conjugate NIW posterior
    Omega1_inv = Omega0_inv + X_w.T @ X_w
    B_hat = np.linalg.solve(Omega1_inv, X_d.T @ Y_d + X_w.T @ Y_w)

    E_data = Y_w - X_w @ B_hat
    dB = B_hat - B0
    Psi1 = Psi0 + E_data.T @ E_data + dB.T @ Omega0_inv @ dB
    Psi1 = 0.5 * (Psi1 + Psi1.T) + 1e-6 * np.eye(n)

    sign0, logdet_Omega0_inv = np.linalg.slogdet(Omega0_inv)
    sign1, logdet_Omega1_inv = np.linalg.slogdet(Omega1_inv)
    s_p0, logdet_Psi0 = np.linalg.slogdet(Psi0)
    s_p1, logdet_Psi1 = np.linalg.slogdet(Psi1)
    df_post = float(T + d0)
    Omega1 = np.linalg.pinv(Omega1_inv)
    Sigma_hat = Psi1 / max(df_post - n - 1.0, 1.0)
    if min(sign0, sign1, s_p0, s_p1) <= 0:
        return -1e18, B_hat, Sigma_hat, Omega1, Psi1, df_post

    # Exact conjugate NIW log marginal likelihood + Lenza-Primiceri (2022) COVID Jacobian
    log_ml = (
        -0.5 * n * T * np.log(np.pi)
        + multigammaln(0.5 * df_post, n)
        - multigammaln(0.5 * d0, n)
        + 0.5 * n * (logdet_Omega0_inv - logdet_Omega1_inv)
        + 0.5 * d0 * logdet_Psi0
        - 0.5 * df_post * logdet_Psi1
        - float(n * np.sum(np.log(covid_scales_eff)))
    )
    return float(log_ml), B_hat, Sigma_hat, Omega1, Psi1, df_post


def _dampen_companion(
    B_hat: np.ndarray,
    n: int,
    p: int,
    *,
    max_eig: float = 0.965,
    sample_mean: np.ndarray | None = None,
    m_exog: int = 0,
    exog_mean: np.ndarray | None = None,
) -> np.ndarray:
    """Ensure VAR/VARX companion matrix has spectral radius <= max_eig while preserving long-run equilibrium mean."""
    B = B_hat.copy()
    comp = np.zeros((n * p, n * p), dtype=float)
    comp[:n, :] = B[: n * p, :].T
    if p > 1:
        comp[n:, : n * (p - 1)] = np.eye(n * (p - 1))
    eigs = np.linalg.eigvals(comp)
    rho = float(np.max(np.abs(eigs))) if len(eigs) else 0.0
    if rho <= max_eig:
        return B

    # Include exogenous mean drift B_z @ z_mean when recovering and preserving VARX equilibrium:
    #   (I - A) mu_eq = c + B_z @ z_mean  =>  c_new = (I - A_new) mu_eq - B_z @ z_mean
    exog_shift = np.zeros(n, dtype=float)
    if m_exog > 0 and exog_mean is not None and B.shape[0] >= n * p + m_exog + 1:
        B_z = B[n * p : n * p + m_exog, :].T  # (n, m_exog)
        exog_shift = B_z @ np.asarray(exog_mean, dtype=float)

    A_old_sum = sum(B[lag * n : (lag + 1) * n, :].T for lag in range(p))
    I_minus_old = np.eye(n) - A_old_sum
    c_old = B[-1, :]
    mu_eq: np.ndarray | None = None
    if abs(np.linalg.det(I_minus_old)) > 1e-4:
        cand_mu = np.linalg.solve(I_minus_old, c_old + exog_shift)
        if np.all(np.isfinite(cand_mu)) and (
            sample_mean is None or np.max(np.abs(cand_mu - sample_mean)) < 15.0
        ):
            mu_eq = cand_mu
    if mu_eq is None and sample_mean is not None:
        mu_eq = sample_mean

    shrink = max_eig / rho
    for lag in range(p):
        B[lag * n : (lag + 1) * n, :] *= shrink ** (lag + 1)

    if mu_eq is not None:
        A_new_sum = sum(B[lag * n : (lag + 1) * n, :].T for lag in range(p))
        B[-1, :] = (np.eye(n) - A_new_sum) @ mu_eq - exog_shift

    return B


def _gaussian_ragged_edge_update(
    mu_pred: np.ndarray,
    Sigma_pred: np.ndarray,
    obs_values: dict[int, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Schur-complement conditional Gaussian update for partially observed ragged-edge quarter.

    Given 1-step forecast y_{T+1} ~ N(mu_pred, Sigma_pred) and live observed financial/macro entries
    `obs_values` (idx -> observed value), returns conditional (mu_cond, Sigma_cond) where observed
    variables are clamped exactly to their live values and unobserved variables (e.g. GDP) are
    updated via posterior cross-covariance.
    """
    n = len(mu_pred)
    obs_idx = sorted(obs_values.keys())
    unobs_idx = [i for i in range(n) if i not in obs_values]
    if not obs_idx:
        return mu_pred.copy(), Sigma_pred.copy()

    mu_cond = mu_pred.copy()
    Sigma_cond = np.zeros((n, n), dtype=float)
    y_o = np.array([obs_values[i] for i in obs_idx], dtype=float)
    for i, val in obs_values.items():
        mu_cond[i] = val

    if not unobs_idx:
        return mu_cond, Sigma_cond

    S_oo = Sigma_pred[np.ix_(obs_idx, obs_idx)] + 1e-6 * np.eye(len(obs_idx))
    S_uo = Sigma_pred[np.ix_(unobs_idx, obs_idx)]
    S_uu = Sigma_pred[np.ix_(unobs_idx, unobs_idx)]

    K_gain = S_uo @ np.linalg.inv(S_oo)
    innov_o = y_o - mu_pred[obs_idx]
    mu_u = mu_pred[unobs_idx] + K_gain @ innov_o
    S_u_cond = S_uu - K_gain @ S_uo.T
    S_u_cond = 0.5 * (S_u_cond + S_u_cond.T)
    # Clamp tiny negative numerical eigenvalues
    eigvals, eigvecs = np.linalg.eigh(S_u_cond)
    S_u_cond = eigvecs @ np.diag(np.maximum(eigvals, 1e-6)) @ eigvecs.T

    for pos, idx_u in enumerate(unobs_idx):
        mu_cond[idx_u] = float(mu_u[pos])
    Sigma_cond[np.ix_(unobs_idx, unobs_idx)] = S_u_cond
    return mu_cond, Sigma_cond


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
    """Fit GLP Empirical-Bayes BVAR with COVID SV, ragged-edge conditioning, and NIW parameter draws.

    Models quarterly log-growth `GDP_QOQ_LOG` natively (when available) and compounds every
    Monte Carlo draw into path-coherent QoQ SAAR (`GDP_REAL_QOQ_SAAR`) and YoY (`GDP_REAL`)
    forecasts, eliminating 4-quarter base-effect echoes and MA(3) overlap distortion.
    """
    use_qoq_gdp = (
        "GDP_QOQ_LOG" in quarterly_core.columns
        and quarterly_core["GDP_QOQ_LOG"].dropna().shape[0] >= 28
    )
    gdp_col = "GDP_QOQ_LOG" if use_qoq_gdp else "GDP_YOY"
    candidate_cols = [gdp_col, "CORE_CPI_YOY", "CPI_YOY", "UNEMP", "POLICY_RATE", "YIELD_10Y"]
    ref_max_ts = (
        quarterly_core[gdp_col].dropna().index.max()
        if gdp_col in quarterly_core.columns and quarterly_core[gdp_col].notna().any()
        else pd.Timestamp(origin_date)
    )
    # Require secondary endogenous series to be within 1 quarter of GDP so stale Core CPI / Unemp
    # cannot truncate 2-3 quarters of recent macro history out of VAR estimation and EWMA volatility.
    stale_cutoff = ref_max_ts - pd.Timedelta(days=105)

    endo_cols: list[str] = []
    for col in candidate_cols:
        if col in quarterly_core.columns and quarterly_core[col].dropna().shape[0] >= 28:
            col_max = quarterly_core[col].dropna().index.max()
            if col != gdp_col and col_max < stale_cutoff:
                continue
            if col == "CPI_YOY" and "CORE_CPI_YOY" in endo_cols:
                diff_norm = (quarterly_core["CPI_YOY"] - quarterly_core["CORE_CPI_YOY"]).abs().mean()
                if pd.isna(diff_norm) or diff_norm < 1e-4:
                    continue
            endo_cols.append(col)

    if len(endo_cols) < 3:
        return [], pd.DataFrame()

    df_raw_endo = quarterly_core[endo_cols].copy().sort_index()
    # Complete-case estimation sample (internal gap interpolation only — never forward-fill trailing NaNs!)
    df_endo = df_raw_endo.interpolate(limit=2, limit_area="inside").dropna()
    if len(df_endo) < 28:
        return [], pd.DataFrame()

    # Align weakly exogenous US/Global spillover block (no bfill lookahead — inner-align strictly!)
    # Avoid collinear GDP columns in exogenous block: prefer GDP_QOQ_LOG when present, else GDP_YOY.
    exog_cols: list[str] = []
    exog_mat: np.ndarray | None = None
    if country_iso != "USA" and us_exog_history is not None and not us_exog_history.empty:
        pref_us = [
            c
            for c in ("GDP_QOQ_LOG", "POLICY_RATE", "YIELD_10Y", "HY_OAS")
            if c in us_exog_history.columns
        ]
        if "GDP_QOQ_LOG" not in pref_us and "GDP_YOY" in us_exog_history.columns:
            pref_us = ["GDP_YOY", *pref_us]
        df_us = us_exog_history[pref_us].reindex(df_endo.index).ffill(limit=2) if pref_us else pd.DataFrame()
        valid_exog = [c for c in df_us.columns if df_us[c].notna().sum() >= 28]
        if valid_exog:
            joined = df_endo.join(df_us[valid_exog].add_prefix("__EXOG_"), how="inner").dropna()
            if len(joined) >= 28:
                df_endo = joined[endo_cols]
                exog_cols = valid_exog
                exog_mat = joined[[f"__EXOG_{c}" for c in exog_cols]].to_numpy(dtype=float)

    endo_mat = df_endo.to_numpy(dtype=float)
    T_all, n = endo_mat.shape
    m_exog = len(exog_cols)
    Y_raw, X_raw = _build_var_matrices(endo_mat, exog_mat, p)
    eff_index = df_endo.index[p:]

    # Robust univariate innovation scales for Minnesota prior & fixed Psi0
    ar_scales = np.zeros(n, dtype=float)
    for j in range(n):
        yj = endo_mat[:, j]
        dy = np.diff(yj)
        mad_sig = float(np.median(np.abs(dy - np.median(dy))) * 1.4826)
        ar_scales[j] = max(mad_sig, 0.25)

    # Textbook GLP Minnesota prior persistence: stationary quarterly GDP growth ~0.35, inflation ~0.78, rates/unemp ~0.92
    prior_rho = np.array(
        [
            0.35
            if c == "GDP_QOQ_LOG"
            else (0.92 if c in {"UNEMP", "POLICY_RATE", "YIELD_10Y"} else 0.78)
            for c in endo_cols
        ],
        dtype=float,
    )
    y_init_mean = np.mean(endo_mat[: min(12, T_all)], axis=0)
    y_sample_mean = np.mean(endo_mat, axis=0)
    exog_init_mean = (
        np.mean(exog_mat[: min(12, T_all)], axis=0) if exog_mat is not None else None
    )
    exog_sample_mean = np.mean(exog_mat, axis=0) if exog_mat is not None else None
    exog_scales = (
        np.array(
            [
                max(float(np.median(np.abs(np.diff(exog_mat[:, j]) - np.median(np.diff(exog_mat[:, j])))) * 1.4826), 0.25)
                for j in range(m_exog)
            ],
            dtype=float,
        )
        if exog_mat is not None and m_exog > 0
        else None
    )

    # GLP (2015) + Lenza-Primiceri (2022) Empirical-Bayes Hyperparameter Optimization
    best_ml = -1e18
    best_tuple: tuple[float, float, float, float] = (0.25, 1.0, 1.0, 4.0)
    best_B = np.zeros((X_raw.shape[1], n))
    best_Sigma = np.eye(n)
    best_Omega1 = np.eye(X_raw.shape[1]) * 1e-4
    best_Psi1 = np.eye(n)
    best_df = float(len(Y_raw) + n + 2)

    has_covid = bool(
        ((eff_index >= pd.Timestamp("2020-01-01")) & (eff_index <= pd.Timestamp("2021-06-30"))).any()
    )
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
                    exog_scales=exog_scales,
                )
                for c_scale in covid_grid:
                    scales = covid_scale_vector(eff_index, covid_scale=c_scale)
                    Y_w = Y_raw / scales[:, None]
                    X_w = X_raw / scales[:, None]
                    ml, B_hat, Sigma_hat, Omega1, Psi1, df_p = _niw_log_marginal_likelihood(
                        Y_w, X_w, Y_d, X_d, scales, ar_scales=ar_scales
                    )
                    if ml > best_ml:
                        best_ml = ml
                        best_tuple = (lam, mu_soc, delta_dio, c_scale)
                        best_B = B_hat
                        best_Sigma = Sigma_hat
                        best_Omega1 = Omega1
                        best_Psi1 = Psi1
                        best_df = df_p

    B_stable = _dampen_companion(
        best_B,
        n,
        p,
        max_eig=0.965,
        sample_mean=y_sample_mean,
        m_exog=m_exog,
        exog_mean=exog_sample_mean,
    )

    # EWMA Stochastic Volatility covariance blend at origin T
    scales_opt = covid_scale_vector(eff_index, covid_scale=best_tuple[3])
    resid_all = (Y_raw - X_raw @ B_stable) / scales_opt[:, None]
    tail_len = min(20, len(resid_all))
    tail_r = resid_all[-tail_len:]
    ewma_w = np.array([0.88 ** (tail_len - 1 - i) for i in range(tail_len)], dtype=float)
    ewma_w /= ewma_w.sum()
    sigma_ewma = (tail_r.T * ewma_w) @ tail_r
    Sigma_pred = 0.65 * best_Sigma + 0.35 * sigma_ewma
    Sigma_pred = 0.5 * (Sigma_pred + Sigma_pred.T) + 1e-6 * np.eye(n)

    last_obs_dt = df_endo.index[-1].date()
    step_offset = max(0, quarter_diff(origin_date, last_obs_dt))
    max_h = max(horizons)
    total_steps = max(1, max_h + step_offset)

    # Collect live ragged-edge observations for steps s=0..step_offset-1 (e.g. live Q4 yields/policy rate!)
    ragged_obs_by_step: dict[int, dict[int, float]] = {}
    for s in range(min(total_steps, step_offset + 1)):
        step_dt = add_quarters(last_obs_dt, s + 1)
        if step_dt > origin_date:
            break
        ts = pd.Timestamp(step_dt)
        if ts in df_raw_endo.index:
            obs_s: dict[int, float] = {}
            for j, col in enumerate(endo_cols):
                v = df_raw_endo.loc[ts, col]
                if pd.notna(v) and np.isfinite(float(v)):
                    obs_s[j] = float(v)
            if obs_s:
                ragged_obs_by_step[s] = obs_s

    # Prepare conditioned future exogenous US spillover trajectory:
    # Per-column priority: observed US history (<= origin_date) -> US BVAR projection -> last known US value.
    future_exog = np.zeros((total_steps, m_exog), dtype=float)
    if m_exog > 0:
        last_exog = exog_mat[-1]
        for s in range(total_steps):
            tgt_dt = add_quarters(last_obs_dt, s + 1)
            tgt_ts = pd.Timestamp(tgt_dt)
            row_vals: list[float] = []
            for j, c in enumerate(exog_cols):
                val_found: float | None = None
                if (
                    us_exog_history is not None
                    and tgt_dt <= origin_date
                    and tgt_ts in us_exog_history.index
                    and c in us_exog_history.columns
                ):
                    hv = us_exog_history.loc[tgt_ts, c]
                    if pd.notna(hv) and np.isfinite(float(hv)):
                        val_found = float(hv)
                if (
                    val_found is None
                    and us_exog_future is not None
                    and tgt_ts in us_exog_future.index
                    and c in us_exog_future.columns
                ):
                    fv = us_exog_future.loc[tgt_ts, c]
                    if pd.notna(fv) and np.isfinite(float(fv)):
                        val_found = float(fv)
                row_vals.append(val_found if val_found is not None else float(last_exog[j]))
            future_exog[s, :] = row_vals

    # Deterministic mean path with exact ragged-edge Gaussian conditional updating
    mean_path = np.zeros((total_steps, n), dtype=float)
    hist_mean = list(endo_mat[-p:])
    for s in range(total_steps):
        x_vec = np.concatenate(
            [*[hist_mean[-lag] for lag in range(1, p + 1)], future_exog[s] if m_exog > 0 else [], [1.0]]
        )
        y_next = x_vec @ B_stable
        if s in ragged_obs_by_step:
            y_next, _ = _gaussian_ragged_edge_update(y_next, Sigma_pred, ragged_obs_by_step[s])
        mean_path[s] = y_next
        hist_mean.append(y_next)

    # Monte Carlo predictive simulation with BOTH NIW parameter uncertainty AND innovation shocks
    rng = np.random.default_rng(deterministic_seed("BVAR_GLP", country_iso, origin_date.isoformat()))
    Omega1_sym = 0.5 * (best_Omega1 + best_Omega1.T) + 1e-8 * np.eye(best_Omega1.shape[0])
    try:
        L_omega = np.linalg.cholesky(Omega1_sym)
    except np.linalg.LinAlgError:
        ev, evec = np.linalg.eigh(Omega1_sym)
        L_omega = evec @ np.diag(np.sqrt(np.maximum(ev, 1e-8)))
    iw_scale = 0.5 * (best_Psi1 + best_Psi1.T) + 1e-6 * np.eye(n)
    iw_df = max(best_df, float(n + 3))
    chol_base = np.linalg.cholesky(Sigma_pred)

    sim_paths = np.zeros((n_draws, total_steps, n), dtype=float)
    for d in range(n_draws):
        # Posterior parameter draw: Sigma_d ~ IW(df, Psi1), B_d ~ MN(B_stable, Sigma_d, Omega1)
        try:
            Sigma_d = invwishart.rvs(df=iw_df, scale=iw_scale, random_state=rng)
            Sigma_d = 0.5 * (Sigma_d + Sigma_d.T) + 1e-6 * np.eye(n)
            # Blend draw covariance with EWMA SV scale so 2020 doesn't re-inflate 2027 shock vol
            Sigma_eff = 0.65 * Sigma_d + 0.35 * sigma_ewma
            Sigma_eff = 0.5 * (Sigma_eff + Sigma_eff.T) + 1e-6 * np.eye(n)
            L_sig = np.linalg.cholesky(Sigma_eff)
            Z_b = rng.standard_normal(B_stable.shape)
            B_d = _dampen_companion(
                B_stable + L_omega @ Z_b @ L_sig.T,
                n,
                p,
                max_eig=0.975,
                sample_mean=y_sample_mean,
                m_exog=m_exog,
                exog_mean=exog_sample_mean,
            )
        except Exception:
            L_sig = chol_base
            Sigma_eff = Sigma_pred
            B_d = B_stable

        hist_d = [v.copy() for v in endo_mat[-p:]]
        shocks = rng.standard_normal((total_steps, n)) @ L_sig.T
        for s in range(total_steps):
            x_vec = np.concatenate(
                [*[hist_d[-lag] for lag in range(1, p + 1)], future_exog[s] if m_exog > 0 else [], [1.0]]
            )
            y_pred_d = x_vec @ B_d
            if s in ragged_obs_by_step:
                mu_c, Sig_c = _gaussian_ragged_edge_update(y_pred_d, Sigma_eff, ragged_obs_by_step[s])
                if np.max(np.diag(Sig_c)) > 1e-9:
                    ev_c, evec_c = np.linalg.eigh(Sig_c)
                    L_c = evec_c @ np.diag(np.sqrt(np.maximum(ev_c, 0.0)))
                    y_next = mu_c + L_c @ rng.standard_normal(n)
                else:
                    y_next = mu_c
            else:
                y_next = y_pred_d + shocks[s]
            sim_paths[d, s] = y_next
            hist_d.append(y_next)

    proj_dates = [pd.Timestamp(add_quarters(last_obs_dt, s + 1)) for s in range(total_steps)]
    proj_df = pd.DataFrame(mean_path, index=pd.DatetimeIndex(proj_dates), columns=endo_cols)

    # Trailing 3 quarters of actual realized GDP_QOQ_LOG (up to last_obs_dt) for exact path compounding into YoY
    hist_qoq_tail3 = np.zeros(3, dtype=float)
    yoy_mean_path: np.ndarray | None = None
    yoy_sim_paths: np.ndarray | None = None
    saar_mean_path: np.ndarray | None = None
    saar_sim_paths: np.ndarray | None = None
    if use_qoq_gdp and "GDP_QOQ_LOG" in endo_cols:
        gdp_j = endo_cols.index("GDP_QOQ_LOG")
        obs_qoq_ser = quarterly_core["GDP_QOQ_LOG"].dropna().sort_index()
        obs_qoq_ser = obs_qoq_ser[obs_qoq_ser.index <= pd.Timestamp(last_obs_dt)]
        hist_qoq_tail3 = obs_qoq_ser.tail(3).to_numpy(dtype=float)
        yoy_mean_path = compound_qoq_log_paths_to_yoy(hist_qoq_tail3, mean_path[:, gdp_j])
        yoy_sim_paths = compound_qoq_log_paths_to_yoy(hist_qoq_tail3, sim_paths[:, :, gdp_j])
        saar_mean_path = np.asarray(qoq_log_to_saar(mean_path[:, gdp_j]), dtype=float)
        saar_sim_paths = np.asarray(qoq_log_to_saar(sim_paths[:, :, gdp_j]), dtype=float)
        proj_df["GDP_YOY"] = yoy_mean_path
        proj_df["GDP_QOQ_SAAR"] = saar_mean_path

    exog_norm_by_var: dict[str, float] = {}
    if m_exog > 0:
        B_exog = B_stable[n * p : n * p + m_exog, :]
        for j, col in enumerate(endo_cols):
            exog_norm_by_var[col] = round(float(np.sum(np.abs(B_exog[:, j]))), 3)

    outputs: list[ForecastOutput] = []
    for j, col in enumerate(endo_cols):
        if col == "GDP_QOQ_LOG" and yoy_mean_path is not None and yoy_sim_paths is not None and saar_mean_path is not None and saar_sim_paths is not None:
            emit_specs = [
                ("GDP_REAL", "YOY_PCT", yoy_mean_path, yoy_sim_paths),
                ("GDP_REAL_QOQ_SAAR", "QOQ_SAAR", saar_mean_path, saar_sim_paths),
            ]
        elif col in ENDO_TARGET_MAP:
            ind_code, tfm = ENDO_TARGET_MAP[col]
            emit_specs = [(ind_code, tfm, mean_path[:, j], sim_paths[:, :, j])]
        else:
            continue

        for ind_code, tfm, m_vec, d_mat in emit_specs:
            cid = f"{country_iso}.{ind_code}"
            for h in horizons:
                target_dt = add_quarters(origin_date, h)
                raw_steps = quarter_diff(target_dt, last_obs_dt)
                if raw_steps <= 0:
                    continue
                step_idx = raw_steps - 1
                if step_idx < 0 or step_idx >= total_steps:
                    continue
                # Do not emit a backcast/nowcast for already-observed cells or real-time market/rate targets
                if h <= 0 and (
                    j in ragged_obs_by_step.get(step_idx, {})
                    or col in {"POLICY_RATE", "YIELD_10Y"}
                ):
                    continue

                draws_h = d_mat[:, step_idx]
                q10, q25, q50, q75, q90 = np.percentile(draws_h, [10, 25, 50, 75, 90])
                pt = float(m_vec[step_idx])
                se = float(np.std(draws_h, ddof=1))

                outputs.append(
                    ForecastOutput(
                        canonical_id=cid,
                        country_iso=country_iso,
                        indicator_code=ind_code,
                        model_family="MACRO_BVAR",
                        model_id="BVAR_GLP_SV_GLOBAL",
                        model_version="2.1",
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
                            "ragged_edge_conditioned": bool(ragged_obs_by_step),
                            "gdp_state": gdp_col,
                        },
                    )
                )

    return outputs, proj_df
