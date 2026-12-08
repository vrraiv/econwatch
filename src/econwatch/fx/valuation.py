"""Institutional FX Fair Value Engine: BEER (DOLS + ECM), Relative & Balassa-Samuelson PPP, and STFV.

Sign convention (strictly enforced across all outputs):
  - Internal log real currency strength `q_t` ALWAYS satisfies: higher `q_t` = STRONGER local currency.
  - `% Misalignment = (exp(q_T - q_hat_T) - 1) * 100`:
      +10.0% => currency is 10.0% OVERVALUED (expensive vs fair value)
      -10.0% => currency is 10.0% UNDERVALUED (cheap vs fair value)
  - Displayed nominal spot & fair values follow standard FX market quotation:
      EUR/USD, GBP/USD, AUD/USD, NZD/USD -> USD per 1 LCU
      USD/JPY, USD/CAD, USD/CHF, USD/NOK, USD/SEK, USD/BRL, ... -> LCU per 1 USD
      USA (USD) -> Broad Trade-Weighted USD Index (DTWEXBGS) & BIS Broad REER
"""

from __future__ import annotations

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

# Market quotation conventions (standard FX desk convention)
USD_PER_LCU_ISOS = {"EA20", "GBR", "AUS", "NZL"}

G10_FLOAT_ISOS = {"USA", "EA20", "JPN", "GBR", "CHE", "CAN", "AUS", "NZL", "NOR", "SWE"}
MANAGED_OR_PEG_ISOS = {"CHN", "DNK", "HKG", "SAU", "ARE", "VNM", "EGY", "NGA", "ARG"}

# Trade-weighted G10 ex-US benchmark weights for Broad USD (USA) BEER differentials
G10_EX_US_WEIGHTS: dict[str, float] = {
    "EA20": 0.35,
    "CAN": 0.20,
    "JPN": 0.18,
    "GBR": 0.14,
    "CHE": 0.05,
    "AUS": 0.05,
    "SWE": 0.03,
}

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


def _series_from_rows(rows: list[tuple[Any, float]]) -> pd.Series:
    if not rows:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    idx = pd.to_datetime([r[0] for r in rows])
    vals = [float(r[1]) for r in rows]
    s = pd.Series(vals, index=idx, dtype=float)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.dropna()


def _to_monthly_eom(s: pd.Series, method: str = "last") -> pd.Series:
    if s.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    if method == "mean":
        m = s.resample("ME").mean()
    else:
        m = s.resample("ME").last()
    return m.ffill(limit=4)


def _to_weekly_fri(s: pd.Series, ffill_limit: int = 4) -> pd.Series:
    if s.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    return s.resample("W-FRI").last().ffill(limit=ffill_limit)


def _build_cpi_index(raw_s: pd.Series, transform: str, units: str, freq: str) -> pd.Series:
    """Return a strictly positive monthly CPI price level index (base ~100) even if source is YoY%."""
    if raw_s.empty:
        return pd.Series(dtype=float)
    s = raw_s.sort_index()
    is_pct_yoy = transform == "LEVEL" and units in {"PCT", "PCT_YOY"}
    if is_pct_yoy:
        # Reconstruct synthetic price index by compounding monthly YoY%/12
        m = s.resample("ME").last().interpolate(limit=6)
        log_step = np.log1p(np.clip(m.to_numpy(dtype=float), -20.0, 200.0) / 100.0) / 12.0
        idx_vals = 100.0 * np.exp(np.cumsum(np.nan_to_num(log_step, nan=0.0)))
        return pd.Series(idx_vals, index=m.index)

    pos = s[s > 0]
    if pos.empty:
        return pd.Series(dtype=float)
    if freq in {"Q", "A"}:
        # Smooth log-linear interpolation from quarterly/annual CPI level to month-end
        log_m = np.log(pos).resample("ME").last().interpolate(method="time", limit=12)
        return np.exp(log_m).ffill(limit=4)
    return pos.resample("ME").last().ffill(limit=3)


def _build_real_gdp_log_index(raw_s: pd.Series, transform: str, units: str, freq: str) -> pd.Series:
    """Return a monthly log Real GDP volume index (used for Balassa-Samuelson relative growth)."""
    if raw_s.empty:
        return pd.Series(dtype=float)
    s = raw_s.sort_index()
    is_pct_yoy = transform == "LEVEL" and units in {"PCT", "PCT_YOY"}
    if is_pct_yoy:
        if freq == "Q":
            q = s.resample("QE").last().dropna()
            log_lvl = np.cumsum(np.log1p(np.clip(q.to_numpy(dtype=float), -25.0, 40.0) / 100.0) / 4.0)
            q_s = pd.Series(log_lvl, index=q.index)
        else:
            a = s.resample("YE").last().dropna()
            log_lvl = np.cumsum(np.log1p(np.clip(a.to_numpy(dtype=float), -25.0, 40.0) / 100.0))
            q_s = pd.Series(log_lvl, index=a.index)
        return q_s.resample("ME").last().interpolate(method="time", limit=12).ffill(limit=6)

    pos = s[s > 0]
    if pos.empty:
        return pd.Series(dtype=float)
    log_s = np.log(pos)
    return log_s.resample("ME").last().interpolate(method="time", limit=12).ffill(limit=6)


def _fit_bounded_dols_beer(
    y: pd.Series,
    X: pd.DataFrame,
    prior_beta: np.ndarray,
    bounds: list[tuple[float, float]],
    prior_strength: float = 18.0,
) -> tuple[float, np.ndarray, pd.Series, dict[str, float | None]]:
    """Estimate Stock-Watson Dynamic OLS BEER with sign-constrained Empirical-Bayes Ridge shrinkage.

    y = alpha + X_centered @ beta + leads/lags(dX) @ gamma + eps
    Regularizes beta gently toward economic priors `prior_beta` so coefficients remain economically
    coherent across noisy EM regimes while letting strong empirical signals dominate.
    """
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    n = len(df)
    k = X.shape[1]
    if n < 36:
        # Pure prior fallback when sample is too short
        x_mean = X.mean(axis=0).fillna(0.0)
        x_c = (X - x_mean).fillna(0.0)
        beta = prior_beta.copy()
        alpha = float(y.dropna().mean()) if not y.dropna().empty else 0.0
        fitted = alpha + pd.Series(x_c.to_numpy(dtype=float) @ beta, index=X.index)
        return alpha, beta, fitted, {"r2": None, "ecmSpeed": None, "halfLifeQuarters": None, "nObs": n}

    y_arr = df["y"].to_numpy(dtype=float)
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
        dols_pen = 5.0 * float(np.dot(gamma_p, gamma_p)) if n_dols > 0 else 0.0
        return (sse + prior_pen + dols_pen) / (n_reg * y_var)

    init = np.concatenate([[float(np.mean(yv))], prior_beta, np.zeros(n_dols)])
    full_bounds = [(None, None), *bounds, *[(-2.0, 2.0)] * n_dols]
    opt = minimize(_loss, init, method="L-BFGS-B", bounds=full_bounds)
    alpha_hat = float(opt.x[0])
    beta_hat = np.asarray(opt.x[1 : 1 + k], dtype=float)

    # Equilibrium fitted path over full aligned index (strictly static long-run cointegrating relation)
    full_xc = (X - x_mean).fillna(0.0)
    fitted_full = pd.Series(alpha_hat + full_xc.to_numpy(dtype=float) @ beta_hat, index=X.index)

    # Goodness-of-fit on long-run relation
    y_eval = df["y"]
    f_eval = fitted_full.reindex(y_eval.index)
    ss_res = float(np.sum((y_eval - f_eval) ** 2))
    ss_tot = float(np.sum((y_eval - y_eval.mean()) ** 2))
    r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-10 else 0.0

    # Quarterly Error-Correction Model (ECM) for mean-reversion speed & half-life
    q_y = y_eval.resample("QE").last().dropna()
    q_f = f_eval.resample("QE").last().reindex(q_y.index).dropna()
    q_idx = q_y.index.intersection(q_f.index)
    ecm_speed: float | None = None
    half_life_q: float | None = None
    if len(q_idx) >= 16:
        dy = q_y.loc[q_idx].diff()
        err_lag = (q_y.loc[q_idx] - q_f.loc[q_idx]).shift(1)
        ecm_df = pd.concat([dy.rename("dy"), err_lag.rename("err")], axis=1).dropna()
        if len(ecm_df) >= 12 and float(ecm_df["err"].std()) > 1e-5:
            A = np.column_stack([np.ones(len(ecm_df)), ecm_df["err"].to_numpy(dtype=float)])
            coef, *_ = np.linalg.lstsq(A, ecm_df["dy"].to_numpy(dtype=float), rcond=None)
            phi = float(coef[1])
            ecm_speed = round(phi, 4)
            if -0.80 < phi < -0.015:
                half_life_q = round(float(-np.log(2.0) / np.log(1.0 + phi)), 1)

    return (
        alpha_hat,
        beta_hat,
        fitted_full,
        {
            "r2": round(r2, 3),
            "ecmSpeed": ecm_speed,
            "halfLifeQuarters": half_life_q,
            "nObs": n,
        },
    )


def _fit_kalman_tvp_beer(
    y: pd.Series,
    X: pd.DataFrame,
    prior_beta: np.ndarray,
    bounds: list[tuple[float, float]],
    *,
    q_alpha: float = 2.0e-6,
    q_beta: float = 2.5e-5,
    kappa: float = 0.015,
    obs_r: float = 0.015,
    unit_scales: np.ndarray | None = None,
) -> tuple[pd.Series, pd.DataFrame, pd.Series, dict[str, float | None]]:
    """Strictly causal Kalman Time-Varying Parameter BEER with prior-anchored OU slopes.

    State vector theta_t = [alpha_t, beta_1t, ..., beta_kt]:
      - alpha_t = alpha_{t-1} + eta_t,  Var(eta_t) = q_alpha (ultra-slow ~0.5%/yr structural drift after burn-in)
      - beta_t  = (1 - kappa) * beta_{t-1} + kappa * prior_beta + w_t (mean-reverting OU slopes projected to bounds)
    Joseph-form covariance update preserves strict positive-definiteness across noisy EM series.
    """
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    n = len(df)
    k = X.shape[1]
    x_cols = list(X.columns)

    if n < 24:
        alpha0 = float(y.dropna().mean()) if not y.dropna().empty else 0.0
        xm = X.mean(axis=0).fillna(0.0)
        fitted = alpha0 + pd.Series((X - xm).fillna(0.0).to_numpy(dtype=float) @ prior_beta, index=X.index)
        betas_df = pd.DataFrame(np.tile(prior_beta, (len(X), 1)), index=X.index, columns=x_cols)
        alpha_s = pd.Series(alpha0, index=X.index)
        return fitted, betas_df, alpha_s, {"r2": None, "ecmSpeed": None, "halfLifeQuarters": None, "nObs": n}

    y_arr = df["y"].to_numpy(dtype=float)
    X_arr = df[x_cols].to_numpy(dtype=float)
    p = k + 1

    scales = unit_scales if unit_scales is not None else np.array([2.0, 0.15, 2.5, 0.15], dtype=float)[:k]
    if len(scales) < k:
        scales = np.ones(k, dtype=float)
    q_beta_vec = q_beta / (scales ** 2)

    burn_in = min(36, max(12, n // 3))
    lo_b = np.array([b[0] for b in bounds], dtype=float)
    hi_b = np.array([b[1] for b in bounds], dtype=float)

    theta = np.concatenate([[float(np.mean(y_arr[:burn_in]))], prior_beta.copy()])
    P = np.diag(np.concatenate([[0.04], (0.02 / scales) ** 2]))

    F = np.eye(p)
    F[1:, 1:] = (1.0 - kappa) * np.eye(k)
    d_pull = np.concatenate([[0.0], kappa * prior_beta])

    fv_arr = np.empty(n, dtype=float)
    alpha_arr = np.empty(n, dtype=float)
    beta_arr = np.empty((n, k), dtype=float)

    for t in range(n):
        xm_t = np.mean(X_arr[: max(t + 1, burn_in)], axis=0)
        xt = np.concatenate([[1.0], X_arr[t] - xm_t])

        qa_t = q_alpha if t >= burn_in else 0.0
        Q = np.diag(np.concatenate([[qa_t], q_beta_vec]))
        theta_pred = F @ theta + d_pull
        P_pred = F @ P @ F.T + Q

        S = float(xt @ P_pred @ xt) + obs_r
        K = (P_pred @ xt) / S
        innov = y_arr[t] - float(xt @ theta_pred)
        theta = theta_pred + K * innov
        theta[1:] = np.clip(theta[1:], lo_b, hi_b)

        I_Kxt = np.eye(p) - np.outer(K, xt)
        P = I_Kxt @ P_pred @ I_Kxt.T + obs_r * np.outer(K, K)

        fv_arr[t] = float(xt @ theta)
        alpha_arr[t] = theta[0]
        beta_arr[t] = theta[1:]

    fitted_df_idx = pd.Series(fv_arr, index=df.index)
    betas_df_idx = pd.DataFrame(beta_arr, index=df.index, columns=x_cols)
    alpha_df_idx = pd.Series(alpha_arr, index=df.index)

    fitted_full = fitted_df_idx.reindex(X.index).ffill().bfill()
    betas_full = betas_df_idx.reindex(X.index).ffill().bfill()
    alpha_full = alpha_df_idx.reindex(X.index).ffill().bfill()

    # Diagnostics evaluated post-burn-in so initial transient doesn't skew R2 or ECM half-life
    eval_slice = df.index[burn_in:] if n > burn_in + 24 else df.index
    y_eval = df.loc[eval_slice, "y"]
    f_eval = fitted_df_idx.loc[eval_slice]
    ss_res = float(np.sum((y_eval - f_eval) ** 2))
    ss_tot = float(np.sum((y_eval - y_eval.mean()) ** 2))
    r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-10 else 0.0

    q_y = y_eval.resample("QE").last().dropna()
    q_f = f_eval.resample("QE").last().reindex(q_y.index).dropna()
    q_idx = q_y.index.intersection(q_f.index)
    ecm_speed: float | None = None
    half_life_q: float | None = None
    if len(q_idx) >= 16:
        dy = q_y.loc[q_idx].diff()
        err_lag = (q_y.loc[q_idx] - q_f.loc[q_idx]).shift(1)
        ecm_df = pd.concat([dy.rename("dy"), err_lag.rename("err")], axis=1).dropna()
        if len(ecm_df) >= 12 and float(ecm_df["err"].std()) > 1e-5:
            A = np.column_stack([np.ones(len(ecm_df)), ecm_df["err"].to_numpy(dtype=float)])
            coef, *_ = np.linalg.lstsq(A, ecm_df["dy"].to_numpy(dtype=float), rcond=None)
            phi = float(coef[1])
            ecm_speed = round(phi, 4)
            if -0.80 < phi < -0.015:
                half_life_q = round(float(-np.log(2.0) / np.log(1.0 + phi)), 1)

    return (
        fitted_full,
        betas_full,
        alpha_full,
        {
            "r2": round(r2, 3),
            "ecmSpeed": ecm_speed,
            "halfLifeQuarters": half_life_q,
            "nObs": n,
        },
    )


def _quandt_andrews_break_test(
    y: pd.Series,
    X: pd.DataFrame,
    prior_beta: np.ndarray,
    bounds: list[tuple[float, float]],
) -> dict[str, Any]:
    """Detect the dominant structural break date (Quandt-Andrews sup-F) and level shift across regimes."""
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    n = len(df)
    x_cols = list(X.columns)
    k = len(x_cols)
    p = k + 1
    if n < 72:
        return {
            "supF": None,
            "breakDate": None,
            "interceptShiftPct": None,
            "regimeStatus": "SHORT SAMPLE",
        }

    yv = df["y"].to_numpy(dtype=float)
    Xv = df[x_cols].to_numpy(dtype=float)
    Z = np.column_stack([np.ones(n), Xv])
    coef_full, *_ = np.linalg.lstsq(Z, yv, rcond=None)
    rss_full = float(np.sum((yv - Z @ coef_full) ** 2))

    trim = max(int(0.15 * n), p + 12)
    best_f = 0.0
    best_t = -1
    for t in range(trim, n - trim):
        c1, *_ = np.linalg.lstsq(Z[:t], yv[:t], rcond=None)
        c2, *_ = np.linalg.lstsq(Z[t:], yv[t:], rcond=None)
        rss_split = float(np.sum((yv[:t] - Z[:t] @ c1) ** 2) + np.sum((yv[t:] - Z[t:] @ c2) ** 2))
        if rss_split > 1e-12:
            f_stat = ((rss_full - rss_split) / p) / (rss_split / (n - 2 * p))
            if f_stat > best_f:
                best_f = f_stat
                best_t = t

    if best_t < 0:
        return {
            "supF": None,
            "breakDate": None,
            "interceptShiftPct": None,
            "regimeStatus": "STABLE",
        }

    break_dt = df.index[best_t].strftime("%Y-%m")
    # Measure conditional equilibrium level shift at full-sample mean X across the detected break using bounded DOLS
    q_pre, X_pre = df["y"].iloc[:best_t], df[x_cols].iloc[:best_t]
    q_post, X_post = df["y"].iloc[best_t:], df[x_cols].iloc[best_t:]
    a_pre, b_pre, _, _ = _fit_bounded_dols_beer(q_pre, X_pre, prior_beta, bounds, prior_strength=20.0)
    a_post, b_post, _, _ = _fit_bounded_dols_beer(q_post, X_post, prior_beta, bounds, prior_strength=20.0)
    xm = df[x_cols].mean(axis=0).to_numpy(dtype=float)
    lvl_pre = a_pre + float((xm - X_pre.mean(axis=0).to_numpy(dtype=float)) @ b_pre)
    lvl_post = a_post + float((xm - X_post.mean(axis=0).to_numpy(dtype=float)) @ b_post)
    shift_pct = round(_pct_from_log(lvl_post - lvl_pre), 1)

    if best_f >= 35.0 and abs(shift_pct) >= 8.0:
        status = "STRUCTURAL BREAK"
    elif best_f >= 18.0 or abs(shift_pct) >= 5.0:
        status = "MODERATE DRIFT"
    else:
        status = "STABLE"

    return {
        "supF": round(best_f, 1),
        "breakDate": break_dt,
        "interceptShiftPct": shift_pct,
        "regimeStatus": status,
    }


def _fit_stfv_rolling(
    log_spot_strength: pd.Series,
    X_weekly: pd.DataFrame,
    window_weeks: int = 156,
) -> dict[str, Any] | None:
    """Short-Term Financial Fair Value (3Y rolling Ridge regression on 2Y spread, equities, commodities, HY OAS)."""
    df = pd.concat([log_spot_strength.rename("y"), X_weekly], axis=1).dropna()
    if len(df) < 40:
        return None
    tail = df.iloc[-window_weeks:]
    y = tail["y"].to_numpy(dtype=float)
    cols = list(X_weekly.columns)
    X_mat = tail[cols].to_numpy(dtype=float)

    mu = X_mat.mean(axis=0)
    sd = np.where(X_mat.std(axis=0) > 1e-6, X_mat.std(axis=0), 1.0)
    Z = (X_mat - mu) / sd
    y_mu = float(y.mean())
    yc = y - y_mu

    # Ridge regularization (alpha = 12.0 on standardized predictors prevents collinearity blow-up)
    ridge_alpha = 12.0
    XtX = Z.T @ Z + ridge_alpha * np.eye(Z.shape[1])
    beta_z = np.linalg.solve(XtX, Z.T @ yc)
    fitted = y_mu + Z @ beta_z
    resid = y - fitted

    ss_res = float(np.dot(resid, resid))
    ss_tot = float(np.dot(yc, yc))
    r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-10 else 0.0
    resid_std = max(float(np.std(resid, ddof=1)), 0.005)
    last_resid = float(resid[-1])
    zscore = last_resid / resid_std

    # 3-month (13-week) driver move contributions in %
    lookback = min(13, len(Z) - 1)
    dZ = Z[-1] - Z[-1 - lookback]
    driver_3m_pct = {
        cols[i]: round(float(dZ[i] * beta_z[i] * 100.0), 2)
        for i in range(len(cols))
    }

    return {
        "lastMisalignmentLog": last_resid,
        "misalignmentPct": round(_pct_from_log(last_resid), 2),
        "zscore": round(zscore, 2),
        "r2": round(r2, 3),
        "windowWeeks": len(tail),
        "fittedSeries": pd.Series(fitted, index=tail.index),
        "drivers3mPct": driver_3m_pct,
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

        # Also grab live daily sovereign 2Y/10Y zero yields from yield_curve_params (prevents stale DBnomics tails!)
        yc_rows = conn.execute(
            """
            SELECT country_iso, obs_date, y02, y10
            FROM yield_curve_params
            WHERE curve_type = 'NOMINAL_ZERO'
              AND obs_date >= DATE '2016-01-01'
            ORDER BY country_iso, obs_date ASC
            """
        ).fetchall()

        # Also grab EconWatch +4Q CPI ensemble forecasts for G10 forward-looking real yield readout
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

    # Splice live daily yield_curve_params y02 / y10 onto YIELD_02Y / YIELD_10Y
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
        if ind == "YIELD_02Y" and iso in yc_y02_by_iso:
            yc_s = _series_from_rows(yc_y02_by_iso[iso])
            if not yc_s.empty:
                if base.empty:
                    return yc_s
                # Prefer live yield_curve_params wherever available from its start date onward
                cutoff = yc_s.index[0]
                return pd.concat([base[base.index < cutoff], yc_s]).sort_index()
        elif ind == "YIELD_10Y" and iso in yc_y10_by_iso:
            yc_s = _series_from_rows(yc_y10_by_iso[iso])
            if not yc_s.empty:
                if base.empty:
                    return yc_s
                cutoff = yc_s.index[0]
                return pd.concat([base[base.index < cutoff], yc_s]).sort_index()
        return base

    # 1. Build US baseline series (monthly & weekly)
    # Use 18-month half-life EWMA CPI trend for BEER real yields (suppresses transient CPI spikes like 2021-22)
    us_cpi_meta = meta_map.get(("USA", "CPI_HEADLINE"), ("M", "YOY_PCT", "INDEX"))
    us_cpi_m = _build_cpi_index(_get_series("USA", "CPI_HEADLINE"), us_cpi_meta[1], us_cpi_meta[2], us_cpi_meta[0])
    us_cpi_yoy_m = (us_cpi_m.pct_change(12) * 100.0).dropna()
    us_cpi_trend_m = us_cpi_yoy_m.ewm(halflife=18, min_periods=6).mean()
    us_gdp_meta = meta_map.get(("USA", "GDP_REAL"), ("Q", "YOY_PCT", "LCU_BN"))
    us_gdp_log_m = _build_real_gdp_log_index(_get_series("USA", "GDP_REAL"), us_gdp_meta[1], us_gdp_meta[2], us_gdp_meta[0])
    us_y10_m = _to_monthly_eom(_get_series("USA", "YIELD_10Y"))
    us_y02_m = _to_monthly_eom(_get_series("USA", "YIELD_02Y"))
    us_pol_m = _to_monthly_eom(_get_series("USA", "POLICY_RATE"))
    us_ca_m = _to_monthly_eom(_get_series("USA", "CURRENT_ACCOUNT_GDP")).rolling(12, min_periods=1).mean()
    # Compute real yields by ffilling smoothed CPI trend across the 1-2 month publication lag so live Dec yields stay live!
    us_cpi_for_rr = us_cpi_trend_m.reindex(us_y10_m.index.union(us_pol_m.index), method="ffill")
    us_real_10y_m = (us_y10_m - us_cpi_for_rr.reindex(us_y10_m.index)).dropna()
    us_real_pol_m = (us_pol_m - us_cpi_for_rr.reindex(us_pol_m.index)).dropna()

    # Build trade-weighted G10 ex-US foreign benchmark for Broad USD (USA) BEER differentials
    def _weighted_g10_ex_us(series_by_iso: dict[str, pd.Series]) -> pd.Series:
        parts = []
        weights_used = []
        for g_iso, w in G10_EX_US_WEIGHTS.items():
            s = series_by_iso.get(g_iso)
            if s is not None and not s.dropna().empty:
                parts.append(s.rename(g_iso))
                weights_used.append((g_iso, w))
        if not parts:
            return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
        df_g = pd.concat(parts, axis=1, sort=True).ffill(limit=4)
        num = pd.Series(0.0, index=df_g.index)
        den = pd.Series(0.0, index=df_g.index)
        for g_iso, w in weights_used:
            valid = df_g[g_iso].notna()
            num = num + df_g[g_iso].fillna(0.0) * w
            den = den + valid.astype(float) * w
        return (num / den.replace(0.0, np.nan)).dropna()

    g10_rr_map: dict[str, pd.Series] = {}
    g10_ca_map: dict[str, pd.Series] = {}
    g10_gdp_map: dict[str, pd.Series] = {}
    g10_y02_w_map: dict[str, pd.Series] = {}
    for g_iso in G10_EX_US_WEIGHTS:
        g_cpi_meta = meta_map.get((g_iso, "CPI_HEADLINE"), ("M", "YOY_PCT", "INDEX"))
        g_cpi = _build_cpi_index(_get_series(g_iso, "CPI_HEADLINE"), g_cpi_meta[1], g_cpi_meta[2], g_cpi_meta[0])
        g_cpi_yoy = (g_cpi.pct_change(12) * 100.0).dropna()
        g_cpi_trend = g_cpi_yoy.ewm(halflife=18, min_periods=6).mean()
        g_y10 = _to_monthly_eom(_get_series(g_iso, "YIELD_10Y"))
        g_cpi_aligned = g_cpi_trend.reindex(g_y10.index, method="ffill")
        g10_rr_map[g_iso] = (g_y10 - g_cpi_aligned).dropna()
        g10_ca_map[g_iso] = _to_monthly_eom(_get_series(g_iso, "CURRENT_ACCOUNT_GDP")).rolling(12, min_periods=1).mean()
        g_gdp_meta = meta_map.get((g_iso, "GDP_REAL"), ("Q", "YOY_PCT", "LCU_BN"))
        g_gdp = _build_real_gdp_log_index(_get_series(g_iso, "GDP_REAL"), g_gdp_meta[1], g_gdp_meta[2], g_gdp_meta[0])
        if not g_gdp.dropna().empty:
            g10_gdp_map[g_iso] = g_gdp - float(g_gdp.dropna().iloc[0])
        g10_y02_w_map[g_iso] = _to_weekly_fri(_get_series(g_iso, "YIELD_02Y"), ffill_limit=6)

    g10_ex_us_rr_m = _weighted_g10_ex_us(g10_rr_map)
    g10_ex_us_ca_m = _weighted_g10_ex_us(g10_ca_map)
    g10_ex_us_gdp_m = _weighted_g10_ex_us(g10_gdp_map)
    g10_ex_us_y02_w = _weighted_g10_ex_us(g10_y02_w_map)

    # Weekly US financial baselines for STFV
    us_y02_w = _get_series("USA", "YIELD_02Y").resample("W-FRI").last().ffill(limit=4)
    us_y10_w = _get_series("USA", "YIELD_10Y").resample("W-FRI").last().ffill(limit=4)
    us_pol_w = _get_series("USA", "POLICY_RATE").resample("W-FRI").last().ffill(limit=8)
    us_eq_w = np.log(_get_series("USA", "EQUITY_INDEX").clip(lower=1e-6)).resample("W-FRI").last().ffill(limit=4)
    us_hy_w = _get_series("USA", "CREDIT_SPREAD_HY").resample("W-FRI").last().ffill(limit=4)

    # 2. Build Monthly & Weekly Real Commodity Series (deflated by US CPI, log base 2016=0)
    comm_log_real_m: dict[str, pd.Series] = {}
    comm_log_w: dict[str, pd.Series] = {}
    comm_snapshots: list[dict[str, Any]] = []
    us_cpi_log_m = np.log(us_cpi_m.clip(lower=1e-6))

    for c_code in ALL_COMM_CODES:
        s_raw = _get_series("USA", c_code)
        s_pos = s_raw[s_raw > 0]
        if s_pos.empty:
            continue
        sm = _to_monthly_eom(s_pos)
        log_sm = np.log(sm)
        # Deflate by US CPI to get real commodity price
        real_log_sm = (log_sm - us_cpi_log_m.reindex(log_sm.index, method="ffill")).dropna()
        if not real_log_sm.empty:
            base_slice = real_log_sm.loc["2015-01-01":"2019-12-31"]
            base_val = float(base_slice.mean()) if not base_slice.empty else float(real_log_sm.mean())
            comm_log_real_m[c_code] = real_log_sm - base_val

        sw = np.log(s_pos).resample("W-FRI").last().ffill(limit=8)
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
        """Construct signed monthly real CTOT and weekly nominal CTOT for an economy."""
        scale, weights = COMMODITY_BASKETS.get(iso, (0.25, {"COMM_ALL_IDX": 0.5, "COMM_ENERGY_IDX": -0.5}))
        m_parts: list[pd.Series] = []
        w_parts: list[pd.Series] = []
        basket_desc: list[dict[str, Any]] = []
        for code, wt in weights.items():
            eff_w = scale * wt
            if code in comm_log_real_m:
                m_parts.append(comm_log_real_m[code] * eff_w)
            if code in comm_log_w:
                w_parts.append(comm_log_w[code] * eff_w)
            basket_desc.append(
                {
                    "code": code,
                    "label": COMMODITY_LABELS.get(code, code),
                    "weight": round(wt, 2),
                    "effectiveWeight": round(eff_w, 2),
                }
            )
        if not m_parts:
            return pd.Series(dtype=float, index=pd.DatetimeIndex([])), pd.Series(dtype=float, index=pd.DatetimeIndex([])), basket_desc
        m_df = pd.concat(m_parts, axis=1, sort=True).ffill(limit=3)
        ctot_m = m_df.sum(axis=1, min_count=1).dropna()
        w_df = pd.concat(w_parts, axis=1, sort=True).ffill(limit=8) if w_parts else pd.DataFrame()
        ctot_w = w_df.sum(axis=1, min_count=1).dropna() if not w_df.empty else pd.Series(dtype=float, index=pd.DatetimeIndex([]))
        return ctot_m, ctot_w, basket_desc

    # 3. Estimate BEER, Relative PPP, BS-PPP, STFV & BIS REER across all 39 currency zones
    order_rank = {iso: idx for idx, iso in enumerate(PREFERRED_ORDER)}
    countries_sorted = sorted(country_rows, key=lambda r: (order_rank.get(r[0], 999), r[0]))

    currency_results: list[dict[str, Any]] = []

    for iso, c_name, region, tier, currency, is_g10, _ in countries_sorted:
        fx_raw_d = _get_series(iso, "FX_SPOT_USD")
        fx_raw_d = fx_raw_d[fx_raw_d > 0]
        if fx_raw_d.empty:
            continue

        pair_label, quote_mode = _quote_label(iso, currency)
        regime = (
            "G10_FLOAT"
            if iso in G10_FLOAT_ISOS
            else ("MANAGED_OR_PEG" if iso in MANAGED_OR_PEG_ISOS else "EM_FLOAT")
        )

        latest_spot_raw = float(fx_raw_d.iloc[-1])
        latest_spot_dt = fx_raw_d.index[-1].date().isoformat()
        display_spot = _spot_to_display(latest_spot_raw, quote_mode)

        reer_m = _to_monthly_eom(_get_series(iso, "REER"))
        reer_m = reer_m[reer_m > 0]
        cpi_meta = meta_map.get((iso, "CPI_HEADLINE"), ("M", "YOY_PCT", "INDEX"))
        cpi_m = _build_cpi_index(_get_series(iso, "CPI_HEADLINE"), cpi_meta[1], cpi_meta[2], cpi_meta[0])
        cpi_yoy_m = (cpi_m.pct_change(12) * 100.0).dropna()
        cpi_trend_m = cpi_yoy_m.ewm(halflife=18, min_periods=6).mean()
        gdp_meta = meta_map.get((iso, "GDP_REAL"), ("Q", "YOY_PCT", "LCU_BN"))
        gdp_log_m = _build_real_gdp_log_index(_get_series(iso, "GDP_REAL"), gdp_meta[1], gdp_meta[2], gdp_meta[0])
        y10_m = _to_monthly_eom(_get_series(iso, "YIELD_10Y"))
        y02_m = _to_monthly_eom(_get_series(iso, "YIELD_02Y"))
        pol_m = _to_monthly_eom(_get_series(iso, "POLICY_RATE"))
        ca_m = _to_monthly_eom(_get_series(iso, "CURRENT_ACCOUNT_GDP")).rolling(12, min_periods=1).mean()
        ctot_m, ctot_w, basket_desc = _build_country_ctot(iso)

        # Canonical monthly log real strength q_t (higher = stronger local currency)
        fx_m = _to_monthly_eom(fx_raw_d)
        if iso == "USA":
            # Broad USD is valued via official BIS Broad REER (higher = stronger real USD)
            if reer_m.empty:
                continue
            q_m = np.log(reer_m).loc["2000-01-01":].dropna()
            # Carry current month using latest daily DTWEXBGS % change since last BIS REER month
            if fx_m.index[-1] > q_m.index[-1] and q_m.index[-1] in fx_m.index:
                drift = float(np.log(fx_m.iloc[-1] / fx_m.loc[q_m.index[-1]]))
                q_m.loc[fx_m.index[-1]] = float(q_m.iloc[-1]) + drift
        else:
            common_q = fx_m.index.intersection(cpi_m.index).intersection(us_cpi_m.index)
            common_q = common_q[common_q >= pd.Timestamp("2000-01-01")]
            if len(common_q) < 24:
                continue
            q_m = (-np.log(fx_m.loc[common_q]) + np.log(cpi_m.loc[common_q]) - np.log(us_cpi_m.loc[common_q])).dropna()
            # Extend to latest daily spot month if FX is 1-2 months fresher than CPI
            if fx_m.index[-1] > q_m.index[-1]:
                last_q_dt = q_m.index[-1]
                spot_delta = float(-np.log(fx_m.iloc[-1] / fx_m.loc[last_q_dt])) if last_q_dt in fx_m.index else 0.0
                q_m.loc[fx_m.index[-1]] = float(q_m.iloc[-1]) + spot_delta

        # --- Build 4 BEER Fundamental Predictors (Monthly, 2000-2026) ---
        idx_m = q_m.index
        # 1) Real Yield Differential using 18M-halflife EWMA CPI trend (10Y preferred, Policy Rate fallback)
        # IMPORTANT: Always `.dropna()` BEFORE `.reindex(idx_m, method="ffill")` so lagging tails never forward-fill NaN!
        rate_basis = "10Y Real (18M EWMA)"
        if iso == "USA":
            rr_diff_raw = (us_real_10y_m - g10_ex_us_rr_m.reindex(us_real_10y_m.index, method="ffill")).dropna()
            real_rate_diff = rr_diff_raw.reindex(idx_m, method="ffill").bfill().clip(-12.0, 12.0)
            rate_basis = "US vs G10 10Y Real"
        elif len(y10_m.dropna()) >= 48:
            cpi_for_y10 = cpi_trend_m.reindex(y10_m.index, method="ffill")
            rr_dom = (y10_m - cpi_for_y10).dropna()
            us_rr_on_dom = us_real_10y_m.reindex(rr_dom.index, method="ffill")
            rr_diff_raw = (rr_dom - us_rr_on_dom).dropna()
            real_rate_diff = rr_diff_raw.reindex(idx_m, method="ffill").bfill().clip(-15.0, 15.0)
        else:
            cpi_for_pol = cpi_trend_m.reindex(pol_m.index, method="ffill")
            rr_dom = (pol_m - cpi_for_pol).dropna()
            us_rr_on_dom = us_real_pol_m.reindex(rr_dom.index, method="ffill")
            rr_diff_raw = (rr_dom - us_rr_on_dom).dropna()
            real_rate_diff = rr_diff_raw.reindex(idx_m, method="ffill").bfill().clip(-15.0, 15.0)
            rate_basis = "Policy Real (18M EWMA)"

        # 2) Commodity Terms of Trade (real)
        ctot_aligned = ctot_m.dropna().reindex(idx_m, method="ffill").bfill().fillna(0.0)

        # 3) External Balance (CA % GDP differential vs US, or US vs G10 ex-US for USA)
        if iso == "USA":
            ca_diff_raw = (ca_m - g10_ex_us_ca_m.reindex(ca_m.index, method="ffill")).dropna()
            ca_diff = ca_diff_raw.reindex(idx_m, method="ffill").bfill().fillna(0.0).clip(-15.0, 15.0)
        else:
            ca_diff_raw = (ca_m - us_ca_m.reindex(ca_m.index, method="ffill")).dropna()
            ca_diff = ca_diff_raw.reindex(idx_m, method="ffill").bfill().fillna(0.0).clip(-18.0, 18.0)

        # 4) Relative Real GDP Productivity Proxy (Balassa-Samuelson)
        if iso == "USA":
            us_norm_gdp = us_gdp_log_m - float(us_gdp_log_m.dropna().iloc[0])
            prod_raw = (us_norm_gdp - g10_ex_us_gdp_m.reindex(us_norm_gdp.index, method="ffill")).dropna()
            prod_rel = (prod_raw.reindex(idx_m, method="ffill").bfill() - float(prod_raw.iloc[0])) if not prod_raw.empty else pd.Series(0.0, index=idx_m)
            prod_rel = prod_rel.fillna(0.0).clip(-1.2, 1.8)
        else:
            prod_raw = (gdp_log_m - us_gdp_log_m.reindex(gdp_log_m.index, method="ffill")).dropna()
            prod_rel = (prod_raw.reindex(idx_m, method="ffill").bfill() - float(prod_raw.iloc[0])) if not prod_raw.empty else pd.Series(0.0, index=idx_m)
            prod_rel = prod_rel.fillna(0.0).clip(-1.2, 1.8)

        # --- MODEL 1: Relative PPP & Balassa-Samuelson PPP ---
        ppp_log_fv = float(q_m.mean())
        ppp_mis_log = float(q_m.iloc[-1]) - ppp_log_fv
        ppp_mis_pct = _pct_from_log(ppp_mis_log)
        ppp_spot_fv = _fair_value_display(display_spot, ppp_mis_log, quote_mode)

        # Balassa-Samuelson PPP (1-factor bounded Ridge on relative real GDP growth)
        bs_X = pd.DataFrame({"productivity": prod_rel}, index=idx_m)
        _, bs_beta, bs_fitted, _ = _fit_bounded_dols_beer(
            q_m,
            bs_X,
            prior_beta=np.array([0.25]),
            bounds=[(0.0, 0.70)],
            prior_strength=25.0,
        )
        bs_mis_log = float(q_m.iloc[-1]) - float(bs_fitted.iloc[-1])
        bs_mis_pct = _pct_from_log(bs_mis_log)
        bs_spot_fv = _fair_value_display(display_spot, bs_mis_log, quote_mode)

        # --- MODEL 2A: Kalman TVP-BEER (Primary — OOS-validated OU-TVP slopes + slow-drift intercept) ---
        # --- MODEL 2B: Static Stock-Watson DOLS BEER (Retained as fixed-anchor secular benchmark) ---
        beer_X = pd.DataFrame(
            {
                "realRateDiff": real_rate_diff.fillna(0.0),
                "commodityTot": ctot_aligned,
                "externalBalance": ca_diff,
                "productivity": prod_rel,
            },
            index=idx_m,
        )
        beer_priors = np.array([0.025, 0.22, 0.012, 0.25], dtype=float)
        beer_bounds = [
            (0.004, 0.060),  # Real yield differential (+1pp -> +0.4% to +6.0%)
            (0.000, 0.650),  # Signed country commodity ToT
            (0.000, 0.035),  # Current Account % GDP differential
            (0.000, 0.650),  # Balassa-Samuelson relative real GDP
        ]

        # Primary: Strictly causal Kalman OU-TVP BEER
        tvp_fitted, tvp_betas_df, tvp_alpha_s, beer_diag = _fit_kalman_tvp_beer(
            q_m,
            beer_X,
            prior_beta=beer_priors,
            bounds=beer_bounds,
            q_alpha=2.0e-6,
            q_beta=2.5e-5,
            kappa=0.015,
            obs_r=0.015,
        )
        beer_beta = tvp_betas_df.iloc[-1].to_numpy(dtype=float)
        beer_fitted = tvp_fitted
        eval_start = min(36, max(12, len(q_m) // 3))
        beer_resid = (q_m - beer_fitted).iloc[eval_start:].dropna()
        beer_resid_std = max(float(beer_resid.std(ddof=1)), 0.025) if len(beer_resid) > 6 else 0.08
        beer_mis_log = float(q_m.iloc[-1]) - float(beer_fitted.iloc[-1])
        beer_mis_pct = _pct_from_log(beer_mis_log)
        beer_z = beer_mis_log / beer_resid_std
        beer_spot_fv = _fair_value_display(display_spot, beer_mis_log, quote_mode)

        # Fixed-anchor Static DOLS BEER benchmark (same smoothed predictors, single 2000-present intercept)
        _, static_beta, static_fitted, static_diag = _fit_bounded_dols_beer(
            q_m,
            beer_X,
            prior_beta=beer_priors,
            bounds=beer_bounds,
            prior_strength=18.0,
        )
        static_mis_log = float(q_m.iloc[-1]) - float(static_fitted.iloc[-1])
        static_mis_pct = _pct_from_log(static_mis_log)
        static_spot_fv = _fair_value_display(display_spot, static_mis_log, quote_mode)

        # Structural break stability audit (Quandt-Andrews sup-F + conditional level shift)
        stability_diag = _quandt_andrews_break_test(q_m, beer_X, beer_priors, beer_bounds)

        # Exact additive TVP-BEER fundamental contributions (% shift of equilibrium real FX vs full-sample mean)
        beer_means = beer_X.mean(axis=0)
        init_idx = min(eval_start, len(tvp_alpha_s) - 1)
        xm_init = beer_X.iloc[: max(init_idx + 1, 1)].mean(axis=0).to_numpy(dtype=float)
        beta_init = tvp_betas_df.iloc[init_idx].to_numpy(dtype=float)
        alpha_init_at_mean = float(tvp_alpha_s.iloc[init_idx]) + float((beer_means.to_numpy(dtype=float) - xm_init) @ beta_init)
        alpha_latest = float(tvp_alpha_s.iloc[-1])
        regime_drift_pct = round(_pct_from_log(alpha_latest - alpha_init_at_mean), 2)
        beer_driver_pct = {
            "realRateDiff": round(float(beer_beta[0] * (beer_X["realRateDiff"].iloc[-1] - beer_means["realRateDiff"]) * 100.0), 2),
            "commodityTot": round(float(beer_beta[1] * (beer_X["commodityTot"].iloc[-1] - beer_means["commodityTot"]) * 100.0), 2),
            "externalBalance": round(float(beer_beta[2] * (beer_X["externalBalance"].iloc[-1] - beer_means["externalBalance"]) * 100.0), 2),
            "productivity": round(float(beer_beta[3] * (beer_X["productivity"].iloc[-1] - beer_means["productivity"]) * 100.0), 2),
            "regimeDrift": regime_drift_pct,
        }

        # --- BIS Broad REER Valuation (Trade-Weighted Basket using same Kalman TVP-BEER) ---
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
                reer_X = beer_X.reindex(log_reer.index, method="ffill").fillna(0.0)
                reer_fit, _, _, _ = _fit_kalman_tvp_beer(
                    log_reer, reer_X, prior_beta=beer_priors, bounds=beer_bounds,
                    q_alpha=2.0e-6, q_beta=2.5e-5, kappa=0.015, obs_r=0.015,
                )
                reer_beer_mis_pct = round(_pct_from_log(float(log_reer.iloc[-1] - reer_fit.iloc[-1])), 2)

        # --- MODEL 3: STFV (Short-Term Financial Fair Value, 3Y Rolling Weekly Regression) ---
        stfv_res: dict[str, Any] | None = None
        stfv_spot_fv: float | None = None
        fx_w = fx_raw_d.resample("W-FRI").last().ffill(limit=2)
        if len(fx_w) >= 60:
            y_stfv = np.log(fx_w) if iso == "USA" else -np.log(fx_w)
            stfv_cols: dict[str, pd.Series] = {}

            # 2Y yield differential (10Y / Policy fallback)
            y02_w_dom = _to_weekly_fri(_get_series(iso, "YIELD_02Y"), ffill_limit=12)
            y10_w_dom = _to_weekly_fri(_get_series(iso, "YIELD_10Y"), ffill_limit=16)
            pol_w_dom = _to_weekly_fri(_get_series(iso, "POLICY_RATE"), ffill_limit=24)
            if iso == "USA":
                stfv_cols["rateDiff2y"] = (us_y02_w - g10_ex_us_y02_w).ffill(limit=12)
            elif len(y02_w_dom.dropna()) >= 52:
                stfv_cols["rateDiff2y"] = (y02_w_dom - us_y02_w).ffill(limit=12)
            elif len(y10_w_dom.dropna()) >= 52:
                stfv_cols["rateDiff2y"] = (y10_w_dom - us_y10_w).ffill(limit=16)
            elif len(pol_w_dom.dropna()) >= 52:
                stfv_cols["rateDiff2y"] = (pol_w_dom - us_pol_w).ffill(limit=24)

            # Relative equity performance
            eq_dom_raw = _get_series(iso, "EQUITY_INDEX")
            if iso != "USA" and len(eq_dom_raw[eq_dom_raw > 0]) >= 52:
                eq_dom_w = _to_weekly_fri(np.log(eq_dom_raw[eq_dom_raw > 0]), ffill_limit=8)
                stfv_cols["equityRel"] = (eq_dom_w - us_eq_w).ffill(limit=8)
            elif iso == "USA" and not us_eq_w.empty:
                stfv_cols["equityRel"] = us_eq_w

            if not ctot_w.empty:
                stfv_cols["commoditySpot"] = ctot_w.ffill(limit=12)
            if not us_hy_w.empty:
                stfv_cols["riskHyOas"] = us_hy_w.ffill(limit=8)

            if len(stfv_cols) >= 2:
                X_stfv = pd.DataFrame(stfv_cols).reindex(y_stfv.index, method="ffill").ffill(limit=16)
                stfv_res = _fit_stfv_rolling(y_stfv, X_stfv, window_weeks=156)
                if stfv_res is not None:
                    stfv_spot_fv = _fair_value_display(
                        display_spot, float(stfv_res["lastMisalignmentLog"]), quote_mode
                    )

        # Build compact monthly historical nominal Spot vs TVP-BEER FV vs Static BEER FV vs PPP FV & TVP betas (2010+)
        hist_slice = q_m.loc["2010-01-01":]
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

        for dt_ts, q_val in hist_slice.items():
            raw_fx_t = float(fx_m.reindex([dt_ts], method="ffill").iloc[0]) if dt_ts in fx_m.index or not fx_m.loc[:dt_ts].empty else None
            if raw_fx_t is None or not np.isfinite(raw_fx_t) or raw_fx_t <= 0:
                continue
            disp_t = _spot_to_display(raw_fx_t, quote_mode)
            bf_t = float(beer_fitted.loc[dt_ts]) if dt_ts in beer_fitted.index else float(q_val)
            sf_t = float(static_fitted.loc[dt_ts]) if dt_ts in static_fitted.index else float(q_val)
            mis_b_t = float(q_val) - bf_t
            mis_s_t = float(q_val) - sf_t
            mis_p_t = float(q_val) - ppp_log_fv
            fv_b_t = _fair_value_display(disp_t, mis_b_t, quote_mode)
            fv_s_t = _fair_value_display(disp_t, mis_s_t, quote_mode)
            fv_p_t = _fair_value_display(disp_t, mis_p_t, quote_mode)
            # +/- 1 sigma valuation band around TVP-BEER Fair Value
            fv_hi = _fair_value_display(disp_t, mis_b_t - beer_resid_std, quote_mode)
            fv_lo = _fair_value_display(disp_t, mis_b_t + beer_resid_std, quote_mode)
            hist_dates.append(dt_ts.strftime("%Y-%m"))
            hist_spot.append(_round_spot(disp_t))
            hist_beer_fv.append(_round_spot(fv_b_t))
            hist_static_beer_fv.append(_round_spot(fv_s_t))
            hist_ppp_fv.append(_round_spot(fv_p_t))
            hist_beer_upper.append(_round_spot(max(fv_hi, fv_lo)))
            hist_beer_lower.append(_round_spot(min(fv_hi, fv_lo)))
            hist_mis_pct.append(round(_pct_from_log(mis_b_t), 2))
            hist_static_mis_pct.append(round(_pct_from_log(mis_s_t), 2))
            if dt_ts in tvp_betas_df.index:
                b_row = tvp_betas_df.loc[dt_ts]
                hist_b_rr.append(round(float(b_row["realRateDiff"]), 4))
                hist_b_tot.append(round(float(b_row["commodityTot"]), 4))
                hist_b_ca.append(round(float(b_row["externalBalance"]), 4))
                hist_b_prod.append(round(float(b_row["productivity"]), 4))
            else:
                hist_b_rr.append(None)
                hist_b_tot.append(None)
                hist_b_ca.append(None)
                hist_b_prod.append(None)

        # 1Y Commodity Terms of Trade change
        ctot_1y_pct: float | None = None
        if len(ctot_m) >= 13:
            ctot_1y_pct = round(_pct_from_log(float(ctot_m.iloc[-1] - ctot_m.iloc[-13])), 2)

        # Latest real yield differential & forward-looking G10 real yield check
        latest_rr_diff = _clean_float(float(real_rate_diff.iloc[-1]), 2) if not real_rate_diff.dropna().empty else None
        fwd_rr_diff: float | None = None
        if iso != "USA" and iso in cpi_fcst_4q and "USA" in cpi_fcst_4q and not y10_m.empty and not us_y10_m.empty:
            fwd_rr_diff = round((float(y10_m.iloc[-1]) - cpi_fcst_4q[iso]) - (float(us_y10_m.iloc[-1]) - cpi_fcst_4q["USA"]), 2)

        # Composite signal combining BEER (65%) + BS-PPP (35%) for structural valuation badge
        composite_mis_pct = round(0.65 * beer_mis_pct + 0.35 * bs_mis_pct, 2)
        if regime == "MANAGED_OR_PEG":
            signal = "PEGGED / MANAGED"
        elif composite_mis_pct <= -10.0:
            signal = "DEEP VALUE"
        elif composite_mis_pct <= -4.0:
            signal = "UNDERVALUED"
        elif composite_mis_pct >= 10.0:
            signal = "STRETCHED RICH"
        elif composite_mis_pct >= 4.0:
            signal = "OVERVALUED"
        else:
            signal = "FAIR VALUE"

        currency_results.append(
            {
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
                "asOfDate": latest_spot_dt,
                "spot": _round_spot(display_spot),
                "beerModel": "KALMAN_TVP",
                "beerFairValue": _round_spot(beer_spot_fv),
                "beerMisalignmentPct": round(beer_mis_pct, 2),
                "beerZscore": round(beer_z, 2),
                "staticBeerFairValue": _round_spot(static_spot_fv),
                "staticBeerMisalignmentPct": round(static_mis_pct, 2),
                "pppFairValue": _round_spot(ppp_spot_fv),
                "pppMisalignmentPct": round(ppp_mis_pct, 2),
                "bsPppFairValue": _round_spot(bs_spot_fv),
                "bsPppMisalignmentPct": round(bs_mis_pct, 2),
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
                "currentAccountPctGdp": _clean_float(float(ca_m.iloc[-1]), 2) if not ca_m.dropna().empty else None,
                "commodityTot1yPct": ctot_1y_pct,
                "beerDriversPct": beer_driver_pct,
                "beerDiagnostics": {
                    "r2": beer_diag["r2"],
                    "ecmSpeed": beer_diag["ecmSpeed"],
                    "halfLifeQuarters": beer_diag["halfLifeQuarters"],
                    "nObs": beer_diag["nObs"],
                    "staticR2": static_diag["r2"],
                    "staticEcmSpeed": static_diag["ecmSpeed"],
                    "betas": {
                        "realRateDiff": round(float(beer_beta[0]), 4),
                        "commodityTot": round(float(beer_beta[1]), 4),
                        "externalBalance": round(float(beer_beta[2]), 4),
                        "productivity": round(float(beer_beta[3]), 4),
                    },
                    "staticBetas": {
                        "realRateDiff": round(float(static_beta[0]), 4),
                        "commodityTot": round(float(static_beta[1]), 4),
                        "externalBalance": round(float(static_beta[2]), 4),
                        "productivity": round(float(static_beta[3]), 4),
                    },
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
        )

    # Global KPI summary across floating G10
    g10_ex_usd = [c for c in currency_results if c["regime"] == "G10_FLOAT" and c["countryIso"] != "USA"]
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
