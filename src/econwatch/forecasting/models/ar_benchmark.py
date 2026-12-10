"""Univariate AR(p) macro benchmark and Random-Walk yield benchmark."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd

from econwatch.forecasting.models.base import (
    ForecastOutput,
    covid_scale_vector,
    horizon_bucket_for_quarter,
    quantiles_from_mean_se,
)
from econwatch.forecasting.panel import add_quarters, quarter_diff, quarter_label


def complete_partial_quarter_from_monthly(
    monthly_series: pd.Series,
    target_q_end: date,
) -> tuple[float, float, int] | None:
    """Complete a partially observed quarter (1 or 2 months observed) from a monthly target series.

    Keeps the observed month(s) verbatim, projects the remaining `k = 3 - m_obs` month(s) via a
    COVID-weighted demeaned AR(2), and returns `(quarter_mean, se_k, m_obs)` where:
        SE_k = (sigma_m / 3) * sqrt(k * (k + 1) * (2k + 1) / 6)
    """
    s = monthly_series.dropna().sort_index()
    if len(s) < 18:
        return None
    q_start_mo = target_q_end.month - 2
    q_start_ts = pd.Timestamp(date(target_q_end.year, q_start_mo, 1))
    q_end_ts = pd.Timestamp(target_q_end)
    q_obs = s[(s.index >= q_start_ts) & (s.index <= q_end_ts)]
    m_obs = int(len(q_obs))
    if m_obs not in (1, 2):
        return None

    # Use observations strictly up through the latest observed month of the target quarter
    s_hist = s[s.index <= q_obs.index[-1]]
    if len(s_hist) < 18:
        return None

    vals = s_hist.to_numpy(dtype=float)
    w_all = 1.0 / covid_scale_vector(s_hist.index, covid_scale=4.0)
    mu = float(np.average(vals, weights=w_all))
    z = vals - mu
    y = z[2:]
    X = np.column_stack([z[1:-1], z[:-2]])
    w = w_all[2:]
    Xw = X * w[:, None]
    Yw = y * w
    try:
        beta = np.linalg.solve(Xw.T @ Xw + np.diag([0.2, 0.8]), Xw.T @ Yw)
    except np.linalg.LinAlgError:
        beta = np.array([0.85, 0.0], dtype=float)

    comp = np.array([[beta[0], beta[1]], [1.0, 0.0]], dtype=float)
    max_eig = float(np.max(np.abs(np.linalg.eigvals(comp))))
    if max_eig >= 0.96:
        shrink = 0.94 / max_eig
        beta[0] *= shrink
        beta[1] *= shrink**2

    k_missing = 3 - m_obs
    hist_z = [float(z[-2]), float(z[-1])]
    completed_vals = [float(v) for v in q_obs.to_numpy(dtype=float)]
    for _ in range(k_missing):
        nxt_z = float(beta[0] * hist_z[-1] + beta[1] * hist_z[-2])
        hist_z.append(nxt_z)
        completed_vals.append(mu + nxt_z)

    # Robust non-COVID 1-month innovation std dev
    diffs = s_hist.diff().dropna()
    non_cov_mask = covid_scale_vector(diffs.index, covid_scale=4.0) <= 1.01
    diffs_use = diffs[non_cov_mask] if int(non_cov_mask.sum()) >= 12 else diffs
    d_arr = diffs_use.to_numpy(dtype=float)
    sigma_m = float(np.median(np.abs(d_arr - np.median(d_arr))) * 1.4826)
    if not np.isfinite(sigma_m) or sigma_m < 0.05:
        sigma_m = max(float(np.std(d_arr, ddof=1)) if len(d_arr) > 2 else 0.25, 0.08)

    se_k = (sigma_m / 3.0) * math.sqrt(k_missing * (k_missing + 1) * (2 * k_missing + 1) / 6.0)
    return float(np.mean(completed_vals)), max(float(se_k), 0.04), m_obs


def fit_ar_forecast(
    series: pd.Series,
    *,
    country_iso: str,
    indicator_code: str,
    target_transform: str,
    origin_date: date,
    horizons: list[int],
    max_p: int = 4,
    is_backtest: bool = False,
    partial_monthly: pd.Series | None = None,
) -> list[ForecastOutput]:
    """Fit AIC-selected COVID-weighted AR(p) and iterate out over requested quarterly horizons."""
    s = series.dropna().sort_index()
    if len(s) < 16:
        return []

    last_obs_dt = s.index[-1].date()
    y_all = s.to_numpy(dtype=float)
    scales = covid_scale_vector(s.index, covid_scale=4.0)
    # Fit demeaned AR(p) around weighted equilibrium mean `mu` so companion-root damping
    # NEVER distorts the implied long-run mean of persistent rate/inflation series!
    w_mu = 1.0 / (scales**2)
    mu = float(np.average(y_all, weights=w_mu))
    z_all = y_all - mu

    best_aic = float("inf")
    best_ar: np.ndarray | None = None
    best_p = 1
    best_sigma = float(np.std(np.diff(y_all))) if len(y_all) > 2 else 0.5

    for p in range(1, min(max_p, len(y_all) // 6) + 1):
        n = len(z_all) - p
        if n < 12:
            continue
        Y = z_all[p:]
        X = np.column_stack([z_all[p - k : len(z_all) - k] for k in range(1, p + 1)])
        w = 1.0 / scales[p:]
        Xw = X * w[:, None]
        Yw = Y * w

        # Light ridge stabilization on AR lags
        reg = np.diag([0.05 * (k**2) for k in range(1, p + 1)])
        try:
            ar_coefs = np.linalg.solve(Xw.T @ Xw + reg, Xw.T @ Yw)
        except np.linalg.LinAlgError:
            continue

        # Ensure stationarity via companion matrix eigenvalues (long-run mean `mu` remains exact!)
        comp = np.zeros((p, p))
        comp[0, :] = ar_coefs
        if p > 1:
            comp[1:, :-1] = np.eye(p - 1)
        max_eig = float(np.max(np.abs(np.linalg.eigvals(comp))))
        if max_eig >= 0.985:
            shrink = 0.97 / max_eig
            ar_coefs = np.array([ar_coefs[k] * (shrink ** (k + 1)) for k in range(p)], dtype=float)

        resid = Yw - Xw @ ar_coefs
        sigma2 = max(float(np.mean(resid**2)), 1e-6)
        aic = n * np.log(sigma2) + 2.0 * (p + 1)
        if aic < best_aic:
            best_aic = aic
            best_ar = ar_coefs
            best_p = p
            best_sigma = float(np.sqrt(sigma2))

    if best_ar is None:
        return []

    max_h = max(horizons)
    history_z = list(z_all[-best_p:])
    step_offset = max(0, quarter_diff(origin_date, last_obs_dt))
    total_steps = max(1, max_h + step_offset)

    preds: list[float] = []
    ses: list[float] = []
    ar_coefs = best_ar

    # Compute exact MA(inf) impulse coefficients psi_j for forecast variance
    psi = [1.0]
    for j in range(1, total_steps + 1):
        val = 0.0
        for k in range(1, min(best_p, j) + 1):
            val += ar_coefs[k - 1] * psi[j - k]
        psi.append(val)

    # If the immediate next quarter (raw_steps == 1) already has 1-2 observed monthly prints,
    # complete it once and feed that completed quarter into `history_z` so subsequent horizons
    # (raw_steps >= 2) condition on the latest monthly prints rather than stepping from last_obs_dt.
    next_q_dt = add_quarters(last_obs_dt, 1)
    partial_step1 = (
        complete_partial_quarter_from_monthly(partial_monthly, next_q_dt)
        if partial_monthly is not None and not partial_monthly.empty
        else None
    )

    for step in range(1, total_steps + 1):
        if step == 1 and partial_step1 is not None:
            pt_1, se_1, _ = partial_step1
            history_z.append(pt_1 - mu)
            preds.append(pt_1)
            ses.append(se_1)
            continue
        z_next = float(
            np.dot(np.array([history_z[-k] for k in range(1, best_p + 1)], dtype=float), ar_coefs)
        )
        history_z.append(z_next)
        preds.append(mu + z_next)
        if partial_step1 is not None:
            # Propagate step-1 partial-quarter variance plus subsequent AR innovations
            se_1 = partial_step1[1]
            var_h = (psi[step - 1] ** 2) * (se_1**2) + (best_sigma**2) * sum(
                psi[j] ** 2 for j in range(step - 1)
            )
        else:
            var_h = (best_sigma**2) * sum(psi[j] ** 2 for j in range(step))
        ses.append(float(np.sqrt(max(var_h, 1e-6))))

    out: list[ForecastOutput] = []
    cid = f"{country_iso}.{indicator_code}"
    for h in horizons:
        target_dt = add_quarters(origin_date, h)
        raw_steps = quarter_diff(target_dt, last_obs_dt)
        if raw_steps <= 0:
            continue
        step_idx = raw_steps - 1
        if step_idx < 0 or step_idx >= len(preds):
            continue
        drivers: dict[str, object] = {"ar_lag_order": best_p}
        if raw_steps == 1 and partial_step1 is not None:
            drivers["partial_months_observed"] = partial_step1[2]
            drivers["completion_method"] = "monthly_ar2_completion"
        pt = round(preds[step_idx], 4)
        se = round(ses[step_idx], 4)
        q10, q25, q50, q75, q90 = quantiles_from_mean_se(pt, se)
        out.append(
            ForecastOutput(
                canonical_id=cid,
                country_iso=country_iso,
                indicator_code=indicator_code,
                model_family="TIME_SERIES_BENCHMARK",
                model_id="AR_BENCHMARK",
                model_version="1.0",
                origin_date=origin_date,
                target_date=target_dt,
                target_period_label=quarter_label(target_dt),
                horizon_steps=h,
                horizon_unit="Q",
                horizon_bucket=horizon_bucket_for_quarter(h),
                target_transform=target_transform,
                point_forecast=pt,
                q10=q10,
                q25=q25,
                q50=q50,
                q75=q75,
                q90=q90,
                std_error=se,
                is_backtest=is_backtest,
                backtest_rmse_ratio_vs_ar=1.0,
                drivers=drivers,
                lead_steps=raw_steps,
            )
        )
    return out


def fit_random_walk_yield_forecast(
    series: pd.Series,
    *,
    country_iso: str,
    indicator_code: str,
    target_transform: str,
    origin_date: date,
    horizons: list[int],
    is_backtest: bool = False,
) -> list[ForecastOutput]:
    """No-change Random-Walk yield benchmark with empirical random-walk volatility scaling."""
    s = series.dropna().sort_index()
    if len(s) < 12:
        return []

    last_obs_dt = s.index[-1].date()
    last_val = float(s.iloc[-1])
    diffs = s.diff().dropna().to_numpy(dtype=float)
    sigma_1q = float(np.median(np.abs(diffs - np.median(diffs))) * 1.4826)
    if sigma_1q < 1e-4:
        sigma_1q = float(np.std(diffs)) if len(diffs) > 1 else 0.35

    out: list[ForecastOutput] = []
    cid = f"{country_iso}.{indicator_code}"
    for h in horizons:
        target_dt = add_quarters(origin_date, h)
        raw_steps = max(1, quarter_diff(target_dt, last_obs_dt))
        se = round(sigma_1q * np.sqrt(raw_steps), 4)
        pt = round(last_val, 4)
        q10, q25, q50, q75, q90 = quantiles_from_mean_se(pt, se)
        out.append(
            ForecastOutput(
                canonical_id=cid,
                country_iso=country_iso,
                indicator_code=indicator_code,
                model_family="TIME_SERIES_BENCHMARK",
                model_id="RW_YIELD",
                model_version="1.0",
                origin_date=origin_date,
                target_date=target_dt,
                target_period_label=quarter_label(target_dt),
                horizon_steps=h,
                horizon_unit="Q",
                horizon_bucket=horizon_bucket_for_quarter(h),
                target_transform=target_transform,
                point_forecast=pt,
                q10=q10,
                q25=q25,
                q50=q50,
                q75=q75,
                q90=q90,
                std_error=se,
                is_backtest=is_backtest,
                backtest_rmse_ratio_vs_ar=1.0,
                drivers={"benchmark_type": "no_change_random_walk"},
                lead_steps=raw_steps,
            )
        )
    return out
