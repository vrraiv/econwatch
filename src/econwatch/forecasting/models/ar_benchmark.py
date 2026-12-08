"""Univariate AR(p) macro benchmark and Random-Walk yield benchmark."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from econwatch.forecasting.models.base import (
    ForecastOutput,
    covid_scale_vector,
    horizon_bucket_for_quarter,
    quantiles_from_mean_se,
)
from econwatch.forecasting.panel import add_quarters, quarter_label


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
    step_offset = max(0, round((origin_date - last_obs_dt).days / 91.25))
    total_steps = max_h + step_offset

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

    for step in range(1, total_steps + 1):
        z_next = float(
            np.dot(np.array([history_z[-k] for k in range(1, best_p + 1)], dtype=float), ar_coefs)
        )
        history_z.append(z_next)
        preds.append(mu + z_next)
        var_h = (best_sigma**2) * sum(psi[j] ** 2 for j in range(step))
        ses.append(float(np.sqrt(max(var_h, 1e-6))))

    out: list[ForecastOutput] = []
    cid = f"{country_iso}.{indicator_code}"
    for h in horizons:
        target_dt = add_quarters(origin_date, h)
        raw_steps = round((target_dt - last_obs_dt).days / 91.25)
        if raw_steps <= 0:
            # Current in-progress quarter already has partial monthly/daily prints: anchor QTD nowcast cleanly
            if h == 0 and raw_steps == 0:
                pt = round(0.85 * float(y_all[-1]) + 0.15 * preds[0], 4)
                se = round(max(best_sigma * 0.35, 0.05), 4)
            else:
                continue
        else:
            step_idx = raw_steps - 1
            if step_idx < 0 or step_idx >= len(preds):
                continue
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
                drivers={"ar_lag_order": best_p},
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
        raw_steps = max(1, round((target_dt - last_obs_dt).days / 91.25))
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
            )
        )
    return out
