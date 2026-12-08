"""Mixed-Frequency State-Space Dynamic Factor Nowcaster (DynamicFactorMQ + Fixed-Parameter News)."""

from __future__ import annotations

import warnings
from datetime import date

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ

from econwatch.forecasting.models.base import (
    ForecastOutput,
    horizon_bucket_for_quarter,
    qoq_log_to_saar,
    quantiles_from_mean_se,
)
from econwatch.forecasting.panel import CountryForecastPanel, add_quarters, quarter_label


def _prepare_dfm_inputs(
    panel: CountryForecastPanel,
    *,
    max_month_ts: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Build monthly + quarterly QoQ log-growth endog DataFrames matching Mariano-Murasawa tent weights."""
    m_df = panel.monthly_indicators.copy().sort_index()
    if max_month_ts is not None:
        m_df = m_df[m_df.index <= max_month_ts]

    # Monthly growth rates & stationary survey/rate signals aligned with quarterly QoQ log-growth
    preferred_m = [
        "IND_PROD_LOG_MOM",
        "RETAIL_SALES_LOG_MOM",
        "CONSTRUCTION_OUTPUT_LOG_MOM",
        "HOUSING_STARTS_PERMITS_LOG_MOM",
        "EXPORTS_GOODS_LOG_MOM",
        "IMPORTS_GOODS_LOG_MOM",
        "CPI_HEADLINE_YOY",
        "CPI_CORE_YOY",
        "UNEMPLOYMENT_RATE",
        "OECD_CLI",
        "BUSINESS_CONFIDENCE",
        "CONSUMER_CONFIDENCE",
        "YIELD_10Y",
        "EQUITY_INDEX_LOG_MOM",
    ]
    sel_m = [
        c
        for c in preferred_m
        if c in m_df.columns
        and m_df[c].dropna().shape[0] >= 48
        and float(m_df[c].dropna().std()) > 1e-3
    ]
    if len(sel_m) < 4:
        return pd.DataFrame(), pd.DataFrame(), {}

    # Exclude monthly series lagging >2 years behind the panel edge
    latest_m_all = m_df[sel_m].dropna(how="all").index.max()
    stale_m_cut = latest_m_all - pd.Timedelta(days=365 * 2)
    sel_m = [c for c in sel_m if m_df[c].dropna().index.max() >= stale_m_cut]
    if len(sel_m) < 4:
        return pd.DataFrame(), pd.DataFrame(), {}

    endog_m = m_df[sel_m].copy()
    # Winsorize extreme pandemic monthly outliers strictly within the truncated in-sample window
    for col in sel_m:
        s = endog_m[col]
        med = float(s.median())
        mad = float((s - med).abs().median()) * 1.4826
        if mad > 1e-6:
            endog_m[col] = s.clip(lower=med - 5.5 * mad, upper=med + 5.5 * mad)

    endog_m.index = endog_m.index.to_period("M")
    endog_m = endog_m[~endog_m.index.duplicated(keep="last")].sort_index()

    # Use quarterly log-growth `GDP_QOQ_LOG` (NOT YoY!) so DynamicFactorMQ's Mariano-Murasawa
    # tent weights (1, 2, 3, 2, 1) are mathematically exact!
    if "GDP_QOQ_LOG" not in panel.quarterly_core.columns:
        return pd.DataFrame(), pd.DataFrame(), {}

    q_qoq = panel.quarterly_core["GDP_QOQ_LOG"].dropna().sort_index()
    if max_month_ts is not None:
        q_qoq = q_qoq[q_qoq.index <= max_month_ts]
    if len(q_qoq) < 20:
        return pd.DataFrame(), pd.DataFrame(), {}

    # Mildly winsorize extreme COVID single-quarter QoQ spikes (>6 MAD) in estimation sample
    q_med = float(q_qoq.median())
    q_mad = max(float((q_qoq - q_med).abs().median()) * 1.4826, 0.4)
    q_qoq_clean = q_qoq.clip(lower=q_med - 6.0 * q_mad, upper=q_med + 6.0 * q_mad)

    endog_q = pd.DataFrame({"GDP_QOQ_LOG": q_qoq_clean})
    endog_q.index = endog_q.index.to_period("Q")
    endog_q = endog_q[~endog_q.index.duplicated(keep="last")].sort_index()

    latest_m_obs = {
        col: str(endog_m[col].dropna().index[-1]) for col in sel_m if endog_m[col].notna().any()
    }
    return endog_m, endog_q, latest_m_obs


def _reconstruct_yoy_from_qoq_log(
    observed_qoq_log: pd.Series,
    pred_qoq_log: pd.Series,
) -> pd.Series:
    """Reconstruct exact GDP YoY % by compounding 4 quarters of (observed actual + DFM predicted) QoQ log-growth."""
    combined = observed_qoq_log.combine_first(pred_qoq_log).sort_index()
    # Prefer actual observed QoQ wherever realized, and DFM smoothed/forecasted QoQ beyond last actual
    if not observed_qoq_log.empty:
        last_act = observed_qoq_log.index.max()
        future_part = pred_qoq_log[pred_qoq_log.index > last_act]
        combined = pd.concat([observed_qoq_log, future_part]).sort_index()
    sum_4q = combined.rolling(4).sum()
    return (np.exp(sum_4q / 100.0) - 1.0) * 100.0


def fit_dfm_nowcast(
    panel: CountryForecastPanel,
    *,
    origin_date: date,
    horizons: list[int] | None = None,
    is_backtest: bool = False,
    compute_news: bool = True,
) -> list[ForecastOutput]:
    """Mixed-frequency DynamicFactorMQ nowcaster using exact QoQ Mariano-Murasawa link & fixed-parameter news."""
    hs = horizons or [0, 1, 2]
    max_origin_ts = pd.Timestamp(origin_date) if is_backtest else None
    endog_m, endog_q, latest_m_obs = _prepare_dfm_inputs(panel, max_month_ts=max_origin_ts)
    if endog_m.empty or endog_q.empty:
        return []

    last_m_period = endog_m.index[-1]
    max_target_dt = add_quarters(origin_date, max(hs))
    target_end_period = pd.Period(max_target_dt, freq="M")
    forecast_months = max(3, int((target_end_period - last_m_period).n) + 1)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            mod = DynamicFactorMQ(
                endog_m,
                endog_quarterly=endog_q,
                factors=2,
                factor_orders=1,
                idiosyncratic_ar1=True,
                standardize=True,
            )
            res = mod.fit(disp=False, maxiter=25)
            full_pred = res.get_prediction(
                end=last_m_period + forecast_months,
                information_set="smoothed",
            ).predicted_mean
            full_pred = full_pred[~full_pred.index.duplicated(keep="last")].sort_index()
            pred_1step = res.get_prediction(information_set="predicted").predicted_mean
            pred_1step = pred_1step[~pred_1step.index.duplicated(keep="last")].sort_index()
        except Exception:
            return []

    # True fixed-parameter Banbura-Modugno 1-month news revision (NO parameter re-estimation!):
    # Mask out the latest month's observations and run Kalman smoother via `res.apply(...)` with fixed theta.
    news_delta_gdp: float | None = None
    latest_releases_list: list[str] = []
    if compute_news and not is_backtest and len(endog_m) > 24:
        try:
            m_masked = endog_m.copy()
            latest_p = m_masked.index[-1]
            latest_str = str(latest_p)
            latest_releases_list = [k for k, v in latest_m_obs.items() if v == latest_str][:6]
            m_masked.loc[latest_p] = np.nan

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # Fixed-parameter state-space update: holds all estimated loadings/variances strictly constant
                res_prev_fixed = res.apply(
                    m_masked,
                    endog_quarterly=endog_q,
                    retain_standardization=True,
                )
                pred_prev = res_prev_fixed.get_prediction(
                    end=last_m_period + forecast_months,
                    information_set="smoothed",
                ).predicted_mean
                pred_prev = pred_prev[~pred_prev.index.duplicated(keep="last")].sort_index()

                q0_period_m = pd.Period(origin_date, freq="M")
                if (
                    "GDP_QOQ_LOG" in full_pred.columns
                    and "GDP_QOQ_LOG" in pred_prev.columns
                    and q0_period_m in full_pred.index
                    and q0_period_m in pred_prev.index
                ):
                    # News impact on YoY GDP equals the QoQ log-growth revision in the target quarter (~1:1 in pp)
                    raw_news = float(full_pred.loc[q0_period_m, "GDP_QOQ_LOG"]) - float(
                        pred_prev.loc[q0_period_m, "GDP_QOQ_LOG"]
                    )
                    if np.isfinite(raw_news) and abs(raw_news) < 5.0:
                        news_delta_gdp = round(raw_news, 3)
        except Exception:
            news_delta_gdp = None

    # Raw observed QoQ log-growth for exact 4-quarter YoY reconstruction
    obs_qoq_raw = panel.quarterly_core["GDP_QOQ_LOG"].dropna().sort_index()
    if max_origin_ts is not None:
        obs_qoq_raw = obs_qoq_raw[obs_qoq_raw.index <= max_origin_ts]

    outputs: list[ForecastOutput] = []
    target_specs = [
        ("GDP_QOQ_LOG", "GDP_REAL", "YOY_PCT", True),
        ("CPI_HEADLINE_YOY", "CPI_HEADLINE", "YOY_PCT", False),
        ("CPI_CORE_YOY", "CPI_CORE", "YOY_PCT", False),
    ]

    for col_name, ind_code, tfm, is_gdp_qoq in target_specs:
        if col_name not in full_pred.columns:
            continue

        pred_s = full_pred[col_name].dropna()
        pred_ts = pd.Series(pred_s.to_numpy(dtype=float), index=pred_s.index.to_timestamp(how="end"))
        p1_s = pred_1step[col_name].dropna() if col_name in pred_1step.columns else pred_s
        p1_ts = pd.Series(p1_s.to_numpy(dtype=float), index=p1_s.index.to_timestamp(how="end"))

        if is_gdp_qoq:
            pred_q_qoq = pred_ts.resample("QE").last()
            pred_q = _reconstruct_yoy_from_qoq_log(obs_qoq_raw, pred_q_qoq)
            pred_q_saar = pd.Series(
                np.asarray(qoq_log_to_saar(pred_q_qoq.to_numpy(dtype=float)), dtype=float),
                index=pred_q_qoq.index,
            )
            p1_q_qoq = p1_ts.resample("QE").last()
            # 1-step-ahead innovation SE directly on quarterly growth (which equals 1-quarter YoY error!)
            common = obs_qoq_raw.index.intersection(p1_q_qoq.index)
            hist_obs = panel.quarterly_core["GDP_YOY"].dropna()
            hist_obs_saar = (
                panel.quarterly_core["GDP_QOQ_SAAR"].dropna()
                if "GDP_QOQ_SAAR" in panel.quarterly_core.columns
                else pd.Series(dtype=float)
            )
            if len(common) >= 10:
                err = (obs_qoq_raw.loc[common] - p1_q_qoq.loc[common]).dropna()
                non_covid = err[(err.index < "2020-01-01") | (err.index > "2021-06-30")]
                err_use = non_covid if len(non_covid) >= 8 else err
                base_se = max(float(err_use.std(ddof=1)), 0.30)
            else:
                base_se = 0.65

            # Emit native QoQ SAAR nowcast & near-term path directly from Mariano-Murasawa QoQ log-growth!
            saar_med = float(hist_obs_saar.median()) if len(hist_obs_saar) >= 4 else 2.0
            saar_mad = (
                max(float((hist_obs_saar - saar_med).abs().median()) * 1.4826, 1.5)
                if len(hist_obs_saar) >= 4
                else 3.0
            )
            saar_cap = max(12.0 * saar_mad, 30.0)
            for h in hs:
                target_dt = add_quarters(origin_date, h)
                q_ts = pd.Timestamp(target_dt)
                if q_ts not in pred_q_saar.index or pd.isna(pred_q_saar.loc[q_ts]):
                    continue
                pt_s = float(pred_q_saar.loc[q_ts])
                if not np.isfinite(pt_s) or abs(pt_s - saar_med) > saar_cap:
                    continue
                se_s = round(base_se * 4.0 * np.sqrt(1.0 + 0.15 * max(h, 0)), 4)
                sq10, sq25, sq50, sq75, sq90 = quantiles_from_mean_se(pt_s, se_s)
                s_drivers: dict[str, object] = {
                    "monthly_indicators_used": len(endog_m.columns),
                    "factors": 2,
                    "gdp_link": "mariano_murasawa_qoq_saar_native",
                }
                if news_delta_gdp is not None:
                    s_drivers["news_1m_revision_pp"] = round(news_delta_gdp * 4.0, 3)
                    s_drivers["latest_month_releases"] = latest_releases_list
                    s_drivers["news_method"] = "fixed_parameter_kalman_apply"
                outputs.append(
                    ForecastOutput(
                        canonical_id=f"{panel.country_iso}.GDP_REAL_QOQ_SAAR",
                        country_iso=panel.country_iso,
                        indicator_code="GDP_REAL_QOQ_SAAR",
                        model_family="NOWCAST",
                        model_id="DFM_NOWCAST",
                        model_version="2.1",
                        origin_date=origin_date,
                        target_date=target_dt,
                        target_period_label=quarter_label(target_dt),
                        horizon_steps=h,
                        horizon_unit="Q",
                        horizon_bucket=horizon_bucket_for_quarter(h),
                        target_transform="QOQ_SAAR",
                        point_forecast=round(pt_s, 4),
                        q10=sq10,
                        q25=sq25,
                        q50=sq50,
                        q75=sq75,
                        q90=sq90,
                        std_error=se_s,
                        is_backtest=is_backtest,
                        drivers=s_drivers,
                    )
                )
        else:
            pred_q = pred_ts.resample("QE").mean()
            p1_q = p1_ts.resample("QE").mean()
            hist_obs = (
                panel.quarterly_core["CPI_YOY"].dropna()
                if col_name == "CPI_HEADLINE_YOY" and "CPI_YOY" in panel.quarterly_core.columns
                else (
                    panel.quarterly_core["CORE_CPI_YOY"].dropna()
                    if "CORE_CPI_YOY" in panel.quarterly_core.columns
                    else pd.Series(dtype=float)
                )
            )
            common = hist_obs.index.intersection(p1_q.index)
            if len(common) >= 10:
                err = (hist_obs.loc[common] - p1_q.loc[common]).dropna()
                non_covid = err[(err.index < "2020-01-01") | (err.index > "2021-06-30")]
                err_use = non_covid if len(non_covid) >= 8 else err
                base_se = max(float(err_use.std(ddof=1)), 0.25)
            else:
                base_se = 0.65

        cid = f"{panel.country_iso}.{ind_code}"
        hist_med = float(hist_obs.median()) if len(hist_obs) >= 4 else 2.0
        hist_mad = max(float((hist_obs - hist_med).abs().median()) * 1.4826, 1.0) if len(hist_obs) >= 4 else 2.0
        plausible_cap = max(12.0 * hist_mad, 20.0)

        for h in hs:
            target_dt = add_quarters(origin_date, h)
            q_ts = pd.Timestamp(target_dt)
            if q_ts not in pred_q.index or pd.isna(pred_q.loc[q_ts]):
                continue
            pt = float(pred_q.loc[q_ts])
            if not np.isfinite(pt) or abs(pt - hist_med) > plausible_cap:
                continue
            se_h = round(base_se * np.sqrt(1.0 + 0.5 * max(h, 0)), 4)
            q10, q25, q50, q75, q90 = quantiles_from_mean_se(pt, se_h)

            drivers: dict[str, object] = {
                "monthly_indicators_used": len(endog_m.columns),
                "factors": 2,
                "gdp_link": "mariano_murasawa_qoq_log" if is_gdp_qoq else "monthly_average",
            }
            if is_gdp_qoq and news_delta_gdp is not None:
                drivers["news_1m_revision_pp"] = news_delta_gdp
                drivers["latest_month_releases"] = latest_releases_list
                drivers["news_method"] = "fixed_parameter_kalman_apply"

            outputs.append(
                ForecastOutput(
                    canonical_id=cid,
                    country_iso=panel.country_iso,
                    indicator_code=ind_code,
                    model_family="NOWCAST",
                    model_id="DFM_NOWCAST",
                    model_version="2.0",
                    origin_date=origin_date,
                    target_date=target_dt,
                    target_period_label=quarter_label(target_dt),
                    horizon_steps=h,
                    horizon_unit="Q",
                    horizon_bucket=horizon_bucket_for_quarter(h),
                    target_transform=tfm,
                    point_forecast=round(pt, 4),
                    q10=q10,
                    q25=q25,
                    q50=q50,
                    q75=q75,
                    q90=q90,
                    std_error=se_h,
                    is_backtest=is_backtest,
                    drivers=drivers,
                )
            )

    return outputs
