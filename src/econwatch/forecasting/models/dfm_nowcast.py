"""Mixed-Frequency State-Space Dynamic Factor Nowcaster (DynamicFactorMQ + Banbura-Modugno News)."""

from __future__ import annotations

import warnings
from datetime import date

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ

from econwatch.forecasting.models.base import (
    ForecastOutput,
    horizon_bucket_for_quarter,
    quantiles_from_mean_se,
)
from econwatch.forecasting.panel import CountryForecastPanel, add_quarters, quarter_label


def _prepare_dfm_inputs(
    panel: CountryForecastPanel,
    *,
    max_month_ts: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Build standardized monthly + quarterly endog DataFrames for DynamicFactorMQ."""
    m_df = panel.monthly_indicators.copy().sort_index()
    if max_month_ts is not None:
        m_df = m_df[m_df.index <= max_month_ts]

    # Select high-signal monthly indicators covering activity, demand, labor, surveys, prices, and markets
    preferred_m = [
        "IND_PROD_YOY",
        "RETAIL_SALES_YOY",
        "CONSTRUCTION_OUTPUT_YOY",
        "HOUSING_STARTS_PERMITS_YOY",
        "EXPORTS_GOODS_YOY",
        "IMPORTS_GOODS_YOY",
        "UNEMPLOYMENT_RATE",
        "OECD_CLI",
        "BUSINESS_CONFIDENCE",
        "CONSUMER_CONFIDENCE",
        "CPI_HEADLINE_YOY",
        "CPI_CORE_YOY",
        "YIELD_10Y",
        "EQUITY_INDEX_YOY",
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

    # Exclude monthly series that are severely stale (>2 years behind end of panel) so EM doesn't hallucinate
    latest_m_all = m_df[sel_m].dropna(how="all").index.max()
    stale_m_cut = latest_m_all - pd.Timedelta(days=365 * 2)
    sel_m = [c for c in sel_m if m_df[c].dropna().index.max() >= stale_m_cut]
    if len(sel_m) < 4:
        return pd.DataFrame(), pd.DataFrame(), {}

    endog_m = m_df[sel_m].copy()
    # Mildly winsorize extreme COVID outlier monthly prints (>5 MAD) so EM factor loadings stay crisp
    for col in sel_m:
        s = endog_m[col]
        med = float(s.median())
        mad = float((s - med).abs().median()) * 1.4826
        if mad > 1e-6:
            endog_m[col] = s.clip(lower=med - 5.5 * mad, upper=med + 5.5 * mad)

    # Convert index to explicit Month PeriodIndex required cleanly by DynamicFactorMQ
    endog_m.index = endog_m.index.to_period("M")
    endog_m = endog_m[~endog_m.index.duplicated(keep="last")].sort_index()

    # Build quarterly target DataFrame (Real GDP YoY) aligned to PeriodIndex('Q')
    if "GDP_YOY" not in panel.quarterly_core.columns:
        return pd.DataFrame(), pd.DataFrame(), {}

    q_gdp = panel.quarterly_core["GDP_YOY"].dropna().sort_index()
    if max_month_ts is not None:
        q_gdp = q_gdp[q_gdp.index <= max_month_ts]
    if len(q_gdp) < 20:
        return pd.DataFrame(), pd.DataFrame(), {}

    endog_q = pd.DataFrame({"GDP_YOY": q_gdp})
    endog_q.index = endog_q.index.to_period("Q")
    endog_q = endog_q[~endog_q.index.duplicated(keep="last")].sort_index()

    # Track last observed month per monthly series for release news attribution
    latest_m_obs = {
        col: str(endog_m[col].dropna().index[-1]) for col in sel_m if endog_m[col].notna().any()
    }
    return endog_m, endog_q, latest_m_obs


def fit_dfm_nowcast(
    panel: CountryForecastPanel,
    *,
    origin_date: date,
    horizons: list[int] | None = None,
    is_backtest: bool = False,
    compute_news: bool = True,
) -> list[ForecastOutput]:
    """Run mixed-frequency DynamicFactorMQ Kalman smoother for GDP & CPI nowcasts with news attribution."""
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
            # AR(1) factor transition (factor_orders=1) matches NY Fed Nowcast spec and guarantees EM stability
            mod = DynamicFactorMQ(
                endog_m,
                endog_quarterly=endog_q,
                factors=2,
                factor_orders=1,
                idiosyncratic_ar1=True,
                standardize=True,
            )
            res = mod.fit(disp=False, maxiter=25)
            # Use unstandardized Kalman-smoothed predictions + multi-step forecast (fittedvalues are z-scored!)
            full_pred = res.get_prediction(
                end=last_m_period + forecast_months,
                information_set="smoothed",
            ).predicted_mean
            full_pred = full_pred[~full_pred.index.duplicated(keep="last")].sort_index()
            # One-step-ahead unstandardized innovations for realistic predictive standard error calibration
            pred_1step = res.get_prediction(information_set="predicted").predicted_mean
            pred_1step = pred_1step[~pred_1step.index.duplicated(keep="last")].sort_index()
        except Exception:
            return []

    # Optional Banbura-Modugno 1-month news attribution (compare full ragged edge vs 1-month prior info set)
    news_delta_gdp: float | None = None
    latest_releases_list: list[str] = []
    if compute_news and not is_backtest and len(endog_m) > 24:
        prev_cut = (endog_m.index[-1] - 1).to_timestamp(how="end")
        m_prev, q_prev, _ = _prepare_dfm_inputs(panel, max_month_ts=prev_cut)
        if not m_prev.empty and not q_prev.empty:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    mod_p = DynamicFactorMQ(
                        m_prev,
                        endog_quarterly=q_prev,
                        factors=2,
                        factor_orders=1,
                        idiosyncratic_ar1=True,
                        standardize=True,
                    )
                    res_p = mod_p.fit(disp=False, maxiter=20)
                    full_p = res_p.get_prediction(
                        end=m_prev.index[-1] + forecast_months + 2,
                        information_set="smoothed",
                    ).predicted_mean
                    full_p = full_p[~full_p.index.duplicated(keep="last")].sort_index()

                    q0_period_m = pd.Period(origin_date, freq="M")
                    if q0_period_m in full_pred.index and q0_period_m in full_p.index:
                        news_delta_gdp = round(
                            float(full_pred.loc[q0_period_m, "GDP_YOY"])
                            - float(full_p.loc[q0_period_m, "GDP_YOY"]),
                            3,
                        )
                    latest_str = str(endog_m.index[-1])
                    latest_releases_list = [k for k, v in latest_m_obs.items() if v == latest_str][:6]
                except Exception:
                    news_delta_gdp = None

    # Compute empirical in-sample residual SD on non-COVID quarters for uncertainty scaling
    outputs: list[ForecastOutput] = []

    target_specs = [
        ("GDP_YOY", "GDP_REAL", "YOY_PCT", True),
        ("CPI_HEADLINE_YOY", "CPI_HEADLINE", "YOY_PCT", False),
        ("CPI_CORE_YOY", "CPI_CORE", "YOY_PCT", False),
    ]

    for col_name, ind_code, tfm, is_quarterly_col in target_specs:
        if col_name not in full_pred.columns:
            continue

        # Aggregate monthly predictions to quarter-end (quarterly columns in DynamicFactorMQ reside at quarter-end months)
        pred_s = full_pred[col_name].dropna()
        pred_ts = pd.Series(pred_s.to_numpy(dtype=float), index=pred_s.index.to_timestamp(how="end"))
        pred_q = pred_ts.resample("QE").last() if is_quarterly_col else pred_ts.resample("QE").mean()

        # Estimate clean 1-step-ahead SE against observed quarterly history (using filtered predicted_mean, not smoothed!)
        p1_s = pred_1step[col_name].dropna() if col_name in pred_1step.columns else pred_s
        p1_ts = pd.Series(p1_s.to_numpy(dtype=float), index=p1_s.index.to_timestamp(how="end"))
        p1_q = p1_ts.resample("QE").last() if is_quarterly_col else p1_ts.resample("QE").mean()
        hist_obs = (
            panel.quarterly_core["GDP_YOY"].dropna()
            if col_name == "GDP_YOY"
            else (
                panel.quarterly_core["CPI_YOY"].dropna()
                if col_name == "CPI_HEADLINE_YOY" and "CPI_YOY" in panel.quarterly_core.columns
                else (
                    panel.quarterly_core["CORE_CPI_YOY"].dropna()
                    if "CORE_CPI_YOY" in panel.quarterly_core.columns
                    else pd.Series(dtype=float)
                )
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
            }
            if col_name == "GDP_YOY" and news_delta_gdp is not None:
                drivers["news_1m_revision_pp"] = news_delta_gdp
                drivers["latest_month_releases"] = latest_releases_list

            outputs.append(
                ForecastOutput(
                    canonical_id=cid,
                    country_iso=panel.country_iso,
                    indicator_code=ind_code,
                    model_family="NOWCAST",
                    model_id="DFM_NOWCAST",
                    model_version="1.0",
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
