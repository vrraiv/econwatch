"""Mixed-Frequency State-Space Dynamic Factor Nowcaster (DynamicFactorMQ + Fixed-Parameter News)."""

from __future__ import annotations

import warnings
from datetime import date, timedelta

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ

from econwatch.forecasting.models.base import (
    ForecastOutput,
    horizon_bucket_for_quarter,
    qoq_log_to_saar,
    quantiles_from_mean_se,
)
from econwatch.forecasting.panel import CountryForecastPanel, add_quarters, quarter_diff, quarter_label

_DFM_VAR_META: dict[str, tuple[str, int]] = {
    "GDP_QOQ_LOG": ("Quarterly Real GDP Release", 32),
    "IND_PROD_LOG_MOM": ("Industrial Production", 42),
    "RETAIL_SALES_LOG_MOM": ("Retail Sales", 35),
    "CONSTRUCTION_OUTPUT_LOG_MOM": ("Construction Output", 45),
    "HOUSING_STARTS_PERMITS_LOG_MOM": ("Housing Starts / Permits", 30),
    "EXPORTS_GOODS_LOG_MOM": ("Goods Exports", 45),
    "IMPORTS_GOODS_LOG_MOM": ("Goods Imports", 45),
    "CPI_HEADLINE_YOY": ("Headline CPI (YoY)", 22),
    "CPI_CORE_YOY": ("Core CPI (YoY)", 22),
    "UNEMPLOYMENT_RATE": ("Unemployment Rate", 25),
    "OECD_CLI": ("OECD Composite Leading Indicator", 32),
    "BUSINESS_CONFIDENCE": ("Business Confidence", 12),
    "CONSUMER_CONFIDENCE": ("Consumer Confidence", 12),
    "PMI_MFG_SURVEY": ("Manufacturing Survey / PMI Proxy", 10),
    "YIELD_10Y": ("10Y Sovereign Yield", 1),
    "EQUITY_INDEX_LOG_MOM": ("Equity Market Return", 1),
    "BRENT_OIL_LOG_MOM": ("Brent Crude Oil (MoM)", 1),
}


def _compute_window_news_attribution(
    res: object,
    endog_m: pd.DataFrame,
    endog_q: pd.DataFrame,
    full_pred: pd.DataFrame,
    q0_period_m: pd.Period,
    last_m_period: pd.Period,
    forecast_months: int,
    *,
    as_of_date: date,
    windows_days: tuple[int, ...] = (30, 45, 60, 90),
) -> dict[str, dict[str, object]]:
    """Single-pass fixed-parameter Banbura-Modugno Kalman news attribution via `res.news()`.

    Masks both monthly indicators and quarterly GDP releases estimated to have arrived after
    `as_of_date - w_days`, then invokes statsmodels' exact Banbura-Modugno gain decomposition:
      delta = sum_j b_j * (x_j - E[x_j | prev])
    Guarantees order-independent additive contributions in a single smoother pass per window.
    """
    if "GDP_QOQ_LOG" not in full_pred.columns or q0_period_m not in full_pred.index:
        return {}

    now_qoq = float(full_pred.loc[q0_period_m, "GDP_QOQ_LOG"])
    if not np.isfinite(now_qoq):
        return {}
    now_saar = float(qoq_log_to_saar(now_qoq))

    out: dict[str, dict[str, object]] = {}
    for w_days in windows_days:
        cutoff_dt = as_of_date - timedelta(days=w_days)
        m_base = endog_m.copy()
        q_base = endog_q.copy()
        new_cells_by_col: dict[str, list[pd.Period]] = {}

        for col in endog_m.columns:
            _, lag_d = _DFM_VAR_META.get(col, (col, 30))
            col_s = endog_m[col].dropna()
            masked_periods: list[pd.Period] = []
            for p_idx in col_s.index:
                est_rel = p_idx.to_timestamp(how="end").date() + timedelta(days=lag_d)
                if est_rel > cutoff_dt:
                    m_base.loc[p_idx, col] = np.nan
                    masked_periods.append(p_idx)
            if masked_periods:
                new_cells_by_col[col] = sorted(masked_periods)

        # Also mask quarterly GDP release(s) whose estimated release arrived inside the window
        if "GDP_QOQ_LOG" in q_base.columns:
            _, gdp_lag_d = _DFM_VAR_META["GDP_QOQ_LOG"]
            masked_q: list[pd.Period] = []
            for p_q in q_base["GDP_QOQ_LOG"].dropna().index:
                est_rel_q = p_q.to_timestamp(how="end").date() + timedelta(days=gdp_lag_d)
                if est_rel_q > cutoff_dt:
                    q_base.loc[p_q, "GDP_QOQ_LOG"] = np.nan
                    masked_q.append(p_q)
            if masked_q:
                new_cells_by_col["GDP_QOQ_LOG"] = sorted(masked_q)

        if not new_cells_by_col:
            continue

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r_prev = res.apply(m_base, endog_quarterly=q_base, retain_standardization=True)  # type: ignore[attr-defined]
                nw = res.news(  # type: ignore[attr-defined]
                    r_prev,
                    impact_date=q0_period_m,
                    impacted_variable="GDP_QOQ_LOG",
                    comparison_type="previous",
                    original_scale=True,
                )
        except Exception:
            continue

        impacts_tbl = nw.impacts
        details_tbl = nw.details_by_impact
        if impacts_tbl is None or impacts_tbl.empty or details_tbl is None or details_tbl.empty:
            continue

        try:
            row_imp = impacts_tbl.iloc[0]
            base_qoq = float(row_imp["estimate (prev)"])
            new_qoq = float(row_imp["estimate (new)"])
        except Exception:
            continue

        if not (np.isfinite(base_qoq) and np.isfinite(new_qoq)):
            continue
        base_saar = float(qoq_log_to_saar(base_qoq))
        new_saar = float(qoq_log_to_saar(new_qoq))
        total_qoq = new_qoq - base_qoq
        total_saar = new_saar - base_saar
        if not np.isfinite(total_qoq) or abs(total_qoq) > 5.0 or abs(total_saar) > 20.0:
            continue

        saar_scale = (total_saar / total_qoq) if abs(total_qoq) > 1e-6 else 4.0

        # Group exact Banbura-Modugno cell impacts by updated variable
        det_df = details_tbl.reset_index()
        driver_rows: list[dict[str, object]] = []
        for var_name, grp in det_df.groupby("updated variable"):
            col = str(var_name)
            imp_qoq = float(grp["impact"].sum())
            if not np.isfinite(imp_qoq):
                continue
            imp_saar = imp_qoq * saar_scale
            grp_sorted = grp.sort_values("update date")
            last_row = grp_sorted.iloc[-1]
            act_v = float(last_row["observed"]) if pd.notna(last_row["observed"]) else None
            exp_v = float(last_row["forecast (prev)"]) if pd.notna(last_row["forecast (prev)"]) else None
            surp_v = float(last_row["news"]) if pd.notna(last_row["news"]) else None
            label, _ = _DFM_VAR_META.get(col, (col, 30))
            driver_rows.append(
                {
                    "variable": col,
                    "label": label,
                    "nReleases": int(len(grp_sorted)),
                    "latestPeriod": str(last_row["update date"]),
                    "actual": round(act_v, 3) if act_v is not None and np.isfinite(act_v) else None,
                    "expected": round(exp_v, 3) if exp_v is not None and np.isfinite(exp_v) else None,
                    "surprise": round(surp_v, 3) if surp_v is not None and np.isfinite(surp_v) else None,
                    "impactYoyPp": round(imp_qoq, 3),
                    "impactSaarPp": round(imp_saar, 3),
                }
            )

        if not driver_rows:
            continue

        driver_rows.sort(key=lambda d: abs(float(d["impactSaarPp"])), reverse=True)
        out[f"{w_days}d"] = {
            "windowDays": w_days,
            "asOfDate": as_of_date.isoformat(),
            "cutoffDate": cutoff_dt.isoformat(),
            "attributionMethod": "banbura_modugno_res_news",
            "baselineSaar": round(base_saar, 3),
            "currentSaar": round(new_saar, 3),
            "totalRevisionSaarPp": round(float(total_saar), 3),
            "totalRevisionYoyPp": round(float(total_qoq), 3),
            "drivers": driver_rows,
        }

    return out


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
        "PMI_MFG_SURVEY",
        "YIELD_10Y",
        "EQUITY_INDEX_LOG_MOM",
        "BRENT_OIL_LOG_MOM",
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

    # Drop near-collinear duplicate indicators on monthly changes (|r| > 0.95)
    # so DynamicFactorMQ idiosyncratic variance never collapses and destabilizes Kalman smoothing.
    dedup_m: list[str] = []
    # Prioritize PMI_MFG_SURVEY ahead of BUSINESS_CONFIDENCE if both map to the same underlying survey
    ordered_candidates = (
        ["PMI_MFG_SURVEY"] + [c for c in sel_m if c != "PMI_MFG_SURVEY"]
        if "PMI_MFG_SURVEY" in sel_m
        else list(sel_m)
    )
    for c in ordered_candidates:
        s_c = m_df[c].dropna()
        is_dup = False
        for kept in dedup_m:
            pair_lvl = m_df[[c, kept]].dropna()
            pair_diff = m_df[[c, kept]].diff().dropna()
            r_lvl = float(pair_lvl[c].corr(pair_lvl[kept])) if len(pair_lvl) >= 24 else 0.0
            r_diff = float(pair_diff[c].corr(pair_diff[kept])) if len(pair_diff) >= 24 else 0.0
            if (np.isfinite(r_diff) and abs(r_diff) > 0.95) or (np.isfinite(r_lvl) and abs(r_lvl) > 0.985):
                is_dup = True
                break
        if not is_dup and len(s_c) >= 48:
            dedup_m.append(c)
    sel_m = [c for c in sel_m if c in dedup_m]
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
    # tent weights (1, 2, 3, 2, 1) are mathematically exact! Skip DFM for native-YoY GDP sources.
    if panel.gdp_is_native_yoy or "GDP_QOQ_LOG" not in panel.quarterly_core.columns:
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
    sum_4q = combined.rolling(4).sum().clip(-60.0, 120.0)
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
            pred_res = res.get_prediction(
                end=last_m_period + forecast_months,
                information_set="smoothed",
            )
            full_pred = pred_res.predicted_mean
            full_pred = full_pred[~full_pred.index.duplicated(keep="last")].sort_index()
            full_se = pred_res.se_mean
            if full_se is not None and not full_se.empty:
                full_se = full_se[~full_se.index.duplicated(keep="last")].sort_index()
            pred_1step = res.get_prediction(information_set="predicted").predicted_mean
            pred_1step = pred_1step[~pred_1step.index.duplicated(keep="last")].sort_index()
        except Exception:
            return []

    # Raw observed QoQ log-growth for exact 4-quarter YoY reconstruction & first-unpublished anchor
    obs_qoq_raw = panel.quarterly_core["GDP_QOQ_LOG"].dropna().sort_index()
    if max_origin_ts is not None:
        obs_qoq_raw = obs_qoq_raw[obs_qoq_raw.index <= max_origin_ts]
    last_gdp_dt = obs_qoq_raw.index[-1].date() if not obs_qoq_raw.empty else add_quarters(origin_date, -1)
    cand_target_dts = [add_quarters(origin_date, h) for h in sorted(hs)]
    anchor_dt = next((dt for dt in cand_target_dts if dt > last_gdp_dt), origin_date)
    anchor_period_m = pd.Period(anchor_dt, freq="M")
    anchor_period_label = quarter_label(anchor_dt)

    # True fixed-parameter Banbura-Modugno 1-month news revision AND N-day per-variable driver attribution!
    news_delta_gdp: float | None = None
    latest_releases_list: list[str] = []
    window_attribution: dict[str, dict[str, object]] = {}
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

                if (
                    "GDP_QOQ_LOG" in full_pred.columns
                    and "GDP_QOQ_LOG" in pred_prev.columns
                    and anchor_period_m in full_pred.index
                    and anchor_period_m in pred_prev.index
                ):
                    # News impact on YoY GDP equals the QoQ log-growth revision in the target quarter (~1:1 in pp)
                    raw_news = float(full_pred.loc[anchor_period_m, "GDP_QOQ_LOG"]) - float(
                        pred_prev.loc[anchor_period_m, "GDP_QOQ_LOG"]
                    )
                    if np.isfinite(raw_news) and abs(raw_news) < 5.0:
                        news_delta_gdp = round(raw_news, 3)

            window_attribution = _compute_window_news_attribution(
                res,
                endog_m,
                endog_q,
                full_pred,
                anchor_period_m,
                last_m_period,
                forecast_months,
                as_of_date=panel.as_of_date,
                windows_days=(30, 45, 60, 90),
            )
        except Exception:
            news_delta_gdp = None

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
            # Empirical 1-step-ahead SE scaled by smoothed-state SE ratio so parameter/misspecification
            # uncertainty is preserved while backcasts narrow proportionally to monthly information gained.
            ref_se_sm: float | None = None
            if full_se is not None and "GDP_QOQ_LOG" in full_se.columns:
                ref_p_m = pd.Period(origin_date, freq="M")
                if ref_p_m in full_se.index:
                    rv = float(full_se.loc[ref_p_m, "GDP_QOQ_LOG"])
                    if np.isfinite(rv) and rv > 1e-4:
                        ref_se_sm = rv

            for h in hs:
                target_dt = add_quarters(origin_date, h)
                g_step = quarter_diff(target_dt, last_gdp_dt)
                if g_step <= 0:
                    continue
                q_ts = pd.Timestamp(target_dt)
                if q_ts not in pred_q_saar.index or pd.isna(pred_q_saar.loc[q_ts]):
                    continue
                pt_s = float(pred_q_saar.loc[q_ts])
                if not np.isfinite(pt_s) or abs(pt_s - saar_med) > saar_cap:
                    continue
                se_ratio = 1.0
                tgt_p_m = pd.Period(target_dt, freq="M")
                if (
                    ref_se_sm is not None
                    and full_se is not None
                    and "GDP_QOQ_LOG" in full_se.columns
                    and tgt_p_m in full_se.index
                ):
                    v_se = float(full_se.loc[tgt_p_m, "GDP_QOQ_LOG"])
                    if np.isfinite(v_se) and v_se > 1e-4:
                        se_ratio = float(np.clip(v_se / ref_se_sm, 0.65, 2.0))
                se_s = round(
                    max(base_se * 4.0 * se_ratio * np.sqrt(1.0 + 0.15 * max(g_step - 1, 0)), 1.0),
                    4,
                )
                sq10, sq25, sq50, sq75, sq90 = quantiles_from_mean_se(pt_s, se_s)
                s_drivers: dict[str, object] = {
                    "monthly_indicators_used": len(endog_m.columns),
                    "factors": 2,
                    "gdp_link": "mariano_murasawa_qoq_saar_native",
                }
                if target_dt == anchor_dt and news_delta_gdp is not None:
                    s_drivers["news_1m_revision_pp"] = round(news_delta_gdp * 4.0, 3)
                    s_drivers["latest_month_releases"] = latest_releases_list
                    s_drivers["news_method"] = "fixed_parameter_kalman_apply"
                    s_drivers["news_target_period"] = anchor_period_label
                if target_dt == anchor_dt and window_attribution:
                    s_drivers["window_attribution"] = window_attribution
                    s_drivers["news_target_period"] = anchor_period_label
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
                        lead_steps=g_step,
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

        last_hist_dt = (
            last_gdp_dt
            if is_gdp_qoq
            else (hist_obs.index[-1].date() if not hist_obs.empty else add_quarters(origin_date, -1))
        )
        for h in hs:
            target_dt = add_quarters(origin_date, h)
            g_step = quarter_diff(target_dt, last_hist_dt)
            if g_step <= 0:
                continue
            q_ts = pd.Timestamp(target_dt)
            if q_ts not in pred_q.index or pd.isna(pred_q.loc[q_ts]):
                continue
            pt = float(pred_q.loc[q_ts])
            if not np.isfinite(pt) or abs(pt - hist_med) > plausible_cap:
                continue
            se_ratio_yoy = 1.0
            if is_gdp_qoq and full_se is not None and "GDP_QOQ_LOG" in full_se.columns:
                ref_p_y = pd.Period(origin_date, freq="M")
                tgt_p_m = pd.Period(target_dt, freq="M")
                if ref_p_y in full_se.index and tgt_p_m in full_se.index:
                    rv_y = float(full_se.loc[ref_p_y, "GDP_QOQ_LOG"])
                    tv_y = float(full_se.loc[tgt_p_m, "GDP_QOQ_LOG"])
                    if np.isfinite(rv_y) and np.isfinite(tv_y) and rv_y > 1e-4 and tv_y > 1e-4:
                        se_ratio_yoy = float(np.clip(tv_y / rv_y, 0.65, 2.0))
            se_h = round(
                max(base_se * se_ratio_yoy * np.sqrt(1.0 + 0.5 * max(g_step - 1, 0)), 0.25),
                4,
            )
            q10, q25, q50, q75, q90 = quantiles_from_mean_se(pt, se_h)

            drivers: dict[str, object] = {
                "monthly_indicators_used": len(endog_m.columns),
                "factors": 2,
                "gdp_link": "mariano_murasawa_qoq_log" if is_gdp_qoq else "monthly_average",
            }
            if is_gdp_qoq and target_dt == anchor_dt and news_delta_gdp is not None:
                drivers["news_1m_revision_pp"] = news_delta_gdp
                drivers["latest_month_releases"] = latest_releases_list
                drivers["news_method"] = "fixed_parameter_kalman_apply"
                drivers["news_target_period"] = anchor_period_label
            if is_gdp_qoq and target_dt == anchor_dt and window_attribution:
                drivers["window_attribution"] = window_attribution
                drivers["news_target_period"] = anchor_period_label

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
                    lead_steps=g_step,
                )
            )

    return outputs
