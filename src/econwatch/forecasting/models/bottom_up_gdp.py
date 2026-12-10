"""GDPNow-style Bottom-Up Real GDP Expenditure Bridge Model (BOTTOM_UP_GDP)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from econwatch.forecasting.models.base import (
    ForecastOutput,
    covid_scale_vector,
    horizon_bucket_for_quarter,
    quantiles_from_mean_se,
)
from econwatch.forecasting.panel import CountryForecastPanel, add_quarters, quarter_diff, quarter_label

# Economic monthly feeder mapping per Real GDP expenditure component
_COMPONENT_FEEDERS: dict[str, list[str]] = {
    "GDP_CONSUMPTION_REAL": [
        "RETAIL_SALES_YOY",
        "CONSUMER_CONFIDENCE",
        "UNEMPLOYMENT_RATE",
        "WAGES_HOURLY_YOY",
        "EMPLOYMENT_PAYROLLS_YOY",
    ],
    "GDP_INV_RESIDENTIAL_REAL": [
        "HOUSING_STARTS_PERMITS_YOY",
        "CONSTRUCTION_OUTPUT_YOY",
        "YIELD_10Y",
        "POLICY_RATE",
    ],
    "GDP_INV_NONRES_REAL": [
        "IND_PROD_YOY",
        "BUSINESS_CONFIDENCE",
        "OECD_CLI",
        "EQUITY_INDEX_YOY",
        "YIELD_10Y",
    ],
    "GDP_GFCF_REAL": [
        "IND_PROD_YOY",
        "CONSTRUCTION_OUTPUT_YOY",
        "HOUSING_STARTS_PERMITS_YOY",
        "BUSINESS_CONFIDENCE",
        "YIELD_10Y",
    ],
    "GDP_EXPORTS_REAL": [
        "EXPORTS_GOODS_YOY",
        "FX_SPOT_USD_YOY",
        "OECD_CLI",
        "IND_PROD_YOY",
    ],
    "GDP_IMPORTS_REAL": [
        "IMPORTS_GOODS_YOY",
        "RETAIL_SALES_YOY",
        "IND_PROD_YOY",
    ],
    "GDP_GOVT_REAL": [
        "UNEMPLOYMENT_RATE",
        "CPI_HEADLINE_YOY",
    ],
    "GDP_INVENTORIES_REAL": [
        "IND_PROD_YOY",
        "RETAIL_SALES_YOY",
        "BUSINESS_CONFIDENCE",
    ],
}

_PRETTY_COMP: dict[str, str] = {
    "GDP_CONSUMPTION_REAL": "Consumption",
    "GDP_INV_RESIDENTIAL_REAL": "Residential Inv.",
    "GDP_INV_NONRES_REAL": "Non-Res. Inv.",
    "GDP_GFCF_REAL": "Total GFCF",
    "GDP_GOVT_REAL": "Government",
    "GDP_EXPORTS_REAL": "Exports",
    "GDP_IMPORTS_REAL": "Imports",
    "GDP_INVENTORIES_REAL": "Inventories",
}


def _complete_monthly_to_quarterly(
    monthly_df: pd.DataFrame,
    target_end_quarter: date,
) -> pd.DataFrame:
    """Complete ragged-edge missing months through `target_end_quarter` using regularized AR(2), then average to QE."""
    if monthly_df.empty:
        return pd.DataFrame()

    target_end_ts = pd.Timestamp(target_end_quarter)
    completed: dict[str, pd.Series] = {}

    for col in monthly_df.columns:
        s = monthly_df[col].dropna().sort_index()
        if len(s) < 24:
            continue

        last_ts = s.index[-1]
        months_needed = max(
            0, (target_end_ts.year - last_ts.year) * 12 + (target_end_ts.month - last_ts.month)
        )
        if months_needed == 0:
            completed[col] = s
            continue

        # Fit robust demeaned AR(2) on non-COVID monthly history so level series (e.g. OECD_CLI ~ 100)
        # preserve their exact equilibrium mean and never collapse when companion roots are damped!
        vals = s.to_numpy(dtype=float)
        w_all = 1.0 / covid_scale_vector(s.index, covid_scale=4.0)
        mu = float(np.average(vals, weights=w_all))
        z = vals - mu
        y = z[2:]
        X = np.column_stack([z[1:-1], z[:-2]])
        w = w_all[2:]
        Xw = X * w[:, None]
        Yw = y * w
        beta = np.linalg.solve(Xw.T @ Xw + np.diag([0.2, 0.8]), Xw.T @ Yw)

        # Ensure stationarity via exact AR(2) companion eigenvalues (not |b1| + |b2|!)
        comp = np.array([[beta[0], beta[1]], [1.0, 0.0]], dtype=float)
        max_eig = float(np.max(np.abs(np.linalg.eigvals(comp))))
        if max_eig >= 0.96:
            shrink = 0.94 / max_eig
            beta[0] *= shrink
            beta[1] *= shrink**2

        hist_z = [float(z[-2]), float(z[-1])]
        ext_dates: list[pd.Timestamp] = []
        ext_vals: list[float] = []
        cur_ts = last_ts
        for _ in range(min(months_needed, 12)):
            cur_ts = cur_ts + pd.offsets.MonthEnd(1)
            nxt_z = float(beta[0] * hist_z[-1] + beta[1] * hist_z[-2])
            hist_z.append(nxt_z)
            ext_dates.append(cur_ts)
            ext_vals.append(mu + nxt_z)

        s_ext = pd.concat([s, pd.Series(ext_vals, index=pd.DatetimeIndex(ext_dates))])
        completed[col] = s_ext

    if not completed:
        return pd.DataFrame()
    return pd.DataFrame(completed).sort_index().resample("QE").mean()


def fit_bottom_up_gdp_forecast(
    panel: CountryForecastPanel,
    *,
    origin_date: date,
    horizons: list[int] | None = None,
    is_backtest: bool = False,
) -> list[ForecastOutput]:
    """Forecast Real GDP YoY via share-weighted Bottom-Up Expenditure Component Bridge equations."""
    hs = horizons or [0, 1, 2]
    q_core = panel.quarterly_core
    comp_yoy = panel.gdp_components_yoy
    comp_lvl = panel.gdp_components_level

    if "GDP_YOY" not in q_core.columns or comp_yoy.empty or len(q_core["GDP_YOY"].dropna()) < 24:
        return []

    max_target_dt = add_quarters(origin_date, max(hs))
    q_feeders = _complete_monthly_to_quarterly(panel.monthly_indicators, max_target_dt)
    if q_feeders.empty:
        return []

    # Decide investment split: prefer separated Residential + Non-Residential if both available
    use_split_inv = (
        "GDP_INV_RESIDENTIAL_REAL" in comp_yoy.columns
        and "GDP_INV_NONRES_REAL" in comp_yoy.columns
        and comp_yoy["GDP_INV_RESIDENTIAL_REAL"].dropna().shape[0] >= 20
        and comp_yoy["GDP_INV_NONRES_REAL"].dropna().shape[0] >= 20
    )
    active_components = [
        "GDP_CONSUMPTION_REAL",
        *(["GDP_INV_RESIDENTIAL_REAL", "GDP_INV_NONRES_REAL"] if use_split_inv else ["GDP_GFCF_REAL"]),
        "GDP_GOVT_REAL",
        "GDP_EXPORTS_REAL",
        "GDP_IMPORTS_REAL",
        "GDP_INVENTORIES_REAL",
    ]
    active_components = [
        c
        for c in active_components
        if c in comp_yoy.columns
        and comp_yoy[c].dropna().shape[0] >= 20
        and not (c == "GDP_INVENTORIES_REAL" and float(comp_yoy[c].abs().quantile(0.90)) > 15.0)
    ]
    if len(active_components) < 4:
        return []

    # Estimate empirical expenditure shares w_k (Imports negative; Inventories already % of lagged GDP -> weight 1.0)
    gdp_lvl = q_core["GDP_LEVEL"].dropna() if "GDP_LEVEL" in q_core.columns else pd.Series(dtype=float)
    shares: dict[str, float] = {}
    for c in active_components:
        if c == "GDP_INVENTORIES_REAL":
            shares[c] = 1.0
            continue
        if not gdp_lvl.empty and c in comp_lvl.columns:
            ratio = (comp_lvl[c] / gdp_lvl).dropna().tail(12)
            # Check unit consistency (GDP_LEVEL may be index for OECD while components are LCU_BN!)
            med_r = float(ratio.median()) if not ratio.empty else np.nan
            if np.isfinite(med_r) and 0.02 <= med_r <= 1.15:
                shares[c] = -med_r if c == "GDP_IMPORTS_REAL" else med_r

    # If GDP_LEVEL is an index (e.g. OECD B1GQ index=100 while components are LCU Bn), recover exact shares from C + GFCF + G + X - M!
    if len(shares) < len(active_components):
        sum_comps = [c for c in active_components if c != "GDP_INVENTORIES_REAL" and c in comp_lvl.columns]
        if sum_comps:
            lvl_df = comp_lvl[sum_comps].dropna().tail(12)
            if not lvl_df.empty:
                implied_gdp = pd.Series(0.0, index=lvl_df.index)
                for c in sum_comps:
                    sign = -1.0 if c == "GDP_IMPORTS_REAL" else 1.0
                    implied_gdp = implied_gdp + sign * lvl_df[c]
                for c in sum_comps:
                    r = float((lvl_df[c] / implied_gdp).median())
                    if np.isfinite(r) and 0.01 <= abs(r) <= 1.25:
                        shares[c] = -abs(r) if c == "GDP_IMPORTS_REAL" else abs(r)

    # Fit bridge model for each expenditure component
    comp_models: dict[str, tuple[StandardScaler, RidgeCV, list[str], pd.Series]] = {}
    comp_in_sample: dict[str, pd.Series] = {}
    alphas = np.logspace(-0.5, 3.0, 15)

    for comp in active_components:
        y_comp = comp_yoy[comp].dropna().sort_index()
        feeder_cols = [f for f in _COMPONENT_FEEDERS.get(comp, []) if f in q_feeders.columns]
        if not feeder_cols:
            feeder_cols = [f for f in ("IND_PROD_YOY", "RETAIL_SALES_YOY", "OECD_CLI") if f in q_feeders.columns]

        df_feat = q_feeders[feeder_cols].copy() if feeder_cols else pd.DataFrame(index=y_comp.index)
        df_feat["SELF_L1"] = y_comp.shift(1)
        df_feat["SELF_L2"] = y_comp.shift(2)

        train = pd.concat([y_comp.rename("target"), df_feat], axis=1).dropna()
        if len(train) < 18:
            continue

        fcols = [c for c in df_feat.columns if c in train.columns]
        X_tr = train[fcols].to_numpy(dtype=float)
        y_tr = train["target"].to_numpy(dtype=float)
        w_tr = 1.0 / (covid_scale_vector(train.index, covid_scale=4.5) ** 2)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        model = RidgeCV(alphas=alphas)
        model.fit(X_tr_s, y_tr, sample_weight=w_tr)
        comp_in_sample[comp] = pd.Series(model.predict(X_tr_s), index=train.index)
        comp_models[comp] = (scaler, model, fcols, y_comp)

    # Calibrate chain-linking accounting residual mean & error variance against realized GDP_YOY
    gdp_yoy = q_core["GDP_YOY"].dropna().sort_index()
    valid_share_comps = [c for c in active_components if c in shares and c in comp_in_sample]
    if len(valid_share_comps) < 3:
        return []

    hist_df = pd.DataFrame({c: comp_in_sample[c] for c in valid_share_comps}).dropna()
    common_idx = gdp_yoy.index.intersection(hist_df.index)
    if len(common_idx) < 12:
        return []

    recon_hist = sum(shares[c] * hist_df.loc[common_idx, c] for c in valid_share_comps)
    resid = (gdp_yoy.loc[common_idx] - recon_hist).dropna()
    clean_mask = covid_scale_vector(resid.index, covid_scale=4.0) <= 1.01
    clean_resid = resid[clean_mask] if clean_mask.sum() >= 10 else resid
    # Use trailing half-sample OOS-like variance floor so accounting SE is never understated by in-sample fit
    tail_resid = clean_resid.tail(max(12, len(clean_resid) // 2))
    bias_adj = float(np.clip(tail_resid.mean(), -0.5, 0.5))
    base_se = max(float(tail_resid.std(ddof=1)) * 1.15, 0.40)

    # Step all components synchronously quarter-by-quarter so published headline GDP (e.g. flash release
    # before expenditure breakdown) reconciles unobserved component backcasts before stepping to Q0.
    comp_forecasts: dict[tuple[str, date], float] = {}
    comp_hist: dict[str, dict[date, float]] = {
        c: {ts.date(): float(v) for ts, v in comp_models[c][3].items()} for c in valid_share_comps
    }
    earliest_next = min(add_quarters(comp_models[c][3].index[-1].date(), 1) for c in valid_share_comps)
    step_dt = earliest_next
    for _ in range(16):
        if step_dt > max_target_dt:
            break
        ts = pd.Timestamp(step_dt)
        unobs_comps: list[str] = []
        step_vals: dict[str, float] = {}
        for comp in valid_share_comps:
            if step_dt in comp_hist[comp]:
                step_vals[comp] = comp_hist[comp][step_dt]
                continue
            scaler, model, fcols, _ = comp_models[comp]
            prev1 = comp_hist[comp].get(add_quarters(step_dt, -1))
            prev2 = comp_hist[comp].get(add_quarters(step_dt, -2))
            if prev1 is None or prev2 is None:
                continue
            row_vals: list[float] = []
            for fc in fcols:
                if fc == "SELF_L1":
                    row_vals.append(prev1)
                elif fc == "SELF_L2":
                    row_vals.append(prev2)
                else:
                    if ts in q_feeders.index and pd.notna(q_feeders.loc[ts, fc]):
                        row_vals.append(float(q_feeders.loc[ts, fc]))
                    else:
                        row_vals.append(float(q_feeders[fc].dropna().iloc[-1]))
            x_s = scaler.transform(np.array([row_vals], dtype=float))
            pred_c = float(model.predict(x_s)[0])
            if comp == "GDP_INVENTORIES_REAL":
                pred_c = float(np.clip(pred_c, -2.5, 2.5))
            step_vals[comp] = pred_c
            unobs_comps.append(comp)

        # If headline GDP is already published for step_dt while components lag, reconcile unobserved
        # components via minimum-norm share-weighted projection so subsequent SELF_L1 lags stay anchored.
        if (
            unobs_comps
            and len(step_vals) == len(valid_share_comps)
            and ts in gdp_yoy.index
            and pd.notna(gdp_yoy.loc[ts])
        ):
            implied = bias_adj + sum(shares[c] * step_vals[c] for c in valid_share_comps)
            gap = float(gdp_yoy.loc[ts]) - implied
            denom_w = sum(shares[c] ** 2 for c in unobs_comps)
            if denom_w > 1e-6 and np.isfinite(gap):
                for c in unobs_comps:
                    adj_c = float(np.clip(gap * shares[c] / denom_w, -2.5, 2.5))
                    step_vals[c] += adj_c

        for c in unobs_comps:
            comp_hist[c][step_dt] = step_vals[c]
            comp_forecasts[(c, step_dt)] = step_vals[c]
        step_dt = add_quarters(step_dt, 1)

    last_gdp_yoy_dt = gdp_yoy.index[-1].date()
    outputs: list[ForecastOutput] = []
    cid = f"{panel.country_iso}.GDP_REAL"
    for h in hs:
        target_dt = add_quarters(origin_date, h)
        g_step = quarter_diff(target_dt, last_gdp_yoy_dt)
        if g_step <= 0:
            continue
        contribs: dict[str, float] = {}
        total_gdp = bias_adj
        missing_any = False

        for c in valid_share_comps:
            val_c = comp_forecasts.get((c, target_dt))
            if val_c is None:
                # Target quarter already published for this component? Use observed!
                ts = pd.Timestamp(target_dt)
                if ts in comp_yoy.index and pd.notna(comp_yoy.loc[ts, c]):
                    val_c = float(comp_yoy.loc[ts, c])
                else:
                    # Never silently drop a major expenditure component from the GDP identity!
                    missing_any = True
                    break
            contrib_pp = shares[c] * val_c
            contribs[_PRETTY_COMP.get(c, c)] = round(float(contrib_pp), 3)
            total_gdp += contrib_pp

        if missing_any or not contribs:
            continue

        se_h = round(base_se * np.sqrt(1.0 + 0.45 * max(g_step - 1, 0)), 4)
        q10, q25, q50, q75, q90 = quantiles_from_mean_se(total_gdp, se_h)
        outputs.append(
            ForecastOutput(
                canonical_id=cid,
                country_iso=panel.country_iso,
                indicator_code="GDP_REAL",
                model_family="NOWCAST",
                model_id="BOTTOM_UP_GDP",
                model_version="1.0",
                origin_date=origin_date,
                target_date=target_dt,
                target_period_label=quarter_label(target_dt),
                horizon_steps=h,
                horizon_unit="Q",
                horizon_bucket=horizon_bucket_for_quarter(h),
                target_transform="YOY_PCT",
                point_forecast=round(total_gdp, 4),
                q10=q10,
                q25=q25,
                q50=q50,
                q75=q75,
                q90=q90,
                std_error=se_h,
                is_backtest=is_backtest,
                drivers={"component_contributions_pp": contribs, "accounting_bias_adj": round(bias_adj, 3)},
                lead_steps=g_step,
            )
        )

    # --- Parallel Native QoQ SAAR Expenditure Bridge (C + I + G + X - M + Inv in SAAR pp) ---
    gdp_saar = q_core["GDP_QOQ_SAAR"].dropna() if "GDP_QOQ_SAAR" in q_core.columns else pd.Series(dtype=float)
    if len(gdp_saar) >= 20 and not comp_lvl.empty:
        _SAAR_FEEDERS: dict[str, list[str]] = {
            "GDP_CONSUMPTION_REAL": ["RETAIL_SALES_LOG_MOM", "CONSUMER_CONFIDENCE", "UNEMPLOYMENT_RATE"],
            "GDP_INV_RESIDENTIAL_REAL": ["HOUSING_STARTS_PERMITS_LOG_MOM", "CONSTRUCTION_OUTPUT_LOG_MOM", "YIELD_10Y"],
            "GDP_INV_NONRES_REAL": ["IND_PROD_LOG_MOM", "BUSINESS_CONFIDENCE", "OECD_CLI", "EQUITY_INDEX_LOG_MOM"],
            "GDP_GFCF_REAL": ["IND_PROD_LOG_MOM", "CONSTRUCTION_OUTPUT_LOG_MOM", "BUSINESS_CONFIDENCE"],
            "GDP_EXPORTS_REAL": ["EXPORTS_GOODS_LOG_MOM", "OECD_CLI", "IND_PROD_LOG_MOM"],
            "GDP_IMPORTS_REAL": ["IMPORTS_GOODS_LOG_MOM", "RETAIL_SALES_LOG_MOM", "IND_PROD_LOG_MOM"],
            "GDP_GOVT_REAL": ["UNEMPLOYMENT_RATE"],
            "GDP_INVENTORIES_REAL": ["IND_PROD_LOG_MOM", "RETAIL_SALES_LOG_MOM", "BUSINESS_CONFIDENCE"],
        }
        comp_saar_map: dict[str, pd.Series] = {}
        for comp in valid_share_comps:
            if comp not in comp_lvl.columns:
                continue
            s_lvl = comp_lvl[comp].dropna().sort_index()
            if len(s_lvl) < 20:
                continue
            if comp == "GDP_INVENTORIES_REAL":
                # Inventory change contribution in annualized % of prior-quarter GDP
                if not gdp_lvl.empty:
                    inv_c = (400.0 * s_lvl.diff() / gdp_lvl.reindex(s_lvl.index).shift(1)).dropna()
                    comp_saar_map[comp] = inv_c.clip(-8.0, 8.0)
            else:
                ratio_q = (s_lvl / s_lvl.shift(1)).dropna()
                ratio_q = ratio_q[ratio_q > 0]
                saar_c = ((np.power(ratio_q, 4.0) - 1.0) * 100.0).clip(-60.0, 60.0)
                comp_saar_map[comp] = saar_c

        saar_fcsts: dict[tuple[str, date], float] = {}
        saar_in_sample: dict[str, pd.Series] = {}
        for comp, y_comp_s in comp_saar_map.items():
            f_cands = [f for f in _SAAR_FEEDERS.get(comp, []) if f in q_feeders.columns]
            if not f_cands:
                f_cands = [f for f in ("IND_PROD_LOG_MOM", "RETAIL_SALES_LOG_MOM", "OECD_CLI") if f in q_feeders.columns]
            df_f = q_feeders[f_cands].copy() if f_cands else pd.DataFrame(index=y_comp_s.index)
            df_f["SELF_L1"] = y_comp_s.shift(1)
            df_f["SELF_L2"] = y_comp_s.shift(2)
            tr_s = pd.concat([y_comp_s.rename("target"), df_f], axis=1).dropna()
            if len(tr_s) < 18:
                continue
            fc_cols = [c for c in df_f.columns if c in tr_s.columns]
            X_tr_q = tr_s[fc_cols].to_numpy(dtype=float)
            y_tr_q = tr_s["target"].to_numpy(dtype=float)
            w_tr_q = 1.0 / (covid_scale_vector(tr_s.index, covid_scale=4.5) ** 2)
            sc_q = StandardScaler()
            X_tr_qs = sc_q.fit_transform(X_tr_q)
            mod_q = RidgeCV(alphas=alphas)
            mod_q.fit(X_tr_qs, y_tr_q, sample_weight=w_tr_q)
            saar_in_sample[comp] = pd.Series(mod_q.predict(X_tr_qs), index=tr_s.index)

            last_dt_q = y_comp_s.index[-1].date()
            h_vals = list(y_comp_s.tail(2).to_numpy(dtype=float))
            st_dt = last_dt_q
            for _ in range(12):
                st_dt = add_quarters(st_dt, 1)
                if st_dt > max_target_dt:
                    break
                ts_q = pd.Timestamp(st_dt)
                r_vals: list[float] = []
                for fc in fc_cols:
                    if fc == "SELF_L1":
                        r_vals.append(h_vals[-1])
                    elif fc == "SELF_L2":
                        r_vals.append(h_vals[-2])
                    else:
                        if ts_q in q_feeders.index and pd.notna(q_feeders.loc[ts_q, fc]):
                            r_vals.append(float(q_feeders.loc[ts_q, fc]))
                        else:
                            r_vals.append(float(q_feeders[fc].dropna().iloc[-1]))
                pred_q = float(mod_q.predict(sc_q.transform(np.array([r_vals], dtype=float)))[0])
                if comp == "GDP_INVENTORIES_REAL":
                    pred_q = float(np.clip(pred_q, -5.0, 5.0))
                else:
                    pred_q = float(np.clip(pred_q, -25.0, 25.0))
                h_vals.append(pred_q)
                saar_fcsts[(comp, st_dt)] = pred_q

        valid_saar_comps = [c for c in valid_share_comps if c in saar_in_sample]
        if len(valid_saar_comps) >= 3:
            hdf_s = pd.DataFrame({c: saar_in_sample[c] for c in valid_saar_comps}).dropna()
            cidx_s = gdp_saar.index.intersection(hdf_s.index)
            if len(cidx_s) >= 12:
                recon_s = sum(shares[c] * hdf_s.loc[cidx_s, c] for c in valid_saar_comps)
                res_s = (gdp_saar.loc[cidx_s] - recon_s).dropna()
                cm_s = covid_scale_vector(res_s.index, covid_scale=4.0) <= 1.01
                cr_s = res_s[cm_s] if cm_s.sum() >= 10 else res_s
                tr_tail = cr_s.tail(max(12, len(cr_s) // 2))
                bias_s = float(np.clip(tr_tail.mean(), -1.5, 1.5))
                base_se_s = max(float(tr_tail.std(ddof=1)) * 1.15, 1.2)
                last_gdp_saar_dt = gdp_saar.index[-1].date()
                for h in hs:
                    target_dt = add_quarters(origin_date, h)
                    g_step_s = quarter_diff(target_dt, last_gdp_saar_dt)
                    if g_step_s <= 0:
                        continue
                    contribs_s: dict[str, float] = {}
                    tot_s = bias_s
                    miss_s = False
                    for c in valid_saar_comps:
                        vc = saar_fcsts.get((c, target_dt))
                        if vc is None:
                            ts_t = pd.Timestamp(target_dt)
                            if c in comp_saar_map and ts_t in comp_saar_map[c].index and pd.notna(comp_saar_map[c].loc[ts_t]):
                                vc = float(comp_saar_map[c].loc[ts_t])
                            else:
                                miss_s = True
                                break
                        cpp = shares[c] * vc
                        contribs_s[_PRETTY_COMP.get(c, c)] = round(float(cpp), 3)
                        tot_s += cpp
                    if miss_s or not contribs_s:
                        continue
                    se_sh = round(base_se_s * np.sqrt(1.0 + 0.2 * max(g_step_s - 1, 0)), 4)
                    sq10, sq25, sq50, sq75, sq90 = quantiles_from_mean_se(tot_s, se_sh)
                    outputs.append(
                        ForecastOutput(
                            canonical_id=f"{panel.country_iso}.GDP_REAL_QOQ_SAAR",
                            country_iso=panel.country_iso,
                            indicator_code="GDP_REAL_QOQ_SAAR",
                            model_family="NOWCAST",
                            model_id="BOTTOM_UP_GDP",
                            model_version="1.1",
                            origin_date=origin_date,
                            target_date=target_dt,
                            target_period_label=quarter_label(target_dt),
                            horizon_steps=h,
                            horizon_unit="Q",
                            horizon_bucket=horizon_bucket_for_quarter(h),
                            target_transform="QOQ_SAAR",
                            point_forecast=round(tot_s, 4),
                            q10=sq10,
                            q25=sq25,
                            q50=sq50,
                            q75=sq75,
                            q90=sq90,
                            std_error=se_sh,
                            is_backtest=is_backtest,
                            drivers={"component_contributions_pp": contribs_s, "accounting_bias_adj": round(bias_s, 3)},
                            lead_steps=g_step_s,
                        )
                    )

    return outputs
