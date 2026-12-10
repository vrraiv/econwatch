"""State-Dependent Regularized Jorda Local Projections (LP_NONLINEAR)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from econwatch.forecasting.models.base import (
    ForecastOutput,
    covid_scale_vector,
    horizon_bucket_for_quarter,
)
from econwatch.forecasting.models.bvar_glp import ENDO_TARGET_MAP
from econwatch.forecasting.panel import add_quarters, quarter_diff, quarter_label


def _compute_regime_state(df: pd.DataFrame) -> pd.Series:
    """Smooth logistic macro-financial stress / inflation regime state S_t in [0, 1]."""
    score = pd.Series(0.0, index=df.index, dtype=float)
    n_terms = 0

    # High-inflation regime signal (Core CPI > 2.5%)
    for col in ("CORE_CPI_YOY", "CPI_YOY"):
        if col in df.columns and df[col].notna().sum() >= 12:
            z = (df[col] - 2.5) / max(float(df[col].std()), 0.75)
            score = score + 0.75 * z.fillna(0.0)
            n_terms += 1
            break

    # Inverted yield curve / tight monetary stance signal (-Slope 2s10s)
    if "SLOPE_2S10S" in df.columns and df["SLOPE_2S10S"].notna().sum() >= 12:
        z_curve = -(df["SLOPE_2S10S"] - df["SLOPE_2S10S"].median()) / max(
            float(df["SLOPE_2S10S"].std()), 0.5
        )
        score = score + 0.65 * z_curve.fillna(0.0)
        n_terms += 1

    # Global / domestic HY credit spread stress signal
    for col in ("HY_OAS", "US_HY_OAS"):
        if col in df.columns and df[col].notna().sum() >= 12:
            z_hy = (df[col] - df[col].median()) / max(float(df[col].std()), 1.0)
            score = score + 0.60 * z_hy.fillna(0.0)
            n_terms += 1
            break

    if n_terms == 0:
        return pd.Series(0.5, index=df.index)
    # Logistic sigmoid bounded cleanly in (0, 1)
    return 1.0 / (1.0 + np.exp(-np.clip(score, -6.0, 6.0)))


def fit_nonlinear_lp_forecast(
    quarterly_core: pd.DataFrame,
    *,
    country_iso: str,
    origin_date: date,
    horizons: list[int],
    us_exog_history: pd.DataFrame | None = None,
    is_backtest: bool = False,
) -> list[ForecastOutput]:
    """Direct horizon-specific Jorda Local Projections with state-dependent regime interactions."""
    df = quarterly_core.copy().sort_index()
    if country_iso != "USA" and us_exog_history is not None and not us_exog_history.empty:
        us_ren = us_exog_history.rename(columns={c: f"US_{c}" for c in us_exog_history.columns})
        df = df.join(us_ren, how="left")

    # Interpolate internal gaps only — never forward-fill trailing unobserved quarters (e.g. Q4 GDP)
    df = df.interpolate(limit=2, limit_area="inside")
    if len(df) < 32:
        return []

    state_s = _compute_regime_state(df)
    current_state_val = round(float(state_s.iloc[-1]), 3)

    # Exclude stale predictor series that lag >2 years behind the country's latest GDP/origin
    ref_max_ts = (
        df["GDP_YOY"].dropna().index.max()
        if "GDP_YOY" in df.columns and df["GDP_YOY"].notna().any()
        else pd.Timestamp(origin_date)
    )
    stale_cutoff = ref_max_ts - pd.Timedelta(days=280)

    # Candidate predictor pool
    base_predictors = [
        c
        for c in [
            "GDP_YOY",
            "GDP_QOQ_SAAR",
            "CORE_CPI_YOY",
            "CPI_YOY",
            "UNEMP",
            "POLICY_RATE",
            "YIELD_10Y",
            "SLOPE_2S10S",
            "CLI",
            "EQUITY_YOY",
            "HY_OAS",
            "US_GDP_YOY",
            "US_GDP_QOQ_SAAR",
            "US_POLICY_RATE",
            "US_YIELD_10Y",
            "US_HY_OAS",
        ]
        if c in df.columns
        and df[c].notna().sum() >= 24
        and df[c].dropna().index.max() >= stale_cutoff
    ]
    if len(base_predictors) < 3:
        return []

    # Build feature matrix X_t with 2 lags of base predictors + state-dependent nonlinear interactions
    feat_frames: dict[str, pd.Series] = {}
    for col in base_predictors:
        feat_frames[f"{col}_L0"] = df[col]
        feat_frames[f"{col}_L1"] = df[col].shift(1)

    interact_cols = [
        c for c in ("POLICY_RATE", "SLOPE_2S10S", "CORE_CPI_YOY", "US_HY_OAS", "HY_OAS") if c in base_predictors
    ]
    for col in interact_cols:
        feat_frames[f"STATE_X_{col}"] = state_s * df[col]

    X_full = pd.DataFrame(feat_frames, index=df.index)
    # Keep columns with good historical availability, then drop incomplete rows strictly
    min_non_null = max(24, int(len(X_full) * 0.65))
    keep_cols = [c for c in X_full.columns if X_full[c].notna().sum() >= min_non_null]
    X_full = X_full[keep_cols]

    target_cols = [
        c
        for c in ("GDP_YOY", "GDP_QOQ_SAAR", "CORE_CPI_YOY", "CPI_YOY", "UNEMP", "POLICY_RATE", "YIELD_10Y")
        if c in df.columns
        and df[c].notna().sum() >= 28
        and df[c].dropna().index.max() >= stale_cutoff
    ]

    last_obs_dt = df.index[-1].date()
    outputs: list[ForecastOutput] = []
    alphas = np.logspace(-0.5, 3.5, 18)

    for tcol in target_cols:
        ind_code, tfm = ENDO_TARGET_MAP[tcol]
        cid = f"{country_iso}.{ind_code}"
        y_ser = df[tcol]

        # Latest feature row available at origin (must also have observed target base value y_t)
        valid_origin_rows = X_full.loc[y_ser.notna()].dropna()
        if valid_origin_rows.empty:
            continue
        x_origin_row = valid_origin_rows.iloc[[-1]]
        x_origin_ts = x_origin_row.index[0]
        x_origin_dt = x_origin_ts.date()
        base_val = float(y_ser.loc[x_origin_ts])

        for h in horizons:
            if h <= 0 and tcol in {"POLICY_RATE", "YIELD_10Y"}:
                continue
            target_dt = add_quarters(origin_date, h)
            tgt_ts = pd.Timestamp(target_dt)
            if tgt_ts in y_ser.index and pd.notna(y_ser.loc[tgt_ts]):
                continue
            step_h = quarter_diff(target_dt, x_origin_dt)
            if step_h <= 0:
                continue

            # Direct horizon-h target: predict future level directly for stationary mean-reverting QoQ SAAR,
            # or h-step change (y_{t+h} - y_t) to stabilize persistent rates/inflation/YoY series.
            y_future = y_ser.shift(-step_h)
            predict_direct_level = tcol == "GDP_QOQ_SAAR"
            y_target_ser = y_future if predict_direct_level else (y_future - y_ser)
            aligned = pd.concat([y_target_ser.rename("y_delta"), X_full], axis=1).dropna()
            if len(aligned) < 24:
                continue

            y_train = aligned["y_delta"].to_numpy(dtype=float)
            X_train = aligned[keep_cols].to_numpy(dtype=float)
            x_now = x_origin_row[keep_cols].to_numpy(dtype=float)

            # Lenza-Primiceri inverse-variance COVID weights on BOTH origin t AND target t+step_h!
            w_origin = covid_scale_vector(aligned.index, covid_scale=4.5)
            target_idx = pd.DatetimeIndex(
                [pd.Timestamp(add_quarters(ts.date(), step_h)) for ts in aligned.index]
            )
            w_target = covid_scale_vector(target_idx, covid_scale=4.5)
            w_joint = np.maximum(w_origin, w_target)
            sample_weights = 1.0 / (w_joint**2)

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_train)
            x_now_s = scaler.transform(x_now)

            # Enforce strict h-step embargo gap in TimeSeriesSplit so overlapping h-step targets never leak across folds!
            n_splits = min(5, max(2, (len(y_train) - step_h * 2) // 10))
            max_safe_gap = max(0, min(step_h, (len(y_train) // (n_splits + 2)) - 1))
            tscv = TimeSeriesSplit(n_splits=n_splits, gap=max_safe_gap)
            model = RidgeCV(alphas=alphas, cv=tscv)
            model.fit(X_tr_s, y_train, sample_weight=sample_weights)

            pred_val = float(model.predict(x_now_s)[0])
            pt = pred_val if predict_direct_level else (base_val + pred_val)

            # Out-of-fold CV residuals for realistic uncertainty bands (not in-sample!)
            oof_resids: list[float] = []
            best_alpha = float(model.alpha_)
            from sklearn.linear_model import Ridge

            for tr_i, val_i in tscv.split(X_tr_s):
                if len(tr_i) < 12 or len(val_i) == 0:
                    continue
                fold_mod = Ridge(alpha=best_alpha)
                fold_mod.fit(X_tr_s[tr_i], y_train[tr_i], sample_weight=sample_weights[tr_i])
                fold_err = y_train[val_i] - fold_mod.predict(X_tr_s[val_i])
                for vi, ev in zip(val_i, fold_err):
                    if w_joint[vi] <= 1.01:
                        oof_resids.append(float(ev))

            if len(oof_resids) >= 8:
                clean_resids = np.array(oof_resids, dtype=float)
            else:
                resids = y_train - model.predict(X_tr_s)
                clean_mask = w_joint <= 1.01
                clean_resids = resids[clean_mask] if clean_mask.sum() >= 12 else resids
            q10_r, q25_r, q50_r, q75_r, q90_r = np.percentile(clean_resids, [10, 25, 50, 75, 90])
            se = float(np.std(clean_resids, ddof=1)) if len(clean_resids) > 2 else 0.5

            # Grouped feature attribution at origin
            contribs = model.coef_ * x_now_s[0]
            grp_attr = {
                "domestic_macro": 0.0,
                "monetary_curve": 0.0,
                "global_spillover": 0.0,
                "nonlinear_regime": 0.0,
            }
            for cname, val in zip(keep_cols, contribs):
                if cname.startswith("STATE_X_"):
                    grp_attr["nonlinear_regime"] += float(val)
                elif cname.startswith("US_"):
                    grp_attr["global_spillover"] += float(val)
                elif any(k in cname for k in ("POLICY", "YIELD", "SLOPE", "HY_OAS")):
                    grp_attr["monetary_curve"] += float(val)
                else:
                    grp_attr["domestic_macro"] += float(val)

            outputs.append(
                ForecastOutput(
                    canonical_id=cid,
                    country_iso=country_iso,
                    indicator_code=ind_code,
                    model_family="LOCAL_PROJECTION",
                    model_id="LP_NONLINEAR",
                    model_version="1.0",
                    origin_date=origin_date,
                    target_date=target_dt,
                    target_period_label=quarter_label(target_dt),
                    horizon_steps=h,
                    horizon_unit="Q",
                    horizon_bucket=horizon_bucket_for_quarter(h),
                    target_transform=tfm,
                    point_forecast=round(pt, 4),
                    q10=round(pt + float(q10_r), 4),
                    q25=round(pt + float(q25_r), 4),
                    q50=round(pt + float(q50_r), 4),
                    q75=round(pt + float(q75_r), 4),
                    q90=round(pt + float(q90_r), 4),
                    std_error=round(max(se, 0.05), 4),
                    is_backtest=is_backtest,
                    drivers={
                        "regime_stress_state": current_state_val,
                        "ridge_alpha": round(float(model.alpha_), 2),
                        **{k: round(v, 3) for k, v in grp_attr.items()},
                    },
                )
            )

    return outputs
