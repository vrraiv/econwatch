"""State-Dependent Regularized Jorda Local Projections (LP_NONLINEAR)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from econwatch.forecasting.models.base import (
    ForecastOutput,
    covid_scale_vector,
    horizon_bucket_for_quarter,
)
from econwatch.forecasting.models.bvar_glp import ENDO_TARGET_MAP
from econwatch.forecasting.panel import add_quarters, quarter_diff, quarter_label

# Macro targets where state-dependent local projections have economic rationale
# (sovereign yields and policy rates are handled by BVAR_GLP, DRA_MACRO_DNS, AR_BENCHMARK, RW_YIELD).
LP_MACRO_TARGETS: tuple[str, ...] = (
    "GDP_YOY",
    "GDP_QOQ_SAAR",
    "CPI_YOY",
    "CORE_CPI_YOY",
    "UNEMP",
)

# Direct LP is evaluated and calibrated through 4 quarters ahead; longer horizons suffer
# severe degrees-of-freedom erosion and lack out-of-sample backtest validation.
MAX_LP_HORIZON_Q = 4

# Regularization grid bounded away from near-unregularized OLS to prevent collinearity blowups.
RIDGE_ALPHA_GRID: tuple[float, ...] = (
    15.0,
    30.0,
    60.0,
    120.0,
    250.0,
    500.0,
    1000.0,
    2500.0,
    10000.0,
)


def _compute_regime_state(df: pd.DataFrame) -> pd.Series:
    """Smooth logistic macro-financial stress / inflation regime state S_t in (0, 1)."""
    score = pd.Series(0.0, index=df.index, dtype=float)
    n_terms = 0

    # High-inflation regime signal (Core CPI > 2.5%, seamlessly backstopped by headline CPI when core lags)
    infl_ser: pd.Series | None = None
    if "CORE_CPI_YOY" in df.columns and "CPI_YOY" in df.columns:
        infl_ser = df["CORE_CPI_YOY"].combine_first(df["CPI_YOY"])
    elif "CORE_CPI_YOY" in df.columns:
        infl_ser = df["CORE_CPI_YOY"]
    elif "CPI_YOY" in df.columns:
        infl_ser = df["CPI_YOY"]

    if infl_ser is not None and infl_ser.notna().sum() >= 12:
        z = (infl_ser - 2.5) / max(float(infl_ser.std()), 0.75)
        score = score + 0.75 * z.fillna(0.0)
        n_terms += 1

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


def _fit_weighted_ar1(
    y_orig: np.ndarray,
    y_fut: np.ndarray,
    sample_weight: np.ndarray,
    max_phi: float,
) -> tuple[float, float]:
    """Fit COVID-weighted direct AR(1) anchor: y_{t+h} = c + phi * y_t with bounded persistence."""
    w = np.asarray(sample_weight, dtype=float)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        return float(np.mean(y_fut)), 0.0
    mx = float(np.sum(w * y_orig) / w_sum)
    my = float(np.sum(w * y_fut) / w_sum)
    dx = y_orig - mx
    dy = y_fut - my
    var_x = float(np.sum(w * dx * dx))
    if var_x <= 1e-10:
        return my, 0.0
    phi = float(np.sum(w * dx * dy) / var_x)
    phi = float(np.clip(phi, 0.0, max_phi))
    intercept = float(np.sum(w * (y_fut - phi * y_orig)) / w_sum)
    return intercept, phi


def _standardize_fit_transform(
    X_tr: np.ndarray, X_eval: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-mean unit-variance scaling fit strictly on X_tr."""
    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0)
    sd = np.where(sd < 1e-10, 1.0, sd)
    return (X_tr - mu) / sd, (X_eval - mu) / sd


def _prepare_weighted_ridge(
    X: np.ndarray, y: np.ndarray, sw: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Precompute weighted-centered sufficient statistics (XtWX, XtWy, x_wmean, y_wmean)."""
    w = np.asarray(sw, dtype=float)
    w_sum = max(float(np.sum(w)), 1e-12)
    x_mean = np.sum(w[:, None] * X, axis=0) / w_sum
    y_mean = float(np.sum(w * y) / w_sum)
    Xc = X - x_mean
    yc = y - y_mean
    XtWX = Xc.T @ (w[:, None] * Xc)
    XtWy = Xc.T @ (w * yc)
    return XtWX, XtWy, x_mean, y_mean


def _solve_weighted_ridge(
    XtWX: np.ndarray, XtWy: np.ndarray, x_mean: np.ndarray, y_mean: float, alpha: float
) -> tuple[np.ndarray, float]:
    """Closed-form weighted Ridge matching sklearn Ridge(alpha=alpha).fit(X, y, sample_weight=w)."""
    p = XtWX.shape[0]
    A = XtWX.copy()
    A[np.diag_indices(p)] += alpha
    coef = np.linalg.solve(A, XtWy)
    intercept = y_mean - float(x_mean @ coef)
    return coef, intercept


def _build_embargo_splits(
    n_obs: int,
    n_features: int,
    step_h: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build expanding-window CV splits with strict step_h embargo and safe minimum train size."""
    min_train = max(28, min(n_obs - 10, 2 * n_features))
    gap = max(1, step_h)
    avail_val = n_obs - min_train - gap
    if avail_val < 6:
        return []
    n_splits = min(5, max(2, avail_val // 6))
    val_size = max(3, avail_val // n_splits)

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    # Anchor the last fold to end at n_obs so recent regimes are always evaluated
    for k in range(n_splits):
        val_end = n_obs - (n_splits - 1 - k) * val_size
        val_start = max(min_train + gap, val_end - val_size)
        tr_end = val_start - gap
        if tr_end < min_train or val_end <= val_start:
            continue
        splits.append((np.arange(0, tr_end), np.arange(val_start, val_end)))
    return splits


def fit_nonlinear_lp_forecast(
    quarterly_core: pd.DataFrame,
    *,
    country_iso: str,
    origin_date: date,
    horizons: list[int],
    us_exog_history: pd.DataFrame | None = None,
    is_backtest: bool = False,
) -> list[ForecastOutput]:
    """Direct horizon-specific AR(1)-anchored Jorda Local Projections with regime interactions."""
    lp_horizons = [h for h in horizons if h <= MAX_LP_HORIZON_Q]
    if not lp_horizons:
        return []

    df = quarterly_core.copy().sort_index()
    if country_iso != "USA" and us_exog_history is not None and not us_exog_history.empty:
        us_ren = us_exog_history.rename(columns={c: f"US_{c}" for c in us_exog_history.columns})
        df = df.join(us_ren, how="left")

    # Interpolate internal gaps only — never forward-fill trailing unobserved quarters
    df = df.interpolate(limit=2, limit_area="inside")
    if len(df) < 32:
        return []

    state_s = _compute_regime_state(df)
    state_centered = state_s - 0.5

    # Parsimonious domestic + US spillover predictor pool (1 lag only for non-target series)
    candidate_macro_cols = [
        c
        for c in (
            "GDP_YOY",
            "CPI_YOY",
            "CORE_CPI_YOY",
            "UNEMP",
            "POLICY_RATE",
            "SLOPE_2S10S",
            "HY_OAS",
            "US_GDP_YOY",
            "US_POLICY_RATE",
            "US_HY_OAS",
        )
        if c in df.columns
    ]

    target_cols = [
        c
        for c in LP_MACRO_TARGETS
        if c in df.columns and df[c].notna().sum() >= 32
    ]
    if not target_cols:
        return []

    outputs: list[ForecastOutput] = []

    for tcol in target_cols:
        ind_code, tfm = ENDO_TARGET_MAP[tcol]
        cid = f"{country_iso}.{ind_code}"
        y_ser = df[tcol]
        y_valid_idx = y_ser.dropna().index
        if len(y_valid_idx) < 32:
            continue

        # Anchor strictly on this target's actual latest published quarter (never truncated by stale predictors)
        x_origin_ts = y_valid_idx[-1]
        x_origin_dt = x_origin_ts.date()
        base_val = float(y_ser.loc[x_origin_ts])
        current_state_val = round(float(state_s.loc[x_origin_ts]), 3)

        # Keep only predictors that are (a) observed at x_origin_ts AND (b) cover >= 80% of target history
        min_overlap = max(28, int(len(y_valid_idx) * 0.80))
        feat_frames: dict[str, pd.Series] = {}

        # Own second lag captures short-run momentum beyond the AR(1) anchor
        y_lag1 = y_ser.shift(1)
        if pd.notna(y_lag1.loc[x_origin_ts]) and y_lag1.loc[y_valid_idx].notna().sum() >= min_overlap:
            feat_frames[f"{tcol}_L1"] = y_lag1

        # Avoid duplicating headline and core CPI simultaneously when headline is available
        has_cpi_at_origin = (
            "CPI_YOY" in df.columns
            and pd.notna(df["CPI_YOY"].loc[x_origin_ts])
            and df["CPI_YOY"].loc[y_valid_idx].notna().sum() >= min_overlap
        )

        kept_base_cols: list[str] = []
        for col in candidate_macro_cols:
            if col == tcol:
                continue
            if col == "CORE_CPI_YOY" and has_cpi_at_origin and tcol != "CPI_YOY":
                continue
            ser = df[col]
            if pd.isna(ser.loc[x_origin_ts]):
                continue
            if ser.loc[y_valid_idx].notna().sum() < min_overlap:
                continue
            feat_frames[f"{col}_L0"] = ser
            kept_base_cols.append(col)

        # Centered regime-stress interactions for financial/monetary transmission channels
        interact_candidates = (
            ("SLOPE_2S10S", "POLICY_RATE", "HY_OAS")
            if country_iso == "USA"
            else ("SLOPE_2S10S", "POLICY_RATE", "US_HY_OAS", "HY_OAS")
        )
        added_hy_interact = False
        for col in interact_candidates:
            if col not in kept_base_cols:
                continue
            if col in ("HY_OAS", "US_HY_OAS"):
                if added_hy_interact:
                    continue
                added_hy_interact = True
            feat_frames[f"STATE_X_{col}"] = state_centered * df[col]

        if not feat_frames:
            continue

        keep_cols = list(feat_frames.keys())
        X_target = pd.DataFrame(feat_frames, index=df.index)
        x_origin_row = X_target.loc[[x_origin_ts]]
        if x_origin_row.isna().any(axis=None):
            continue

        max_phi = 0.75 if tcol == "GDP_QOQ_SAAR" else 0.98

        for h in lp_horizons:
            target_dt = add_quarters(origin_date, h)
            tgt_ts = pd.Timestamp(target_dt)
            if tgt_ts in y_ser.index and pd.notna(y_ser.loc[tgt_ts]):
                continue
            step_h = quarter_diff(target_dt, x_origin_dt)
            if step_h <= 0:
                continue

            y_future = y_ser.shift(-step_h)
            aligned = pd.concat(
                [y_ser.rename("y_orig"), y_future.rename("y_fut"), X_target], axis=1
            ).dropna()
            if len(aligned) < 28:
                continue

            y_orig_tr = aligned["y_orig"].to_numpy(dtype=float)
            y_fut_tr = aligned["y_fut"].to_numpy(dtype=float)
            X_train = aligned[keep_cols].to_numpy(dtype=float)
            x_now = x_origin_row[keep_cols].to_numpy(dtype=float)

            # Lenza-Primiceri inverse-variance COVID weights on BOTH origin t AND target t+step_h
            w_origin = covid_scale_vector(aligned.index, covid_scale=4.5)
            target_idx = pd.DatetimeIndex(
                [pd.Timestamp(add_quarters(ts.date(), step_h)) for ts in aligned.index]
            )
            w_target = covid_scale_vector(target_idx, covid_scale=4.5)
            w_joint = np.maximum(w_origin, w_target)
            sample_weights = 1.0 / (w_joint**2)

            splits = _build_embargo_splits(len(y_fut_tr), len(keep_cols), step_h)
            best_alpha = 500.0
            oof_resids: list[float] = []

            if splits:
                # Precompute fold-specific AR(1) anchors, scalers & XtWX strictly inside each fold (zero leakage)
                fold_cache: list[
                    tuple[
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                        float,
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                    ]
                ] = []
                for tr_i, val_i in splits:
                    c_f, phi_f = _fit_weighted_ar1(
                        y_orig_tr[tr_i], y_fut_tr[tr_i], sample_weights[tr_i], max_phi
                    )
                    ar_tr = c_f + phi_f * y_orig_tr[tr_i]
                    ar_val = c_f + phi_f * y_orig_tr[val_i]
                    r_tr = y_fut_tr[tr_i] - ar_tr
                    r_val = y_fut_tr[val_i] - ar_val

                    X_tr_f, X_val_f = _standardize_fit_transform(X_train[tr_i], X_train[val_i])
                    XtWX_f, XtWy_f, xm_f, ym_f = _prepare_weighted_ridge(
                        X_tr_f, r_tr, sample_weights[tr_i]
                    )
                    fold_cache.append(
                        (
                            XtWX_f,
                            XtWy_f,
                            xm_f,
                            ym_f,
                            X_val_f,
                            r_val,
                            sample_weights[val_i],
                            w_joint[val_i],
                        )
                    )

                best_score = np.inf
                best_oof_for_alpha: list[float] = []
                for alpha_cand in RIDGE_ALPHA_GRID:
                    w_sq_err = 0.0
                    w_tot = 0.0
                    cand_oof: list[float] = []
                    for XtWX_f, XtWy_f, xm_f, ym_f, X_val_f, r_val, sw_val, wj_val in fold_cache:
                        coef_f, int_f = _solve_weighted_ridge(
                            XtWX_f, XtWy_f, xm_f, ym_f, alpha_cand
                        )
                        err_val = r_val - (int_f + X_val_f @ coef_f)
                        w_sq_err += float(np.sum(sw_val * (err_val**2)))
                        w_tot += float(np.sum(sw_val))
                        for wj_v, ev in zip(wj_val, err_val):
                            if wj_v <= 1.01:
                                cand_oof.append(float(ev))
                    score = w_sq_err / max(w_tot, 1e-12)
                    if score < best_score:
                        best_score = score
                        best_alpha = float(alpha_cand)
                        best_oof_for_alpha = cand_oof
                oof_resids = best_oof_for_alpha

            # Full-sample AR(1) anchor + regularized Ridge residual model
            c_full, phi_full = _fit_weighted_ar1(y_orig_tr, y_fut_tr, sample_weights, max_phi)
            ar_tr_full = c_full + phi_full * y_orig_tr
            ar_now = c_full + phi_full * base_val
            resid_tr_full = y_fut_tr - ar_tr_full

            X_tr_s, x_now_s = _standardize_fit_transform(X_train, x_now)
            XtWX_full, XtWy_full, xm_full, ym_full = _prepare_weighted_ridge(
                X_tr_s, resid_tr_full, sample_weights
            )
            coef_full, int_full = _solve_weighted_ridge(
                XtWX_full, XtWy_full, xm_full, ym_full, best_alpha
            )

            macro_adj = float(int_full + x_now_s[0] @ coef_full)
            pt = ar_now + macro_adj

            if len(oof_resids) >= 8:
                clean_resids = np.array(oof_resids, dtype=float)
            else:
                resids = resid_tr_full - (int_full + X_tr_s @ coef_full)
                clean_mask = w_joint <= 1.01
                clean_resids = resids[clean_mask] if clean_mask.sum() >= 12 else resids
            q10_r, q25_r, q50_r, q75_r, q90_r = np.percentile(clean_resids, [10, 25, 50, 75, 90])
            se = float(np.std(clean_resids, ddof=1)) if len(clean_resids) > 2 else 0.5

            # Grouped feature attribution around the AR(1) anchor
            contribs = coef_full * x_now_s[0]
            grp_attr = {
                "ar_anchor": float(ar_now),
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
                    model_version="2.0",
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
                        "ridge_alpha": round(best_alpha, 2),
                        **{k: round(v, 3) for k, v in grp_attr.items()},
                    },
                )
            )

    return outputs
