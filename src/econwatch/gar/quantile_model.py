"""Layer 2: Joint Exact L1 Hierarchical Panel Quantile Regression (HiGHS) & Weekly ΔGaR Attribution."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog
from scipy.stats import norm

from econwatch.forecasting.models.base import COVID_END, COVID_START, covid_scale_vector
from econwatch.forecasting.panel import (
    add_quarters,
    date_to_quarter_end,
    quarter_diff,
    quarter_label,
)
from econwatch.gar import FCI_BLOCK_WEIGHTS, GAR_TAUS
from econwatch.gar.fci import CountryFciResult
from econwatch.gar.panel import (
    GarWarehouseCache,
    get_activity_momentum_as_of,
    get_gdp_growth_series,
    quarter_week_date,
    week_of_quarter,
)
from econwatch.gar.skew_t import rearrange_quantiles

logger = logging.getLogger(__name__)

# Ex-ante theoretical Belloni-Chernozhukov (2011) pivotal scaling constants (no OOS CV leakage)
DEFAULT_C0_SLOPE = 0.55
DEFAULT_C_ALPHA = 0.35
LOCATION_WINDOW_QUARTERS = 40  # 10Y trailing non-COVID window for mu_y/sigma_y (tracks structural slowdowns)
RECENCY_HALFLIFE_QUARTERS = 40.0  # 10Y exponential recency half-life in QR check loss


@dataclass
class CountryHorizonDesign:
    country_iso: str
    horizon_quarters: int
    target_date: date
    target_period_label: str
    target_transform: str  # 'QOQ_SAAR' | 'YOY_PCT'
    info_lag_g: int
    native_yoy: bool
    mu_y: float
    sigma_y: float
    n_train_pairs: int
    fci_coverage: float
    fci_scale_s: float
    active_weights: dict[str, float]
    # Standardized training matrices
    X_train: np.ndarray  # shape (n, p)
    y_train_std: np.ndarray  # shape (n,)
    omega_train: np.ndarray  # shape (n,)
    train_target_dates: list[date]
    # Feature names & live regressor vector
    feature_names: tuple[str, ...]
    x_live: np.ndarray  # shape (p,)
    x_live_dict: dict[str, Any]


@dataclass
class JointPanelQrFit:
    horizon_quarters: int
    feature_names: tuple[str, ...]
    taus: tuple[float, ...]
    # tau -> {"alpha_bar": float, "beta_bar": np.ndarray, "alpha_i": {iso: float}, "beta_i": {iso: np.ndarray}, "lambda_i": {iso: float}, "solver_ok": bool}
    params_by_tau: dict[float, dict[str, Any]]
    # iso -> {"q_raw": {tau: float}, "q_sorted": {tau: float}, "std_residuals_q50": np.ndarray}
    predictions: dict[str, dict[str, Any]]
    solver_ok: bool = True


def _sample_series_on_or_before(s: pd.Series, dt: date, max_age_days: int) -> float | None:
    if s.empty:
        return None
    sub = s.loc[s.index <= pd.Timestamp(dt)]
    if sub.empty:
        return None
    last_dt = sub.index[-1].date()
    if (dt - last_dt).days > max_age_days:
        return None
    val = float(sub.iloc[-1])
    return val if np.isfinite(val) else None


def build_country_horizon_design(
    cache: GarWarehouseCache,
    fci_result: CountryFciResult,
    iso3: str,
    as_of_week: date,
    horizon_quarters: int,
    *,
    use_fci: bool = True,
    covid_scale: float = 4.5,
    precomputed_activity: pd.Series | None = None,
) -> CountryHorizonDesign | None:
    """Assemble strictly causal, week-of-quarter-matched training pairs and live regressor vector `x_live`.

    Target alignment:
      - Calendar quarter of evaluation week `w`: `q(w) = date_to_quarter_end(as_of_week)`
      - Target quarter: `T_h = add_quarters(q(w), h)` (strictly future relative to `w`!)
      - Information lag: `g = quarter_diff(T_h, t_gdp)` where `t_gdp` is latest published GDP `as_of_week`
      - Training pairs `(s -> s + h)` strictly satisfy `s + h <= t_gdp` and sample `FCI_ewma13w` & activity
        at the exact same week-of-quarter `woq = week_of_quarter(as_of_week)` inside quarter `s`.
    """
    q_now = date_to_quarter_end(as_of_week)
    target_dt = add_quarters(q_now, horizon_quarters)
    target_lbl = quarter_label(target_dt)
    woq = week_of_quarter(as_of_week)

    qoq_saar, yoy, native_yoy = get_gdp_growth_series(cache, iso3, as_of=as_of_week)
    if horizon_quarters == 1 and not native_yoy:
        y_ser = qoq_saar
        target_transform = "QOQ_SAAR"
    else:
        y_ser = yoy
        target_transform = "YOY_PCT"

    if len(y_ser) < 20 or fci_result.df.empty:
        return None

    t_gdp = y_ser.index[-1].date()
    info_lag_g = max(horizon_quarters + 1, quarter_diff(target_dt, t_gdp))

    # Causal trailing 10Y (40Q) non-COVID target location & dispersion (tracks structural slowdowns like CHN & post-2008)
    non_covid = y_ser.loc[(y_ser.index < COVID_START) | (y_ser.index > COVID_END)]
    base_pool = non_covid if len(non_covid) >= 16 else y_ser
    base_y = base_pool.iloc[-LOCATION_WINDOW_QUARTERS:] if len(base_pool) > LOCATION_WINDOW_QUARTERS else base_pool
    mu_y = float(base_y.median())
    mad_y = float(np.median(np.abs(base_y - mu_y))) * 1.4826
    sd_y = float(base_y.std(ddof=1)) if len(base_y) > 2 else 1.0
    sigma_y = max(mad_y, 0.5 * sd_y, 0.50)

    fci_df = fci_result.df.loc[fci_result.df.index <= pd.Timestamp(as_of_week)]
    if fci_df.empty:
        return None
    fci_ser = fci_df["fci_ewma13w"]
    last_fci_row = fci_df.iloc[-1]
    live_fci = float(last_fci_row["fci_ewma13w"])
    fci_cov = float(last_fci_row["coverage_weight"])
    fci_scale_s = float(last_fci_row["fci_scale_s"])
    active_w = {k: round(float(last_fci_row[f"{k}_w"]), 4) for k in FCI_BLOCK_WEIGHTS}

    if horizon_quarters == 1:
        if precomputed_activity is not None:
            act_ser = (
                precomputed_activity.loc[precomputed_activity.index <= pd.Timestamp(as_of_week)]
                if not precomputed_activity.empty
                else precomputed_activity
            )
        else:
            act_ser = get_activity_momentum_as_of(cache, iso3, as_of_week)
    else:
        act_ser = pd.Series(dtype=float)

    # Feature specification:
    # h = 1Q: [gdp_lag_std, activity_z, fci_ewma13w] (or without fci when use_fci=False)
    # h = 4Q: [gdp_lag_std, fci_ewma13w]
    if horizon_quarters == 1:
        feat_names = ("gdp_lag", "activity", "fci") if use_fci else ("gdp_lag", "activity")
    else:
        feat_names = ("gdp_lag", "fci") if use_fci else ("gdp_lag",)

    # Build strictly causal historical training pairs
    # Target date `y_dt = s + h <= t_gdp`, lagged GDP at `y_dt - g`, FCI/activity at week-of-quarter `w(s)`
    X_rows: list[list[float]] = []
    y_rows: list[float] = []
    t_dates: list[date] = []

    y_map = {d.date(): float(v) for d, v in y_ser.items() if np.isfinite(v)}
    for y_ts in y_ser.index:
        y_dt = y_ts.date()
        if y_dt > t_gdp:
            continue
        s_q = add_quarters(y_dt, -horizon_quarters)
        gdp_lag_dt = add_quarters(y_dt, -info_lag_g)
        y_lag_val = y_map.get(gdp_lag_dt)
        if y_lag_val is None:
            continue
        # Sample FCI and activity at the exact same week-of-quarter inside origin quarter `s_q`
        w_s = quarter_week_date(s_q, woq)
        fci_val = _sample_series_on_or_before(fci_ser, w_s, max_age_days=28)
        if fci_val is None:
            continue
        y_lag_std = float(np.clip((y_lag_val - mu_y) / sigma_y, -4.5, 4.5))
        if horizon_quarters == 1:
            act_val = _sample_series_on_or_before(act_ser, w_s, max_age_days=95)
            act_v = float(np.clip(act_val, -4.0, 4.0)) if act_val is not None else 0.0
            row = [y_lag_std, act_v, fci_val] if use_fci else [y_lag_std, act_v]
        else:
            row = [y_lag_std, fci_val] if use_fci else [y_lag_std]
        X_rows.append(row)
        y_rows.append((float(y_ser.loc[y_ts]) - mu_y) / sigma_y)
        t_dates.append(y_dt)

    if len(X_rows) < 12:
        return None

    X_train = np.asarray(X_rows, dtype=float)
    y_train_std = np.asarray(y_rows, dtype=float)

    # Joint COVID downweighting + 10Y exponential recency weighting (prevents stale pre-2008 location dominance)
    t_idx = pd.DatetimeIndex([pd.Timestamp(d) for d in t_dates])
    s_idx = pd.DatetimeIndex([pd.Timestamp(add_quarters(d, -horizon_quarters)) for d in t_dates])
    if covid_scale > 1.0:
        sc_t = covid_scale_vector(t_idx, covid_scale=covid_scale)
        sc_s = covid_scale_vector(s_idx, covid_scale=covid_scale)
        cov_w = 1.0 / (np.maximum(sc_t, sc_s) ** 2)
    else:
        cov_w = np.ones(len(t_dates), dtype=float)
    age_q = np.array([max(0, quarter_diff(t_gdp, d)) for d in t_dates], dtype=float)
    rec_w = 0.5 ** (age_q / RECENCY_HALFLIFE_QUARTERS)
    omega_train = cov_w * rec_w

    # Live regressor vector at `as_of_week`
    y_live_lag_val = float(y_ser.iloc[-1])
    y_live_lag_std = float(np.clip((y_live_lag_val - mu_y) / sigma_y, -4.5, 4.5))
    live_act = _sample_series_on_or_before(act_ser, as_of_week, max_age_days=95) if horizon_quarters == 1 else None
    live_act_v = float(np.clip(live_act, -4.0, 4.0)) if live_act is not None else 0.0

    if horizon_quarters == 1:
        x_live = np.array([y_live_lag_std, live_act_v, live_fci] if use_fci else [y_live_lag_std, live_act_v], dtype=float)
    else:
        x_live = np.array([y_live_lag_std, live_fci] if use_fci else [y_live_lag_std], dtype=float)

    x_live_dict: dict[str, Any] = {
        "gdp_lag_raw": round(y_live_lag_val, 4),
        "gdp_lag_std": round(y_live_lag_std, 5),
        "gdp_last_quarter": quarter_label(t_gdp),
        "info_lag_g": int(info_lag_g),
        "activity": round(live_act_v, 5),
        "fci": round(live_fci, 5),
        "fci_blocks": {k: round(float(last_fci_row[f"{k}_contrib"]), 5) for k in FCI_BLOCK_WEIGHTS},
        "fci_scale_s": round(fci_scale_s, 5),
        "target_date": target_dt.isoformat(),
    }

    return CountryHorizonDesign(
        country_iso=iso3,
        horizon_quarters=horizon_quarters,
        target_date=target_dt,
        target_period_label=target_lbl,
        target_transform=target_transform,
        info_lag_g=info_lag_g,
        native_yoy=native_yoy,
        mu_y=mu_y,
        sigma_y=sigma_y,
        n_train_pairs=len(X_rows),
        fci_coverage=fci_cov,
        fci_scale_s=fci_scale_s,
        active_weights=active_w,
        X_train=X_train,
        y_train_std=y_train_std,
        omega_train=omega_train,
        train_target_dates=t_dates,
        feature_names=feat_names,
        x_live=x_live,
        x_live_dict=x_live_dict,
    )


def _solve_single_tau_joint_l1_lp(
    designs: list[CountryHorizonDesign],
    tau: float,
    *,
    c0_slope: float = DEFAULT_C0_SLOPE,
    c_alpha: float = DEFAULT_C_ALPHA,
) -> dict[str, Any]:
    """Solve ONE exact joint L1 hierarchical panel quantile regression LP via SciPy HiGHS.

    Variables (all stacked cleanly):
      0                 : alpha_bar (free)
      1 .. p            : beta_bar[0..p-1] (free)
      a_pos[0..M-1]     : >= 0
      a_neg[0..M-1]     : >= 0   (alpha_i - alpha_bar = a_pos - a_neg)
      d_pos[0..M*p-1]   : >= 0
      d_neg[0..M*p-1]   : >= 0   (delta_{i,k} = d_pos - d_neg)
      u_pos[0..N-1]     : >= 0
      u_neg[0..N-1]     : >= 0   (y_n - alpha_i - x_n'(beta_bar + delta_i) = u_pos - u_neg)

    Constraint (exact equality):
      alpha_bar + a_pos[i] - a_neg[i] + x_n' beta_bar + x_n' (d_pos[i] - d_neg[i]) + u_pos[n] - u_neg[n] = y_n
    """
    m = len(designs)
    p = len(designs[0].feature_names)
    feat_names = designs[0].feature_names
    n_total = sum(d.n_train_pairs for d in designs)

    idx_abar = 0
    idx_bbar = 1
    idx_apos = idx_bbar + p
    idx_aneg = idx_apos + m
    idx_dpos = idx_aneg + m
    idx_dneg = idx_dpos + m * p
    idx_upos = idx_dneg + m * p
    idx_uneg = idx_upos + n_total
    n_vars = idx_uneg + n_total

    c = np.zeros(n_vars, dtype=float)
    piv_z = float(norm.ppf(1.0 - 0.10 / max(2 * p, 2)))
    sqrt_t1t = float(np.sqrt(tau * (1.0 - tau)))

    lambda_summary: dict[str, float] = {}
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    b_eq = np.empty(n_total, dtype=float)

    row_cursor = 0
    for i, des in enumerate(designs):
        ni = des.n_train_pairs
        s_omega = float(np.sqrt(np.sum(des.omega_train ** 2)))
        # CHN h=1Q guard: do not shrink CHN native YoY intercept or non-FCI persistence toward QoQ SAAR
        is_chn_h1 = des.native_yoy and des.horizon_quarters == 1

        lam_a = 0.0 if is_chn_h1 else (c_alpha * s_omega * sqrt_t1t)
        c[idx_apos + i] = lam_a
        c[idx_aneg + i] = lam_a

        lam_d_list: list[float] = []
        for k in range(p):
            xk = des.X_train[:, k]
            sx = max(float(np.std(xk, ddof=1)) if ni > 2 else 1.0, 0.25)
            if is_chn_h1 and feat_names[k] != "fci":
                lam_dk = 0.0
            else:
                lam_dk = c0_slope * sx * s_omega * sqrt_t1t * piv_z
            c[idx_dpos + i * p + k] = lam_dk
            c[idx_dneg + i * p + k] = lam_dk
            lam_d_list.append(lam_dk)
        lambda_summary[des.country_iso] = float(np.mean(lam_d_list)) if lam_d_list else 0.0

        # Residual check-loss objective weights
        r_slice = slice(row_cursor, row_cursor + ni)
        c[idx_upos + row_cursor : idx_upos + row_cursor + ni] = des.omega_train * tau
        c[idx_uneg + row_cursor : idx_uneg + row_cursor + ni] = des.omega_train * (1.0 - tau)
        b_eq[r_slice] = des.y_train_std

        # Populate sparse equality matrix entries for country i
        r_idx = np.arange(row_cursor, row_cursor + ni, dtype=int)
        # alpha_bar, a_pos[i], a_neg[i], u_pos, u_neg
        rows.extend(r_idx.tolist())
        cols.extend([idx_abar] * ni)
        vals.extend([1.0] * ni)

        rows.extend(r_idx.tolist())
        cols.extend([idx_apos + i] * ni)
        vals.extend([1.0] * ni)

        rows.extend(r_idx.tolist())
        cols.extend([idx_aneg + i] * ni)
        vals.extend([-1.0] * ni)

        rows.extend(r_idx.tolist())
        cols.extend((idx_upos + r_idx).tolist())
        vals.extend([1.0] * ni)

        rows.extend(r_idx.tolist())
        cols.extend((idx_uneg + r_idx).tolist())
        vals.extend([-1.0] * ni)

        # beta_bar[k], d_pos[i,k], d_neg[i,k]
        for k in range(p):
            xk_list = des.X_train[:, k].tolist()
            rows.extend(r_idx.tolist())
            cols.extend([idx_bbar + k] * ni)
            vals.extend(xk_list)

            rows.extend(r_idx.tolist())
            cols.extend([idx_dpos + i * p + k] * ni)
            vals.extend(xk_list)

            rows.extend(r_idx.tolist())
            cols.extend([idx_dneg + i * p + k] * ni)
            vals.extend([-v for v in xk_list])

        row_cursor += ni

    a_eq = sparse.csc_matrix((vals, (rows, cols)), shape=(n_total, n_vars))
    bounds = [(None, None)] * (1 + p) + [(0.0, None)] * (n_vars - 1 - p)

    sol = linprog(c, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs-ds")
    solver_ok = bool(sol.success and sol.x is not None)
    if not solver_ok:
        logger.warning(
            "HiGHS dual-simplex failed for panel QR (tau=%.2f, h=%d, status=%s): %s",
            tau,
            designs[0].horizon_quarters,
            sol.status,
            sol.message,
        )
        # Ultra-safe empirical quantile fallback if solver ever fails
        alpha_bar = float(np.quantile(b_eq, tau))
        beta_bar = np.zeros(p, dtype=float)
        alpha_i = {d.country_iso: float(np.quantile(d.y_train_std, tau)) for d in designs}
        beta_i = {d.country_iso: np.zeros(p, dtype=float) for d in designs}
    else:
        xv = sol.x
        alpha_bar = float(xv[idx_abar])
        beta_bar = xv[idx_bbar : idx_bbar + p].copy()
        alpha_i = {}
        beta_i = {}
        for i, des in enumerate(designs):
            ai = alpha_bar + float(xv[idx_apos + i] - xv[idx_aneg + i])
            di = xv[idx_dpos + i * p : idx_dpos + (i + 1) * p] - xv[idx_dneg + i * p : idx_dneg + (i + 1) * p]
            alpha_i[des.country_iso] = ai
            beta_i[des.country_iso] = beta_bar + di

    return {
        "alpha_bar": alpha_bar,
        "beta_bar": beta_bar,
        "alpha_i": alpha_i,
        "beta_i": beta_i,
        "lambda_i": lambda_summary,
        "solver_ok": solver_ok,
    }


def fit_joint_l1_panel_qr(
    designs: list[CountryHorizonDesign],
    *,
    taus: tuple[float, ...] = GAR_TAUS,
    c0_slope: float = DEFAULT_C0_SLOPE,
    c_alpha: float = DEFAULT_C_ALPHA,
    max_workers: int = 1,
) -> JointPanelQrFit:
    """Fit exact joint L1 hierarchical panel QR across all `taus` via SciPy HiGHS dual simplex.

    Note: SciPy's HiGHS C++ backend is not thread-safe under Python `ThreadPoolExecutor` on Windows
    (intermittent C++ threadpool deadlocks), so taus are solved sequentially in-process (~40ms/tau).
    """
    if not designs:
        raise ValueError("fit_joint_l1_panel_qr requires at least one country design")

    horizon = designs[0].horizon_quarters
    feat_names = designs[0].feature_names

    _ = max_workers  # Retained in signature for caller compatibility; HiGHS runs sequentially
    params_by_tau: dict[float, dict[str, Any]] = {}
    for tau in taus:
        params_by_tau[tau] = _solve_single_tau_joint_l1_lp(
            designs,
            tau,
            c0_slope=c0_slope,
            c_alpha=c_alpha,
        )

    predictions: dict[str, dict[str, Any]] = {}
    for des in designs:
        iso = des.country_iso
        q_raw_list: list[float] = []
        q_raw_map: dict[float, float] = {}
        for tau in taus:
            ai = params_by_tau[tau]["alpha_i"][iso]
            bi = params_by_tau[tau]["beta_i"][iso]
            pred_std = float(ai + np.dot(bi, des.x_live))
            pred_pp = des.mu_y + des.sigma_y * pred_std
            q_raw_map[tau] = pred_pp
            q_raw_list.append(pred_pp)

        q_sorted_arr = rearrange_quantiles(taus, q_raw_list)
        q_sorted_map = {tau: float(q_sorted_arr[idx]) for idx, tau in enumerate(taus)}

        # Standardized q50 residuals (non-COVID) for pooled nu estimation
        if 0.50 in params_by_tau:
            a50 = params_by_tau[0.50]["alpha_i"][iso]
            b50 = params_by_tau[0.50]["beta_i"][iso]
            pred50_tr = a50 + des.X_train @ b50
            resid50 = des.y_train_std - pred50_tr
            non_cov = np.array(
                [not (COVID_START <= pd.Timestamp(d) <= COVID_END) for d in des.train_target_dates],
                dtype=bool,
            )
            resid50_clean = resid50[non_cov] if np.sum(non_cov) >= 10 else resid50
        else:
            resid50_clean = np.array([], dtype=float)

        predictions[iso] = {
            "q_raw": q_raw_map,
            "q_sorted": q_sorted_map,
            "std_residuals_q50": resid50_clean,
        }

    return JointPanelQrFit(
        horizon_quarters=horizon,
        feature_names=feat_names,
        taus=taus,
        params_by_tau=params_by_tau,
        predictions=predictions,
        solver_ok=all(bool(v.get("solver_ok", True)) for v in params_by_tau.values()),
    )


def compute_gar_waterfall(
    *,
    cur_theta: dict[str, Any],
    cur_x: dict[str, Any],
    cur_q05_raw: float,
    cur_q05_sorted: float,
    prev_theta: dict[str, Any],
    prev_x: dict[str, Any],
    prev_q05_raw: float,
    prev_q05_sorted: float,
    fci_df: pd.DataFrame | None = None,
    cur_week_idx: int | None = None,
    delta_weeks: int = 4,
) -> dict[str, float]:
    """Exact telescoping weekly ΔGaR 5% attribution summing to `cur_q05_sorted - prev_q05_sorted`.

    Computes FCI block deltas directly from stored `(cur_x, prev_x)` snapshots (never recomputed
    `fci_df` indices), attributes `info_lag_g` steps cleanly to `gdp_release`, and reports any
    numerical discrepancy explicitly in `residual_adj` rather than plugging `model_reestimation`.
    """
    _ = (fci_df, cur_week_idx, delta_weeks)  # Kept in signature for compatibility; stored snapshots are authoritative
    total_delta = float(cur_q05_sorted - prev_q05_sorted)
    same_target = str(cur_x.get("target_date", "")) == str(prev_x.get("target_date", ""))
    lag_changed = (
        cur_x.get("info_lag_g") is not None
        and prev_x.get("info_lag_g") is not None
        and int(cur_x["info_lag_g"]) != int(prev_x["info_lag_g"])
    )

    def _eval_linear(theta: dict[str, Any], x_dict: dict[str, Any]) -> float:
        mu = float(theta["mu_y"])
        sig = float(theta["sigma_y"])
        alpha = float(theta["alpha"])
        betas: dict[str, float] = theta["betas"]
        val = alpha
        if "gdp_lag" in betas:
            val += float(betas["gdp_lag"]) * float(x_dict.get("gdp_lag_std", 0.0))
        if "activity" in betas:
            val += float(betas["activity"]) * float(x_dict.get("activity", 0.0))
        if "fci" in betas:
            val += float(betas["fci"]) * float(x_dict.get("fci", 0.0))
        return mu + sig * val

    sig_w = float(cur_theta["sigma_y"])
    betas_w: dict[str, float] = cur_theta["betas"]

    # Bracket 1: Data news at fixed θ_w
    gdp_news = sig_w * float(betas_w.get("gdp_lag", 0.0)) * (
        float(cur_x.get("gdp_lag_std", 0.0)) - float(prev_x.get("gdp_lag_std", 0.0))
    )
    act_news = sig_w * float(betas_w.get("activity", 0.0)) * (
        float(cur_x.get("activity", 0.0)) - float(prev_x.get("activity", 0.0))
    )

    beta_fci_pp = sig_w * float(betas_w.get("fci", 0.0))
    fci_delta = float(cur_x.get("fci", 0.0)) - float(prev_x.get("fci", 0.0))

    # Decompose FCI delta strictly from persisted (cur_x, prev_x) block contributions at frozen prior scale
    bars: dict[str, float] = {}
    cur_b = cur_x.get("fci_blocks") or {}
    prev_b = prev_x.get("fci_blocks") or {}
    s_cur = float(cur_x.get("fci_scale_s", 1.0))
    s_prev = max(float(prev_x.get("fci_scale_s", 1.0)), 1e-6)
    sum_b = 0.0
    for k in FCI_BLOCK_WEIGHTS:
        d_k = (float(cur_b.get(k, 0.0)) * s_cur - float(prev_b.get(k, 0.0)) * s_prev) / s_prev
        bars[k] = round(beta_fci_pp * d_k, 5)
        sum_b += d_k
    scale_comp = beta_fci_pp * (fci_delta - sum_b)

    # Bracket 2: Parameter/scale shift at fixed X_{w-Δ}
    f_cur_at_prev_x = _eval_linear(cur_theta, prev_x)
    f_prev_at_prev_x = _eval_linear(prev_theta, prev_x)
    reest = f_cur_at_prev_x - f_prev_at_prev_x
    rearr_delta = (cur_q05_sorted - cur_q05_raw) - (prev_q05_sorted - prev_q05_raw)

    bars["activity_news"] = round(act_news, 5)
    bars["scale_composition_adj"] = round(scale_comp, 5)
    bars["rearrangement_adj"] = round(rearr_delta, 5)

    if not same_target:
        bars["gdp_release"] = round(gdp_news, 5)
        bars["model_reestimation"] = 0.0
        bars["target_roll"] = round(reest, 5)
    elif lag_changed:
        # New GDP print stepped info_lag_g (e.g., g=6 -> g=5): attribute both lag-value & conditioning shift to gdp_release
        bars["gdp_release"] = round(gdp_news + reest, 5)
        bars["model_reestimation"] = 0.0
        bars["target_roll"] = 0.0
    else:
        bars["gdp_release"] = round(gdp_news, 5)
        bars["model_reestimation"] = round(reest, 5)
        bars["target_roll"] = 0.0

    # Emit any residual explicitly (NO silent plug into model_reestimation or target_roll!)
    bars["residual_adj"] = round(total_delta - sum(bars.values()), 5)
    return bars
