"""Strict publication-lag-simulated Pseudo-OOS Backtester for Growth-at-Risk (GaR)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.stats import chi2, norm

from econwatch.forecasting.models.base import COVID_END, COVID_START
from econwatch.forecasting.panel import add_quarters, quarter_end_date
from econwatch.gar import (
    BACKTEST_MIN_COUNTRY_PAIRS,
    BACKTEST_MIN_POOLED_PAIRS,
    GAR_TAUS,
    LIVE_MIN_FCI_COVERAGE,
    LIVE_MIN_TRAIN_PAIRS,
)
from econwatch.gar.fci import CountryFciResult
from econwatch.gar.panel import (
    GarWarehouseCache,
    get_activity_momentum_as_of,
    get_gdp_growth_series,
    quarter_week_date,
)
from econwatch.gar.quantile_model import (
    CountryHorizonDesign,
    build_country_horizon_design,
    fit_joint_l1_panel_qr,
)
from econwatch.gar.skew_t import rearrange_quantiles

CONFORMAL_MIN_OBS = 30
CONFORMAL_FULL_WEIGHT_OBS = 120.0
CONFORMAL_MAX_WINDOW = 400


def compute_causal_conformal_offsets(
    err_history: dict[float, list[tuple[date, float]]],
    cutoff_target_date: date,
    taus: tuple[float, ...] = GAR_TAUS,
) -> dict[float, float]:
    """Compute strictly causal rolling split-conformal quantile shifts (in sigma units).

    Uses ONLY past non-COVID OOS standardized errors `(y_actual - q_raw) / sigma_y` whose
    `target_date <= cutoff_target_date` (strictly already published at the evaluation origin).
    """
    offsets: dict[float, float] = {}
    for tau in taus:
        past = [e for td, e in err_history.get(tau, []) if td <= cutoff_target_date and np.isfinite(e)]
        n = len(past)
        if n < CONFORMAL_MIN_OBS:
            offsets[tau] = 0.0
            continue
        window = past[-CONFORMAL_MAX_WINDOW:]
        w_shrink = min(1.0, n / CONFORMAL_FULL_WEIGHT_OBS)
        offsets[tau] = float(w_shrink * np.quantile(window, tau))
    return offsets


def apply_conformal_and_rearrange(
    q_raw: dict[float, float],
    sigma_y: float,
    offsets: dict[float, float],
    taus: tuple[float, ...] = GAR_TAUS,
) -> tuple[dict[float, float], dict[float, float]]:
    """Shift raw quantiles by `sigma_y * offsets[tau]` and apply CFG monotone rearrangement."""
    q_shifted = {tau: float(q_raw[tau]) + float(sigma_y) * float(offsets.get(tau, 0.0)) for tau in taus}
    q_arr = rearrange_quantiles(taus, [q_shifted[t] for t in taus])
    q_sorted = {tau: float(q_arr[idx]) for idx, tau in enumerate(taus)}
    return q_shifted, q_sorted


def pinball_loss(y_true: np.ndarray, q_pred: np.ndarray, tau: float) -> np.ndarray:
    diff = y_true - q_pred
    return np.where(diff >= 0.0, tau * diff, (tau - 1.0) * diff)


def clopper_pearson_ci(n_hits: int, n_total: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial confidence interval for empirical coverage."""
    if n_total <= 0:
        return 0.0, 1.0
    lo = 0.0 if n_hits <= 0 else float(beta_dist.ppf(alpha / 2.0, n_hits, n_total - n_hits + 1))
    hi = 1.0 if n_hits >= n_total else float(beta_dist.ppf(1.0 - alpha / 2.0, n_hits + 1, n_total - n_hits))
    return round(lo, 4), round(hi, 4)


def hac_mean_se(series: np.ndarray, max_lag: int) -> float:
    """Newey-West Bartlett-kernel HAC standard error of the sample mean."""
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n <= 2:
        return float("nan")
    xc = x - float(np.mean(x))
    gamma0 = float(np.dot(xc, xc) / n)
    var = gamma0
    bw = min(max(int(max_lag), 0), n - 1)
    for lag in range(1, bw + 1):
        w = 1.0 - lag / (bw + 1.0)
        g_l = float(np.dot(xc[lag:], xc[:-lag]) / n)
        var += 2.0 * w * g_l
    return float(np.sqrt(max(var, 1e-12) / n))


def time_clustered_dm_pval(
    loss_a: pd.Series,
    loss_b: pd.Series,
    *,
    horizon_quarters: int,
) -> float | None:
    """Two-sided time-clustered Diebold-Mariano p-value on quarterly cross-sectional loss differentials."""
    df = pd.concat([loss_a.rename("a"), loss_b.rename("b")], axis=1).dropna()
    if len(df) < 12:
        return None
    diff = (df["a"] - df["b"]).to_numpy(dtype=float)
    se = hac_mean_se(diff, max_lag=max(horizon_quarters - 1, 1))
    if not np.isfinite(se) or se <= 1e-10:
        return None
    stat = float(np.mean(diff)) / se
    return round(float(2.0 * (1.0 - norm.cdf(abs(stat)))), 4)


def pooled_time_clustered_dq_pval(
    hit_df: pd.DataFrame,
    *,
    tau: float = 0.05,
    horizon_quarters: int = 1,
) -> float | None:
    """Pooled Engle-Manganelli Dynamic Quantile test on quarterly cross-sectional hit shares.

    Uses lags starting strictly at `>= horizon_quarters` (preventing MA(h-1) overlap rejection)
    and Newey-West HAC covariance over quarterly cross-sectional aggregates.
    """
    if hit_df.empty:
        return None
    q_agg = hit_df.groupby("target_date").agg(
        hit_rate=("hit", "mean"),
        q_mean=("q05_std", "mean"),
    ).sort_index()
    n = len(q_agg)
    lag0 = max(int(horizon_quarters), 1)
    if n < lag0 + 14:
        return None

    h_centered = q_agg["hit_rate"].to_numpy(dtype=float) - tau
    q_pred = q_agg["q_mean"].to_numpy(dtype=float)

    y = h_centered[lag0:]
    X = np.column_stack([
        np.ones(len(y), dtype=float),
        h_centered[lag0 - lag0 : n - lag0],  # lag = h
        q_pred[lag0:],
    ])
    t_eff = len(y)
    # Moment vector g_t = X_t * y_t; under H0 E[g_t] = 0 with MA(h-1) autocorrelation
    G = X * y[:, None]  # (t_eff, k)
    k = G.shape[1]
    g_bar = np.mean(G, axis=0)
    bw = max(horizon_quarters - 1, 1)
    S = (G.T @ G) / t_eff
    for lag in range(1, min(bw, t_eff - 1) + 1):
        w = 1.0 - lag / (bw + 1.0)
        gam = (G[lag:].T @ G[:-lag]) / t_eff
        S = S + w * (gam + gam.T)
    # Regularize slightly to guarantee PSD
    S = 0.5 * (S + S.T) + 1e-8 * np.eye(k)
    try:
        dq_stat = float(t_eff * (g_bar @ np.linalg.solve(S, g_bar)))
        return round(float(1.0 - chi2.cdf(max(dq_stat, 0.0), df=k)), 4)
    except (np.linalg.LinAlgError, ValueError):
        return None


def _fit_benchmark_predictions(
    des: CountryHorizonDesign,
    taus: tuple[float, ...] = GAR_TAUS,
) -> dict[str, dict[float, float]]:
    """Compute date-matched per-country benchmark quantiles: LOC_SHIFT, AR1_GAUSS, UNCOND."""
    X = des.X_train
    y = des.y_train_std
    w = des.omega_train
    sw = np.sqrt(w)

    # 1. BENCH_LOC_SHIFT: WLS mean on identical X (including FCI/activity) + homoskedastic residual quantiles
    X_aug = np.column_stack([np.ones(len(y)), X])
    x_live_aug = np.concatenate([[1.0], des.x_live])
    try:
        beta_ls, *_ = np.linalg.lstsq(X_aug * sw[:, None], y * sw, rcond=None)
        resid_ls = y - X_aug @ beta_ls
        mean_ls = float(x_live_aug @ beta_ls)
        loc_preds = {
            tau: des.mu_y + des.sigma_y * (mean_ls + float(np.quantile(resid_ls, tau)))
            for tau in taus
        }
    except (np.linalg.LinAlgError, ValueError):
        loc_preds = {tau: des.mu_y + des.sigma_y * float(np.quantile(y, tau)) for tau in taus}

    # 2. BENCH_AR1_GAUSS: AR(1) WLS on lagged GDP only + Gaussian normal quantiles
    X_ar = np.column_stack([np.ones(len(y)), X[:, 0]])
    x_ar_live = np.array([1.0, des.x_live[0]], dtype=float)
    try:
        b_ar, *_ = np.linalg.lstsq(X_ar * sw[:, None], y * sw, rcond=None)
        res_ar = y - X_ar @ b_ar
        # Weighted residual SD
        sd_ar = float(np.sqrt(np.sum(w * (res_ar ** 2)) / max(np.sum(w) - 2.0, 1.0)))
        sd_ar = max(sd_ar, 0.25)
        mean_ar = float(x_ar_live @ b_ar)
        ar_preds = {
            tau: des.mu_y + des.sigma_y * (mean_ar + float(norm.ppf(tau)) * sd_ar)
            for tau in taus
        }
    except (np.linalg.LinAlgError, ValueError):
        ar_preds = {tau: des.mu_y + des.sigma_y * float(np.quantile(y, tau)) for tau in taus}

    # 3. BENCH_UNCOND: Expanding empirical quantiles of target
    uncond_preds = {
        tau: des.mu_y + des.sigma_y * float(np.quantile(y, tau))
        for tau in taus
    }

    return {
        "BENCH_LOC_SHIFT": loc_preds,
        "BENCH_AR1_GAUSS": ar_preds,
        "BENCH_UNCOND": uncond_preds,
    }


@dataclass
class BacktestOutput:
    oos_records: list[dict[str, Any]]
    metrics_rows: list[dict[str, Any]]
    conformal_offsets: dict[int, dict[float, float]] = field(default_factory=dict)


def run_gar_backtest(
    cache: GarWarehouseCache,
    fci_by_country: dict[str, CountryFciResult],
    *,
    horizons: tuple[int, ...] = (1, 4),
    start_year: int = 2007,
    end_year: int = 2025,
    end_quarter: int = 3,
    woq_list: tuple[int, ...] = (13,),
    covid_scale: float = 4.5,
    max_workers: int = 4,
) -> BacktestOutput:
    """Run expanding publication-lag-simulated pseudo-OOS backtest across all cached economies."""
    # Preload full realized GDP targets (used ONLY for post-hoc scoring, never visible at origin!)
    # and strictly causal monthly activity momentum (sliced <= as_of_w at each origin)
    actuals: dict[tuple[str, str], dict[date, float]] = {}
    act_by_iso: dict[str, pd.Series] = {}
    for iso in cache.economies:
        qoq, yoy, _ = get_gdp_growth_series(cache, iso, as_of=None)
        actuals[(iso, "QOQ_SAAR")] = {d.date(): float(v) for d, v in qoq.items() if np.isfinite(v)}
        actuals[(iso, "YOY_PCT")] = {d.date(): float(v) for d, v in yoy.items() if np.isfinite(v)}
        act_by_iso[iso] = get_activity_momentum_as_of(cache, iso, cache.as_of_max_date)

    # Build origin quarter list: 2007-Q1 through 2025-Q3 (75 origins)
    origins: list[date] = []
    cur_q = quarter_end_date(start_year, 1)
    last_q = quarter_end_date(end_year, end_quarter)
    while cur_q <= last_q:
        origins.append(cur_q)
        cur_q = add_quarters(cur_q, 1)

    oos_records: list[dict[str, Any]] = []
    # Collect scored rows for metric aggregation
    eval_rows: list[dict[str, Any]] = []
    final_conformal_offsets: dict[int, dict[float, float]] = {}

    for h in horizons:
        # Strictly causal realized non-COVID OOS standardized error pools (target_date, err_std)
        err_pool_gar: dict[float, list[tuple[date, float]]] = {t: [] for t in GAR_TAUS}
        err_pool_nf: dict[float, list[tuple[date, float]]] = {t: [] for t in GAR_TAUS}

        for orig_q in origins:
            for woq in woq_list:
                as_of_w = quarter_week_date(orig_q, woq)

                designs_full: list[CountryHorizonDesign] = []
                designs_nofci: list[CountryHorizonDesign] = []
                for iso in cache.economies:
                    fci_res = fci_by_country.get(iso)
                    if fci_res is None or fci_res.df.empty:
                        continue
                    des = build_country_horizon_design(
                        cache,
                        fci_res,
                        iso,
                        as_of_w,
                        h,
                        use_fci=True,
                        covid_scale=covid_scale,
                        precomputed_activity=act_by_iso.get(iso),
                    )
                    if des is None or des.n_train_pairs < BACKTEST_MIN_COUNTRY_PAIRS:
                        continue
                    # Only include economies whose realized target exists for date-matched scoring
                    y_actual = actuals.get((iso, des.target_transform), {}).get(des.target_date)
                    if y_actual is None:
                        continue
                    # Exact date-matched No-FCI design: identical training rows & lags, simply dropping the trailing 'fci' column
                    des_nf = replace(
                        des,
                        X_train=des.X_train[:, :-1],
                        feature_names=des.feature_names[:-1],
                        x_live=des.x_live[:-1],
                    )
                    designs_full.append(des)
                    designs_nofci.append(des_nf)

                if sum(d.n_train_pairs for d in designs_full) < BACKTEST_MIN_POOLED_PAIRS or len(designs_full) < 6:
                    continue

                fit_full = fit_joint_l1_panel_qr(designs_full, taus=GAR_TAUS, max_workers=max_workers)
                fit_nofci = fit_joint_l1_panel_qr(designs_nofci, taus=GAR_TAUS, max_workers=max_workers)

                # Strict publication-lag cutoff for causal conformal calibration: latest GDP date visible at as_of_w
                pub_cutoff = min(max(d.train_target_dates) for d in designs_full)
                off_gar = compute_causal_conformal_offsets(err_pool_gar, pub_cutoff, GAR_TAUS)
                off_nf = compute_causal_conformal_offsets(err_pool_nf, pub_cutoff, GAR_TAUS)

                for des in designs_full:
                    iso = des.country_iso
                    y_act = actuals[(iso, des.target_transform)][des.target_date]
                    suff = (
                        "FULL"
                        if (des.n_train_pairs >= LIVE_MIN_TRAIN_PAIRS and des.fci_coverage >= LIVE_MIN_FCI_COVERAGE)
                        else "PRIOR_DOMINATED"
                    )
                    is_covid = bool(COVID_START <= pd.Timestamp(des.target_date) <= COVID_END)

                    # Primary GAR_HIERARCHICAL (raw + causal conformal offset -> CFG rearrangement)
                    qraw_g_uncal = fit_full.predictions[iso]["q_raw"]
                    qraw_g, qs_g = apply_conformal_and_rearrange(qraw_g_uncal, des.sigma_y, off_gar, GAR_TAUS)

                    qraw_nf_uncal = fit_nofci.predictions[iso]["q_raw"]
                    _, qs_nf = apply_conformal_and_rearrange(qraw_nf_uncal, des.sigma_y, off_nf, GAR_TAUS)

                    # Append non-COVID uncalibrated standardized errors to pool (ONLY visible once target_date <= pub_cutoff!)
                    if woq == 13 and not is_covid:
                        for tau in GAR_TAUS:
                            err_pool_gar[tau].append((des.target_date, (y_act - float(qraw_g_uncal[tau])) / des.sigma_y))
                            err_pool_nf[tau].append((des.target_date, (y_act - float(qraw_nf_uncal[tau])) / des.sigma_y))

                    if woq == 13:
                        oos_records.append(
                            {
                                "country_iso": iso,
                                "origin_date": orig_q,
                                "as_of_week_date": as_of_w,
                                "horizon_quarters": h,
                                "target_date": des.target_date,
                                "target_period_label": des.target_period_label,
                                "target_transform": des.target_transform,
                                "model_id": "GAR_HIERARCHICAL",
                                "estimation_kind": "PSEUDO_OOS",
                                "info_lag_g": des.info_lag_g,
                                "q05_raw": round(qraw_g[0.05], 4),
                                "q05": round(qs_g[0.05], 4),
                                "q10": round(qs_g[0.10], 4),
                                "q25": round(qs_g[0.25], 4),
                                "q50": round(qs_g[0.50], 4),
                                "q75": round(qs_g[0.75], 4),
                                "q90": round(qs_g[0.90], 4),
                                "gar_5pct": round(qs_g[0.05], 4),
                                "data_sufficiency_status": suff,
                            }
                        )

                    # Score all 5 models on identical (iso, origin, target, woq)
                    bench_map = _fit_benchmark_predictions(des, taus=GAR_TAUS)
                    all_models: dict[str, dict[float, float]] = {
                        "GAR_HIERARCHICAL": qs_g,
                        "BENCH_QR_NO_FCI": qs_nf,
                        **bench_map,
                    }
                    for mid, qmap in all_models.items():
                        q05 = float(qmap[0.05])
                        q10 = float(qmap[0.10])
                        q50 = float(qmap[0.50])
                        q90 = float(qmap[0.90]) if 0.90 in qmap else np.nan
                        y_std = (y_act - des.mu_y) / des.sigma_y
                        eval_rows.append(
                            {
                                "country_iso": iso,
                                "horizon_quarters": h,
                                "origin_date": orig_q,
                                "woq": woq,
                                "target_date": des.target_date,
                                "target_transform": des.target_transform,
                                "model_id": mid,
                                "is_covid": is_covid,
                                "suff": suff,
                                "y_act": y_act,
                                "sigma_y": des.sigma_y,
                                "mu_y": des.mu_y,
                                "q05": q05,
                                "q10": q10,
                                "q50": q50,
                                "q90": q90,
                                "q05_std": (q05 - des.mu_y) / des.sigma_y,
                                "hit": 1.0 if y_act <= q05 else 0.0,
                                "hit10": 1.0 if y_act <= q10 else 0.0,
                                "in80": (1.0 if q10 <= y_act <= q90 else 0.0) if np.isfinite(q90) else np.nan,
                                "pb05": float(pinball_loss(np.array([y_act]), np.array([q05]), 0.05)[0]),
                                "pb10": float(pinball_loss(np.array([y_act]), np.array([q10]), 0.10)[0]),
                                "pb50": float(pinball_loss(np.array([y_act]), np.array([q50]), 0.50)[0]),
                                "pb05_std": float(
                                    pinball_loss(np.array([y_std]), np.array([(q05 - des.mu_y) / des.sigma_y]), 0.05)[0]
                                ),
                                "pb10_std": float(
                                    pinball_loss(np.array([y_std]), np.array([(q10 - des.mu_y) / des.sigma_y]), 0.10)[0]
                                ),
                                "pb50_std": float(
                                    pinball_loss(np.array([y_std]), np.array([(q50 - des.mu_y) / des.sigma_y]), 0.50)[0]
                                ),
                            }
                        )

        # Save final live-ready causal conformal offset (using all realized targets <= cache.as_of_max_date)
        final_conformal_offsets[h] = compute_causal_conformal_offsets(
            err_pool_gar, cache.as_of_max_date, GAR_TAUS
        )

    metrics_rows = _aggregate_backtest_metrics(pd.DataFrame(eval_rows))
    return BacktestOutput(
        oos_records=oos_records,
        metrics_rows=metrics_rows,
        conformal_offsets=final_conformal_offsets,
    )


def _aggregate_backtest_metrics(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Aggregate per-country and pooled (`__POOLED__`) metrics across `FULL`, `EX_COVID`, and woq ablations."""
    if df.empty:
        return []

    out: list[dict[str, Any]] = []
    woqs_present = sorted(int(w) for w in df["woq"].unique())
    for woq_val in woqs_present:
        base_df = df[df["woq"] == woq_val].copy()
        sample_specs = (
            [("FULL", base_df), ("EX_COVID", base_df[~base_df["is_covid"]])]
            if woq_val == 13
            else [(f"EX_COVID_W{woq_val}", base_df[~base_df["is_covid"]])]
        )

        for h in sorted(base_df["horizon_quarters"].unique()):
            for eval_sample, sample_df in sample_specs:
                s_df = sample_df[sample_df["horizon_quarters"] == h]
                if s_df.empty:
                    continue

                # Pre-extract benchmark pinball losses indexed by (country_iso, origin_date, target_date, woq)
                bench_pb: dict[str, pd.Series] = {}
                idx_cols = ["country_iso", "origin_date", "target_date", "woq"]
                for bm in ("BENCH_QR_NO_FCI", "BENCH_LOC_SHIFT", "BENCH_AR1_GAUSS", "BENCH_UNCOND"):
                    sub_b = s_df[s_df["model_id"] == bm].set_index(idx_cols)
                    bench_pb[bm] = sub_b["pb05"]

                # 1. Per-country metrics (emit full per-country breakdown on primary woq=13)
                country_qsr_lists: dict[str, dict[str, list[float]]] = {
                    mid: {"nofci": [], "loc": [], "ar1": [], "uncond": []}
                    for mid in s_df["model_id"].unique()
                }
                for (iso, mid), grp in s_df.groupby(["country_iso", "model_id"], sort=True):
                    n_eval = len(grp)
                    if n_eval < 8:
                        continue
                    n_hits = int(grp["hit"].sum())
                    cov05 = n_hits / n_eval
                    ci_lo, ci_hi = clopper_pearson_ci(n_hits, n_eval)
                    cov10 = float(grp["hit10"].mean())
                    cov80_vals = grp["in80"].dropna()
                    cov80 = float(cov80_vals.mean()) if not cov80_vals.empty else None

                    pb05 = float(grp["pb05"].mean())
                    pb10 = float(grp["pb10"].mean())
                    pb50 = float(grp["pb50"].mean())
                    qw = (0.95 ** 2 * pb05 + 0.90 ** 2 * pb10 + 0.50 ** 2 * pb50) / (
                        0.95 ** 2 + 0.90 ** 2 + 0.50 ** 2
                    )

                    g_idx = grp.set_index(idx_cols)
                    ratios: dict[str, float | None] = {}
                    for bkey, bm in (
                        ("nofci", "BENCH_QR_NO_FCI"),
                        ("loc", "BENCH_LOC_SHIFT"),
                        ("ar1", "BENCH_AR1_GAUSS"),
                        ("uncond", "BENCH_UNCOND"),
                    ):
                        b_ser = bench_pb[bm].reindex(g_idx.index).dropna()
                        if not b_ser.empty and float(b_ser.mean()) > 1e-8:
                            m_ser = g_idx["pb05"].reindex(b_ser.index)
                            r = float(m_ser.mean() / b_ser.mean())
                            ratios[bkey] = round(r, 4)
                            if r > 0:
                                country_qsr_lists[mid][bkey].append(r)
                        else:
                            ratios[bkey] = None

                    if woq_val != 13:
                        continue

                    m_by_t = grp.groupby("target_date")["pb05"].mean()
                    nf_sub = s_df[(s_df["model_id"] == "BENCH_QR_NO_FCI") & (s_df["country_iso"] == iso)]
                    ar_sub = s_df[(s_df["model_id"] == "BENCH_AR1_GAUSS") & (s_df["country_iso"] == iso)]
                    dm_nf = time_clustered_dm_pval(
                        m_by_t,
                        nf_sub.groupby("target_date")["pb05"].mean(),
                        horizon_quarters=int(h),
                    )
                    dm_ar1 = time_clustered_dm_pval(
                        m_by_t,
                        ar_sub.groupby("target_date")["pb05"].mean(),
                        horizon_quarters=int(h),
                    )

                    out.append(
                        {
                            "country_iso": str(iso),
                            "horizon_quarters": int(h),
                            "model_id": str(mid),
                            "eval_sample": eval_sample,
                            "target_transform": str(grp["target_transform"].iloc[0]),
                            "n_eval_origins": n_eval,
                            "n_hits_q05": n_hits,
                            "emp_cov_q05": round(cov05, 4),
                            "cov_ci_low_q05": ci_lo,
                            "cov_ci_high_q05": ci_hi,
                            "emp_cov_q10": round(cov10, 4),
                            "emp_cov_80": round(cov80, 4) if cov80 is not None else None,
                            "pinball_q05": round(pb05, 4),
                            "pinball_q10": round(pb10, 4),
                            "pinball_q50": round(pb50, 4),
                            "tail_qw_crps": round(qw, 4),
                            "qsr_q05_vs_nofci": ratios["nofci"],
                            "qsr_q05_vs_locshift": ratios["loc"],
                            "qsr_q05_vs_ar1": ratios["ar1"],
                            "qsr_q05_vs_uncond": ratios["uncond"],
                            "dm_pval_vs_nofci": dm_nf,
                            "dm_pval_vs_ar1": dm_ar1,
                            "dq_pooled_pval": None,
                        }
                    )

                # 2. Pooled (__POOLED__) row with consistent standardized pinball & time-clustered HAC CI
                for mid, grp in s_df.groupby("model_id", sort=True):
                    n_eval = len(grp)
                    n_hits = int(grp["hit"].sum())
                    q_hit_ser = grp.groupby("target_date")["hit"].mean().sort_index()
                    q_hit = q_hit_ser.to_numpy(dtype=float)
                    cov05 = n_hits / max(n_eval, 1)
                    q_mean = float(np.mean(q_hit)) if len(q_hit) > 0 else cov05
                    se_q = hac_mean_se(q_hit, max_lag=max(int(h) - 1, 1))
                    if np.isfinite(se_q):
                        ci_lo = round(float(np.clip(q_mean - 1.96 * se_q, 0.0, 1.0)), 4)
                        ci_hi = round(float(np.clip(q_mean + 1.96 * se_q, 0.0, 1.0)), 4)
                    else:
                        ci_lo, ci_hi = clopper_pearson_ci(n_hits, n_eval)

                    pb05_std = float(grp["pb05_std"].mean())
                    pb10_std = float(grp["pb10_std"].mean())
                    pb50_std = float(grp["pb50_std"].mean())
                    cov10 = float(grp["hit10"].mean())
                    cov80_vals = grp["in80"].dropna()
                    cov80 = float(cov80_vals.mean()) if not cov80_vals.empty else None

                    def _gmean(xs: list[float]) -> float | None:
                        return round(float(np.exp(np.mean(np.log(xs)))), 4) if xs else None

                    q_m_std = grp.groupby("target_date")["pb05_std"].mean()
                    q_nf_std = s_df[s_df["model_id"] == "BENCH_QR_NO_FCI"].groupby("target_date")["pb05_std"].mean()
                    q_ar_std = s_df[s_df["model_id"] == "BENCH_AR1_GAUSS"].groupby("target_date")["pb05_std"].mean()
                    dm_nf_p = time_clustered_dm_pval(q_m_std, q_nf_std, horizon_quarters=int(h))
                    dm_ar_p = time_clustered_dm_pval(q_m_std, q_ar_std, horizon_quarters=int(h))
                    dq_p = pooled_time_clustered_dq_pval(grp, tau=0.05, horizon_quarters=int(h))

                    out.append(
                        {
                            "country_iso": "__POOLED__",
                            "horizon_quarters": int(h),
                            "model_id": str(mid),
                            "eval_sample": eval_sample,
                            "target_transform": "STANDARDIZED",
                            "n_eval_origins": n_eval,
                            "n_hits_q05": n_hits,
                            "emp_cov_q05": round(cov05, 4),
                            "cov_ci_low_q05": ci_lo,
                            "cov_ci_high_q05": ci_hi,
                            "emp_cov_q10": round(cov10, 4),
                            "emp_cov_80": round(cov80, 4) if cov80 is not None else None,
                            "pinball_q05": round(pb05_std, 4),
                            "pinball_q10": round(pb10_std, 4),
                            "pinball_q50": round(pb50_std, 4),
                            "tail_qw_crps": None,
                            "qsr_q05_vs_nofci": _gmean(country_qsr_lists[mid]["nofci"]),
                            "qsr_q05_vs_locshift": _gmean(country_qsr_lists[mid]["loc"]),
                            "qsr_q05_vs_ar1": _gmean(country_qsr_lists[mid]["ar1"]),
                            "qsr_q05_vs_uncond": _gmean(country_qsr_lists[mid]["uncond"]),
                            "dm_pval_vs_nofci": dm_nf_p,
                            "dm_pval_vs_ar1": dm_ar_p,
                            "dq_pooled_pval": dq_p,
                        }
                    )

    return out
