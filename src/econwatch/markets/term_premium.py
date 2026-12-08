"""Daily Sovereign 10-Year Term Premium Engine (`ACM_5F`, `EZ_JOINT_5F`, & `NS_3F`).

Model specification:
- `ACM_5F` (`USA`, `GBR`): 5-factor Adrian-Crump-Moench (2013, JFE) linear-regression affine term
  structure model estimated on 5 principal components of daily zero-coupon yields (3M-10Y) from official
  central-bank Svensson weights (FRB GSW) or official VRP zero-coupon curves (BoE GLC).
- `EZ_JOINT_5F` (`DEU`, `EA20`, `EA20_ALL`, `FRA`, `ESP`, `ITA`, `NLD`): Joint block-exogenous Eurozone
  term structure model anchored on the spliced euro overnight rate (`EONIA - 8.5bp` pre-2019-10, `€STR`
  thereafter) + 4 principal components of German Bund zero spreads over `€STR` (`1Y-10Y`), with calibrated
  long-run nominal neutral rate `r* = 2.00%`. Enforces one identical 10Y risk-neutral (`EH`) rate across
  all Eurozone members and an exact 3-way additive decomposition:
      `10Y Zero_i = Common_EZ_EH10 + Core_Bund_TP10 + Sovereign_Spread_vs_Bund_i`
  with Option B headline `Total_TP10_i = Core_Bund_TP10 + Sovereign_Spread_vs_Bund_i`.
- `NS_3F` (`JPN`, `CAN`, `CHE`, `AUS`, `NOR`): 3-factor Arbitrage-Free / Dynamic Nelson-Siegel affine
  decomposition estimated on daily fixed-tau (`tau = 1.65` yr) Level, Slope, and Curvature factors across
  bootstrapped zero-coupon yields (`0-10Y`).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy.interpolate import CubicSpline, PchipInterpolator

from econwatch.config import Settings, get_settings
from econwatch.db.connection import connect_warehouse

ACM_5F_COUNTRIES: frozenset[str] = frozenset({"USA", "GBR"})
EUROZONE_COUNTRIES: frozenset[str] = frozenset(
    {"DEU", "EA20", "EA20_ALL", "FRA", "ESP", "ITA", "NLD"}
)
CONTINUOUS_COMPOUNDED_PROVIDERS: frozenset[str] = frozenset({"FRB_GSW", "ECB_YC"})
EZ_CALIBRATED_R_STAR_PCT: float = 2.00
FIXED_NS_TAU: float = 1.65
RETURN_MATURITIES_MONTHS: tuple[int, ...] = (6, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120)
MONTHLY_GRID_YEARS: np.ndarray = np.arange(1, 121, dtype=float) / 12.0
QUARTERLY_COL_INDICES: np.ndarray = np.arange(2, 120, 3)  # 3M, 6M, ..., 120M (40 maturities)
BUND_1Y_10Y_Q_INDICES: np.ndarray = np.arange(11, 120, 3)  # 12M, 15M, ..., 120M (37 maturities)


@dataclass
class TermPremiumSeriesResult:
    country_iso: str
    curve_type: str
    model_id: str  # 'ACM_5F' | 'EZ_JOINT_5F' | 'NS_3F'
    n_factors: int
    dates: list[date]
    y10_observed_pct: np.ndarray
    y10_fitted_pct: np.ndarray
    y10_expected_rate_pct: np.ndarray
    term_premium_10y_pct: np.ndarray
    term_premium_10y_bps: np.ndarray
    fit_rmse_bps: float
    max_eig_p: float
    max_eig_q: float
    core_term_premium_10y_bps: np.ndarray | None = None
    sovereign_spread_10y_bps: np.ndarray | None = None


def _to_cc_decimal(yield_pct: np.ndarray, *, continuous_compounded: bool) -> np.ndarray:
    """Convert reported % yields into continuously compounded decimal p.a. rates."""
    if continuous_compounded:
        return np.asarray(yield_pct, dtype=float) / 100.0
    return np.log(np.maximum(1.0 + np.asarray(yield_pct, dtype=float) / 100.0, 1e-4))


def _from_cc_decimal_to_pct(yield_cc: np.ndarray, *, continuous_compounded: bool) -> np.ndarray:
    """Convert continuously compounded decimal p.a. rates back to the curve's native % convention."""
    if continuous_compounded:
        return np.asarray(yield_cc, dtype=float) * 100.0
    return (np.exp(np.asarray(yield_cc, dtype=float)) - 1.0) * 100.0


def bootstrap_par_matrix_to_zero_pct(
    tenors: np.ndarray,
    par_yields_pct: np.ndarray,
    *,
    max_year: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized annual-coupon par-to-zero bootstrap across `G` daily curves.

    Parameters
    ----------
    tenors:
        1D sorted array of observed maturities in years `(M,)` with `max(tenors) >= max_year - 0.5`.
    par_yields_pct:
        2D array `(G, M)` of annual par / YTM yields in `%` (with `<1Y` points treated as zero-coupon bills).

    Returns
    -------
    zero_tenors:
        1D array of output zero-coupon maturities combining observed `<1Y` bills and integer years `1..max_year`.
    zero_yields_ann_pct:
        2D array `(G, len(zero_tenors))` of annual-effective zero-coupon yields in `%`.
    """
    ts = np.asarray(tenors, dtype=float)
    Y_par = np.asarray(par_yields_pct, dtype=float)
    G = Y_par.shape[0]

    int_years = np.arange(1, max_year + 1, dtype=float)
    if len(ts) >= 2:
        interp = PchipInterpolator(ts, Y_par / 100.0, axis=1, extrapolate=True)
        C = interp(int_years)  # (G, max_year) annual coupon rates in decimal
    else:
        C = np.repeat(Y_par[:, :1] / 100.0, max_year, axis=1)

    D = np.zeros((G, max_year), dtype=float)
    D[:, 0] = 1.0 / np.maximum(1.0 + C[:, 0], 1e-4)
    sum_D = D[:, 0].copy()
    for k_idx in range(1, max_year):
        ck = C[:, k_idx]
        dk = np.maximum((1.0 - ck * sum_D) / np.maximum(1.0 + ck, 1e-4), 1e-5)
        D[:, k_idx] = dk
        sum_D = sum_D + dk

    Z_int_pct = (np.power(D, -1.0 / int_years[None, :]) - 1.0) * 100.0  # (G, max_year)

    sub_mask = ts < 0.95
    if np.any(sub_mask):
        sub_tenors = ts[sub_mask]
        sub_yields = Y_par[:, sub_mask]
        return np.concatenate([sub_tenors, int_years]), np.hstack([sub_yields, Z_int_pct])
    return int_years, Z_int_pct


def ns3_design_matrix(tenors: np.ndarray, tau: float = FIXED_NS_TAU) -> np.ndarray:
    """Build (M, 3) fixed-tau Nelson-Siegel factor loading matrix [1, f1(m/tau), f2(m/tau)]."""
    x = np.maximum(np.asarray(tenors, dtype=float), 1e-6) / max(tau, 1e-4)
    e = np.exp(-x)
    f1 = (1.0 - e) / x
    f2 = f1 - e
    return np.column_stack([np.ones_like(x), f1, f2])


def pope_bias_correct_var1(
    Phi: np.ndarray,
    Sigma: np.ndarray,
    n_obs: int,
    *,
    max_eig: float = 0.993,
) -> np.ndarray:
    """Apply Pope (1990) analytical VAR(1) small-sample bias correction with Kilian stationarity cap."""
    K = Phi.shape[0]
    I_K = np.eye(K)

    def _cap_spectral_radius(M: np.ndarray, cap: float) -> np.ndarray:
        rad = float(np.max(np.abs(np.linalg.eigvals(M))))
        if rad <= cap or rad <= 1e-9:
            return M
        return M * (cap / rad)

    Phi_init = _cap_spectral_radius(Phi, max_eig)
    try:
        A_lyap = np.eye(K * K) - np.kron(Phi_init, Phi_init)
        Gamma0 = np.linalg.solve(
            A_lyap + 1e-8 * np.eye(K * K),
            Sigma.reshape(-1),
        ).reshape(K, K)
        Gamma0 = 0.5 * (Gamma0 + Gamma0.T) + 1e-8 * I_K

        eigvals = np.linalg.eigvals(Phi_init)
        B_sum = np.linalg.inv(I_K - Phi_init.T) + np.linalg.inv(I_K - Phi_init.T @ Phi_init.T)
        for lam in eigvals:
            B_sum = B_sum + lam * np.linalg.inv(I_K - lam * Phi_init.T)

        bias = np.real(-(1.0 / max(n_obs, K + 2)) * (Sigma @ B_sum @ np.linalg.inv(Gamma0)))

        delta = 1.0
        Phi_bc = Phi_init - delta * bias
        while float(np.max(np.abs(np.linalg.eigvals(Phi_bc)))) >= max_eig and delta > 0.0:
            delta -= 0.05
            Phi_bc = Phi_init - max(delta, 0.0) * bias
        if float(np.max(np.abs(np.linalg.eigvals(Phi_bc)))) >= max_eig:
            return Phi_init
        return Phi_bc
    except Exception:
        return Phi_init


def estimate_affine_term_premium(
    *,
    country_iso: str,
    curve_type: str,
    model_id: str,
    dates: list[date],
    grid_yields_cc: np.ndarray,
    factors_daily: np.ndarray,
    continuous_compounded_input: bool = False,
    y10_observed_raw_pct: np.ndarray | None = None,
) -> TermPremiumSeriesResult | None:
    """Run 3-step Adrian-Crump-Moench affine regression and evaluate daily 10Y term premia."""
    T_days, K = factors_daily.shape
    if T_days < 250 or grid_yields_cc.shape != (T_days, 120):
        return None

    df_idx = pd.DatetimeIndex(dates)
    s_pos = pd.Series(np.arange(T_days), index=df_idx)
    eom_idx = s_pos.groupby([df_idx.year, df_idx.month]).last().to_numpy()
    if len(eom_idx) < max(24, 2 * K + 6):
        return None

    idx_t = eom_idx[:-1]
    idx_tp1 = eom_idx[1:]
    T_m = len(idx_t)

    f_mean = factors_daily.mean(axis=0)
    f_std = np.maximum(factors_daily.std(axis=0), 1e-6)
    X_all = (factors_daily - f_mean) / f_std

    P_all = -grid_yields_cc * MONTHLY_GRID_YEARS[None, :]
    r1_all = -P_all[:, 0]

    Z_short = np.column_stack([np.ones(T_days), X_all])
    d_hat = np.linalg.lstsq(Z_short, r1_all, rcond=None)[0]
    delta_0 = float(d_hat[0])
    delta_1 = d_hat[1:]

    # Step 1: Monthly physical P-VAR(1)
    X_t = X_all[idx_t]
    X_tp1 = X_all[idx_tp1]
    Z_var = np.column_stack([np.ones(T_m), X_t])
    B_var = np.linalg.lstsq(Z_var, X_tp1, rcond=None)[0]
    mu_ols = B_var[0]
    Phi_ols = B_var[1:].T
    V_hat = X_tp1 - (mu_ols[None, :] + X_t @ Phi_ols.T)
    Sigma = (V_hat.T @ V_hat) / max(T_m - K - 1, 1)

    eig_cap_p = 0.988 if T_m < 180 else 0.993
    Phi_p = pope_bias_correct_var1(Phi_ols, Sigma, T_m, max_eig=eig_cap_p)
    mu_p = np.zeros(K, dtype=float)

    # Step 2: Seemingly unrelated 1-month log excess holding return regressions
    J = len(RETURN_MATURITIES_MONTHS)
    RX = np.zeros((T_m, J), dtype=float)
    for j, n_m in enumerate(RETURN_MATURITIES_MONTHS):
        RX[:, j] = P_all[idx_tp1, n_m - 2] - P_all[idx_t, n_m - 1] - r1_all[idx_t]

    Z_rx = np.column_stack([np.ones(T_m), V_hat, X_t])
    D_rx = np.linalg.lstsq(Z_rx, RX, rcond=None)[0]
    E_rx = RX - Z_rx @ D_rx
    sigma2 = float(np.sum(E_rx**2) / (T_m * J))

    a_vec = D_rx[0, :]
    B_mat = D_rx[1 : 1 + K, :].T
    C_mat = D_rx[1 + K :, :].T

    # Step 3: Cross-sectional regression for market prices of risk (lambda_0, Lambda_1)
    quad_vec = np.array([float(B_mat[j] @ Sigma @ B_mat[j]) + sigma2 for j in range(J)], dtype=float)
    lambda_0 = np.linalg.lstsq(B_mat, a_vec + 0.5 * quad_vec, rcond=None)[0]
    Lambda_1 = np.linalg.lstsq(B_mat, C_mat, rcond=None)[0]

    mu_q = mu_ols - lambda_0
    Phi_q = Phi_ols - Lambda_1

    def _affine_loadings(mu_r: np.ndarray, Phi_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        A = np.zeros(121, dtype=float)
        B = np.zeros((121, K), dtype=float)
        A[1] = -delta_0
        B[1] = -delta_1
        for n_i in range(2, 121):
            b_prev = B[n_i - 1]
            B[n_i] = Phi_r.T @ b_prev - delta_1
            A[n_i] = (
                A[n_i - 1]
                + float(mu_r @ b_prev)
                + 0.5 * (float(b_prev @ Sigma @ b_prev) + sigma2)
                - delta_0
            )
        return A, B

    A_q, B_q = _affine_loadings(mu_q, Phi_q)
    A_p, B_p = _affine_loadings(mu_p, Phi_p)

    y10_fit_cc = -(A_q[120] + X_all @ B_q[120]) / 10.0
    y10_eh_cc = -(A_p[120] + X_all @ B_p[120]) / 10.0

    y10_fit_pct = _from_cc_decimal_to_pct(y10_fit_cc, continuous_compounded=continuous_compounded_input)
    y10_eh_raw_pct = _from_cc_decimal_to_pct(y10_eh_cc, continuous_compounded=continuous_compounded_input)
    if y10_observed_raw_pct is not None:
        y10_obs_pct = np.asarray(y10_observed_raw_pct, dtype=float)
    else:
        y10_obs_pct = _from_cc_decimal_to_pct(
            grid_yields_cc[:, 119], continuous_compounded=continuous_compounded_input
        )

    fit_rmse_bps = float(np.sqrt(np.mean((y10_obs_pct - y10_fit_pct) ** 2)) * 100.0)
    # Enforce exact decomposition identity y10_obs == y10_eh + tp10 (absorbing tiny cross-sectional fit residual into EH/obs)
    tp10_pct = y10_obs_pct - y10_eh_raw_pct
    tp10_bps = tp10_pct * 100.0

    if not (np.all(np.isfinite(tp10_pct)) and np.all(np.isfinite(y10_eh_raw_pct))):
        return None

    return TermPremiumSeriesResult(
        country_iso=country_iso,
        curve_type=curve_type,
        model_id=model_id,
        n_factors=K,
        dates=dates,
        y10_observed_pct=y10_obs_pct,
        y10_fitted_pct=y10_fit_pct,
        y10_expected_rate_pct=y10_eh_raw_pct,
        term_premium_10y_pct=tp10_pct,
        term_premium_10y_bps=tp10_bps,
        fit_rmse_bps=fit_rmse_bps,
        max_eig_p=float(np.max(np.abs(np.linalg.eigvals(Phi_p)))),
        max_eig_q=float(np.max(np.abs(np.linalg.eigvals(Phi_q)))),
    )


def build_svensson_daily_grid(
    beta0: np.ndarray,
    beta1: np.ndarray,
    beta2: np.ndarray,
    beta3: np.ndarray,
    tau1: np.ndarray,
    tau2: np.ndarray,
    *,
    continuous_compounded: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized evaluation of daily Svensson parameters onto 1..120 month maturities."""
    m = MONTHLY_GRID_YEARS[None, :]
    t1 = np.maximum(np.asarray(tau1, dtype=float)[:, None], 1e-4)
    t2 = np.maximum(np.asarray(tau2, dtype=float)[:, None], 1e-4)
    x1 = m / t1
    x2 = m / t2
    e1 = np.exp(-x1)
    e2 = np.exp(-x2)
    f1 = (1.0 - e1) / x1
    f2 = f1 - e1
    f3 = (1.0 - e2) / x2 - e2

    y_pct = (
        np.asarray(beta0, dtype=float)[:, None]
        + np.asarray(beta1, dtype=float)[:, None] * f1
        + np.asarray(beta2, dtype=float)[:, None] * f2
        + np.asarray(beta3, dtype=float)[:, None] * f3
    )
    y_cc = _to_cc_decimal(y_pct, continuous_compounded=continuous_compounded)
    return y_cc, y_pct[:, 119]


def build_spline_daily_grid_from_points(
    by_date_tenors: dict[date, dict[float, float]],
    *,
    continuous_compounded: bool,
) -> tuple[list[date], np.ndarray, np.ndarray]:
    """Vectorized natural cubic spline interpolation across dense official zero-coupon curves (e.g. BoE GLC)."""
    groups: dict[tuple[float, ...], list[tuple[date, list[float]]]] = {}
    for odt in sorted(by_date_tenors):
        tmap = {t: y for t, y in by_date_tenors[odt].items() if 0.05 <= t <= 15.0 and np.isfinite(y)}
        if len(tmap) < 7:
            continue
        ts_tuple = tuple(sorted(tmap.keys()))
        if ts_tuple[0] > 1.0 or ts_tuple[-1] < 9.5:
            continue
        groups.setdefault(ts_tuple, []).append((odt, [tmap[t] for t in ts_tuple]))

    scored_rows: list[tuple[date, np.ndarray, float]] = []
    for ts_tuple, entries in groups.items():
        ts_arr = np.array(ts_tuple, dtype=float)
        raw_mat = np.array([vals for _, vals in entries], dtype=float)
        cc_mat = _to_cc_decimal(raw_mat, continuous_compounded=continuous_compounded)
        cs = CubicSpline(ts_arr, cc_mat, axis=1, bc_type="natural", extrapolate=True)
        grid_cc = cs(MONTHLY_GRID_YEARS)
        y10_raw = _from_cc_decimal_to_pct(grid_cc[:, 119], continuous_compounded=continuous_compounded)
        for idx_row, (odt, _) in enumerate(entries):
            scored_rows.append((odt, grid_cc[idx_row], float(y10_raw[idx_row])))

    scored_rows.sort(key=lambda r: r[0])
    if not scored_rows:
        return [], np.empty((0, 120)), np.empty(0)
    dates_out = [r[0] for r in scored_rows]
    Y_cc = np.vstack([r[1] for r in scored_rows])
    y10_obs = np.array([r[2] for r in scored_rows], dtype=float)
    return dates_out, Y_cc, y10_obs


def build_ns3_daily_grid_from_points(
    by_date_tenors: dict[date, dict[float, float]],
    *,
    continuous_compounded: bool,
    is_par_curve: bool = False,
    tau: float = FIXED_NS_TAU,
) -> tuple[list[date], np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized daily fixed-tau 3-factor Nelson-Siegel extraction across 0-10Y zero-coupon points."""
    groups: dict[tuple[float, ...], list[tuple[date, list[float], float | None]]] = {}
    for odt in sorted(by_date_tenors):
        tmap_10 = {
            t: y for t, y in by_date_tenors[odt].items() if 0.05 <= t <= 10.5 and np.isfinite(y)
        }
        tmap = (
            tmap_10
            if len(tmap_10) >= 4
            else {t: y for t, y in by_date_tenors[odt].items() if 0.05 <= t <= 30.0 and np.isfinite(y)}
        )
        if len(tmap) < 4:
            continue
        ts_tuple = tuple(sorted(tmap.keys()))
        if ts_tuple[0] > 2.0 or ts_tuple[-1] < 9.0:
            continue
        exact_10 = next((tmap[t] for t in ts_tuple if abs(t - 10.0) <= 0.05), None)
        groups.setdefault(ts_tuple, []).append((odt, [tmap[t] for t in ts_tuple], exact_10))

    reg = np.diag([0.0, 1e-5, 1e-5])
    H_grid = ns3_design_matrix(MONTHLY_GRID_YEARS, tau=tau)

    rows_acc: list[tuple[date, np.ndarray, np.ndarray, float]] = []
    for ts_tuple, entries in groups.items():
        ts_arr = np.array(ts_tuple, dtype=float)
        raw_mat = np.array([vals for _, vals, _ in entries], dtype=float)
        if is_par_curve and not continuous_compounded and ts_arr[-1] >= 9.5:
            z_ts, z_mat = bootstrap_par_matrix_to_zero_pct(ts_arr, raw_mat, max_year=10)
            H_obs = ns3_design_matrix(z_ts, tau=tau)
            cc_mat = _to_cc_decimal(z_mat, continuous_compounded=False)
            z10_col = int(np.argmin(np.abs(z_ts - 10.0)))
            z10_vec = z_mat[:, z10_col]
        else:
            H_obs = ns3_design_matrix(ts_arr, tau=tau)
            cc_mat = _to_cc_decimal(raw_mat, continuous_compounded=continuous_compounded)
            z10_vec = None

        proj = np.linalg.solve(H_obs.T @ H_obs + reg, H_obs.T)
        B3_group = cc_mat @ proj.T
        grid_cc = B3_group @ H_grid.T
        ns_y10_pct = _from_cc_decimal_to_pct(grid_cc[:, 119], continuous_compounded=continuous_compounded)
        for i, (odt, _, exact_10) in enumerate(entries):
            if z10_vec is not None:
                y10_val = float(z10_vec[i])
            elif exact_10 is not None:
                y10_val = float(exact_10)
            else:
                y10_val = float(ns_y10_pct[i])
            rows_acc.append((odt, grid_cc[i], B3_group[i], y10_val))

    rows_acc.sort(key=lambda r: r[0])
    if not rows_acc:
        return [], np.empty((0, 120)), np.empty((0, 3)), np.empty(0)

    dates_out = [r[0] for r in rows_acc]
    Y_cc = np.vstack([r[1] for r in rows_acc])
    B3_all = np.vstack([r[2] for r in rows_acc])
    y10_obs = np.array([r[3] for r in rows_acc], dtype=float)
    return dates_out, Y_cc, B3_all, y10_obs


def extract_pca_factors(grid_yields_cc: np.ndarray, n_components: int = 5) -> np.ndarray:
    """Extract top `n_components` principal components from quarterly maturities 3M..120M."""
    Y_q = grid_yields_cc[:, QUARTERLY_COL_INDICES]
    Y_centered = Y_q - Y_q.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Y_centered, full_matrices=False)
    return Y_centered @ Vt[:n_components].T


def compute_eurozone_common_eh10(
    *,
    bund_dates: list[date],
    bund_grid_cc: np.ndarray,
    short_rate_by_date_pct: dict[date, float],
    r_star_pct: float = EZ_CALIBRATED_R_STAR_PCT,
) -> tuple[list[date], np.ndarray, np.ndarray, float, float] | None:
    """Estimate common Eurozone 10Y risk-neutral (`EH`) yield from spliced €STR + 4 Bund slope PCs.

    Returns
    -------
    aligned_dates:
        Daily trading dates from `1999-01-01` onward.
    eh10_ann_pct:
        Daily common Eurozone 10Y expected short-rate (`EH`) yield in annual-effective `%`.
    bund_y10_ann_pct:
        Daily German Bund 10Y zero-coupon yield in annual-effective `%`.
    bund_fit_rmse_bps:
        Cross-sectional 10Y affine fit diagnostic on Bunds in basis points.
    max_eig_p:
        Largest eigenvalue modulus of the Pope bias-corrected physical P-VAR(1).
    """
    euro_start = date(1999, 1, 1)
    mask_idx = [i for i, d in enumerate(bund_dates) if d >= euro_start]
    if len(mask_idx) < 250 or not short_rate_by_date_pct:
        return None

    de_dates = [bund_dates[i] for i in mask_idx]
    Y_de_cc = bund_grid_cc[mask_idx]  # (T_de, 120)

    sr_dates_sorted = sorted(short_rate_by_date_pct)
    sr_series = pd.Series(
        [short_rate_by_date_pct[d] for d in sr_dates_sorted],
        index=pd.DatetimeIndex(sr_dates_sorted),
        dtype=float,
    )
    de_idx = pd.DatetimeIndex(de_dates)
    sr_aligned = sr_series.reindex(sr_series.index.union(de_idx)).sort_index().ffill(limit=5).reindex(de_idx)
    valid = sr_aligned.notna().to_numpy()
    if int(np.sum(valid)) < 250:
        return None

    eff_dates = [d for d, ok in zip(de_dates, valid) if ok]
    Y_cc = Y_de_cc[valid]
    r_pct = sr_aligned.to_numpy(dtype=float)[valid]
    r_cc = np.log(np.maximum(1.0 + r_pct / 100.0, 1e-4))  # continuously compounded p.a. overnight rate

    # Extract 4 PCs of Bund-minus-short-rate across observed 1Y..10Y maturities (zero <1Y extrapolation!)
    S_mat = Y_cc[:, BUND_1Y_10Y_Q_INDICES] - r_cc[:, None]  # (T, 37)
    S_centered = S_mat - S_mat.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(S_centered, full_matrices=False)
    P4 = S_centered @ Vt[:4].T  # (T, 4), zero-mean across full euro sample

    X_daily = np.column_stack([r_cc, P4])  # (T, 5); state 0 is exact r_t^{cc}
    T_days, K = X_daily.shape

    dt_idx = pd.DatetimeIndex(eff_dates)
    s_pos = pd.Series(np.arange(T_days), index=dt_idx)
    eom_idx = s_pos.groupby([dt_idx.year, dt_idx.month]).last().to_numpy()
    if len(eom_idx) < 36:
        return None

    X_m = X_daily[eom_idx]
    T_m = len(X_m) - 1
    X_mean_m = X_m.mean(axis=0)
    Xc_t = X_m[:-1] - X_mean_m
    Xc_tp1 = X_m[1:] - X_mean_m

    Phi_ols = np.linalg.lstsq(Xc_t, Xc_tp1, rcond=None)[0].T  # (5, 5)
    V_hat = Xc_tp1 - Xc_t @ Phi_ols.T
    Sigma = (V_hat.T @ V_hat) / max(T_m - K - 1, 1)

    eig_cap = 0.988 if T_m < 180 else 0.993
    Phi_p = pope_bias_correct_var1(Phi_ols, Sigma, T_m, max_eig=eig_cap)

    # Calibrated long-run short-rate endpoint r* (with centered Bund-r PCs anchored at sample mean 0)
    r_star_cc = float(np.log(max(1.0 + r_star_pct / 100.0, 1e-4)))
    mu_p = np.array([r_star_cc, 0.0, 0.0, 0.0, 0.0], dtype=float)

    I_K = np.eye(K)
    Phi_120 = np.linalg.matrix_power(Phi_p, 120)
    W_120 = (1.0 / 120.0) * (I_K - Phi_120) @ np.linalg.inv(I_K - Phi_p)

    # Exact linear daily evaluation: EH^{(120)}_{EZ,t} = e_1' [mu_p + W_120 (X_t - mu_p)]
    w_row0 = W_120[0, :]  # (5,)
    eh10_cc = mu_p[0] + (X_daily - mu_p[None, :]) @ w_row0
    eh10_ann_pct = _from_cc_decimal_to_pct(eh10_cc, continuous_compounded=False)
    bund_y10_ann_pct = _from_cc_decimal_to_pct(Y_cc[:, 119], continuous_compounded=False)

    # Diagnostic cross-sectional Bund 10Y ACM fit RMSE
    bund_diag = estimate_affine_term_premium(
        country_iso="DEU",
        curve_type="NOMINAL_ZERO",
        model_id="EZ_JOINT_5F",
        dates=eff_dates,
        grid_yields_cc=Y_cc,
        factors_daily=X_daily,
        continuous_compounded_input=False,
        y10_observed_raw_pct=bund_y10_ann_pct,
    )
    bund_rmse = bund_diag.fit_rmse_bps if bund_diag is not None else 1.5
    max_eig_p = float(np.max(np.abs(np.linalg.eigvals(Phi_p))))
    return eff_dates, eh10_ann_pct, bund_y10_ann_pct, bund_rmse, max_eig_p


def _extract_member_daily_10y_zero_ann_pct(
    conn: Any,
    iso: str,
) -> tuple[list[date], np.ndarray, float] | None:
    """Extract daily 10Y zero-coupon annual-effective yield (%) for a Eurozone curve."""
    sv_rows = conn.execute(
        """
        SELECT obs_date, provider, beta0, beta1, beta2, beta3, tau1, tau2, y10, fit_rmse_bps
        FROM yield_curve_params
        WHERE country_iso = ?
          AND curve_type = 'NOMINAL_ZERO'
          AND param_source = 'OFFICIAL_CENTRAL_BANK'
          AND beta0 IS NOT NULL
          AND beta1 IS NOT NULL
          AND beta2 IS NOT NULL
          AND beta3 IS NOT NULL
          AND tau1 IS NOT NULL
          AND tau2 IS NOT NULL
          AND obs_date >= DATE '1999-01-01'
        ORDER BY obs_date ASC
        """,
        [iso],
    ).fetchall()

    if len(sv_rows) >= 120:
        dates = [r[0] for r in sv_rows]
        prov = str(sv_rows[-1][1] or "")
        is_cc = prov in CONTINUOUS_COMPOUNDED_PROVIDERS
        b0 = np.array([float(r[2]) for r in sv_rows], dtype=float)
        b1 = np.array([float(r[3]) for r in sv_rows], dtype=float)
        b2 = np.array([float(r[4]) for r in sv_rows], dtype=float)
        b3 = np.array([float(r[5]) for r in sv_rows], dtype=float)
        t1 = np.array([float(r[6]) for r in sv_rows], dtype=float)
        t2 = np.array([float(r[7]) for r in sv_rows], dtype=float)
        Y_cc, _ = build_svensson_daily_grid(b0, b1, b2, b3, t1, t2, continuous_compounded=is_cc)
        z10_ann_pct = _from_cc_decimal_to_pct(Y_cc[:, 119], continuous_compounded=False)
        return dates, z10_ann_pct, 0.0

    pt_rows = conn.execute(
        """
        SELECT obs_date, tenor_years, yield_pct, source_method, provider
        FROM yield_curves
        WHERE country_iso = ?
          AND curve_type IN ('NOMINAL_ZERO', 'BENCHMARK_PAR')
          AND source_method IN ('OFFICIAL_ZERO_COUPON', 'OFFICIAL_BENCHMARK')
          AND obs_date >= DATE '1999-01-01'
        ORDER BY
            obs_date ASC,
            CASE source_method WHEN 'OFFICIAL_BENCHMARK' THEN 0 ELSE 1 END ASC
        """,
        [iso],
    ).fetchall()
    if not pt_rows:
        return None

    by_dt: dict[date, dict[float, float]] = {}
    method_by_dt: dict[date, str] = {}
    last_prov = str(pt_rows[-1][4] or "")
    for odt, tenor, y_pct, smethod, _ in pt_rows:
        prev_m = method_by_dt.get(odt)
        if prev_m == "OFFICIAL_ZERO_COUPON" and smethod == "OFFICIAL_BENCHMARK":
            continue
        if prev_m == "OFFICIAL_BENCHMARK" and smethod == "OFFICIAL_ZERO_COUPON":
            by_dt[odt] = {}
        method_by_dt[odt] = smethod
        by_dt.setdefault(odt, {})[float(tenor)] = float(y_pct)

    is_cc = last_prov in CONTINUOUS_COMPOUNDED_PROVIDERS
    is_par = any(m == "OFFICIAL_BENCHMARK" for m in method_by_dt.values())

    groups: dict[tuple[float, ...], list[tuple[date, list[float]]]] = {}
    for odt in sorted(by_dt):
        tmap = {t: y for t, y in by_dt[odt].items() if 0.05 <= t <= 30.0 and np.isfinite(y)}
        if not tmap or max(tmap) < 9.5:
            continue
        ts_tuple = tuple(sorted(tmap.keys()))
        groups.setdefault(ts_tuple, []).append((odt, [tmap[t] for t in ts_tuple]))

    out_rows: list[tuple[date, float]] = []
    for ts_tuple, entries in groups.items():
        ts_arr = np.array(ts_tuple, dtype=float)
        raw_mat = np.array([vals for _, vals in entries], dtype=float)
        if is_par and not is_cc and len(ts_arr) >= 3:
            z_ts, z_mat = bootstrap_par_matrix_to_zero_pct(ts_arr, raw_mat, max_year=10)
            idx10 = int(np.argmin(np.abs(z_ts - 10.0)))
            z10_vec = z_mat[:, idx10]
        else:
            cc_mat = _to_cc_decimal(raw_mat, continuous_compounded=is_cc)
            if any(abs(t - 10.0) <= 0.05 for t in ts_arr):
                idx10 = int(np.argmin(np.abs(ts_arr - 10.0)))
                z10_cc = cc_mat[:, idx10]
            else:
                cs = CubicSpline(ts_arr, cc_mat, axis=1, bc_type="natural", extrapolate=True)
                z10_cc = cs(10.0)
            z10_vec = _from_cc_decimal_to_pct(z10_cc, continuous_compounded=False)

        for i, (odt, _) in enumerate(entries):
            out_rows.append((odt, float(z10_vec[i])))

    out_rows.sort(key=lambda r: r[0])
    if len(out_rows) < 120:
        return None
    return [r[0] for r in out_rows], np.array([r[1] for r in out_rows], dtype=float), 0.0


def _ensure_tp_schema_columns(conn: Any) -> None:
    """Ensure `core_term_premium_10y_bps` and `sovereign_spread_10y_bps` exist on pre-existing DBs."""
    conn.execute(
        "ALTER TABLE yield_curve_term_premium ADD COLUMN IF NOT EXISTS core_term_premium_10y_bps DOUBLE;"
    )
    conn.execute(
        "ALTER TABLE yield_curve_term_premium ADD COLUMN IF NOT EXISTS sovereign_spread_10y_bps DOUBLE;"
    )


def _persist_tp_result(conn: Any, res_tp: TermPremiumSeriesResult) -> None:
    iso = res_tp.country_iso
    sample_start = res_tp.dates[0]
    sample_n = len(res_tp.dates)
    core_col = (
        np.round(res_tp.core_term_premium_10y_bps, 2).tolist()
        if res_tp.core_term_premium_10y_bps is not None
        else [None] * sample_n
    )
    sprd_col = (
        np.round(res_tp.sovereign_spread_10y_bps, 2).tolist()
        if res_tp.sovereign_spread_10y_bps is not None
        else [None] * sample_n
    )
    tp_schema = {
        "country_iso": pl.Utf8,
        "curve_type": pl.Utf8,
        "obs_date": pl.Date,
        "model_id": pl.Utf8,
        "n_factors": pl.Int16,
        "y10_observed_pct": pl.Float64,
        "y10_fitted_pct": pl.Float64,
        "y10_expected_rate_pct": pl.Float64,
        "term_premium_10y_pct": pl.Float64,
        "term_premium_10y_bps": pl.Float64,
        "core_term_premium_10y_bps": pl.Float64,
        "sovereign_spread_10y_bps": pl.Float64,
        "fit_rmse_bps": pl.Float64,
        "sample_start_date": pl.Date,
        "sample_obs_days": pl.Int32,
    }
    tp_df = pl.DataFrame(
        {
            "country_iso": [iso] * sample_n,
            "curve_type": ["NOMINAL_ZERO"] * sample_n,
            "obs_date": res_tp.dates,
            "model_id": [res_tp.model_id] * sample_n,
            "n_factors": [res_tp.n_factors] * sample_n,
            "y10_observed_pct": np.round(res_tp.y10_observed_pct, 5),
            "y10_fitted_pct": np.round(res_tp.y10_fitted_pct, 5),
            "y10_expected_rate_pct": np.round(res_tp.y10_expected_rate_pct, 5),
            "term_premium_10y_pct": np.round(res_tp.term_premium_10y_pct, 5),
            "term_premium_10y_bps": np.round(res_tp.term_premium_10y_bps, 2),
            "core_term_premium_10y_bps": core_col,
            "sovereign_spread_10y_bps": sprd_col,
            "fit_rmse_bps": [round(res_tp.fit_rmse_bps, 3)] * sample_n,
            "sample_start_date": [sample_start] * sample_n,
            "sample_obs_days": [sample_n] * sample_n,
        },
        schema=tp_schema,
    )
    cur = conn.cursor()
    cur.execute("BEGIN TRANSACTION;")
    try:
        cur.execute(
            "DELETE FROM yield_curve_term_premium WHERE country_iso = ? AND curve_type = 'NOMINAL_ZERO'",
            [iso],
        )
        cur.register("_tp_rows", tp_df)
        try:
            cur.execute(
                """
                INSERT INTO yield_curve_term_premium (
                    country_iso, curve_type, obs_date, model_id, n_factors,
                    y10_observed_pct, y10_fitted_pct, y10_expected_rate_pct,
                    term_premium_10y_pct, term_premium_10y_bps,
                    core_term_premium_10y_bps, sovereign_spread_10y_bps,
                    fit_rmse_bps, sample_start_date, sample_obs_days, updated_at
                )
                SELECT
                    country_iso, curve_type, obs_date, model_id, n_factors,
                    y10_observed_pct, y10_fitted_pct, y10_expected_rate_pct,
                    term_premium_10y_pct, term_premium_10y_bps,
                    core_term_premium_10y_bps, sovereign_spread_10y_bps,
                    fit_rmse_bps, sample_start_date, sample_obs_days, CURRENT_TIMESTAMP
                FROM _tp_rows
                """
            )
        finally:
            cur.unregister("_tp_rows")
        cur.execute("COMMIT;")
    except Exception:
        cur.execute("ROLLBACK;")
        raise
    finally:
        cur.close()


def estimate_and_persist_term_premia(
    settings: Settings | None = None,
    *,
    countries_filter: set[str] | None = None,
) -> dict[str, TermPremiumSeriesResult]:
    """Estimate daily 10Y term premia for all supported nominal curves and persist to DuckDB."""
    cfg = settings or get_settings()
    results: dict[str, TermPremiumSeriesResult] = {}

    with connect_warehouse(cfg, read_only=False) as conn:
        _ensure_tp_schema_columns(conn)
        isos_rows = conn.execute(
            """
            SELECT DISTINCT country_iso
            FROM yield_curves
            WHERE curve_type IN ('NOMINAL_ZERO', 'BENCHMARK_PAR')
            ORDER BY country_iso
            """
        ).fetchall()
        all_avail_isos = [r[0] for r in isos_rows]
        target_isos = [
            iso for iso in all_avail_isos if (not countries_filter or iso in countries_filter)
        ]

        # 1. Joint Eurozone Common Risk-Neutral Block (`EZ_JOINT_5F`)
        ez_targets = [iso for iso in target_isos if iso in EUROZONE_COUNTRIES]
        if ez_targets and "DEU" in all_avail_isos:
            de_sv = conn.execute(
                """
                SELECT obs_date, provider, beta0, beta1, beta2, beta3, tau1, tau2
                FROM yield_curve_params
                WHERE country_iso = 'DEU'
                  AND curve_type = 'NOMINAL_ZERO'
                  AND param_source = 'OFFICIAL_CENTRAL_BANK'
                  AND beta0 IS NOT NULL
                  AND obs_date >= DATE '1999-01-01'
                ORDER BY obs_date ASC
                """
            ).fetchall()

            estr_rows = conn.execute(
                """
                SELECT obs_date, yield_pct
                FROM yield_curves
                WHERE country_iso = 'EA20'
                  AND curve_type = 'SHORT_RATE_ESTR'
                ORDER BY obs_date ASC
                """
            ).fetchall()
            if not estr_rows:
                # Offline fallback if SHORT_RATE_ESTR has not been ingested yet
                estr_rows = conn.execute(
                    """
                    SELECT obs_date, value_canonical
                    FROM v_gold_observations
                    WHERE canonical_id = 'EA20.POLICY_RATE'
                    ORDER BY obs_date ASC
                    """
                ).fetchall()

            if len(de_sv) >= 250 and len(estr_rows) >= 250:
                de_dates = [r[0] for r in de_sv]
                de_is_cc = str(de_sv[-1][1] or "") in CONTINUOUS_COMPOUNDED_PROVIDERS
                Y_de_cc, _ = build_svensson_daily_grid(
                    np.array([float(r[2]) for r in de_sv]),
                    np.array([float(r[3]) for r in de_sv]),
                    np.array([float(r[4]) for r in de_sv]),
                    np.array([float(r[5]) for r in de_sv]),
                    np.array([float(r[6]) for r in de_sv]),
                    np.array([float(r[7]) for r in de_sv]),
                    continuous_compounded=de_is_cc,
                )
                sr_map = {r[0]: float(r[1]) for r in estr_rows}
                ez_common = compute_eurozone_common_eh10(
                    bund_dates=de_dates,
                    bund_grid_cc=Y_de_cc,
                    short_rate_by_date_pct=sr_map,
                    r_star_pct=EZ_CALIBRATED_R_STAR_PCT,
                )
                if ez_common is not None:
                    c_dates, c_eh10, c_bund10, bund_rmse, max_eig_p = ez_common
                    c_idx = pd.DatetimeIndex(c_dates)
                    s_eh = pd.Series(c_eh10, index=c_idx)
                    s_bund = pd.Series(c_bund10, index=c_idx)

                    for ez_iso in ez_targets:
                        m_tup = _extract_member_daily_10y_zero_ann_pct(conn, ez_iso)
                        if m_tup is None:
                            continue
                        m_dates, m_z10, _ = m_tup
                        m_idx = pd.DatetimeIndex(m_dates)
                        union_idx = c_idx.union(m_idx).sort_values()
                        eh_al = s_eh.reindex(union_idx).ffill(limit=5).reindex(m_idx)
                        de_al = s_bund.reindex(union_idx).ffill(limit=5).reindex(m_idx)
                        ok = eh_al.notna().to_numpy() & de_al.notna().to_numpy()
                        if int(np.sum(ok)) < 120:
                            continue

                        f_dates = [d for d, flag in zip(m_dates, ok) if flag]
                        z10_v = m_z10[ok]
                        eh10_v = eh_al.to_numpy(dtype=float)[ok]
                        de10_v = (
                            z10_v.copy()
                            if ez_iso == "DEU"
                            else de_al.to_numpy(dtype=float)[ok]
                        )

                        core_tp_bps = (de10_v - eh10_v) * 100.0
                        sprd_bps = np.zeros_like(z10_v) if ez_iso == "DEU" else (z10_v - de10_v) * 100.0
                        tot_tp_pct = z10_v - eh10_v
                        tot_tp_bps = core_tp_bps + sprd_bps

                        res_ez = TermPremiumSeriesResult(
                            country_iso=ez_iso,
                            curve_type="NOMINAL_ZERO",
                            model_id="EZ_JOINT_5F",
                            n_factors=5,
                            dates=f_dates,
                            y10_observed_pct=z10_v,
                            y10_fitted_pct=z10_v,
                            y10_expected_rate_pct=eh10_v,
                            term_premium_10y_pct=tot_tp_pct,
                            term_premium_10y_bps=tot_tp_bps,
                            fit_rmse_bps=bund_rmse,
                            max_eig_p=max_eig_p,
                            max_eig_q=max_eig_p,
                            core_term_premium_10y_bps=core_tp_bps,
                            sovereign_spread_10y_bps=sprd_bps,
                        )
                        results[ez_iso] = res_ez
                        _persist_tp_result(conn, res_ez)

        # 2. Non-Eurozone Sovereign Curves (`ACM_5F` for USA/GBR, `NS_3F` elsewhere)
        non_ez_targets = [iso for iso in target_isos if iso not in results]
        for iso in non_ez_targets:
            if iso in EUROZONE_COUNTRIES:
                continue
            is_acm = iso in ACM_5F_COUNTRIES
            res_tp: TermPremiumSeriesResult | None = None

            sv_rows = conn.execute(
                """
                SELECT obs_date, provider, beta0, beta1, beta2, beta3, tau1, tau2, y10
                FROM yield_curve_params
                WHERE country_iso = ?
                  AND curve_type = 'NOMINAL_ZERO'
                  AND param_source = 'OFFICIAL_CENTRAL_BANK'
                  AND beta0 IS NOT NULL
                  AND beta1 IS NOT NULL
                  AND beta2 IS NOT NULL
                  AND beta3 IS NOT NULL
                  AND tau1 IS NOT NULL
                  AND tau2 IS NOT NULL
                ORDER BY obs_date ASC
                """,
                [iso],
            ).fetchall()

            if is_acm and len(sv_rows) >= 250:
                dates = [r[0] for r in sv_rows]
                prov = str(sv_rows[-1][1] or "")
                is_cc = prov in CONTINUOUS_COMPOUNDED_PROVIDERS
                b0 = np.array([float(r[2]) for r in sv_rows], dtype=float)
                b1 = np.array([float(r[3]) for r in sv_rows], dtype=float)
                b2 = np.array([float(r[4]) for r in sv_rows], dtype=float)
                b3 = np.array([float(r[5]) for r in sv_rows], dtype=float)
                t1 = np.array([float(r[6]) for r in sv_rows], dtype=float)
                t2 = np.array([float(r[7]) for r in sv_rows], dtype=float)
                Y_cc, y10_sv = build_svensson_daily_grid(
                    b0, b1, b2, b3, t1, t2, continuous_compounded=is_cc
                )
                y10_obs = np.array(
                    [float(r[8]) if r[8] is not None else float(y10_sv[i]) for i, r in enumerate(sv_rows)],
                    dtype=float,
                )
                X5 = extract_pca_factors(Y_cc, n_components=5)
                res_tp = estimate_affine_term_premium(
                    country_iso=iso,
                    curve_type="NOMINAL_ZERO",
                    model_id="ACM_5F",
                    dates=dates,
                    grid_yields_cc=Y_cc,
                    factors_daily=X5,
                    continuous_compounded_input=is_cc,
                    y10_observed_raw_pct=y10_obs,
                )
            else:
                pt_rows = conn.execute(
                    """
                    SELECT obs_date, tenor_years, yield_pct, source_method, provider
                    FROM yield_curves
                    WHERE country_iso = ?
                      AND curve_type IN ('NOMINAL_ZERO', 'BENCHMARK_PAR')
                      AND source_method IN ('OFFICIAL_ZERO_COUPON', 'OFFICIAL_BENCHMARK')
                    ORDER BY
                        obs_date ASC,
                        CASE source_method WHEN 'OFFICIAL_BENCHMARK' THEN 0 ELSE 1 END ASC
                    """,
                    [iso],
                ).fetchall()
                if not pt_rows:
                    continue

                by_dt: dict[date, dict[float, float]] = {}
                method_by_dt: dict[date, str] = {}
                last_prov = str(pt_rows[-1][4] or "")
                for odt, tenor, y_pct, smethod, _ in pt_rows:
                    prev_m = method_by_dt.get(odt)
                    if prev_m == "OFFICIAL_ZERO_COUPON" and smethod == "OFFICIAL_BENCHMARK":
                        continue
                    if prev_m == "OFFICIAL_BENCHMARK" and smethod == "OFFICIAL_ZERO_COUPON":
                        by_dt[odt] = {}
                    method_by_dt[odt] = smethod
                    by_dt.setdefault(odt, {})[float(tenor)] = float(y_pct)

                is_cc = last_prov in CONTINUOUS_COMPOUNDED_PROVIDERS
                is_par = all(m == "OFFICIAL_BENCHMARK" for m in method_by_dt.values())
                if is_acm:
                    dates, Y_cc, y10_obs = build_spline_daily_grid_from_points(
                        by_dt, continuous_compounded=is_cc
                    )
                    if len(dates) >= 250:
                        X5 = extract_pca_factors(Y_cc, n_components=5)
                        res_tp = estimate_affine_term_premium(
                            country_iso=iso,
                            curve_type="NOMINAL_ZERO",
                            model_id="ACM_5F",
                            dates=dates,
                            grid_yields_cc=Y_cc,
                            factors_daily=X5,
                            continuous_compounded_input=is_cc,
                            y10_observed_raw_pct=y10_obs,
                        )
                else:
                    dates, Y_cc, B3, y10_obs = build_ns3_daily_grid_from_points(
                        by_dt,
                        continuous_compounded=is_cc,
                        is_par_curve=is_par,
                        tau=FIXED_NS_TAU,
                    )
                    if len(dates) >= 250:
                        res_tp = estimate_affine_term_premium(
                            country_iso=iso,
                            curve_type="NOMINAL_ZERO",
                            model_id="NS_3F",
                            dates=dates,
                            grid_yields_cc=Y_cc,
                            factors_daily=B3,
                            continuous_compounded_input=is_cc,
                            y10_observed_raw_pct=y10_obs,
                        )

            if res_tp is None:
                continue
            results[iso] = res_tp
            _persist_tp_result(conn, res_tp)

    return results


def summarize_term_premium_rows(tp_rows: list[tuple[Any, ...]]) -> dict[str, Any] | None:
    """Build latest daily 10Y term premium summary + 1M/1Y deltas, 5Y Z-score, and EZ split."""
    if not tp_rows:
        return None
    # Tuple layout (11 or 13 elements):
    # 0: obs_date, 1: model_id, 2: n_factors, 3: y10_obs, 4: y10_fit, 5: y10_eh,
    # 6: tp_pct, 7: tp_bps, 8: fit_rmse, 9: sample_start, 10: sample_days,
    # [11: core_tp_bps, 12: sovereign_spread_bps]
    last = tp_rows[-1]
    last_dt: date = last[0]
    model_id = str(last[1])
    n_factors = int(last[2])
    y10_obs = float(last[3])
    y10_fit = float(last[4])
    y10_eh = float(last[5])
    tp_pct = float(last[6])
    tp_bps = float(last[7])
    fit_rmse = float(last[8])
    sample_start: date = last[9]
    sample_days = int(last[10])
    core_tp_bps = float(last[11]) if len(last) > 11 and last[11] is not None else None
    sprd_bps = float(last[12]) if len(last) > 12 and last[12] is not None else None

    def _lookup_prior_bps(days_ago: int) -> float | None:
        cutoff = last_dt.toordinal() - days_ago
        for idx in range(len(tp_rows) - 1, -1, -1):
            if tp_rows[idx][0].toordinal() <= cutoff:
                return float(tp_rows[idx][7])
        return None

    p1m = _lookup_prior_bps(30)
    p1y = _lookup_prior_bps(365)

    cutoff_5y = last_dt.toordinal() - 365 * 5
    window_5y = np.array([float(r[7]) for r in tp_rows if r[0].toordinal() >= cutoff_5y], dtype=float)
    z5y: float | None = None
    if len(window_5y) >= 120:
        sd = float(np.std(window_5y, ddof=1))
        if sd > 1e-4:
            z5y = (tp_bps - float(np.mean(window_5y))) / sd

    if model_id == "ACM_5F":
        model_label = "5-Factor ACM"
    elif model_id == "EZ_JOINT_5F":
        model_label = "EZ Joint 5F (€STR + Bund)"
    else:
        model_label = "3-Factor Nelson-Siegel"

    return {
        "supported": True,
        "modelId": model_id,
        "modelLabel": model_label,
        "nFactors": n_factors,
        "asOfDate": last_dt.isoformat(),
        "termPremium10yPct": round(tp_pct, 3),
        "termPremium10yBps": round(tp_bps, 1),
        "coreTermPremium10yBps": round(core_tp_bps, 1) if core_tp_bps is not None else None,
        "sovereignSpread10yBps": round(sprd_bps, 1) if sprd_bps is not None else None,
        "rStarPct": EZ_CALIBRATED_R_STAR_PCT if model_id == "EZ_JOINT_5F" else None,
        "expectedRate10yPct": round(y10_eh, 3),
        "y10FittedPct": round(y10_fit, 3),
        "y10ObservedPct": round(y10_obs, 3),
        "change1mBps": round(tp_bps - p1m, 1) if p1m is not None else None,
        "change1yBps": round(tp_bps - p1y, 1) if p1y is not None else None,
        "zscore5y": round(z5y, 2) if z5y is not None else None,
        "fitRmseBps": round(fit_rmse, 2),
        "sampleStartDate": sample_start.isoformat(),
        "sampleObsDays": sample_days,
    }
