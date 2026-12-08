"""Daily Sovereign 10-Year Term Premium Engine (5-Factor ACM & 3-Factor Affine Nelson-Siegel).

Model specification:
- `ACM_5F` (`USA`, `GBR`, `DEU`): 5-factor Adrian-Crump-Moench (2013, JFE) linear-regression affine term
  structure model estimated on 5 principal components of daily zero-coupon yields (3M-10Y) from official
  central-bank Svensson weights (FRB GSW, Bundesbank BBSIS) or official VRP zero-coupon curves (BoE GLC).
- `NS_3F` (`EA20`, `FRA`, `JPN`, `CAN`, `CHE`, `AUS`, `NOR`): 3-factor Arbitrage-Free / Dynamic
  Nelson-Siegel affine decomposition estimated on daily fixed-tau (tau = 1.65 yr) Level, Slope, and
  Curvature factors.
- Physical P-measure VAR(1) dynamics apply analytical Pope (1990) small-sample persistence bias correction
  with Kilian (1998) stationarity step-down and drift centering so 10-year expected short-rate paths
  remain economically well-behaved across both 37-year and shorter 8-10 year sovereign samples.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy.interpolate import CubicSpline

from econwatch.config import Settings, get_settings
from econwatch.db.connection import connect_warehouse

ACM_5F_COUNTRIES: frozenset[str] = frozenset({"USA", "GBR", "DEU"})
CONTINUOUS_COMPOUNDED_PROVIDERS: frozenset[str] = frozenset({"FRB_GSW"})
FIXED_NS_TAU: float = 1.65
RETURN_MATURITIES_MONTHS: tuple[int, ...] = (6, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120)
MONTHLY_GRID_YEARS: np.ndarray = np.arange(1, 121, dtype=float) / 12.0
QUARTERLY_COL_INDICES: np.ndarray = np.arange(2, 120, 3)  # 3M, 6M, ..., 120M (40 maturities)


@dataclass
class TermPremiumSeriesResult:
    country_iso: str
    curve_type: str
    model_id: str  # 'ACM_5F' | 'NS_3F'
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
    """Run 3-step Adrian-Crump-Moench affine regression and evaluate daily 10Y term premia.

    Parameters
    ----------
    grid_yields_cc:
        Array of shape `(T_days, 120)` containing continuously compounded decimal zero-coupon yields
        for monthly maturities `m = 1, 2, ..., 120` months (`1/12` yr to `10.0` yr).
    factors_daily:
        Array of shape `(T_days, K)` containing daily pricing factors (`K=5` PCA factors for `ACM_5F`
        or `K=3` fixed-tau Nelson-Siegel factors for `NS_3F`).
    """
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

    # Standardize daily pricing factors across the full sample (affine pricing is basis-invariant)
    f_mean = factors_daily.mean(axis=0)
    f_std = np.maximum(factors_daily.std(axis=0), 1e-6)
    X_all = (factors_daily - f_mean) / f_std

    # Continuously compounded log zero-coupon bond prices p_t^{(n)} = -(n/12) * y_t^{(n)}
    P_all = -grid_yields_cc * MONTHLY_GRID_YEARS[None, :]  # (T_days, 120)
    r1_all = -P_all[:, 0]  # 1-month short log rate r_t = (1/12) * y_t^{(1)}

    # Short-rate equation r_t = delta_0 + delta_1' X_t
    Z_short = np.column_stack([np.ones(T_days), X_all])
    d_hat = np.linalg.lstsq(Z_short, r1_all, rcond=None)[0]
    delta_0 = float(d_hat[0])
    delta_1 = d_hat[1:]

    # Step 1: Monthly physical P-VAR(1) X_{t+1} = mu + Phi X_t + v_{t+1}
    X_t = X_all[idx_t]
    X_tp1 = X_all[idx_tp1]
    Z_var = np.column_stack([np.ones(T_m), X_t])
    B_var = np.linalg.lstsq(Z_var, X_tp1, rcond=None)[0]
    mu_ols = B_var[0]
    Phi_ols = B_var[1:].T
    V_hat = X_tp1 - (mu_ols[None, :] + X_t @ Phi_ols.T)
    Sigma = (V_hat.T @ V_hat) / max(T_m - K - 1, 1)

    # Sample-length-aware stationarity cap prevents 8-10Y single-cycle samples from becoming random walks
    eig_cap_p = 0.988 if T_m < 180 else 0.993
    Phi_p = pope_bias_correct_var1(Phi_ols, Sigma, T_m, max_eig=eig_cap_p)
    # Center unconditional P-mean at full-sample factor mean (0 in standardized X_all)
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
    B_mat = D_rx[1 : 1 + K, :].T  # (J, K)
    C_mat = D_rx[1 + K :, :].T    # (J, K)

    # Step 3: Cross-sectional regression for market prices of risk (lambda_0, Lambda_1)
    quad_vec = np.array([float(B_mat[j] @ Sigma @ B_mat[j]) + sigma2 for j in range(J)], dtype=float)
    lambda_0 = np.linalg.lstsq(B_mat, a_vec + 0.5 * quad_vec, rcond=None)[0]
    Lambda_1 = np.linalg.lstsq(B_mat, C_mat, rcond=None)[0]

    # Risk-neutral Q dynamics (mu_q, Phi_q) price the observed yield cross-section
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

    # Evaluate daily 10Y fitted yield, expectations-hypothesis short-rate path, and term premium
    y10_fit_cc = -(A_q[120] + X_all @ B_q[120]) / 10.0
    y10_eh_cc = -(A_p[120] + X_all @ B_p[120]) / 10.0

    y10_fit_pct = _from_cc_decimal_to_pct(y10_fit_cc, continuous_compounded=continuous_compounded_input)
    y10_eh_pct = _from_cc_decimal_to_pct(y10_eh_cc, continuous_compounded=continuous_compounded_input)
    if y10_observed_raw_pct is not None:
        y10_obs_pct = np.asarray(y10_observed_raw_pct, dtype=float)
    else:
        y10_obs_pct = _from_cc_decimal_to_pct(
            grid_yields_cc[:, 119], continuous_compounded=continuous_compounded_input
        )

    tp10_pct = y10_fit_pct - y10_eh_pct
    tp10_bps = tp10_pct * 100.0
    fit_rmse_bps = float(np.sqrt(np.mean((y10_obs_pct - y10_fit_pct) ** 2)) * 100.0)

    if not (np.all(np.isfinite(tp10_pct)) and np.all(np.isfinite(y10_eh_pct))):
        return None

    return TermPremiumSeriesResult(
        country_iso=country_iso,
        curve_type=curve_type,
        model_id=model_id,
        n_factors=K,
        dates=dates,
        y10_observed_pct=y10_obs_pct,
        y10_fitted_pct=y10_fit_pct,
        y10_expected_rate_pct=y10_eh_pct,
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
    m = MONTHLY_GRID_YEARS[None, :]  # (1, 120)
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
    tau: float = FIXED_NS_TAU,
) -> tuple[list[date], np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized daily fixed-tau 3-factor Nelson-Siegel extraction across 0-10Y sovereign curve points."""
    groups: dict[tuple[float, ...], list[tuple[date, list[float], float | None]]] = {}
    for odt in sorted(by_date_tenors):
        # Fit 3-factor NS on the <=10Y curve segment being decomposed so 20Y-30Y ultra-long convexity
        # does not pull the 10Y fitted yield away from observed 10Y (fallback to <=30Y if <4 tenors <=10.5Y).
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
    H_grid = ns3_design_matrix(MONTHLY_GRID_YEARS, tau=tau)  # (120, 3)

    rows_acc: list[tuple[date, np.ndarray, np.ndarray, float]] = []
    for ts_tuple, entries in groups.items():
        ts_arr = np.array(ts_tuple, dtype=float)
        H_obs = ns3_design_matrix(ts_arr, tau=tau)  # (M, 3)
        proj = np.linalg.solve(H_obs.T @ H_obs + reg, H_obs.T)  # (3, M)
        raw_mat = np.array([vals for _, vals, _ in entries], dtype=float)  # (G, M)
        cc_mat = _to_cc_decimal(raw_mat, continuous_compounded=continuous_compounded)
        B3_group = cc_mat @ proj.T  # (G, 3)
        grid_cc = B3_group @ H_grid.T  # (G, 120)
        ns_y10_pct = _from_cc_decimal_to_pct(grid_cc[:, 119], continuous_compounded=continuous_compounded)
        for i, (odt, _, exact_10) in enumerate(entries):
            y10_val = float(exact_10) if exact_10 is not None else float(ns_y10_pct[i])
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


def estimate_and_persist_term_premia(
    settings: Settings | None = None,
    *,
    countries_filter: set[str] | None = None,
) -> dict[str, TermPremiumSeriesResult]:
    """Estimate daily 10Y term premia for all supported nominal G10 curves and persist to DuckDB."""
    cfg = settings or get_settings()
    results: dict[str, TermPremiumSeriesResult] = {}

    with connect_warehouse(cfg, read_only=False) as conn:
        isos_rows = conn.execute(
            """
            SELECT DISTINCT country_iso
            FROM yield_curves
            WHERE curve_type IN ('NOMINAL_ZERO', 'BENCHMARK_PAR')
            ORDER BY country_iso
            """
        ).fetchall()
        target_isos = [
            r[0] for r in isos_rows if (not countries_filter or r[0] in countries_filter)
        ]

        for iso in target_isos:
            is_acm = iso in ACM_5F_COUNTRIES
            res_tp: TermPremiumSeriesResult | None = None

            # Check official central-bank daily Svensson parameters first for ACM_5F (USA, DEU)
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
                # Pull raw daily curve points (OFFICIAL_ZERO_COUPON preferred over OFFICIAL_BENCHMARK per date)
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
                        by_dt, continuous_compounded=is_cc, tau=FIXED_NS_TAU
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
            sample_start = res_tp.dates[0]
            sample_n = len(res_tp.dates)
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
                    "fit_rmse_bps": [round(res_tp.fit_rmse_bps, 3)] * sample_n,
                    "sample_start_date": [sample_start] * sample_n,
                    "sample_obs_days": [sample_n] * sample_n,
                }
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
                            term_premium_10y_pct, term_premium_10y_bps, fit_rmse_bps,
                            sample_start_date, sample_obs_days, updated_at
                        )
                        SELECT
                            country_iso, curve_type, obs_date, model_id, n_factors,
                            y10_observed_pct, y10_fitted_pct, y10_expected_rate_pct,
                            term_premium_10y_pct, term_premium_10y_bps, fit_rmse_bps,
                            sample_start_date, sample_obs_days, CURRENT_TIMESTAMP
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

    return results


def summarize_term_premium_rows(tp_rows: list[tuple[Any, ...]]) -> dict[str, Any] | None:
    """Build latest daily 10Y term premium summary + 1M/1Y deltas and 5Y Z-score from DuckDB rows."""
    if not tp_rows:
        return None
    # tp_rows tuple order:
    # (obs_date, model_id, n_factors, y10_obs, y10_fit, y10_eh, tp_pct, tp_bps, fit_rmse, sample_start, sample_days)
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

    model_label = "5-Factor ACM" if model_id == "ACM_5F" else "3-Factor Nelson-Siegel"
    return {
        "supported": True,
        "modelId": model_id,
        "modelLabel": model_label,
        "nFactors": n_factors,
        "asOfDate": last_dt.isoformat(),
        "termPremium10yPct": round(tp_pct, 3),
        "termPremium10yBps": round(tp_bps, 1),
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
