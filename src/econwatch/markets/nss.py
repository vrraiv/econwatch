"""Nelson-Siegel-Svensson (NSS) yield curve evaluation, variable-projection calibration, and analytics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

STANDARD_GRID_TENORS: tuple[float, ...] = (
    0.25,
    0.5,
    1.0,
    2.0,
    3.0,
    5.0,
    7.0,
    10.0,
    15.0,
    20.0,
    30.0,
)


@dataclass(slots=True)
class NSSParams:
    beta0: float
    beta1: float
    beta2: float
    beta3: float
    tau1: float
    tau2: float
    fit_rmse_bps: float
    param_source: str  # 'OFFICIAL_CENTRAL_BANK' | 'ECONWATCH_NSS_FIT'


@dataclass(slots=True)
class CurveMetrics:
    y02: float | None
    y05: float | None
    y10: float | None
    y30: float | None
    slope_2s10s_bps: float | None
    slope_5s30s_bps: float | None
    fly_2s5s10s_bps: float | None
    carry_roll_3m_10y_bps: float | None


def _svensson_design_matrix(tenors: np.ndarray, tau1: float, tau2: float) -> np.ndarray:
    """Build (N, 4) linear basis matrix [1, f1(m/tau1), f2(m/tau1), f2(m/tau2)] for Svensson."""
    m = np.maximum(np.asarray(tenors, dtype=float), 1e-6)
    x1 = m / max(tau1, 1e-4)
    x2 = m / max(tau2, 1e-4)
    e1 = np.exp(-x1)
    e2 = np.exp(-x2)
    f1 = (1.0 - e1) / x1
    f2 = f1 - e1
    f3 = (1.0 - e2) / x2 - e2
    return np.column_stack([np.ones_like(m), f1, f2, f3])


def eval_svensson_zero(tenors: np.ndarray | list[float], params: NSSParams) -> np.ndarray:
    """Evaluate Svensson zero-coupon spot yields (%) at requested maturities in years."""
    X = _svensson_design_matrix(np.asarray(tenors, dtype=float), params.tau1, params.tau2)
    beta = np.array([params.beta0, params.beta1, params.beta2, params.beta3], dtype=float)
    return X @ beta


def eval_svensson_forward(tenors: np.ndarray | list[float], params: NSSParams) -> np.ndarray:
    """Evaluate Svensson instantaneous forward yields (%) at requested maturities in years."""
    m = np.maximum(np.asarray(tenors, dtype=float), 1e-6)
    e1 = np.exp(-m / max(params.tau1, 1e-4))
    e2 = np.exp(-m / max(params.tau2, 1e-4))
    return (
        params.beta0
        + params.beta1 * e1
        + params.beta2 * (m / max(params.tau1, 1e-4)) * e1
        + params.beta3 * (m / max(params.tau2, 1e-4)) * e2
    )


def fit_nss_curve(
    tenors: list[float] | np.ndarray,
    yields: list[float] | np.ndarray,
) -> NSSParams | None:
    """Calibrate Nelson-Siegel-Svensson (or 3-factor Nelson-Siegel when <5 tenors) via variable projection.

    Variable projection solves the 4 linear beta parameters analytically inside a 2D Nelder-Mead
    search over (tau1, tau2), making calibration both globally robust and millisecond-fast.
    """
    t_arr = np.asarray(tenors, dtype=float)
    y_arr = np.asarray(yields, dtype=float)
    mask = np.isfinite(t_arr) & np.isfinite(y_arr) & (t_arr > 0.0)
    t_arr = t_arr[mask]
    y_arr = y_arr[mask]

    if len(t_arr) < 3:
        return None

    use_svensson = len(t_arr) >= 6
    ridge = 1e-6

    def solve_betas(tau1: float, tau2: float) -> tuple[np.ndarray, float]:
        if use_svensson:
            X = _svensson_design_matrix(t_arr, tau1, tau2)
            # Light Tikhonov regularization prevents collinear blowup when tau1 ~ tau2
            reg = np.diag([0.0, ridge, ridge, ridge])
            beta = np.linalg.solve(X.T @ X + reg, X.T @ y_arr)
            pred = X @ beta
        else:
            X = _svensson_design_matrix(t_arr, tau1, tau2)[:, :3]
            reg = np.diag([0.0, ridge, ridge])
            b3 = np.linalg.solve(X.T @ X + reg, X.T @ y_arr)
            beta = np.array([b3[0], b3[1], b3[2], 0.0], dtype=float)
            pred = X @ b3
        rmse = float(np.sqrt(np.mean((y_arr - pred) ** 2)))
        return beta, rmse

    best_rmse = float("inf")
    best_taus = (1.5, 6.0)

    # Coarse multi-start grid search over decay factors
    tau1_grid = (0.4, 1.0, 2.0, 3.5)
    tau2_grid = (2.5, 5.5, 10.0, 16.0) if use_svensson else (6.0,)
    for t1 in tau1_grid:
        for t2 in tau2_grid:
            if use_svensson and abs(t2 - t1) < 0.4:
                continue
            _, rmse = solve_betas(t1, t2)
            if rmse < best_rmse:
                best_rmse = rmse
                best_taus = (t1, t2)

    if use_svensson:
        def obj(p: np.ndarray) -> float:
            t1, t2 = float(p[0]), float(p[1])
            if t1 < 0.15 or t1 > 10.0 or t2 < 0.5 or t2 > 30.0 or abs(t2 - t1) < 0.25:
                return 1e6
            _, r = solve_betas(t1, t2)
            return r

        opt = minimize(obj, np.array(best_taus, dtype=float), method="Nelder-Mead", options={"maxiter": 120})
        t1_opt, t2_opt = float(opt.x[0]), float(opt.x[1])
        if 0.15 <= t1_opt <= 10.0 and 0.5 <= t2_opt <= 30.0 and abs(t2_opt - t1_opt) >= 0.25:
            best_taus = (t1_opt, t2_opt)
    else:
        def obj1(p: np.ndarray) -> float:
            t1 = float(p[0])
            if t1 < 0.2 or t1 > 12.0:
                return 1e6
            _, r = solve_betas(t1, 6.0)
            return r

        opt = minimize(obj1, np.array([best_taus[0]], dtype=float), method="Nelder-Mead", options={"maxiter": 80})
        if 0.2 <= float(opt.x[0]) <= 12.0:
            best_taus = (float(opt.x[0]), 6.0)

    betas, final_rmse = solve_betas(best_taus[0], best_taus[1])
    return NSSParams(
        beta0=round(float(betas[0]), 6),
        beta1=round(float(betas[1]), 6),
        beta2=round(float(betas[2]), 6),
        beta3=round(float(betas[3]), 6),
        tau1=round(float(best_taus[0]), 5),
        tau2=round(float(best_taus[1]), 5),
        fit_rmse_bps=round(final_rmse * 100.0, 2),
        param_source="ECONWATCH_NSS_FIT",
    )


def compute_curve_metrics(
    tenor_map: dict[float, float],
    params: NSSParams | None = None,
) -> CurveMetrics:
    """Compute standard sovereign curve points (2Y/5Y/10Y/30Y), spreads, butterfly, and 3M carry+roll."""
    if not tenor_map:
        return CurveMetrics(None, None, None, None, None, None, None, None)

    max_obs_tenor = max(tenor_map.keys())
    min_obs_tenor = min(tenor_map.keys())

    def get_tenor(target: float) -> float | None:
        # Exact match within 0.05Y
        for t, y in tenor_map.items():
            if abs(t - target) <= 0.05:
                return round(float(y), 4)
        # Allow NSS interpolation within observed maturity span (plus modest 0.5Y edge)
        if params is not None and (min_obs_tenor - 0.5) <= target <= (max_obs_tenor + 1.0):
            val = float(eval_svensson_zero([target], params)[0])
            if np.isfinite(val):
                return round(val, 4)
        return None

    y02 = get_tenor(2.0)
    y05 = get_tenor(5.0)
    y10 = get_tenor(10.0)
    y30 = get_tenor(30.0) if max_obs_tenor >= 20.0 else None

    s_2s10s = round((y10 - y02) * 100.0, 1) if (y10 is not None and y02 is not None) else None
    s_5s30s = round((y30 - y05) * 100.0, 1) if (y30 is not None and y05 is not None) else None
    fly = (
        round((2.0 * y05 - y02 - y10) * 100.0, 1)
        if (y02 is not None and y05 is not None and y10 is not None)
        else None
    )

    # 3M Carry + Roll-Down on 10Y zero-coupon point (requires smooth NSS curve and <=2Y short anchor)
    carry_roll: float | None = None
    if params is not None and y10 is not None and max_obs_tenor >= 9.5:
        pts = eval_svensson_zero([0.25, 9.75, 10.0], params)
        y_short, y_975, y_1000 = float(pts[0]), float(pts[1]), float(pts[2])
        if all(np.isfinite(x) for x in (y_short, y_975, y_1000)):
            carry_3m = 0.25 * (y_1000 - y_short)
            rolldown_3m = 9.75 * (y_1000 - y_975)
            carry_roll = round((carry_3m + rolldown_3m) * 100.0, 1)

    return CurveMetrics(
        y02=y02,
        y05=y05,
        y10=y10,
        y30=y30,
        slope_2s10s_bps=s_2s10s,
        slope_5s30s_bps=s_5s30s,
        fly_2s5s10s_bps=fly,
        carry_roll_3m_10y_bps=carry_roll,
    )
