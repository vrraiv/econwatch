"""CFG monotone quantile rearrangement & Azzalini (1985) Skew-t density fitting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize
from scipy.stats import t as student_t

# 64-node Gauss-Legendre quadrature nodes/weights on [-1, 1] for fast vectorized skew-t CDF
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(64)
_GL_U = 0.5 * (_GL_NODES + 1.0)  # mapped to [0, 1]
_GL_W = 0.5 * _GL_WEIGHTS


def rearrange_quantiles(
    taus: tuple[float, ...] | list[float],
    q_raw: list[float] | np.ndarray,
    *,
    min_step: float = 0.01,
) -> np.ndarray:
    """Chernozhukov-Fernandez-Val-Galichon (2010) direct sorting rearrangement on estimated quantiles.

    Sorts the estimated quantile vector directly (no tail extrapolation beyond the estimated grid)
    and enforces a tiny `min_step` separation only when exact ties occur.
    """
    arr = np.sort(np.asarray(q_raw, dtype=float).copy())
    for i in range(1, len(arr)):
        if arr[i] <= arr[i - 1]:
            arr[i] = arr[i - 1] + min_step
    return arr


def dskewt(
    x: np.ndarray | float,
    xi: float,
    omega: float,
    alpha: float,
    nu: float,
) -> np.ndarray | float:
    """Azzalini (1985) Skew-t probability density function."""
    is_scalar = np.ndim(x) == 0
    xv = np.atleast_1d(np.asarray(x, dtype=float))
    om = max(float(omega), 1e-4)
    nv = max(float(nu), 2.1)
    z = (xv - float(xi)) / om
    arg = float(alpha) * z * np.sqrt((nv + 1.0) / (nv + z * z))
    pdf = (2.0 / om) * student_t.pdf(z, df=nv) * student_t.cdf(arg, df=nv + 1.0)
    pdf = np.maximum(pdf, 0.0)
    return float(pdf[0]) if is_scalar else pdf


def pskewt(
    x: np.ndarray | float,
    xi: float,
    omega: float,
    alpha: float,
    nu: float,
) -> np.ndarray | float:
    """Fast vectorized Azzalini Skew-t CDF via 64-node Gauss-Legendre quadrature on transformed bounds."""
    is_scalar = np.ndim(x) == 0
    xv = np.atleast_1d(np.asarray(x, dtype=float))
    om = max(float(omega), 1e-4)
    nv = max(float(nu), 2.1)
    a = float(alpha)
    if abs(a) < 1e-8:
        res = student_t.cdf((xv - float(xi)) / om, df=nv)
        return float(res[0]) if is_scalar else res

    # Integrate in standardized z space using rational substitution t = z - (1-u)/u for (-inf, z]
    # Split at z0 = 0 for maximum tail accuracy: integrate (-inf, z] when z <= 0, else 1 - int_z^{+inf}
    zv = (xv - float(xi)) / om
    out = np.empty_like(zv, dtype=float)
    # Transform u in (0, 1): s = (1 - u) / u in (0, inf), ds/du = -1/u^2
    u = _GL_U
    inv_u2 = 1.0 / (u * u)
    shift = (1.0 - u) / u  # positive offsets

    for idx, z in enumerate(zv):
        if z <= 0.0:
            pts = z - shift
            arg = a * pts * np.sqrt((nv + 1.0) / (nv + pts * pts))
            fvals = 2.0 * student_t.pdf(pts, df=nv) * student_t.cdf(arg, df=nv + 1.0)
            cdf = float(np.sum(_GL_W * fvals * inv_u2))
        else:
            pts = z + shift
            arg = a * pts * np.sqrt((nv + 1.0) / (nv + pts * pts))
            fvals = 2.0 * student_t.pdf(pts, df=nv) * student_t.cdf(arg, df=nv + 1.0)
            cdf = 1.0 - float(np.sum(_GL_W * fvals * inv_u2))
        out[idx] = float(np.clip(cdf, 0.0, 1.0))

    return float(out[0]) if is_scalar else out


def qskewt(
    tau: float,
    xi: float,
    omega: float,
    alpha: float,
    nu: float,
) -> float:
    """Exact Skew-t quantile via Brent root-finding on `pskewt`."""
    p = float(np.clip(tau, 1e-5, 1.0 - 1e-5))
    om = max(float(omega), 1e-4)
    lo = float(xi) - 25.0 * om
    hi = float(xi) + 25.0 * om
    while pskewt(lo, xi, om, alpha, nu) > p:
        lo -= 25.0 * om
    while pskewt(hi, xi, om, alpha, nu) < p:
        hi += 25.0 * om
    return float(brentq(lambda x: float(pskewt(x, xi, om, alpha, nu)) - p, lo, hi, xtol=1e-6, maxiter=80))


def skewt_expected_shortfall(
    tau: float,
    xi: float,
    omega: float,
    alpha: float,
    nu: float,
    *,
    q_tau: float | None = None,
) -> float:
    """Exact left-tail Expected Shortfall E[X | X <= q_tau] via adaptive quadrature (`scipy.integrate.quad`)."""
    qt = q_tau if q_tau is not None else qskewt(tau, xi, omega, alpha, nu)
    lo_bound = float(xi) - max(60.0 * omega, 120.0)
    val, _ = quad(
        lambda x: x * float(dskewt(x, xi, omega, alpha, nu)),
        lo_bound,
        qt,
        limit=100,
        epsabs=1e-6,
        epsrel=1e-5,
    )
    tail_mass = max(float(pskewt(qt, xi, omega, alpha, nu)), 1e-6)
    return float(val / tail_mass)


def estimate_pooled_nu(std_residuals: np.ndarray, *, nu_min: float = 4.0, nu_max: float = 20.0) -> float:
    """Estimate fixed pooled Student-t degrees of freedom from standardized QR residuals."""
    r = np.asarray(std_residuals, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 50:
        return 8.0
    # Winsorize extreme >10-sigma artifacts before MLE
    r = np.clip(r, -10.0, 10.0)
    try:
        df_hat, _, _ = student_t.fit(r)
        return float(np.clip(df_hat, nu_min, nu_max))
    except (RuntimeError, ValueError):
        return 8.0


def _linear_interp_prob(taus: np.ndarray, qs: np.ndarray, threshold: float) -> float:
    """Fallback piecewise-linear CDF evaluation when skew-t fit RMSE exceeds tolerance."""
    if threshold <= qs[0]:
        # Extrapolate smoothly using lower slope
        slope = (taus[1] - taus[0]) / max(qs[1] - qs[0], 1e-4)
        return float(np.clip(taus[0] - slope * (qs[0] - threshold), 0.001, taus[0]))
    if threshold >= qs[-1]:
        slope = (taus[-1] - taus[-2]) / max(qs[-1] - qs[-2], 1e-4)
        return float(np.clip(taus[-1] + slope * (threshold - qs[-1]), taus[-1], 0.999))
    return float(np.interp(threshold, qs, taus))


@dataclass
class SkewTFitResult:
    fit_status: str  # 'OK' | 'FALLBACK_LINEAR'
    fit_rmse: float
    xi: float | None
    omega: float | None
    alpha: float | None
    nu: float | None
    es_5pct: float | None
    prob_below_zero: float
    prob_growth_recession: float
    downside_skew: float


def fit_skewt_to_quantiles(
    taus: tuple[float, ...] | list[float] | np.ndarray,
    q_sorted: list[float] | np.ndarray,
    *,
    nu_fixed: float = 8.0,
    growth_recession_threshold: float = 0.0,
    warm_start: tuple[float, float, float] | None = None,
    max_rmse_pp: float = 0.35,
) -> SkewTFitResult:
    """Fit 3 well-identified Azzalini skew-t parameters `(xi, omega, alpha)` at fixed pooled `nu`.

    Uses density-weighted CDF-space matching (`(F(q_k) - tau_k) / f(q_k)`), which approximates
    quantile-space loss cleanly at ~20x the speed of nested quantile root-finding.
    """
    t_arr = np.asarray(taus, dtype=float)
    q_arr = np.asarray(q_sorted, dtype=float)
    nu = float(np.clip(nu_fixed, 4.0, 20.0))

    q50 = float(np.interp(0.50, t_arr, q_arr))
    q10 = float(np.interp(0.10, t_arr, q_arr))
    q90 = float(np.interp(0.90, t_arr, q_arr))
    q25 = float(np.interp(0.25, t_arr, q_arr))
    q75 = float(np.interp(0.75, t_arr, q_arr))
    iqr_scale = max((q75 - q25) / 1.349, (q90 - q10) / 2.563, 0.25)

    # Bowley-Kelly skewness directly from sorted quantiles
    denom_bk = max(q90 - q10, 1e-4)
    downside_skew = float(((q90 - q50) - (q50 - q10)) / denom_bk)

    if warm_start is not None and all(np.isfinite(warm_start)):
        x0 = np.array([warm_start[0], max(warm_start[1], 0.15), np.clip(warm_start[2], -8.0, 8.0)], dtype=float)
    else:
        alpha0 = float(np.clip(downside_skew * 4.0, -5.0, 5.0))
        x0 = np.array([q50, iqr_scale, alpha0], dtype=float)

    # Tail-emphasized weights (1.5x on q05, q25, q75, q90)
    wts = np.array([1.5 if abs(t - 0.05) < 1e-4 or abs(t - 0.25) < 1e-4 or abs(t - 0.75) < 1e-4 or abs(t - 0.90) < 1e-4 else 1.0 for t in t_arr])

    def _loss(params: np.ndarray) -> float:
        xi, om, al = float(params[0]), float(params[1]), float(params[2])
        if om < 0.10 or abs(al) > 10.0:
            return 1e9
        cdfs = pskewt(q_arr, xi, om, al, nu)
        pdfs = dskewt(q_arr, xi, om, al, nu)
        # Density-weighted CDF error ≈ quantile-space error (q_hat - q)
        q_err = (cdfs - t_arr) / np.maximum(pdfs, 0.015)
        return float(np.sum(wts * (q_err ** 2)) + 1e-4 * (al ** 2))

    bounds = [
        (q10 - 3.0 * iqr_scale, q90 + 3.0 * iqr_scale),
        (0.10, max(12.0 * iqr_scale, 25.0)),
        (-10.0, 10.0),
    ]
    res = minimize(_loss, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 80, "ftol": 1e-7})
    xi_hat, om_hat, al_hat = float(res.x[0]), float(res.x[1]), float(res.x[2])

    # Evaluate exact quantile-space RMSE for fit quality gate
    try:
        q_fit = np.array([qskewt(float(t), xi_hat, om_hat, al_hat, nu) for t in t_arr], dtype=float)
        fit_rmse = float(np.sqrt(np.mean((q_fit - q_arr) ** 2)))
    except (RuntimeError, ValueError):
        fit_rmse = 999.0

    # Adaptive tolerance: max(0.35 pp, 8% of IQR) so high-vol economies (ARG/TUR) aren't unfairly dropped
    eff_max_rmse = max(max_rmse_pp, 0.08 * max(q90 - q10, 1.0))
    if not np.isfinite(fit_rmse) or fit_rmse > eff_max_rmse:
        return SkewTFitResult(
            fit_status="FALLBACK_LINEAR",
            fit_rmse=round(fit_rmse, 4) if np.isfinite(fit_rmse) else 999.0,
            xi=None,
            omega=None,
            alpha=None,
            nu=None,
            es_5pct=None,
            prob_below_zero=round(_linear_interp_prob(t_arr, q_arr, 0.0), 4),
            prob_growth_recession=round(_linear_interp_prob(t_arr, q_arr, growth_recession_threshold), 4),
            downside_skew=round(downside_skew, 4),
        )

    q05_skewt = float(q_fit[0]) if abs(t_arr[0] - 0.05) < 1e-4 else qskewt(0.05, xi_hat, om_hat, al_hat, nu)
    es5 = skewt_expected_shortfall(0.05, xi_hat, om_hat, al_hat, nu, q_tau=q05_skewt)
    p0 = float(pskewt(0.0, xi_hat, om_hat, al_hat, nu))
    p_rec = float(pskewt(growth_recession_threshold, xi_hat, om_hat, al_hat, nu))

    return SkewTFitResult(
        fit_status="OK",
        fit_rmse=round(fit_rmse, 4),
        xi=round(xi_hat, 5),
        omega=round(om_hat, 5),
        alpha=round(al_hat, 5),
        nu=round(nu, 3),
        es_5pct=round(es5, 4),
        prob_below_zero=round(float(np.clip(p0, 0.0, 1.0)), 4),
        prob_growth_recession=round(float(np.clip(p_rec, 0.0, 1.0)), 4),
        downside_skew=round(downside_skew, 4),
    )


def build_density_grid(
    xi: float,
    omega: float,
    alpha: float,
    nu: float,
    *,
    x_min: float,
    x_max: float,
    n_pts: int = 61,
) -> dict[str, list[float]]:
    """Precompute server-side 61-point Azzalini skew-t PDF curve for browser rendering."""
    xs = np.linspace(float(x_min), float(x_max), n_pts)
    pdfs = dskewt(xs, xi, omega, alpha, nu)
    return {
        "x": [round(float(v), 3) for v in xs],
        "pdf": [round(float(v), 5) for v in np.atleast_1d(pdfs)],
    }
