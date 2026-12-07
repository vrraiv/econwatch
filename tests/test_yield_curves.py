"""Unit tests for Nelson-Siegel-Svensson yield curve calibration and fixed-income analytics."""

from __future__ import annotations

import numpy as np

from econwatch.markets.nss import (
    NSSParams,
    compute_curve_metrics,
    eval_svensson_forward,
    eval_svensson_zero,
    fit_nss_curve,
)


def test_nss_variable_projection_round_trip_recovery() -> None:
    """Variable-projection NSS calibrator recovers synthetic Svensson curves to < 1 bp RMSE."""
    true_params = NSSParams(
        beta0=4.60,
        beta1=-0.85,
        beta2=-1.40,
        beta3=0.95,
        tau1=1.45,
        tau2=6.20,
        fit_rmse_bps=0.0,
        param_source="OFFICIAL_CENTRAL_BANK",
    )
    tenors = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0])
    synthetic_yields = eval_svensson_zero(tenors, true_params)

    fitted = fit_nss_curve(tenors, synthetic_yields)
    assert fitted is not None
    assert fitted.param_source == "ECONWATCH_NSS_FIT"
    assert fitted.fit_rmse_bps < 1.0

    reconstructed = eval_svensson_zero(tenors, fitted)
    max_err_bps = float(np.max(np.abs(reconstructed - synthetic_yields)) * 100.0)
    assert max_err_bps < 2.0

    # Instantaneous forward curve should stay smooth & finite
    fwds = eval_svensson_forward(tenors, fitted)
    assert np.all(np.isfinite(fwds))

    # Verify spreads and 3M carry+roll metrics
    tmap = {float(t): float(y) for t, y in zip(tenors, synthetic_yields)}
    metrics = compute_curve_metrics(tmap, fitted)
    assert metrics.y02 is not None and metrics.y10 is not None and metrics.y30 is not None
    assert abs(metrics.slope_2s10s_bps - round((metrics.y10 - metrics.y02) * 100.0, 1)) < 0.2
    assert metrics.carry_roll_3m_10y_bps is not None
