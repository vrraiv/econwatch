"""Unit tests for FX Fair Value sign conventions, bounded DOLS BEER, and rolling STFV."""

from __future__ import annotations

import numpy as np
import pandas as pd

from econwatch.fx.valuation import (
    _fair_value_display,
    _fit_bounded_dols_beer,
    _fit_kalman_tvp_beer,
    _fit_stfv_rolling,
    _pct_from_log,
    _quandt_andrews_break_test,
    _spot_to_display,
)


def test_fx_quote_and_misalignment_sign_invariance() -> None:
    """Overvalued (+log) must ALWAYS map to cheaper FV for EUR/USD (lower) and stronger FV for USD/JPY (higher)."""
    # EUR/USD: spot 1.10 (raw EUR per USD = 1/1.10). If EUR is 10% OVERVALUED (+log), fair value EUR/USD < 1.10!
    eur_spot = _spot_to_display(1.0 / 1.10, "USD_PER_LCU")
    assert np.isclose(eur_spot, 1.10, atol=1e-6)
    mis_over = np.log(1.10)  # +10% overvalued
    eur_fv = _fair_value_display(eur_spot, mis_over, "USD_PER_LCU")
    assert np.isclose(eur_fv, 1.00, atol=1e-4)
    assert np.isclose(_pct_from_log(mis_over), 10.0, atol=1e-4)

    # USD/JPY: spot 160.0 (raw JPY per USD = 160.0). If JPY is 20% UNDERVALUED (log(0.80)), fair value USD/JPY < 160!
    jpy_spot = _spot_to_display(160.0, "LCU_PER_USD")
    assert np.isclose(jpy_spot, 160.0, atol=1e-6)
    mis_under = np.log(0.80)  # -20% undervalued
    jpy_fv = _fair_value_display(jpy_spot, mis_under, "LCU_PER_LCU" if False else "LCU_PER_USD")
    assert np.isclose(jpy_fv, 128.0, atol=1e-4)
    assert np.isclose(_pct_from_log(mis_under), -20.0, atol=1e-4)


def test_bounded_dols_beer_recovers_cointegrating_signs_and_ecm_halflife() -> None:
    """Bounded DOLS BEER should recover positive rate/commodity elasticities and negative ECM reversion."""
    rng = np.random.default_rng(123)
    idx = pd.date_range("2002-01-31", "2026-11-30", freq="ME")
    n = len(idx)

    rr = np.cumsum(rng.normal(0, 0.35, n))
    tot = np.cumsum(rng.normal(0, 0.05, n))
    ca = np.cumsum(rng.normal(0, 0.35, n))
    prod = np.linspace(0.0, 0.45, n) + rng.normal(0, 0.01, n)

    # Mean-reverting AR(1) misalignment error (monthly phi=0.90 -> quarterly half-life ~ 2.2Q)
    eps = np.zeros(n)
    for t in range(1, n):
        eps[t] = 0.90 * eps[t - 1] + rng.normal(0, 0.012)

    y = 4.6 + 0.035 * (rr - rr.mean()) + 0.30 * (tot - tot.mean()) + 0.015 * (ca - ca.mean()) + 0.30 * (prod - prod.mean()) + eps
    X = pd.DataFrame(
        {"realRateDiff": rr, "commodityTot": tot, "externalBalance": ca, "productivity": prod},
        index=idx,
    )
    _, beta, fitted, diag = _fit_bounded_dols_beer(
        pd.Series(y, index=idx),
        X,
        prior_beta=np.array([0.025, 0.22, 0.012, 0.25]),
        bounds=[(0.004, 0.06), (0.0, 0.65), (0.0, 0.035), (0.0, 0.65)],
    )
    assert all(b >= 0.0 for b in beta)
    assert beta[0] > 0.02
    assert beta[1] > 0.18
    assert diag["r2"] is not None and diag["r2"] > 0.70
    assert diag["ecmSpeed"] is not None and diag["ecmSpeed"] < -0.05
    assert diag["halfLifeQuarters"] is not None and 0.5 < diag["halfLifeQuarters"] < 15.0
    assert len(fitted) == n


def test_stfv_rolling_regression_flags_tactical_stretch() -> None:
    """Rolling STFV should detect a deliberate +8% spot overshoot on the final week."""
    rng = np.random.default_rng(77)
    idx = pd.date_range("2022-01-07", periods=160, freq="W-FRI")
    r2 = np.cumsum(rng.normal(0, 0.08, 160))
    eq = np.cumsum(rng.normal(0, 0.015, 160))
    cm = np.cumsum(rng.normal(0, 0.02, 160))
    hy = 4.0 + np.cumsum(rng.normal(0, 0.10, 160)) * 0.3
    y = 0.05 * r2 + 0.25 * eq + 0.20 * cm - 0.02 * hy + rng.normal(0, 0.01, 160)
    y[-1] += 0.08  # Inject +8% tactical overshoot

    res = _fit_stfv_rolling(
        pd.Series(y, index=idx),
        pd.DataFrame({"rateDiff2y": r2, "equityRel": eq, "commoditySpot": cm, "riskHyOas": hy}, index=idx),
    )
    assert res is not None
    assert res["misalignmentPct"] > 4.0
    assert res["zscore"] > 1.8
    assert res["r2"] > 0.5


def test_kalman_tvp_beer_tracks_regime_shift_within_economic_bounds() -> None:
    """Kalman OU-TVP BEER should adapt to a permanent level shift while enforcing positive bounded slopes."""
    rng = np.random.default_rng(2026)
    idx = pd.date_range("2000-01-31", "2026-11-30", freq="ME")
    n = len(idx)

    rr = np.cumsum(rng.normal(0, 0.25, n))
    tot = np.cumsum(rng.normal(0, 0.03, n))
    ca = np.cumsum(rng.normal(0, 0.25, n))
    prod = np.linspace(0.0, 0.35, n)

    # Inject a -20% permanent structural level break halfway through (like Abenomics/Brexit)
    step = np.where(idx >= pd.Timestamp("2013-01-01"), -0.20, 0.0)
    eps = np.zeros(n)
    for t in range(1, n):
        eps[t] = 0.85 * eps[t - 1] + rng.normal(0, 0.015)

    y = 4.6 + step + 0.035 * (rr - rr.mean()) + 0.25 * (tot - tot.mean()) + 0.015 * (ca - ca.mean()) + 0.25 * (prod - prod.mean()) + eps
    X = pd.DataFrame(
        {"realRateDiff": rr, "commodityTot": tot, "externalBalance": ca, "productivity": prod},
        index=idx,
    )
    priors = np.array([0.025, 0.22, 0.012, 0.25])
    bounds = [(0.004, 0.060), (0.0, 0.65), (0.0, 0.035), (0.0, 0.65)]

    fitted, betas_df, alpha_s, diag = _fit_kalman_tvp_beer(
        pd.Series(y, index=idx),
        X,
        prior_beta=priors,
        bounds=bounds,
    )
    assert len(fitted) == n
    assert len(betas_df) == n
    # Centering-invariant structural intercept drift (evaluated at full-sample mean X) should capture the -20% break
    xm_init = X.iloc[:37].mean(axis=0).to_numpy(dtype=float)
    xm_full = X.mean(axis=0).to_numpy(dtype=float)
    alpha_init_at_mean = float(alpha_s.iloc[36]) + float((xm_full - xm_init) @ betas_df.iloc[36].to_numpy(dtype=float))
    assert float(alpha_s.iloc[-1] - alpha_init_at_mean) < -0.08
    # All time-varying slopes must respect economic bounds strictly
    assert (betas_df["realRateDiff"] >= 0.004 - 1e-9).all() and (betas_df["realRateDiff"] <= 0.060 + 1e-9).all()
    assert (betas_df["commodityTot"] >= -1e-9).all() and (betas_df["commodityTot"] <= 0.65 + 1e-9).all()
    assert diag["r2"] is not None and diag["r2"] > 0.50

    # Quandt-Andrews break test should detect the structural break right near 2013
    stab = _quandt_andrews_break_test(pd.Series(y, index=idx), X, priors, bounds)
    assert stab["supF"] is not None and stab["supF"] > 35.0
    assert stab["breakDate"] is not None and stab["breakDate"][:4] in {"2012", "2013", "2014"}
    assert stab["interceptShiftPct"] is not None and stab["interceptShiftPct"] < -8.0
    assert stab["regimeStatus"] == "STRUCTURAL BREAK"

