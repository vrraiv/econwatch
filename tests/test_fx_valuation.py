"""Unit & Monte Carlo verification tests for EconWatch FX Fair Value Engine (Round 5)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from econwatch.fx.valuation import (
    _clean_daily_fx_spot,
    _evaluate_currency_valuation,
    _fair_value_display,
    _fit_bounded_dols_beer,
    _fit_kalman_tvp_beer,
    _fit_stfv_rolling,
    _pct_from_log,
    _quandt_andrews_break_test,
    _splice_yield_series,
    _spot_to_display,
)


def test_fx_quote_and_misalignment_sign_invariance() -> None:
    """Overvalued (+log) must ALWAYS map to cheaper FV for EUR/USD (lower) and stronger FV for USD/JPY (lower USD/JPY)."""
    eur_spot = _spot_to_display(1.0 / 1.10, "USD_PER_LCU")
    assert np.isclose(eur_spot, 1.10, atol=1e-6)
    mis_over = np.log(1.10)  # +10% overvalued
    eur_fv = _fair_value_display(eur_spot, mis_over, "USD_PER_LCU")
    assert np.isclose(eur_fv, 1.00, atol=1e-4)
    assert np.isclose(_pct_from_log(mis_over), 10.0, atol=1e-4)

    jpy_spot = _spot_to_display(160.0, "LCU_PER_USD")
    assert np.isclose(jpy_spot, 160.0, atol=1e-6)
    mis_under = np.log(0.80)  # -20% undervalued
    jpy_fv = _fair_value_display(jpy_spot, mis_under, "LCU_PER_USD")
    assert np.isclose(jpy_fv, 128.0, atol=1e-4)
    assert np.isclose(_pct_from_log(mis_under), -20.0, atol=1e-4)


def test_bounded_dols_beer_recovers_cointegrating_signs_and_ecm_halflife() -> None:
    """Bounded DOLS BEER should recover positive elasticities and pass Engle-Granger cointegration on stationary errors."""
    rng = np.random.default_rng(123)
    idx = pd.date_range("2002-01-31", "2026-11-30", freq="ME")
    n = len(idx)

    rr = np.cumsum(rng.normal(0, 0.35, n))
    tot = np.cumsum(rng.normal(0, 0.05, n))
    ca = np.cumsum(rng.normal(0, 0.35, n))
    prod = np.linspace(0.0, 0.45, n) + rng.normal(0, 0.01, n)

    eps = np.zeros(n)
    for t in range(1, n):
        eps[t] = 0.75 * eps[t - 1] + rng.normal(0, 0.012)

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
    assert diag["isCointegrated"] is True
    assert diag["ecmSpeed"] is not None and diag["ecmSpeed"] < -0.10
    assert diag["halfLifeQuarters"] is not None and 0.5 < diag["halfLifeQuarters"] < 10.0
    assert len(fitted) == n


def test_stfv_rolling_regression_flags_tactical_stretch() -> None:
    """Stationary 13-week changes STFV should detect a deliberate +8% spot overshoot with OOS R2 & z-score."""
    rng = np.random.default_rng(77)
    idx = pd.date_range("2021-01-01", periods=200, freq="W-FRI")
    r2 = np.cumsum(rng.normal(0, 0.08, 200))
    eq = np.cumsum(rng.normal(0, 0.015, 200))
    cm = np.cumsum(rng.normal(0, 0.02, 200))
    hy = 4.0 + np.cumsum(rng.normal(0, 0.10, 200)) * 0.3
    y = 0.05 * r2 + 0.25 * eq + 0.20 * cm - 0.02 * hy + rng.normal(0, 0.008, 200)
    y[-1] += 0.08  # Inject +8% tactical overshoot

    res = _fit_stfv_rolling(
        pd.Series(y, index=idx),
        pd.DataFrame({"rateDiff2y": r2, "equityRel": eq, "commoditySpot": cm, "riskHyOas": hy}, index=idx),
    )
    assert res is not None
    assert res["misalignmentPct"] > 4.0
    assert res["zscore"] > 1.8
    assert res["r2"] > 0.5


def test_kalman_diffuse_no_initial_bias_and_genuine_slope_learning() -> None:
    """N1 & N2 verification: +-20% initial misalignment leaves <3% final bias AND slopes genuinely learn from data."""
    idx = pd.date_range("2000-01-31", periods=312, freq="ME")
    priors = np.array([0.025, 0.22, 0.012, 0.25])
    bounds = [(0.004, 0.060), (0.0, 0.65), (0.0, 0.035), (0.0, 0.65)]

    # 1) N1: +-20% initial misalignment over 27 years must leave < 3% final misalignment bias (paired 10-seed average)
    pos_biases: list[float] = []
    neg_biases: list[float] = []
    for s in range(10):
        rg = np.random.default_rng(100 + s)
        X = pd.DataFrame(
            {
                "realRateDiff": np.cumsum(rg.normal(0, 0.25, 312)),
                "commodityTot": np.cumsum(rg.normal(0, 0.03, 312)),
                "externalBalance": np.cumsum(rg.normal(0, 0.25, 312)),
                "productivity": np.linspace(0.0, 0.30, 312),
            },
            index=idx,
        )
        e0 = np.zeros(312)
        for t in range(1, 312):
            e0[t] = 0.94 * e0[t - 1] + rg.normal(0, 0.015)
        y0 = pd.Series(4.5 + (X - X.iloc[0]).to_numpy(dtype=float) @ priors + e0, index=idx)
        _, _, m0, _, _, _, _ = _fit_kalman_tvp_beer(y0, X, priors, bounds)

        y_pos = pd.Series(4.5 + (X - X.iloc[0]).to_numpy(dtype=float) @ priors + e0 + 0.20 * (0.94 ** np.arange(312)), index=idx)
        y_neg = pd.Series(4.5 + (X - X.iloc[0]).to_numpy(dtype=float) @ priors + e0 - 0.20 * (0.94 ** np.arange(312)), index=idx)
        _, _, m_pos, _, _, _, _ = _fit_kalman_tvp_beer(y_pos, X, priors, bounds)
        _, _, m_neg, _, _, _, _ = _fit_kalman_tvp_beer(y_neg, X, priors, bounds)
        pos_biases.append((float(m_pos.iloc[-1]) - float(m0.iloc[-1])) * 100.0)
        neg_biases.append((float(m_neg.iloc[-1]) - float(m0.iloc[-1])) * 100.0)

    assert abs(float(np.mean(pos_biases))) < 3.0, f"+20% init bias too large: {np.mean(pos_biases):+.2f}%"
    assert abs(float(np.mean(neg_biases))) < 3.0, f"-20% init bias too large: {np.mean(neg_biases):+.2f}%"

    # 2) N2: True betas (0.055, 0.55, 0.030, 0.60) starting from priors (0.025, 0.22, 0.012, 0.25) must genuinely learn!
    true_betas = np.array([0.055, 0.55, 0.030, 0.60])
    learned_rows = []
    r2_list = []
    for s in range(10):
        rg = np.random.default_rng(200 + s)
        X = pd.DataFrame(
            {
                "realRateDiff": np.cumsum(rg.normal(0, 0.30, 312)),
                "commodityTot": np.cumsum(rg.normal(0, 0.04, 312)),
                "externalBalance": np.cumsum(rg.normal(0, 0.30, 312)),
                "productivity": np.linspace(0.0, 0.35, 312) + np.cumsum(rg.normal(0, 0.008, 312)),
            },
            index=idx,
        )
        m_tr = np.zeros(312)
        for t in range(1, 312):
            m_tr[t] = 0.90 * m_tr[t - 1] + rg.normal(0, 0.015)
        y = pd.Series(4.5 + (X - X.iloc[0]).to_numpy(dtype=float) @ true_betas + m_tr, index=idx)
        _, _, _, _, betas_df, _, diag = _fit_kalman_tvp_beer(y, X, priors, bounds)
        learned_rows.append(betas_df.iloc[-1].to_numpy(dtype=float))
        r2_list.append(diag["r2"])
        assert (betas_df["realRateDiff"] >= 0.004 - 1e-9).all() and (betas_df["realRateDiff"] <= 0.060 + 1e-9).all()
        assert (betas_df["commodityTot"] >= -1e-9).all() and (betas_df["commodityTot"] <= 0.65 + 1e-9).all()
        assert (betas_df["externalBalance"] >= -1e-9).all() and (betas_df["externalBalance"] <= 0.035 + 1e-9).all()
        assert (betas_df["productivity"] >= -1e-9).all() and (betas_df["productivity"] <= 0.65 + 1e-9).all()

    mean_learned = np.mean(learned_rows, axis=0)
    assert mean_learned[0] > 0.040, f"realRateDiff slope failed to learn: {mean_learned[0]:.4f}"
    assert mean_learned[1] > 0.40, f"commodityTot slope failed to learn: {mean_learned[1]:.3f}"
    assert mean_learned[2] > 0.018, f"externalBalance slope failed to learn: {mean_learned[2]:.4f}"
    assert mean_learned[3] > 0.35, f"productivity slope failed to learn: {mean_learned[3]:.3f}"
    assert float(np.median(r2_list)) > 0.80

    # 3) Zero-noise exact DGP & missing interior row handling (M3: prediction without update, zero gap collapse!)
    rg_z = np.random.default_rng(7)
    X_ex = pd.DataFrame(
        {
            "realRateDiff": np.cumsum(rg_z.normal(0, 0.2, 312)),
            "commodityTot": np.cumsum(rg_z.normal(0, 0.03, 312)),
            "externalBalance": np.cumsum(rg_z.normal(0, 0.2, 312)),
            "productivity": np.linspace(0.0, 0.25, 312),
        },
        index=idx,
    )
    y_ex = pd.Series(4.5 + (X_ex - X_ex.iloc[0]).to_numpy(dtype=float) @ priors, index=idx)
    _, _, m_ex, _, _, _, _ = _fit_kalman_tvp_beer(y_ex, X_ex, priors, bounds)
    assert float(m_ex.abs().max()) < 1e-4

    # Inject a 3-month interior NaN hole in realRateDiff: output index must stay strictly contiguous (312 months!)
    X_gap = X_ex.copy()
    X_gap.iloc[120:123, 0] = np.nan
    _, _, m_gap, _, _, _, diag_gap = _fit_kalman_tvp_beer(y_ex, X_gap, priors, bounds)
    assert len(m_gap) == 312
    assert diag_gap["nObs"] == 309

    # 4) Step retention (10-seed average on stationary AR(1) macro predictors): +20% permanent shock retains >= 14% at +36m
    step_rets: list[float] = []
    for s in range(10):
        rg_s = np.random.default_rng(42 + s)

        def _ar1(sd: float) -> np.ndarray:
            v = np.zeros(312)
            for t in range(1, 312):
                v[t] = 0.96 * v[t - 1] + rg_s.normal(0, sd)
            return v

        Xs = pd.DataFrame(
            {
                "realRateDiff": _ar1(0.35),
                "commodityTot": _ar1(0.04),
                "externalBalance": _ar1(0.35),
                "productivity": np.linspace(0.0, 0.25, 312),
            },
            index=idx,
        )
        e_s = _ar1(0.015)
        y_base = pd.Series(4.5 + (Xs - Xs.iloc[0]).to_numpy(dtype=float) @ priors + e_s, index=idx)
        y_step = y_base + np.where(np.arange(312) >= 150, 0.20, 0.0)
        _, _, m_base, _, _, _, _ = _fit_kalman_tvp_beer(y_base, Xs, priors, bounds)
        _, _, m_step, _, _, _, _ = _fit_kalman_tvp_beer(y_step, Xs, priors, bounds)
        step_rets.append((float(m_step.iloc[186]) - float(m_base.iloc[186])) * 100.0)
    assert float(np.mean(step_rets)) >= 14.0, f"Mean +36m step retention too low: {np.mean(step_rets):.2f}%"


def test_kalman_and_dols_random_walk_null_reports_no_halflife() -> None:
    """Under pure random-walk q unrelated to X, >=90% of draws must report halfLifeQuarters is None."""
    idx = pd.date_range("2000-01-31", periods=312, freq="ME")
    priors = np.array([0.025, 0.22, 0.012, 0.25])
    bounds = [(0.004, 0.060), (0.0, 0.65), (0.0, 0.035), (0.0, 0.65)]

    n_draws = 40
    tvp_hl_hits = 0
    dols_hl_hits = 0
    for s in range(n_draws):
        rg = np.random.default_rng(100 + s)
        Xs = pd.DataFrame(
            {
                "realRateDiff": np.cumsum(rg.normal(0, 0.2, 312)),
                "commodityTot": np.cumsum(rg.normal(0, 0.03, 312)),
                "externalBalance": np.cumsum(rg.normal(0, 0.2, 312)),
                "productivity": np.cumsum(rg.normal(0, 0.01, 312)),
            },
            index=idx,
        )
        q_rw = pd.Series(4.5 + np.cumsum(rg.normal(0, 0.025, 312)), index=idx)
        _, _, _, _, _, _, tvp_diag = _fit_kalman_tvp_beer(q_rw, Xs, priors, bounds)
        _, _, _, dols_diag = _fit_bounded_dols_beer(q_rw, Xs, priors, bounds)
        if tvp_diag["halfLifeQuarters"] is not None:
            tvp_hl_hits += 1
        if dols_diag["halfLifeQuarters"] is not None:
            dols_hl_hits += 1

    assert tvp_hl_hits / n_draws <= 0.10, f"TVP reported spurious half-life in {tvp_hl_hits}/{n_draws} RW draws"
    assert dols_hl_hits / n_draws <= 0.10, f"DOLS reported spurious half-life in {dols_hl_hits}/{n_draws} RW draws"

    # Power check: monthly ADF(BIC) on truly cointegrated series (rho=0.95) must clear >=40% of draws (vs 0% on quarterly ADF)
    coint_hits = 0
    for s in range(25):
        rg = np.random.default_rng(700 + s)
        Xs = pd.DataFrame(
            {
                "realRateDiff": np.cumsum(rg.normal(0, 0.2, 312)),
                "commodityTot": np.cumsum(rg.normal(0, 0.03, 312)),
                "externalBalance": np.cumsum(rg.normal(0, 0.2, 312)),
                "productivity": np.linspace(0.0, 0.25, 312) + np.cumsum(rg.normal(0, 0.008, 312)),
            },
            index=idx,
        )
        e95 = np.zeros(312)
        for t in range(1, 312):
            e95[t] = 0.95 * e95[t - 1] + rg.normal(0, 0.02)
        q95 = pd.Series(4.5 + (Xs - Xs.iloc[0]).to_numpy(dtype=float) @ priors + e95, index=idx)
        _, _, _, _, _, _, diag95 = _fit_kalman_tvp_beer(q95, Xs, priors, bounds)
        if diag95["isCointegrated"] and diag95["halfLifeQuarters"] is not None:
            coint_hits += 1
    assert coint_hits / 25 >= 0.40, f"Monthly ADF power on rho=0.95 too low: {coint_hits}/25"


def test_sieve_bootstrap_sup_f_null_size_and_break_power() -> None:
    """Bias-corrected AR(1) sieve-bootstrap sup-F must hold <=10% null size at rho=0.95 and detect a real -25% break."""
    idx = pd.date_range("2000-01-31", periods=312, freq="ME")
    priors = np.array([0.025, 0.22, 0.012, 0.25])
    bounds = [(0.004, 0.060), (0.0, 0.65), (0.0, 0.035), (0.0, 0.65)]

    n_draws = 40
    false_breaks = 0
    for s in range(n_draws):
        rg = np.random.default_rng(500 + s)
        Xs = pd.DataFrame(
            {
                "realRateDiff": np.cumsum(rg.normal(0, 0.2, 312)),
                "commodityTot": np.cumsum(rg.normal(0, 0.03, 312)),
                "externalBalance": np.cumsum(rg.normal(0, 0.2, 312)),
                "productivity": np.linspace(0.0, 0.2, 312) + rg.normal(0, 0.01, 312),
            },
            index=idx,
        )
        e = np.zeros(312)
        for t in range(1, 312):
            e[t] = 0.95 * e[t - 1] + rg.normal(0, 0.02)
        ys = pd.Series(4.5 + (Xs - Xs.mean()).to_numpy(dtype=float) @ priors + e, index=idx)
        sb = _quandt_andrews_break_test(ys, Xs, priors, bounds, seed_key=f"NULL_{s}", n_boot=200)
        if sb["pValue"] is not None and sb["pValue"] <= 0.05:
            false_breaks += 1

    assert false_breaks / n_draws <= 0.10, f"Null sup-F rejected {false_breaks}/{n_draws} draws (target <=10%)"

    rg_p = np.random.default_rng(999)
    X_brk = pd.DataFrame(
        {
            "realRateDiff": np.cumsum(rg_p.normal(0, 0.2, 312)),
            "commodityTot": np.cumsum(rg_p.normal(0, 0.03, 312)),
            "externalBalance": np.cumsum(rg_p.normal(0, 0.2, 312)),
            "productivity": np.linspace(0.0, 0.25, 312),
        },
        index=idx,
    )
    e_b = np.zeros(312)
    for t in range(1, 312):
        e_b[t] = 0.90 * e_b[t - 1] + rg_p.normal(0, 0.015)
    y_brk = pd.Series(
        4.5 + (X_brk - X_brk.mean()).to_numpy(dtype=float) @ priors + np.where(np.arange(312) >= 156, -0.25, 0.0) + e_b,
        index=idx,
    )
    stab = _quandt_andrews_break_test(y_brk, X_brk, priors, bounds, seed_key="POWER_BRK", n_boot=200)
    assert stab["pValue"] is not None and stab["pValue"] <= 0.05
    assert stab["breakDate"] is not None and stab["breakDate"][:4] in {"2012", "2013", "2014"}
    assert stab["interceptShiftPct"] is not None and stab["interceptShiftPct"] < -12.0
    assert stab["regimeStatus"] == "STRUCTURAL BREAK"


def test_payload_fixture_bad_tick_cpi_gap_dead_yield_short_regressor_and_signal_gate() -> None:
    """End-to-end fixture verifying bad-tick filter, CPI staleness, dead yield, short-regressor drop, splice & signal gates."""
    idx_m = pd.date_range("2015-01-31", "2026-12-31", freq="ME")
    base_y = pd.Series(2.0 + np.linspace(0, 1.0, len(idx_m)), index=idx_m)
    yc_bad = base_y.loc["2018-01-31":"2026-12-31"] - 0.65
    spliced_refused = _splice_yield_series(base_y, yc_bad, max_gap_pp=0.15)
    assert np.allclose(spliced_refused.loc["2026-12-31"], base_y.loc["2026-12-31"])

    yc_good = base_y.loc["2018-01-31":"2025-07-31"] + 0.04
    spliced_merged = _splice_yield_series(base_y, yc_good, max_gap_pp=0.15)
    assert spliced_merged.index[-1] == pd.Timestamp("2026-12-31")

    d_idx = pd.date_range("2014-01-01", "2015-03-31", freq="B")
    spot_d = pd.Series(31.5 + np.linspace(0.0, 0.5, len(d_idx)), index=d_idx)
    bad_dt = pd.Timestamp("2014-12-31")
    spot_d.loc[bad_dt] = 3.67
    cleaned_d = _clean_daily_fx_spot(spot_d)
    assert bad_dt not in cleaned_d.index
    assert float(cleaned_d.min()) > 30.0

    deval_d = pd.Series(30.0, index=d_idx)
    deval_d.loc["2014-09-01":] = 45.0
    cleaned_deval = _clean_daily_fx_spot(deval_d)
    assert len(cleaned_deval) == len(deval_d)
    assert float(cleaned_deval.iloc[-1]) == 45.0

    # Full fixture with bad tick + 12-month CPI gap + dead 2014 yield + short 2018 GDP regressor (costs >50% of sample -> dropped!)
    rg = np.random.default_rng(314)
    full_d = pd.date_range("2005-01-03", "2026-12-04", freq="B")
    fx_fix = pd.Series(31.0 * np.exp(np.cumsum(rg.normal(0, 0.002, len(full_d)))), index=full_d)
    fx_fix.loc[pd.Timestamp("2014-12-31")] = 3.67

    full_m = pd.date_range("2005-01-31", "2026-12-31", freq="ME")
    us_cpi = pd.Series(100.0 * np.exp(np.linspace(0, 0.55, len(full_m))), index=full_m)
    dom_cpi = pd.Series(100.0 * np.exp(np.linspace(0, 0.45, len(full_m) - 12)), index=full_m[:-12])
    # Short GDP starting 2018 (costs > 50% of 2005-2026 sample) -> M3 rule must drop productivity instead of truncating sample!
    short_gdp_idx = pd.date_range("2018-03-31", "2026-09-30", freq="QE")
    dom_gdp_short = pd.Series(100.0 * np.exp(np.linspace(0, 0.25, len(short_gdp_idx))), index=short_gdp_idx)
    us_gdp_log = pd.Series(np.log(100.0) + np.linspace(0, 0.45, len(full_m)), index=full_m)
    dead_y10 = pd.Series(4.5 + rg.normal(0, 0.3, 112), index=full_m[:112])
    ca_a_idx = pd.date_range("2005-12-31", "2025-12-31", freq="YE")
    ca_dom = pd.Series(3.0 + rg.normal(0, 0.8, len(ca_a_idx)), index=ca_a_idx)
    us_ca = pd.Series(-3.0 + rg.normal(0, 0.4, len(full_m)), index=full_m)
    ctot_m = pd.Series(np.cumsum(rg.normal(0, 0.03, len(full_m))), index=full_m)
    empty_s = pd.Series(dtype=float, index=pd.DatetimeIndex([]))

    payload = _evaluate_currency_valuation(
        iso="TST",
        c_name="Testland",
        region="Asia",
        tier="CORE",
        currency="TST",
        is_g10=False,
        fx_raw_d=fx_fix,
        reer_raw=empty_s,
        cpi_raw=dom_cpi,
        cpi_meta=("M", "YOY_PCT", "INDEX"),
        gdp_raw=dom_gdp_short,
        gdp_meta=("Q", "YOY_PCT", "INDEX"),
        y10_raw=dead_y10,
        y02_raw=empty_s,
        pol_raw=empty_s,
        ca_raw=ca_dom,
        ca_freq="A",
        eq_raw=empty_s,
        ctot_m=ctot_m,
        ctot_w=empty_s,
        basket_desc=[],
        us_cpi_m=us_cpi,
        us_gdp_log_m=us_gdp_log,
        us_y10_raw_m=pd.Series(4.2, index=full_m),
        us_real_10y_m=pd.Series(1.8, index=full_m),
        us_real_pol_m=pd.Series(1.5, index=full_m),
        us_ca_m=us_ca,
        us_y02_w=empty_s,
        us_y10_w=empty_s,
        us_pol_w=empty_s,
        us_eq_w=empty_s,
        us_hy_w=empty_s,
        g10_ex_us_rr_diff_m=empty_s,
        g10_ex_us_ca_m=empty_s,
        g10_ex_us_gdp_m=empty_s,
        g10_ex_us_y02_w=empty_s,
        cpi_fcst_4q={"TST": 2.5, "USA": 2.3},
        n_boot=100,
    )
    assert payload is not None
    assert payload["stale"] is True
    assert payload["signal"] == "STALE DATA"
    assert payload["cpiAsOf"] == "2025-12"
    assert payload["valuationAsOf"] == "2026-03"
    assert "realRateDiff" not in payload["activeDrivers"]
    assert "productivity" not in payload["activeDrivers"]  # M3: short regressor dropped instead of truncating sample!
    assert payload["beerDiagnostics"]["nObs"] >= 200
    assert payload["realRateDiffPct"] is None
    assert payload["fwdRealRateDiffPct"] is None
    assert payload["beerDiagnostics"]["betas"]["realRateDiff"] is None
    assert payload["beerDriversPct"]["realRateDiff"] is None
    hist_mis = [abs(x) for x in payload["history"]["beerMisalignmentPct"] if x is not None]
    assert max(hist_mis) < 60.0
    h_dates = payload["history"]["dates"]
    assert len(h_dates) >= 100
    assert h_dates[-1] == "2026-03"
    for i in range(1, len(h_dates)):
        y1, m1 = int(h_dates[i - 1][:4]), int(h_dates[i - 1][5:7])
        y2, m2 = int(h_dates[i][:4]), int(h_dates[i][5:7])
        assert (y2 - y1) * 12 + (m2 - m1) == 1

    # Fresh pure random-walk currency (zero skill, uncointegrated) must emit "LOW CONFIDENCE", NEVER "DEEP VALUE"!
    dom_cpi_fresh = pd.Series(100.0 * np.exp(np.linspace(0, 0.50, len(full_m))), index=full_m)
    rw_payload = _evaluate_currency_valuation(
        iso="RWT",
        c_name="Randomwalkia",
        region="Asia",
        tier="CORE",
        currency="RWT",
        is_g10=False,
        fx_raw_d=fx_fix,
        reer_raw=empty_s,
        cpi_raw=dom_cpi_fresh,
        cpi_meta=("M", "YOY_PCT", "INDEX"),
        gdp_raw=dom_gdp_short,
        gdp_meta=("Q", "YOY_PCT", "INDEX"),
        y10_raw=empty_s,
        y02_raw=empty_s,
        pol_raw=empty_s,
        ca_raw=ca_dom,
        ca_freq="A",
        eq_raw=empty_s,
        ctot_m=ctot_m,
        ctot_w=empty_s,
        basket_desc=[],
        us_cpi_m=us_cpi,
        us_gdp_log_m=us_gdp_log,
        us_y10_raw_m=pd.Series(4.2, index=full_m),
        us_real_10y_m=pd.Series(1.8, index=full_m),
        us_real_pol_m=pd.Series(1.5, index=full_m),
        us_ca_m=us_ca,
        us_y02_w=empty_s,
        us_y10_w=empty_s,
        us_pol_w=empty_s,
        us_eq_w=empty_s,
        us_hy_w=empty_s,
        g10_ex_us_rr_diff_m=empty_s,
        g10_ex_us_ca_m=empty_s,
        g10_ex_us_gdp_m=empty_s,
        g10_ex_us_y02_w=empty_s,
        cpi_fcst_4q={},
        n_boot=100,
    )
    assert rw_payload is not None
    assert rw_payload["signal"] not in {"DEEP VALUE", "STRETCHED RICH", "UNDERVALUED", "OVERVALUED"}
    if rw_payload["modelConfidence"] == "LOW":
        assert rw_payload["beerZscore"] is None
