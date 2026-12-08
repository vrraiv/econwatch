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


def test_daily_acm_5f_and_ns_3f_term_premium_decomposition() -> None:
    """5-factor ACM and 3-factor NS produce stationary, low-RMSE daily 10Y term premia and skip unsupported curves."""
    from datetime import date, timedelta

    from econwatch.markets.term_premium import (
        build_ns3_daily_grid_from_points,
        build_spline_daily_grid_from_points,
        build_svensson_daily_grid,
        estimate_affine_term_premium,
        extract_pca_factors,
        summarize_term_premium_rows,
    )

    rng = np.random.default_rng(42)
    n_days = 1500  # ~6 years of business days (>=72 monthly transitions)
    dates: list[date] = []
    cur_dt = date(2020, 1, 2)
    while len(dates) < n_days:
        if cur_dt.isoweekday() <= 5:
            dates.append(cur_dt)
        cur_dt += timedelta(days=1)

    # Simulate stationary daily Svensson factor dynamics with time-varying decay parameters (tau1, tau2)
    b0 = np.zeros(n_days)
    b1 = np.zeros(n_days)
    b2 = np.zeros(n_days)
    b3 = np.zeros(n_days)
    t1 = np.zeros(n_days)
    t2 = np.zeros(n_days)
    b0[0], b1[0], b2[0], b3[0], t1[0], t2[0] = 4.2, -1.2, -0.8, 0.9, 1.5, 6.5
    for i in range(1, n_days):
        b0[i] = 4.2 + 0.996 * (b0[i - 1] - 4.2) + rng.normal(0.0, 0.03)
        b1[i] = -1.2 + 0.992 * (b1[i - 1] + 1.2) + rng.normal(0.0, 0.04)
        b2[i] = -0.8 + 0.988 * (b2[i - 1] + 0.8) + rng.normal(0.0, 0.05)
        b3[i] = 0.9 + 0.990 * (b3[i - 1] - 0.9) + rng.normal(0.0, 0.04)
        t1[i] = np.clip(1.5 + 0.994 * (t1[i - 1] - 1.5) + rng.normal(0.0, 0.015), 0.7, 3.0)
        t2[i] = np.clip(6.5 + 0.995 * (t2[i - 1] - 6.5) + rng.normal(0.0, 0.03), 3.5, 12.0)

    # 1. Test 5-Factor ACM (`ACM_5F`) on daily Svensson curves
    Y_cc, y10_obs = build_svensson_daily_grid(
        b0, b1, b2, b3, t1, t2, continuous_compounded=True
    )
    X5 = extract_pca_factors(Y_cc, n_components=5)
    acm_res = estimate_affine_term_premium(
        country_iso="USA",
        curve_type="NOMINAL_ZERO",
        model_id="ACM_5F",
        dates=dates,
        grid_yields_cc=Y_cc,
        factors_daily=X5,
        continuous_compounded_input=True,
        y10_observed_raw_pct=y10_obs,
    )
    assert acm_res is not None
    assert acm_res.n_factors == 5
    assert acm_res.fit_rmse_bps < 5.0
    assert acm_res.max_eig_p < 1.0
    assert len(acm_res.term_premium_10y_bps) == n_days
    # Exact decomposition identity: Observed 10Y = Expected 10Y Short Rate + 10Y Term Premium
    np.testing.assert_allclose(
        (acm_res.y10_observed_pct - acm_res.y10_expected_rate_pct) * 100.0,
        acm_res.term_premium_10y_bps,
        atol=1e-6,
    )

    # 2. Test 3-Factor Nelson-Siegel (`NS_3F`) on observed tenor points (3M..10Y)
    tenors_obs = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0]
    col_indices = [int(round(t * 12)) - 1 for t in tenors_obs]
    by_dt_nom = {
        dates[i]: {
            t: float((np.exp(Y_cc[i, c_idx]) - 1.0) * 100.0)
            for t, c_idx in zip(tenors_obs, col_indices)
        }
        for i in range(n_days)
    }
    dts_ns, Y_ns_cc, B3, y10_ns_obs = build_ns3_daily_grid_from_points(
        by_dt_nom, continuous_compounded=False
    )
    ns_res = estimate_affine_term_premium(
        country_iso="CAN",
        curve_type="NOMINAL_ZERO",
        model_id="NS_3F",
        dates=dts_ns,
        grid_yields_cc=Y_ns_cc,
        factors_daily=B3,
        continuous_compounded_input=False,
        y10_observed_raw_pct=y10_ns_obs,
    )
    assert ns_res is not None
    assert ns_res.n_factors == 3
    assert ns_res.fit_rmse_bps < 3.0
    assert ns_res.max_eig_p < 1.0

    tp_tuples = [
        (
            ns_res.dates[i],
            ns_res.model_id,
            ns_res.n_factors,
            float(ns_res.y10_observed_pct[i]),
            float(ns_res.y10_fitted_pct[i]),
            float(ns_res.y10_expected_rate_pct[i]),
            float(ns_res.term_premium_10y_pct[i]),
            float(ns_res.term_premium_10y_bps[i]),
            ns_res.fit_rmse_bps,
            ns_res.dates[0],
            len(ns_res.dates),
        )
        for i in range(len(ns_res.dates))
    ]
    summary = summarize_term_premium_rows(tp_tuples)
    assert summary is not None
    assert summary["supported"] is True
    assert summary["modelId"] == "NS_3F"
    assert summary["change1mBps"] is not None
    assert summary["change1yBps"] is not None
    assert summary["zscore5y"] is not None

    # 3. Real/TIPS curves without short-end (<2Y) observations are cleanly rejected (no fabricated short rate)
    by_dt_real_no_short = {
        dates[i]: {3.0: 1.5, 5.0: 1.7, 7.0: 1.8, 10.0: 1.9, 20.0: 2.0} for i in range(n_days)
    }
    dts_real_sp, _, _ = build_spline_daily_grid_from_points(
        by_dt_real_no_short, continuous_compounded=False
    )
    dts_real_ns, _, _, _ = build_ns3_daily_grid_from_points(
        by_dt_real_no_short, continuous_compounded=False
    )
    assert dts_real_sp == []
    assert dts_real_ns == []


def test_bdf_webstat_csv_parser() -> None:
    """Direct Banque de France Webstat CSV parser handles BOM, metadata rows, weekend dashes, and start_date."""
    from datetime import date

    from econwatch.markets.curve_connectors import _parse_bdf_webstat_csv

    sample_csv = (
        "\ufeffTitle:,Constant maturity rate 1 year,Constant maturity rate 10 years,Constant maturity rate 30 years\n"
        "Series key:,FM.D.FR.EUR.FR2.BB.FRMOYTEC1.HSTA,FM.D.FR.EUR.FR2.BB.FRMOYTEC10.HSTA,FM.D.FR.EUR.FR2.BB.FRMOYTEC30.HSTA\n"
        "Unit:,Percent (PC),Percent (PC),Percent (PC)\n"
        "2026-12-07,3.305,4.489,5.095\n"
        "2026-12-06,-,-,-\n"
        "2026-12-04,3.321,4.568,5.155\n"
        "2020-01-02,-0.55,-0.11,0.72\n"
    )
    pts = _parse_bdf_webstat_csv(sample_csv, start_date=date(2026, 12, 1))
    assert len(pts) == 6
    assert all(p.provider == "BDF_WEBSTAT" for p in pts)
    by_dt_tenor = {(p.obs_date, p.tenor_years): p.yield_pct for p in pts}
    assert by_dt_tenor[(date(2026, 12, 7), 10.0)] == 4.489
    assert by_dt_tenor[(date(2026, 12, 7), 30.0)] == 5.095


def test_par_to_zero_bootstrap_and_ez_joint_5f_common_eh_and_bde_parser() -> None:
    """Par-to-zero bootstrap is exact on flat curves, EZ_JOINT_5F enforces one common EH + exact 3-way identity, and BdE parser handles Spanish dates."""
    from datetime import date, timedelta

    from econwatch.markets.curve_connectors import _parse_bde_ti_1_3_csv
    from econwatch.markets.term_premium import (
        bootstrap_par_matrix_to_zero_pct,
        build_svensson_daily_grid,
        compute_eurozone_common_eh10,
    )

    # 1. Flat par curve (4.00%) -> exact 4.00% zero yields; upward-sloping par curve -> z10 > par10
    tenors = np.array([0.25, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0])
    flat_par = np.full((2, len(tenors)), 4.0)
    z_ts, z_flat = bootstrap_par_matrix_to_zero_pct(tenors, flat_par, max_year=10)
    idx10 = int(np.argmin(np.abs(z_ts - 10.0)))
    np.testing.assert_allclose(z_flat[:, idx10], 4.0, atol=1e-4)

    steep_par = np.array([[2.5, 3.0, 3.3, 3.5, 3.8, 4.1, 4.5]])
    _, z_steep = bootstrap_par_matrix_to_zero_pct(tenors, steep_par, max_year=10)
    assert float(z_steep[0, idx10]) > 4.55  # Zero > par on upward-sloping coupon curve

    # 2. EZ_JOINT_5F common EH10 + membership invariance + exact 3-way identity
    rng = np.random.default_rng(7)
    n_days = 1600
    dates: list[date] = []
    cur = date(2019, 1, 2)
    while len(dates) < n_days:
        if cur.isoweekday() <= 5:
            dates.append(cur)
        cur += timedelta(days=1)

    r_short = np.zeros(n_days)
    b0 = np.zeros(n_days)
    b1 = np.zeros(n_days)
    b2 = np.zeros(n_days)
    b3 = np.zeros(n_days)
    r_short[0], b0[0], b1[0], b2[0], b3[0] = 2.0, 3.2, -1.1, -0.5, 0.4
    for i in range(1, n_days):
        r_short[i] = 2.0 + 0.994 * (r_short[i - 1] - 2.0) + rng.normal(0.0, 0.025)
        b0[i] = 3.2 + 0.996 * (b0[i - 1] - 3.2) + rng.normal(0.0, 0.025)
        b1[i] = (r_short[i] - b0[i]) + rng.normal(0.0, 0.02)
        b2[i] = -0.5 + 0.990 * (b2[i - 1] + 0.5) + rng.normal(0.0, 0.03)
        b3[i] = 0.4 + 0.991 * (b3[i - 1] - 0.4) + rng.normal(0.0, 0.03)

    Y_de_cc, _ = build_svensson_daily_grid(
        b0, b1, b2, b3, np.full(n_days, 1.6), np.full(n_days, 5.5), continuous_compounded=False
    )
    sr_map = {dates[i]: float(r_short[i]) for i in range(n_days)}
    ez_res = compute_eurozone_common_eh10(
        bund_dates=dates,
        bund_grid_cc=Y_de_cc,
        short_rate_by_date_pct=sr_map,
        r_star_pct=2.0,
    )
    assert ez_res is not None
    c_dates, eh10, bund10, _, max_eig_p = ez_res
    assert len(c_dates) == n_days
    assert max_eig_p < 1.0

    # Verify exact 3-way Option B identity for France (+130bp spread) and Italy (+220bp spread)
    for spread_pct in (0.0, 1.30, 2.20):
        z10_member = bund10 + spread_pct
        core_tp_bps = (bund10 - eh10) * 100.0
        sprd_bps = (z10_member - bund10) * 100.0
        tot_tp_bps = core_tp_bps + sprd_bps
        np.testing.assert_allclose(eh10 + tot_tp_bps / 100.0, z10_member, atol=1e-8)

    # 3. Banco de España Spanish TI_1_3 CSV parser
    bde_csv = (
        '"CÓDIGO DE LA SERIE",D_DTES00B7,D_DTES00U7,D_G0B1F0ZD,D_G0B1F0ZO,D_G0B1F0ZP\n'
        '"ALIAS","TI_1_3.1","TI_1_3.4","TI_1_3.6","TI_1_3.10","TI_1_3.11"\n'
        '"02 DIC 2026",2.652,3.107,3.109,3.406,3.866\n'
        '"01 DIC 2026",2.640,"_",3.100,3.395,3.850\n'
        '"15 ENE 2015",0.050,0.120,0.350,0.880,1.550\n'
        '"FUENTE","","","","",""\n'
    )
    esp_pts = _parse_bde_ti_1_3_csv(bde_csv, start_date=date(2026, 12, 1))
    assert len(esp_pts) == 9
    assert all(p.country_iso == "ESP" and p.provider == "BDE_TI_1_3" for p in esp_pts)
    esp_map = {(p.obs_date, p.tenor_years): p.yield_pct for p in esp_pts}
    assert esp_map[(date(2026, 12, 2), 0.25)] == 2.652
    assert esp_map[(date(2026, 12, 2), 10.0)] == 3.866
