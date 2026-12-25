"""Unit & integration tests for Phase 4 multi-model forecasting, COVID scaling, and stacked ensemble."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from econwatch.forecasting.backtest_ensemble import (
    _solve_convex_stacking_weights,
    _split_conformal_quantiles,
    run_country_backtest_and_stack,
)
from econwatch.forecasting.models.ar_benchmark import fit_ar_forecast
from econwatch.forecasting.models.bottom_up_gdp import fit_bottom_up_gdp_forecast
from econwatch.forecasting.models.bvar_glp import fit_glp_bvar_forecast
from econwatch.forecasting.models.dfm_nowcast import fit_dfm_nowcast
from econwatch.forecasting.models.dra_macro_dns import fit_dra_macro_dns_forecast
from econwatch.forecasting.models.local_projections import fit_nonlinear_lp_forecast
from econwatch.forecasting.panel import (
    CountryForecastPanel,
    fit_fixed_tau_diebold_li,
)


def _make_synthetic_panel(include_covid_shock: bool = True) -> CountryForecastPanel:
    """Create a realistic synthetic 2005-2026 quarterly & monthly panel with optional 2020 COVID shock."""
    rng = np.random.default_rng(42)
    q_idx = pd.date_range("2005-03-31", "2026-09-30", freq="QE")
    n_q = len(q_idx)

    gdp = np.zeros(n_q)
    cpi = np.zeros(n_q)
    core = np.zeros(n_q)
    unemp = np.zeros(n_q)
    pol = np.zeros(n_q)
    y02 = np.zeros(n_q)
    y05 = np.zeros(n_q)
    y10 = np.zeros(n_q)
    y30 = np.zeros(n_q)
    hy = np.zeros(n_q)

    gdp[0], cpi[0], core[0], unemp[0], pol[0] = 2.5, 2.2, 2.0, 4.8, 3.0
    y02[0], y05[0], y10[0], y30[0], hy[0] = 3.2, 3.6, 4.1, 4.6, 4.0

    for t in range(1, n_q):
        dt = q_idx[t]
        shock_gdp = 0.0
        shock_u = 0.0
        if include_covid_shock and dt == pd.Timestamp("2020-06-30"):
            shock_gdp = -10.5
            shock_u = 6.0
        elif include_covid_shock and dt == pd.Timestamp("2021-06-30"):
            shock_gdp = 11.0
            shock_u = -2.5

        gdp[t] = 0.55 + 0.72 * gdp[t - 1] - 0.10 * (pol[t - 1] - 2.5) + shock_gdp + rng.normal(0, 0.35)
        core[t] = 0.40 + 0.80 * core[t - 1] + 0.06 * gdp[t - 1] + rng.normal(0, 0.20)
        cpi[t] = core[t] + rng.normal(0, 0.30)
        unemp[t] = np.clip(0.9 + 0.82 * unemp[t - 1] - 0.08 * gdp[t - 1] + shock_u + rng.normal(0, 0.15), 2.5, 14.0)
        pol[t] = np.clip(0.35 + 0.85 * pol[t - 1] + 0.12 * (core[t - 1] - 2.0) + rng.normal(0, 0.15), 0.1, 8.0)
        y02[t] = 0.10 + 0.88 * y02[t - 1] + 0.10 * pol[t] + rng.normal(0, 0.18)
        y05[t] = 0.12 + 0.90 * y05[t - 1] + 0.08 * y02[t] + rng.normal(0, 0.16)
        y10[t] = 0.15 + 0.91 * y10[t - 1] + 0.06 * y05[t] + rng.normal(0, 0.14)
        y30[t] = 0.20 + 0.92 * y30[t - 1] + 0.04 * y10[t] + rng.normal(0, 0.12)
        hy[t] = np.clip(0.8 + 0.80 * hy[t - 1] - 0.15 * gdp[t - 1] + rng.normal(0, 0.35), 2.0, 12.0)

    # Fixed-tau Diebold-Li factors & QoQ log-growth matching upgraded panel.py
    dl_l, dl_s, dl_c = np.zeros(n_q), np.zeros(n_q), np.zeros(n_q)
    for t in range(n_q):
        dl_l[t], dl_s[t], dl_c[t] = fit_fixed_tau_diebold_li(
            np.array([2.0, 5.0, 10.0, 30.0]),
            np.array([y02[t], y05[t], y10[t], y30[t]]),
        )
    gdp_lvl = 1000.0 * np.cumprod(1.0 + np.clip(gdp, -8.0, 8.0) / 400.0)
    gdp_qoq_log = np.concatenate([[np.nan], np.diff(np.log(gdp_lvl)) * 100.0])
    gdp_qoq_saar = (np.exp(4.0 * gdp_qoq_log / 100.0) - 1.0) * 100.0

    q_core = pd.DataFrame(
        {
            "GDP_LEVEL": gdp_lvl,
            "GDP_YOY": gdp,
            "GDP_QOQ_LOG": gdp_qoq_log,
            "GDP_QOQ_SAAR": gdp_qoq_saar,
            "CPI_YOY": cpi,
            "CORE_CPI_YOY": core,
            "UNEMP": unemp,
            "POLICY_RATE": pol,
            "YIELD_02Y": y02,
            "YIELD_10Y": y10,
            "YC_Y02": y02,
            "YC_Y05": y05,
            "YC_Y10": y10,
            "YC_Y30": y30,
            "SLOPE_2S10S": y10 - y02,
            "HY_OAS": hy,
            "DL_LEVEL": dl_l,
            "DL_SLOPE": dl_s,
            "DL_CURV": dl_c,
        },
        index=q_idx,
    )

    # Expenditure components summing smoothly to Real GDP
    comp_lvl = pd.DataFrame(
        {
            "GDP_CONSUMPTION_REAL": gdp_lvl * 0.65,
            "GDP_INV_RESIDENTIAL_REAL": gdp_lvl * 0.05,
            "GDP_INV_NONRES_REAL": gdp_lvl * 0.15,
            "GDP_GOVT_REAL": gdp_lvl * 0.17,
            "GDP_EXPORTS_REAL": gdp_lvl * 0.14,
            "GDP_IMPORTS_REAL": gdp_lvl * 0.16,
            "GDP_INVENTORIES_REAL": gdp_lvl * 0.002 * rng.normal(0, 1, n_q),
        },
        index=q_idx,
    )
    comp_yoy = pd.DataFrame(
        {
            "GDP_CONSUMPTION_REAL": gdp + rng.normal(0, 0.2, n_q),
            "GDP_INV_RESIDENTIAL_REAL": gdp * 1.4 + rng.normal(0, 0.8, n_q),
            "GDP_INV_NONRES_REAL": gdp * 1.2 + rng.normal(0, 0.6, n_q),
            "GDP_GOVT_REAL": 1.5 + rng.normal(0, 0.4, n_q),
            "GDP_EXPORTS_REAL": gdp * 1.1 + rng.normal(0, 0.9, n_q),
            "GDP_IMPORTS_REAL": gdp * 1.1 + rng.normal(0, 0.9, n_q),
            "GDP_INVENTORIES_REAL": rng.normal(0, 0.25, n_q),
        },
        index=q_idx,
    )

    m_idx = pd.date_range("2005-01-31", "2026-11-30", freq="ME")
    n_m = len(m_idx)
    monthly = pd.DataFrame(
        {
            "IND_PROD_LOG_MOM": 0.2 + 0.08 * np.interp(np.linspace(0, n_q - 1, n_m), np.arange(n_q), gdp) + rng.normal(0, 0.35, n_m),
            "RETAIL_SALES_LOG_MOM": 0.2 + 0.07 * np.interp(np.linspace(0, n_q - 1, n_m), np.arange(n_q), gdp) + rng.normal(0, 0.35, n_m),
            "IND_PROD_YOY": np.interp(np.linspace(0, n_q - 1, n_m), np.arange(n_q), gdp) + rng.normal(0, 0.5, n_m),
            "RETAIL_SALES_YOY": np.interp(np.linspace(0, n_q - 1, n_m), np.arange(n_q), gdp) + rng.normal(0, 0.5, n_m),
            "HOUSING_STARTS_PERMITS_YOY": np.interp(np.linspace(0, n_q - 1, n_m), np.arange(n_q), gdp) * 1.5 + rng.normal(0, 1.0, n_m),
            "EXPORTS_GOODS_YOY": np.interp(np.linspace(0, n_q - 1, n_m), np.arange(n_q), gdp) + rng.normal(0, 0.8, n_m),
            "IMPORTS_GOODS_YOY": np.interp(np.linspace(0, n_q - 1, n_m), np.arange(n_q), gdp) + rng.normal(0, 0.8, n_m),
            "UNEMPLOYMENT_RATE": np.interp(np.linspace(0, n_q - 1, n_m), np.arange(n_q), unemp),
            "OECD_CLI": 100.0 + 0.5 * np.interp(np.linspace(0, n_q - 1, n_m), np.arange(n_q), gdp - 2.0),
            "PMI_MFG_SURVEY": 5.0 * np.interp(np.linspace(0, n_q - 1, n_m), np.arange(n_q), gdp - 2.0) + rng.normal(0, 2.5, n_m),
            "YIELD_10Y": np.interp(np.linspace(0, n_q - 1, n_m), np.arange(n_q), y10),
            "POLICY_RATE": np.interp(np.linspace(0, n_q - 1, n_m), np.arange(n_q), pol),
            "CPI_HEADLINE_YOY": np.interp(np.linspace(0, n_q - 1, n_m), np.arange(n_q), cpi),
            "CPI_CORE_YOY": np.interp(np.linspace(0, n_q - 1, n_m), np.arange(n_q), core),
        },
        index=m_idx,
    )

    return CountryForecastPanel(
        country_iso="SYN",
        as_of_date=date(2026, 11, 30),
        quarterly_core=q_core,
        gdp_components_level=comp_lvl,
        gdp_components_yoy=comp_yoy,
        monthly_indicators=monthly,
        latest_curve_meta={"beta3": 0.0, "tau1": 1.5, "tau2": 6.0, "has_30y": 1.0},
    )


def test_glp_bvar_covid_scaling_prevents_fan_explosion() -> None:
    """Empirical-Bayes GLP-BVAR must detect the 2020 shock and keep 2027 fan bands tight & monotonic."""
    panel = _make_synthetic_panel(include_covid_shock=True)
    origin = date(2026, 12, 31)
    fcsts, proj_df = fit_glp_bvar_forecast(
        panel.quarterly_core,
        country_iso="SYN",
        origin_date=origin,
        horizons=[0, 1, 2, 4, 8],
        n_draws=250,
    )
    assert len(fcsts) > 0
    assert not proj_df.empty

    gdp_fcsts = [f for f in fcsts if f.indicator_code == "GDP_REAL"]
    assert len(gdp_fcsts) == 5
    # Verify COVID volatility scaling selected > 1.0
    assert float(gdp_fcsts[0].drivers["covid_vol_scale"]) > 1.0
    # Verify h=0 and h=1 are distinct steps and quantiles are strictly monotonic & finite
    by_h = {f.horizon_steps: f for f in gdp_fcsts}
    assert by_h[0].target_period_label == "2026-Q4"
    assert by_h[1].target_period_label == "2027-Q1"
    assert by_h[0].point_forecast != by_h[1].point_forecast
    for f in gdp_fcsts:
        assert np.isfinite(f.point_forecast)
        assert f.q10 <= f.q25 <= f.q50 <= f.q75 <= f.q90
        # Without COVID scaling, 10pp 2020 shock would blow 80% fan width past 8pp; with scaling stay tight
        assert (f.q90 - f.q10) < 6.0


def test_nonlinear_lp_bottom_up_and_dra_dns_outputs() -> None:
    """Verify LP_NONLINEAR, BOTTOM_UP_GDP, and DRA_MACRO_DNS produce coherent finite forecasts."""
    panel = _make_synthetic_panel(include_covid_shock=True)
    origin = date(2026, 12, 31)

    lp_out = fit_nonlinear_lp_forecast(
        panel.quarterly_core,
        country_iso="SYN",
        origin_date=origin,
        horizons=[0, 1, 2, 4],
    )
    assert any(f.indicator_code == "GDP_REAL" for f in lp_out)
    for f in lp_out:
        assert np.isfinite(f.point_forecast)
        assert 0.0 <= float(f.drivers["regime_stress_state"]) <= 1.0

    bu_out = fit_bottom_up_gdp_forecast(panel, origin_date=origin, horizons=[0, 1, 2])
    bu_yoy = [f for f in bu_out if f.indicator_code == "GDP_REAL"]
    bu_saar = [f for f in bu_out if f.indicator_code == "GDP_REAL_QOQ_SAAR"]
    assert len(bu_yoy) == 3
    assert len(bu_saar) == 3
    for f in bu_out:
        assert np.isfinite(f.point_forecast)
        assert -5.0 < f.point_forecast < 10.0
        contribs = f.drivers["component_contributions_pp"]
        assert isinstance(contribs, dict)
        assert "Consumption" in contribs and "Residential Inv." in contribs and "Non-Res. Inv." in contribs

    dns_out = fit_dra_macro_dns_forecast(panel, origin_date=origin, horizons=[1, 2, 4], n_draws=200)
    inds = {f.indicator_code for f in dns_out}
    assert {"YIELD_02Y", "YIELD_05Y", "YIELD_10Y", "YIELD_30Y", "SLOPE_2S10S"}.issubset(inds)
    for f in dns_out:
        assert f.q10 <= f.q25 <= f.q50 <= f.q75 <= f.q90


def test_convex_stacking_weights_and_backtest_ensemble() -> None:
    """Convex stacking weights must lie on the simplex and favor lower-error models."""
    rng = np.random.default_rng(7)
    # Model 0 has low error (sd=0.2), Model 1 has large error (sd=2.0)
    err_mat = np.column_stack([rng.normal(0, 0.2, 20), rng.normal(0, 2.0, 20)])
    w = _solve_convex_stacking_weights(err_mat)
    assert len(w) == 2
    assert np.isclose(w.sum(), 1.0, atol=1e-6)
    assert np.all(w >= -1e-9)
    assert w[0] > 0.75

    # End-to-end mini backtest + stacking integration
    panel = _make_synthetic_panel(include_covid_shock=False)
    origin = date(2026, 12, 31)
    live = []
    live.extend(
        fit_ar_forecast(
            panel.quarterly_core["GDP_YOY"],
            country_iso="SYN",
            indicator_code="GDP_REAL",
            target_transform="YOY_PCT",
            origin_date=origin,
            horizons=[0, 1, 4],
        )
    )
    bvar_out, _ = fit_glp_bvar_forecast(
        panel.quarterly_core, country_iso="SYN", origin_date=origin, horizons=[0, 1, 4], n_draws=100
    )
    live.extend(bvar_out)
    live.extend(
        fit_nonlinear_lp_forecast(
            panel.quarterly_core, country_iso="SYN", origin_date=origin, horizons=[0, 1, 4]
        )
    )
    live.extend(fit_bottom_up_gdp_forecast(panel, origin_date=origin, horizons=[0, 1]))

    combined, metrics = run_country_backtest_and_stack(
        panel,
        live,
        n_origins=10,
        eval_horizons=(0, 1, 4),
        include_dfm_backtest=False,
    )
    ens = [f for f in combined if f.model_id == "ENSEMBLE_STACKED"]
    assert len(ens) > 0
    for f in ens:
        assert f.q10 <= f.q25 <= f.q50 <= f.q75 <= f.q90
        w_map = f.drivers["stacking_weights"]
        assert isinstance(w_map, dict)
        assert np.isclose(sum(w_map.values()), 1.0, atol=0.02)

    # Verify finite-sample split-conformal quantile correction: with n=6 and alpha=0.20,
    # ceil((6+1)*0.80)/6 = ceil(5.6)/6 = 6/6 = 1.0 -> must use max(|r|)!
    resids_6 = np.array([-0.1, 0.2, -0.3, 0.4, -0.5, 1.2])
    q10, q25, q50, q75, q90, is_conf = _split_conformal_quantiles(2.0, resids_6, se_fallback=0.1)
    assert is_conf is True
    assert np.isclose(q90 - 2.0, 1.2, atol=1e-4)
    assert np.isclose(2.0 - q10, 1.2, atol=1e-4)

    # Verify one-sided boom residuals (e.g. TWN AI surge where all OOS resids > 0) fall back to symmetric
    # split conformal so the lower wing NEVER collapses onto point_forecast!
    resids_boom = np.array([1.2, 2.5, 3.1, 4.0, 5.2, 6.4, 7.1, 8.5, 9.2])
    bq10, bq25, bq50, bq75, bq90, b_conf = _split_conformal_quantiles(10.0, resids_boom, se_fallback=1.0)
    assert b_conf is True
    assert bq10 < bq25 < bq50 < bq75 < bq90

    assert any(m.model_id == "ENSEMBLE_STACKED" for m in metrics)


def test_dfm_window_attribution_exact_additivity() -> None:
    """Single-pass Banbura-Modugno res.news() attribution must sum exactly to total window revision."""
    panel = _make_synthetic_panel(include_covid_shock=False)
    origin = date(2026, 12, 31)
    out = fit_dfm_nowcast(panel, origin_date=origin, horizons=[0, 1], is_backtest=False, compute_news=True)
    saar_q0 = next(
        (f for f in out if f.indicator_code == "GDP_REAL_QOQ_SAAR" and f.horizon_steps == 0),
        None,
    )
    assert saar_q0 is not None
    w_attr = saar_q0.drivers.get("window_attribution")
    assert isinstance(w_attr, dict)
    assert "45d" in w_attr
    b45 = w_attr["45d"]
    assert b45["attributionMethod"] == "banbura_modugno_res_news"
    drivers = b45["drivers"]
    assert len(drivers) > 0
    sum_saar = sum(float(d["impactSaarPp"]) for d in drivers)
    sum_yoy = sum(float(d["impactYoyPp"]) for d in drivers)
    assert np.isclose(sum_saar, float(b45["totalRevisionSaarPp"]), atol=0.02)
    assert np.isclose(sum_yoy, float(b45["totalRevisionYoyPp"]), atol=0.02)


def test_native_yoy_gdp_never_double_smooths_or_emits_fake_saar() -> None:
    """Native-YoY GDP economies (CHN, TWN) must forecast YoY directly without QoQ/SAAR fabrication."""
    from econwatch.forecasting.panel import CountryForecastPanel, is_native_yoy

    assert is_native_yoy("PCT", "LEVEL") is True
    assert is_native_yoy("PCT_YOY", "LEVEL") is True
    assert is_native_yoy("INDEX", "YOY_PCT") is False

    base = _make_synthetic_panel(include_covid_shock=False)
    # Construct a native-YoY panel: only GDP_YOY present (no GDP_QOQ_LOG, GDP_QOQ_SAAR, GDP_LEVEL)
    q_yoy_only = base.quarterly_core.drop(columns=["GDP_LEVEL", "GDP_QOQ_LOG", "GDP_QOQ_SAAR"], errors="ignore").copy()
    q_yoy_only.iloc[-3:, q_yoy_only.columns.get_loc("GDP_YOY")] = [5.4, 5.2, 4.8]
    native_panel = CountryForecastPanel(
        country_iso="TWN",
        as_of_date=base.as_of_date,
        quarterly_core=q_yoy_only,
        gdp_components_level=pd.DataFrame(index=pd.DatetimeIndex([])),
        gdp_components_yoy=pd.DataFrame(index=pd.DatetimeIndex([])),
        monthly_indicators=base.monthly_indicators,
        gdp_is_native_yoy=True,
    )
    origin = date(2026, 12, 31)
    assert fit_dfm_nowcast(native_panel, origin_date=origin, horizons=[0, 1]) == []
    bvar_out, _ = fit_glp_bvar_forecast(
        native_panel.quarterly_core, country_iso="TWN", origin_date=origin, horizons=[0, 1, 4], n_draws=80
    )
    assert any(f.indicator_code == "GDP_REAL" for f in bvar_out)
    assert not any(f.indicator_code == "GDP_REAL_QOQ_SAAR" for f in bvar_out)

    # N3 regression guard: native-YoY actualHistory selection must use `levels` (true YoY %), never 4Q-differenced `yoyValues`
    sample_native = {"units": "PCT_YOY", "transform": "LEVEL", "levels": [5.4, 5.2, 4.8, 4.5], "yoyValues": [0.2, -0.9, -0.4, -0.3]}
    chosen_vals = sample_native["levels"] if is_native_yoy(sample_native["units"], sample_native["transform"]) else sample_native["yoyValues"]
    assert chosen_vals == [5.4, 5.2, 4.8, 4.5]


def test_lp_nonlinear_resists_stale_predictors_and_long_horizon_explosion() -> None:
    """LP_NONLINEAR must anchor on the target's actual latest quarter, cap at h<=4, and keep Ridge alpha regularized."""
    panel = _make_synthetic_panel(include_covid_shock=True)
    qdf = panel.quarterly_core.copy()

    # Simulate CAN/EA20/FRA/GBR stale predictor lag: UNEMP & CORE_CPI_YOY end 3 quarters early
    # while GDP_YOY and CPI_YOY step up meaningfully in the latest 3 quarters.
    qdf.iloc[-4, qdf.columns.get_loc("GDP_YOY")] = 0.2
    qdf.iloc[-3:, qdf.columns.get_loc("GDP_YOY")] = [1.8, 2.3, 2.6]
    qdf.iloc[-4, qdf.columns.get_loc("CPI_YOY")] = 1.2
    qdf.iloc[-3:, qdf.columns.get_loc("CPI_YOY")] = [2.8, 3.3, 3.6]
    qdf.iloc[-3:, qdf.columns.get_loc("UNEMP")] = np.nan
    qdf.iloc[-3:, qdf.columns.get_loc("CORE_CPI_YOY")] = np.nan

    origin = date(2026, 12, 31)
    lp_out = fit_nonlinear_lp_forecast(
        qdf,
        country_iso="SYN",
        origin_date=origin,
        horizons=[0, 1, 2, 4, 6, 8],
    )
    assert len(lp_out) > 0

    # 1. Must cap direct LP at h <= 4 (no untested h=6,8 extrapolations)
    assert all(f.horizon_steps <= 4 for f in lp_out)
    # 2. Must not emit POLICY_RATE or YIELD_10Y (rates covered by BVAR/DNS/RW)
    assert not any(f.indicator_code in {"POLICY_RATE", "YIELD_10Y"} for f in lp_out)
    # 3. Must keep regularized alpha >= 10.0 across every emitted horizon
    for f in lp_out:
        assert float(f.drivers["ridge_alpha"]) >= 10.0

    # 4. Must anchor on latest published GDP_YOY (2.6%) and CPI_YOY (3.6%), NOT stale 3Q-ago values (0.2% / 1.2%)
    gdp_h0 = next(f for f in lp_out if f.indicator_code == "GDP_REAL" and f.horizon_steps == 0)
    cpi_h0 = next(f for f in lp_out if f.indicator_code == "CPI_HEADLINE" and f.horizon_steps == 0)
    assert gdp_h0.point_forecast > 1.5, f"GDP h=0 anchored on stale origin: {gdp_h0.point_forecast}"
    assert cpi_h0.point_forecast > 2.5, f"CPI h=0 anchored on stale origin: {cpi_h0.point_forecast}"


def test_bvar_dampen_companion_preserves_varx_equilibrium_with_exog() -> None:
    """_dampen_companion must include B_z @ exog_mean so VARX damping never double-counts exogenous drift."""
    from econwatch.forecasting.models.bvar_glp import _dampen_companion

    n, p, m_exog = 2, 1, 2
    # Persistent VARX with spectral radius 0.99 > 0.965 and strong positive exogenous spillover
    A_old = np.array([[0.99, 0.0], [0.02, 0.95]])
    B_z = np.array([[0.05, 0.04], [0.03, 0.06]])  # shape (n, m_exog)
    z_mean = np.array([2.5, 4.0])
    true_mu = np.array([2.0, 3.0])
    # Exact intercept producing true_mu at z_mean: c_old = (I - A_old) @ true_mu - B_z @ z_mean
    c_old = (np.eye(n) - A_old) @ true_mu - B_z @ z_mean

    # B_hat layout: [A_1^T; B_z^T; c^T] -> shape (n*p + m_exog + 1, n)
    B_hat = np.vstack([A_old.T, B_z.T, c_old.reshape(1, n)])
    B_damped = _dampen_companion(
        B_hat, n, p, max_eig=0.965, sample_mean=true_mu, m_exog=m_exog, exog_mean=z_mean
    )
    A_new = B_damped[:n, :].T
    B_z_new = B_damped[n : n + m_exog, :].T
    c_new = B_damped[-1, :]

    # Implied equilibrium at z_mean MUST stay anchored on true_mu (old buggy code shifted it by >+15pp!)
    eq_new = np.linalg.solve(np.eye(n) - A_new, c_new + B_z_new @ z_mean)
    assert np.allclose(eq_new, true_mu, atol=1e-4), f"VARX equilibrium drifted: {eq_new} vs {true_mu}"


def test_saudi_arabia_forecast_expansion_brent_dfm_and_pegged_fx_guard() -> None:
    """SAU is in 24-economy CORE, maps KSA/IMF IMTS trade, feeds causal Brent oil to DFM, and guards pegged FX."""
    from econwatch.forecasting.models.dfm_nowcast import _DFM_VAR_META
    from econwatch.forecasting.panel import OIL_EXPORTER_DFM_ISOS, PEGGED_USD_ISOS
    from econwatch.forecasting.runner import FORECAST_CORE_ISOS, FORECAST_WAVE2_ISOS
    from econwatch.gar import PEGGED_USD_ISOS as GAR_PEGGED_ISOS
    from econwatch.gar import USD_ETF_EQUITY_ISOS
    from econwatch.registry import compile_registry

    assert "SAU" in FORECAST_WAVE2_ISOS
    assert "SAU" in FORECAST_CORE_ISOS
    assert len(FORECAST_CORE_ISOS) == 24
    assert "SAU" in OIL_EXPORTER_DFM_ISOS
    assert "BRENT_OIL_LOG_MOM" in _DFM_VAR_META
    assert {"SAU", "ARE", "HKG"} <= PEGGED_USD_ISOS
    assert {"SAU", "ARE", "HKG"} <= GAR_PEGGED_ISOS
    assert "SAU" in USD_ETF_EQUITY_ISOS
    assert "NOR" not in USD_ETF_EQUITY_ISOS

    bundle = compile_registry()
    sau_eq = [
        r for r in bundle.rows if r.canonical_id == "SAU.EQUITY_INDEX" and r.is_active
    ]
    assert len(sau_eq) == 1
    assert sau_eq[0].series_id == "KSA"
    assert sau_eq[0].priority_rank == 1

    # ARG and THA also promoted from broken 1-tick indices to full-history ETFs
    for iso, etf in (("ARG", "ARGT"), ("THA", "THD")):
        eq_rows = [r for r in bundle.rows if r.canonical_id == f"{iso}.EQUITY_INDEX" and r.is_active]
        assert eq_rows and eq_rows[0].series_id == etf and eq_rows[0].priority_rank == 1

    # Direct IMF IMTS live monthly trade overrides for SAU at Rank 1
    for ind, sid in (
        ("EXPORTS_GOODS", "SAU.XG_FOB_USD.G001.M"),
        ("IMPORTS_GOODS", "SAU.MG_CIF_USD.G001.M"),
        ("TRADE_BALANCE", "SAU.TBG_USD.G001.M"),
    ):
        rows = sorted(
            [r for r in bundle.rows if r.canonical_id == f"SAU.{ind}" and r.is_active],
            key=lambda r: r.priority_rank,
        )
        assert rows[0].provider == "IMF_SDMX"
        assert rows[0].provider_dataset == "IMF.STA,IMTS"
        assert rows[0].series_id == sid
        assert rows[0].priority_rank == 1
        assert abs(rows[0].scale_multiplier - 1e-9) < 1e-15





