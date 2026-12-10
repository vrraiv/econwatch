"""End-to-end tests for calendar quarter rollover, ragged-edge backcasts, g-1 pools & surprise scoring."""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from econwatch.config import Settings
from econwatch.db.connection import connect_warehouse
from econwatch.forecasting.backtest_ensemble import run_country_backtest_and_stack
from econwatch.forecasting.models.ar_benchmark import (
    complete_partial_quarter_from_monthly,
    fit_ar_forecast,
)
from econwatch.forecasting.models.base import horizon_bucket_for_quarter
from econwatch.forecasting.models.bvar_glp import fit_glp_bvar_forecast
from econwatch.forecasting.models.dfm_nowcast import fit_dfm_nowcast
from econwatch.forecasting.models.local_projections import fit_nonlinear_lp_forecast
from econwatch.forecasting.panel import (
    CountryForecastPanel,
    _resample_complete_quarter,
    add_quarters,
    build_country_panel,
    fit_fixed_tau_diebold_li,
    quarter_diff,
)
from econwatch.forecasting.runner import _filter_and_annotate_live_forecasts, run_forecast_pipeline
from econwatch.publish.compiler import compile_static_shards
from econwatch.reports.weekly import generate_weekly_report


def _make_panel_ending(
    last_gdp_q: str = "2026-09-30",
    last_mkt_q: str = "2026-12-31",
    *,
    iso: str = "USA",
    as_of: date = date(2027, 1, 2),
) -> CountryForecastPanel:
    rng = np.random.default_rng(7)
    q_idx = pd.date_range("2010-03-31", last_mkt_q, freq="QE")
    n_q = len(q_idx)
    gdp_lvl = np.zeros(n_q)
    gdp_lvl[0] = 1000.0
    cpi = np.zeros(n_q)
    core = np.zeros(n_q)
    unemp = np.zeros(n_q)
    pol = np.zeros(n_q)
    y02 = np.zeros(n_q)
    y05 = np.zeros(n_q)
    y10 = np.zeros(n_q)
    y30 = np.zeros(n_q)
    hy = np.zeros(n_q)
    cpi[0], core[0], unemp[0], pol[0] = 2.3, 2.2, 4.5, 3.5
    y02[0], y05[0], y10[0], y30[0], hy[0] = 3.6, 3.8, 4.1, 4.4, 3.8
    for t in range(1, n_q):
        q_g = 0.006 + 0.002 * rng.standard_normal()
        gdp_lvl[t] = gdp_lvl[t - 1] * math.exp(q_g)
        core[t] = 0.4 + 0.80 * core[t - 1] + rng.normal(0, 0.15)
        cpi[t] = core[t] + rng.normal(0, 0.2)
        unemp[t] = float(np.clip(0.8 + 0.82 * unemp[t - 1] + rng.normal(0, 0.12), 2.5, 10.0))
        pol[t] = float(np.clip(0.3 + 0.90 * pol[t - 1] + rng.normal(0, 0.10), 0.1, 7.0))
        y02[t] = 0.2 + 0.88 * y02[t - 1] + 0.08 * pol[t] + rng.normal(0, 0.12)
        y05[t] = 0.2 + 0.90 * y05[t - 1] + 0.06 * y02[t] + rng.normal(0, 0.11)
        y10[t] = 0.2 + 0.91 * y10[t - 1] + 0.05 * y05[t] + rng.normal(0, 0.10)
        y30[t] = 0.2 + 0.92 * y30[t - 1] + 0.04 * y10[t] + rng.normal(0, 0.09)
        hy[t] = float(np.clip(0.7 + 0.82 * hy[t - 1] + rng.normal(0, 0.25), 2.0, 9.0))

    gdp_ser = pd.Series(gdp_lvl, index=q_idx)
    gdp_yoy = (gdp_ser / gdp_ser.shift(4) - 1.0) * 100.0
    gdp_qoq_log = np.log(gdp_ser / gdp_ser.shift(1)) * 100.0
    gdp_qoq_saar = ((gdp_ser / gdp_ser.shift(1)) ** 4 - 1.0) * 100.0

    dl_l, dl_s, dl_c = np.zeros(n_q), np.zeros(n_q), np.zeros(n_q)
    for t in range(n_q):
        dl_l[t], dl_s[t], dl_c[t] = fit_fixed_tau_diebold_li(
            np.array([2.0, 5.0, 10.0, 30.0]),
            np.array([y02[t], y05[t], y10[t], y30[t]]),
        )

    q_core = pd.DataFrame(
        {
            "GDP_LEVEL": gdp_ser,
            "GDP_YOY": gdp_yoy,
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
    gdp_cut = pd.Timestamp(last_gdp_q)
    for col in ("GDP_LEVEL", "GDP_YOY", "GDP_QOQ_LOG", "GDP_QOQ_SAAR", "CPI_YOY", "CORE_CPI_YOY", "UNEMP"):
        q_core.loc[q_core.index > gdp_cut, col] = np.nan

    m_idx = pd.date_range("2010-01-31", "2026-12-31", freq="ME")
    n_m = len(m_idx)
    f = np.zeros(n_m)
    for t in range(1, n_m):
        f[t] = 0.7 * f[t - 1] + rng.standard_normal()
    m_df = pd.DataFrame(
        {
            "IND_PROD_LOG_MOM": 0.2 + 0.4 * f + rng.normal(0, 0.5, n_m),
            "RETAIL_SALES_LOG_MOM": 0.2 + 0.35 * f + rng.normal(0, 0.5, n_m),
            "EXPORTS_GOODS_LOG_MOM": 0.1 + 0.3 * f + rng.normal(0, 0.6, n_m),
            "IMPORTS_GOODS_LOG_MOM": 0.1 + 0.3 * f + rng.normal(0, 0.6, n_m),
            "OECD_CLI": 100.0 + 0.6 * f + rng.normal(0, 0.3, n_m),
            "CPI_HEADLINE_YOY": 2.4 + 0.2 * f + rng.normal(0, 0.25, n_m),
            "UNEMPLOYMENT_RATE": 4.2 - 0.15 * f + rng.normal(0, 0.1, n_m),
            "YIELD_10Y": 4.0 + 0.15 * f + rng.normal(0, 0.15, n_m),
            "EQUITY_INDEX_LOG_MOM": 0.5 + 0.6 * f + rng.normal(0, 1.5, n_m),
        },
        index=m_idx,
    )
    # Ragged edge: Dec-2026 missing for IP/Retail/CPI
    m_df.loc["2026-12-31", ["IND_PROD_LOG_MOM", "RETAIL_SALES_LOG_MOM", "CPI_HEADLINE_YOY"]] = np.nan

    complete_through = {
        col: q_core[col].dropna().index.max().date()
        for col in q_core.columns
        if q_core[col].notna().any()
    }
    return CountryForecastPanel(
        country_iso=iso,
        as_of_date=as_of,
        quarterly_core=q_core,
        gdp_components_level=pd.DataFrame(),
        gdp_components_yoy=pd.DataFrame(),
        monthly_indicators=m_df,
        latest_curve_meta={"beta3": 0.0, "tau1": 1.65, "tau2": 6.0, "has_30y": 1.0},
        gdp_is_native_yoy=False,
        complete_through=complete_through,
        months_observed={"CPI_YOY": {date(2026, 12, 31): 2}},
        partial_monthly_targets={"CPI_YOY": m_df["CPI_HEADLINE_YOY"].dropna()},
    )


def test_complete_quarter_and_partial_month_completion() -> None:
    """Partial 1- or 2-month quarters stay NaN in quarterly_core and complete cleanly with analytic SE_k."""
    m_idx = pd.date_range("2020-01-31", "2026-11-30", freq="ME")
    rng = np.random.default_rng(1)
    vals = 2.5 + np.cumsum(rng.normal(0, 0.20, len(m_idx)))
    s_m = pd.Series(vals, index=m_idx)

    q_vals, m_obs = _resample_complete_quarter(s_m, "M", "mean")
    assert pd.notna(q_vals.loc[pd.Timestamp("2026-09-30")])
    assert pd.isna(q_vals.loc[pd.Timestamp("2026-12-31")])
    assert m_obs[date(2026, 9, 30)] == 3
    assert m_obs[date(2026, 12, 31)] == 2

    res_2m = complete_partial_quarter_from_monthly(s_m, date(2026, 12, 31))
    res_1m = complete_partial_quarter_from_monthly(s_m.iloc[:-1], date(2026, 12, 31))
    assert res_2m is not None and res_1m is not None
    mean_2m, se_2m, obs_2m = res_2m
    _, se_1m, obs_1m = res_1m
    assert obs_2m == 2 and obs_1m == 1
    assert se_2m < se_1m
    # Observed Oct+Nov anchor the completed mean closely
    assert abs(mean_2m - float(s_m.tail(2).mean())) < 1.5

    # Verify partial-month conformal band scale strictly shrinks as months are observed (k=1 < k=2 < k=3)
    from econwatch.forecasting.backtest_ensemble import _split_conformal_quantiles

    oos_resids = np.array([-0.6, -0.4, -0.25, -0.1, 0.1, 0.25, 0.4, 0.6], dtype=float)
    s_k1 = math.sqrt(1 * 2 * 3 / 84.0)
    s_k2 = math.sqrt(2 * 3 * 5 / 84.0)
    s_k3 = math.sqrt(3 * 4 * 7 / 84.0)
    assert abs(s_k3 - 1.0) < 1e-9
    assert s_k1 < s_k2 < s_k3
    q10_1, _, _, _, q90_1, _ = _split_conformal_quantiles(2.5, oos_resids, 0.1, horizon_scale=s_k1)
    q10_2, _, _, _, q90_2, _ = _split_conformal_quantiles(2.5, oos_resids, 0.2, horizon_scale=s_k2)
    q10_3, _, _, _, q90_3, _ = _split_conformal_quantiles(2.5, oos_resids, 0.3, horizon_scale=s_k3)
    assert (q90_1 - q10_1) < (q90_2 - q10_2) < (q90_3 - q10_3)

    # Interior single-month gap (e.g. Oct 2025 shutdown omission) must NOT poison 2025-Q4 or 2026-Q4 YoY!
    full_m_idx = pd.date_range("2023-01-31", "2026-12-31", freq="ME")
    cpi_idx = pd.Series(100.0 * (1.002 ** np.arange(len(full_m_idx))), index=full_m_idx)
    cpi_with_hole = cpi_idx.drop(pd.Timestamp("2025-10-31"))
    q_hole, m_obs_hole = _resample_complete_quarter(cpi_with_hole, "M", "mean")
    yoy_hole = (q_hole / q_hole.shift(4) - 1.0) * 100.0
    assert pd.notna(q_hole.loc[pd.Timestamp("2025-12-31")])
    assert pd.notna(q_hole.loc[pd.Timestamp("2026-12-31")])
    assert pd.notna(yoy_hole.loc[pd.Timestamp("2026-12-31")])
    assert m_obs_hole[date(2026, 12, 31)] == 3


def test_horizon_bucket_and_eval_pool_lead_steps_and_yoy_saar_identity() -> None:
    """Verify BACKCAST bucket, nearest_eval(g-1) pool matching, and exact g=1 YoY-from-SAAR identity."""
    assert horizon_bucket_for_quarter(-2) == "BACKCAST"
    assert horizon_bucket_for_quarter(-1) == "BACKCAST"
    assert horizon_bucket_for_quarter(0) == "NOWCAST"
    assert horizon_bucket_for_quarter(1) == "NEAR_TERM"
    assert horizon_bucket_for_quarter(4) == "MEDIUM_TERM"

    origin_jan2 = date(2027, 3, 31)
    panel = _make_panel_ending("2026-09-30", "2026-12-31", as_of=date(2027, 1, 2))
    hs = list(range(-2, 9))

    live = []
    for col, (ind, tfm) in [
        ("GDP_YOY", ("GDP_REAL", "YOY_PCT")),
        ("GDP_QOQ_SAAR", ("GDP_REAL_QOQ_SAAR", "QOQ_SAAR")),
        ("CPI_YOY", ("CPI_HEADLINE", "YOY_PCT")),
    ]:
        live.extend(
            fit_ar_forecast(
                panel.quarterly_core[col],
                country_iso="USA",
                indicator_code=ind,
                target_transform=tfm,
                origin_date=origin_jan2,
                horizons=hs,
                partial_monthly=panel.partial_monthly_targets.get(col),
            )
        )
    bvar_out, _ = fit_glp_bvar_forecast(
        panel.quarterly_core,
        country_iso="USA",
        origin_date=origin_jan2,
        horizons=hs,
        n_draws=80,
    )
    live.extend(bvar_out)
    live.extend(
        fit_nonlinear_lp_forecast(
            panel.quarterly_core,
            country_iso="USA",
            origin_date=origin_jan2,
            horizons=hs,
        )
    )

    # Guard check: neither BVAR nor LP emitted h <= 0 for already-observed POLICY_RATE / YIELD_10Y
    for f in live:
        if f.indicator_code in {"POLICY_RATE", "YIELD_10Y"}:
            assert f.horizon_steps >= 1

    filtered = _filter_and_annotate_live_forecasts(live, panel, origin_jan2)
    final_fcsts, _ = run_country_backtest_and_stack(
        panel,
        filtered,
        n_origins=10,
        eval_horizons=(0, 1, 2, 4),
        include_dfm_backtest=False,
    )

    ens_gdp_yoy = {
        f.horizon_steps: f
        for f in final_fcsts
        if f.model_id == "ENSEMBLE_STACKED" and f.indicator_code == "GDP_REAL"
    }
    ens_gdp_saar = {
        f.horizon_steps: f
        for f in final_fcsts
        if f.model_id == "ENSEMBLE_STACKED" and f.indicator_code == "GDP_REAL_QOQ_SAAR"
    }
    assert -1 in ens_gdp_yoy and 0 in ens_gdp_yoy and 5 in ens_gdp_yoy and 7 in ens_gdp_yoy
    assert -2 not in ens_gdp_yoy  # 2026-Q3 already published!

    # Pool matching: Jan 2 h=-1 -> g=1 -> pool e=0; Jan 2 h=0 -> g=2 -> pool e=1!
    assert ens_gdp_yoy[-1].lead_steps == 1
    assert ens_gdp_yoy[-1].drivers["eval_pool_horizon"] == 0
    assert ens_gdp_yoy[-1].horizon_bucket == "BACKCAST"
    assert ens_gdp_yoy[0].lead_steps == 2
    assert ens_gdp_yoy[0].drivers["eval_pool_horizon"] == 1

    # Exact g=1 accounting identity between SAAR and YoY ensembles for 2026-Q4
    l_m1 = float(panel.quarterly_core.loc[pd.Timestamp("2026-09-30"), "GDP_LEVEL"])
    l_m4 = float(panel.quarterly_core.loc[pd.Timestamp("2025-12-31"), "GDP_LEVEL"])
    expected_yoy = ((l_m1 / l_m4) * ((1.0 + ens_gdp_saar[-1].point_forecast / 100.0) ** 0.25) - 1.0) * 100.0
    assert abs(ens_gdp_yoy[-1].point_forecast - expected_yoy) < 0.005
    assert ens_gdp_yoy[-1].drivers.get("yoy_derived_from_saar_g1") is True


def test_dfm_news_anchored_on_backcast_quarter_and_additive() -> None:
    """On Jan 2 (2026-Q4 unpublished), DFM anchors res.news() on 2026-Q4 and impacts sum to total revision."""
    origin_jan2 = date(2027, 3, 31)
    panel = _make_panel_ending("2026-09-30", "2026-12-31", as_of=date(2027, 1, 2))
    out = fit_dfm_nowcast(panel, origin_date=origin_jan2, horizons=[-1, 0, 1, 2], compute_news=True)
    saar_rows = {f.horizon_steps: f for f in out if f.indicator_code == "GDP_REAL_QOQ_SAAR"}
    assert -1 in saar_rows and 0 in saar_rows
    back_row = saar_rows[-1]
    assert back_row.horizon_bucket == "BACKCAST"
    assert back_row.target_period_label == "2026-Q4"
    assert back_row.drivers.get("news_target_period") == "2026-Q4"
    assert "window_attribution" in back_row.drivers
    # News attribution must be attached to backcast anchor (-1), NOT h=0
    assert "window_attribution" not in saar_rows[0].drivers
    w45 = back_row.drivers["window_attribution"].get("45d")
    if w45 and w45.get("drivers"):
        sum_imp = sum(float(d["impactSaarPp"]) for d in w45["drivers"])
        assert abs(sum_imp - float(w45["totalRevisionSaarPp"])) < 0.05


def _seed_synthetic_warehouse(tmp_path: Path) -> Settings:
    real_repo_root = Path(__file__).resolve().parents[1]
    cfg = Settings(
        repo_root=tmp_path,
        config_dir=real_repo_root / "config",
        data_dir=tmp_path / "data",
        web_data_dir=tmp_path / "web_data",
    )
    with connect_warehouse(cfg, read_only=False) as conn:
        countries = [
            ("USA", "US", "United States", "Americas", "G10", "USD", "Fed", True, True, True, False),
            ("CHN", "CN", "China", "Asia", "G20_NON_G10", "CNY", "PBoC", False, True, False, False),
            ("NOR", "NO", "Norway", "Europe", "G10", "NOK", "Norges Bank", True, False, True, False),
        ]
        conn.executemany(
            """
            INSERT INTO dim_countries (
                country_iso, iso2, name, region, tier, currency, central_bank,
                is_g10, is_g20, is_oecd, is_eurozone_member
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            countries,
        )
        indicators = [
            ("GDP_REAL", "Real GDP", "Real GDP", "GROWTH", "Q", "INDEX", "QOQ_SAAR", True, 35, 30, "Real GDP"),
            ("CPI_HEADLINE", "Headline CPI", "CPI", "INFLATION", "M", "INDEX", "YOY_PCT", False, 15, 15, "CPI"),
            ("UNEMPLOYMENT_RATE", "Unemployment", "Unemp", "LABOR", "M", "PCT", "LEVEL", False, 20, 15, "Unemp"),
            ("POLICY_RATE", "Policy Rate", "Rate", "MONETARY", "D", "PCT", "LEVEL", False, 1, 7, "Rate"),
            ("YIELD_10Y", "10Y Yield", "10Y", "MONETARY", "D", "PCT", "LEVEL", False, 1, 7, "10Y"),
        ]
        conn.executemany(
            """
            INSERT INTO dim_indicators (
                indicator_code, name, short_name, category, default_frequency,
                default_units, default_transform, higher_is_expansionary,
                expected_release_lag_days, staleness_buffer_days, description
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            indicators,
        )

        rng = np.random.default_rng(123)
        q_dates = pd.date_range("2012-03-31", "2026-09-30", freq="QE")
        m_dates = pd.date_range("2012-01-31", "2026-11-30", freq="ME")
        d_dates = pd.date_range("2012-03-31", "2026-12-31", freq="ME")

        reg_rows = []
        obs_rows = []

        for iso, tier in [("USA", "G10"), ("CHN", "G20_NON_G10"), ("NOR", "G10")]:
            # GDP_REAL (USA & NOR levels, CHN native YoY%; NOR ends at 2026-Q2 = 2Q lag on Jan 2!)
            is_chn = iso == "CHN"
            gdp_uid = f"TEST:{iso}:GDP_REAL"
            reg_rows.append(
                (
                    gdp_uid,
                    f"{iso}.GDP_REAL",
                    iso,
                    tier,
                    "GDP_REAL",
                    "GROWTH",
                    "TEST",
                    "NA",
                    f"GDP_{iso}",
                    "Q",
                    "PCT" if is_chn else "INDEX",
                    "LEVEL" if is_chn else "QOQ_SAAR",
                    "SA",
                    35,
                    30,
                    1,
                )
            )
            lvl = 100.0
            for qd in q_dates:
                if iso == "NOR" and qd.date() > date(2026, 6, 30):
                    continue
                lvl *= 1.0055 + rng.normal(0, 0.002)
                val = (4.8 + rng.normal(0, 0.35)) if is_chn else lvl
                # Use FRED-style quarter-start date for USA to test quarter-end normalization!
                obs_dt = date(qd.year, qd.month - 2, 1) if iso == "USA" else qd.date()
                ql = f"{qd.year}-Q{(qd.month - 1) // 3 + 1}"
                obs_rows.append((gdp_uid, f"{iso}.GDP_REAL", obs_dt, ql, date(1900, 1, 1), True, float(val), float(val), "VALID"))

            # Monthly CPI_HEADLINE (ends 2026-11 -> 2026-Q4 has 2 months only!)
            cpi_uid = f"TEST:{iso}:CPI_HEADLINE"
            reg_rows.append((cpi_uid, f"{iso}.CPI_HEADLINE", iso, tier, "CPI_HEADLINE", "INFLATION", "TEST", "CPI", f"CPI_{iso}", "M", "INDEX", "YOY_PCT", "NSA", 15, 15, 1))
            cpi_lvl = 100.0
            for md in m_dates:
                cpi_lvl *= 1.002 + rng.normal(0, 0.0008)
                obs_rows.append((cpi_uid, f"{iso}.CPI_HEADLINE", md.date(), md.strftime("%Y-%m"), date(1900, 1, 1), True, float(cpi_lvl), float(cpi_lvl), "VALID"))

            # Monthly UNEMPLOYMENT_RATE: make NOR stale at 2025-12-31 (>2Q behind prev_q!)
            u_uid = f"TEST:{iso}:UNEMPLOYMENT_RATE"
            reg_rows.append((u_uid, f"{iso}.UNEMPLOYMENT_RATE", iso, tier, "UNEMPLOYMENT_RATE", "LABOR", "TEST", "LAB", f"U_{iso}", "M", "PCT", "LEVEL", "SA", 20, 15, 1))
            u_val = 4.2
            for md in m_dates:
                if iso == "NOR" and md.date() > date(2025, 12, 31):
                    continue
                u_val = float(np.clip(u_val + rng.normal(0, 0.08), 2.5, 9.0))
                obs_rows.append((u_uid, f"{iso}.UNEMPLOYMENT_RATE", md.date(), md.strftime("%Y-%m"), date(1900, 1, 1), True, u_val, u_val, "VALID"))

            # Policy rate & 10Y yield through 2026-12-31
            for ind_code, base_v in [("POLICY_RATE", 3.5), ("YIELD_10Y", 4.1)]:
                m_uid = f"TEST:{iso}:{ind_code}"
                reg_rows.append((m_uid, f"{iso}.{ind_code}", iso, tier, ind_code, "MONETARY", "TEST", "MKT", f"{ind_code}_{iso}", "D", "PCT", "LEVEL", "NONE", 1, 7, 1))
                v = base_v
                for dd in d_dates:
                    v = float(np.clip(v + rng.normal(0, 0.08), 0.25, 7.5))
                    obs_rows.append((m_uid, f"{iso}.{ind_code}", dd.date(), dd.date().isoformat(), date(1900, 1, 1), True, v, v, "VALID"))

        conn.executemany(
            """
            INSERT INTO series_registry (
                series_uid, canonical_id, country_iso, country_tier, indicator_code, category,
                provider, provider_dataset, series_id, frequency, units, transform,
                seasonal_adj, expected_release_lag_days, staleness_buffer_days, priority_rank
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            reg_rows,
        )
        conn.executemany(
            """
            INSERT INTO observations (
                series_uid, canonical_id, obs_date, period_label, vintage_date,
                is_latest_vintage, value_raw, value_canonical, quality_status, run_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'test-run')
            """,
            obs_rows,
        )
    return cfg


def test_rollover_lifecycle_jan2_jan18_feb15_end_to_end(tmp_path: Path) -> None:
    """Full lifecycle test: Dec 31 prior origin -> Jan 2 (all backcast + 2Q lag + stale cap) -> Jan 18 -> Feb 15."""
    cfg = _seed_synthetic_warehouse(tmp_path)

    # Seed a prior-origin (2026-12-31) zombie candidate row to verify per-country MAX(origin_date) drops it on Jan 2
    with connect_warehouse(cfg, read_only=False) as conn:
        conn.execute(
            """
            INSERT INTO forecasts (
                forecast_id, model_run_id, canonical_id, model_family, model_id, model_version,
                origin_date, is_backtest, target_date, target_period_label, horizon_steps,
                horizon_unit, horizon_bucket, target_transform, point_forecast,
                q10, q25, q50, q75, q90, std_error, drivers_json
            ) VALUES (
                'zombie_prior_origin_1', 'run-q4', 'USA.GDP_REAL', 'NOWCAST', 'LEGACY_ZOMBIE_MODEL', '1.0',
                DATE '2026-12-31', FALSE, DATE '2026-12-31', '2026-Q4', 0,
                'Q', 'NOWCAST', 'YOY_PCT', 9.99, 8.0, 9.0, 9.99, 11.0, 12.0, 0.5, '{}'
            )
            """
        )

    # --- PASS 1: Jan 2, 2027 (origin = 2027-Q1; USA/CHN at 26Q3, NOR at 26Q2, NOR UNEMP stale at 25Q4) ---
    run_forecast_pipeline(
        cfg,
        countries_filter=["USA", "CHN", "NOR"],
        run_backtest=True,
        as_of=date(2027, 1, 2),
        backtest_origins=8,
    )
    compile_static_shards(cfg, out_dir=cfg.web_data_dir, as_of=date(2027, 1, 2))
    matrix = json.loads((cfg.web_data_dir / "forecasts" / "matrix_latest.json").read_text(encoding="utf-8"))

    # Prior-origin zombie model row must NOT leak into live forecasts after Jan 1 rollover!
    assert not any(f["modelId"] == "LEGACY_ZOMBIE_MODEL" for f in matrix["forecasts"])

    # Disjointness: no target_period appears in BOTH actualHistory and live forecasts
    actual_hist = matrix["actualHistory"]
    for f in matrix["forecasts"]:
        hist = actual_hist.get(f["canonicalId"])
        if hist and hist["periods"]:
            assert f["targetPeriod"] > hist["periods"][-1], f"Overlap for {f['canonicalId']} {f['targetPeriod']}"

    # Partial 2-month Q4 CPI must NOT appear in actualHistory
    assert "2026-Q4" not in actual_hist["USA.CPI_HEADLINE"]["periods"]
    # Stale NOR.UNEMPLOYMENT_RATE (2025-Q4) must have ZERO live forecasts
    assert not any(f["canonicalId"] == "NOR.UNEMPLOYMENT_RATE" for f in matrix["forecasts"])
    # 2Q-lagged NOR GDP must emit BOTH 2026-Q3 (h=-2) and 2026-Q4 (h=-1) backcasts!
    nor_gdp_periods = {
        f["targetPeriod"]
        for f in matrix["forecasts"]
        if f["canonicalId"] == "NOR.GDP_REAL" and f["modelId"] == "ENSEMBLE_STACKED"
    }
    assert "2026-Q3" in nor_gdp_periods and "2026-Q4" in nor_gdp_periods and "2027-Q1" in nor_gdp_periods

    # WEO GDP table on Jan 2: Q-1 (2026-Q4) non-null backcast for all 3, priorYearIsEst=True, 2028F has all 4 Qs
    weo = matrix["weoGdpTable"]
    assert weo["originPeriod"] == "2027-Q1"
    assert weo["quarterHeaders"][0] == "2026-Q4"
    rows_by_iso = {r["countryIso"]: r for r in weo["rows"]}
    for iso in ("USA", "CHN", "NOR"):
        r = rows_by_iso[iso]
        assert r["priorYearIsEst"] is True
        assert r["quarters"][0]["period"] == "2026-Q4"
        assert r["quarters"][0]["value"] is not None
        assert r["quarters"][0]["status"] == "backcast"
        assert r["nextYearFcst"] is not None

    # Verify USA 2026 annual average matches exact chained level-weighted formula
    with connect_warehouse(cfg, read_only=True) as conn:
        usa_panel = build_country_panel(conn, "USA", as_of=date(2027, 1, 2))
    q_lvl = usa_panel.quarterly_core["GDP_LEVEL"].dropna()
    sum_2025 = sum(float(q_lvl.loc[pd.Timestamp(f"2025-{m:02d}-{d:02d}")]) for m, d in [(3, 31), (6, 30), (9, 30), (12, 31)])
    usa_q4_saar = rows_by_iso["USA"]["quartersSaar"][0]["value"]
    l_26q3 = float(q_lvl.loc[pd.Timestamp("2026-09-30")])
    l_26q4_est = l_26q3 * ((1.0 + usa_q4_saar / 100.0) ** 0.25)
    sum_2026 = float(q_lvl.loc[pd.Timestamp("2026-03-31")]) + float(q_lvl.loc[pd.Timestamp("2026-06-30")]) + l_26q3 + l_26q4_est
    expected_2026_avg = round((sum_2026 / sum_2025 - 1.0) * 100.0, 2)
    assert abs(rows_by_iso["USA"]["priorYearAvg"] - expected_2026_avg) <= 0.02

    # Weekly report on Jan 2 tracks 2026-Q4 backcast
    wk_jan2 = generate_weekly_report(cfg, as_of=date(2027, 1, 2))["report"]
    wk_moves_j2 = {m["countryIso"]: m for m in wk_jan2["forecastMoves"]}
    assert wk_moves_j2["USA"]["targetPeriod"] == "2026-Q4"
    assert wk_moves_j2["USA"]["targetKind"] == "backcast"

    # --- PASS 2: Jan 18, 2027 (CHN publishes 2026-Q4 GDP actual!) ---
    with connect_warehouse(cfg, read_only=False) as conn:
        conn.execute(
            """
            INSERT INTO observations (
                series_uid, canonical_id, obs_date, period_label, vintage_date,
                is_latest_vintage, value_raw, value_canonical, quality_status, run_id
            ) VALUES ('TEST:CHN:GDP_REAL', 'CHN.GDP_REAL', DATE '2026-12-31', '2026-Q4',
                      DATE '2027-01-18', TRUE, 5.15, 5.15, 'VALID', 'test-run-j18')
            """
        )
    run_forecast_pipeline(
        cfg,
        countries_filter=["USA", "CHN", "NOR"],
        run_backtest=True,
        as_of=date(2027, 1, 18),
        backtest_origins=8,
    )
    # Pre-release CHN 2026-12-31 forecast must survive target-aware delete & populate release_events surprise!
    with connect_warehouse(cfg, read_only=True) as conn:
        chn_rel = conn.execute(
            """
            SELECT period_label, model_expected_value, surprise_zscore
            FROM release_events
            WHERE canonical_id = 'CHN.GDP_REAL'
            """
        ).fetchone()
    assert chn_rel is not None
    assert chn_rel[0] == "2026-Q4"
    assert chn_rel[1] is not None and chn_rel[2] is not None

    compile_static_shards(cfg, out_dir=cfg.web_data_dir, as_of=date(2027, 1, 18))
    matrix_j18 = json.loads((cfg.web_data_dir / "forecasts" / "matrix_latest.json").read_text(encoding="utf-8"))
    # Live shard must NOT contain CHN 2026-Q4 as a forecast (disjointness filter!)
    assert not any(
        f["canonicalId"] == "CHN.GDP_REAL" and f["targetPeriod"] == "2026-Q4"
        for f in matrix_j18["forecasts"]
    )
    rows_j18 = {r["countryIso"]: r for r in matrix_j18["weoGdpTable"]["rows"]}
    assert rows_j18["CHN"]["quarters"][0]["status"] == "actual"
    assert rows_j18["CHN"]["priorYearIsEst"] is False
    assert rows_j18["USA"]["quarters"][0]["status"] == "backcast"
    assert rows_j18["USA"]["priorYearIsEst"] is True

    # Weekly report on Jan 18: CHN rolls to 2027-Q1 nowcast while USA stays on 2026-Q4 backcast!
    wk_j18 = generate_weekly_report(cfg, as_of=date(2027, 1, 18))["report"]
    wk_moves_j18 = {m["countryIso"]: m for m in wk_j18["forecastMoves"]}
    assert wk_moves_j18["CHN"]["targetPeriod"] == "2027-Q1"
    assert wk_moves_j18["CHN"]["targetKind"] == "nowcast"
    assert wk_moves_j18["USA"]["targetPeriod"] == "2026-Q4"
    assert wk_moves_j18["USA"]["targetKind"] == "backcast"

    # --- PASS 3: Feb 15, 2027 (USA publishes 2026-Q4 with FRED quarter-start obs_date 2026-10-01!) ---
    with connect_warehouse(cfg, read_only=False) as conn:
        new_usa_lvl = l_26q3 * 1.007
        conn.execute(
            """
            INSERT INTO observations (
                series_uid, canonical_id, obs_date, period_label, vintage_date,
                is_latest_vintage, value_raw, value_canonical, quality_status, run_id
            ) VALUES ('TEST:USA:GDP_REAL', 'USA.GDP_REAL', DATE '2026-10-01', '2026-Q4',
                      DATE '2027-02-15', TRUE, ?, ?, 'VALID', 'test-run-f15')
            """,
            [new_usa_lvl, new_usa_lvl],
        )
    run_forecast_pipeline(
        cfg,
        countries_filter=["USA"],
        run_backtest=True,
        as_of=date(2027, 2, 15),
        backtest_origins=8,
    )
    with connect_warehouse(cfg, read_only=True) as conn:
        usa_rel = conn.execute(
            """
            SELECT period_label, model_expected_value, surprise_zscore
            FROM release_events
            WHERE canonical_id = 'USA.GDP_REAL'
            """
        ).fetchone()
    assert usa_rel is not None
    assert usa_rel[0] == "2026-Q4"
    assert usa_rel[1] is not None and usa_rel[2] is not None

    compile_static_shards(cfg, out_dir=cfg.web_data_dir, as_of=date(2027, 2, 15))
    matrix_f15 = json.loads((cfg.web_data_dir / "forecasts" / "matrix_latest.json").read_text(encoding="utf-8"))
    rows_f15 = {r["countryIso"]: r for r in matrix_f15["weoGdpTable"]["rows"]}
    assert rows_f15["USA"]["quarters"][0]["status"] == "actual"
    assert rows_f15["USA"]["priorYearIsEst"] is False
    assert not any(
        f["canonicalId"] == "USA.GDP_REAL" and f["targetPeriod"] == "2026-Q4"
        for f in matrix_f15["forecasts"]
    )
