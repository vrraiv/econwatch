"""G10 Pilot (and scalable Global) multi-model forecast orchestrator and DuckDB writer."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass
from datetime import date

import pandas as pd
import polars as pl

from econwatch.config import Settings, get_settings
from econwatch.db.connection import connect_warehouse, export_gold_parquet
from econwatch.forecasting.backtest_ensemble import (
    BacktestMetricRow,
    run_country_backtest_and_stack,
)
from econwatch.forecasting.models.ar_benchmark import (
    fit_ar_forecast,
    fit_random_walk_yield_forecast,
)
from econwatch.forecasting.models.base import ForecastOutput
from econwatch.forecasting.models.bottom_up_gdp import fit_bottom_up_gdp_forecast
from econwatch.forecasting.models.bvar_glp import fit_glp_bvar_forecast
from econwatch.forecasting.models.dfm_nowcast import fit_dfm_nowcast
from econwatch.forecasting.models.dra_macro_dns import fit_dra_macro_dns_forecast
from econwatch.forecasting.models.local_projections import fit_nonlinear_lp_forecast
from econwatch.forecasting.panel import build_country_panel, date_to_quarter_end
from econwatch.quality.transforms import refresh_release_events


FORECAST_G10_ISOS: tuple[str, ...] = (
    "USA",
    "EA20",
    "DEU",
    "FRA",
    "ITA",
    "GBR",
    "JPN",
    "CAN",
    "AUS",
    "NZL",
    "CHE",
    "NOR",
    "SWE",
)

FORECAST_WAVE2_ISOS: tuple[str, ...] = (
    "ESP",
    "NLD",
    "POL",
    "CHN",
    "IND",
    "KOR",
    "TWN",
    "IDN",
    "BRA",
    "MEX",
)

FORECAST_CORE_ISOS: tuple[str, ...] = (*FORECAST_G10_ISOS, *FORECAST_WAVE2_ISOS)


@dataclass
class CountryForecastSummary:
    country_iso: str
    origin_date: str
    forecasts_written: int
    backtest_metrics_written: int
    models_active: list[str]
    gdp_nowcast_ens: float | None
    gdp_4q_ens: float | None
    cpi_4q_ens: float | None
    y10_4q_ens: float | None
    duration_ms: int


def run_forecast_pipeline(
    settings: Settings | None = None,
    *,
    tier: str = "CORE",
    countries_filter: list[str] | None = None,
    run_backtest: bool = True,
    horizons: list[int] | None = None,
) -> list[CountryForecastSummary]:
    """Run all 5 model classes + benchmarks + Conformalized Stacked Ensemble and persist to DuckDB."""
    cfg = settings or get_settings()
    hs = horizons or [0, 1, 2, 3, 4, 6, 8]
    model_run_id = str(uuid.uuid4())
    origin_q_end = date_to_quarter_end(date.today())

    with connect_warehouse(cfg, read_only=False) as conn:
        tier_u = tier.upper()
        if countries_filter:
            target_isos = [c.upper() for c in countries_filter]
        elif tier_u == "CORE":
            target_isos = list(FORECAST_CORE_ISOS)
        elif tier_u == "WAVE2":
            target_isos = list(FORECAST_WAVE2_ISOS)
        elif tier_u == "ALL":
            rows = conn.execute(
                "SELECT country_iso FROM dim_countries ORDER BY is_g10 DESC, country_iso"
            ).fetchall()
            target_isos = [r[0] for r in rows]
        else:
            rows = conn.execute(
                "SELECT country_iso FROM dim_countries WHERE tier = ? ORDER BY country_iso",
                [tier_u],
            ).fetchall()
            target_isos = [r[0] for r in rows]

        # Always run USA FIRST so US GLP-BVAR paths feed into ex-US G10 global spillover blocks!
        if "USA" in target_isos:
            target_isos = ["USA", *[c for c in target_isos if c != "USA"]]

        # Load USA historical global block up front even when running a non-US single country
        us_panel = build_country_panel(conn, "USA")
        us_exog_cols = [
            c
            for c in ("GDP_QOQ_LOG", "GDP_QOQ_SAAR", "GDP_YOY", "POLICY_RATE", "YIELD_10Y", "HY_OAS")
            if c in us_panel.quarterly_core.columns
        ]
        us_exog_history = us_panel.quarterly_core[us_exog_cols].copy() if us_exog_cols else pd.DataFrame()
        us_exog_future: pd.DataFrame | None = None

        if "USA" not in target_isos and not us_exog_history.empty:
            _, us_proj = fit_glp_bvar_forecast(
                us_panel.quarterly_core,
                country_iso="USA",
                origin_date=origin_q_end,
                horizons=[1, 2, 3, 4, 5, 6, 7, 8],
            )
            us_exog_future = us_proj

        all_forecasts: list[ForecastOutput] = []
        all_metrics: list[BacktestMetricRow] = []
        summaries: list[CountryForecastSummary] = []
        us_bvar_cache: dict[date, pd.DataFrame] = {}

        for iso in target_isos:
            t0 = time.perf_counter()
            panel = us_panel if iso == "USA" else build_country_panel(conn, iso)
            q_core = panel.quarterly_core
            if q_core.empty:
                continue

            live_list: list[ForecastOutput] = []

            # 1. Univariate Benchmarks (AR_BENCHMARK & RW_YIELD)
            for col_name, (ind_code, tfm) in [
                ("GDP_YOY", ("GDP_REAL", "YOY_PCT")),
                ("GDP_QOQ_SAAR", ("GDP_REAL_QOQ_SAAR", "QOQ_SAAR")),
                ("CPI_YOY", ("CPI_HEADLINE", "YOY_PCT")),
                ("CORE_CPI_YOY", ("CPI_CORE", "YOY_PCT")),
                ("UNEMP", ("UNEMPLOYMENT_RATE", "LEVEL")),
                ("POLICY_RATE", ("POLICY_RATE", "LEVEL")),
            ]:
                if col_name in q_core.columns:
                    ar_hs = [h for h in hs if h >= 1] if col_name == "POLICY_RATE" else hs
                    live_list.extend(
                        fit_ar_forecast(
                            q_core[col_name],
                            country_iso=iso,
                            indicator_code=ind_code,
                            target_transform=tfm,
                            origin_date=origin_q_end,
                            horizons=ar_hs,
                        )
                    )

            for col_name, ind_code in [
                ("YIELD_02Y", "YIELD_02Y"),
                ("YC_Y05", "YIELD_05Y"),
                ("YIELD_10Y", "YIELD_10Y"),
                ("YC_Y30", "YIELD_30Y"),
            ]:
                if col_name in q_core.columns:
                    live_list.extend(
                        fit_random_walk_yield_forecast(
                            q_core[col_name],
                            country_iso=iso,
                            indicator_code=ind_code,
                            target_transform="LEVEL",
                            origin_date=origin_q_end,
                            horizons=[h for h in hs if h >= 1],
                        )
                    )

            # 2. GLP Empirical-Bayes BVAR with COVID SV & Global US Spillovers
            bvar_fcsts, proj_df = fit_glp_bvar_forecast(
                q_core,
                country_iso=iso,
                origin_date=origin_q_end,
                horizons=hs,
                us_exog_history=None if iso == "USA" else us_exog_history,
                us_exog_future=None if iso == "USA" else us_exog_future,
            )
            live_list.extend(bvar_fcsts)
            if iso == "USA" and not proj_df.empty:
                us_exog_future = proj_df

            # 3. State-Dependent Regularized Local Projections
            live_list.extend(
                fit_nonlinear_lp_forecast(
                    q_core,
                    country_iso=iso,
                    origin_date=origin_q_end,
                    horizons=hs,
                    us_exog_history=None if iso == "USA" else us_exog_history,
                )
            )

            # 4. GDPNow-Style Bottom-Up Expenditure Component Bridge (Nowcast h=0..2Q)
            live_list.extend(
                fit_bottom_up_gdp_forecast(
                    panel,
                    origin_date=origin_q_end,
                    horizons=[h for h in hs if h <= 2],
                )
            )

            # 5. Mixed-Frequency State-Space Dynamic Factor Nowcaster (DynamicFactorMQ)
            live_list.extend(
                fit_dfm_nowcast(
                    panel,
                    origin_date=origin_q_end,
                    horizons=[h for h in hs if h <= 2],
                    compute_news=True,
                )
            )

            # 6. Diebold-Rudebusch-Aruoba Joint Macro-Yield DNS Curve Model
            live_list.extend(
                fit_dra_macro_dns_forecast(
                    panel,
                    origin_date=origin_q_end,
                    horizons=[h for h in hs if h >= 1],
                )
            )

            # 7. Expanding-Window Publication-Lag-Aware Backtest + Nested OOS Stacked Ensemble
            bt_metrics: list[BacktestMetricRow] = []
            if run_backtest:
                final_country_fcsts, bt_metrics = run_country_backtest_and_stack(
                    panel,
                    live_list,
                    us_exog_history=None if iso == "USA" else us_exog_history,
                    us_panel_full=None if iso == "USA" else us_panel,
                    us_bvar_cache=None if iso == "USA" else us_bvar_cache,
                    n_origins=16,
                    eval_horizons=(0, 1, 2, 4),
                    include_dfm_backtest=True,
                )
            else:
                final_country_fcsts = live_list

            all_forecasts.extend(final_country_fcsts)
            all_metrics.extend(bt_metrics)

            # Summary readout for CLI table
            def _pick_ens(ind: str, h_step: int) -> float | None:
                for f in final_country_fcsts:
                    if f.indicator_code == ind and f.horizon_steps == h_step and f.model_id == "ENSEMBLE_STACKED":
                        return f.point_forecast
                for f in final_country_fcsts:
                    if f.indicator_code == ind and f.horizon_steps == h_step and f.model_id == "BVAR_GLP_SV_GLOBAL":
                        return f.point_forecast
                return None

            models_present = sorted({f.model_id for f in final_country_fcsts})
            dur_ms = int((time.perf_counter() - t0) * 1000)
            summaries.append(
                CountryForecastSummary(
                    country_iso=iso,
                    origin_date=origin_q_end.isoformat(),
                    forecasts_written=len(final_country_fcsts),
                    backtest_metrics_written=len(bt_metrics),
                    models_active=models_present,
                    gdp_nowcast_ens=_pick_ens("GDP_REAL", 0),
                    gdp_4q_ens=_pick_ens("GDP_REAL", 4),
                    cpi_4q_ens=_pick_ens("CPI_HEADLINE", 4),
                    y10_4q_ens=_pick_ens("YIELD_10Y", 4),
                    duration_ms=dur_ms,
                )
            )

        # Persist forecasts & backtest metrics transactionally into DuckDB
        cur = conn.cursor()
        cur.execute("BEGIN TRANSACTION;")
        try:
            # Replace live forecasts ONLY for this origin_date so prior origins stay archived for surprise scoring
            for iso in target_isos:
                cur.execute(
                    "DELETE FROM forecasts WHERE canonical_id LIKE ? AND is_backtest = FALSE AND origin_date = ?",
                    [f"{iso}.%", origin_q_end],
                )
                if run_backtest:
                    cur.execute(
                        "DELETE FROM model_backtest_metrics WHERE country_iso = ?",
                        [iso],
                    )

            if all_forecasts:
                f_records = []
                for f in all_forecasts:
                    fid = hashlib.sha1(
                        f"{f.canonical_id}|{f.model_id}|{f.model_version}|{f.origin_date}|{f.target_date}|{f.target_transform}".encode()
                    ).hexdigest()[:24]
                    f_records.append(
                        {
                            "forecast_id": fid,
                            "model_run_id": model_run_id,
                            "canonical_id": f.canonical_id,
                            "model_family": f.model_family,
                            "model_id": f.model_id,
                            "model_version": f.model_version,
                            "origin_date": f.origin_date,
                            "is_backtest": f.is_backtest,
                            "target_date": f.target_date,
                            "target_period_label": f.target_period_label,
                            "horizon_steps": f.horizon_steps,
                            "horizon_unit": f.horizon_unit,
                            "horizon_bucket": f.horizon_bucket,
                            "target_transform": f.target_transform,
                            "point_forecast": f.point_forecast,
                            "q10": f.q10,
                            "q25": f.q25,
                            "q50": f.q50,
                            "q75": f.q75,
                            "q90": f.q90,
                            "std_error": f.std_error,
                            "backtest_rmse_ratio_vs_ar": f.backtest_rmse_ratio_vs_ar,
                            "drivers_json": json.dumps(f.drivers),
                        }
                    )
                fdf = pl.DataFrame(f_records).unique(subset=["forecast_id"], keep="last")
                cur.register("_fcst_df", fdf)
                try:
                    cur.execute(
                        """
                        INSERT OR REPLACE INTO forecasts (
                            forecast_id, model_run_id, canonical_id, model_family, model_id,
                            model_version, origin_date, is_backtest, target_date,
                            target_period_label, horizon_steps, horizon_unit, horizon_bucket,
                            target_transform, point_forecast, q10, q25, q50, q75, q90,
                            std_error, backtest_rmse_ratio_vs_ar, drivers_json, created_at
                        )
                        SELECT
                            forecast_id, model_run_id, canonical_id, model_family, model_id,
                            model_version, origin_date, is_backtest, target_date,
                            target_period_label, horizon_steps, horizon_unit, horizon_bucket,
                            target_transform, point_forecast, q10, q25, q50, q75, q90,
                            std_error, backtest_rmse_ratio_vs_ar, drivers_json, CURRENT_TIMESTAMP
                        FROM _fcst_df
                        """
                    )
                finally:
                    cur.unregister("_fcst_df")

            if all_metrics:
                m_records = []
                for m in all_metrics:
                    mid = hashlib.sha1(
                        f"{m.canonical_id}|{m.model_id}|{m.horizon_steps}".encode()
                    ).hexdigest()[:24]
                    m_records.append(
                        {
                            "metric_id": mid,
                            "model_run_id": model_run_id,
                            "country_iso": m.country_iso,
                            "canonical_id": m.canonical_id,
                            "model_family": m.model_family,
                            "model_id": m.model_id,
                            "horizon_steps": m.horizon_steps,
                            "n_eval_origins": m.n_eval_origins,
                            "rmse": m.rmse,
                            "mae": m.mae,
                            "crps": m.crps,
                            "rmse_ratio_vs_benchmark": m.rmse_ratio_vs_benchmark,
                            "directional_hit_rate": m.directional_hit_rate,
                            "ensemble_weight": m.ensemble_weight,
                        }
                    )
                mdf = pl.DataFrame(m_records).unique(subset=["metric_id"], keep="last")
                cur.register("_bt_metrics_df", mdf)
                try:
                    cur.execute(
                        """
                        INSERT OR REPLACE INTO model_backtest_metrics (
                            metric_id, model_run_id, country_iso, canonical_id, model_family,
                            model_id, horizon_steps, n_eval_origins, rmse, mae, crps,
                            rmse_ratio_vs_benchmark, directional_hit_rate, ensemble_weight, created_at
                        )
                        SELECT
                            metric_id, model_run_id, country_iso, canonical_id, model_family,
                            model_id, horizon_steps, n_eval_origins, rmse, mae, crps,
                            rmse_ratio_vs_benchmark, directional_hit_rate, ensemble_weight, CURRENT_TIMESTAMP
                        FROM _bt_metrics_df
                        """
                    )
                finally:
                    cur.unregister("_bt_metrics_df")

            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise
        finally:
            cur.close()

        refresh_release_events(conn)

    export_gold_parquet(cfg)
    return summaries
