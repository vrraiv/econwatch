"""Orchestrator for High-Frequency Growth-at-Risk (GaR) & Early Warning System (EWS) pipeline."""

from __future__ import annotations

import json
import time
import uuid
from datetime import date, timedelta
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from econwatch.config import Settings, get_settings
from econwatch.db.connection import connect_warehouse
from econwatch.forecasting.panel import add_quarters, date_to_quarter_end, quarter_label
from econwatch.gar import (
    GAR_CORE_ISOS,
    GAR_EXTENDED_ISOS,
    GAR_TAUS,
    LIVE_MIN_FCI_COVERAGE,
    LIVE_MIN_TRAIN_PAIRS,
)
from econwatch.gar.backtest import apply_conformal_and_rearrange, run_gar_backtest
from econwatch.gar.ews import compute_ews_panel
from econwatch.gar.fci import CountryFciResult, compute_country_fci
from econwatch.gar.panel import (
    GarWarehouseCache,
    load_gar_warehouse_cache,
    week_ending_friday,
)
from econwatch.gar.quantile_model import (
    CountryHorizonDesign,
    build_country_horizon_design,
    compute_gar_waterfall,
    fit_joint_l1_panel_qr,
)
from econwatch.gar.skew_t import (
    build_density_grid,
    estimate_pooled_nu,
    fit_skewt_to_quantiles,
    rearrange_quantiles,
)


def _bulk_upsert(
    conn: duckdb.DuckDBPyConnection,
    table: str,
    columns: list[str],
    rows: list[tuple[Any, ...]],
) -> int:
    """High-throughput DuckDB bulk upsert via temporary DataFrame view (~200x faster than executemany)."""
    if not rows:
        return 0
    df = pd.DataFrame(rows, columns=columns)
    view_name = f"_tmp_{table}"
    conn.register(view_name, df)
    try:
        cols_sql = ", ".join(columns)
        conn.execute(
            f"INSERT OR REPLACE INTO {table} ({cols_sql}, updated_at) "
            f"SELECT {cols_sql}, CURRENT_TIMESTAMP FROM {view_name}"
        )
    finally:
        conn.unregister(view_name)
    return len(rows)


def _persist_fci(
    conn: duckdb.DuckDBPyConnection,
    fci_by_country: dict[str, CountryFciResult],
    run_id: str,
) -> int:
    rows: list[tuple[Any, ...]] = []
    for iso, res in fci_by_country.items():
        if res.df.empty:
            continue
        last_idx = len(res.df) - 1
        for i, (ts, r) in enumerate(res.df.iterrows()):
            obs_dt = ts.date()
            iso_yr, iso_wk, _ = obs_dt.isocalendar()
            comp_json = json.dumps(res.latest_components) if i == last_idx else None
            rows.append(
                (
                    iso,
                    obs_dt,
                    r["data_through_date"],
                    bool(r["is_partial"]),
                    f"{iso_yr}-W{iso_wk:02d}",
                    round(float(r["fci_ewma13w"]), 4),
                    round(float(r["fci_spot_1w"]), 4),
                    round(float(r["fci_percentile"]), 1) if np.isfinite(r["fci_percentile"]) else None,
                    str(r["regime_label"]),
                    res.fci_tier,
                    round(float(r["coverage_weight"]), 4),
                    round(float(r["fci_scale_s"]), 4),
                    round(float(r["chg_1w"]), 4) if np.isfinite(r["chg_1w"]) else None,
                    round(float(r["chg_4w"]), 4) if np.isfinite(r["chg_4w"]) else None,
                    round(float(r["chg_13w"]), 4) if np.isfinite(r["chg_13w"]) else None,
                    round(float(r["rates_short_contrib"]), 4) if np.isfinite(r["rates_short_contrib"]) else None,
                    round(float(r["term_curve_contrib"]), 4) if np.isfinite(r["term_curve_contrib"]) else None,
                    round(float(r["credit_stress_contrib"]), 4) if np.isfinite(r["credit_stress_contrib"]) else None,
                    round(float(r["equity_price_contrib"]), 4) if np.isfinite(r["equity_price_contrib"]) else None,
                    round(float(r["market_vol_contrib"]), 4) if np.isfinite(r["market_vol_contrib"]) else None,
                    round(float(r["external_fx_contrib"]), 4) if np.isfinite(r["external_fx_contrib"]) else None,
                    comp_json,
                    run_id,
                )
            )
    cols = [
        "country_iso", "obs_date", "data_through_date", "is_partial", "period_label",
        "fci_ewma13w", "fci_spot_1w", "fci_percentile", "regime_label", "fci_tier",
        "coverage_weight", "fci_scale_s", "chg_1w", "chg_4w", "chg_13w",
        "rates_short_contrib", "term_curve_contrib", "credit_stress_contrib",
        "equity_price_contrib", "market_vol_contrib", "external_fx_contrib",
        "components_json", "model_run_id",
    ]
    return _bulk_upsert(conn, "gar_fci_weekly", cols, rows)


def _persist_ews(
    conn: duckdb.DuckDBPyConnection,
    ews_by_country: dict[str, pd.DataFrame],
    latest_pillars: dict[str, dict[str, Any]],
    run_id: str,
) -> int:
    rows: list[tuple[Any, ...]] = []
    for iso, df in ews_by_country.items():
        if df.empty:
            continue
        last_idx = len(df) - 1
        for i, (ts, r) in enumerate(df.iterrows()):
            obs_dt = ts.date()
            p_json = json.dumps(latest_pillars.get(iso, {})) if i == last_idx else None
            def _opt(val: Any) -> float | None:
                return round(float(val), 4) if val is not None and np.isfinite(val) else None
            rows.append(
                (
                    iso,
                    obs_dt,
                    quarter_label(obs_dt),
                    round(float(r["ews_zscore"]), 4),
                    round(float(r["ews_score_0_100"]), 1),
                    str(r["regime_label"]),
                    round(float(r["coverage_weight"]), 4),
                    _opt(r["credit_boom_z"]),
                    _opt(r["housing_val_z"]),
                    _opt(r["external_deficit_z"]),
                    _opt(r["reer_overval_z"]),
                    _opt(r["credit_gap_pp"]),
                    _opt(r["credit_3y_chg_pp"]),
                    _opt(r["private_dsr_pct"]),
                    _opt(r["real_house_3y_pct"]),
                    _opt(r["ca_gdp_pct"]),
                    _opt(r["reer_misalign_pct"]),
                    p_json,
                    run_id,
                )
            )
    cols = [
        "country_iso", "obs_date", "period_label", "ews_zscore", "ews_score_0_100",
        "regime_label", "coverage_weight", "credit_boom_z", "housing_val_z",
        "external_deficit_z", "reer_overval_z", "credit_gap_pp", "credit_3y_chg_pp",
        "private_dsr_pct", "real_house_3y_pct", "ca_gdp_pct", "reer_misalign_pct",
        "pillars_json", "model_run_id",
    ]
    return _bulk_upsert(conn, "gar_ews_quarterly", cols, rows)


def _build_model_param_rows(
    designs: list[CountryHorizonDesign],
    qr_fit: Any,
    origin_q: date,
    as_of_w: date,
    run_id: str,
    conformal_offsets: dict[float, float] | None = None,
    model_id: str = "GAR_HIERARCHICAL",
) -> list[tuple[Any, ...]]:
    rows: list[tuple[Any, ...]] = []
    feat_names = qr_fit.feature_names
    offs = conformal_offsets or {}
    for des in designs:
        iso = des.country_iso
        for tau in qr_fit.taus:
            p_tau = qr_fit.params_by_tau[tau]
            betas = {feat_names[k]: round(float(p_tau["beta_i"][iso][k]), 6) for k in range(len(feat_names))}
            alpha_eff = float(p_tau["alpha_i"][iso]) + float(offs.get(tau, 0.0))
            rows.append(
                (
                    iso,
                    origin_q,
                    as_of_w,
                    des.horizon_quarters,
                    float(tau),
                    model_id,
                    round(alpha_eff, 6),
                    json.dumps(betas),
                    round(float(des.mu_y), 6),
                    round(float(des.sigma_y), 6),
                    round(float(des.fci_scale_s), 6),
                    json.dumps(des.active_weights),
                    json.dumps(des.x_live_dict),
                    round(float(p_tau["lambda_i"][iso]), 6),
                    int(des.n_train_pairs),
                    run_id,
                )
            )
    return rows


def _persist_model_param_rows(conn: duckdb.DuckDBPyConnection, rows: list[tuple[Any, ...]]) -> None:
    cols = [
        "country_iso", "origin_date", "as_of_week_date", "horizon_quarters", "tau", "model_id",
        "alpha", "beta_json", "mu_y", "sigma_y", "fci_scale_s", "active_weights_json",
        "x_json", "lambda_used", "n_train_pairs", "model_run_id",
    ]
    _bulk_upsert(conn, "gar_model_params", cols, rows)


def _build_theta_dict(
    des: CountryHorizonDesign,
    qr_fit: Any,
    tau: float = 0.05,
    conformal_offset: float = 0.0,
) -> dict[str, Any]:
    p_tau = qr_fit.params_by_tau[tau]
    iso = des.country_iso
    return {
        "alpha": float(p_tau["alpha_i"][iso]) + float(conformal_offset),
        "betas": {qr_fit.feature_names[k]: float(p_tau["beta_i"][iso][k]) for k in range(len(qr_fit.feature_names))},
        "mu_y": float(des.mu_y),
        "sigma_y": float(des.sigma_y),
    }


def _load_frozen_nu(conn: duckdb.DuckDBPyConnection, h: int, before_week: date) -> float | None:
    """Reuse previously anchored pooled skew-t `nu` so density shape never drifts week-to-week."""
    row = conn.execute(
        """
        SELECT skewt_nu
        FROM gar_distributions
        WHERE estimation_kind = 'LIVE_REALTIME'
          AND model_id = 'GAR_HIERARCHICAL'
          AND horizon_quarters = ?
          AND as_of_week_date < ?
          AND skewt_nu IS NOT NULL
        ORDER BY as_of_week_date DESC
        LIMIT 1
        """,
        [h, before_week],
    ).fetchone()
    return float(row[0]) if row and row[0] is not None else None


def _load_stored_conformal_offsets(
    conn: duckdb.DuckDBPyConnection,
    h: int,
    before_week: date,
) -> dict[float, float]:
    """Reuse the latest causal conformal offsets saved during the most recent backtest run."""
    row = conn.execute(
        """
        SELECT density_grid_json
        FROM gar_distributions
        WHERE estimation_kind = 'LIVE_REALTIME'
          AND model_id = 'GAR_HIERARCHICAL'
          AND horizon_quarters = ?
          AND as_of_week_date <= ?
          AND density_grid_json IS NOT NULL
        ORDER BY as_of_week_date DESC
        LIMIT 1
        """,
        [h, before_week],
    ).fetchone()
    if row and row[0]:
        try:
            payload = json.loads(row[0]) if isinstance(row[0], str) else row[0]
            offs = payload.get("conformalOffsets") if isinstance(payload, dict) else None
            if isinstance(offs, dict):
                return {float(t): float(offs.get(str(t), 0.0)) for t in GAR_TAUS}
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    return {t: 0.0 for t in GAR_TAUS}


def _load_stored_live_snapshot(
    conn: duckdb.DuckDBPyConnection,
    as_of_w: date,
    h: int,
) -> dict[str, dict[str, Any]]:
    """Load immutable closed-week LIVE_REALTIME (theta, x, quantiles) from DuckDB if already persisted."""
    dist_rows = conn.execute(
        """
        SELECT country_iso, q05_raw, q05, q10, q25, q50, q75, q90
        FROM gar_distributions
        WHERE estimation_kind = 'LIVE_REALTIME'
          AND model_id = 'GAR_HIERARCHICAL'
          AND as_of_week_date = ?
          AND horizon_quarters = ?
        """,
        [as_of_w, h],
    ).fetchall()
    if not dist_rows:
        return {}
    param_rows = conn.execute(
        """
        SELECT country_iso, alpha, beta_json, mu_y, sigma_y, x_json
        FROM gar_model_params
        WHERE model_id = 'GAR_HIERARCHICAL'
          AND as_of_week_date = ?
          AND horizon_quarters = ?
          AND ABS(tau - 0.05) < 1e-6
        """,
        [as_of_w, h],
    ).fetchall()
    params_by_iso: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for iso, alpha, beta_j, mu_y, sigma_y, x_j in param_rows:
        try:
            betas = json.loads(beta_j) if isinstance(beta_j, str) else (beta_j or {})
            x_dict = json.loads(x_j) if isinstance(x_j, str) else (x_j or {})
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
        if not isinstance(x_dict, dict):
            continue
        params_by_iso[iso] = (
            {
                "alpha": float(alpha),
                "betas": {str(k): float(v) for k, v in betas.items()},
                "mu_y": float(mu_y),
                "sigma_y": float(sigma_y),
            },
            dict(x_dict),
        )
    out: dict[str, dict[str, Any]] = {}
    for iso, q05_raw, q05, q10, q25, q50, q75, q90 in dist_rows:
        if iso not in params_by_iso or q05 is None or q05_raw is None:
            continue
        theta, x_dict = params_by_iso[iso]
        out[iso] = {
            "theta": theta,
            "x": x_dict,
            "q05_raw": float(q05_raw),
            "q_sorted": {
                0.05: float(q05),
                0.10: float(q10),
                0.25: float(q25),
                0.50: float(q50),
                0.75: float(q75),
                0.90: float(q90),
            },
        }
    return out


def _compute_insample_history_rows(
    designs: list[CountryHorizonDesign],
    qr_fit: Any,
    run_id: str,
    *,
    before_date: date = date(2007, 1, 1),
) -> list[tuple[Any, ...]]:
    """Compute pre-2007 INSAMPLE_REFIT rows (clearly tagged distinct from PSEUDO_OOS)."""
    rows: list[tuple[Any, ...]] = []
    for des in designs:
        iso = des.country_iso
        for idx, t_dt in enumerate(des.train_target_dates):
            orig_q = add_quarters(t_dt, -des.horizon_quarters)
            if orig_q >= before_date:
                continue
            x_row = des.X_train[idx]
            q_raw = [
                des.mu_y + des.sigma_y * float(qr_fit.params_by_tau[tau]["alpha_i"][iso] + np.dot(qr_fit.params_by_tau[tau]["beta_i"][iso], x_row))
                for tau in GAR_TAUS
            ]
            q_s = rearrange_quantiles(GAR_TAUS, q_raw)
            rows.append(
                (
                    iso,
                    orig_q,
                    orig_q,
                    des.horizon_quarters,
                    t_dt,
                    quarter_label(t_dt),
                    des.target_transform,
                    "GAR_HIERARCHICAL",
                    "INSAMPLE_REFIT",
                    des.info_lag_g,
                    round(float(q_raw[0]), 4),
                    round(float(q_s[0]), 4),
                    round(float(q_s[1]), 4),
                    round(float(q_s[2]), 4),
                    round(float(q_s[3]), 4),
                    round(float(q_s[4]), 4),
                    round(float(q_s[5]), 4),
                    None, None, None, None, "SKIPPED_HISTORY", None,
                    round(float(q_s[0]), 4),
                    None, None, None,
                    round(float(((q_s[5] - q_s[3]) - (q_s[3] - q_s[1])) / max(q_s[5] - q_s[1], 1e-4)), 4),
                    "FULL",
                    None, None, None, None, None,
                    run_id,
                )
            )
    return rows


def run_gar_pipeline(
    settings: Settings | None = None,
    *,
    tier: str = "CORE",
    countries_filter: list[str] | None = None,
    run_backtest: bool = False,
    with_ablations: bool = False,
    as_of: date | None = None,
    force_overwrite: bool = False,
) -> dict[str, Any]:
    """Execute the full High-Frequency Growth-at-Risk & EWS pipeline and persist to DuckDB."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    run_id = f"gar_{uuid.uuid4().hex[:10]}"

    base_isos = GAR_EXTENDED_ISOS if tier.upper() == "EXTENDED" else GAR_CORE_ISOS
    economies = tuple(c for c in base_isos if not countries_filter or c in set(countries_filter))

    with connect_warehouse(cfg, read_only=False) as conn:
        cache: GarWarehouseCache = load_gar_warehouse_cache(conn, economies=economies)
        live_as_of = as_of or cache.as_of_max_date
        live_fri = week_ending_friday(live_as_of)
        max_fri = week_ending_friday(cache.as_of_max_date)
        live_q = date_to_quarter_end(live_fri)

        # Guard immutable closed weeks BEFORE writing FCI/EWS/distributions when re-running a past as_of
        is_closed_week = live_fri < max_fri
        existing_closed_cnt = 0
        if is_closed_week and not force_overwrite:
            existing_closed_cnt = int(
                conn.execute(
                    "SELECT COUNT(*) FROM gar_distributions WHERE estimation_kind = 'LIVE_REALTIME' AND as_of_week_date = ?",
                    [live_fri],
                ).fetchone()[0]
            )
            if existing_closed_cnt > 0:
                elapsed = round(time.perf_counter() - t0, 2)
                return {
                    "run_id": run_id,
                    "tier": tier.upper(),
                    "as_of_week": live_fri.isoformat(),
                    "economies": len(economies),
                    "fci_rows": 0,
                    "ews_rows": 0,
                    "live_dist_rows": 0,
                    "bt_oos_rows": 0,
                    "bt_metric_rows": 0,
                    "elapsed_sec": elapsed,
                    "skipped_closed_week": True,
                }

        # 1. Layer 1: Weekly Causal FCI
        fci_by_country: dict[str, CountryFciResult] = {}
        for iso in economies:
            fci_by_country[iso] = compute_country_fci(cache, iso, live_as_of, include_revising=False)
        fci_rows_written = _persist_fci(conn, fci_by_country, run_id)

        # 2. Layer 3: Quarterly 4-Pillar EWS Vulnerability Thermometer
        ews_panel = compute_ews_panel(cache, live_as_of)
        ews_rows_written = _persist_ews(conn, ews_panel.by_country, ews_panel.latest_pillars, run_id)

        # 3. Optional Pseudo-OOS Backtest (runs BEFORE live predictions so causal conformal offsets stay in 1:1 parity).
        # Auto-bootstrap calibration backtest on cold warehouses when `gar_backtest_metrics` is empty.
        bt_metrics_written = 0
        bt_oos_written = 0
        conformal_by_h: dict[int, dict[float, float]] = {}
        existing_bt_cnt = int(conn.execute("SELECT COUNT(*) FROM gar_backtest_metrics").fetchone()[0])
        effective_run_backtest = run_backtest or (existing_bt_cnt == 0 and not countries_filter)
        if effective_run_backtest:
            woqs = (4, 8, 13) if with_ablations else (13,)
            bt = run_gar_backtest(cache, fci_by_country, horizons=(1, 4), woq_list=woqs)
            conformal_by_h = bt.conformal_offsets
            oos_tuples = [
                (
                    r["country_iso"],
                    r["origin_date"],
                    r["as_of_week_date"],
                    r["horizon_quarters"],
                    r["target_date"],
                    r["target_period_label"],
                    r["target_transform"],
                    r["model_id"],
                    r["estimation_kind"],
                    r["info_lag_g"],
                    r["q05_raw"],
                    r["q05"],
                    r["q10"],
                    r["q25"],
                    r["q50"],
                    r["q75"],
                    r["q90"],
                    None, None, None, None, "SKIPPED_HISTORY", None,
                    r["gar_5pct"],
                    None, None, None,
                    round(((r["q90"] - r["q50"]) - (r["q50"] - r["q10"])) / max(r["q90"] - r["q10"], 1e-4), 4),
                    r["data_sufficiency_status"],
                    None, None, None, None, None,
                    run_id,
                )
                for r in bt.oos_records
            ]
            conn.execute("BEGIN TRANSACTION;")
            try:
                conn.execute("DELETE FROM gar_distributions WHERE estimation_kind = 'PSEUDO_OOS'")
                _insert_dist_rows(conn, oos_tuples)
                conn.execute("DELETE FROM gar_backtest_metrics")
                if bt.metrics_rows:
                    bt_cols = [
                        "country_iso", "horizon_quarters", "model_id", "eval_sample", "target_transform",
                        "n_eval_origins", "n_hits_q05", "emp_cov_q05", "cov_ci_low_q05", "cov_ci_high_q05",
                        "emp_cov_q10", "emp_cov_80", "pinball_q05", "pinball_q10", "pinball_q50",
                        "tail_qw_crps", "qsr_q05_vs_nofci", "qsr_q05_vs_locshift", "qsr_q05_vs_ar1",
                        "qsr_q05_vs_uncond", "dm_pval_vs_nofci", "dm_pval_vs_ar1", "dq_pooled_pval",
                        "model_run_id",
                    ]
                    bt_tuples = [
                        (
                            m["country_iso"], m["horizon_quarters"], m["model_id"], m["eval_sample"],
                            m["target_transform"], m["n_eval_origins"], m["n_hits_q05"], m["emp_cov_q05"],
                            m["cov_ci_low_q05"], m["cov_ci_high_q05"], m["emp_cov_q10"], m["emp_cov_80"],
                            m["pinball_q05"], m["pinball_q10"], m["pinball_q50"], m["tail_qw_crps"],
                            m["qsr_q05_vs_nofci"], m["qsr_q05_vs_locshift"], m["qsr_q05_vs_ar1"],
                            m["qsr_q05_vs_uncond"], m["dm_pval_vs_nofci"], m["dm_pval_vs_ar1"],
                            m["dq_pooled_pval"], run_id,
                        )
                        for m in bt.metrics_rows
                    ]
                    _bulk_upsert(conn, "gar_backtest_metrics", bt_cols, bt_tuples)
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
            bt_oos_written = len(oos_tuples)
            bt_metrics_written = len(bt.metrics_rows)

        # 4. Layer 2: Live Hierarchical Panel QR + Fixed-nu Skew-t + Exact Weekly ΔGaR Waterfalls
        live_dist_rows: list[tuple[Any, ...]] = []
        insample_rows: list[tuple[Any, ...]] = []
        param_rows: list[tuple[Any, ...]] = []
        prior_weeks = {
            "1w": live_fri - timedelta(days=7),
            "4w": live_fri - timedelta(days=28),
            "13w": live_fri - timedelta(days=91),
        }

        if existing_closed_cnt == 0:
            for h in (1, 4):
                designs_now: list[CountryHorizonDesign] = []
                for iso in economies:
                    des = build_country_horizon_design(cache, fci_by_country[iso], iso, live_fri, h, use_fci=True)
                    if des is not None:
                        designs_now.append(des)
                if not designs_now:
                    continue

                fit_now = fit_joint_l1_panel_qr(designs_now, taus=GAR_TAUS, max_workers=1)
                offs_h = conformal_by_h.get(h)
                if offs_h is None:
                    offs_h = _load_stored_conformal_offsets(conn, h, live_fri)
                param_rows.extend(_build_model_param_rows(designs_now, fit_now, live_q, live_fri, run_id, conformal_offsets=offs_h))

                # Anchor pooled nu once and reuse across subsequent weekly runs (prevents spurious density drift)
                nu_stored = _load_frozen_nu(conn, h, live_fri)
                if nu_stored is not None:
                    nu_pooled = nu_stored
                else:
                    pooled_res = np.concatenate(
                        [fit_now.predictions[d.country_iso]["std_residuals_q50"] for d in designs_now]
                    )
                    nu_pooled = round(estimate_pooled_nu(pooled_res) * 2.0) / 2.0

                # Reuse immutable closed-week LIVE_REALTIME rows when present; otherwise refit cleanly for exact waterfalls
                prior_snaps: dict[str, dict[str, dict[str, Any]]] = {}
                for wkey, w_dt in prior_weeks.items():
                    stored = _load_stored_live_snapshot(conn, w_dt, h) if w_dt < live_fri else {}
                    missing_isos = [iso for iso in economies if iso not in stored]
                    if missing_isos:
                        des_prev: list[CountryHorizonDesign] = []
                        for iso in economies:
                            dp = build_country_horizon_design(cache, fci_by_country[iso], iso, w_dt, h, use_fci=True)
                            if dp is not None:
                                des_prev.append(dp)
                        if des_prev:
                            fit_p = fit_joint_l1_panel_qr(des_prev, taus=GAR_TAUS, max_workers=1)
                            for dp in des_prev:
                                if dp.country_iso not in stored:
                                    pp_raw, pp_sorted = apply_conformal_and_rearrange(
                                        fit_p.predictions[dp.country_iso]["q_raw"], dp.sigma_y, offs_h, GAR_TAUS
                                    )
                                    stored[dp.country_iso] = {
                                        "theta": _build_theta_dict(dp, fit_p, tau=0.05, conformal_offset=offs_h.get(0.05, 0.0)),
                                        "x": dp.x_live_dict,
                                        "q05_raw": float(pp_raw[0.05]),
                                        "q_sorted": pp_sorted,
                                    }
                    prior_snaps[wkey] = stored

                # Pre-2007 INSAMPLE_REFIT history (distinctly labeled from PSEUDO_OOS)
                insample_rows.extend(_compute_insample_history_rows(designs_now, fit_now, run_id))

                for des in designs_now:
                    iso = des.country_iso
                    pred = fit_now.predictions[iso]
                    qraw, qs = apply_conformal_and_rearrange(pred["q_raw"], des.sigma_y, offs_h, GAR_TAUS)
                    q_arr = np.array([qs[t] for t in GAR_TAUS], dtype=float)

                    # Growth recession threshold: mu_y - 1.5 * sigma_y (capped <= 0.5%)
                    gr_thresh = min(des.mu_y - 1.5 * des.sigma_y, 0.5)

                    # Fit Azzalini skew-t for current, 4wAgo (warm-starting current!), and normal (FCI=0)
                    st_4w = None
                    q_4w_arr = None
                    if "4w" in prior_snaps and iso in prior_snaps["4w"]:
                        p4_qs = prior_snaps["4w"][iso]["q_sorted"]
                        q_4w_arr = np.array([p4_qs[t] for t in GAR_TAUS], dtype=float)
                        st_4w = fit_skewt_to_quantiles(GAR_TAUS, q_4w_arr, nu_fixed=nu_pooled, growth_recession_threshold=gr_thresh)

                    warm = (st_4w.xi, st_4w.omega, st_4w.alpha) if (st_4w and st_4w.fit_status == "OK") else None
                    st_now = fit_skewt_to_quantiles(
                        GAR_TAUS, q_arr, nu_fixed=nu_pooled, growth_recession_threshold=gr_thresh, warm_start=warm
                    )

                    # Normal baseline (FCI = 0, same lagged GDP & activity + same conformal shift)
                    x_norm = des.x_live.copy()
                    if "fci" in des.feature_names:
                        x_norm[des.feature_names.index("fci")] = 0.0
                    q_norm_raw_map = {
                        t: des.mu_y + des.sigma_y * float(fit_now.params_by_tau[t]["alpha_i"][iso] + np.dot(fit_now.params_by_tau[t]["beta_i"][iso], x_norm))
                        for t in GAR_TAUS
                    }
                    _, q_norm_sorted = apply_conformal_and_rearrange(q_norm_raw_map, des.sigma_y, offs_h, GAR_TAUS)
                    q_norm_arr = np.array([q_norm_sorted[t] for t in GAR_TAUS], dtype=float)
                    st_norm = fit_skewt_to_quantiles(
                        GAR_TAUS, q_norm_arr, nu_fixed=nu_pooled, growth_recession_threshold=gr_thresh, warm_start=warm
                    )

                    # Precompute compact 61-point server-side density grids on a shared x-range
                    x_lo = float(min(q_arr[0], q_norm_arr[0], q_4w_arr[0] if q_4w_arr is not None else q_arr[0]) - 2.0 * des.sigma_y)
                    x_hi = float(max(q_arr[-1], q_norm_arr[-1], q_4w_arr[-1] if q_4w_arr is not None else q_arr[-1]) + 1.5 * des.sigma_y)
                    density_grids: dict[str, Any] = {
                        "xMin": round(x_lo, 2),
                        "xMax": round(x_hi, 2),
                        "normalGar5": round(float(q_norm_arr[0]), 2),
                        "normalQ50": round(float(q_norm_arr[3]), 2),
                        "conformalOffsets": {str(t): round(float(offs_h.get(t, 0.0)), 5) for t in GAR_TAUS},
                    }
                    if st_now.fit_status == "OK" and st_now.xi is not None:
                        density_grids["current"] = build_density_grid(st_now.xi, st_now.omega, st_now.alpha, st_now.nu, x_min=x_lo, x_max=x_hi)
                    if st_4w and st_4w.fit_status == "OK" and st_4w.xi is not None:
                        density_grids["w4Ago"] = build_density_grid(st_4w.xi, st_4w.omega, st_4w.alpha, st_4w.nu, x_min=x_lo, x_max=x_hi)
                    if st_norm.fit_status == "OK" and st_norm.xi is not None:
                        density_grids["normal"] = build_density_grid(st_norm.xi, st_norm.omega, st_norm.alpha, st_norm.nu, x_min=x_lo, x_max=x_hi)

                    # Exact telescoping 1W / 4W / 13W waterfalls strictly from stored snapshots
                    cur_theta = _build_theta_dict(des, fit_now, tau=0.05, conformal_offset=offs_h.get(0.05, 0.0))
                    waterfalls: dict[str, dict[str, float]] = {}
                    chgs: dict[str, float | None] = {"1w": None, "4w": None, "13w": None}
                    for wkey in ("1w", "4w", "13w"):
                        if wkey in prior_snaps and iso in prior_snaps[wkey]:
                            ps = prior_snaps[wkey][iso]
                            chgs[wkey] = round(float(qs[0.05] - ps["q_sorted"][0.05]), 4)
                            waterfalls[wkey] = compute_gar_waterfall(
                                cur_theta=cur_theta,
                                cur_x=des.x_live_dict,
                                cur_q05_raw=float(qraw[0.05]),
                                cur_q05_sorted=float(qs[0.05]),
                                prev_theta=ps["theta"],
                                prev_x=ps["x"],
                                prev_q05_raw=float(ps["q05_raw"]),
                                prev_q05_sorted=float(ps["q_sorted"][0.05]),
                            )

                    suff = (
                        "FULL"
                        if (des.n_train_pairs >= LIVE_MIN_TRAIN_PAIRS and des.fci_coverage >= LIVE_MIN_FCI_COVERAGE)
                        else "PRIOR_DOMINATED"
                    )
                    live_dist_rows.append(
                        (
                            iso,
                            live_q,
                            live_fri,
                            h,
                            des.target_date,
                            des.target_period_label,
                            des.target_transform,
                            "GAR_HIERARCHICAL",
                            "LIVE_REALTIME",
                            des.info_lag_g,
                            round(float(qraw[0.05]), 4),
                            round(float(qs[0.05]), 4),
                            round(float(qs[0.10]), 4),
                            round(float(qs[0.25]), 4),
                            round(float(qs[0.50]), 4),
                            round(float(qs[0.75]), 4),
                            round(float(qs[0.90]), 4),
                            st_now.xi,
                            st_now.omega,
                            st_now.alpha,
                            st_now.nu,
                            st_now.fit_status,
                            st_now.fit_rmse,
                            round(float(qs[0.05]), 4),
                            st_now.es_5pct,
                            st_now.prob_below_zero,
                            st_now.prob_growth_recession,
                            st_now.downside_skew,
                            suff,
                            chgs["1w"],
                            chgs["4w"],
                            chgs["13w"],
                            json.dumps(waterfalls),
                            json.dumps(density_grids),
                            run_id,
                        )
                    )

            # Atomically persist model params + LIVE_REALTIME (preserving immutable closed prior weeks) + INSAMPLE_REFIT
            conn.execute("BEGIN TRANSACTION;")
            try:
                conn.execute("DELETE FROM gar_distributions WHERE estimation_kind = 'INSAMPLE_REFIT'")
                conn.execute(
                    "DELETE FROM gar_distributions WHERE estimation_kind = 'LIVE_REALTIME' AND as_of_week_date = ?",
                    [live_fri],
                )
                conn.execute(
                    "DELETE FROM gar_model_params WHERE model_id = 'GAR_HIERARCHICAL' AND as_of_week_date = ?",
                    [live_fri],
                )
                _persist_model_param_rows(conn, param_rows)
                _insert_dist_rows(conn, live_dist_rows + insample_rows)
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

        conn.execute("CHECKPOINT;")

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "run_id": run_id,
        "tier": tier.upper(),
        "as_of_week": live_fri.isoformat(),
        "economies": len(economies),
        "fci_rows": fci_rows_written,
        "ews_rows": ews_rows_written,
        "live_dist_rows": len(live_dist_rows),
        "bt_oos_rows": bt_oos_written,
        "bt_metric_rows": bt_metrics_written,
        "elapsed_sec": elapsed,
    }


def _insert_dist_rows(conn: duckdb.DuckDBPyConnection, rows: list[tuple[Any, ...]]) -> None:
    cols = [
        "country_iso", "origin_date", "as_of_week_date", "horizon_quarters", "target_date",
        "target_period_label", "target_transform", "model_id", "estimation_kind", "info_lag_g",
        "q05_raw", "q05", "q10", "q25", "q50", "q75", "q90",
        "skewt_xi", "skewt_omega", "skewt_alpha", "skewt_nu", "fit_status", "fit_rmse",
        "gar_5pct", "es_5pct", "prob_below_zero", "prob_growth_recession", "downside_skew",
        "data_sufficiency_status", "chg_1w_gar5", "chg_4w_gar5", "chg_13w_gar5",
        "attribution_json", "density_grid_json", "model_run_id",
    ]
    _bulk_upsert(conn, "gar_distributions", cols, rows)
