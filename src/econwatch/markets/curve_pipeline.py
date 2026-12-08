"""Yield curve ingestion, Svensson/NSS calibration, DuckDB storage, and static shard compilation."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from econwatch.config import Settings, get_settings
from econwatch.db.connection import connect_warehouse, export_gold_parquet
from econwatch.markets.curve_connectors import (
    CurveFetchResult,
    OfficialSvenssonRow,
    YieldCurvePoint,
    fetch_boe_glc,
    fetch_bundesbank_bbsis,
    fetch_canada_boc,
    fetch_ecb_yc,
    fetch_ecb_yc_all,
    fetch_france_oat,
    fetch_japan_mof,
    fetch_norway_norges,
    fetch_rba_f17,
    fetch_spain_bde,
    fetch_swiss_snb,
    fetch_us_frb_gsw,
)
from econwatch.markets.nss import (
    STANDARD_GRID_TENORS,
    NSSParams,
    compute_curve_metrics,
    eval_svensson_forward,
    eval_svensson_zero,
    fit_nss_curve,
)
from econwatch.markets.term_premium import (
    estimate_and_persist_term_premia,
    summarize_term_premium_rows,
)


@dataclass
class CurveIngestSummary:
    country_iso: str
    provider: str
    status: str
    points_upserted: int
    params_upserted: int
    latest_date: str | None
    param_source: str
    duration_ms: int
    term_premium_model: str | None = None
    term_premium_10y_bps: float | None = None
    error: str | None = None


def _select_calibration_dates(all_dates: list[date]) -> set[date]:
    """Select daily dates for the last 400 days + weekly (Friday/last-of-week) before that for fast NSS fit."""
    if not all_dates:
        return set()
    latest = all_dates[-1]
    daily_cutoff = latest - timedelta(days=400)
    chosen: set[date] = set()
    last_by_week: dict[tuple[int, int], date] = {}
    for d in all_dates:
        if d >= daily_cutoff:
            chosen.add(d)
        else:
            iso_yr, iso_wk, _ = d.isocalendar()
            last_by_week[(iso_yr, iso_wk)] = d
    chosen.update(last_by_week.values())
    return chosen


def run_yield_curve_ingestion(
    settings: Settings | None = None,
    *,
    start_date: date = date(1990, 1, 1),
    countries_filter: set[str] | None = None,
) -> list[CurveIngestSummary]:
    """Fetch official G10 zero-coupon & benchmark curves, calibrate NSS where needed, and persist to DuckDB."""
    cfg = settings or get_settings()

    fetchers: list[tuple[str, Any]] = [
        ("USA", lambda: fetch_us_frb_gsw(start_date)),
        ("EA20", lambda: fetch_ecb_yc(start_date)),
        ("EA20_ALL", lambda: fetch_ecb_yc_all(start_date)),
        ("DEU", lambda: fetch_bundesbank_bbsis(start_date)),
        ("GBR", lambda: fetch_boe_glc(cfg, start_date)),
        ("AUS", lambda: fetch_rba_f17(start_date)),
        ("FRA", lambda: fetch_france_oat(start_date)),
        ("ESP", lambda: fetch_spain_bde(start_date)),
        ("JPN", lambda: fetch_japan_mof(start_date)),
        ("CAN", lambda: fetch_canada_boc(cfg, start_date)),
        ("NOR", lambda: fetch_norway_norges(start_date)),
        ("CHE", lambda: fetch_swiss_snb(start_date)),
    ]

    summaries: list[CurveIngestSummary] = []

    with connect_warehouse(cfg, read_only=False) as conn:
        for iso, fn in fetchers:
            if countries_filter and iso not in countries_filter:
                continue
            t0 = time.perf_counter()
            res: CurveFetchResult = fn()

            # Group points by (curve_type, obs_date) -> {tenor: yield_pct}
            by_curve_date: dict[tuple[str, date], dict[float, float]] = {}
            for pt in res.points:
                by_curve_date.setdefault((pt.curve_type, pt.obs_date), {})[pt.tenor_years] = (
                    pt.yield_pct
                )

            official_param_map: dict[tuple[str, date], OfficialSvenssonRow] = {
                (r.curve_type, r.obs_date): r for r in res.official_params
            }

            param_rows: list[dict[str, Any]] = []
            fitted_zero_points: list[YieldCurvePoint] = []
            param_source_label = "OFFICIAL_CENTRAL_BANK" if official_param_map else "ECONWATCH_NSS_FIT"

            # Process BENCHMARK_PAR before NOMINAL_ZERO so official zero-coupon always wins on overlapping dates
            curve_types = sorted(
                {ct for ct, _ in by_curve_date},
                key=lambda x: 0 if x == "BENCHMARK_PAR" else 1,
            )
            point_provider_by_type_date: dict[tuple[str, date], str] = {
                (p.curve_type, p.obs_date): p.provider for p in res.points
            }
            for ctype in curve_types:
                dates_for_type = sorted(dt for ct, dt in by_curve_date if ct == ctype)
                cal_dates = _select_calibration_dates(dates_for_type)

                for obs_dt in dates_for_type:
                    tmap = by_curve_date[(ctype, obs_dt)]
                    off_row = official_param_map.get((ctype, obs_dt))

                    nss: NSSParams | None = None
                    if off_row is not None:
                        nss = off_row.params
                    elif obs_dt in cal_dates:
                        nss = fit_nss_curve(list(tmap.keys()), list(tmap.values()))

                    metrics = compute_curve_metrics(tmap, nss)
                    target_curve_type = "NOMINAL_ZERO" if ctype == "BENCHMARK_PAR" else ctype

                    # For benchmark-only curves (FRA, JPN, CAN, NOR), write smooth NSS curve points
                    if ctype == "BENCHMARK_PAR" and nss is not None:
                        max_t = max(tmap.keys())
                        min_t = min(tmap.keys())
                        grid = [
                            t
                            for t in STANDARD_GRID_TENORS
                            if (min_t - 0.5) <= t <= (max_t + 0.5)
                        ]
                        if grid:
                            fitted_vals = eval_svensson_zero(grid, nss)
                            for t_val, y_val in zip(grid, fitted_vals):
                                if -2.0 <= float(y_val) <= 25.0:
                                    fitted_zero_points.append(
                                        YieldCurvePoint(
                                            country_iso=iso,
                                            curve_type="NOMINAL_ZERO",
                                            obs_date=obs_dt,
                                            tenor_years=float(t_val),
                                            yield_pct=round(float(y_val), 5),
                                            source_method="NSS_FITTED",
                                            provider=res.provider,
                                        )
                                    )

                    if nss is not None or metrics.y10 is not None:
                        row_provider = point_provider_by_type_date.get((ctype, obs_dt), res.provider)
                        param_rows.append(
                            {
                                "country_iso": iso,
                                "curve_type": target_curve_type,
                                "obs_date": obs_dt,
                                "param_source": nss.param_source if nss else "BENCHMARK_DIRECT",
                                "provider": row_provider,
                                "beta0": nss.beta0 if nss else None,
                                "beta1": nss.beta1 if nss else None,
                                "beta2": nss.beta2 if nss else None,
                                "beta3": nss.beta3 if nss else None,
                                "tau1": nss.tau1 if nss else None,
                                "tau2": nss.tau2 if nss else None,
                                "fit_rmse_bps": nss.fit_rmse_bps if nss else None,
                                "y02": metrics.y02,
                                "y05": metrics.y05,
                                "y10": metrics.y10,
                                "y30": metrics.y30,
                                "slope_2s10s_bps": metrics.slope_2s10s_bps,
                                "slope_5s30s_bps": metrics.slope_5s30s_bps,
                                "fly_2s5s10s_bps": metrics.fly_2s5s10s_bps,
                                "carry_roll_3m_10y_bps": metrics.carry_roll_3m_10y_bps,
                            }
                        )

            # Place fitted_zero_points FIRST so official zero-coupon points always win via keep="last"
            all_points = [*fitted_zero_points, *res.points]
            cur = conn.cursor()
            cur.execute("BEGIN TRANSACTION;")
            try:
                if all_points:
                    pts_df = pl.DataFrame(
                        {
                            "country_iso": [p.country_iso for p in all_points],
                            "curve_type": [p.curve_type for p in all_points],
                            "obs_date": [p.obs_date for p in all_points],
                            "tenor_years": [p.tenor_years for p in all_points],
                            "yield_pct": [p.yield_pct for p in all_points],
                            "source_method": [p.source_method for p in all_points],
                            "provider": [p.provider for p in all_points],
                        }
                    ).unique(subset=["country_iso", "curve_type", "obs_date", "tenor_years"], keep="last")
                    cur.register("_yc_pts", pts_df)
                    try:
                        cur.execute(
                            """
                            INSERT OR REPLACE INTO yield_curves (
                                country_iso, curve_type, obs_date, tenor_years, yield_pct,
                                source_method, provider, ingested_at
                            )
                            SELECT
                                country_iso, curve_type, obs_date, tenor_years, yield_pct,
                                source_method, provider, CURRENT_TIMESTAMP
                            FROM _yc_pts
                            """
                        )
                    finally:
                        cur.unregister("_yc_pts")

                if param_rows:
                    param_schema = {
                        "country_iso": pl.Utf8,
                        "curve_type": pl.Utf8,
                        "obs_date": pl.Date,
                        "param_source": pl.Utf8,
                        "provider": pl.Utf8,
                        "beta0": pl.Float64,
                        "beta1": pl.Float64,
                        "beta2": pl.Float64,
                        "beta3": pl.Float64,
                        "tau1": pl.Float64,
                        "tau2": pl.Float64,
                        "fit_rmse_bps": pl.Float64,
                        "y02": pl.Float64,
                        "y05": pl.Float64,
                        "y10": pl.Float64,
                        "y30": pl.Float64,
                        "slope_2s10s_bps": pl.Float64,
                        "slope_5s30s_bps": pl.Float64,
                        "fly_2s5s10s_bps": pl.Float64,
                        "carry_roll_3m_10y_bps": pl.Float64,
                    }
                    p_df = pl.DataFrame(param_rows, schema=param_schema).unique(
                        subset=["country_iso", "curve_type", "obs_date"], keep="last"
                    )
                    cur.register("_yc_params", p_df)
                    try:
                        cur.execute(
                            """
                            INSERT OR REPLACE INTO yield_curve_params (
                                country_iso, curve_type, obs_date, param_source, provider,
                                beta0, beta1, beta2, beta3, tau1, tau2, fit_rmse_bps,
                                y02, y05, y10, y30, slope_2s10s_bps, slope_5s30s_bps,
                                fly_2s5s10s_bps, carry_roll_3m_10y_bps, ingested_at
                            )
                            SELECT
                                country_iso, curve_type, obs_date, param_source, provider,
                                beta0, beta1, beta2, beta3, tau1, tau2, fit_rmse_bps,
                                y02, y05, y10, y30, slope_2s10s_bps, slope_5s30s_bps,
                                fly_2s5s10s_bps, carry_roll_3m_10y_bps, CURRENT_TIMESTAMP
                            FROM _yc_params
                            """
                        )
                    finally:
                        cur.unregister("_yc_params")

                cur.execute("COMMIT;")
            except Exception:
                cur.execute("ROLLBACK;")
                raise
            finally:
                cur.close()

            latest_dt = max((p.obs_date for p in all_points), default=None)
            dur_ms = int((time.perf_counter() - t0) * 1000)
            summaries.append(
                CurveIngestSummary(
                    country_iso=iso,
                    provider=res.provider,
                    status="SUCCESS" if all_points else "FAILED",
                    points_upserted=len(all_points),
                    params_upserted=len(param_rows),
                    latest_date=latest_dt.isoformat() if latest_dt else None,
                    param_source=param_source_label,
                    duration_ms=dur_ms,
                    error=res.error,
                )
            )

    tp_results = estimate_and_persist_term_premia(cfg, countries_filter=countries_filter)
    for s in summaries:
        tp_r = tp_results.get(s.country_iso)
        if tp_r is not None and len(tp_r.term_premium_10y_bps) > 0:
            s.term_premium_model = tp_r.model_id
            s.term_premium_10y_bps = round(float(tp_r.term_premium_10y_bps[-1]), 1)

    export_gold_parquet(cfg)
    return summaries


def compile_yield_curves_shard(
    settings: Settings | None = None,
    *,
    out_dir: Path | None = None,
) -> tuple[Path, int]:
    """Compile compact `markets/yield_curves_g10.json` shard for the Sovereign Yield Curve Studio."""
    cfg = settings or get_settings()
    target_dir = out_dir or cfg.web_data_dir
    out_path = target_dir / "markets" / "yield_curves_g10.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with connect_warehouse(cfg, read_only=True) as conn:
        country_names = dict(
            conn.execute("SELECT country_iso, name FROM dim_countries").fetchall()
        )
        country_names["EA20"] = "Euro Area (AAA)"
        country_names["EA20_ALL"] = "Euro Area (All Govts)"
        curve_keys = conn.execute(
            """
            SELECT
                country_iso,
                curve_type,
                STRING_AGG(DISTINCT provider, ' + ' ORDER BY provider) AS provider
            FROM yield_curves
            WHERE curve_type IN ('NOMINAL_ZERO', 'REAL_ZERO')
            GROUP BY country_iso, curve_type
            ORDER BY country_iso, curve_type
            """
        ).fetchall()

        curves_out: list[dict[str, Any]] = []
        replay_offsets = [
            ("Latest", 0),
            ("1M Ago", 30),
            ("3M Ago", 91),
            ("6M Ago", 182),
            ("1Y Ago", 365),
            ("2Y Ago", 730),
            ("5Y Ago", 1825),
        ]

        for iso, ctype, provider in curve_keys:
            dates_rows = conn.execute(
                """
                SELECT DISTINCT obs_date
                FROM yield_curves
                WHERE country_iso = ? AND curve_type = ?
                ORDER BY obs_date ASC
                """,
                [iso, ctype],
            ).fetchall()
            if not dates_rows:
                continue
            avail_dates = [r[0] for r in dates_rows]
            latest_dt = avail_dates[-1]

            # Build historical replay snapshots
            snapshots: list[dict[str, Any]] = []
            used_dates: set[date] = set()
            for lbl, days_back in replay_offsets:
                target_dt = latest_dt - timedelta(days=days_back)
                # Pick closest available date <= target_dt (or earliest available if close)
                candidates = [d for d in avail_dates if d <= target_dt]
                if not candidates:
                    continue
                chosen_dt = candidates[-1]
                if chosen_dt in used_dates:
                    continue
                used_dates.add(chosen_dt)

                pts = conn.execute(
                    """
                    SELECT tenor_years, yield_pct, source_method
                    FROM yield_curves
                    WHERE country_iso = ? AND curve_type = ? AND obs_date = ?
                    ORDER BY tenor_years ASC
                    """,
                    [iso, ctype, chosen_dt],
                ).fetchall()
                if pts:
                    std_set = set(STANDARD_GRID_TENORS)
                    std_pts = [p for p in pts if round(float(p[0]), 2) in std_set]
                    chosen_pts = std_pts if len(std_pts) >= min(5, len(pts)) else pts
                    snapshots.append(
                        {
                            "label": lbl,
                            "date": chosen_dt.isoformat(),
                            "sourceMethod": chosen_pts[0][2],
                            "tenors": [float(p[0]) for p in chosen_pts],
                            "yields": [round(float(p[1]), 4) for p in chosen_pts],
                        }
                    )

            # Latest Svensson parameters + metrics + instantaneous forward curve
            param_rows = conn.execute(
                """
                SELECT
                    obs_date, param_source, beta0, beta1, beta2, beta3, tau1, tau2,
                    fit_rmse_bps, y02, y05, y10, y30, slope_2s10s_bps,
                    slope_5s30s_bps, fly_2s5s10s_bps, carry_roll_3m_10y_bps
                FROM yield_curve_params
                WHERE country_iso = ? AND curve_type = ?
                ORDER BY obs_date ASC
                """,
                [iso, ctype],
            ).fetchall()

            latest_p = param_rows[-1] if param_rows else None
            forward_curve: dict[str, list[float]] | None = None
            latest_params_obj: dict[str, Any] | None = None
            if latest_p is not None:
                p_dt, p_src, b0, b1, b2, b3, t1, t2, rmse, y02, y05, y10, y30, s210, s530, fly, cr = latest_p
                latest_params_obj = {
                    "date": p_dt.isoformat(),
                    "paramSource": p_src,
                    "beta0": round(float(b0), 4) if b0 is not None else None,
                    "beta1": round(float(b1), 4) if b1 is not None else None,
                    "beta2": round(float(b2), 4) if b2 is not None else None,
                    "beta3": round(float(b3), 4) if b3 is not None else None,
                    "tau1": round(float(t1), 4) if t1 is not None else None,
                    "tau2": round(float(t2), 4) if t2 is not None else None,
                    "fitRmseBps": rmse,
                    "y02": y02,
                    "y05": y05,
                    "y10": y10,
                    "y30": y30,
                    "slope2s10sBps": s210,
                    "slope5s30sBps": s530,
                    "fly2s5s10sBps": fly,
                    "carryRoll3m10yBps": cr,
                }
                if None not in (b0, b1, b2, b3, t1, t2) and snapshots:
                    max_t = max(snapshots[0]["tenors"])
                    fwd_tenors = [t for t in STANDARD_GRID_TENORS if t <= max_t]
                    nss_obj = NSSParams(b0, b1, b2, b3, t1, t2, rmse or 0.0, p_src)
                    fwd_vals = eval_svensson_forward(fwd_tenors, nss_obj)
                    forward_curve = {
                        "tenors": [float(t) for t in fwd_tenors],
                        "yields": [round(float(v), 4) for v in fwd_vals],
                    }

            # Daily term premium decomposition rows (ACM_5F / NS_3F where supported)
            tp_rows: list[tuple[Any, ...]] = []
            has_tp_table = (
                conn.execute(
                    "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'yield_curve_term_premium'"
                ).fetchone()[0]
                > 0
            )
            if has_tp_table:
                tp_cols = {
                    r[0]
                    for r in conn.execute(
                        "SELECT column_name FROM information_schema.columns WHERE table_name = 'yield_curve_term_premium'"
                    ).fetchall()
                }
                extra_sel = (
                    "core_term_premium_10y_bps, sovereign_spread_10y_bps"
                    if "core_term_premium_10y_bps" in tp_cols
                    else "NULL AS core_term_premium_10y_bps, NULL AS sovereign_spread_10y_bps"
                )
                tp_rows = conn.execute(
                    f"""
                    SELECT
                        obs_date, model_id, n_factors, y10_observed_pct, y10_fitted_pct,
                        y10_expected_rate_pct, term_premium_10y_pct, term_premium_10y_bps,
                        fit_rmse_bps, sample_start_date, sample_obs_days,
                        {extra_sel}
                    FROM yield_curve_term_premium
                    WHERE country_iso = ? AND curve_type = ?
                    ORDER BY obs_date ASC
                    """,
                    [iso, ctype],
                ).fetchall()
            tp_summary = summarize_term_premium_rows(tp_rows)

            # Daily historical time series of 2Y, 10Y, 2s10s, 10Y Term Premium, & 10Y Expected Short Rate
            param_by_dt: dict[date, tuple[float | None, float | None, float | None]] = {
                r[0]: (
                    round(float(r[9]), 3) if r[9] is not None else None,
                    round(float(r[11]), 3) if r[11] is not None else None,
                    round(float(r[13]), 1) if r[13] is not None else None,
                )
                for r in param_rows
            }
            tp_by_dt: dict[
                date,
                tuple[float, float, float, float, float | None, float | None],
            ] = {
                r[0]: (
                    round(float(r[7]), 1),  # term_premium_10y_bps
                    round(float(r[6]), 3),  # term_premium_10y_pct
                    round(float(r[5]), 3),  # y10_expected_rate_pct
                    round(float(r[3]), 3),  # y10_observed_pct
                    round(float(r[11]) / 100.0, 3) if r[11] is not None else None,  # core_tp_pct
                    round(float(r[12]) / 100.0, 3) if r[12] is not None else None,  # spread_pct
                )
                for r in tp_rows
            }
            has_ez_split = any(r[11] is not None for r in tp_rows)
            all_hist_dates = sorted(set(param_by_dt.keys()) | set(tp_by_dt.keys()))
            hist_dates: list[str] = []
            hist_y02: list[float | None] = []
            hist_y10: list[float | None] = []
            hist_s210: list[float | None] = []
            hist_tp_bps: list[float | None] = []
            hist_tp_pct: list[float | None] = []
            hist_eh_pct: list[float | None] = []
            hist_core_tp_pct: list[float | None] = []
            hist_sprd_pct: list[float | None] = []
            for r_dt in all_hist_dates:
                p_tup = param_by_dt.get(r_dt)
                tp_tup = tp_by_dt.get(r_dt)
                hist_dates.append(r_dt.isoformat())
                hist_y02.append(p_tup[0] if p_tup else None)
                # Prefer consistent zero-coupon 10Y yield from tp_tup when available so y10 == EH + TP
                y10_v = (tp_tup[3] if tp_tup is not None else None) or (
                    p_tup[1] if p_tup and p_tup[1] is not None else None
                )
                hist_y10.append(y10_v)
                hist_s210.append(p_tup[2] if p_tup else None)
                hist_tp_bps.append(tp_tup[0] if tp_tup else None)
                hist_tp_pct.append(tp_tup[1] if tp_tup else None)
                hist_eh_pct.append(tp_tup[2] if tp_tup else None)
                if has_ez_split:
                    hist_core_tp_pct.append(tp_tup[4] if tp_tup else None)
                    hist_sprd_pct.append(tp_tup[5] if tp_tup else None)

            history_obj: dict[str, Any] = {
                "dates": hist_dates,
                "y02": hist_y02,
                "y10": hist_y10,
                "slope2s10sBps": hist_s210,
                "termPremium10yBps": hist_tp_bps,
                "termPremium10yPct": hist_tp_pct,
                "expectedRate10yPct": hist_eh_pct,
            }
            if has_ez_split:
                history_obj["coreTermPremium10yPct"] = hist_core_tp_pct
                history_obj["sovereignSpread10yPct"] = hist_sprd_pct

            curves_out.append(
                {
                    "countryIso": iso,
                    "countryName": country_names.get(iso, iso),
                    "curveType": ctype,
                    "provider": provider,
                    "latestDate": latest_dt.isoformat(),
                    "snapshots": snapshots,
                    "forwardCurve": forward_curve,
                    "latestMetrics": latest_params_obj,
                    "termPremium": tp_summary,
                    "history": history_obj,
                }
            )

    payload = {
        "builtAt": datetime.now(UTC).isoformat(),
        "curvesCount": len(curves_out),
        "curves": curves_out,
    }
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    tmp = out_path.with_suffix(".tmp.json")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(out_path)
    return out_path, len(text.encode("utf-8"))
