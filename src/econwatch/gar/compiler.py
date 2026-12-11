"""Split static JSON shard compiler for the Growth-at-Risk (GaR) & EWS Monitor."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from econwatch.forecasting.panel import (
    _to_qoq_saar,
    _to_yoy_pct,
    date_to_quarter_end,
    is_native_yoy,
)
from econwatch.forecasting.runner import FORECAST_CORE_ISOS
from econwatch.gar import GAR_G10_ISOS


def _sanitize_json(obj: Any) -> Any:
    """Recursively coerce non-finite floats (NaN/Inf) to None before strict JSON serialization."""
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _write_json_checked(path: Path, payload: Any, *, max_bytes: int = 24 * 1024 * 1024) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_sanitize_json(payload), separators=(",", ":"), allow_nan=False)
    raw = text.encode("utf-8")
    if len(raw) > max_bytes:
        raise ValueError(f"Compiled shard {path.name} exceeds size guard ({len(raw):,} > {max_bytes:,} bytes)")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    return len(raw)


def _safe_float(val: Any, ndigits: int = 2) -> float | None:
    if val is None:
        return None
    f = float(val)
    return round(f, ndigits) if np.isfinite(f) else None


def extract_gar_pulse_summary(conn: duckdb.DuckDBPyConnection) -> dict[str, Any] | None:
    """Return compact 6-field scalar GaR pulse for optional embedding in heatmap & weekly reports."""
    try:
        cnt = conn.execute(
            "SELECT COUNT(*) FROM gar_distributions WHERE estimation_kind = 'LIVE_REALTIME'"
        ).fetchone()[0]
    except duckdb.Error:
        return None
    if not cnt:
        return None

    latest_w = conn.execute(
        "SELECT MAX(as_of_week_date) FROM gar_distributions WHERE estimation_kind = 'LIVE_REALTIME'"
    ).fetchone()[0]
    if latest_w is None:
        return None

    fci_rows = conn.execute(
        """
        SELECT country_iso, fci_ewma13w, regime_label
        FROM gar_fci_weekly
        QUALIFY obs_date = MAX(obs_date) OVER (PARTITION BY country_iso)
        """
    ).fetchall()
    g10_fci = [float(r[1]) for r in fci_rows if r[0] in GAR_G10_ISOS and r[1] is not None]
    em_fci = [float(r[1]) for r in fci_rows if r[0] not in GAR_G10_ISOS and r[1] is not None]
    stressed = sum(1 for r in fci_rows if r[2] == "Stressed")

    gar4_rows = conn.execute(
        """
        SELECT country_iso, gar_5pct, chg_4w_gar5
        FROM gar_distributions
        WHERE estimation_kind = 'LIVE_REALTIME'
          AND model_id = 'GAR_HIERARCHICAL'
          AND horizon_quarters = 4
          AND as_of_week_date = ?
        """,
        [latest_w],
    ).fetchall()
    gar4_vals = [float(r[1]) for r in gar4_rows if r[1] is not None]
    worst_mover = None
    movers = [(str(r[0]), float(r[2])) for r in gar4_rows if r[2] is not None]
    if movers:
        movers.sort(key=lambda x: x[1])
        worst_mover = {"countryIso": movers[0][0], "chg4wGar5Pp": round(movers[0][1], 2)}

    return {
        "asOfDate": latest_w.isoformat(),
        "g10MedianFci": round(float(np.median(g10_fci)), 2) if g10_fci else None,
        "emMedianFci": round(float(np.median(em_fci)), 2) if em_fci else None,
        "medianGar5_4q": round(float(np.median(gar4_vals)), 2) if gar4_vals else None,
        "stressedCount": int(stressed),
        "largest4wTailShift": worst_mover,
    }


def compile_gar_shards(
    conn: duckdb.DuckDBPyConnection,
    target_dir: Path,
    *,
    built_at: str | None = None,
) -> tuple[int, int]:
    """Compile split shards:
      - `overview/gar_latest.json` (<180 KB: 23-economy matrix, global pulse, pooled backtest, live 61-pt densities)
      - `gar/{ISO}.json` (~25-35 KB each: lazy-loaded historical FCI/EWS/GaR fan + 1W/4W/13W waterfalls)
    Returns `(files_written, bytes_written)`.
    """
    ts_built = built_at or datetime.now(UTC).isoformat()
    try:
        latest_w = conn.execute(
            "SELECT MAX(as_of_week_date) FROM gar_distributions WHERE estimation_kind = 'LIVE_REALTIME'"
        ).fetchone()[0]
    except duckdb.Error:
        return 0, 0
    if latest_w is None:
        return 0, 0

    countries_meta = {
        r[0]: {"name": r[1], "tier": r[2], "region": r[3]}
        for r in conn.execute("SELECT country_iso, name, tier, region FROM dim_countries").fetchall()
    }

    # Latest FCI per country
    fci_latest = {
        r[0]: {
            "obsDate": r[1].isoformat(),
            "dataThroughDate": r[2].isoformat(),
            "isPartial": bool(r[3]),
            "fciEwma13w": _safe_float(r[4], 2),
            "fciSpot1w": _safe_float(r[5], 2),
            "fciPercentile": _safe_float(r[6], 1),
            "regime": str(r[7]),
            "fciTier": str(r[8]),
            "coverageWeight": _safe_float(r[9], 2),
            "chg1w": _safe_float(r[10], 2),
            "chg4w": _safe_float(r[11], 2),
            "chg13w": _safe_float(r[12], 2),
            "components": json.loads(r[13]) if r[13] else {},
        }
        for r in conn.execute(
            """
            SELECT country_iso, obs_date, data_through_date, is_partial,
                   fci_ewma13w, fci_spot_1w, fci_percentile, regime_label, fci_tier,
                   coverage_weight, chg_1w, chg_4w, chg_13w, components_json
            FROM gar_fci_weekly
            QUALIFY obs_date = MAX(obs_date) OVER (PARTITION BY country_iso)
            """
        ).fetchall()
    }

    # Latest EWS per country
    ews_latest = {
        r[0]: {
            "obsDate": r[1].isoformat(),
            "periodLabel": str(r[2]),
            "ewsZscore": _safe_float(r[3], 2),
            "ewsScore": _safe_float(r[4], 1),
            "regime": str(r[5]),
            "coverageWeight": _safe_float(r[6], 2),
            "creditGapPp": _safe_float(r[7], 1),
            "credit3yChgPp": _safe_float(r[8], 1),
            "privateDsrPct": _safe_float(r[9], 1),
            "realHouse3yPct": _safe_float(r[10], 1),
            "caGdpPct": _safe_float(r[11], 1),
            "reerMisalignPct": _safe_float(r[12], 1),
            "pillarsDetail": json.loads(r[13]) if r[13] else {},
        }
        for r in conn.execute(
            """
            SELECT country_iso, obs_date, period_label, ews_zscore, ews_score_0_100,
                   regime_label, coverage_weight, credit_gap_pp, credit_3y_chg_pp,
                   private_dsr_pct, real_house_3y_pct, ca_gdp_pct, reer_misalign_pct,
                   pillars_json
            FROM gar_ews_quarterly
            QUALIFY obs_date = MAX(obs_date) OVER (PARTITION BY country_iso)
            """
        ).fetchall()
    }

    # Live GaR distributions for latest week
    live_rows = conn.execute(
        """
        SELECT country_iso, horizon_quarters, target_date, target_period_label, target_transform,
               info_lag_g, q05, q10, q25, q50, q75, q90,
               skewt_xi, skewt_omega, skewt_alpha, skewt_nu, fit_status, fit_rmse,
               gar_5pct, es_5pct, prob_below_zero, prob_growth_recession, downside_skew,
               data_sufficiency_status, chg_1w_gar5, chg_4w_gar5, chg_13w_gar5,
               attribution_json, density_grid_json
        FROM gar_distributions
        WHERE estimation_kind = 'LIVE_REALTIME'
          AND model_id = 'GAR_HIERARCHICAL'
          AND as_of_week_date = ?
        ORDER BY country_iso, horizon_quarters
        """,
        [latest_w],
    ).fetchall()

    # Backtest metrics (per country & __POOLED__)
    bt_rows = conn.execute(
        """
        SELECT country_iso, horizon_quarters, model_id, eval_sample, target_transform,
               n_eval_origins, n_hits_q05, emp_cov_q05, cov_ci_low_q05, cov_ci_high_q05,
               emp_cov_q10, emp_cov_80, pinball_q05, pinball_q50,
               qsr_q05_vs_nofci, qsr_q05_vs_locshift, qsr_q05_vs_ar1, qsr_q05_vs_uncond,
               dm_pval_vs_nofci, dm_pval_vs_ar1, dq_pooled_pval
        FROM gar_backtest_metrics
        ORDER BY country_iso, horizon_quarters, eval_sample, model_id
        """
    ).fetchall()

    bt_by_key: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    pooled_bt: dict[str, dict[str, Any]] = {}
    full_dq_by_key: dict[tuple[str, int, str], float | None] = {}
    for r in bt_rows:
        if str(r[3]) == "FULL":
            full_dq_by_key[(str(r[0]), int(r[1]), str(r[2]))] = _safe_float(r[20], 3)

    for r in bt_rows:
        iso, h, mid, esamp = str(r[0]), int(r[1]), str(r[2]), str(r[3])
        ci_lo = _safe_float(r[8], 3)
        ci_hi = _safe_float(r[9], 3)
        dq_val = _safe_float(r[20], 3)
        # Cite full-sample DQ for pooled calibration gate so missing COVID quarters don't shift lag indices
        dq_gate = full_dq_by_key.get((iso, h, mid)) if iso == "__POOLED__" else dq_val
        if ci_lo is not None and ci_hi is not None:
            if not (ci_lo <= 0.05 <= ci_hi):
                cal_status = "UNCALIBRATED"
            elif dq_gate is not None and dq_gate < 0.05:
                cal_status = "UNCONDITIONAL_ONLY"
            else:
                cal_status = "CALIBRATED"
        else:
            cal_status = "UNKNOWN"

        qsr_ar1 = _safe_float(r[16], 3)
        dm_ar1 = _safe_float(r[19], 3)
        if qsr_ar1 is not None and dm_ar1 is not None:
            skill_status = "BELOW_BENCHMARK" if (qsr_ar1 > 1.0 and dm_ar1 < 0.10) else "COMPETITIVE"
        else:
            skill_status = "UNKNOWN"

        rec = {
            "modelId": mid,
            "evalSample": esamp,
            "targetTransform": str(r[4]),
            "nEval": int(r[5]),
            "nHitsQ05": int(r[6]),
            "empCovQ05": _safe_float(r[7], 3),
            "covCiLow": ci_lo,
            "covCiHigh": ci_hi,
            "calibrationStatus": cal_status,
            "skillStatus": skill_status,
            "empCovQ10": _safe_float(r[10], 3),
            "empCov80": _safe_float(r[11], 3),
            "pinballQ05": _safe_float(r[12], 3),
            "pinballQ50": _safe_float(r[13], 3),
            "qsrVsNoFci": _safe_float(r[14], 3),
            "qsrVsLocShift": _safe_float(r[15], 3),
            "qsrVsAr1": _safe_float(r[16], 3),
            "qsrVsUncond": _safe_float(r[17], 3),
            "dmPvalVsNoFci": _safe_float(r[18], 3),
            "dmPvalVsAr1": _safe_float(r[19], 3),
            "dqPooledPval": _safe_float(r[20], 3),
        }
        bt_by_key[(iso, h, mid, esamp)] = rec
        if iso == "__POOLED__" and mid == "GAR_HIERARCHICAL":
            pooled_bt.setdefault(f"h{h}", {})[esamp] = rec

    live_by_iso: dict[str, dict[str, Any]] = {}
    waterfalls_by_iso: dict[str, dict[str, Any]] = {}
    densities_by_iso: dict[str, dict[str, Any]] = {}

    for r in live_rows:
        iso = str(r[0])
        h = int(r[1])
        hkey = f"h{h}"
        live_by_iso.setdefault(iso, {})[hkey] = {
            "targetDate": r[2].isoformat(),
            "targetPeriod": str(r[3]),
            "targetTransform": str(r[4]),
            "infoLagG": int(r[5]),
            "q05": _safe_float(r[6], 2),
            "q10": _safe_float(r[7], 2),
            "q25": _safe_float(r[8], 2),
            "q50": _safe_float(r[9], 2),
            "q75": _safe_float(r[10], 2),
            "q90": _safe_float(r[11], 2),
            "fitStatus": str(r[16]) if r[16] else None,
            "fitRmse": _safe_float(r[17], 3),
            "gar5": _safe_float(r[18], 2),
            "es5": _safe_float(r[19], 2),
            "probBelowZero": _safe_float(r[20], 3),
            "probGrowthRecession": _safe_float(r[21], 3),
            "downsideSkew": _safe_float(r[22], 2),
            "dataSufficiency": str(r[23]),
            "chg1wGar5": _safe_float(r[24], 2),
            "chg4wGar5": _safe_float(r[25], 2),
            "chg13wGar5": _safe_float(r[26], 2),
            "skewtNu": _safe_float(r[15], 1),
            "backtest": {
                "EX_COVID": bt_by_key.get((iso, h, "GAR_HIERARCHICAL", "EX_COVID")),
                "FULL": bt_by_key.get((iso, h, "GAR_HIERARCHICAL", "FULL")),
            },
        }
        waterfalls_by_iso.setdefault(iso, {})[hkey] = json.loads(r[27]) if r[27] else {}
        densities_by_iso.setdefault(iso, {})[hkey] = json.loads(r[28]) if r[28] else {}

    economies_rows: list[dict[str, Any]] = []
    forecast_core_set = set(FORECAST_CORE_ISOS)
    for iso in sorted(live_by_iso.keys()):
        cm = countries_meta.get(iso, {"name": iso, "tier": "G20_NON_G10", "region": "OTHER"})
        economies_rows.append(
            {
                "countryIso": iso,
                "name": cm["name"],
                "tier": cm["tier"],
                "region": cm["region"],
                "hasForecastStudio": iso in forecast_core_set,
                "fci": fci_latest.get(iso),
                "ews": ews_latest.get(iso),
                "horizons": live_by_iso[iso],
                "densities": densities_by_iso.get(iso, {}),
            }
        )

    pulse = extract_gar_pulse_summary(conn)
    overview_payload = {
        "schemaVersion": "1.0",
        "builtAt": ts_built,
        "asOfWeekDate": latest_w.isoformat(),
        "pulse": pulse,
        "pooledBacktest": pooled_bt,
        "economies": economies_rows,
    }

    files_written = 0
    bytes_written = 0
    bytes_written += _write_json_checked(target_dir / "overview" / "gar_latest.json", overview_payload)
    files_written += 1

    # Lazy per-economy detail shards: `gar/{ISO}.json`
    for iso in sorted(live_by_iso.keys()):
        # Compact FCI timeline: quarterly pre-3Y + weekly trailing 156w
        fci_hist_rows = conn.execute(
            """
            SELECT obs_date, fci_ewma13w, fci_spot_1w,
                   rates_short_contrib, term_curve_contrib, credit_stress_contrib,
                   equity_price_contrib, market_vol_contrib, external_fx_contrib
            FROM gar_fci_weekly
            WHERE country_iso = ?
            ORDER BY obs_date ASC
            """,
            [iso],
        ).fetchall()
        fci_compact: list[dict[str, Any]] = []
        n_f = len(fci_hist_rows)
        cutoff_w = max(0, n_f - 156)
        for idx, r in enumerate(fci_hist_rows):
            # Keep every 13th week before trailing 3Y, every week in trailing 3Y
            if idx < cutoff_w and (idx % 13 != 0):
                continue
            fci_compact.append(
                {
                    "date": r[0].isoformat(),
                    "fci": _safe_float(r[1], 2),
                    "spot": _safe_float(r[2], 2),
                    "rates": _safe_float(r[3], 2),
                    "curve": _safe_float(r[4], 2),
                    "credit": _safe_float(r[5], 2),
                    "equity": _safe_float(r[6], 2),
                    "vol": _safe_float(r[7], 2),
                    "fx": _safe_float(r[8], 2),
                }
            )

        ews_hist_rows = conn.execute(
            """
            SELECT obs_date, period_label, ews_score_0_100, ews_zscore,
                   credit_boom_z, housing_val_z, external_deficit_z, reer_overval_z
            FROM gar_ews_quarterly
            WHERE country_iso = ?
            ORDER BY obs_date ASC
            """,
            [iso],
        ).fetchall()
        ews_hist = [
            {
                "date": r[0].isoformat(),
                "period": str(r[1]),
                "score": _safe_float(r[2], 1),
                "z": _safe_float(r[3], 2),
                "credit": _safe_float(r[4], 2),
                "housing": _safe_float(r[5], 2),
                "external": _safe_float(r[6], 2),
                "reer": _safe_float(r[7], 2),
            }
            for r in ews_hist_rows
        ]

        # Realized GDP growth series for overlaying actuals on the historical GaR fan
        gdp_rows = conn.execute(
            """
            SELECT o.obs_date, o.value_canonical, r.transform, r.units
            FROM v_gold_observations o
            JOIN v_selected_series s ON o.canonical_id = s.canonical_id
            JOIN series_registry r ON s.series_uid = r.series_uid
            WHERE o.canonical_id = ?
            ORDER BY o.obs_date ASC
            """,
            [f"{iso}.GDP_REAL"],
        ).fetchall()
        actual_by_h: dict[int, dict[str, float]] = {1: {}, 4: {}}
        if gdp_rows:
            g_dates = [date_to_quarter_end(r[0]) for r in gdp_rows]
            g_vals = [float(r[1]) for r in gdp_rows]
            # Argument order: is_native_yoy(units, transform) — units is col 3, transform is col 2!
            native_yoy = is_native_yoy(str(gdp_rows[0][3] or ""), str(gdp_rows[0][2] or ""))
            s_gdp = pd.Series(g_vals, index=pd.DatetimeIndex(g_dates), dtype=float)
            s_gdp = s_gdp[~s_gdp.index.duplicated(keep="last")].sort_index()
            if native_yoy:
                for ts, val in s_gdp.items():
                    if np.isfinite(val):
                        actual_by_h[1][ts.date().isoformat()] = round(float(val), 2)
                        actual_by_h[4][ts.date().isoformat()] = round(float(val), 2)
            else:
                full_q = pd.date_range(s_gdp.index[0], s_gdp.index[-1], freq="QE")
                s_reg = s_gdp.reindex(full_q)
                g1 = _to_qoq_saar(s_reg).dropna()
                g4 = _to_yoy_pct(s_reg, 4).dropna()
                for ts, val in g1.items():
                    if np.isfinite(val):
                        actual_by_h[1][ts.date().isoformat()] = round(float(val), 2)
                for ts, val in g4.items():
                    if np.isfinite(val):
                        actual_by_h[4][ts.date().isoformat()] = round(float(val), 2)

        # Historical GaR fan per horizon (PSEUDO_OOS vs INSAMPLE_REFIT cleanly labeled)
        fan_by_h: dict[str, list[dict[str, Any]]] = {}
        for h in (1, 4):
            h_rows = conn.execute(
                """
                SELECT target_date, target_period_label, estimation_kind, q05, q10, q50, q90
                FROM gar_distributions
                WHERE country_iso = ?
                  AND horizon_quarters = ?
                  AND model_id = 'GAR_HIERARCHICAL'
                  AND estimation_kind IN ('PSEUDO_OOS', 'INSAMPLE_REFIT')
                ORDER BY target_date ASC, CASE WHEN estimation_kind = 'PSEUDO_OOS' THEN 0 ELSE 1 END ASC
                """,
                [iso, h],
            ).fetchall()
            seen_td: set[str] = set()
            pts: list[dict[str, Any]] = []
            for r in h_rows:
                td = r[0].isoformat()
                if td in seen_td:
                    continue
                seen_td.add(td)
                pts.append(
                    {
                        "date": td,
                        "period": str(r[1]),
                        "kind": str(r[2]),
                        "q05": _safe_float(r[3], 2),
                        "q10": _safe_float(r[4], 2),
                        "q50": _safe_float(r[5], 2),
                        "q90": _safe_float(r[6], 2),
                        "actual": actual_by_h[h].get(td),
                    }
                )
            fan_by_h[f"h{h}"] = pts

        detail_payload = {
            "schemaVersion": "1.0",
            "builtAt": ts_built,
            "countryIso": iso,
            "asOfWeekDate": latest_w.isoformat(),
            "waterfalls": waterfalls_by_iso.get(iso, {}),
            "fciHistory": fci_compact,
            "ewsHistory": ews_hist,
            "garFanHistory": fan_by_h,
        }
        bytes_written += _write_json_checked(target_dir / "gar" / f"{iso}.json", detail_payload)
        files_written += 1

    return files_written, bytes_written
