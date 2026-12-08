"""Compile DuckDB Gold views into sharded JSON bundles grouped by Economy, Theme, and Release Date."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from econwatch.config import Settings, get_settings
from econwatch.db.connection import connect_warehouse
from econwatch.markets.curve_pipeline import compile_yield_curves_shard
from econwatch.quality.transforms import compute_transformed_series, summarize_series

THEME_LABELS: dict[str, str] = {
    "NATIONAL_ACCOUNTS": "National Accounts & Activity",
    "CONSUMER_DEMAND": "Consumer & Domestic Demand",
    "HOUSING_CONSTRUCTION": "Housing & Construction",
    "EXTERNAL_SECTOR": "External Sector & Trade",
    "INFLATION_LABOR": "Inflation & Labor Markets",
    "SURVEYS_LEADING": "Surveys & Leading Indicators",
    "MONETARY_MARKETS": "Monetary Policy & Financial Markets",
}


def _write_json(path: Path, payload: Any) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return len(text.encode("utf-8"))


def _clean_num(val: float, decimals: int = 4) -> float | None:
    if not np.isfinite(val):
        return None
    return round(float(val), decimals)


def compile_static_shards(
    settings: Settings | None = None,
    *,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Compile all static JSON shards required by the EconWatch Cloudflare Worker SPA."""
    cfg = settings or get_settings()
    target_dir = out_dir or cfg.web_data_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    built_at = datetime.now(UTC).isoformat()
    bytes_written = 0
    files_written = 0

    with connect_warehouse(cfg, read_only=True) as conn:
        countries_rows = conn.execute(
            """
            SELECT country_iso, iso2, name, region, tier, currency, central_bank,
                   is_g10, is_g20, is_oecd, is_eurozone_member
            FROM dim_countries
            ORDER BY
                CASE tier
                    WHEN 'G10' THEN 1
                    WHEN 'G20_NON_G10' THEN 2
                    WHEN 'OECD_OTHER' THEN 3
                    ELSE 4
                END,
                name
            """
        ).fetchall()

        indicators_rows = conn.execute(
            """
            SELECT indicator_code, name, short_name, category, default_frequency,
                   default_units, default_transform, higher_is_expansionary, description
            FROM dim_indicators
            """
        ).fetchall()

        selected_meta = conn.execute(
            """
            SELECT
                r.canonical_id,
                r.series_uid,
                r.country_iso,
                r.country_tier,
                r.indicator_code,
                r.category,
                r.provider,
                r.provider_dataset,
                r.series_id,
                r.priority_rank,
                r.frequency,
                r.seasonal_adj,
                r.units,
                r.currency,
                r.transform
            FROM v_selected_series s
            JOIN series_registry r ON s.series_uid = r.series_uid
            WHERE s.obs_count > 0
            ORDER BY r.country_iso, r.category, r.indicator_code
            """
        ).fetchall()

        obs_rows = conn.execute(
            """
            SELECT canonical_id, obs_date, period_label, value_canonical
            FROM v_gold_observations
            ORDER BY canonical_id, obs_date ASC
            """
        ).fetchall()

        # Fetch US ALFRED vintage snapshots where >1 vintage exists
        vintage_rows = conn.execute(
            """
            SELECT o.canonical_id, o.obs_date, o.period_label, o.vintage_date, o.value_canonical
            FROM observations o
            JOIN v_selected_series s ON o.series_uid = s.series_uid
            WHERE o.quality_status != 'QUARANTINED'
              AND o.vintage_date >= DATE '2000-01-01'
            ORDER BY o.canonical_id, o.obs_date, o.vintage_date
            """
        ).fetchall()

        release_rows = conn.execute(
            """
            SELECT
                e.event_id, e.canonical_id, r.country_iso, c.name AS country_name,
                r.indicator_code, i.name AS indicator_name, i.short_name, r.category,
                r.frequency, e.obs_date, e.period_label, e.release_date, e.release_source,
                e.actual_transform_value, e.prior_period_value, e.prior_vintage_revision,
                e.model_expected_value, e.surprise_zscore, e.next_expected_release_date
            FROM release_events e
            JOIN v_selected_series s ON e.canonical_id = s.canonical_id
            JOIN series_registry r ON s.series_uid = r.series_uid
            JOIN dim_countries c ON r.country_iso = c.country_iso
            JOIN dim_indicators i ON r.indicator_code = i.indicator_code
            ORDER BY e.release_date DESC, r.country_iso, r.indicator_code
            """
        ).fetchall()

        flag_rows = conn.execute(
            """
            SELECT flag_id, series_uid, canonical_id, obs_date, check_type, severity,
                   observed_value, reference_value, metric_score, resolution_status, details, created_at
            FROM data_quality_flags
            WHERE resolution_status = 'OPEN'
            ORDER BY
                CASE severity WHEN 'CRITICAL_QUARANTINE' THEN 1 WHEN 'WARNING' THEN 2 ELSE 3 END,
                created_at DESC
            LIMIT 500
            """
        ).fetchall()

        run_rows = conn.execute(
            """
            SELECT run_id, provider, status, series_attempted, series_succeeded, series_failed,
                   rows_inserted, flags_raised, http_requests_count, duration_ms, started_at
            FROM ingestion_runs
            ORDER BY started_at DESC
            LIMIT 40
            """
        ).fetchall()

        forecast_rows = conn.execute(
            """
            SELECT canonical_id, model_family, model_id, model_version, origin_date,
                   target_date, target_period_label, horizon_steps, horizon_unit,
                   horizon_bucket, target_transform, point_forecast,
                   q10, q25, q50, q75, q90, backtest_rmse_ratio_vs_ar, drivers_json
            FROM forecasts
            WHERE is_backtest = FALSE
            ORDER BY canonical_id, model_family, target_date
            """
        ).fetchall()

        backtest_rows = conn.execute(
            """
            SELECT country_iso, canonical_id, model_family, model_id, horizon_steps,
                   n_eval_origins, rmse, mae, crps, rmse_ratio_vs_benchmark,
                   directional_hit_rate, ensemble_weight
            FROM model_backtest_metrics
            ORDER BY canonical_id, horizon_steps, rmse ASC
            """
        ).fetchall()

        yc_hist_rows = conn.execute(
            """
            SELECT country_iso, obs_date, y02, y05, y10, y30
            FROM yield_curve_params
            WHERE curve_type = 'NOMINAL_ZERO'
              AND obs_date >= DATE '2020-01-01'
            ORDER BY country_iso, obs_date ASC
            """
        ).fetchall()

    # Index lookup maps
    countries_list = [
        {
            "iso3": r[0],
            "iso2": r[1],
            "name": r[2],
            "region": r[3],
            "tier": r[4],
            "currency": r[5],
            "centralBank": r[6],
            "isG10": bool(r[7]),
            "isG20": bool(r[8]),
            "isOecd": bool(r[9]),
            "isEurozoneMember": bool(r[10]),
        }
        for r in countries_rows
    ]
    country_by_iso = {c["iso3"]: c for c in countries_list}

    indicators_map = {
        r[0]: {
            "code": r[0],
            "name": r[1],
            "shortName": r[2],
            "category": r[3],
            "categoryLabel": THEME_LABELS.get(r[3], r[3]),
            "defaultFrequency": r[4],
            "defaultUnits": r[5],
            "defaultTransform": r[6],
            "higherIsExpansionary": r[7],
            "description": r[8],
        }
        for r in indicators_rows
    }

    # Group raw observations by canonical_id
    obs_by_cid: dict[str, tuple[list[Any], list[str], list[float]]] = {}
    for cid, odt, plabel, val in obs_rows:
        bucket = obs_by_cid.get(cid)
        if bucket is None:
            bucket = ([], [], [])
            obs_by_cid[cid] = bucket
        bucket[0].append(odt)
        bucket[1].append(plabel)
        bucket[2].append(float(val))

    # Group multi-vintage history by canonical_id (only keep dates that actually revised or have vintages)
    vintages_by_cid: dict[str, list[dict[str, Any]]] = {}
    tmp_v: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for cid, odt, plabel, vdt, val in vintage_rows:
        tmp_v.setdefault((cid, plabel), []).append(
            {"vintageDate": vdt.isoformat(), "value": round(float(val), 4)}
        )
    for (cid, plabel), entries in tmp_v.items():
        if len(entries) >= 2:
            vintages_by_cid.setdefault(cid, []).append(
                {"period": plabel, "vintages": entries}
            )

    # Precompute series payloads, economy shards, theme shards, and global heatmap cells
    heatmap_cells: list[dict[str, Any]] = []
    economy_series: dict[str, list[dict[str, Any]]] = {}
    theme_series: dict[str, list[dict[str, Any]]] = {k: [] for k in THEME_LABELS}
    unit_label_by_cid: dict[str, str] = {}

    # Limit daily series points in JSON shards to last ~12 years (~3,100 trading days) to keep shards <200KB
    for (
        cid,
        uid,
        c_iso,
        c_tier,
        ind_code,
        cat,
        prov,
        prov_ds,
        sid,
        prank,
        freq,
        sadj,
        units,
        curr,
        transform,
    ) in selected_meta:
        tup = obs_by_cid.get(cid)
        if not tup:
            continue
        dates, labels, vals_list = tup
        arr = np.array(vals_list, dtype=float)

        summary = summarize_series(
            cid, dates, labels, arr, frequency=freq, transform=transform, units=units
        )
        if summary is None:
            continue

        display_arr, yoy_arr, seq_arr, unit_label = compute_transformed_series(
            arr, frequency=freq, transform=transform, units=units
        )
        unit_label_by_cid[cid] = unit_label

        ind_info = indicators_map.get(ind_code, {})
        c_info = country_by_iso.get(c_iso, {})

        # Trim daily series for compact web shards while keeping 100% of M/Q/A macro history
        max_pts = 3000 if freq == "D" else len(dates)
        sl = slice(-max_pts, None)

        series_dates = [d.isoformat() for d in dates[sl]]
        series_labels = labels[sl]
        series_levels = [_clean_num(v, 4) for v in arr[sl]]
        series_display = [_clean_num(v, 3) for v in display_arr[sl]]
        series_yoy = [_clean_num(v, 3) for v in yoy_arr[sl]]
        series_seq = [_clean_num(v, 3) for v in seq_arr[sl]]

        cell_meta = {
            "canonicalId": cid,
            "seriesUid": uid,
            "countryIso": c_iso,
            "countryName": c_info.get("name", c_iso),
            "countryTier": c_tier,
            "indicatorCode": ind_code,
            "indicatorName": ind_info.get("name", ind_code),
            "shortName": ind_info.get("shortName", ind_code),
            "category": cat,
            "categoryLabel": THEME_LABELS.get(cat, cat),
            "provider": prov,
            "providerDataset": prov_ds,
            "seriesId": sid,
            "priorityRank": prank,
            "frequency": freq,
            "seasonalAdj": sadj,
            "units": units,
            "currency": curr,
            "transform": transform,
            "displayUnit": unit_label,
            "higherIsExpansionary": ind_info.get("higherIsExpansionary"),
            "latestObsDate": summary.latest_obs_date.isoformat(),
            "latestPeriod": summary.latest_period_label,
            "latestLevel": summary.latest_level,
            "latestValue": summary.latest_display_value,
            "priorValue": summary.prior_display_value,
            "yoyValue": summary.yoy_value,
            "seqValue": summary.seq_value,
            "zscore5y": summary.zscore_5y,
            "percentile10y": summary.percentile_10y,
        }
        heatmap_cells.append(cell_meta)

        full_series_obj = {
            **cell_meta,
            "dates": series_dates,
            "periods": series_labels,
            "levels": series_levels,
            "displayValues": series_display,
            "yoyValues": series_yoy,
            "seqValues": series_seq,
            "revisions": vintages_by_cid.get(cid, []),
        }
        economy_series.setdefault(c_iso, []).append(full_series_obj)

        # Theme shards carry compact last 15Y history for cross-country comparison charts
        theme_max = 1500 if freq == "D" else (180 if freq == "M" else 65)
        tsl = slice(-theme_max, None)
        theme_series.setdefault(cat, []).append(
            {
                **cell_meta,
                "dates": [d.isoformat() for d in dates[tsl]],
                "periods": labels[tsl],
                "levels": [_clean_num(v, 4) for v in arr[tsl]],
                "displayValues": [_clean_num(v, 3) for v in display_arr[tsl]],
                "yoyValues": [_clean_num(v, 3) for v in yoy_arr[tsl]],
            }
        )

    active_country_isos = sorted(economy_series.keys())
    for c in countries_list:
        c["activeSeriesCount"] = len(economy_series.get(c["iso3"], []))

    # 1. Write Economy shards (`economies/{ISO3}.json`)
    for iso3, s_list in economy_series.items():
        bytes_written += _write_json(
            target_dir / "economies" / f"{iso3}.json",
            {
                "builtAt": built_at,
                "country": country_by_iso.get(iso3, {"iso3": iso3}),
                "series": s_list,
            },
        )
        files_written += 1

    # 2. Write Theme shards (`themes/{CATEGORY}.json`)
    for cat, s_list in theme_series.items():
        bytes_written += _write_json(
            target_dir / "themes" / f"{cat}.json",
            {
                "builtAt": built_at,
                "category": cat,
                "categoryLabel": THEME_LABELS.get(cat, cat),
                "series": s_list,
            },
        )
        files_written += 1

    # 3. Write Release Stream shard (`releases/release_stream.json`)
    releases_payload = [
        {
            "eventId": r[0],
            "canonicalId": r[1],
            "countryIso": r[2],
            "countryName": r[3],
            "indicatorCode": r[4],
            "indicatorName": r[5],
            "shortName": r[6],
            "category": r[7],
            "categoryLabel": THEME_LABELS.get(r[7], r[7]),
            "frequency": r[8],
            "obsDate": r[9].isoformat(),
            "period": r[10],
            "releaseDate": r[11].isoformat(),
            "releaseSource": r[12],
            "actualValue": r[13],
            "priorValue": r[14],
            "revisionDelta": r[15],
            "modelExpected": r[16],
            "surpriseZscore": r[17],
            "nextExpectedReleaseDate": r[18].isoformat() if r[18] else None,
            "displayUnit": unit_label_by_cid.get(r[1], ""),
        }
        for r in release_rows
    ]
    bytes_written += _write_json(
        target_dir / "releases" / "release_stream.json",
        {"builtAt": built_at, "events": releases_payload},
    )
    files_written += 1

    # 4. Write Global Heatmap & Catalog shards
    bytes_written += _write_json(
        target_dir / "overview" / "heatmap_latest.json",
        {"builtAt": built_at, "cells": heatmap_cells},
    )
    files_written += 1

    bytes_written += _write_json(
        target_dir / "catalog.json",
        {
            "builtAt": built_at,
            "themes": [{"code": k, "label": v} for k, v in THEME_LABELS.items()],
            "countries": countries_list,
            "indicators": list(indicators_map.values()),
        },
    )
    files_written += 1

    # 5. Write Forecasts & Backtest Leaderboard shard (`forecasts/matrix_latest.json`)
    forecasts_payload = [
        {
            "canonicalId": f[0],
            "countryIso": f[0].split(".")[0],
            "indicatorCode": f[0].split(".")[1] if "." in f[0] else f[0],
            "modelFamily": f[1],
            "modelId": f[2],
            "modelVersion": f[3],
            "originDate": f[4].isoformat(),
            "targetDate": f[5].isoformat(),
            "targetPeriod": f[6],
            "horizonSteps": f[7],
            "horizonUnit": f[8],
            "horizonBucket": f[9],
            "targetTransform": f[10],
            "pointForecast": f[11],
            "q10": f[12],
            "q25": f[13],
            "q50": f[14],
            "q75": f[15],
            "q90": f[16],
            "rmseRatioVsAr": f[17],
            "drivers": json.loads(f[18]) if isinstance(f[18], str) and f[18] else f[18],
        }
        for f in forecast_rows
    ]
    backtest_payload = [
        {
            "countryIso": b[0],
            "canonicalId": b[1],
            "indicatorCode": b[1].split(".")[1] if "." in b[1] else b[1],
            "modelFamily": b[2],
            "modelId": b[3],
            "horizonSteps": b[4],
            "nEvalOrigins": b[5],
            "rmse": b[6],
            "mae": b[7],
            "crps": b[8],
            "rmseRatioVsBenchmark": b[9],
            "directionalHitRate": b[10],
            "ensembleWeight": b[11],
        }
        for b in backtest_rows
    ]

    # Build quarterly actual history lookup for sovereign yield curve points (Y02, Y05, Y10, Y30, SLOPE_2S10S)
    yc_q_hist: dict[str, dict[str, tuple[str, float]]] = {}
    for c_iso, odt, y02, y05, y10, y30 in yc_hist_rows:
        d_str = odt.isoformat()
        qlbl = f"{odt.year}-Q{(odt.month - 1) // 3 + 1}"
        for ind_c, val in [
            ("YIELD_02Y", y02),
            ("YIELD_05Y", y05),
            ("YIELD_10Y", y10),
            ("YIELD_30Y", y30),
        ]:
            if val is not None:
                yc_q_hist.setdefault(f"{c_iso}.{ind_c}", {})[qlbl] = (d_str, float(val))
        if y10 is not None and y02 is not None:
            yc_q_hist.setdefault(f"{c_iso}.SLOPE_2S10S", {})[qlbl] = (
                d_str,
                round((float(y10) - float(y02)) * 100.0, 1),
            )

    # Attach compact last-20-quarter actual history per forecasted canonical_id for fan-chart anchoring
    fcst_cids = sorted({f["canonicalId"] for f in forecasts_payload})
    actual_history: dict[str, dict[str, list[Any]]] = {}
    for cid in fcst_cids:
        iso, ind_code = cid.split(".", 1)
        matching_s = next(
            (s for s in economy_series.get(iso, []) if s["indicatorCode"] == ind_code),
            None,
        )
        if matching_s:
            # Resample to quarterly tail (~20 quarters) cleanly
            pts = [
                (d, p, v)
                for d, p, v in zip(
                    matching_s["dates"],
                    matching_s["periods"],
                    matching_s["yoyValues"]
                    if ind_code in {"GDP_REAL", "CPI_HEADLINE", "CPI_CORE"}
                    else matching_s["displayValues"],
                )
                if v is not None
            ]
            by_q: dict[str, tuple[str, float]] = {}
            for d, _p, v in pts:
                yr = int(d[:4])
                mo = int(d[5:7])
                q = (mo - 1) // 3 + 1
                qlbl = f"{yr}-Q{q}"
                by_q[qlbl] = (d, float(v))
            # Extend YIELD_02Y/YIELD_10Y with fresher yield curve actuals when available
            if cid in yc_q_hist:
                by_q.update(yc_q_hist[cid])
            tail_q = sorted(by_q.items())[-20:]
            actual_history[cid] = {
                "periods": [k for k, _ in tail_q],
                "dates": [v[0] for _, v in tail_q],
                "values": [round(v[1], 3) for _, v in tail_q],
            }
        elif cid in yc_q_hist:
            tail_q = sorted(yc_q_hist[cid].items())[-20:]
            actual_history[cid] = {
                "periods": [k for k, _ in tail_q],
                "dates": [v[0] for _, v in tail_q],
                "values": [round(v[1], 3) for _, v in tail_q],
            }

    bytes_written += _write_json(
        target_dir / "forecasts" / "matrix_latest.json",
        {
            "builtAt": built_at,
            "forecasts": forecasts_payload,
            "backtestMetrics": backtest_payload,
            "actualHistory": actual_history,
        },
    )
    files_written += 1

    # 6. Write Data Hygiene & Ingestion Health shard (`quality/health.json`)
    quality_payload = {
        "builtAt": built_at,
        "flags": [
            {
                "flagId": fl[0],
                "seriesUid": fl[1],
                "canonicalId": fl[2],
                "obsDate": fl[3].isoformat() if fl[3] else None,
                "checkType": fl[4],
                "severity": fl[5],
                "observedValue": fl[6],
                "referenceValue": fl[7],
                "metricScore": fl[8],
                "resolutionStatus": fl[9],
                "details": fl[10],
                "createdAt": fl[11].isoformat() if fl[11] else None,
            }
            for fl in flag_rows
        ],
        "recentRuns": [
            {
                "runId": rr[0],
                "provider": rr[1],
                "status": rr[2],
                "seriesAttempted": rr[3],
                "seriesSucceeded": rr[4],
                "seriesFailed": rr[5],
                "rowsInserted": rr[6],
                "flagsRaised": rr[7],
                "httpRequestsCount": rr[8],
                "durationMs": rr[9],
                "startedAt": rr[10].isoformat() if rr[10] else None,
            }
            for rr in run_rows
        ],
    }
    bytes_written += _write_json(target_dir / "quality" / "health.json", quality_payload)
    files_written += 1

    # 7. Write Yield Curves shard (`markets/yield_curves_g10.json`)
    _, yc_bytes = compile_yield_curves_shard(cfg, out_dir=target_dir)
    bytes_written += yc_bytes
    files_written += 1

    # 8. Write top-level manifest
    manifest = {
        "schemaVersion": "1.0.0",
        "builtAt": built_at,
        "activeEconomiesCount": len(active_country_isos),
        "activeEconomies": active_country_isos,
        "totalCountriesRegistered": len(countries_list),
        "totalIndicatorsRegistered": len(indicators_map),
        "activeCanonicalSeriesCount": len(heatmap_cells),
        "openQualityFlagsCount": len(flag_rows),
        "criticalQuarantinesCount": sum(1 for fl in flag_rows if fl[5] == "CRITICAL_QUARANTINE"),
        "forecastsCount": len(forecasts_payload),
    }
    bytes_written += _write_json(target_dir / "manifest.json", manifest)
    files_written += 1

    return {
        "target_dir": str(target_dir),
        "files_written": files_written,
        "bytes_written": bytes_written,
        "manifest": manifest,
    }
