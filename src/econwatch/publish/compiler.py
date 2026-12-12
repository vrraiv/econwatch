"""Compile DuckDB Gold views into sharded JSON bundles grouped by Economy, Theme, and Release Date."""

from __future__ import annotations

import json
import logging
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from econwatch.config import Settings, get_settings
from econwatch.db.connection import connect_warehouse
from econwatch.forecasting.panel import is_native_yoy
from econwatch.fx.valuation import compile_fx_valuation_shard
from econwatch.gar.compiler import compile_gar_shards, extract_gar_pulse_summary
from econwatch.global_pulse.analytics import (
    build_global_backdrop_snapshot,
    extract_trade_pulse_scalars,
    load_global_series_map,
)
from econwatch.global_pulse.compiler import (
    compile_global_markets_shard,
    compile_global_trade_shard,
)
from econwatch.markets.curve_pipeline import compile_yield_curves_shard
from econwatch.quality.transforms import (
    build_series_revision_summary,
    compute_transformed_series,
    summarize_series,
)

THEME_LABELS: dict[str, str] = {
    "NATIONAL_ACCOUNTS": "National Accounts & Activity",
    "CONSUMER_DEMAND": "Consumer & Domestic Demand",
    "HOUSING_CONSTRUCTION": "Housing & Construction",
    "EXTERNAL_SECTOR": "External Sector & Trade",
    "INFLATION_LABOR": "Inflation & Labor Markets",
    "SURVEYS_LEADING": "Surveys & Leading Indicators",
    "MONETARY_MARKETS": "Monetary Policy & Financial Markets",
}


MAX_SHARD_BYTES = 24 * 1024 * 1024  # Hard guardrail below Cloudflare Workers Static Assets 25 MiB limit


def _write_json(path: Path, payload: Any) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    encoded = text.encode("utf-8")
    if len(encoded) > MAX_SHARD_BYTES:
        raise RuntimeError(
            f"Static shard {path.name} ({len(encoded) / (1024 * 1024):.2f} MiB) exceeds "
            "Cloudflare Workers Static Assets safety cap (24 MiB)."
        )
    tmp.write_text(text, encoding="utf-8")
    # Brief retry for transient Windows file-reader locks (e.g. Vite dev server polling)
    for attempt in range(5):
        try:
            tmp.replace(path)
            break
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.1 * (attempt + 1))
    return len(encoded)


def _clean_num(val: float, decimals: int = 4) -> float | None:
    if not np.isfinite(val):
        return None
    return round(float(val), decimals)


def compile_weekly_reports_index_shard(
    settings: Settings | None = None,
    *,
    out_dir: Path | None = None,
    built_at: str | None = None,
) -> tuple[dict[str, Any], int, Path]:
    """Compile `reports/weekly_index.json` purely from version-controlled `reports/weekly/*.json`."""
    cfg = settings or get_settings()
    target_dir = out_dir or cfg.web_data_dir
    ts = built_at or datetime.now(UTC).isoformat()

    weekly_dir = cfg.repo_root / "reports" / "weekly"
    weekly_reports: list[dict[str, Any]] = []
    if weekly_dir.exists():
        for rpath in sorted(weekly_dir.glob("*.json")):
            if rpath.name == "metrics.json":
                continue
            try:
                parsed = json.loads(rpath.read_text(encoding="utf-8"))
                if isinstance(parsed, dict) and "weekId" in parsed:
                    weekly_reports.append(parsed)
            except Exception:
                continue
    # Sort newest edition first; avoids ASCII '.json' > '-Thu.json' ordering bug on same-week editions
    weekly_reports.sort(
        key=lambda r: (
            str(r.get("asOfDate", "")),
            str(r.get("generatedAt", "")),
            str(r.get("weekId", "")),
        ),
        reverse=True,
    )
    payload = {
        "builtAt": ts,
        "reportsCount": len(weekly_reports),
        "reports": weekly_reports,
    }
    out_path = target_dir / "reports" / "weekly_index.json"
    n_bytes = _write_json(out_path, payload)
    return payload, n_bytes, out_path


def compile_static_shards(
    settings: Settings | None = None,
    *,
    out_dir: Path | None = None,
    as_of: date | None = None,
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
                   default_units, default_transform, higher_is_expansionary, description,
                   COALESCE(data_kind, 'published') AS data_kind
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
                r.transform,
                r.expected_release_lag_days
            FROM v_selected_series s
            JOIN series_registry r ON s.series_uid = r.series_uid
            WHERE s.obs_count > 0
            ORDER BY r.country_iso, r.category, r.indicator_code
            """
        ).fetchall()

        obs_rows = conn.execute(
            """
            SELECT canonical_id, obs_date, period_label, value_canonical, vintage_date
            FROM v_gold_observations
            ORDER BY canonical_id, obs_date ASC
            """
        ).fetchall()

        # Fetch full multi-vintage history (including 1900-01-01 baselines) for any series with real revisions
        vintage_rows = conn.execute(
            """
            WITH revised_uids AS (
                SELECT DISTINCT o.series_uid
                FROM observations o
                JOIN v_selected_series s ON o.series_uid = s.series_uid
                WHERE o.quality_status != 'QUARANTINED'
                GROUP BY o.series_uid, o.obs_date
                HAVING COUNT(DISTINCT o.vintage_date) >= 2
                   AND MAX(o.vintage_date) >= DATE '2000-01-01'
                   AND MAX(o.value_canonical) - MIN(o.value_canonical) > 1e-8
            )
            SELECT o.canonical_id, o.obs_date, o.period_label, o.vintage_date, o.value_canonical
            FROM observations o
            JOIN revised_uids r ON o.series_uid = r.series_uid
            WHERE o.quality_status != 'QUARANTINED'
            ORDER BY o.canonical_id, o.obs_date ASC, o.vintage_date ASC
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
            SELECT f.flag_id, f.series_uid, f.canonical_id, f.obs_date, f.check_type, f.severity,
                   f.observed_value, f.reference_value, f.metric_score, f.resolution_status, f.details, f.created_at
            FROM data_quality_flags f
            LEFT JOIN v_selected_series s ON f.series_uid = s.series_uid
            WHERE f.resolution_status = 'OPEN'
              AND (f.severity = 'CRITICAL_QUARANTINE' OR s.series_uid IS NOT NULL)
            ORDER BY
                CASE f.severity WHEN 'CRITICAL_QUARANTINE' THEN 1 WHEN 'WARNING' THEN 2 ELSE 3 END,
                f.created_at DESC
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
            QUALIFY origin_date = MAX(origin_date) OVER (PARTITION BY split_part(canonical_id, '.', 1))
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

        global_series_map = load_global_series_map(conn)
        global_backdrop = build_global_backdrop_snapshot(
            conn,
            series_map=global_series_map,
            as_of=as_of or date.today(),
        )
        trade_pulse_scalars = extract_trade_pulse_scalars(global_backdrop)
        _, gt_bytes = compile_global_trade_shard(
            conn,
            target_dir,
            built_at=built_at,
            as_of=as_of or date.today(),
            series_map=global_series_map,
        )
        _, gm_bytes = compile_global_markets_shard(
            conn,
            target_dir,
            built_at=built_at,
            as_of=as_of or date.today(),
            series_map=global_series_map,
        )
        bytes_written += gt_bytes + gm_bytes
        files_written += 2

        try:
            gar_files, gar_bytes = compile_gar_shards(conn, target_dir, built_at=built_at)
            bytes_written += gar_bytes
            files_written += gar_files
            gar_pulse = extract_gar_pulse_summary(conn)
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).warning("Skipping GaR shard compilation due to error: %s", exc)
            gar_pulse = None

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
            "dataKind": r[9] or "published",
        }
        for r in indicators_rows
    }

    # Group raw observations by canonical_id (preserving vintage_date for change-tracker release dates)
    obs_by_cid: dict[str, tuple[list[Any], list[str], list[float], list[Any]]] = {}
    for cid, odt, plabel, val, vdt in obs_rows:
        bucket = obs_by_cid.get(cid)
        if bucket is None:
            bucket = ([], [], [], [])
            obs_by_cid[cid] = bucket
        bucket[0].append(odt)
        bucket[1].append(plabel)
        bucket[2].append(float(val))
        bucket[3].append(vdt)

    # Group multi-vintage history by canonical_id for both raw period trails and point-in-time revision summaries
    raw_vintages_by_cid: dict[str, list[tuple[date, str, date, float]]] = {}
    vintages_by_cid: dict[str, list[dict[str, Any]]] = {}
    tmp_v: dict[tuple[str, date, str], list[dict[str, Any]]] = {}
    for cid, odt, plabel, vdt, val in vintage_rows:
        fval = float(val)
        raw_vintages_by_cid.setdefault(cid, []).append((odt, plabel, vdt, fval))
        tmp_v.setdefault((cid, odt, plabel), []).append(
            {"vintageDate": vdt.isoformat(), "value": round(fval, 4)}
        )
    for (cid, _odt, plabel), entries in tmp_v.items():
        if len(entries) >= 2:
            vals_v = [float(e["value"]) for e in entries]
            if max(vals_v) - min(vals_v) > 1e-8:
                vintages_by_cid.setdefault(cid, []).append(
                    {"period": plabel, "vintages": entries}
                )
    for cid in list(vintages_by_cid.keys()):
        # Keep the most recent 24 revised periods so benchmark revisions stay compact in economy shards
        if len(vintages_by_cid[cid]) > 24:
            vintages_by_cid[cid] = vintages_by_cid[cid][-24:]

    # Precompute series payloads, economy shards, theme shards, and global heatmap cells
    heatmap_cells: list[dict[str, Any]] = []
    economy_series: dict[str, list[dict[str, Any]]] = {}
    theme_series: dict[str, list[dict[str, Any]]] = {k: [] for k in THEME_LABELS}
    unit_label_by_cid: dict[str, str] = {}
    change_tracker_series: list[dict[str, Any]] = []
    today_dt = as_of or date.today()
    tracker_cutoff = today_dt - timedelta(days=730)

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
        lag_days,
    ) in selected_meta:
        tup = obs_by_cid.get(cid)
        if not tup:
            continue
        dates, labels, vals_list, vints_list = tup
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

        rev_summary = build_series_revision_summary(
            raw_vintages_by_cid.get(cid, []),
            frequency=freq,
            transform=transform,
            units=units,
        )

        full_series_obj = {
            **cell_meta,
            "dates": series_dates,
            "periods": series_labels,
            "levels": series_levels,
            "displayValues": series_display,
            "yoyValues": series_yoy,
            "seqValues": series_seq,
            "revisions": vintages_by_cid.get(cid, []),
            **({"revisionSummary": rev_summary} if rev_summary is not None else {}),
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

        # Compact 24-month release/observation timeline for the Since-Date Theme Change Heatmap
        # For daily series, keep month-end checkpoints plus weekly tail over last 90 days so shard stays ~600 KB
        ct_points: list[list[Any]] = []
        last_ym = ""
        recent_90 = today_dt - timedelta(days=90)
        for i_pt, (odt_i, vdt_i, disp_v) in enumerate(zip(dates, vints_list, display_arr)):
            if odt_i < tracker_cutoff or not np.isfinite(disp_v):
                continue
            if freq == "D":
                ym = odt_i.strftime("%Y-%m")
                is_last_pt = i_pt == len(dates) - 1
                if not is_last_pt and odt_i < recent_90 and ym == last_ym:
                    continue
                if not is_last_pt and odt_i >= recent_90 and (i_pt % 5 != 0):
                    continue
                last_ym = ym
            if freq == "D":
                # Daily market prices (FX, equities, sovereign yields) are real-time: market close IS the release date.
                rel_d = odt_i
            elif (
                vdt_i is not None
                and vdt_i.year >= 2000
                and vdt_i <= odt_i + timedelta(days=max(int(lag_days or 0) * 3, 120))
            ):
                # Only trust stored vintage_date when it reflects actual publication timing, not a late ingestion backfill.
                rel_d = vdt_i
            else:
                rel_d = min(odt_i + timedelta(days=int(lag_days or 0)), today_dt)
            ct_points.append([odt_i.isoformat(), rel_d.isoformat(), round(float(disp_v), 3)])

        if ct_points:
            v_revs = vintages_by_cid.get(cid, [])
            rev_delta = None
            if v_revs:
                last_rv = v_revs[-1]["vintages"]
                if len(last_rv) >= 2:
                    rev_delta = round(float(last_rv[-1]["value"]) - float(last_rv[0]["value"]), 4)
            change_tracker_series.append(
                {
                    "canonicalId": cid,
                    "countryIso": c_iso,
                    "countryName": c_info.get("name", c_iso),
                    "region": c_info.get("region", "Other"),
                    "tier": c_tier,
                    "indicatorCode": ind_code,
                    "shortName": ind_info.get("shortName", ind_code),
                    "category": cat,
                    "categoryLabel": THEME_LABELS.get(cat, cat),
                    "dataKind": ind_info.get("dataKind", "published"),
                    "frequency": freq,
                    "displayUnit": unit_label,
                    "higherIsExpansionary": ind_info.get("higherIsExpansionary"),
                    "latestPeriod": summary.latest_period_label,
                    "latestObsDate": summary.latest_obs_date.isoformat(),
                    "latestReleaseDate": ct_points[-1][1],
                    "revisionDelta": rev_delta,
                    "points": ct_points,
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
    heatmap_payload: dict[str, Any] = {"builtAt": built_at, "cells": heatmap_cells}
    if trade_pulse_scalars is not None:
        heatmap_payload["tradePulse"] = trade_pulse_scalars
    if gar_pulse is not None:
        heatmap_payload["garPulse"] = gar_pulse
    bytes_written += _write_json(
        target_dir / "overview" / "heatmap_latest.json",
        heatmap_payload,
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

    # Build quarterly actual history lookup for sovereign yield curve points (mean aggregation matching panel.py)
    yc_q_buckets: dict[str, dict[str, list[tuple[str, float]]]] = {}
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
                yc_q_buckets.setdefault(f"{c_iso}.{ind_c}", {}).setdefault(qlbl, []).append(
                    (d_str, float(val))
                )
        if y10 is not None and y02 is not None:
            yc_q_buckets.setdefault(f"{c_iso}.SLOPE_2S10S", {}).setdefault(qlbl, []).append(
                (d_str, round((float(y10) - float(y02)) * 100.0, 1))
            )

    yc_q_hist: dict[str, dict[str, tuple[str, float]]] = {}
    for cid_y, qmap in yc_q_buckets.items():
        yc_q_hist[cid_y] = {
            ql: (pts[-1][0], float(np.mean([v for _, v in pts])))
            for ql, pts in qmap.items()
        }

    # Attach compact last-20-quarter actual history per forecasted canonical_id (matching panel.py mean/last rules)
    fcst_cids = sorted({f["canonicalId"] for f in forecasts_payload})
    actual_history: dict[str, dict[str, list[Any]]] = {}
    for cid in fcst_cids:
        iso, ind_code = cid.split(".", 1)
        if ind_code == "GDP_REAL_QOQ_SAAR":
            gdp_src = next(
                (s for s in economy_series.get(iso, []) if s["indicatorCode"] == "GDP_REAL"),
                None,
            )
            if gdp_src and gdp_src["frequency"] == "Q" and not is_native_yoy(
                gdp_src["units"], gdp_src["transform"]
            ):
                q_pts: list[tuple[str, str, float]] = []
                for d, lv in zip(gdp_src["dates"], gdp_src["levels"]):
                    if lv is None or float(lv) <= 0:
                        continue
                    yr, mo = int(d[:4]), int(d[5:7])
                    q_pts.append((f"{yr}-Q{(mo - 1) // 3 + 1}", d, float(lv)))
                # Keep latest observation per quarter and compute exact QoQ SAAR %
                dedup_q: dict[str, tuple[str, float]] = {}
                for ql, d, lv in q_pts:
                    dedup_q[ql] = (d, lv)
                ordered_q = sorted(dedup_q.items())
                saar_hist: list[tuple[str, str, float]] = []
                for idx_q in range(1, len(ordered_q)):
                    ql_prev, (_, lv_prev) = ordered_q[idx_q - 1]
                    ql_curr, (d_curr, lv_curr) = ordered_q[idx_q]
                    yp, qp = int(ql_prev[:4]), int(ql_prev[-1])
                    yc, qc = int(ql_curr[:4]), int(ql_curr[-1])
                    if (yc * 4 + qc) - (yp * 4 + qp) == 1 and lv_prev > 0 and lv_curr > 0:
                        saar_v = ((lv_curr / lv_prev) ** 4 - 1.0) * 100.0
                        saar_hist.append((ql_curr, d_curr, round(saar_v, 3)))
                tail_s = saar_hist[-20:]
                if tail_s:
                    actual_history[cid] = {
                        "periods": [x[0] for x in tail_s],
                        "dates": [x[1] for x in tail_s],
                        "values": [x[2] for x in tail_s],
                    }
            continue

        matching_s = next(
            (s for s in economy_series.get(iso, []) if s["indicatorCode"] == ind_code),
            None,
        )
        if matching_s:
            use_mean = ind_code not in {"GDP_REAL", "POLICY_RATE"}
            require_3_months = (
                matching_s.get("frequency") == "M"
                and ind_code in {"CPI_HEADLINE", "CPI_CORE", "UNEMPLOYMENT_RATE"}
            )
            is_yoy_src = is_native_yoy(matching_s.get("units"), matching_s.get("transform"))
            vals_src = (
                matching_s["levels"]
                if is_yoy_src
                else (
                    matching_s["yoyValues"]
                    if ind_code in {"GDP_REAL", "CPI_HEADLINE", "CPI_CORE"}
                    else matching_s["displayValues"]
                )
            )
            by_q_lists: dict[str, list[tuple[str, float]]] = {}
            by_q_obs_months: dict[str, set[str]] = {}
            for d, lv_raw, v in zip(matching_s["dates"], matching_s["levels"], vals_src):
                yr = int(d[:4])
                mo = int(d[5:7])
                q = (mo - 1) // 3 + 1
                ql_m = f"{yr}-Q{q}"
                if lv_raw is not None:
                    by_q_obs_months.setdefault(ql_m, set()).add(d[:7])
                if v is None:
                    continue
                by_q_lists.setdefault(ql_m, []).append((d, float(v)))
            latest_raw_q = max(by_q_obs_months.keys()) if by_q_obs_months else ""
            by_q: dict[str, tuple[str, float]] = {
                ql: (
                    pts[-1][0],
                    float(np.mean([x for _, x in pts])) if use_mean else float(pts[-1][1]),
                )
                for ql, pts in by_q_lists.items()
                if (not require_3_months)
                or len(by_q_obs_months.get(ql, ())) >= 3
                or (ql < latest_raw_q and len(by_q_obs_months.get(ql, ())) >= 2)
            }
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

    # Enforce strict disjointness between published complete actuals and live forecasts.
    # Protects fan charts & tables both when ingestion runs before forecasts and when
    # target-aware deletion preserves pre-release rows for release-surprise scoring.
    last_actual_period_by_cid = {
        cid: hist["periods"][-1]
        for cid, hist in actual_history.items()
        if hist.get("periods")
    }
    forecasts_payload = [
        f
        for f in forecasts_payload
        if f["canonicalId"] not in last_actual_period_by_cid
        or f["targetPeriod"] > last_actual_period_by_cid[f["canonicalId"]]
    ]

    # Build IMF WEO-Style Regional Real GDP Reporting Table (Calendar Years + Next 4 Quarters across all 49 economies)
    # Anchor table calendar on injected `as_of` if provided, else the synchronized live forecast origin
    # so a compile before the Jan 1 forecast run never shifts headers out of sync with live forecasts.
    if as_of is not None:
        ref_cal_dt = as_of
    elif forecasts_payload:
        max_orig_str = max(f["originDate"] for f in forecasts_payload if f.get("originDate"))
        ref_cal_dt = date.fromisoformat(max_orig_str)
    else:
        ref_cal_dt = today_dt

    cur_yr = ref_cal_dt.year
    prior_yr = cur_yr - 1
    next_yr = cur_yr + 1
    cur_q = (ref_cal_dt.month - 1) // 3 + 1
    origin_period_label = f"{cur_yr}-Q{cur_q}"
    # Reporting quarters: Q-1 (last completed/backcast quarter), Q0 (current quarter), + next 4 quarters
    weo_q_labels: list[str] = []
    start_q_idx = cur_yr * 4 + (cur_q - 1) - 1  # Q-1
    for offset in range(6):
        q_tot = start_q_idx + offset
        yr_q, rem_q = divmod(q_tot, 4)
        weo_q_labels.append(f"{yr_q}-Q{rem_q + 1}")

    ens_gdp_by_iso_period: dict[tuple[str, str], tuple[float, str]] = {}
    ens_gdp_saar_by_iso_period: dict[tuple[str, str], tuple[float, str]] = {}
    for pref_mid in ("BVAR_GLP_SV_GLOBAL", "ENSEMBLE_STACKED"):
        for f in forecasts_payload:
            if f["modelId"] == pref_mid:
                bkt = str(f.get("horizonBucket") or "")
                cell_status = (
                    "backcast"
                    if bkt == "BACKCAST"
                    else ("nowcast" if bkt == "NOWCAST" else "forecast")
                )
                if f["indicatorCode"] == "GDP_REAL":
                    ens_gdp_by_iso_period[(f["countryIso"], f["targetPeriod"])] = (
                        float(f["pointForecast"]),
                        cell_status,
                    )
                elif f["indicatorCode"] == "GDP_REAL_QOQ_SAAR":
                    ens_gdp_saar_by_iso_period[(f["countryIso"], f["targetPeriod"])] = (
                        float(f["pointForecast"]),
                        cell_status,
                    )

    weo_gdp_rows: list[dict[str, Any]] = []
    for c_meta in countries_list:
        iso = c_meta["iso3"]
        gdp_s = next((s for s in economy_series.get(iso, []) if s["indicatorCode"] == "GDP_REAL"), None)
        if gdp_s is None:
            continue

        # Map quarterly levels and YoY values (handle pre-computed YoY% series like China OECD GY / Taiwan DGBAS)
        is_precomputed_yoy = is_native_yoy(gdp_s["units"], gdp_s["transform"])
        q_lvl: dict[str, float] = {}
        q_yoy: dict[str, float] = {}
        a_lvl: dict[int, float] = {}
        a_yoy: dict[int, float] = {}
        for d, per, lv, yv in zip(gdp_s["dates"], gdp_s["periods"], gdp_s["levels"], gdp_s["yoyValues"]):
            yr = int(d[:4])
            if gdp_s["frequency"] == "Q":
                mo = int(d[5:7])
                ql = f"{yr}-Q{(mo - 1) // 3 + 1}"
                if is_precomputed_yoy:
                    if lv is not None:
                        q_yoy[ql] = float(lv)
                else:
                    if lv is not None:
                        q_lvl[ql] = float(lv)
                    if yv is not None:
                        q_yoy[ql] = float(yv)
            else:
                if is_precomputed_yoy:
                    if lv is not None:
                        a_yoy[yr] = float(lv)
                else:
                    if lv is not None:
                        a_lvl[yr] = float(lv)
                    if yv is not None:
                        a_yoy[yr] = float(yv)

        # Chain unpublished backcast/nowcast/forecast levels sequentially into a working dict
        # so prior_yr (when Q4 is a backcast), cur_yr, and next_yr compound consistently.
        work_lvl: dict[str, float] = dict(q_lvl)
        fcst_lvl_qs: set[str] = set()
        if gdp_s["frequency"] == "Q" and not is_precomputed_yoy:
            for yr_i in (prior_yr, cur_yr, next_yr):
                for q_i in (1, 2, 3, 4):
                    ql_i = f"{yr_i}-Q{q_i}"
                    if ql_i in work_lvl:
                        continue
                    prev_tot = yr_i * 4 + (q_i - 1) - 1
                    py_i, pq_rem = divmod(prev_tot, 4)
                    prev_ql = f"{py_i}-Q{pq_rem + 1}"
                    yoy_prev_ql = f"{yr_i - 1}-Q{q_i}"
                    if (iso, ql_i) in ens_gdp_by_iso_period and yoy_prev_ql in work_lvl:
                        yoy_v = ens_gdp_by_iso_period[(iso, ql_i)][0]
                        work_lvl[ql_i] = work_lvl[yoy_prev_ql] * (1.0 + yoy_v / 100.0)
                        fcst_lvl_qs.add(ql_i)
                    elif (iso, ql_i) in ens_gdp_saar_by_iso_period and prev_ql in work_lvl:
                        saar_v = ens_gdp_saar_by_iso_period[(iso, ql_i)][0]
                        work_lvl[ql_i] = work_lvl[prev_ql] * (max(1.0 + saar_v / 100.0, 0.25) ** 0.25)
                        fcst_lvl_qs.add(ql_i)

        def _annual_avg_yoy(target_yr: int) -> tuple[float | None, bool]:
            """Compute annual-average Real GDP growth % using actual + chained forecast levels."""
            if gdp_s["frequency"] == "A":
                v = a_yoy.get(target_yr)
                return (round(v, 2), False) if v is not None else (None, False)
            prev_qs = [work_lvl.get(f"{target_yr - 1}-Q{q}") for q in (1, 2, 3, 4)]
            curr_q_keys = [f"{target_yr}-Q{q}" for q in (1, 2, 3, 4)]
            curr_qs = [work_lvl.get(ql) for ql in curr_q_keys]
            if all(x is not None for x in curr_qs) and all(x is not None for x in prev_qs):
                prev_sum = sum(float(x) for x in prev_qs if x is not None)
                curr_sum = sum(float(x) for x in curr_qs if x is not None)
                if prev_sum > 0:
                    used_fcst = any(
                        (ql in fcst_lvl_qs) for ql in curr_q_keys
                    ) or any(
                        (f"{target_yr - 1}-Q{q}" in fcst_lvl_qs) for q in (1, 2, 3, 4)
                    )
                    return round((curr_sum / prev_sum - 1.0) * 100.0, 2), used_fcst
            # Fallback (native-YoY economies like CHN/TWN or incomplete levels): average of 4 quarterly YoYs
            yoy_vals: list[float] = []
            used_fcst = False
            for q in (1, 2, 3, 4):
                ql = f"{target_yr}-Q{q}"
                if ql in q_yoy:
                    yoy_vals.append(q_yoy[ql])
                elif (iso, ql) in ens_gdp_by_iso_period:
                    yoy_vals.append(ens_gdp_by_iso_period[(iso, ql)][0])
                    used_fcst = True
            if len(yoy_vals) >= 2:
                return round(float(np.mean(yoy_vals)), 2), (used_fcst or len(yoy_vals) < 4)
            return None, False

        prior_val, prior_is_est = _annual_avg_yoy(prior_yr)
        curr_val, curr_is_est = _annual_avg_yoy(cur_yr)
        next_val, _ = _annual_avg_yoy(next_yr)

        # Compute exact quarterly QoQ SAAR actuals from consecutive quarterly SA levels
        q_saar: dict[str, float] = {}
        if gdp_s["frequency"] == "Q" and not is_precomputed_yoy and len(q_lvl) >= 2:
            ord_lvls = sorted(q_lvl.items())
            for i_q in range(1, len(ord_lvls)):
                ql_prev, lv_prev = ord_lvls[i_q - 1]
                ql_curr, lv_curr = ord_lvls[i_q]
                # Ensure strictly consecutive calendar quarters
                yp, qp = int(ql_prev[:4]), int(ql_prev[-1])
                yc, qc = int(ql_curr[:4]), int(ql_curr[-1])
                if (yc * 4 + qc) - (yp * 4 + qp) == 1 and lv_prev > 0 and lv_curr > 0:
                    q_saar[ql_curr] = ((lv_curr / lv_prev) ** 4 - 1.0) * 100.0

        q_cells: list[dict[str, Any]] = []
        q_saar_cells: list[dict[str, Any]] = []
        for ql in weo_q_labels:
            if ql in q_yoy:
                q_cells.append(
                    {"period": ql, "value": round(q_yoy[ql], 2), "isForecast": False, "status": "actual"}
                )
            elif (iso, ql) in ens_gdp_by_iso_period:
                v_f, st_f = ens_gdp_by_iso_period[(iso, ql)]
                q_cells.append(
                    {
                        "period": ql,
                        "value": round(v_f, 2),
                        "isForecast": True,
                        "status": st_f,
                    }
                )
            else:
                q_cells.append({"period": ql, "value": None, "isForecast": False, "status": "missing"})

            if ql in q_saar:
                q_saar_cells.append(
                    {"period": ql, "value": round(q_saar[ql], 2), "isForecast": False, "status": "actual"}
                )
            elif (iso, ql) in ens_gdp_saar_by_iso_period:
                vs_f, sts_f = ens_gdp_saar_by_iso_period[(iso, ql)]
                q_saar_cells.append(
                    {
                        "period": ql,
                        "value": round(vs_f, 2),
                        "isForecast": True,
                        "status": sts_f,
                    }
                )
            else:
                q_saar_cells.append({"period": ql, "value": None, "isForecast": False, "status": "missing"})

        weo_gdp_rows.append(
            {
                "countryIso": iso,
                "countryName": c_meta["name"],
                "region": c_meta["region"],
                "tier": c_meta["tier"],
                "isG10": c_meta["isG10"],
                "frequency": gdp_s["frequency"],
                "provider": gdp_s["provider"],
                "latestPeriod": gdp_s["latestPeriod"],
                "priorYearLabel": f"{prior_yr}E" if prior_is_est else str(prior_yr),
                "priorYearAvg": prior_val,
                "priorYearIsEst": prior_is_est,
                "currentYearLabel": f"{cur_yr}E" if curr_is_est else str(cur_yr),
                "currentYearEst": curr_val,
                "currentYearIsEst": curr_is_est,
                "nextYearLabel": f"{next_yr}F",
                "nextYearFcst": next_val,
                "quarters": q_cells,
                "quartersSaar": q_saar_cells,
            }
        )

    bytes_written += _write_json(
        target_dir / "forecasts" / "matrix_latest.json",
        {
            "builtAt": built_at,
            "originPeriod": origin_period_label,
            "forecasts": forecasts_payload,
            "backtestMetrics": backtest_payload,
            "actualHistory": actual_history,
            "weoGdpTable": {
                "originPeriod": origin_period_label,
                "priorYear": prior_yr,
                "currentYear": cur_yr,
                "nextYear": next_yr,
                "quarterHeaders": weo_q_labels,
                "rows": weo_gdp_rows,
            },
        },
    )
    files_written += 1

    # 5b. Write Since-Date Theme Change Tracker shard (`overview/change_tracker.json`)
    bytes_written += _write_json(
        target_dir / "overview" / "change_tracker.json",
        {
            "builtAt": built_at,
            "asOfDate": today_dt.isoformat(),
            "series": change_tracker_series,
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

    # 7a. Write FX Fair Value shard (`markets/fx_valuation.json`)
    _, fx_bytes = compile_fx_valuation_shard(cfg, out_dir=target_dir)
    bytes_written += fx_bytes
    files_written += 1

    # 7b. Write Weekly Tracking Reports index shard (`reports/weekly_index.json`)
    _, rep_bytes, _ = compile_weekly_reports_index_shard(
        cfg,
        out_dir=target_dir,
        built_at=built_at,
    )
    bytes_written += rep_bytes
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
