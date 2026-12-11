"""Write-safe, isolated ingestion pipeline for Global & Cross-Cutting Indicators."""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from typing import Any, Literal

import duckdb
import pandas as pd

from econwatch.config import Settings, get_settings
from econwatch.db.connection import connect_warehouse
from econwatch.global_pulse.config import GlobalSeriesSpec, load_global_series_specs
from econwatch.global_pulse.connectors import (
    ConnectorPayload,
    GlobalObs,
    fetch_cpb_wtm,
    fetch_ecb_ciss,
    fetch_fed_ebp,
    fetch_fed_fci_g,
    fetch_fred_global,
    fetch_nyfed_gscpi,
    fetch_ofr_fsi,
    fetch_wb_pink_sheet,
    fetch_yfinance_global,
)


def sync_global_series_registry(
    conn: duckdb.DuckDBPyConnection,
    specs: list[GlobalSeriesSpec],
) -> int:
    """Upsert `global_series` metadata table from `config/global_indicators.yaml`."""
    now = datetime.now(UTC)
    rows = [
        (
            s.series_key,
            s.domain,
            s.subgroup,
            s.region_or_iso,
            s.name,
            s.short_name,
            s.provider,
            s.frequency,
            s.cadence_group,
            s.units,
            s.display_multiplier,
            s.scale_kind,
            s.polarity,
            s.write_mode,
            s.staleness_days,
            s.is_component,
            s.parent_key,
            s.alias_provider,
            s.alias_series_id,
            s.source_url,
            None,
            s.availability_rule,
            s.gar_pub_lag_days,
            s.revises_history,
            now,
        )
        for s in specs
    ]
    conn.executemany(
        """
        INSERT INTO global_series (
            series_key, domain, subgroup, region_or_iso, name, short_name,
            provider, frequency, cadence_group, units, display_multiplier,
            scale_kind, polarity, write_mode, staleness_days, is_component,
            parent_key, alias_provider, alias_series_id, source_url,
            source_vintage, availability_rule, gar_pub_lag_days, revises_history,
            updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (series_key) DO UPDATE SET
            domain = EXCLUDED.domain,
            subgroup = EXCLUDED.subgroup,
            region_or_iso = EXCLUDED.region_or_iso,
            name = EXCLUDED.name,
            short_name = EXCLUDED.short_name,
            provider = EXCLUDED.provider,
            frequency = EXCLUDED.frequency,
            cadence_group = EXCLUDED.cadence_group,
            units = EXCLUDED.units,
            display_multiplier = EXCLUDED.display_multiplier,
            scale_kind = EXCLUDED.scale_kind,
            polarity = EXCLUDED.polarity,
            write_mode = EXCLUDED.write_mode,
            staleness_days = EXCLUDED.staleness_days,
            is_component = EXCLUDED.is_component,
            parent_key = EXCLUDED.parent_key,
            alias_provider = EXCLUDED.alias_provider,
            alias_series_id = EXCLUDED.alias_series_id,
            source_url = COALESCE(EXCLUDED.source_url, global_series.source_url),
            availability_rule = EXCLUDED.availability_rule,
            gar_pub_lag_days = EXCLUDED.gar_pub_lag_days,
            revises_history = EXCLUDED.revises_history,
            updated_at = EXCLUDED.updated_at
        """,
        rows,
    )
    return len(rows)


def write_global_observations(
    conn: duckdb.DuckDBPyConnection,
    observations: list[GlobalObs],
    specs_by_key: dict[str, GlobalSeriesSpec],
    *,
    source_vintage: str | None = None,
    source_url: str | None = None,
) -> tuple[int, list[str]]:
    """Persist observations honoring per-series write_mode (`full_replace`, `upsert`, `append_only`).

    Returns `(rows_written, warnings)`.
    """
    if not observations:
        return 0, []

    by_key: dict[str, dict[Any, GlobalObs]] = defaultdict(dict)
    for obs in observations:
        by_key[obs.series_key][obs.obs_date] = obs

    now = datetime.now(UTC)
    total_written = 0
    warnings: list[str] = []
    cur = conn.cursor()

    try:
        for key, date_map in by_key.items():
            spec = specs_by_key.get(key)
            if spec is None:
                continue
            sorted_obs = [date_map[d] for d in sorted(date_map.keys())]
            if not sorted_obs:
                continue

            mode = spec.write_mode
            if mode == "full_replace":
                prev_row = cur.execute(
                    "SELECT COUNT(*), MAX(obs_date) FROM global_observations WHERE series_key = ?",
                    [key],
                ).fetchall()[0]
                prev_count, prev_max = prev_row[0], prev_row[1]
                new_count = len(sorted_obs)
                new_max = sorted_obs[-1].obs_date
                if prev_count and prev_count > 0:
                    if new_count < int(prev_count * 0.90):
                        warnings.append(
                            f"Aborted full_replace for {key}: row count dropped {prev_count} -> {new_count}"
                        )
                        continue
                    if prev_max is not None and new_max < prev_max:
                        warnings.append(
                            f"Aborted full_replace for {key}: max date regressed {prev_max} -> {new_max}"
                        )
                        continue

            stage_df = pd.DataFrame(
                {
                    "series_key": [o.series_key for o in sorted_obs],
                    "obs_date": [o.obs_date for o in sorted_obs],
                    "period_label": [o.period_label for o in sorted_obs],
                    "value": [o.value for o in sorted_obs],
                    "ingested_at": [now] * len(sorted_obs),
                }
            )
            cur.register("_global_stage", stage_df)
            try:
                if mode == "full_replace":
                    cur.execute("BEGIN TRANSACTION")
                    try:
                        cur.execute("DELETE FROM global_observations WHERE series_key = ?", [key])
                        cur.execute(
                            """
                            INSERT INTO global_observations (series_key, obs_date, period_label, value, ingested_at)
                            SELECT series_key, obs_date, period_label, value, ingested_at FROM _global_stage
                            """
                        )
                        cur.execute("COMMIT")
                    except Exception:
                        cur.execute("ROLLBACK")
                        raise
                    total_written += len(sorted_obs)

                elif mode == "append_only":
                    cur.execute(
                        """
                        INSERT INTO global_observations (series_key, obs_date, period_label, value, ingested_at)
                        SELECT series_key, obs_date, period_label, value, ingested_at FROM _global_stage
                        ON CONFLICT (series_key, obs_date) DO NOTHING
                        """
                    )
                    total_written += len(sorted_obs)

                else:  # upsert
                    cur.execute(
                        """
                        INSERT INTO global_observations (series_key, obs_date, period_label, value, ingested_at)
                        SELECT series_key, obs_date, period_label, value, ingested_at FROM _global_stage
                        ON CONFLICT (series_key, obs_date) DO UPDATE SET
                            period_label = EXCLUDED.period_label,
                            value = EXCLUDED.value,
                            ingested_at = EXCLUDED.ingested_at
                        """
                    )
                    total_written += len(sorted_obs)
            finally:
                cur.unregister("_global_stage")

            if source_vintage or source_url:
                cur.execute(
                    """
                    UPDATE global_series
                    SET source_vintage = COALESCE(?, source_vintage),
                        source_url = COALESCE(?, source_url),
                        updated_at = ?
                    WHERE series_key = ?
                    """,
                    [source_vintage, source_url, now, key],
                )
    finally:
        cur.close()

    return total_written, warnings


def _record_status(
    conn: duckdb.DuckDBPyConnection,
    connector_id: str,
    *,
    status: str,
    rows_written: int,
    source_vintage: str | None = None,
    error_message: str | None = None,
) -> None:
    now = datetime.now(UTC)
    last_ok = now if status == "OK" else None
    conn.execute(
        """
        INSERT INTO global_ingest_status (
            connector_id, last_run_at, last_success_at, status,
            rows_written, source_vintage, error_message
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (connector_id) DO UPDATE SET
            last_run_at = EXCLUDED.last_run_at,
            last_success_at = COALESCE(EXCLUDED.last_success_at, global_ingest_status.last_success_at),
            status = EXCLUDED.status,
            rows_written = CASE WHEN EXCLUDED.status = 'OK' THEN EXCLUDED.rows_written ELSE global_ingest_status.rows_written END,
            source_vintage = COALESCE(EXCLUDED.source_vintage, global_ingest_status.source_vintage),
            error_message = EXCLUDED.error_message
        """,
        [connector_id, now, last_ok, status, rows_written, source_vintage, error_message],
    )


def run_global_pulse_ingestion(
    settings: Settings | None = None,
    *,
    group: Literal["all", "hf", "monthly"] = "all",
) -> dict[str, Any]:
    """Run isolated global connectors for the requested cadence group and persist to DuckDB."""
    cfg = settings or get_settings()
    all_specs = load_global_series_specs(cfg)
    specs_by_key = {s.series_key: s for s in all_specs}

    active_specs = [
        s for s in all_specs if not s.is_alias and (group == "all" or s.cadence_group == group)
    ]

    # Build isolated connector tasks for the selected group
    tasks: list[tuple[str, Any]] = []
    if group in {"all", "hf"}:
        tasks.extend(
            [
                ("OFR_FSI", lambda: fetch_ofr_fsi(active_specs)),
                ("ECB_CISS", lambda: fetch_ecb_ciss(active_specs)),
                (
                    "FRED_GLOBAL_HF",
                    lambda: fetch_fred_global(
                        [s for s in active_specs if s.provider == "FRED" and s.cadence_group == "hf"],
                        api_key=cfg.fred_api_key,
                    ),
                ),
                (
                    "YFINANCE_GLOBAL",
                    lambda: fetch_yfinance_global(
                        [s for s in active_specs if s.provider == "YFINANCE"],
                    ),
                ),
            ]
        )
    if group in {"all", "monthly"}:
        tasks.extend(
            [
                ("FED_FCIG", lambda: fetch_fed_fci_g(active_specs)),
                ("FED_EBP", lambda: fetch_fed_ebp(active_specs)),
                ("CPB_WTM", lambda: fetch_cpb_wtm(active_specs)),
                ("NYFED_GSCPI", lambda: fetch_nyfed_gscpi(active_specs)),
                ("WB_PINK_SHEET", lambda: fetch_wb_pink_sheet(active_specs)),
                (
                    "FRED_GLOBAL_MONTHLY",
                    lambda: fetch_fred_global(
                        [
                            s
                            for s in active_specs
                            if s.provider == "FRED" and s.cadence_group == "monthly"
                        ],
                        api_key=cfg.fred_api_key,
                    ),
                ),
            ]
        )

    results: dict[str, dict[str, Any]] = {}
    total_rows = 0

    with connect_warehouse(cfg, read_only=False) as conn:
        synced_count = sync_global_series_registry(conn, all_specs)

        for connector_id, fn in tasks:
            try:
                payload: ConnectorPayload = fn()
                written, warns = write_global_observations(
                    conn,
                    payload.observations,
                    specs_by_key,
                    source_vintage=payload.source_vintage,
                    source_url=payload.source_url,
                )
                status = "OK" if written > 0 and not warns else ("STALE" if warns else "FAILED")
                err_msg = "; ".join(warns) if warns else (None if written > 0 else "0 rows fetched")
                _record_status(
                    conn,
                    connector_id,
                    status=status,
                    rows_written=written,
                    source_vintage=payload.source_vintage,
                    error_message=err_msg,
                )
                total_rows += written
                results[connector_id] = {
                    "status": status,
                    "rows_written": written,
                    "source_vintage": payload.source_vintage,
                    "warnings": warns,
                }
            except Exception as exc:
                _record_status(
                    conn,
                    connector_id,
                    status="FAILED",
                    rows_written=0,
                    error_message=str(exc)[:500],
                )
                results[connector_id] = {
                    "status": "FAILED",
                    "rows_written": 0,
                    "error": str(exc)[:300],
                }

        conn.execute("CHECKPOINT;")

    return {
        "group": group,
        "registry_synced": synced_count,
        "total_rows_written": total_rows,
        "connectors": results,
    }
