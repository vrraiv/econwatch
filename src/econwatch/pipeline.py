"""Transactional Bronze -> Hygiene -> Silver DuckDB -> Gold Parquet ingestion pipeline."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, date, datetime

import duckdb
import polars as pl

from econwatch.config import CompiledRegistryRow, Settings, get_settings
from econwatch.connectors import get_connector
from econwatch.connectors.base import RawObservation, write_bronze_snapshot
from econwatch.connectors.cb_policy_rates import has_required_cb_credentials
from econwatch.db.connection import connect_warehouse, export_gold_parquet
from econwatch.quality.adjustments import compute_stl_adjusted_map
from econwatch.quality.checks import (
    EvaluatedObservation,
    QualityFlagRecord,
    evaluate_series_hygiene,
    run_staleness_audit,
)
from econwatch.quality.derived import compute_derived_observations
from econwatch.quality.transforms import refresh_release_events
from econwatch.registry import sync_registry_to_duckdb


@dataclass
class ProviderRunSummary:
    run_id: str
    provider: str
    status: str
    series_attempted: int
    series_succeeded: int
    series_failed: int
    rows_upserted: int
    flags_raised: int
    http_requests_count: int
    duration_ms: int
    failed_uids: dict[str, str] = field(default_factory=dict)


def _load_stored_latest_history(
    conn: duckdb.DuckDBPyConnection,
    series_uids: list[str],
) -> tuple[dict[str, dict[date, float]], dict[str, dict[date, float]]]:
    if not series_uids:
        return {}, {}
    uid_df = pl.DataFrame({"series_uid": series_uids})
    cur = conn.cursor()
    cur.register("_tmp_uids", uid_df)
    try:
        rows = cur.execute(
            """
            SELECT o.series_uid, o.obs_date, o.value_canonical, o.value_raw
            FROM observations o
            JOIN _tmp_uids u ON o.series_uid = u.series_uid
            WHERE o.is_latest_vintage = TRUE
              AND o.quality_status != 'QUARANTINED'
            ORDER BY o.series_uid, o.obs_date
            """
        ).fetchall()
    finally:
        cur.unregister("_tmp_uids")
        cur.close()

    can_out: dict[str, dict[date, float]] = {}
    raw_out: dict[str, dict[date, float]] = {}
    for uid, obs_dt, val_c, val_r in rows:
        can_out.setdefault(uid, {})[obs_dt] = float(val_c)
        raw_out.setdefault(uid, {})[obs_dt] = float(val_r)
    return can_out, raw_out


def ingest_raw_observations(
    conn: duckdb.DuckDBPyConnection,
    row_map: dict[str, CompiledRegistryRow],
    observations: list[RawObservation],
    *,
    run_id: str,
    ingestion_date: date | None = None,
    allow_rebase: bool = False,
) -> tuple[int, list[QualityFlagRecord]]:
    """Evaluate hygiene and bulk-upsert observations + quality flags into DuckDB."""
    ing_dt = ingestion_date or date.today()
    by_uid: dict[str, list[RawObservation]] = {}
    for obs in observations:
        if obs.series_uid in row_map:
            by_uid.setdefault(obs.series_uid, []).append(obs)

    stored_histories, stored_raw_histories = _load_stored_latest_history(conn, list(by_uid.keys()))

    all_eval: list[EvaluatedObservation] = []
    all_flags: list[QualityFlagRecord] = []

    for uid, inc_list in by_uid.items():
        row = row_map[uid]
        stored = stored_histories.get(uid, {})
        if row.needs_pipeline_sa:
            # Combine full stored raw NSA history + incoming NSA batch on a complete calendar grid,
            # keeping unadjusted NSA in value_raw while writing STL-adjusted values to value_canonical.
            # On incremental runs (when stored history already exists), only emit newly added or raw-revised
            # dates so two-sided STL never silently creates full-history synthetic vintages every run!
            prev_raw_map = stored_raw_histories.get(uid, {})
            combined_raw = dict(prev_raw_map)
            for o in sorted(inc_list, key=lambda x: (x.obs_date, x.vintage_date or date(1900, 1, 1))):
                combined_raw[o.obs_date] = float(o.value_raw)
            sa_map = compute_stl_adjusted_map(combined_raw, frequency=row.frequency)
            inc_to_emit = [
                o
                for o in inc_list
                if (
                    o.obs_date not in prev_raw_map
                    or abs(prev_raw_map[o.obs_date] - float(o.value_raw)) > 1e-8
                )
            ]
            sa_inc = [
                RawObservation(
                    series_uid=o.series_uid,
                    canonical_id=o.canonical_id,
                    obs_date=o.obs_date,
                    period_label=o.period_label,
                    value_raw=round(sa_map.get(o.obs_date, o.value_raw), 6),
                    vintage_date=o.vintage_date,
                    official_release_date=o.official_release_date,
                    is_provisional=o.is_provisional,
                )
                for o in inc_to_emit
            ]
            raw_lookup = {(o.obs_date, o.vintage_date): float(o.value_raw) for o in inc_to_emit}
            evaluated, flags = evaluate_series_hygiene(
                row,
                sa_inc,
                stored,
                run_id=run_id,
                ingestion_date=ing_dt,
                allow_rebase=allow_rebase,
            )
            # Restore original NSA value_raw while preserving STL-adjusted value_canonical
            for ev in evaluated:
                orig_nsa = raw_lookup.get((ev.raw.obs_date, ev.raw.vintage_date))
                if orig_nsa is not None:
                    ev.raw.value_raw = orig_nsa
        else:
            evaluated, flags = evaluate_series_hygiene(
                row,
                inc_list,
                stored,
                run_id=run_id,
                ingestion_date=ing_dt,
                allow_rebase=allow_rebase,
            )
        all_eval.extend(evaluated)
        all_flags.extend(flags)

    cur = conn.cursor()
    cur.execute("BEGIN TRANSACTION;")
    try:
        if all_eval:
            obs_df = pl.DataFrame(
                {
                    "series_uid": [e.raw.series_uid for e in all_eval],
                    "canonical_id": [e.raw.canonical_id for e in all_eval],
                    "obs_date": [e.raw.obs_date for e in all_eval],
                    "period_label": [e.raw.period_label for e in all_eval],
                    "vintage_date": [e.vintage_date for e in all_eval],
                    "value_raw": [e.raw.value_raw for e in all_eval],
                    "value_canonical": [e.value_canonical for e in all_eval],
                    "is_latest_vintage": [True for _ in all_eval],
                    "is_provisional": [e.raw.is_provisional for e in all_eval],
                    "quality_status": [e.quality_status for e in all_eval],
                    "run_id": [run_id for _ in all_eval],
                }
            ).unique(subset=["series_uid", "obs_date", "vintage_date"], keep="last")

            cur.register("_incoming_obs_df", obs_df)
            try:
                cur.execute(
                    """
                    INSERT OR REPLACE INTO observations (
                        series_uid, canonical_id, obs_date, period_label, vintage_date,
                        value_raw, value_canonical, is_latest_vintage, is_provisional,
                        quality_status, run_id, ingested_at
                    )
                    SELECT
                        series_uid, canonical_id, obs_date, period_label, vintage_date,
                        value_raw, value_canonical, is_latest_vintage, is_provisional,
                        quality_status, run_id, CURRENT_TIMESTAMP
                    FROM _incoming_obs_df
                    """
                )

                # Recompute `is_latest_vintage` preferring non-quarantined vintages when present
                cur.execute(
                    """
                    UPDATE observations AS o
                    SET is_latest_vintage = (o.vintage_date = best.chosen_vintage)
                    FROM (
                        SELECT
                            series_uid,
                            obs_date,
                            COALESCE(
                                MAX(vintage_date) FILTER (WHERE quality_status != 'QUARANTINED'),
                                MAX(vintage_date)
                            ) AS chosen_vintage
                        FROM observations
                        WHERE series_uid IN (SELECT DISTINCT series_uid FROM _incoming_obs_df)
                        GROUP BY series_uid, obs_date
                    ) AS best
                    WHERE o.series_uid = best.series_uid
                      AND o.obs_date = best.obs_date
                    """
                )
            finally:
                cur.unregister("_incoming_obs_df")

        # Replace prior open ingestion-time flags for re-ingested series so flags never duplicate
        # across runs and automatically clear once a series recovers or is rebased cleanly.
        if by_uid:
            cur.executemany(
                """
                DELETE FROM data_quality_flags
                WHERE series_uid = ?
                  AND resolution_status = 'OPEN'
                  AND check_type IN ('UNIT_OR_BASE_SHIFT', 'MAD_ZSCORE_SPIKE', 'SINGLE_TICK_UNIT_JUMP')
                """,
                [[uid] for uid in by_uid.keys()],
            )

        if all_flags:
            cur.executemany(
                """
                INSERT INTO data_quality_flags (
                    flag_id, run_id, series_uid, canonical_id, obs_date, check_type,
                    severity, observed_value, reference_value, metric_score,
                    threshold_value, resolution_status, details
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    [
                        f.flag_id,
                        f.run_id,
                        f.series_uid,
                        f.canonical_id,
                        f.obs_date,
                        f.check_type,
                        f.severity,
                        f.observed_value,
                        f.reference_value,
                        f.metric_score,
                        f.threshold_value,
                        f.resolution_status,
                        f.details,
                    ]
                    for f in all_flags
                ],
            )
        cur.execute("COMMIT;")
    except Exception:
        cur.execute("ROLLBACK;")
        raise
    finally:
        cur.close()

    return len(all_eval), all_flags


def _derived_depends_on(row: CompiledRegistryRow, touched_canonical_ids: set[str]) -> bool:
    """Return True if a DERIVED row's LHS or RHS canonical input was refreshed in this run."""
    meta = row.metadata_json or {}
    lhs = meta.get("lhs_indicator")
    rhs = meta.get("rhs_indicator")
    c_iso = row.country_iso
    return (
        (bool(lhs) and f"{c_iso}.{lhs}" in touched_canonical_ids)
        or (bool(rhs) and f"{c_iso}.{rhs}" in touched_canonical_ids)
    )


def _filter_computable_derived_rows(
    conn: duckdb.DuckDBPyConnection,
    derived_rows: list[CompiledRegistryRow],
) -> list[CompiledRegistryRow]:
    """Filter implicit DERIVED rows to pairs with active, unit-compatible upstream series."""
    if not derived_rows:
        return []
    needed_cids: set[str] = set()
    for r in derived_rows:
        meta = r.metadata_json or {}
        if meta.get("lhs_indicator"):
            needed_cids.add(f"{r.country_iso}.{meta['lhs_indicator']}")
        if meta.get("rhs_indicator"):
            needed_cids.add(f"{r.country_iso}.{meta['rhs_indicator']}")
    if not needed_cids:
        return []

    placeholders = ", ".join("?" for _ in needed_cids)
    active_meta = {
        row[0]: (row[1], row[2], row[3], row[4], int(row[5]))
        for row in conn.execute(
            f"""
            SELECT r.canonical_id, r.provider, r.frequency, r.units, r.currency, s.obs_count
            FROM v_selected_series s
            JOIN series_registry r ON s.series_uid = r.series_uid
            WHERE r.canonical_id IN ({placeholders})
            """,
            list(needed_cids),
        ).fetchall()
    }

    eligible: list[CompiledRegistryRow] = []
    for r in derived_rows:
        meta = r.metadata_json or {}
        formula = str(meta.get("formula", "")).lower()
        lhs_cid = f"{r.country_iso}.{meta.get('lhs_indicator')}"
        rhs_cid = f"{r.country_iso}.{meta.get('rhs_indicator')}"
        if lhs_cid not in active_meta or rhs_cid not in active_meta:
            continue
        lp, lf, lu, lc, lcnt = active_meta[lhs_cid]
        rp, rf, ru, rc, rcnt = active_meta[rhs_cid]
        if lcnt <= 0 or rcnt <= 0:
            continue
        if formula in {"subtract", "add"} and (lp != rp or lf != rf or lu != ru or lc != rc):
            continue
        eligible.append(r)
    return eligible


def run_ingestion_pipeline(
    settings: Settings | None = None,
    *,
    tier: str | None = "G10",
    country_iso: str | None = None,
    provider_filter: str | None = None,
    indicator_filter: str | None = None,
    start_date: date | None = None,
    trigger_type: str = "CLI_MANUAL",
    allow_rebase: bool = False,
) -> list[ProviderRunSummary]:
    """Execute full Registry Sync -> Provider Pull -> Bronze -> Hygiene -> Silver -> Gold pipeline."""
    cfg = settings or get_settings()
    bundle = sync_registry_to_duckdb(cfg)

    selected_rows: list[CompiledRegistryRow] = []
    for r in bundle.rows:
        if not r.is_active or r.publication_status == "NOT_PUBLISHED_IN_ECONOMY":
            continue
        if not has_required_cb_credentials(r, cfg):
            continue
        if tier and r.country_tier.upper() != tier.upper():
            continue
        if country_iso and r.country_iso.upper() != country_iso.upper():
            continue
        if provider_filter and r.provider.upper() != provider_filter.upper():
            continue
        if indicator_filter and r.indicator_code.upper() != indicator_filter.upper():
            continue
        selected_rows.append(r)

    by_provider: dict[str, list[CompiledRegistryRow]] = {}
    for r in selected_rows:
        by_provider.setdefault(r.provider, []).append(r)

    # Compute DERIVED series last, scoped strictly to touched upstream dependencies on provider runs
    explicit_derived_only = bool(provider_filter and provider_filter.upper() == "DERIVED")
    derived_rows: list[CompiledRegistryRow] = by_provider.pop("DERIVED", [])
    if not derived_rows and provider_filter is not None and not explicit_derived_only:
        touched_cids = {r.canonical_id for r in selected_rows if r.provider != "DERIVED"}
        if touched_cids:
            derived_rows = [
                r
                for r in bundle.rows
                if r.provider == "DERIVED"
                and r.is_active
                and (not tier or r.country_tier.upper() == tier.upper())
                and (not country_iso or r.country_iso.upper() == country_iso.upper())
                and (not indicator_filter or r.indicator_code.upper() == indicator_filter.upper())
                and _derived_depends_on(r, touched_cids)
            ]

    parent_run_id = str(uuid.uuid4())
    scope_desc = f"tier={tier},country={country_iso},provider={provider_filter},indicator={indicator_filter}"
    summaries: list[ProviderRunSummary] = []

    with connect_warehouse(cfg, read_only=False) as conn:
        for provider, prov_rows in by_provider.items():
            run_id = str(uuid.uuid4())
            started_dt = datetime.now(UTC)
            t0 = time.perf_counter()

            conn.execute(
                """
                INSERT INTO ingestion_runs (
                    run_id, parent_run_id, trigger_type, provider, scope_filter,
                    started_at, status, series_attempted
                ) VALUES (?, ?, ?, ?, ?, ?, 'RUNNING', ?)
                """,
                [run_id, parent_run_id, trigger_type, provider, scope_desc, started_dt, len(prov_rows)],
            )

            try:
                connector = get_connector(provider, cfg)
                if hasattr(connector, "set_sync_context"):
                    connector.set_sync_context(conn, force_refresh=allow_rebase)
                fetch_res = connector.fetch_batch(prov_rows, start_date=start_date)
                bronze_path = write_bronze_snapshot(cfg, provider, run_id, fetch_res.observations)

                row_map = {r.series_uid: r for r in prov_rows}
                upserted_count, flags = ingest_raw_observations(
                    conn,
                    row_map,
                    fetch_res.observations,
                    run_id=run_id,
                    allow_rebase=allow_rebase,
                )
                if hasattr(connector, "commit_sync_state"):
                    connector.commit_sync_state()

                dur_ms = int((time.perf_counter() - t0) * 1000)
                n_succ = len(fetch_res.succeeded_uids)
                n_fail = len(fetch_res.failed_uids)
                status = (
                    "SUCCESS"
                    if n_fail == 0 and n_succ > 0
                    else ("PARTIAL_SUCCESS" if n_succ > 0 else "FAILED")
                )

                conn.execute(
                    """
                    UPDATE ingestion_runs
                    SET finished_at = ?,
                        status = ?,
                        series_succeeded = ?,
                        series_failed = ?,
                        rows_inserted = ?,
                        flags_raised = ?,
                        http_requests_count = ?,
                        duration_ms = ?,
                        bronze_snapshot_path = ?,
                        diagnostics_json = ?
                    WHERE run_id = ?
                    """,
                    [
                        datetime.now(UTC),
                        status,
                        n_succ,
                        n_fail,
                        upserted_count,
                        len(flags),
                        fetch_res.http_requests_count,
                        dur_ms,
                        str(bronze_path) if bronze_path else None,
                        json.dumps({"failed_uids": fetch_res.failed_uids}),
                        run_id,
                    ],
                )

                summaries.append(
                    ProviderRunSummary(
                        run_id=run_id,
                        provider=provider,
                        status=status,
                        series_attempted=len(prov_rows),
                        series_succeeded=n_succ,
                        series_failed=n_fail,
                        rows_upserted=upserted_count,
                        flags_raised=len(flags),
                        http_requests_count=fetch_res.http_requests_count,
                        duration_ms=dur_ms,
                        failed_uids=fetch_res.failed_uids,
                    )
                )
            except Exception as exc:
                dur_ms = int((time.perf_counter() - t0) * 1000)
                conn.execute(
                    """
                    UPDATE ingestion_runs
                    SET finished_at = ?, status = 'FAILED', duration_ms = ?, error_summary = ?
                    WHERE run_id = ?
                    """,
                    [datetime.now(UTC), dur_ms, str(exc), run_id],
                )
                summaries.append(
                    ProviderRunSummary(
                        run_id=run_id,
                        provider=provider,
                        status="FAILED",
                        series_attempted=len(prov_rows),
                        series_succeeded=0,
                        series_failed=len(prov_rows),
                        rows_upserted=0,
                        flags_raised=0,
                        http_requests_count=0,
                        duration_ms=dur_ms,
                        failed_uids={"__provider__": str(exc)},
                    )
                )

        # Compute declarative DERIVED canonical series after upstream providers succeed
        if derived_rows and not explicit_derived_only:
            derived_rows = _filter_computable_derived_rows(conn, derived_rows)
        if derived_rows:
            d_run_id = str(uuid.uuid4())
            d_started = datetime.now(UTC)
            d_t0 = time.perf_counter()
            conn.execute(
                """
                INSERT INTO ingestion_runs (
                    run_id, parent_run_id, trigger_type, provider, scope_filter,
                    started_at, status, series_attempted
                ) VALUES (?, ?, ?, 'DERIVED', ?, ?, 'RUNNING', ?)
                """,
                [d_run_id, parent_run_id, trigger_type, scope_desc, d_started, len(derived_rows)],
            )
            d_obs, d_succ, d_fail = compute_derived_observations(conn, derived_rows)
            d_row_map = {r.series_uid: r for r in derived_rows}
            d_upserted, d_flags = ingest_raw_observations(
                conn,
                d_row_map,
                d_obs,
                run_id=d_run_id,
                # Derived identities are deterministic arithmetic over already-vetted Rank-1 series;
                # allow legitimate upstream provider/unit upgrades (e.g. WB annual -> OECD quarterly).
                allow_rebase=True,
            )
            d_dur_ms = int((time.perf_counter() - d_t0) * 1000)
            d_status = (
                "SUCCESS"
                if len(d_fail) == 0 and len(d_succ) > 0
                else ("PARTIAL_SUCCESS" if len(d_succ) > 0 else "FAILED")
            )
            conn.execute(
                """
                UPDATE ingestion_runs
                SET finished_at = ?, status = ?, series_succeeded = ?, series_failed = ?,
                    rows_inserted = ?, flags_raised = ?, http_requests_count = 0,
                    duration_ms = ?, diagnostics_json = ?
                WHERE run_id = ?
                """,
                [
                    datetime.now(UTC),
                    d_status,
                    len(d_succ),
                    len(d_fail),
                    d_upserted,
                    len(d_flags),
                    d_dur_ms,
                    json.dumps({"failed_uids": d_fail}),
                    d_run_id,
                ],
            )
            summaries.append(
                ProviderRunSummary(
                    run_id=d_run_id,
                    provider="DERIVED",
                    status=d_status,
                    series_attempted=len(derived_rows),
                    series_succeeded=len(d_succ),
                    series_failed=len(d_fail),
                    rows_upserted=d_upserted,
                    flags_raised=len(d_flags),
                    http_requests_count=0,
                    duration_ms=d_dur_ms,
                    failed_uids=d_fail,
                )
            )

        # Post-ingestion staleness audit and release_events refresh
        run_staleness_audit(conn, run_id=parent_run_id, tier_filter=tier)
        refresh_release_events(conn)

    export_gold_parquet(cfg)
    return summaries
