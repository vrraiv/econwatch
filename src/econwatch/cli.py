"""Typer CLI entrypoint for EconWatch (`econwatch registry`, `ingest`, `quality`, `publish`)."""

from __future__ import annotations

import uuid
from datetime import date
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from econwatch.config import get_settings
from econwatch.db.connection import connect_warehouse, export_gold_parquet
from econwatch.forecasting.runner import run_forecast_pipeline
from econwatch.fx.valuation import compile_fx_valuation_shard
from econwatch.gar.runner import run_gar_pipeline
from econwatch.global_pulse.pipeline import run_global_pulse_ingestion
from econwatch.markets.curve_pipeline import run_yield_curve_ingestion
from econwatch.pipeline import run_ingestion_pipeline
from econwatch.publish.compiler import (
    compile_static_shards,
    compile_weekly_reports_index_shard,
)
from econwatch.publish.r2_sync import (
    pull_warehouse_from_r2,
    push_warehouse_to_r2,
    sync_shards_to_r2,
    upload_single_shard_to_r2,
)
from econwatch.quality.checks import run_staleness_audit
from econwatch.quality.transforms import refresh_release_events
from econwatch.quality.vintages import backfill_eurostat_alfred_vintages
from econwatch.registry import sync_registry_to_duckdb
from econwatch.reports.weekly import generate_weekly_report

app = typer.Typer(
    name="econwatch",
    help="EconWatch: Local-first Global Macro & Financial Forecasting Warehouse CLI.",
    no_args_is_help=True,
)
registry_app = typer.Typer(help="Compile, sync, and audit the Canonical Series Registry.")
quality_app = typer.Typer(help="Run automated staleness and anomaly hygiene checks.")
curves_app = typer.Typer(help="Ingest official G10 zero-coupon & benchmark sovereign yield curves.")
forecast_app = typer.Typer(help="Run multi-model quantitative macro & yield curve forecasts + backtests.")
gar_app = typer.Typer(help="Run High-Frequency Growth-at-Risk (GaR) & Early Warning System (EWS) models.")
fx_app = typer.Typer(help="Estimate FX Fair Value models (BEER, Balassa-Samuelson PPP, STFV, BIS REER).")
global_app = typer.Typer(help="Ingest global & cross-cutting macro indicators (Financial Conditions, Global Trade, Commodities).")
report_app = typer.Typer(help="Generate structured weekly macro tracking reports.")
warehouse_app = typer.Typer(help="Sync private DuckDB warehouse snapshots with Cloudflare R2.")

app.add_typer(registry_app, name="registry")
app.add_typer(quality_app, name="quality")
app.add_typer(curves_app, name="curves")
app.add_typer(forecast_app, name="forecast")
app.add_typer(gar_app, name="gar")
app.add_typer(fx_app, name="fx")
app.add_typer(global_app, name="global")
app.add_typer(report_app, name="report")
app.add_typer(warehouse_app, name="warehouse")

console = Console()


@registry_app.command("sync")
def registry_sync() -> None:
    """Compile YAML registry configs and sync into DuckDB `series_registry`."""
    cfg = get_settings()
    bundle = sync_registry_to_duckdb(cfg)
    g10_canon = {r.canonical_id for r in bundle.rows if r.country_tier == "G10"}
    console.print(
        f"[bold green]Registry synced[/bold green] -> {cfg.warehouse_path}\n"
        f"  Economies: [cyan]{len(bundle.countries)}[/cyan] | "
        f"Indicators: [cyan]{len(bundle.indicators)}[/cyan] | "
        f"Total Mappings: [cyan]{len(bundle.rows)}[/cyan] | "
        f"G10 Canonical Series: [cyan]{len(g10_canon)}[/cyan]"
    )


@registry_app.command("audit")
def registry_audit(
    tier: str | None = typer.Option("G10", "--tier", help="Filter by country tier (or ALL)"),
) -> None:
    """Print coverage matrix of ingested observations across countries and themes."""
    cfg = get_settings()
    tier_val = None if (tier and tier.upper() == "ALL") else tier

    with connect_warehouse(cfg, read_only=True) as conn:
        where_sql = "WHERE c.tier = ?" if tier_val else ""
        params = [tier_val] if tier_val else []
        rows = conn.execute(
            f"""
            SELECT
                c.country_iso,
                c.name,
                c.tier,
                COUNT(DISTINCT r.canonical_id) AS mapped_series,
                COUNT(DISTINCT CASE WHEN s.obs_count > 0 THEN s.canonical_id END) AS populated_series,
                COALESCE(SUM(s.obs_count), 0) AS total_obs,
                MAX(s.latest_obs_date) AS freshest_date
            FROM dim_countries c
            LEFT JOIN series_registry r ON c.country_iso = r.country_iso AND r.is_active = TRUE
            LEFT JOIN v_selected_series s ON r.series_uid = s.series_uid
            {where_sql}
            GROUP BY c.country_iso, c.name, c.tier
            ORDER BY c.tier, c.country_iso
            """,
            params,
        ).fetchall()

    table = Table(title=f"EconWatch Coverage Audit (Tier={tier or 'ALL'})")
    table.add_column("ISO", style="bold cyan")
    table.add_column("Economy")
    table.add_column("Tier")
    table.add_column("Mapped", justify="right")
    table.add_column("Populated", justify="right", style="green")
    table.add_column("Observations", justify="right")
    table.add_column("Freshest Date", justify="center")

    for iso, name, tr, mapped, pop, obs, f_dt in rows:
        table.add_row(
            iso,
            name,
            tr,
            str(mapped),
            str(pop),
            f"{int(obs):,}",
            f_dt.isoformat() if f_dt else "-",
        )
    console.print(table)


@app.command("ingest")
def ingest_cmd(
    tier: str | None = typer.Option("G10", "--tier", help="Country tier filter (G10 or ALL)"),
    country: str | None = typer.Option(None, "--country", help="Single country ISO3 filter"),
    provider: str | None = typer.Option(None, "--provider", help="Single provider filter"),
    indicator: str | None = typer.Option(None, "--indicator", help="Single indicator code"),
    start_date: str | None = typer.Option("1995-01-01", "--start-date", help="ISO start date"),
    allow_rebase: bool = typer.Option(
        False, "--allow-rebase", help="Permit full historical index rebasing without quarantine"
    ),
) -> None:
    """Ingest upstream series into Bronze Parquet + Silver DuckDB + Gold Parquet."""
    cfg = get_settings()
    tier_val = None if (tier and tier.upper() == "ALL") else tier
    if country:
        tier_val = None
    min_dt = date.fromisoformat(start_date) if start_date else None

    summaries = run_ingestion_pipeline(
        cfg,
        tier=tier_val,
        country_iso=country,
        provider_filter=provider,
        indicator_filter=indicator,
        start_date=min_dt,
        allow_rebase=allow_rebase,
    )

    table = Table(title="EconWatch Ingestion Summary")
    table.add_column("Provider", style="bold cyan")
    table.add_column("Status")
    table.add_column("Attempted", justify="right")
    table.add_column("Succeeded", justify="right", style="green")
    table.add_column("Failed", justify="right", style="yellow")
    table.add_column("Rows Upserted", justify="right")
    table.add_column("Flags", justify="right")
    table.add_column("HTTP Reqs", justify="right")
    table.add_column("Time (s)", justify="right")

    for s in summaries:
        st_color = (
            "green"
            if s.status == "SUCCESS"
            else ("yellow" if s.status == "PARTIAL_SUCCESS" else "red")
        )
        table.add_row(
            s.provider,
            f"[{st_color}]{s.status}[/{st_color}]",
            str(s.series_attempted),
            str(s.series_succeeded),
            str(s.series_failed),
            f"{s.rows_upserted:,}",
            str(s.flags_raised),
            str(s.http_requests_count),
            f"{s.duration_ms / 1000.0:.1f}",
        )
    console.print(table)


@quality_app.command("check")
def quality_check_cmd(
    tier: str | None = typer.Option("G10", "--tier", help="Tier filter (G10 or ALL)"),
) -> None:
    """Run staleness audit and display open data-quality flags."""
    cfg = get_settings()
    tier_val = None if (tier and tier.upper() == "ALL") else tier

    with connect_warehouse(cfg, read_only=False) as conn:
        run_staleness_audit(conn, run_id=str(uuid.uuid4()), tier_filter=tier_val)
        refresh_release_events(conn)
        open_flags = conn.execute(
            """
            SELECT severity, check_type, canonical_id, obs_date, metric_score, details
            FROM data_quality_flags
            WHERE resolution_status = 'OPEN'
            ORDER BY
                CASE severity WHEN 'CRITICAL_QUARANTINE' THEN 1 WHEN 'WARNING' THEN 2 ELSE 3 END,
                canonical_id
            LIMIT 60
            """
        ).fetchall()
    export_gold_parquet(cfg)

    table = Table(title=f"Open Data Quality Flags (Showing {len(open_flags)})")
    table.add_column("Severity")
    table.add_column("Check")
    table.add_column("Canonical ID", style="cyan")
    table.add_column("Date")
    table.add_column("Score", justify="right")
    table.add_column("Details")

    for sev, chk, cid, odt, score, det in open_flags:
        color = "red" if sev == "CRITICAL_QUARANTINE" else "yellow"
        table.add_row(
            f"[{color}]{sev}[/{color}]",
            chk,
            cid,
            odt.isoformat() if odt else "-",
            f"{score:.2f}" if score is not None else "-",
            (det or "")[:85],
        )
    console.print(table)


@quality_app.command("backfill-vintages")
def quality_backfill_vintages_cmd() -> None:
    """Seed verified ALFRED Eurostat historical vintages for exact-parity Eurozone GDP series."""
    cfg = get_settings()
    rows = backfill_eurostat_alfred_vintages(cfg)
    for r in rows:
        console.print(f"  {r}")
    with connect_warehouse(cfg, read_only=False) as conn:
        refresh_release_events(conn)
    export_gold_parquet(cfg)
    console.print(f"[bold green]Backfilled ALFRED Eurostat vintages for {len(rows)} series.[/bold green]")


@curves_app.command("ingest")
def curves_ingest_cmd(
    start_date: str = typer.Option("1990-01-01", "--start-date", help="ISO start date for daily curves & term premia"),
    country: str | None = typer.Option(None, "--country", help="Optional single ISO3 filter"),
) -> None:
    """Ingest official G10 zero-coupon & benchmark curves, fit NSS parameters, and estimate daily 10Y term premia."""
    cfg = get_settings()
    min_dt = date.fromisoformat(start_date)
    c_filter = {country.upper()} if country else None
    summaries = run_yield_curve_ingestion(cfg, start_date=min_dt, countries_filter=c_filter)

    table = Table(title="EconWatch Sovereign Yield Curve & 10Y Term Premium Summary")
    table.add_column("ISO", style="bold cyan")
    table.add_column("Provider")
    table.add_column("Status")
    table.add_column("Points", justify="right")
    table.add_column("Latest Date")
    table.add_column("TP Model")
    table.add_column("10Y TP", justify="right", style="cyan")
    table.add_column("Svensson Source")
    table.add_column("Time (s)", justify="right")

    for s in summaries:
        st_color = "green" if s.status == "SUCCESS" else "red"
        tp_txt = (
            f"{s.term_premium_10y_bps:+.1f}bp"
            if s.term_premium_10y_bps is not None
            else "-"
        )
        table.add_row(
            s.country_iso,
            s.provider,
            f"[{st_color}]{s.status}[/{st_color}]",
            f"{s.points_upserted:,}",
            s.latest_date or "-",
            s.term_premium_model or "-",
            tp_txt,
            s.param_source,
            f"{s.duration_ms / 1000.0:.1f}",
        )
    console.print(table)


@forecast_app.command("run")
def forecast_run_cmd(
    tier: str = typer.Option("CORE", "--tier", help="Economy tier to forecast (CORE=23 G10+Wave2, G10=13, WAVE2=10, or ALL)"),
    country: str | None = typer.Option(None, "--country", help="Optional single ISO3 override"),
    skip_backtest: bool = typer.Option(
        False, "--skip-backtest", help="Skip expanding-window backtest (faster smoke runs)"
    ),
) -> None:
    """Run GLP-BVAR, Nonlinear LP, Bottom-Up GDP, DFM Nowcast, DRA Macro-DNS, and Stacked Ensemble."""
    cfg = get_settings()
    c_list = [country.upper()] if country else None
    summaries = run_forecast_pipeline(
        cfg,
        tier=tier,
        countries_filter=c_list,
        run_backtest=not skip_backtest,
    )

    table = Table(title=f"EconWatch Quantitative Forecast Summary (Tier={country or tier})")
    table.add_column("ISO", style="bold cyan")
    table.add_column("Origin")
    table.add_column("Fcsts", justify="right")
    table.add_column("BT Rows", justify="right")
    table.add_column("GDP Nowcast", justify="right", style="green")
    table.add_column("GDP +4Q", justify="right")
    table.add_column("CPI +4Q", justify="right")
    table.add_column("10Y +4Q", justify="right")
    table.add_column("Time (s)", justify="right")

    def _f(v: float | None) -> str:
        return f"{v:.2f}%" if v is not None else "-"

    for s in summaries:
        table.add_row(
            s.country_iso,
            s.origin_date,
            str(s.forecasts_written),
            str(s.backtest_metrics_written),
            _f(s.gdp_nowcast_ens),
            _f(s.gdp_4q_ens),
            _f(s.cpi_4q_ens),
            _f(s.y10_4q_ens),
            f"{s.duration_ms / 1000.0:.1f}",
        )
    console.print(table)


@gar_app.command("run")
def gar_run_cmd(
    tier: str = typer.Option("CORE", "--tier", help="Economy tier: CORE (23 G10+G20) or EXTENDED (27)"),
    country: str | None = typer.Option(None, "--country", help="Optional single ISO3 override"),
    run_backtest: bool = typer.Option(
        False, "--run-backtest", help="Run expanding-window pseudo-OOS backtest (2007-Q1..2025-Q3) + benchmarks"
    ),
    with_ablations: bool = typer.Option(
        False, "--with-ablations", help="Also evaluate intra-quarter week-of-quarter (4, 8, 13) backtest ablations"
    ),
) -> None:
    """Compute weekly causal FCI, quarterly 4-pillar EWS, and hierarchical Growth-at-Risk distributions."""
    cfg = get_settings()
    c_list = [country.upper()] if country else None
    res = run_gar_pipeline(
        cfg,
        tier=tier,
        countries_filter=c_list,
        run_backtest=run_backtest,
        with_ablations=with_ablations,
    )
    table = Table(title=f"EconWatch Growth-at-Risk & EWS Run Summary ({res['tier']})")
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", justify="right")
    table.add_row("Run ID", str(res["run_id"]))
    table.add_row("As-of Week", str(res["as_of_week"]))
    table.add_row("Economies", str(res["economies"]))
    table.add_row("Weekly FCI Rows", f"{res['fci_rows']:,}")
    table.add_row("Quarterly EWS Rows", f"{res['ews_rows']:,}")
    table.add_row("Live GaR Distributions", f"{res['live_dist_rows']:,}")
    table.add_row("Pseudo-OOS Backtest Rows", f"{res['bt_oos_rows']:,}")
    table.add_row("Backtest Metric Rows", f"{res['bt_metric_rows']:,}")
    table.add_row("Elapsed (s)", f"{res['elapsed_sec']:.2f}")
    console.print(table)


@fx_app.command("run")
def fx_run_cmd() -> None:
    """Estimate BEER, Relative/BS-PPP, STFV, and BIS REER valuations and write `markets/fx_valuation.json`."""
    cfg = get_settings()
    payload, n_bytes = compile_fx_valuation_shard(cfg)
    table = Table(title=f"EconWatch FX Fair Value Summary ({payload['currenciesCount']} Currencies)")
    table.add_column("Pair", style="bold cyan")
    table.add_column("Regime")
    table.add_column("Spot", justify="right")
    table.add_column("BEER FV", justify="right")
    table.add_column("BEER %", justify="right")
    table.add_column("STFV %", justify="right")
    table.add_column("BS-PPP %", justify="right")
    table.add_column("REER %", justify="right")
    table.add_column("Half-Life", justify="right")
    table.add_column("Signal")

    def _p(v: float | None) -> str:
        if v is None:
            return "-"
        col = "green" if v <= -4.0 else ("red" if v >= 4.0 else "white")
        return f"[{col}]{v:+.1f}%[/{col}]"

    for c in payload["currencies"]:
        hl = c["beerDiagnostics"].get("halfLifeQuarters")
        table.add_row(
            c["pair"],
            c["regime"],
            str(c["spot"]),
            str(c["beerFairValue"]),
            _p(c["beerMisalignmentPct"]),
            _p(c["stfvMisalignmentPct"]),
            _p(c["bsPppMisalignmentPct"]),
            _p(c["reerBeerMisalignmentPct"]),
            f"{hl:.1f}Q" if hl is not None else "-",
            c["signal"],
        )
    console.print(table)
    console.print(f"[green]Written markets/fx_valuation.json ({n_bytes / 1024:.1f} KB)[/green]")


@global_app.command("update")
def global_update_cmd(
    group: str = typer.Option(
        "all",
        "--group",
        help="Cadence group to ingest: 'all' (hf + monthly), 'hf' (daily/weekly market feeds), or 'monthly'",
    ),
) -> None:
    """Ingest global & cross-cutting indicators into DuckDB `global_observations`."""
    grp = group.strip().lower()
    if grp not in {"all", "hf", "monthly"}:
        raise typer.BadParameter("Expected --group to be one of: all, hf, monthly")
    cfg = get_settings()
    summary = run_global_pulse_ingestion(cfg, group=grp)  # type: ignore[arg-type]

    table = Table(title=f"EconWatch Global Indicators Ingest (group={grp})")
    table.add_column("Connector", style="bold cyan")
    table.add_column("Status")
    table.add_column("Rows Written", justify="right")
    table.add_column("Vintage")
    table.add_column("Notes")

    for cid, info in summary["connectors"].items():
        st = info["status"]
        col = "green" if st == "OK" else ("yellow" if st == "STALE" else "red")
        note = info.get("error") or ("; ".join(info.get("warnings", [])) if info.get("warnings") else "")
        table.add_row(
            cid,
            f"[{col}]{st}[/{col}]",
            f"{info['rows_written']:,}",
            str(info.get("source_vintage") or "—"),
            note[:80],
        )
    console.print(table)
    console.print(
        f"[green]Registry synced: {summary['registry_synced']} series · "
        f"Total rows written: {summary['total_rows_written']:,}[/green]"
    )


@report_app.command("weekly")
def report_weekly_cmd(
    days: int | None = typer.Option(
        None,
        "--days",
        help="Lookback window in days for release highlights (defaults to 4 for Thu update, 7 for Mon weekly)",
    ),
    edition: str = typer.Option(
        "auto",
        "--edition",
        help="Edition cadence: 'auto' (Thu-Sat -> YYYY-Www-Thu/4d, else YYYY-Www/7d), 'mon', or 'thu'",
    ),
    week_id: str | None = typer.Option(
        None,
        "--week-id",
        help="Optional explicit edition ID override (e.g. 2026-W50 or 2026-W50-Thu)",
    ),
    metrics_out: Path | None = typer.Option(
        None,
        "--metrics-out",
        help="Optional custom output path for canonical rounded metrics.json",
    ),
) -> None:
    """Generate version-controlled Monday weekly or Thursday late-week report in `reports/weekly/`."""
    cfg = get_settings()
    res = generate_weekly_report(
        cfg, days=days, edition=edition, week_id=week_id, metrics_path=metrics_out
    )
    rep = res["report"]
    st = rep["stats"]
    console.print(
        f"[bold green]Weekly report generated[/bold green] -> {res['path']}\n"
        f"  Canonical metrics -> [cyan]{res['metrics_path']}[/cyan]\n"
        f"  Edition: [cyan]{rep['weekId']}[/cyan] ({rep['windowDays']}d window) | "
        f"Releases: [cyan]{st['releasesCaptured']}[/cyan] "
        f"([green]+{st['improvingCount']}[/green] / [red]-{st['decliningCount']}[/red]) | "
        f"45D Revisions: [green]{st['g10UpgradedCount']} up[/green] / [red]{st['g10DowngradedCount']} down[/red]\n"
        f"  {rep['headlineSummary']}"
    )


@report_app.command("publish")
def report_publish_cmd(
    r2: bool = typer.Option(
        False,
        "--r2/--no-r2",
        help="Upload `v1/reports/weekly_index.json` straight to Cloudflare R2 without touching DuckDB.",
    ),
    r2_bucket: str = typer.Option(
        "econwatch-data",
        "--r2-bucket",
        help="Cloudflare R2 bucket name when `--r2` is enabled.",
    ),
) -> None:
    """Compile `reports/weekly_index.json` from `reports/weekly/*.json` (and optionally upload to R2)."""
    cfg = get_settings()
    payload, n_bytes, out_path = compile_weekly_reports_index_shard(cfg)
    console.print(
        f"[bold green]Compiled weekly reports index[/bold green] -> {out_path}\n"
        f"  Editions: [cyan]{payload['reportsCount']}[/cyan] ({n_bytes / 1024:.1f} KB)"
    )
    if r2:
        res = upload_single_shard_to_r2(
            out_path,
            repo_root=cfg.repo_root,
            key="v1/reports/weekly_index.json",
            bucket_name=r2_bucket,
        )
        console.print(
            f"[bold green]Uploaded weekly index to Cloudflare R2[/bold green] -> "
            f"r2://{res['bucket']}/{res['key']} ({res['bytes_uploaded'] / 1024:.1f} KB in "
            f"[cyan]{res['elapsed_seconds']}s[/cyan])"
        )


@warehouse_app.command("push")
def warehouse_push_cmd(
    r2_bucket: str = typer.Option(
        "econwatch-data",
        "--r2-bucket",
        help="Cloudflare R2 bucket name for private warehouse snapshots.",
    ),
    prefix: str = typer.Option(
        "_warehouse",
        "--prefix",
        help="Private R2 key prefix (never served by Worker, which restricts to `v1/`).",
    ),
) -> None:
    """Checkpoint DuckDB and upload compressed warehouse snapshot to private R2 prefix."""
    cfg = get_settings()
    res = push_warehouse_to_r2(cfg, bucket_name=r2_bucket, prefix=prefix)
    mb = res["total_bytes"] / (1024 * 1024)
    console.print(
        f"[bold green]Uploaded warehouse snapshot to Cloudflare R2[/bold green] -> "
        f"r2://{res['bucket']}/{res['prefix']}/\n"
        f"  Objects: [cyan]{len(res['objects'])}[/cyan] ({mb:.2f} MB compressed) in "
        f"[cyan]{res['elapsed_seconds']}s[/cyan]"
    )


@warehouse_app.command("pull")
def warehouse_pull_cmd(
    r2_bucket: str = typer.Option(
        "econwatch-data",
        "--r2-bucket",
        help="Cloudflare R2 bucket name for private warehouse snapshots.",
    ),
    prefix: str = typer.Option(
        "_warehouse",
        "--prefix",
        help="Private R2 key prefix to restore from.",
    ),
    allow_missing: bool = typer.Option(
        False,
        "--allow-missing",
        help="Succeed with an empty local warehouse if no snapshot exists in R2 yet.",
    ),
) -> None:
    """Download and decompress DuckDB warehouse snapshot from private R2 prefix."""
    cfg = get_settings()
    res = pull_warehouse_from_r2(
        cfg,
        bucket_name=r2_bucket,
        prefix=prefix,
        allow_missing=allow_missing,
    )
    console.print(
        f"[bold green]Restored warehouse snapshot from Cloudflare R2[/bold green] <- "
        f"r2://{res['bucket']}/{res['prefix']}/\n"
        f"  Objects Restored: [cyan]{len(res['objects'])}[/cyan] in "
        f"[cyan]{res['elapsed_seconds']}s[/cyan]"
    )


@app.command("publish")
def publish_cmd(
    r2: bool = typer.Option(
        False,
        "--r2/--no-r2",
        help="Also upload compiled JSON shards to Cloudflare R2 (`econwatch-data`) for live edge delivery.",
    ),
    r2_bucket: str = typer.Option(
        "econwatch-data",
        "--r2-bucket",
        help="Cloudflare R2 bucket name when `--r2` is enabled.",
    ),
) -> None:
    """Compile static JSON shards into `web/public/data/v1/` (and optionally sync to Cloudflare R2)."""
    cfg = get_settings()
    res = compile_static_shards(cfg)
    mf = res["manifest"]
    mb = res["bytes_written"] / (1024 * 1024)
    console.print(
        f"[bold green]Published static shards[/bold green] -> {res['target_dir']}\n"
        f"  Files Written: [cyan]{res['files_written']}[/cyan] ({mb:.2f} MB uncompressed JSON) | "
        f"Active Economies: [cyan]{mf['activeEconomiesCount']}[/cyan] | "
        f"Active Series: [cyan]{mf['activeCanonicalSeriesCount']}[/cyan]"
    )
    if r2:
        r2_res = sync_shards_to_r2(
            cfg.web_data_dir,
            repo_root=cfg.repo_root,
            bucket_name=r2_bucket,
            prefix="v1",
        )
        r2_mb = r2_res["bytes_uploaded"] / (1024 * 1024)
        console.print(
            f"[bold green]Synced shards to Cloudflare R2[/bold green] -> "
            f"r2://{r2_res['bucket']}/{r2_res['prefix']}/\n"
            f"  Objects Uploaded: [cyan]{r2_res['files_uploaded']}[/cyan] ({r2_mb:.2f} MB) in "
            f"[cyan]{r2_res['elapsed_seconds']}s[/cyan]"
        )


if __name__ == "__main__":
    app()
