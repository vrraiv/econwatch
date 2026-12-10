"""DuckDB connection, initialization, and atomic Gold Parquet export utilities."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb

from econwatch.config import Settings, get_settings


def get_schema_sql() -> str:
    schema_path = Path(__file__).with_name("schema.sql")
    return schema_path.read_text(encoding="utf-8")


@contextmanager
def connect_warehouse(
    settings: Settings | None = None,
    *,
    read_only: bool = False,
) -> Iterator[duckdb.DuckDBPyConnection]:
    """Open a DuckDB warehouse connection and ensure directory exists."""
    cfg = settings or get_settings()
    db_path = cfg.warehouse_path
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = duckdb.connect(str(db_path), read_only=read_only)
    try:
        if not read_only:
            conn.execute(get_schema_sql())
        yield conn
    finally:
        conn.close()


def init_warehouse(settings: Settings | None = None) -> Path:
    """Ensure the DuckDB warehouse file and all tables/views are initialized."""
    cfg = settings or get_settings()
    with connect_warehouse(cfg, read_only=False) as conn:
        conn.execute("CHECKPOINT;")
    return cfg.warehouse_path


def export_gold_parquet(settings: Settings | None = None) -> dict[str, Path]:
    """Atomically write Gold Parquet snapshots for lock-free downstream consumption."""
    cfg = settings or get_settings()
    out_dir = cfg.gold_parquet_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    exports = {
        "registry": ("SELECT * FROM series_registry", out_dir / "registry.parquet"),
        "observations_latest": (
            "SELECT * FROM v_gold_observations ORDER BY canonical_id, obs_date",
            out_dir / "observations_latest.parquet",
        ),
        "quality_flags": (
            "SELECT * FROM data_quality_flags ORDER BY created_at DESC",
            out_dir / "quality_flags.parquet",
        ),
        "release_events": (
            "SELECT * FROM release_events ORDER BY release_date DESC, canonical_id",
            out_dir / "release_events.parquet",
        ),
        "forecasts": (
            "SELECT * FROM forecasts WHERE is_backtest = FALSE ORDER BY canonical_id, target_date",
            out_dir / "forecasts_latest.parquet",
        ),
        "yield_curves": (
            "SELECT * FROM yield_curves ORDER BY country_iso, curve_type, obs_date, tenor_years",
            out_dir / "yield_curves.parquet",
        ),
        "yield_curve_params": (
            "SELECT * FROM yield_curve_params ORDER BY country_iso, curve_type, obs_date",
            out_dir / "yield_curve_params.parquet",
        ),
        "yield_curve_term_premium": (
            "SELECT * FROM yield_curve_term_premium ORDER BY country_iso, curve_type, obs_date",
            out_dir / "yield_curve_term_premium.parquet",
        ),
        "global_series": (
            "SELECT * FROM global_series ORDER BY domain, subgroup, series_key",
            out_dir / "global_series.parquet",
        ),
        "global_observations": (
            "SELECT * FROM global_observations ORDER BY series_key, obs_date",
            out_dir / "global_observations.parquet",
        ),
    }

    written: dict[str, Path] = {}
    with connect_warehouse(cfg, read_only=True) as conn:
        for name, (query, final_path) in exports.items():
            tmp_path = final_path.with_suffix(".tmp.parquet")
            escaped = str(tmp_path).replace("'", "''")
            conn.execute(f"COPY ({query}) TO '{escaped}' (FORMAT PARQUET, COMPRESSION ZSTD);")
            tmp_path.replace(final_path)
            written[name] = final_path

    return written
