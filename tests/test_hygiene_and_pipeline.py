"""Unit and integration tests for EconWatch hygiene guardrails, failover, and shard publishing."""

from __future__ import annotations

import calendar
import json
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from econwatch.config import Settings
from econwatch.connectors.base import RawObservation, normalize_period
from econwatch.db.connection import connect_warehouse, export_gold_parquet
from econwatch.pipeline import ingest_raw_observations
from econwatch.publish.compiler import compile_static_shards
from econwatch.quality.checks import run_staleness_audit
from econwatch.quality.transforms import refresh_release_events
from econwatch.registry import sync_registry_to_duckdb


def _month_end(year: int, month: int) -> date:
    return date(year, month, calendar.monthrange(year, month)[1])


def _make_monthly_history(
    series_uid: str,
    canonical_id: str,
    *,
    n_months: int = 36,
    base: float = 100.0,
    monthly_growth: float = 0.002,
) -> list[RawObservation]:
    out: list[RawObservation] = []
    year, month = 2023, 1
    val = base
    for i in range(n_months):
        y = year + (month - 1 + i) // 12
        m = (month - 1 + i) % 12 + 1
        dt = _month_end(y, m)
        # Small deterministic oscillation around steady growth so MAD > 0
        bump = 0.0015 if (i % 2 == 0) else -0.001
        val = val * (1.0 + monthly_growth + bump)
        out.append(
            RawObservation(
                series_uid=series_uid,
                canonical_id=canonical_id,
                obs_date=dt,
                period_label=f"{y:04d}-{m:02d}",
                value_raw=round(val, 4),
            )
        )
    return out


@pytest.fixture()
def temp_settings(tmp_path: Path) -> Settings:
    repo_root = Path(__file__).resolve().parents[1]
    cfg = Settings(
        repo_root=repo_root,
        config_dir=repo_root / "config",
        data_dir=tmp_path / "data",
        web_data_dir=tmp_path / "web_data",
    )
    assert cfg.data_dir == tmp_path / "data"
    assert cfg.web_data_dir == tmp_path / "web_data"
    return cfg


def test_period_end_normalization() -> None:
    # FRED start-of-quarter -> calendar quarter-end
    assert normalize_period("2026-07-01", "Q") == (date(2026, 9, 30), "2026-Q3")
    assert normalize_period("2026-Q1", "Q") == (date(2026, 3, 31), "2026-Q1")
    # FRED start-of-month -> calendar month-end (including February)
    assert normalize_period("2026-02-01", "M") == (date(2026, 2, 28), "2026-02")
    assert normalize_period("2024-02", "M") == (date(2024, 2, 29), "2024-02")
    # Daily exact trading date preserved
    assert normalize_period("2026-12-04", "D") == (date(2026, 12, 4), "2026-12-04")


def test_100x_unit_shift_quarantined_before_gold_parquet(temp_settings: Settings) -> None:
    """Exit Gate Test: A synthetic 100x unit-shift tick is quarantined and excluded from Gold Parquet."""
    bundle = sync_registry_to_duckdb(temp_settings)
    row_map = {r.series_uid: r for r in bundle.rows}

    # Pick USA CPI Headline primary mapping
    target = next(
        r for r in bundle.rows if r.canonical_id == "USA.CPI_HEADLINE" and r.priority_rank == 1
    )
    clean_obs = _make_monthly_history(target.series_uid, target.canonical_id, n_months=36, base=300.0)

    with connect_warehouse(temp_settings, read_only=False) as conn:
        upserted, flags = ingest_raw_observations(
            conn, row_map, clean_obs, run_id="run-clean", ingestion_date=date(2026, 1, 15)
        )
        assert upserted == 36
        assert not [f for f in flags if f.severity == "CRITICAL_QUARANTINE"]

        # Inject a corrupted 100x unit-shifted next-month observation (320 -> 32,000)
        corrupted_point = RawObservation(
            series_uid=target.series_uid,
            canonical_id=target.canonical_id,
            obs_date=date(2026, 1, 31),
            period_label="2026-01",
            value_raw=clean_obs[-1].value_raw * 100.0,
        )
        _, bad_flags = ingest_raw_observations(
            conn, row_map, [corrupted_point], run_id="run-100x", ingestion_date=date(2026, 2, 12)
        )
        assert any(
            f.severity == "CRITICAL_QUARANTINE" and f.check_type == "UNIT_OR_BASE_SHIFT"
            for f in bad_flags
        )

    gold_files = export_gold_parquet(temp_settings)
    gold_df = pl.read_parquet(gold_files["observations_latest"]).filter(
        pl.col("canonical_id") == "USA.CPI_HEADLINE"
    )
    assert gold_df.height == 36
    assert gold_df["obs_date"].max() == date(2025, 12, 31)
    assert float(gold_df["value_canonical"].max()) < 400.0


def test_overlap_rebase_quarantine_triggers_rank2_failover_and_shards(
    temp_settings: Settings,
) -> None:
    """Historical overlap shift on Rank 1 raises CRITICAL_QUARANTINE and fails over to Rank 2."""
    bundle = sync_registry_to_duckdb(temp_settings)
    row_map = {r.series_uid: r for r in bundle.rows}

    r1 = next(
        r for r in bundle.rows if r.canonical_id == "DEU.CPI_HEADLINE" and r.priority_rank == 1
    )
    r2 = next(
        r for r in bundle.rows if r.canonical_id == "DEU.CPI_HEADLINE" and r.priority_rank == 2
    )

    hist_r1 = _make_monthly_history(r1.series_uid, r1.canonical_id, n_months=24, base=115.0)
    hist_r2 = _make_monthly_history(r2.series_uid, r2.canonical_id, n_months=24, base=115.0)

    with connect_warehouse(temp_settings, read_only=False) as conn:
        ingest_raw_observations(
            conn, row_map, hist_r1 + hist_r2, run_id="run-init", ingestion_date=date(2025, 2, 1)
        )
        selected_before = conn.execute(
            "SELECT series_uid FROM v_selected_series WHERE canonical_id = 'DEU.CPI_HEADLINE'"
        ).fetchall()
        assert selected_before and selected_before[0][0] == r1.series_uid

        # Simulate silent 1.40x base-year rebasing on Rank 1 without allow_rebase
        rebased_r1 = [
            RawObservation(
                series_uid=o.series_uid,
                canonical_id=o.canonical_id,
                obs_date=o.obs_date,
                period_label=o.period_label,
                value_raw=o.value_raw * 1.40,
            )
            for o in hist_r1[-14:]
        ]
        _, flags = ingest_raw_observations(
            conn, row_map, rebased_r1, run_id="run-rebase", ingestion_date=date(2025, 3, 1)
        )
        assert any(f.check_type == "UNIT_OR_BASE_SHIFT" for f in flags)

        # Verify automatic failover to healthy Rank 2!
        selected_after = conn.execute(
            "SELECT series_uid FROM v_selected_series WHERE canonical_id = 'DEU.CPI_HEADLINE'"
        ).fetchall()
        assert selected_after and selected_after[0][0] == r2.series_uid

        # Verify staleness audit detects old 2024-12 series when evaluated in late 2026
        stale_flags = run_staleness_audit(
            conn, run_id="run-stale", as_of_date=date(2026, 12, 7), tier_filter="G10"
        )
        assert any(f.canonical_id == "DEU.CPI_HEADLINE" for f in stale_flags)
        refresh_release_events(conn)

    # Verify static shard compilation produces valid JSON files
    pub_res = compile_static_shards(temp_settings)
    assert pub_res["files_written"] >= 10
    manifest = json.loads((temp_settings.web_data_dir / "manifest.json").read_text("utf-8"))
    assert manifest["activeCanonicalSeriesCount"] == 1
    deu_shard = json.loads((temp_settings.web_data_dir / "economies" / "DEU.json").read_text("utf-8"))
    assert len(deu_shard["series"]) == 1
    assert deu_shard["series"][0]["priorityRank"] == 2


def test_derived_nonresidential_investment_identity(temp_settings: Settings) -> None:
    """Derived Non-Residential GFCF accurately computes GFCF minus Dwellings on overlapping quarters."""
    from econwatch.quality.derived import compute_derived_observations

    bundle = sync_registry_to_duckdb(temp_settings)
    row_map = {r.series_uid: r for r in bundle.rows}

    gfcf = next(r for r in bundle.rows if r.canonical_id == "DEU.GDP_GFCF_REAL" and r.priority_rank == 1)
    res = next(
        r for r in bundle.rows if r.canonical_id == "DEU.GDP_INV_RESIDENTIAL_REAL" and r.priority_rank == 1
    )
    nonres = next(r for r in bundle.rows if r.canonical_id == "DEU.GDP_INV_NONRES_REAL")

    obs = [
        RawObservation(gfcf.series_uid, gfcf.canonical_id, date(2025, 12, 31), "2025-Q4", 177320.4),
        RawObservation(gfcf.series_uid, gfcf.canonical_id, date(2026, 3, 31), "2026-Q1", 174650.7),
        RawObservation(res.series_uid, res.canonical_id, date(2025, 12, 31), "2025-Q4", 47588.7),
        RawObservation(res.series_uid, res.canonical_id, date(2026, 3, 31), "2026-Q1", 46570.2),
    ]

    with connect_warehouse(temp_settings, read_only=False) as conn:
        ingest_raw_observations(conn, row_map, obs, run_id="run-qna", ingestion_date=date(2026, 6, 1))
        derived_obs, succ, fail = compute_derived_observations(conn, [nonres])
        assert not fail
        assert nonres.series_uid in succ
        assert len(derived_obs) == 2
        # Both inputs have scale_multiplier=0.001 (Millions -> Billions)
        assert abs(derived_obs[-1].value_raw - (174.6507 - 46.5702)) < 1e-4


def test_stl_seasonal_adjustment_and_backwards_splicing() -> None:
    """STL removes deterministic monthly seasonality and backwards splicing preserves growth rates."""
    import math

    from econwatch.quality.adjustments import (
        apply_stl_seasonal_adjustment,
        splice_series_backwards,
    )

    # 5 years (60 months) of strong deterministic +/-10% seasonal wave around flat trend 100
    nsa_obs: list[RawObservation] = []
    for i in range(60):
        y = 2021 + i // 12
        m = i % 12 + 1
        dt = _month_end(y, m)
        seasonal_factor = 1.0 + 0.10 * math.sin(2.0 * math.pi * (m - 1) / 12.0)
        nsa_obs.append(
            RawObservation(
                series_uid="TEST.IND_PROD",
                canonical_id="VNM.IND_PROD",
                obs_date=dt,
                period_label=f"{y:04d}-{m:02d}",
                value_raw=round(100.0 * seasonal_factor, 4),
            )
        )

    sa_obs = apply_stl_seasonal_adjustment(nsa_obs, frequency="M")
    raw_spread = max(o.value_raw for o in nsa_obs) - min(o.value_raw for o in nsa_obs)
    sa_spread = max(o.value_raw for o in sa_obs) - min(o.value_raw for o in sa_obs)
    assert raw_spread > 18.0
    assert sa_spread < 1.5

    # Backwards splice old base-2015 series onto new base-2020 series at 2022-01-31 overlap
    hist = [(date(2021, 11, 30), 100.0), (date(2021, 12, 31), 110.0), (date(2022, 1, 31), 121.0)]
    prim = [(date(2022, 1, 31), 100.0), (date(2022, 2, 28), 105.0)]
    spliced = dict(splice_series_backwards(prim, hist))
    assert spliced[date(2022, 1, 31)] == 100.0
    assert spliced[date(2022, 2, 28)] == 105.0
    # Preserves 10% growth from Dec -> Jan (110 -> 121 => 90.9091 -> 100.0)
    assert abs(spliced[date(2021, 12, 31)] / spliced[date(2021, 11, 30)] - 1.10) < 1e-4
    assert abs(spliced[date(2022, 1, 31)] / spliced[date(2021, 12, 31)] - 1.10) < 1e-4
