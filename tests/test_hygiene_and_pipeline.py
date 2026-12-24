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


def test_twice_weekly_report_editions_and_index_sorting(tmp_path: Path) -> None:
    """Monday (`YYYY-Www`, 7d) and Thursday (`YYYY-Www-Thu`, 4d) coexist and sort newest-first in `weekly_index.json`."""
    from econwatch.reports.weekly import default_week_id, generate_weekly_report

    real_repo = Path(__file__).resolve().parents[1]
    cfg = Settings(
        repo_root=tmp_path / "repo",
        config_dir=real_repo / "config",
        data_dir=tmp_path / "data",
        web_data_dir=tmp_path / "web_data",
    )

    # Weekday auto-detection: Mon Dec 7 -> 2026-W50; Thu Dec 10 -> 2026-W50-Thu; Mon Dec 14 -> 2026-W51
    assert default_week_id(date(2026, 12, 7)) == "2026-W50"
    assert default_week_id(date(2026, 12, 8)) == "2026-W50"
    assert default_week_id(date(2026, 12, 10)) == "2026-W50-Thu"
    assert default_week_id(date(2026, 12, 11)) == "2026-W50-Thu"
    assert default_week_id(date(2026, 12, 14)) == "2026-W51"
    assert default_week_id(date(2026, 12, 7), edition="thu") == "2026-W50-Thu"
    assert default_week_id(date(2026, 12, 10), edition="mon") == "2026-W50"

    bundle = sync_registry_to_duckdb(cfg)
    row_map = {r.series_uid: r for r in bundle.rows}

    # Seed 15 Rank-1 monthly CPI series with vintage_date on Wed Dec 9 so Thursday's 4d window (>=12 prints) stays 4d
    rank1_cpi = [
        r for r in bundle.rows if r.indicator_code == "CPI_HEADLINE" and r.priority_rank == 1
    ][:15]
    seeded_obs: list[RawObservation] = []
    for r in rank1_cpi:
        seeded_obs.extend(_make_monthly_history(r.series_uid, r.canonical_id, n_months=24, base=110.0))

    with connect_warehouse(cfg, read_only=False) as conn:
        ingest_raw_observations(
            conn, row_map, seeded_obs, run_id="run-mon", ingestion_date=date(2025, 1, 7)
        )

    # 1. Generate Monday edition (2025-W02 on Mon 2025-01-06) and attach Monday newsScan
    mon_res = generate_weekly_report(cfg, as_of=date(2025, 1, 6))
    assert mon_res["report"]["weekId"] == "2025-W02"
    assert mon_res["report"]["windowDays"] == 7
    mon_path = Path(mon_res["path"])
    mon_json = json.loads(mon_path.read_text("utf-8"))
    mon_json["newsScan"] = [
        {
            "headline": "Monday macro scan",
            "region": "Global",
            "source": "Test",
            "publishedDate": "2025-01-06",
            "url": "https://example.com/mon",
            "takeaway": "Opening-week baseline.",
            "tags": ["macro"],
        }
    ]
    mon_path.write_text(json.dumps(mon_json, indent=2), encoding="utf-8")

    # 2. Generate Thursday late-week update (Thu 2025-01-09 -> 2025-W02-Thu, strict 4d window)
    thu_res = generate_weekly_report(cfg, as_of=date(2025, 1, 9))
    assert thu_res["report"]["weekId"] == "2025-W02-Thu"
    assert thu_res["report"]["windowDays"] == 4
    # Thursday creates a distinct file and does not overwrite Monday's file or copy Monday's newsScan
    assert thu_res["report"]["newsScan"] == []
    assert json.loads(mon_path.read_text("utf-8"))["newsScan"][0]["headline"] == "Monday macro scan"

    # 3. Generate following Monday edition (Mon 2025-01-13 -> 2025-W03)
    next_mon_res = generate_weekly_report(cfg, as_of=date(2025, 1, 13))
    assert next_mon_res["report"]["weekId"] == "2025-W03"

    # 4. Compile shards and verify weekly_index.json sorts 2025-W03, then 2025-W02-Thu, then 2025-W02
    compile_static_shards(cfg)
    idx_payload = json.loads((cfg.web_data_dir / "reports" / "weekly_index.json").read_text("utf-8"))
    assert [r["weekId"] for r in idx_payload["reports"]] == [
        "2025-W03",
        "2025-W02-Thu",
        "2025-W02",
    ]


def test_standalone_weekly_index_and_r2_warehouse_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`compile_weekly_reports_index_shard` works without DuckDB, and R2 warehouse push/pull round-trips cleanly."""
    import duckdb

    from econwatch.publish import r2_sync
    from econwatch.publish.compiler import compile_weekly_reports_index_shard

    repo_a = tmp_path / "repo_a"
    cfg_a = Settings(
        repo_root=repo_a,
        config_dir=Path(__file__).resolve().parents[1] / "config",
        data_dir=repo_a / "data",
        web_data_dir=repo_a / "web" / "public" / "data" / "v1",
    )

    # 1. Standalone report index compilation needs no DuckDB file at all
    wdir = repo_a / "reports" / "weekly"
    wdir.mkdir(parents=True)
    (wdir / "2026-W50.json").write_text(
        json.dumps({"weekId": "2026-W50", "asOfDate": "2026-12-07", "generatedAt": "2026-12-07T12:00:00Z"}),
        encoding="utf-8",
    )
    (wdir / "2026-W50-Thu.json").write_text(
        json.dumps({"weekId": "2026-W50-Thu", "asOfDate": "2026-12-10", "generatedAt": "2026-12-10T12:00:00Z"}),
        encoding="utf-8",
    )
    payload, n_bytes, out_path = compile_weekly_reports_index_shard(cfg_a)
    assert n_bytes > 0 and out_path.exists()
    assert [r["weekId"] for r in payload["reports"]] == ["2026-W50-Thu", "2026-W50"]

    # 2. Seed a mini DuckDB warehouse, manual BoC CSV, and sync state, then round-trip via mocked R2
    cfg_a.warehouse_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(cfg_a.warehouse_path)) as conn:
        conn.execute("CREATE TABLE probe (id INTEGER, label VARCHAR);")
        conn.execute("INSERT INTO probe VALUES (1, 'econwatch-ok');")
    boc_src = cfg_a.bronze_dir / "manual" / "boc_yield_curves.csv"
    boc_src.parent.mkdir(parents=True, exist_ok=True)
    boc_src.write_text("Date,ZC100YR\n2026-12-08,3.25\n", encoding="utf-8")
    sync_src = cfg_a.repo_root / "data" / ".r2_sync_econwatch-data_v1.json"
    sync_src.write_text(json.dumps({"manifest.json": "abc123"}), encoding="utf-8")

    fake_r2: dict[str, bytes] = {}

    def _fake_upload(
        _cmd: list[str],
        _cwd: Path,
        _bucket: str,
        key: str,
        file_path: Path,
        cache_control: str = "private, no-store",
        content_type: str = "application/json; charset=utf-8",
        max_attempts: int = 3,
    ) -> tuple[str, int]:
        raw = file_path.read_bytes()
        fake_r2[key] = raw
        return key, len(raw)

    def _fake_download(
        _cmd: list[str],
        _cwd: Path,
        _bucket: str,
        key: str,
        out_path: Path,
        *,
        allow_missing: bool = False,
        max_attempts: int = 3,
    ) -> bool:
        if key not in fake_r2:
            if allow_missing:
                return False
            raise RuntimeError(f"missing {key}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(fake_r2[key])
        return True

    monkeypatch.setattr(r2_sync, "_resolve_wrangler_cmd", lambda _root: ["wrangler"])
    monkeypatch.setattr(r2_sync, "_upload_one", _fake_upload)
    monkeypatch.setattr(r2_sync, "_download_one", _fake_download)

    push_res = r2_sync.push_warehouse_to_r2(cfg_a)
    assert len(push_res["objects"]) == 3
    assert "_warehouse/econwatch.duckdb.gz" in fake_r2
    assert "_warehouse/boc_yield_curves.csv.gz" in fake_r2
    assert "_warehouse/r2_sync_state.json" in fake_r2

    repo_b = tmp_path / "repo_b"
    cfg_b = Settings(
        repo_root=repo_b,
        config_dir=Path(__file__).resolve().parents[1] / "config",
        data_dir=repo_b / "data",
        web_data_dir=repo_b / "web" / "public" / "data" / "v1",
    )
    pull_res = r2_sync.pull_warehouse_from_r2(cfg_b)
    assert len(pull_res["objects"]) == 3
    with duckdb.connect(str(cfg_b.warehouse_path), read_only=True) as conn:
        assert conn.execute("SELECT label FROM probe WHERE id = 1").fetchone() == ("econwatch-ok",)
    assert (cfg_b.bronze_dir / "manual" / "boc_yield_curves.csv").read_text("utf-8").endswith("3.25\n")
    assert json.loads((repo_b / "data" / ".r2_sync_econwatch-data_v1.json").read_text("utf-8")) == {
        "manifest.json": "abc123"
    }

    # 3. Verify automatic multi-part chunked upload/reassembly when compressed archive exceeds threshold
    fake_r2.clear()
    chunk_push = r2_sync.push_warehouse_to_r2(
        cfg_a, include_manual=False, max_single_bytes=64, chunk_bytes=64
    )
    assert "_warehouse/econwatch.duckdb.manifest.json" in fake_r2
    assert any(k.endswith(".part000") for k in fake_r2)
    assert len(chunk_push["objects"]) >= 3

    repo_c = tmp_path / "repo_c"
    cfg_c = Settings(
        repo_root=repo_c,
        config_dir=Path(__file__).resolve().parents[1] / "config",
        data_dir=repo_c / "data",
        web_data_dir=repo_c / "web" / "public" / "data" / "v1",
    )
    r2_sync.pull_warehouse_from_r2(cfg_c, include_manual=False)
    with duckdb.connect(str(cfg_c.warehouse_path), read_only=True) as conn:
        assert conn.execute("SELECT label FROM probe WHERE id = 1").fetchone() == ("econwatch-ok",)


def test_yfinance_non_vintage_dedup_and_compaction(temp_settings: Settings) -> None:
    """YFINANCE float jitter is skipped, dividend adjustments overwrite in place, and compaction prunes legacy duplicates."""
    import duckdb

    from econwatch.publish.r2_sync import compact_warehouse_duckdb

    bundle = sync_registry_to_duckdb(temp_settings)
    yf_row = next(r for r in bundle.rows if r.provider == "YFINANCE" and r.is_active)
    row_map = {yf_row.series_uid: yf_row}

    day1 = RawObservation(
        yf_row.series_uid,
        yf_row.canonical_id,
        date(2026, 12, 1),
        "2026-12-01",
        12.979919,
        vintage_date=date(1900, 1, 1),
    )
    day1_jitter = RawObservation(
        yf_row.series_uid,
        yf_row.canonical_id,
        date(2026, 12, 1),
        "2026-12-01",
        12.979920,  # 1e-6 float jitter -> skipped
        vintage_date=date(1900, 1, 1),
    )
    day1_div_adj = RawObservation(
        yf_row.series_uid,
        yf_row.canonical_id,
        date(2026, 12, 1),
        "2026-12-01",
        12.850000,  # Ex-dividend adjustment -> replaces single 1900-01-01 row in place
        vintage_date=date(1900, 1, 1),
    )

    with connect_warehouse(temp_settings, read_only=False) as conn:
        n1, _ = ingest_raw_observations(conn, row_map, [day1], run_id="r1", ingestion_date=date(2026, 12, 2))
        assert n1 == 1
        n2, _ = ingest_raw_observations(conn, row_map, [day1_jitter], run_id="r2", ingestion_date=date(2026, 12, 3))
        assert n2 == 0
        n3, _ = ingest_raw_observations(conn, row_map, [day1_div_adj], run_id="r3", ingestion_date=date(2026, 12, 4))
        assert n3 == 1
        rows = conn.execute(
            "SELECT vintage_date, value_canonical FROM observations WHERE series_uid = ?",
            [yf_row.series_uid],
        ).fetchall()
        assert rows == [(date(1900, 1, 1), 12.85)]

        # Simulate legacy duplicate YFINANCE non-latest vintage and confirm compaction prunes it
        conn.execute(
            """
            INSERT INTO observations (
                series_uid, canonical_id, obs_date, period_label, vintage_date,
                value_raw, value_canonical, is_latest_vintage, is_provisional, quality_status, run_id
            ) VALUES (?, ?, DATE '2026-12-01', '2026-12-01', DATE '2026-12-03', 12.98, 12.98, FALSE, FALSE, 'OK', 'legacy')
            """,
            [yf_row.series_uid, yf_row.canonical_id],
        )

    compacted_path = temp_settings.warehouse_path.with_name("compacted.duckdb")
    compact_warehouse_duckdb(temp_settings.warehouse_path, compacted_path)
    with duckdb.connect(str(compacted_path), read_only=True) as conn:
        c_rows = conn.execute(
            "SELECT vintage_date, value_canonical, is_latest_vintage FROM observations WHERE series_uid = ?",
            [yf_row.series_uid],
        ).fetchall()
        assert c_rows == [(date(1900, 1, 1), 12.85, True)]


def test_national_accounts_qoq_saar_priority_and_release_surprise_alignment(tmp_path: Path) -> None:
    """Quarterly National Accounts default to QOQ_SAAR, annual/monthly fall back to YoY, and GDP surprises align on SAAR."""
    from datetime import timedelta

    import numpy as np

    from econwatch.quality.transforms import compute_transformed_series, refresh_release_events

    # 1. Quarterly QOQ_SAAR computes annualized sequential growth; annual/monthly QOQ_SAAR safely falls back to YoY
    q_vals = np.array([100.0, 101.0, 102.01, 103.0301, 104.060401], dtype=float)
    disp_q, yoy_q, seq_q, unit_q = compute_transformed_series(
        q_vals, frequency="Q", transform="QOQ_SAAR", units="LCU_BN"
    )
    assert unit_q == "% QoQ SAAR"
    assert abs(disp_q[-1] - ((1.01**4 - 1.0) * 100.0)) < 1e-6
    assert abs(seq_q[-1] - disp_q[-1]) < 1e-6
    assert abs(yoy_q[-1] - ((1.01**4 - 1.0) * 100.0)) < 1e-6

    a_vals = np.array([100.0, 103.0, 106.09], dtype=float)
    disp_a, yoy_a, _, unit_a = compute_transformed_series(
        a_vals, frequency="A", transform="QOQ_SAAR", units="USD_BN"
    )
    assert unit_a == "% YoY"
    assert abs(disp_a[-1] - 3.0) < 1e-6
    assert abs(yoy_a[-1] - 3.0) < 1e-6

    # 2. Verify compiled registry assigns QOQ_SAAR to quarterly level National Accounts while preserving annual/native-YoY
    real_repo = Path(__file__).resolve().parents[1]
    cfg = Settings(
        repo_root=tmp_path / "repo",
        config_dir=real_repo / "config",
        data_dir=tmp_path / "data",
        web_data_dir=tmp_path / "web_data",
    )
    bundle = sync_registry_to_duckdb(cfg)
    row_by_key = {(r.country_iso, r.indicator_code, r.priority_rank): r for r in bundle.rows}

    for iso in ("USA", "DEU", "JPN", "GBR", "CAN", "AUS", "FRA", "EA20"):
        r_gdp = row_by_key[(iso, "GDP_REAL", 1)]
        assert r_gdp.frequency == "Q" and r_gdp.transform == "QOQ_SAAR"
    assert row_by_key[("DEU", "GDP_CONSUMPTION_REAL", 1)].transform == "QOQ_SAAR"
    assert row_by_key[("JPN", "GDP_GFCF_REAL", 1)].transform == "QOQ_SAAR"
    # Native-YoY China & Taiwan Real GDP remain LEVEL/PCT
    assert row_by_key[("CHN", "GDP_REAL", 1)].transform == "LEVEL"
    assert row_by_key[("TWN", "GDP_REAL", 1)].transform == "LEVEL"
    # Signed inventory change remains LEVEL
    assert row_by_key[("USA", "GDP_INVENTORIES_REAL", 1)].transform == "LEVEL"

    # 3. Verify refresh_release_events joins DEU.GDP_REAL (QOQ_SAAR) against DEU.GDP_REAL_QOQ_SAAR forecast
    deu_gdp = row_by_key[("DEU", "GDP_REAL", 1)]
    q_dates = [
        date(2023, 3, 31),
        date(2023, 6, 30),
        date(2023, 9, 30),
        date(2023, 12, 31),
        date(2024, 3, 31),
        date(2024, 6, 30),
    ]
    q_levels = [100.0, 100.5, 101.0, 101.5, 102.0, 103.02]  # last quarter = +1.0% q/q => +4.0604% SAAR
    obs = [
        RawObservation(
            series_uid=deu_gdp.series_uid,
            canonical_id="DEU.GDP_REAL",
            obs_date=d,
            period_label=f"{d.year}-Q{(d.month - 1) // 3 + 1}",
            value_raw=v,
            vintage_date=d + timedelta(days=45),
        )
        for d, v in zip(q_dates, q_levels)
    ]
    with connect_warehouse(cfg, read_only=False) as conn:
        ingest_raw_observations(conn, {deu_gdp.series_uid: deu_gdp}, obs, run_id="run-saar")
        # Insert both YoY (2.0%) and QoQ SAAR (3.0604%, se=0.5) pre-release forecasts for 2024-06-30
        conn.execute(
            """
            INSERT INTO forecasts (
                forecast_id, model_run_id, canonical_id, model_family, model_id, model_version,
                origin_date, target_date, target_period_label,
                horizon_steps, horizon_unit, horizon_bucket, target_transform, point_forecast, std_error,
                is_backtest
            ) VALUES
            ('f-yoy', 'mr-1', 'DEU.GDP_REAL', 'ENSEMBLE', 'ENSEMBLE_STACKED', '1.0',
             DATE '2024-07-01', DATE '2024-06-30', '2024-Q2',
             0, 'Q', 'NOWCAST', 'YOY_PCT', 2.0, 0.5, FALSE),
            ('f-saar', 'mr-1', 'DEU.GDP_REAL_QOQ_SAAR', 'ENSEMBLE', 'ENSEMBLE_STACKED', '1.0',
             DATE '2024-07-01', DATE '2024-06-30', '2024-Q2',
             0, 'Q', 'NOWCAST', 'QOQ_SAAR', 3.0604, 0.5, FALSE)
            """
        )
        refresh_release_events(conn)
        ev = conn.execute(
            """
            SELECT actual_transform_value, model_expected_value, surprise_zscore
            FROM release_events
            WHERE canonical_id = 'DEU.GDP_REAL'
            """
        ).fetchone()
    assert ev is not None
    assert abs(ev[0] - 4.06) < 0.01  # actual in % QoQ SAAR
    assert abs(ev[1] - 3.0604) < 1e-4  # matched QOQ_SAAR forecast (NOT 2.0% YoY!)
    assert abs(ev[2] - 2.0) < 0.02  # (4.0604 - 3.0604) / 0.5 = +2.00σ


def test_benchmark_revision_summary_captures_level_vs_growth_divergence() -> None:
    """Historical benchmark revisions surface both prior/latest growth rates and level % diff across 3Q + prior FY."""
    from econwatch.publish.compiler import build_series_revision_summary

    base_v = date(1900, 1, 1)
    v_prev = date(2026, 12, 7)
    v_new = date(2026, 12, 8)

    # Reproduces Japan Dec 2026 benchmark revision: Q3 level revised UP (+0.82%) while QoQ SAAR revised DOWN (-0.10% -> -0.77%)
    obs_vintages = [
        (date(2024, 3, 31), "2024-Q1", base_v, 105.4013),
        (date(2024, 3, 31), "2024-Q1", v_new, 105.9548),
        (date(2024, 6, 30), "2024-Q2", base_v, 105.3285),
        (date(2024, 6, 30), "2024-Q2", v_new, 105.9590),
        (date(2024, 9, 30), "2024-Q3", base_v, 106.2491),
        (date(2024, 9, 30), "2024-Q3", v_new, 106.8325),
        (date(2024, 12, 31), "2024-Q4", base_v, 106.5549),
        (date(2024, 12, 31), "2024-Q4", v_new, 107.1187),
        (date(2025, 3, 31), "2025-Q1", base_v, 107.1117),
        (date(2025, 3, 31), "2025-Q1", v_new, 107.4958),
        (date(2025, 6, 30), "2025-Q2", base_v, 107.3168),
        (date(2025, 6, 30), "2025-Q2", v_new, 108.0893),
        (date(2025, 9, 30), "2025-Q3", base_v, 106.9133),
        (date(2025, 9, 30), "2025-Q3", v_new, 107.8387),
        (date(2025, 12, 31), "2025-Q4", base_v, 107.2034),
        (date(2025, 12, 31), "2025-Q4", v_new, 108.1147),
        (date(2026, 3, 31), "2026-Q1", base_v, 107.7085),
        (date(2026, 3, 31), "2026-Q1", v_new, 108.6511),
        (date(2026, 6, 30), "2026-Q2", base_v, 108.1752),
        (date(2026, 6, 30), "2026-Q2", v_new, 109.2498),
        (date(2026, 9, 30), "2026-Q3", v_prev, 108.1494),
        (date(2026, 9, 30), "2026-Q3", v_new, 109.0383),
    ]

    summary = build_series_revision_summary(
        obs_vintages, frequency="Q", transform="QOQ_SAAR", units="INDEX"
    )
    assert summary is not None
    assert summary["latestVintageDate"] == "2026-12-08"
    assert summary["priorVintageDate"] == "2026-12-07"
    assert summary["hasHistoricalRevision"] is True
    assert summary["historicalPeriodsRevised"] == 10

    rows = summary["rows"]
    assert [r["period"] for r in rows] == ["2026-Q3", "2026-Q2", "2026-Q1", "2025 (FY)"]

    q3, q2, q1, fy25 = rows
    # Q3 level rose +0.82% while QoQ SAAR revised down from -0.10% to -0.77% (-0.68 pp)
    assert q3["growthUnit"] == "% QoQ SAAR"
    assert abs(q3["priorGrowth"] - (-0.10)) <= 0.01
    assert abs(q3["latestGrowth"] - (-0.77)) <= 0.01
    assert q3["growthDelta"] < -0.6
    assert abs(q3["levelPctDiff"] - 0.82) <= 0.02

    # Q2 revised up +0.99% in level and +0.48 pp in QoQ SAAR
    assert q2["growthDelta"] > 0.4
    assert abs(q2["levelPctDiff"] - 0.99) <= 0.02

    # Q1 revised up +0.88% in level
    assert abs(q1["levelPctDiff"] - 0.88) <= 0.02

    # Prior calendar year 2025 (FY) reports YoY annual average growth & level % diff
    assert fy25["kind"] == "prior_year"
    assert fy25["growthUnit"] == "% YoY"
    assert abs(fy25["priorGrowth"] - 1.18) <= 0.02
    assert abs(fy25["latestGrowth"] - 1.33) <= 0.02
    assert abs(fy25["levelPctDiff"] - 0.70) <= 0.02
