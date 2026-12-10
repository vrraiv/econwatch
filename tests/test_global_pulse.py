"""Offline unit & integration tests for Global & Cross-Cutting Indicators."""

from __future__ import annotations

import gzip
import io
from datetime import date, timedelta
from pathlib import Path

import duckdb
import openpyxl
import pytest

from econwatch.db.connection import get_schema_sql
from econwatch.global_pulse.analytics import (
    build_global_backdrop_snapshot,
    compute_series_stats,
    extract_trade_pulse_scalars,
    load_global_series_map,
)
from econwatch.global_pulse.compiler import (
    compile_global_markets_shard,
    compile_global_trade_shard,
)
from econwatch.global_pulse.config import load_global_series_specs
from econwatch.global_pulse.connectors import (
    GlobalObs,
    parse_cpb_wtm_xlsx,
    parse_ecb_ciss_csv,
    parse_fed_fcig_csv,
    parse_nyfed_gscpi_bytes,
    parse_ofr_fsi_csv,
    parse_wb_pink_sheet_xlsx,
)
from econwatch.global_pulse.pipeline import (
    sync_global_series_registry,
    write_global_observations,
)


def _in_memory_db() -> duckdb.DuckDBPyConnection:
    conn = duckdb.connect(":memory:")
    conn.execute(get_schema_sql())
    return conn


def test_config_loads_without_duplicates() -> None:
    specs = load_global_series_specs()
    assert len(specs) >= 130
    keys = [s.series_key for s in specs]
    assert len(keys) == len(set(keys))
    # Verify quarterly BIS and redundant KCFSI are excluded from Phase 1
    assert not any("BIS" in s.provider for s in specs)
    assert not any("KCFSI" in s.series_key for s in specs)


def test_ofr_fsi_csv_parser() -> None:
    specs = load_global_series_specs()
    csv_text = (
        "Date,OFR FSI,Credit,Equity valuation,Safe assets,Funding,Volatility,"
        "United States,Other advanced economies,Emerging markets\n"
        "2026-12-04,-1.20,-0.60,-0.30,-0.20,-0.15,0.05,-0.70,-0.20,-0.30\n"
        "2026-12-07,-1.458,-0.783,-0.354,-0.299,-0.18,0.158,-0.785,-0.231,-0.442\n"
    )
    obs = parse_ofr_fsi_csv(csv_text, specs)
    assert len(obs) == 18
    ofr_latest = [o for o in obs if o.series_key == "OFR_FSI" and o.obs_date == date(2026, 12, 7)]
    assert len(ofr_latest) == 1
    assert ofr_latest[0].value == pytest.approx(-1.458)


def test_ecb_ciss_and_sovciss_csv_parser() -> None:
    specs = load_global_series_specs()
    csv_text = (
        "KEY,FREQ,REF_AREA,TIME_PERIOD,OBS_VALUE\n"
        "CISS.D.U2.Z0Z.4F.EC.SS_CIN.IDX,D,U2,2026-12-08,0.0623\n"
        "CISS.D.US.Z0Z.4F.EC.SS_CIN.IDX,D,US,2026-12-08,0.0811\n"
        "CISS.D.DE.Z0Z.4F.EC.SOV_CIN.IDX,D,DE,2026-12-07,0.0412\n"
    )
    obs = parse_ecb_ciss_csv(csv_text, specs)
    by_key = {o.series_key: o.value for o in obs}
    assert by_key["ECB_CISS_EA20"] == pytest.approx(0.0623)
    assert by_key["ECB_CISS_USA"] == pytest.approx(0.0811)
    assert by_key["ECB_SOVCISS_DEU"] == pytest.approx(0.0412)


def test_fed_fcig_csv_parser() -> None:
    specs = load_global_series_specs()
    csv_text = (
        "date,FCI-G Index (baseline),FFR,10Yr Treasury,Mortgage Rate,BBB,Stock Market,House Prices,Dollar\n"
        "2026-10-30,-0.669,-0.022,-0.003,0.117,-0.016,-0.643,-0.007,-0.095\n"
    )
    obs = parse_fed_fcig_csv(csv_text, "3yr", specs)
    by_key = {o.series_key: o for o in obs}
    assert by_key["FED_FCIG_3YR"].obs_date == date(2026, 10, 31)
    assert by_key["FED_FCIG_3YR"].period_label == "2026-10"
    assert by_key["FED_FCIG_3YR"].value == pytest.approx(-0.669)
    assert by_key["FED_FCIG_3YR_EQ"].value == pytest.approx(-0.643)


def test_cpb_wtm_xlsx_parser_matches_series_codes() -> None:
    specs = load_global_series_specs()
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "trade_out"
    ws.append(["", "CPB WORLD TRADE MONITOR"])
    ws.append(["", "20 November 2026 10:15:57"])
    months = [f"2025m{m:02d}" for m in range(1, 13)] + ["2026m01"]
    ws.append(["", "", "code", "w2021", *months])
    ws.append(["", "World trade", "tgz_w1_qnmi_sn", 21251.8, *[100.0 + i for i in range(13)]])
    ws.append(["", "World exports", "xgz_w1_qnmi_sn", 21240.2, *[101.0 + i for i in range(13)]])
    ws.append(["", "World imports", "mgz_w1_qnmi_sn", 21263.4, *[99.0 + i for i in range(13)]])

    ws2 = wb.create_sheet("inpro_out")
    ws2.append(["", "", "code", "w2021", *months])
    ws2.append(["", "World IP", "ipz_w1_qnmi_sp", 1.0, *[105.0 + i for i in range(13)]])

    buf = io.BytesIO()
    wb.save(buf)
    obs, vintage = parse_cpb_wtm_xlsx(buf.getvalue(), specs)
    assert vintage == "20 November 2026 10:15:57"
    wt = [o for o in obs if o.series_key == "CPB_VOL_WORLD_TRADE"]
    wip = [o for o in obs if o.series_key == "CPB_IP_WORLD"]
    assert len(wt) == 13
    assert len(wip) == 13
    assert wt[-1].period_label == "2026-01"
    assert wt[-1].value == pytest.approx(112.0)


def test_nyfed_gscpi_ooxml_fallback_parser() -> None:
    specs = load_global_series_specs()
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "GSCPI Monthly Data"
    ws.append(["Date", "GSCPI"])
    ws.append([None, None])
    ws.append(["31-Oct-2026", 1.24])
    ws.append(["30-Nov-2026", 1.08])
    buf = io.BytesIO()
    wb.save(buf)
    obs = parse_nyfed_gscpi_bytes(buf.getvalue(), specs)
    assert len(obs) == 2
    assert obs[-1].obs_date == date(2026, 11, 30)
    assert obs[-1].value == pytest.approx(1.08)


def test_wb_pink_sheet_xlsx_parser() -> None:
    specs = load_global_series_specs()
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Monthly Indices"
    for _ in range(5):
        ws.append([None])
    ws.append([None, "Total Index", "Energy", "Non-energy **", None, None])
    ws.append([None, None, None, None, "Agriculture **", "Metals  & Minerals"])
    ws.append([None, None, None, None, None, None])
    ws.append(["2026M10", 149.2, 159.6, 128.1, 119.7, 143.1])
    ws.append(["2026M11", 126.2, 127.7, "…", 116.1, 135.4])

    ws2 = wb.create_sheet("Monthly Prices")
    for _ in range(4):
        ws2.append([None])
    ws2.append([None, "Aluminum", "Urea ", "Liquefied natural gas, Japan"])
    ws2.append([None, "($/mt)", "($/mt)", "($/mmbtu)"])
    ws2.append(["2026M11", 2580.5, 345.0, ".."])

    buf = io.BytesIO()
    wb.save(buf)
    obs = parse_wb_pink_sheet_xlsx(buf.getvalue(), specs)
    by_pair = {(o.series_key, o.period_label): o.value for o in obs}
    assert by_pair[("WB_IDX_TOTAL", "2026-11")] == pytest.approx(126.2)
    assert ("WB_IDX_NON_ENERGY", "2026-11") not in by_pair  # skipped "…"
    assert by_pair[("COMM_ALUMINUM_LME", "2026-11")] == pytest.approx(2580.5)
    assert by_pair[("COMM_UREA_WB", "2026-11")] == pytest.approx(345.0)
    assert ("COMM_LNG_JAPAN", "2026-11") not in by_pair  # skipped ".."


def test_write_semantics_guards_and_append_only() -> None:
    conn = _in_memory_db()
    specs = load_global_series_specs()
    specs_by_key = {s.series_key: s for s in specs}
    sync_global_series_registry(conn, specs)

    # 1. full_replace safety guard: abort if row count drops < 90%
    initial = [
        GlobalObs("NYFED_GSCPI", date(2025, m, 28), f"2025-{m:02d}", float(m) * 0.1)
        for m in range(1, 11)
    ]
    w1, warns1 = write_global_observations(conn, initial, specs_by_key)
    assert w1 == 10 and not warns1

    shrunk = initial[:5]  # 50% drop -> must abort!
    w2, warns2 = write_global_observations(conn, shrunk, specs_by_key)
    assert w2 == 0 and len(warns2) == 1
    cnt = conn.execute(
        "SELECT COUNT(*) FROM global_observations WHERE series_key = 'NYFED_GSCPI'"
    ).fetchone()[0]
    assert cnt == 10

    # 2. append_only preserves historical ICE OAS rows across repeated ingests
    oas_old = [
        GlobalObs("US_IG_OAS", date(2023, 12, 11), "2023-12-11", 110.0),
        GlobalObs("US_IG_OAS", date(2023, 12, 12), "2023-12-12", 112.0),
    ]
    write_global_observations(conn, oas_old, specs_by_key)
    oas_new = [
        GlobalObs("US_IG_OAS", date(2023, 12, 12), "2023-12-12", 999.0),  # ignored by DO NOTHING
        GlobalObs("US_IG_OAS", date(2026, 12, 8), "2026-12-08", 84.0),
    ]
    write_global_observations(conn, oas_new, specs_by_key)
    rows = conn.execute(
        "SELECT obs_date, value FROM global_observations WHERE series_key = 'US_IG_OAS' ORDER BY obs_date"
    ).fetchall()
    assert len(rows) == 3
    assert rows[0] == (date(2023, 12, 11), 110.0)
    assert rows[1] == (date(2023, 12, 12), 112.0)
    assert rows[2] == (date(2026, 12, 8), 84.0)
    conn.close()


def test_analytics_ciss_floor_and_capped_oas_and_cpb_tot(tmp_path: Path) -> None:
    conn = _in_memory_db()
    specs = load_global_series_specs()
    specs_by_key = {s.series_key: s for s in specs}
    sync_global_series_registry(conn, specs)

    obs: list[GlobalObs] = []
    # 12 years of low CISS (0.02..0.05) -> latest 0.06 is 100th percentile but MUST NOT be Stressed due to raw floor!
    start = date(2014, 1, 31)
    for i in range(144):
        d = start + timedelta(days=i * 30)
        obs.append(GlobalObs("ECB_CISS_EA20", d, d.isoformat(), 0.02 + (i / 144.0) * 0.04))

    # 2.5 years of FRED-capped ICE OAS -> historyCapped must be True & regimeLabel None
    oas_start = date(2024, 6, 1)
    for i in range(100):
        d = oas_start + timedelta(days=i * 7)
        obs.append(GlobalObs("US_IG_OAS", d, d.isoformat(), 85.0 + (i % 20)))

    # 18 months of CPB World Trade + Exports/Imports + Prices
    for i in range(18):
        yr = 2025 + (i // 12)
        mo = (i % 12) + 1
        d = date(yr, mo, 28)
        pl = f"{yr:04d}-{mo:02d}"
        obs.append(GlobalObs("CPB_VOL_WORLD_TRADE", d, pl, 100.0 + i * 1.0))
        obs.append(GlobalObs("CPB_PX_WORLD_TRADE", d, pl, 100.0 + i * 0.2))
        obs.append(GlobalObs("CPB_IP_WORLD", d, pl, 100.0 + i * 0.5))
        obs.append(GlobalObs("CPB_VOL_IMP_WLD", d, pl, 100.0 + i * 1.0))
        obs.append(GlobalObs("CPB_VOL_EXP_WLD", d, pl, 100.0 + i * 1.2))
        obs.append(GlobalObs("CPB_PX_IMP_WLD", d, pl, 100.0))
        obs.append(GlobalObs("CPB_PX_EXP_WLD", d, pl, 110.0))

    write_global_observations(conn, obs, specs_by_key)
    smap = load_global_series_map(conn, specs=specs)

    ciss_st = compute_series_stats(smap["ECB_CISS_EA20"])
    assert ciss_st["percentile2000"] == pytest.approx(100.0)
    assert ciss_st["regimeLabel"] == "Calm"  # raw floor < 0.08 prevents false alarm!

    oas_st = compute_series_stats(smap["US_IG_OAS"])
    assert oas_st["historyCapped"] is True
    assert oas_st["regimeLabel"] is None
    assert oas_st["percentile2000"] is None
    assert oas_st["range3yPct"] is not None

    gt_payload, gt_bytes = compile_global_trade_shard(conn, tmp_path, series_map=smap)
    gm_payload, gm_bytes = compile_global_markets_shard(conn, tmp_path, series_map=smap)
    assert gt_bytes < 400 * 1024
    assert len(gzip.compress((tmp_path / "markets" / "global_markets.json").read_bytes())) < 350 * 1024

    wld_row = gt_payload["regions"][0]
    assert wld_row["code"] == "WLD"
    assert wld_row["totIndex"] == pytest.approx(110.0)
    assert wld_row["tradeVol3m3m"] > 0

    snap = build_global_backdrop_snapshot(conn, series_map=smap)
    pulse = extract_trade_pulse_scalars(snap)
    assert pulse is not None
    assert pulse["worldTrade3m3m"] == wld_row["tradeVol3m3m"]
    assert gm_payload["backdrop"]["globalTrade"]["worldTrade3m3m"] == wld_row["tradeVol3m3m"]
    conn.close()
