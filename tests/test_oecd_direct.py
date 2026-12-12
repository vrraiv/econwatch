"""Unit tests for OECDDirectConnector (SDMX batching, headers, delimiter sniffing, 429, contentconstraint)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import httpx
import respx

from econwatch.config import CompiledRegistryRow, Settings
from econwatch.connectors.oecd_direct import (
    OECD_SDMX_CONSTRAINT_URL,
    OECD_SDMX_DATA_URL,
    SDMX_CSV_ACCEPT,
    OECDDirectConnector,
    build_dataflow_batches,
    parse_retry_after,
    sniff_sdmx_csv_delimiter,
)
from econwatch.db.connection import get_schema_sql
from econwatch.pipeline import ingest_raw_observations


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(repo_root=tmp_path, data_dir=tmp_path / "data")


def _row(
    *,
    uid: str,
    cid: str,
    iso: str,
    ind: str,
    dataset: str,
    series_id: str,
    freq: str = "Q",
) -> CompiledRegistryRow:
    return CompiledRegistryRow(
        series_uid=uid,
        canonical_id=cid,
        country_iso=iso,
        country_tier="G10",
        indicator_code=ind,
        category="NATIONAL_ACCOUNTS",
        provider="OECD_DIRECT",
        provider_dataset=dataset,
        series_id=series_id,
        priority_rank=1,
        splice_with_series_uid=None,
        frequency=freq,
        period_alignment="END",
        seasonal_adj="SA",
        needs_pipeline_sa=False,
        units="INDEX",
        currency=None,
        scale_multiplier=1.0,
        transform="QOQ_SAAR",
        expected_release_lag_days=60,
        staleness_buffer_days=30,
        anomaly_mad_threshold=8.0,
        publication_status="ACTIVE",
        is_active=True,
        metadata_json={},
    )


def test_sniff_sdmx_csv_delimiter_handles_comma_and_localized_semicolon() -> None:
    assert sniff_sdmx_csv_delimiter("DATAFLOW,REF_AREA,TIME_PERIOD,OBS_VALUE\n") == ","
    assert sniff_sdmx_csv_delimiter("DATAFLOW;REF_AREA;TIME_PERIOD;OBS_VALUE\n") == ";"
    assert sniff_sdmx_csv_delimiter("STRUCTURE[1.0];STRUCTURE_ID;ACTION;REF_AREA\n") == ";"
    assert sniff_sdmx_csv_delimiter("\ufeffSTRUCTURE,STRUCTURE_ID,ACTION,REF_AREA\n") == ","


def test_parse_retry_after_delta_and_http_date() -> None:
    assert parse_retry_after("15") == 15.0
    assert parse_retry_after("3600") == 3600.0
    assert parse_retry_after("") is None
    assert parse_retry_after(None) is None


def test_build_dataflow_batches_combines_multidim_and_isolates_wildcard_masks() -> None:
    rows = [
        _row(
            uid="u1",
            cid="AUS.GDP_REAL",
            iso="AUS",
            ind="GDP_REAL",
            dataset="OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA",
            series_id="Q.Y.AUS.S1.S1.B1GQ._Z._Z._Z.IX.LR.N.T0102",
        ),
        _row(
            uid="u2",
            cid="CAN.GDP_NOMINAL",
            iso="CAN",
            ind="GDP_NOMINAL",
            dataset="OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA",
            series_id="Q.Y.CAN.S1.S1.B1GQ._Z._Z._Z.XDC.V.N.T0102",
        ),
        _row(
            uid="u3",
            cid="CHN.GDP_NOMINAL",
            iso="CHN",
            ind="GDP_NOMINAL",
            dataset="OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA",
            series_id="Q.N.CHN.S1.S1.B1GQ._Z._Z._Z.XDC.V.N.T0102..CNY",
        ),
    ]
    batches = build_dataflow_batches(rows)
    assert len(batches) == 2  # 13-dim group + 15-dim CHN group
    keys = {key for _, key, _ in batches}
    assert "Q.Y.AUS+CAN.S1.S1.B1GQ._Z._Z._Z.IX+XDC.LR+V.N.T0102" in keys
    assert "Q.N.CHN.S1.S1.B1GQ._Z._Z._Z.XDC.V.N.T0102..CNY" in keys


@respx.mock
def test_oecd_connector_spec_headers_semicolon_csv_and_cartesian_filtering(tmp_path: Path) -> None:
    """Verifies standard Accept/Language/DataOnly headers, `;` delimiter, legacy CHN dims, and Cartesian filtering."""
    ds = "OECD.SDD.STES,DSD_STES@DF_FINMARK"
    r_irlt = _row(
        uid="u_irlt",
        cid="DEU.YIELD_10Y",
        iso="DEU",
        ind="YIELD_10Y",
        dataset=ds,
        series_id="DEU.M.IRLT.PA._Z._Z._Z._Z.N",
        freq="M",
    )
    r_ir3 = _row(
        uid="u_ir3",
        cid="USA.RATE_3M_INTERBANK",
        iso="USA",
        ind="RATE_3M_INTERBANK",
        dataset=ds,
        series_id="USA.M.IR3TIB.PA._Z._Z._Z._Z.N",
        freq="M",
    )

    # Semicolon-delimited SDMX-CSV response including Cartesian extra (DEU.IR3TIB) that MUST be ignored
    csv_body = (
        "DATAFLOW;REF_AREA;FREQ;MEASURE;UNIT_MEASURE;ACTIVITY;ADJUSTMENT;TRANSFORMATION;TIME_HORIZ;METHODOLOGY;TIME_PERIOD;OBS_VALUE\n"
        "OECD.SDD.STES:DSD_STES@DF_FINMARK(4.0);DEU;M;IRLT;PA;_Z;_Z;_Z;_Z;N;2026-10;2.35\n"
        "OECD.SDD.STES:DSD_STES@DF_FINMARK(4.0);DEU;M;IR3TIB;PA;_Z;_Z;_Z;_Z;N;2026-10;3.10\n"
        "OECD.SDD.STES:DSD_STES@DF_FINMARK(4.0);USA;M;IR3TIB;PA;_Z;_Z;_Z;_Z;N;2026-10;4.45\n"
    )
    expected_url = f"{OECD_SDMX_DATA_URL}/{ds},/DEU+USA.M.IR3TIB+IRLT.PA._Z._Z._Z._Z.N"
    route = respx.get(expected_url).mock(
        return_value=httpx.Response(200, text=csv_body, headers={"Content-Type": SDMX_CSV_ACCEPT})
    )

    connector = OECDDirectConnector(_make_settings(tmp_path), min_interval_sec=0.0, use_content_constraint=False)
    res = connector.fetch_batch([r_irlt, r_ir3], start_date=date(2026, 1, 1))

    assert route.called
    req = route.calls[0].request
    assert req.headers["accept"] == SDMX_CSV_ACCEPT
    assert req.headers["accept-language"] == "en"
    assert "gzip" in req.headers["accept-encoding"]
    assert dict(req.url.params) == {"startPeriod": "2026-01", "detail": "DataOnly"}

    assert res.http_requests_count == 1
    assert res.succeeded_uids == {"u_irlt", "u_ir3"}
    assert len(res.observations) == 2
    by_uid = {o.series_uid: o.value_raw for o in res.observations}
    assert by_uid == {"u_irlt": 2.35, "u_ir3": 4.45}


@respx.mock
def test_oecd_connector_429_long_retry_after_short_circuits(tmp_path: Path) -> None:
    """HTTP 429 with hourly Retry-After aborts remaining dataflows instead of hammering retries."""
    r1 = _row(
        uid="u1",
        cid="USA.OECD_CLI",
        iso="USA",
        ind="OECD_CLI",
        dataset="OECD.SDD.STES,DSD_STES@DF_CLI",
        series_id="USA.M.LI.IX._Z.AA.IX._Z.H",
        freq="M",
    )
    r2 = _row(
        uid="u2",
        cid="USA.PMI_MFG_SURVEY",
        iso="USA",
        ind="PMI_MFG_SURVEY",
        dataset="OECD.SDD.STES,DSD_STES@DF_BTS",
        series_id="USA.M.BCICP.PB.C.Y._Z._Z.N",
        freq="M",
    )
    route1 = respx.get(f"{OECD_SDMX_DATA_URL}/OECD.SDD.STES,DSD_STES@DF_CLI,/USA.M.LI.IX._Z.AA.IX._Z.H").mock(
        return_value=httpx.Response(429, headers={"Retry-After": "1800"})
    )
    route2 = respx.get(f"{OECD_SDMX_DATA_URL}/OECD.SDD.STES,DSD_STES@DF_BTS,/USA.M.BCICP.PB.C.Y._Z._Z.N").mock(
        return_value=httpx.Response(200, text="")
    )

    connector = OECDDirectConnector(_make_settings(tmp_path), min_interval_sec=0.0, use_content_constraint=False)
    res = connector.fetch_batch([r1, r2], start_date=date(2026, 1, 1))

    assert route1.call_count == 1  # did NOT retry 4x on 1800s Retry-After
    assert not route2.called  # short-circuited remaining dataflows
    assert not res.succeeded_uids
    assert set(res.failed_uids.keys()) == {"u1", "u2"}
    assert "429" in res.failed_uids["u1"]


@respx.mock
def test_oecd_contentconstraint_skips_unchanged_dataflow_and_refetches_on_update(tmp_path: Path) -> None:
    """First sync downloads CSV; second sync with same validFrom skips download; new validFrom re-downloads."""
    cfg = _make_settings(tmp_path)
    db = duckdb.connect(":memory:")
    db.execute(get_schema_sql())

    ds = "OECD.SDD.STES,DSD_STES@DF_CLI"
    row = _row(
        uid="u_cli_usa",
        cid="USA.OECD_CLI",
        iso="USA",
        ind="OECD_CLI",
        dataset=ds,
        series_id="USA.M.LI.IX._Z.AA.IX._Z.H",
        freq="M",
    )

    cc_url = f"{OECD_SDMX_CONSTRAINT_URL}/OECD.SDD.STES/CR_A_DSD_STES@DF_CLI"
    data_url = f"{OECD_SDMX_DATA_URL}/{ds},/USA.M.LI.IX._Z.AA.IX._Z.H"
    csv_v1 = (
        "DATAFLOW,REF_AREA,FREQ,MEASURE,UNIT_MEASURE,ACTIVITY,ADJUSTMENT,TRANSFORMATION,TIME_HORIZ,METHODOLOGY,TIME_PERIOD,OBS_VALUE\n"
        "OECD.SDD.STES:DSD_STES@DF_CLI(4.1),USA,M,LI,IX,_Z,AA,IX,_Z,H,2026-10,100.25\n"
    )
    csv_v2 = (
        "DATAFLOW,REF_AREA,FREQ,MEASURE,UNIT_MEASURE,ACTIVITY,ADJUSTMENT,TRANSFORMATION,TIME_HORIZ,METHODOLOGY,TIME_PERIOD,OBS_VALUE\n"
        "OECD.SDD.STES:DSD_STES@DF_CLI(4.1),USA,M,LI,IX,_Z,AA,IX,_Z,H,2026-10,100.25\n"
        "OECD.SDD.STES:DSD_STES@DF_CLI(4.1),USA,M,LI,IX,_Z,AA,IX,_Z,H,2026-11,100.60\n"
    )

    cc_route = respx.get(cc_url).mock(
        side_effect=[
            httpx.Response(200, json={"data": {"contentConstraints": [{"validFrom": "2026-12-07T10:55:56Z"}]}}),
            httpx.Response(200, json={"data": {"contentConstraints": [{"validFrom": "2026-12-07T10:55:56Z"}]}}),
            httpx.Response(200, json={"data": {"contentConstraints": [{"validFrom": "2026-12-14T10:55:56Z"}]}}),
        ]
    )
    data_route = respx.get(data_url).mock(
        side_effect=[
            httpx.Response(200, text=csv_v1),
            httpx.Response(200, text=csv_v2),
        ]
    )

    connector = OECDDirectConnector(cfg, min_interval_sec=0.0, use_content_constraint=True)

    # Pass 1: Cold DB -> checks contentconstraint + downloads CSV v1 + commits sync state
    connector.set_sync_context(db, force_refresh=False)
    res1 = connector.fetch_batch([row], start_date=date(2026, 1, 1))
    ingest_raw_observations(db, {row.series_uid: row}, res1.observations, run_id="r1")
    connector.commit_sync_state()
    assert data_route.call_count == 1
    assert len(res1.observations) == 1

    # Pass 2: Same validFrom -> skips data download completely, marks UID intact
    connector.set_sync_context(db, force_refresh=False)
    res2 = connector.fetch_batch([row], start_date=date(2026, 1, 1))
    assert data_route.call_count == 1  # unchanged! 0 data downloads burned
    assert res2.observations == []
    assert res2.succeeded_uids == {"u_cli_usa"}

    # Pass 3: New validFrom -> triggers fresh data download (CSV v2)
    connector.set_sync_context(db, force_refresh=False)
    res3 = connector.fetch_batch([row], start_date=date(2026, 1, 1))
    assert cc_route.call_count == 3
    assert data_route.call_count == 2
    assert len(res3.observations) == 2
    db.close()
