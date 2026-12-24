"""Unit tests for the direct Central Bank Policy Rates connector and parsers."""

from __future__ import annotations

from datetime import date

import httpx
import respx

from econwatch.config import CompiledRegistryRow, Settings
from econwatch.connectors.cb_policy_rates import (
    BANXICO_SIE_URL,
    BCB_SELIC_URL,
    BIS_CBPOL_V2_URL,
    BOC_VALET_V39079_URL,
    BOE_IADB_URL,
    BOK_ECOS_BASE_URL,
    NORGES_BANK_IR_URL,
    RBA_F1_DAILY_URL,
    RBA_F11_MONTHLY_URL,
    RBI_HOME_URL,
    RIKSBANK_SWEA_URL,
    CBPolicyRatesConnector,
    parse_bcb_sgs_json,
    parse_bis_daily_sdmx_json,
    parse_boe_iadb_csv,
    parse_norges_bank_csv,
    parse_rba_csv,
    parse_rbi_policy_repo_html,
    parse_riksbank_json,
)


def _make_row(country_iso: str, series_id: str) -> CompiledRegistryRow:
    return CompiledRegistryRow(
        series_uid=f"{country_iso}.POLICY_RATE.CB_POLICY_RATES.{series_id}",
        canonical_id=f"{country_iso}.POLICY_RATE",
        country_iso=country_iso,
        country_tier="G10",
        indicator_code="POLICY_RATE",
        category="MONETARY_MARKETS",
        provider="CB_POLICY_RATES",
        provider_dataset="DIRECT",
        series_id=series_id,
        priority_rank=1,
        splice_with_series_uid=None,
        frequency="D",
        period_alignment="END",
        seasonal_adj="NA",
        needs_pipeline_sa=False,
        units="PCT",
        currency=None,
        scale_multiplier=1.0,
        transform="LEVEL",
        expected_release_lag_days=2,
        staleness_buffer_days=14,
        anomaly_mad_threshold=8.0,
        publication_status="ACTIVE",
        is_active=True,
        metadata_json={},
    )


def _bis_sdmx_payload(points: list[tuple[str, float]]) -> dict:
    return {
        "data": {
            "dataSets": [
                {
                    "series": {
                        "0:0": {
                            "observations": {str(i): [val] for i, (_, val) in enumerate(points)}
                        }
                    }
                }
            ],
            "structures": [
                {
                    "dimensions": {
                        "observation": [
                            {
                                "id": "TIME_PERIOD",
                                "values": [{"id": dt} for dt, _ in points],
                            }
                        ]
                    }
                }
            ],
        }
    }


def test_parse_boe_iadb_csv() -> None:
    raw = "\ufeffDATE,IUDBEDR\n03 Jan 1995,6.125\n10 Dec 2026,4.00\nbad-date,3.5\n11 Dec 2026,\n"
    pts = parse_boe_iadb_csv(raw)
    assert pts == {date(1995, 1, 3): 6.125, date(2026, 12, 10): 4.0}


def test_parse_rba_csv() -> None:
    raw = (
        "F1 INTEREST RATES AND YIELDS\n"
        "Title,Cash Rate Target,Interbank\n"
        "Series ID,FIRMMCRTD,FIRMMCRI\n"
        "04-Jan-2011,4.75,4.75\n"
        "11-Dec-2026,4.85,4.84\n"
    )
    pts = parse_rba_csv(raw, "FIRMMCRTD")
    assert pts == {date(2011, 1, 4): 4.75, date(2026, 12, 11): 4.85}
    assert parse_rba_csv(raw, "MISSING_ID") == {}


def test_parse_norges_bank_csv() -> None:
    raw = (
        "\ufeffFREQ;INSTRUMENT_TYPE;TENOR;2026-12-09;2026-12-10;2026-12-11\n"
        "B;KPRA;SD;4.5;4.50;\n"
    )
    pts = parse_norges_bank_csv(raw)
    assert pts == {date(2026, 12, 9): 4.5, date(2026, 12, 10): 4.5}


def test_parse_riksbank_json() -> None:
    payload = [
        {"date": "2026-12-10", "value": 2.0},
        {"date": "2026-12-11", "value": "2.00"},
        {"date": "invalid", "value": 1.5},
    ]
    assert parse_riksbank_json(payload) == {
        date(2026, 12, 10): 2.0,
        date(2026, 12, 11): 2.0,
    }


def test_parse_bcb_sgs_json_clamps_future_copom_dates() -> None:
    payload = [
        {"data": "10/12/2026", "valor": "13.75"},
        {"data": "14/12/2026", "valor": "13.75"},
        {"data": "27/01/2027", "valor": "13.75"},
    ]
    pts = parse_bcb_sgs_json(payload, max_date=date(2026, 12, 14))
    assert pts == {
        date(2026, 12, 10): 13.75,
        date(2026, 12, 14): 13.75,
    }


def test_parse_rbi_policy_repo_html() -> None:
    html = (
        "<table><tr><td>Policy Repo Rate</td><td>: 6.00%</td></tr>"
        "<tr><td>Standing Deposit Facility Rate</td><td>: 5.75%</td></tr></table>"
    )
    assert parse_rbi_policy_repo_html(html) == 6.0
    assert parse_rbi_policy_repo_html("<table><tr><td>No match</td></tr></table>") is None
    assert (
        parse_rbi_policy_repo_html("<table><tr><td>Policy Repo Rate</td><td>: 99.0%</td></tr></table>")
        is None
    )


def test_parse_bis_daily_sdmx_json() -> None:
    payload = _bis_sdmx_payload([("2000-01-03", 5.0), ("2026-10-19", 5.5)])
    assert parse_bis_daily_sdmx_json(payload) == {
        date(2000, 1, 3): 5.0,
        date(2026, 10, 19): 5.5,
    }


@respx.mock
def test_fetch_batch_keyless_splicing_and_direct_feeds() -> None:
    # BoC Valet back-spliced with BIS D.CA
    respx.get(f"{BIS_CBPOL_V2_URL}/D.CA").mock(
        return_value=httpx.Response(
            200,
            json=_bis_sdmx_payload([("2005-01-03", 2.5), ("2009-04-21", 0.25)]),
        )
    )
    respx.get(BOC_VALET_V39079_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "observations": [
                    {"d": "2009-04-21", "V39079": {"v": "0.25"}},
                    {"d": "2026-12-10", "V39079": {"v": "2.75"}},
                ]
            },
        )
    )

    # RBI live overlay on BIS D.IN
    respx.get(f"{BIS_CBPOL_V2_URL}/D.IN").mock(
        return_value=httpx.Response(
            200,
            json=_bis_sdmx_payload([("2026-10-19", 5.5)]),
        )
    )
    respx.get(RBI_HOME_URL).mock(
        return_value=httpx.Response(
            200,
            text="<table><tr><td>Policy Repo Rate</td><td>: 6.00%</td></tr></table>",
        )
    )

    # BCB SGS overlay on BIS D.BR with future date clamped
    respx.get(f"{BIS_CBPOL_V2_URL}/D.BR").mock(
        return_value=httpx.Response(
            200,
            json=_bis_sdmx_payload([("2000-01-03", 19.0)]),
        )
    )
    respx.get(BCB_SELIC_URL).mock(
        return_value=httpx.Response(
            200,
            json=[
                {"data": "10/12/2026", "valor": "13.75"},
                {"data": "31/12/2099", "valor": "13.75"},
            ],
        )
    )

    # Direct full-history feeds (BoE, RBA, Norges Bank, Riksbank)
    respx.get(BOE_IADB_URL).mock(
        return_value=httpx.Response(200, text="DATE,IUDBEDR\n10 Dec 2026,4.00\n")
    )
    respx.get(RBA_F11_MONTHLY_URL).mock(
        return_value=httpx.Response(
            200, text="Series ID,FIRMMCRT\n31-Dec-2010,4.75\n31-Jan-2011,4.75\n"
        )
    )
    respx.get(RBA_F1_DAILY_URL).mock(
        return_value=httpx.Response(
            200, text="Series ID,FIRMMCRTD\n04-Jan-2011,4.75\n11-Dec-2026,4.85\n"
        )
    )
    respx.get(NORGES_BANK_IR_URL).mock(
        return_value=httpx.Response(200, text="FREQ;2026-12-10\nB;4.50\n")
    )
    respx.get(f"{RIKSBANK_SWEA_URL}/1995-01-01").mock(
        return_value=httpx.Response(200, json=[{"date": "2026-12-11", "value": 2.0}])
    )

    settings = Settings(bok_api_key=None, banxico_token=None)
    connector = CBPolicyRatesConnector(settings)
    rows = [
        _make_row("CAN", "BOC_TARGET"),
        _make_row("IND", "RBI_POLICY_REPO"),
        _make_row("BRA", "BCB_SELIC_TARGET"),
        _make_row("GBR", "BOE_BANK_RATE"),
        _make_row("AUS", "RBA_CASH_RATE"),
        _make_row("NOR", "NORGES_KEY_RATE"),
        _make_row("SWE", "RIKSBANK_POLICY_RATE"),
        _make_row("KOR", "BOK_BASE_RATE"),
        _make_row("MEX", "BANXICO_TARGET"),
    ]

    result = connector.fetch_batch(rows, start_date=date(1995, 1, 1))
    assert len(result.succeeded_uids) == 7
    assert set(result.failed_uids) == {
        "KOR.POLICY_RATE.CB_POLICY_RATES.BOK_BASE_RATE",
        "MEX.POLICY_RATE.CB_POLICY_RATES.BANXICO_TARGET",
    }

    by_uid: dict[str, dict[date, float]] = {}
    for obs in result.observations:
        by_uid.setdefault(obs.series_uid, {})[obs.obs_date] = obs.value_raw

    assert by_uid["CAN.POLICY_RATE.CB_POLICY_RATES.BOC_TARGET"] == {
        date(2005, 1, 3): 2.5,
        date(2009, 4, 21): 0.25,
        date(2026, 12, 10): 2.75,
    }
    ind_pts = by_uid["IND.POLICY_RATE.CB_POLICY_RATES.RBI_POLICY_REPO"]
    assert ind_pts[date(2026, 10, 19)] == 5.5
    assert ind_pts[date.today()] == 6.0

    bra_pts = by_uid["BRA.POLICY_RATE.CB_POLICY_RATES.BCB_SELIC_TARGET"]
    assert date(2099, 12, 31) not in bra_pts
    assert bra_pts == {date(2000, 1, 3): 19.0, date(2026, 12, 10): 13.75}

    assert by_uid["AUS.POLICY_RATE.CB_POLICY_RATES.RBA_CASH_RATE"] == {
        date(2010, 12, 31): 4.75,
        date(2011, 1, 4): 4.75,
        date(2026, 12, 11): 4.85,
    }


@respx.mock
def test_fetch_batch_optional_key_feeds_when_configured() -> None:
    respx.get(f"{BIS_CBPOL_V2_URL}/D.KR").mock(
        return_value=httpx.Response(200, json=_bis_sdmx_payload([("2010-01-04", 2.0)]))
    )
    respx.get(url__startswith=f"{BOK_ECOS_BASE_URL}/test-bok-key/").mock(
        return_value=httpx.Response(
            200,
            json={
                "StatisticSearch": {
                    "row": [{"TIME": "20261211", "DATA_VALUE": "3.00"}]
                }
            },
        )
    )

    respx.get(f"{BIS_CBPOL_V2_URL}/D.MX").mock(
        return_value=httpx.Response(200, json=_bis_sdmx_payload([("2010-01-04", 4.5)]))
    )
    respx.get(url__startswith=f"{BANXICO_SIE_URL}/").mock(
        return_value=httpx.Response(
            200,
            json={
                "bmx": {
                    "series": [
                        {"datos": [{"fecha": "11/12/2026", "dato": "6.25"}]}
                    ]
                }
            },
        )
    )

    settings = Settings(bok_api_key="test-bok-key", banxico_token="test-bmx-token")
    connector = CBPolicyRatesConnector(settings)
    result = connector.fetch_batch(
        [_make_row("KOR", "BOK_BASE_RATE"), _make_row("MEX", "BANXICO_TARGET")],
        start_date=date(1995, 1, 1),
    )

    assert not result.failed_uids
    assert len(result.succeeded_uids) == 2
    by_uid: dict[str, dict[date, float]] = {}
    for obs in result.observations:
        by_uid.setdefault(obs.series_uid, {})[obs.obs_date] = obs.value_raw

    assert by_uid["KOR.POLICY_RATE.CB_POLICY_RATES.BOK_BASE_RATE"] == {
        date(2010, 1, 4): 2.0,
        date(2026, 12, 11): 3.0,
    }
    assert by_uid["MEX.POLICY_RATE.CB_POLICY_RATES.BANXICO_TARGET"] == {
        date(2010, 1, 4): 4.5,
        date(2026, 12, 11): 6.25,
    }


def test_registry_compiles_direct_policy_rates_and_daily_bis_fallbacks() -> None:
    from econwatch.registry import compile_registry

    bundle = compile_registry()
    by_country: dict[str, list[CompiledRegistryRow]] = {}
    for row in bundle.rows:
        if row.indicator_code == "POLICY_RATE":
            by_country.setdefault(row.country_iso, []).append(row)

    # Direct keyless CB overrides at Rank 1, BIS D.* at Rank 2, BIS M.* at Rank 3
    for iso, expected_id in [
        ("CAN", "BOC_TARGET"),
        ("GBR", "BOE_BANK_RATE"),
        ("AUS", "RBA_CASH_RATE"),
        ("NOR", "NORGES_KEY_RATE"),
        ("SWE", "RIKSBANK_POLICY_RATE"),
        ("BRA", "BCB_SELIC_TARGET"),
        ("IND", "RBI_POLICY_REPO"),
        ("KOR", "BOK_BASE_RATE"),
        ("MEX", "BANXICO_TARGET"),
    ]:
        rows = sorted(by_country[iso], key=lambda r: r.priority_rank)
        assert rows[0].provider == "CB_POLICY_RATES"
        assert rows[0].series_id == expected_id
        assert rows[0].priority_rank == 1
        assert rows[1].provider == "BIS_SDMX"
        assert rows[1].series_id.startswith("D.")
        assert rows[1].priority_rank == 2
        assert rows[2].provider == "BIS_SDMX"
        assert rows[2].series_id.startswith("M.")
        assert rows[2].priority_rank == 3

    # Eurozone members all use FRED ECBDFR at Rank 1, BIS D.XM at Rank 2
    for ez in ("EA20", "DEU", "FRA", "ITA", "ESP", "NLD", "BEL", "AUT", "IRL", "FIN", "PRT"):
        rows = sorted(by_country[ez], key=lambda r: r.priority_rank)
        assert rows[0].provider == "FRED"
        assert rows[0].series_id == "ECBDFR"
        assert rows[0].priority_rank == 1
        assert rows[1].provider == "BIS_SDMX"
        assert rows[1].series_id == "D.XM"

    # BIS-only countries use BIS D.* at Rank 1 and BIS M.* at Rank 2
    for iso in ("JPN", "CHE", "NZL", "CHN", "IDN", "TUR", "ZAF", "PER"):
        rows = sorted(by_country[iso], key=lambda r: r.priority_rank)
        assert rows[0].provider == "BIS_SDMX"
        assert rows[0].series_id.startswith("D.")
        assert rows[0].priority_rank == 1


@respx.mock
def test_bis_503_outage_and_rbi_418_waf_do_not_block_direct_cb_rates(monkeypatch) -> None:
    """When stats.bis.org returns 503 and rbi.org.in returns 418, direct BoC/BCB/RBI feeds still succeed."""
    from types import SimpleNamespace

    from curl_cffi import requests as curl_requests

    for code in ("CA", "BR", "IN"):
        respx.get(f"{BIS_CBPOL_V2_URL}/D.{code}").mock(
            return_value=httpx.Response(503, text="Application is not available")
        )
    respx.get(BOC_VALET_V39079_URL).mock(
        return_value=httpx.Response(
            200,
            json={"observations": [{"d": "2026-12-23", "V39079": {"v": "2.75"}}]},
        )
    )
    respx.get(BCB_SELIC_URL).mock(
        return_value=httpx.Response(
            200,
            json=[{"data": "23/12/2026", "valor": "13.75"}],
        )
    )
    respx.get(RBI_HOME_URL).mock(return_value=httpx.Response(418, text="WAF challenge"))
    monkeypatch.setattr(
        curl_requests,
        "get",
        lambda *args, **kwargs: SimpleNamespace(
            status_code=200,
            text="<table><tr><td>Policy Repo Rate</td><td>: 6.00%</td></tr></table>",
        ),
    )

    connector = CBPolicyRatesConnector(Settings(bok_api_key=None, banxico_token=None))
    result = connector.fetch_batch(
        [
            _make_row("CAN", "BOC_TARGET"),
            _make_row("BRA", "BCB_SELIC_TARGET"),
            _make_row("IND", "RBI_POLICY_REPO"),
        ],
        start_date=date(1995, 1, 1),
    )
    assert not result.failed_uids
    assert len(result.succeeded_uids) == 3


def test_optional_cb_keys_and_derived_dependency_gating_and_equity_tickers() -> None:
    from econwatch.connectors.cb_policy_rates import has_required_cb_credentials
    from econwatch.pipeline import _derived_depends_on
    from econwatch.registry import compile_registry

    bundle = compile_registry()
    cfg_no_keys = Settings(bok_api_key=None, banxico_token=None)
    cfg_with_keys = Settings(bok_api_key="k1", banxico_token="k2")

    cb_rows = [r for r in bundle.rows if r.provider == "CB_POLICY_RATES" and r.is_active]
    assert len(cb_rows) == 9
    assert len([r for r in cb_rows if has_required_cb_credentials(r, cfg_no_keys)]) == 7
    assert len([r for r in cb_rows if has_required_cb_credentials(r, cfg_with_keys)]) == 9

    # DERIVED series never trigger on pure market or policy-rate runs
    derived_rows = [r for r in bundle.rows if r.provider == "DERIVED" and r.is_active]
    market_cids = {
        r.canonical_id
        for r in bundle.rows
        if r.provider in {"YFINANCE", "CB_POLICY_RATES"} and r.is_active
    }
    assert not any(_derived_depends_on(d, market_cids) for d in derived_rows)
    assert any(_derived_depends_on(d, {"DEU.GDP_GFCF_REAL"}) for d in derived_rows)

    # Dead YFINANCE tickers are retired/replaced by live feeds
    active_yf_ids = {
        r.series_id
        for r in bundle.rows
        if r.provider == "YFINANCE" and r.is_active and r.publication_status == "ACTIVE"
    }
    for dead in ("^OSEAX", "GXG", "PGAL", "^PX", "^BETI.RO", "EGPT", "NGE"):
        assert dead not in active_yf_ids
    for live in ("OBX.OL", "COLO", "TVBETETF.RO", "PSI20.LS"):
        assert live in active_yf_ids

    cze_eq = [
        r for r in bundle.rows if r.canonical_id == "CZE.EQUITY_INDEX" and r.is_active
    ]
    assert len(cze_eq) == 1
    assert cze_eq[0].provider == "OECD_DIRECT"
    assert cze_eq[0].series_id == "CZE.M.SHARE.IX._Z._Z._Z._Z.N"

