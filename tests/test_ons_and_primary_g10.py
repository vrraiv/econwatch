"""Unit tests for ONS_DIRECT UK connector and G10 primary national agency mappings."""

from __future__ import annotations

from datetime import date

import httpx
import respx

from econwatch.config import CompiledRegistryRow, Settings
from econwatch.connectors.ons_direct import (
    ONS_BASE_URL,
    ONSDirectConnector,
    parse_ons_timeseries_json,
)


def _make_ons_row(
    indicator_code: str,
    series_id: str,
    frequency: str,
    ons_path: str,
    ons_supplement_path: str | None = None,
) -> CompiledRegistryRow:
    meta: dict[str, object] = {"ons_path": ons_path}
    if ons_supplement_path:
        meta["ons_supplement_path"] = ons_supplement_path
    return CompiledRegistryRow(
        series_uid=f"GBR.{indicator_code}.ONS_DIRECT.{series_id}",
        canonical_id=f"GBR.{indicator_code}",
        country_iso="GBR",
        country_tier="G10",
        indicator_code=indicator_code,
        category="NATIONAL_ACCOUNTS",
        provider="ONS_DIRECT",
        provider_dataset="ONS",
        series_id=series_id,
        priority_rank=1,
        splice_with_series_uid=None,
        frequency=frequency,
        period_alignment="END",
        seasonal_adj="SA",
        needs_pipeline_sa=False,
        units="INDEX",
        currency=None,
        scale_multiplier=1.0,
        transform="YOY_PCT",
        expected_release_lag_days=30,
        staleness_buffer_days=20,
        anomaly_mad_threshold=8.0,
        publication_status="ACTIVE",
        is_active=True,
        metadata_json=meta,
    )


def test_parse_ons_timeseries_json_monthly_and_quarterly() -> None:
    m_payload = {
        "months": [
            {"date": "2026 SEP", "value": "144.2"},
            {"date": "2026 OCT", "value": "144.9"},
            {"date": "2026 BAD", "value": "100.0"},
            {"date": "2026 NOV", "value": ""},
        ]
    }
    assert parse_ons_timeseries_json(m_payload, "M") == {
        date(2026, 9, 30): ("2026-09", 144.2),
        date(2026, 10, 31): ("2026-10", 144.9),
    }

    q_payload = {
        "quarters": [
            {"date": "2026 Q2", "value": "744453"},
            {"date": "2026 Q3", "value": "749999"},
        ]
    }
    assert parse_ons_timeseries_json(q_payload, "Q") == {
        date(2026, 6, 30): ("2026-Q2", 744453.0),
        date(2026, 9, 30): ("2026-Q3", 749999.0),
    }


@respx.mock
def test_ons_connector_picks_newer_pn2_first_estimate_and_falls_back_to_qna() -> None:
    qna_path = "economy/grossdomesticproductgdp/timeseries/abmi/qna"
    pn2_path = "economy/grossdomesticproductgdp/timeseries/abmi/pn2"
    cpi_path = "economy/inflationandpriceindices/timeseries/d7bt/mm23"

    # Case 1: PN2 has Q3 while QNA is still at Q2 -> PN2 single vintage wins
    respx.get(f"{ONS_BASE_URL}/{qna_path}/data").mock(
        return_value=httpx.Response(
            200,
            json={"quarters": [{"date": "2026 Q2", "value": "744453"}]},
        )
    )
    respx.get(f"{ONS_BASE_URL}/{pn2_path}/data").mock(
        return_value=httpx.Response(
            200,
            json={
                "quarters": [
                    {"date": "2026 Q2", "value": "744453"},
                    {"date": "2026 Q3", "value": "749999"},
                ]
            },
        )
    )
    respx.get(f"{ONS_BASE_URL}/{cpi_path}/data").mock(
        return_value=httpx.Response(
            200,
            json={"months": [{"date": "2026 OCT", "value": "144.9"}]},
        )
    )

    connector = ONSDirectConnector(Settings(), min_interval_sec=0.0)
    res = connector.fetch_batch(
        [
            _make_ons_row("GDP_REAL", "ABMI", "Q", qna_path, pn2_path),
            _make_ons_row("CPI_HEADLINE", "D7BT", "M", cpi_path),
        ],
        start_date=date(1995, 1, 1),
    )

    assert not res.failed_uids
    assert len(res.succeeded_uids) == 2
    by_uid: dict[str, dict[date, float]] = {}
    for obs in res.observations:
        by_uid.setdefault(obs.series_uid, {})[obs.obs_date] = obs.value_raw

    assert by_uid["GBR.GDP_REAL.ONS_DIRECT.ABMI"] == {
        date(2026, 6, 30): 744453.0,
        date(2026, 9, 30): 749999.0,
    }
    assert by_uid["GBR.CPI_HEADLINE.ONS_DIRECT.D7BT"] == {
        date(2026, 10, 31): 144.9,
    }


@respx.mock
def test_ons_connector_prefers_qna_once_qna_matches_pn2_quarter() -> None:
    qna_path = "economy/grossdomesticproductgdp/timeseries/abmi/qna"
    pn2_path = "economy/grossdomesticproductgdp/timeseries/abmi/pn2"

    # Once QNA catches up to Q3 with a final revision (750100 vs PN2's 749999), QNA wins
    respx.get(f"{ONS_BASE_URL}/{qna_path}/data").mock(
        return_value=httpx.Response(
            200,
            json={"quarters": [{"date": "2026 Q3", "value": "750100"}]},
        )
    )
    respx.get(f"{ONS_BASE_URL}/{pn2_path}/data").mock(
        return_value=httpx.Response(
            200,
            json={"quarters": [{"date": "2026 Q3", "value": "749999"}]},
        )
    )

    connector = ONSDirectConnector(Settings(), min_interval_sec=0.0)
    res = connector.fetch_batch(
        [_make_ons_row("GDP_REAL", "ABMI", "Q", qna_path, pn2_path)],
        start_date=date(1995, 1, 1),
    )
    assert len(res.observations) == 1
    assert res.observations[0].value_raw == 750100.0


def test_registry_compiles_primary_national_sources_for_can_aus_gbr_and_eurozone() -> None:
    from econwatch.registry import compile_registry

    bundle = compile_registry()
    top_by_canon: dict[str, CompiledRegistryRow] = {}
    for row in sorted(bundle.rows, key=lambda r: r.priority_rank):
        top_by_canon.setdefault(row.canonical_id, row)

    # Canada — STATCAN_WDS Rank 1
    for ind in (
        "GDP_REAL",
        "GDP_NOMINAL",
        "CPI_HEADLINE",
        "CPI_CORE",
        "UNEMPLOYMENT_RATE",
        "EMPLOYMENT_PAYROLLS",
        "RETAIL_SALES",
        "IND_PROD",
        "HOUSING_STARTS_PERMITS",
        "WAGES_HOURLY",
    ):
        assert top_by_canon[f"CAN.{ind}"].provider == "STATCAN_WDS", f"CAN.{ind}"

    # Australia — ABS_DIRECT Rank 1
    for ind in (
        "GDP_REAL",
        "GDP_NOMINAL",
        "CPI_HEADLINE",
        "CPI_CORE",
        "UNEMPLOYMENT_RATE",
        "EMPLOYMENT_PAYROLLS",
        "RETAIL_SALES",
        "WAGES_HOURLY",
    ):
        assert top_by_canon[f"AUS.{ind}"].provider == "ABS_DIRECT", f"AUS.{ind}"

    # UK — ONS_DIRECT Rank 1
    for ind in (
        "GDP_REAL",
        "GDP_NOMINAL",
        "CPI_HEADLINE",
        "CPI_CORE",
        "UNEMPLOYMENT_RATE",
        "EMPLOYMENT_PAYROLLS",
        "WAGES_HOURLY",
        "RETAIL_SALES",
        "IND_PROD",
    ):
        assert top_by_canon[f"GBR.{ind}"].provider == "ONS_DIRECT", f"GBR.{ind}"

    # Euro Area & Members — EUROSTAT_DIRECT Rank 1 (EA21 geo for EA20 LFS/UNRATE/ESI)
    assert top_by_canon["EA20.UNEMPLOYMENT_RATE"].provider == "EUROSTAT_DIRECT"
    assert top_by_canon["EA20.UNEMPLOYMENT_RATE"].metadata_json.get("geo") == "EA21"
    assert top_by_canon["EA20.EMPLOYMENT_PAYROLLS"].provider == "EUROSTAT_DIRECT"
    assert top_by_canon["EA20.EMPLOYMENT_PAYROLLS"].metadata_json.get("geo") == "EA21"
    assert top_by_canon["EA20.OECD_CLI"].provider == "EUROSTAT_DIRECT"
    assert top_by_canon["EA20.OECD_CLI"].metadata_json.get("geo") == "EA21"
    for iso in ("EA20", "DEU", "FRA", "ITA", "ESP", "NLD"):
        assert top_by_canon[f"{iso}.CPI_HEADLINE"].provider == "EUROSTAT_DIRECT"
        assert top_by_canon[f"{iso}.CPI_CORE"].provider == "EUROSTAT_DIRECT"
