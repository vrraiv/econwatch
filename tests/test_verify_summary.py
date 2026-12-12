"""Unit tests for canonical metrics.json export and standalone scripts/verify_summary.py."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

from econwatch.reports.weekly import build_weekly_metrics

REPO_ROOT = Path(__file__).resolve().parents[1]
VERIFIER_SCRIPT = REPO_ROOT / "scripts" / "verify_summary.py"


def _sample_metrics() -> dict[str, Any]:
    return {
        "schemaVersion": "1.0.0",
        "edition": {
            "weekId": "2026-W50-Thu",
            "editionType": "thu",
            "asOfDate": "2026-12-11",
            "generatedAt": "2026-12-11T12:22:23+00:00",
            "windowDays": 4,
            "windowStartDate": "2026-12-07",
            "windowEndDate": "2026-12-11",
        },
        "stats": {
            "releasesCaptured": 618,
            "improvingCount": 209,
            "decliningCount": 246,
            "neutralCount": 163,
            "economiesWithData": 49,
            "g10UpgradedCount": 8,
            "g10DowngradedCount": 11,
        },
        "releases": [
            {
                "canonicalId": "USA.CPI_HEADLINE",
                "countryIso": "USA",
                "countryName": "United States",
                "indicatorCode": "CPI_HEADLINE",
                "indicatorName": "Headline Consumer Price Index",
                "category": "INFLATION_LABOR",
                "period": "2026-11",
                "obsDate": "2026-11-30",
                "releaseDate": "2026-12-10",
                "displayUnit": "% YoY",
                "level": 324.51,
                "actual": 3.73,
                "prior": 4.08,
                "delta": -0.35,
                "deltaBps": None,
                "wowPct": None,
                "momPct": -0.1,
                "qoqSaarPct": None,
                "yoyPct": 3.73,
                "zscore5y": -0.33,
                "percentile10y": 38.2,
                "flags": {"direction": "improving", "isHighlight": True, "isG10": True},
            },
            {
                "canonicalId": "USA.YIELD_10Y",
                "countryIso": "USA",
                "countryName": "United States",
                "indicatorCode": "YIELD_10Y",
                "indicatorName": "10Y Sovereign Bond Yield",
                "category": "MONETARY_MARKETS",
                "period": "2026-12-09",
                "obsDate": "2026-12-09",
                "releaseDate": "2026-12-09",
                "displayUnit": "%",
                "level": 4.92,
                "actual": 4.92,
                "prior": 5.01,
                "delta": -0.09,
                "deltaBps": -9.0,
                "wowPct": None,
                "momPct": None,
                "qoqSaarPct": None,
                "yoyPct": None,
                "zscore5y": 1.25,
                "percentile10y": 89.0,
                "flags": {"direction": "neutral", "isHighlight": True, "isG10": True},
            },
            {
                "canonicalId": "NLD.IND_PROD",
                "countryIso": "NLD",
                "countryName": "Netherlands",
                "indicatorCode": "IND_PROD",
                "indicatorName": "Industrial Production Index",
                "category": "NATIONAL_ACCOUNTS",
                "period": "2026-10",
                "obsDate": "2026-10-31",
                "releaseDate": "2026-12-11",
                "displayUnit": "% YoY",
                "level": 110.4,
                "actual": 10.4,
                "prior": 9.43,
                "delta": 0.97,
                "deltaBps": None,
                "wowPct": None,
                "momPct": 1.2,
                "qoqSaarPct": None,
                "yoyPct": 10.4,
                "zscore5y": 2.47,
                "percentile10y": 95.0,
                "flags": {"direction": "improving", "isHighlight": True, "isG10": True},
            },
            {
                "canonicalId": "ITA.IND_PROD",
                "countryIso": "ITA",
                "countryName": "Italy",
                "indicatorCode": "IND_PROD",
                "indicatorName": "Industrial Production Index",
                "category": "NATIONAL_ACCOUNTS",
                "period": "2026-10",
                "obsDate": "2026-10-31",
                "releaseDate": "2026-12-11",
                "displayUnit": "% YoY",
                "level": 99.1,
                "actual": 1.07,
                "prior": -0.11,
                "delta": 1.18,
                "deltaBps": None,
                "wowPct": None,
                "momPct": 0.6,
                "qoqSaarPct": None,
                "yoyPct": 1.07,
                "zscore5y": 0.72,
                "percentile10y": 64.0,
                "flags": {"direction": "improving", "isHighlight": True, "isG10": True},
            },
        ],
        "forecasts": [
            {
                "countryIso": "USA",
                "countryName": "United States",
                "targetPeriod": "2026-Q4",
                "targetKind": "nowcast",
                "ensembleGdpYoyPct": 2.84,
                "ensembleGdpSaarPct": 2.37,
                "dfmNowcastSaarPct": 3.46,
                "revision45dSaarPp": 0.32,
                "revision45dYoyPp": 0.08,
                "revision30dSaarPp": 0.0,
                "topDriverVariable": "IMPORTS_GOODS_LOG_MOM",
                "topDriverLabel": "Goods Imports",
                "topDriverImpactSaarPp": 0.34,
                "topDriverPeriod": "2026-10",
                "cpiNext4qYoyPct": 2.9,
                "yield10yNext4qPct": 4.92,
                "flags": {"revisionDirection": "upgraded", "isBackcast": False},
            },
            {
                "countryIso": "GBR",
                "countryName": "United Kingdom",
                "targetPeriod": "2026-Q4",
                "targetKind": "nowcast",
                "ensembleGdpYoyPct": 2.42,
                "ensembleGdpSaarPct": 1.92,
                "dfmNowcastSaarPct": 2.73,
                "revision45dSaarPp": 0.64,
                "revision45dYoyPp": 0.16,
                "revision30dSaarPp": 0.19,
                "topDriverVariable": "GDP_QOQ_LOG",
                "topDriverLabel": "Quarterly Real GDP Release",
                "topDriverImpactSaarPp": 0.48,
                "topDriverPeriod": "2026-09",
                "cpiNext4qYoyPct": 3.06,
                "yield10yNext4qPct": 5.25,
                "flags": {"revisionDirection": "upgraded", "isBackcast": False},
            },
        ],
        "globalPulse": {
            "asOfDate": "2026-12-11",
            "regimeFlags": {
                "financialConditions": "Normal",
                "ea20Ciss": "Calm",
                "usNfci": "Normal",
                "baa10y": "Calm",
                "gscpi": "Stressed",
            },
            "series": [
                {
                    "seriesKey": "COMM_BRENT_ICE",
                    "label": "Brent Crude",
                    "date": "2026-12-11",
                    "period": "2026-12-11",
                    "unit": "USD/bbl",
                    "level": 83.33,
                    "wowChg": -4.12,
                    "wowPct": -4.71,
                    "momChg": -12.51,
                    "momPct": -13.05,
                    "qoq3m3mPct": None,
                    "yoyPct": 18.42,
                    "ytdPct": 14.2,
                    "percentile2000": 68.4,
                    "flags": {"regime": None, "isStale": False},
                },
                {
                    "seriesKey": "US_BAA10Y",
                    "label": "Moody's Baa-10Y Spread",
                    "date": "2026-12-10",
                    "period": "2026-12-10",
                    "unit": "bps",
                    "level": 157.0,
                    "wowChg": 2.0,
                    "wowPct": 1.29,
                    "momChg": -5.0,
                    "momPct": -3.09,
                    "qoq3m3mPct": None,
                    "yoyPct": -12.4,
                    "ytdPct": -8.1,
                    "percentile2000": 21.5,
                    "flags": {"regime": "Calm", "isStale": False},
                },
            ],
        },
    }


def _run_cli(
    tmp_path: Path,
    metrics: dict[str, Any],
    draft_md: str,
    extra_args: list[str] | None = None,
) -> tuple[int, dict[str, Any]]:
    metrics_file = tmp_path / "metrics.json"
    draft_file = tmp_path / "draft.md"
    metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    draft_file.write_text(draft_md, encoding="utf-8")

    cmd = [
        sys.executable,
        str(VERIFIER_SCRIPT),
        "--metrics",
        str(metrics_file),
        "--draft",
        str(draft_file),
        *(extra_args or []),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.stdout.strip(), f"Expected JSON on stdout; stderr={proc.stderr}"
    return proc.returncode, json.loads(proc.stdout)


def test_verify_summary_passes_clean_draft(tmp_path: Path) -> None:
    draft = """\
Automated late-week macro tracking update for **2026-W50-Thu** (as of `2026-12-11`).

### What Changed in Official Data
Captured **618 macro prints across 49 economies** over the 4-day window (**209 improving** vs. **246 declining**, 163 neutral):
- **United States (`USA.CPI_HEADLINE`, Nov 2026, Dec 10)**: Headline CPI cooled to **3.73% YoY** (prior 4.08%, **-0.35pp**, z=-0.33).
- **`USA.YIELD_10Y` (Dec 9)**: Eased -9bp to **4.92%**.
- **Europe (`IND_PROD`, Oct 2026, Dec 11)**: **Netherlands** jumped **+10.40% YoY** (+0.97pp, z=+2.47), while **Italy** rebounded to **+1.07% YoY** (prior -0.11%, +1.18pp).
- **Global Pulse (`2026-12-11`)**: Brent crude fell to **$83.33** (**-13.05%** 1M), and Baa-10Y stayed Calm at **157.0 bps**.

### How CORE Forecasts Moved
| Economy | Target | Ensemble (SAAR / YoY) | DFM Nowcast | 45D / 30D Δ (SAAR pp) | Top 45D Driver |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **GBR** | 2026-Q4 | 1.92% / 2.42% | 2.73% | **+0.64** / +0.19 | `GDP_QOQ_LOG` (+0.48pp, 2026-09) |
| **USA** | 2026-Q4 | 2.37% / 2.84% | 3.46% | **+0.32** / 0.00 | `IMPORTS_GOODS_LOG_MOM` (+0.34pp, 2026-10) |
"""
    code, report = _run_cli(tmp_path, _sample_metrics(), draft)
    assert code == 0, f"Unexpected mismatches: {report['mismatches']}"
    assert report["status"] == "pass"
    assert report["summary"]["mismatches"] == 0
    assert report["summary"]["numbersChecked"] >= 20
    assert report["summary"]["datesChecked"] >= 6


def test_verify_summary_flags_deliberate_numeric_mismatch(tmp_path: Path) -> None:
    """Deliberate hallucinated CPI number (4.25% vs canonical 3.73%) must exit 1 and pinpoint the error."""
    draft = """\
### What Changed in Official Data
- **United States (`USA.CPI_HEADLINE`, Nov 2026, Dec 10)**: Headline CPI cooled to **4.25% YoY** (prior 4.08%, **-0.35pp**, z=-0.33).
"""
    code, report = _run_cli(tmp_path, _sample_metrics(), draft)
    assert code == 1
    assert report["status"] == "fail"
    assert report["summary"]["mismatches"] == 1

    err = report["mismatches"][0]
    assert err["line"] == 2
    assert err["kind"] == "percentage"
    assert err["raw"] == "4.25%"
    assert err["parsedValue"] == 4.25
    assert err["entity"] == "release:USA.CPI_HEADLINE"
    assert err["closestCandidate"]["path"] == "releases[USA.CPI_HEADLINE].prior"
    assert abs(err["closestCandidate"]["diff"] - 0.17) < 1e-4


def test_verify_summary_catches_sign_cross_country_and_date_errors(tmp_path: Path) -> None:
    draft = """\
- **United States (`USA.CPI_HEADLINE`, Dec 25)**: Headline CPI moved **+0.35pp** to **3.73% YoY**.
- **Netherlands** jumped **+10.40% YoY**, while **Italy** jumped **+10.40% YoY**.
"""
    code, report = _run_cli(tmp_path, _sample_metrics(), draft)
    assert code == 1
    assert report["status"] == "fail"

    raws = {(m["kind"], m["raw"], m["entity"]) for m in report["mismatches"]}
    assert ("date", "Dec 25", "release:USA.CPI_HEADLINE") in raws
    assert ("percentage", "+0.35pp", "release:USA.CPI_HEADLINE") in raws
    assert ("percentage", "+10.40%", "country:ITA") in raws


def test_verify_summary_ignore_section_skips_external_news_only(tmp_path: Path) -> None:
    draft = """\
### What Changed in Official Data
- **United States (`USA.CPI_HEADLINE`, Nov 2026, Dec 10)**: Headline CPI cooled to **3.73% YoY**.

### What Others Are Saying
- External survey reported Eurozone PMI at 51.9 and FOMC voted 12-0 to raise 25bp on Dec 9.
"""
    code_strict, report_strict = _run_cli(tmp_path, _sample_metrics(), draft)
    assert code_strict == 1
    assert report_strict["summary"]["mismatches"] >= 1

    code_ign, report_ign = _run_cli(
        tmp_path,
        _sample_metrics(),
        draft,
        extra_args=["--ignore-section", "What Others Are Saying"],
    )
    assert code_ign == 0, f"Unexpected mismatches: {report_ign['mismatches']}"
    assert report_ign["status"] == "pass"


def test_build_weekly_metrics_schema_and_rounding() -> None:
    payload = build_weekly_metrics(
        week_id="2026-W50-Thu",
        edition_type="thu",
        as_of_date=date(2026, 12, 11),
        generated_at="2026-12-11T12:22:23+00:00",
        window_days=4,
        stats={"releasesCaptured": 10, "improvingCount": 4, "decliningCount": 5, "neutralCount": 1},
        release_metrics=[],
        forecast_moves=[
            {
                "countryIso": "USA",
                "countryName": "United States",
                "targetPeriod": "2026-Q4",
                "targetKind": "nowcast",
                "ensembleGdpYoy": 2.844,
                "ensembleGdpSaar": 2.366,
                "dfmNowcastSaar": 3.461,
                "revision45dSaarPp": 0.324,
                "revision45dYoyPp": -0.0,
                "revision30dSaarPp": 0.0,
                "topDriverVariable": "IMPORTS_GOODS_LOG_MOM",
                "topDriverLabel": "Goods Imports",
                "topDriverImpactSaarPp": 0.341,
                "topDriverPeriod": "2026-10",
                "cpiNext4qYoy": 2.9,
                "yield10yNext4q": 4.92,
            }
        ],
    )
    serialized = json.dumps(payload, allow_nan=False)
    parsed = json.loads(serialized)
    assert parsed["edition"]["windowStartDate"] == "2026-12-07"
    assert parsed["edition"]["windowEndDate"] == "2026-12-11"
    fc = parsed["forecasts"][0]
    assert fc["ensembleGdpYoyPct"] == 2.84
    assert fc["ensembleGdpSaarPct"] == 2.37
    assert fc["revision45dYoyPp"] == 0.0
    assert fc["flags"]["revisionDirection"] == "upgraded"
    assert fc["flags"]["isBackcast"] is False
