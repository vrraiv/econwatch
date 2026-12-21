"""Unit tests for headless Gemini 4 Neon weekly report enrichment and verification loop."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import respx

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from enrich_weekly_report import (
    GEMINI_API_BASE,
    _extract_response_text,
    enrich_and_verify,
    is_redirect_url,
    is_valid_canonical_url,
)


def _sample_metrics() -> dict:
    return {
        "schemaVersion": "1.0.0",
        "edition": {
            "weekId": "2026-W51",
            "editionType": "mon",
            "asOfDate": "2026-12-16",
            "generatedAt": "2026-12-16T12:16:05+00:00",
            "windowDays": 7,
            "windowStartDate": "2026-12-09",
            "windowEndDate": "2026-12-16",
        },
        "stats": {
            "releasesCaptured": 208,
            "improvingCount": 79,
            "decliningCount": 71,
            "neutralCount": 58,
            "economiesWithData": 39,
            "g10UpgradedCount": 9,
            "g10DowngradedCount": 8,
        },
        "releases": [
            {
                "canonicalId": "GBR.CPI_HEADLINE",
                "countryIso": "GBR",
                "countryName": "United Kingdom",
                "indicatorCode": "CPI_HEADLINE",
                "indicatorName": "Headline CPI",
                "category": "INFLATION_LABOR",
                "period": "2026-11",
                "obsDate": "2026-11-30",
                "releaseDate": "2026-12-16",
                "displayUnit": "% YoY",
                "level": 144.5,
                "actual": 3.58,
                "prior": 3.65,
                "delta": -0.06,
                "deltaBps": None,
                "wowPct": None,
                "momPct": -0.28,
                "qoqSaarPct": None,
                "yoyPct": 3.58,
                "zscore5y": -0.52,
                "percentile10y": 73.3,
                "flags": {"direction": "improving", "isHighlight": True, "isG10": True},
            }
        ],
        "forecasts": [
            {
                "countryIso": "EA20",
                "countryName": "Euro Area",
                "targetPeriod": "2026-Q4",
                "targetKind": "NOWCAST",
                "ensembleGdpYoyPct": 1.35,
                "ensembleGdpSaarPct": 1.04,
                "dfmNowcastSaarPct": 1.12,
                "revision45dSaarPp": 0.56,
                "revision45dYoyPp": 0.12,
                "revision30dSaarPp": 0.14,
                "topDriverVariable": "IND_PROD_LOG_MOM",
                "topDriverLabel": "Industrial Production",
                "topDriverImpactSaarPp": 0.14,
                "topDriverPeriod": "2026-10",
                "cpiNext4qYoyPct": 2.15,
                "yield10yNext4qPct": 3.85,
                "flags": {"isG10": True, "isNativeYoy": False},
            }
        ],
        "globalPulse": {"asOfDate": "2026-12-16", "regimeFlags": {}, "series": []},
    }


def _sample_report() -> dict:
    return {
        "weekId": "2026-W51",
        "asOfDate": "2026-12-16",
        "windowDays": 7,
        "newsScan": [],
    }


def _gemini_response(text: str, *, chunks: list[dict] | None = None, thought: str | None = None) -> dict:
    parts: list[dict] = []
    if thought:
        parts.append({"text": thought, "thought": True})
    parts.append({"text": text})
    cand: dict = {"content": {"parts": parts}}
    if chunks is not None:
        cand["groundingMetadata"] = {"groundingChunks": chunks}
    return {"candidates": [cand]}


def test_url_classification_and_thought_filtering() -> None:
    assert is_redirect_url(
        "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQ123"
    )
    assert is_redirect_url("https://www.google.com/url?q=https://example.com")
    assert not is_redirect_url("https://www.federalreserve.gov/newsevents/pressreleases/monetary20261209a.htm")
    assert is_valid_canonical_url("https://www.ons.gov.uk/economy/inflation")
    assert not is_valid_canonical_url(
        "https://vertexaisearch.cloud.google.com/grounding-api-redirect/abc"
    )

    payload = _gemini_response("Final answer", thought="Internal chain of thought")
    assert _extract_response_text(payload) == "Final answer"


@respx.mock
def test_enrich_and_verify_resolves_redirects_and_repairs_numeric_mismatch(tmp_path: Path) -> None:
    report_path = tmp_path / "2026-W51.json"
    metrics_path = tmp_path / "metrics_2026-W51.json"
    draft_path = tmp_path / "draft.md"
    report_path.write_text(json.dumps(_sample_report()), encoding="utf-8")
    metrics_path.write_text(json.dumps(_sample_metrics()), encoding="utf-8")

    redirect_url = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/ABC123"
    canonical_url = "https://www.ons.gov.uk/economy/inflation/nov2026"

    # Redirect resolution
    respx.head(redirect_url).mock(
        return_value=httpx.Response(302, headers={"Location": canonical_url})
    )
    respx.head(canonical_url).mock(return_value=httpx.Response(200))

    news_json = json.dumps(
        [
            {
                "headline": "UK November CPI Eases Ahead of BoE Decision",
                "region": "United Kingdom",
                "source": "Office for National Statistics",
                "publishedDate": "2026-12-16",
                "url": redirect_url,
                "takeaway": "UK headline inflation edged lower in November.",
                "tags": ["GBR", "CPI", "BoE"],
            }
        ]
    )
    bad_draft = (
        "### What Changed in Official Data\n"
        "- **United Kingdom (`GBR`, 2026-11, 2026-12-16)**: Headline CPI jumped to **9.99% YoY**.\n\n"
        "### How CORE (23-Economy) Forecasts Moved & Top Banbura–Modugno Variable Drivers\n"
        "- **EA20 (`2026-Q4`)**: Upgraded **+0.56pp** to **1.04% SAAR**.\n\n"
        "### What Others Are Saying\n"
        "- UK inflation eased ([ONS](https://www.ons.gov.uk/economy/inflation/nov2026)).\n"
    )
    fixed_draft = (
        "### What Changed in Official Data\n"
        "- **United Kingdom (`GBR`, 2026-11, 2026-12-16)**: Headline CPI slowed to **3.58% YoY** "
        "(prior 3.65%, **-0.06pp**).\n\n"
        "### How CORE (23-Economy) Forecasts Moved & Top Banbura–Modugno Variable Drivers\n"
        "- **EA20 (`2026-Q4`)**: Upgraded **+0.56pp** to **1.04% SAAR** (led by Industrial Production **+0.14pp**, 2026-10).\n\n"
        "### What Others Are Saying\n"
        "- UK inflation eased 3.6% YoY ([ONS](https://www.ons.gov.uk/economy/inflation/nov2026)).\n"
    )

    neon_route = respx.post(f"{GEMINI_API_BASE}/gemini-4-neon:generateContent").mock(
        side_effect=[
            httpx.Response(
                200,
                json=_gemini_response(
                    news_json,
                    chunks=[{"web": {"uri": redirect_url, "title": "ONS CPI"}}],
                ),
            ),
            httpx.Response(200, json=_gemini_response(bad_draft, thought="drafting")),
            httpx.Response(200, json=_gemini_response(fixed_draft, thought="fixing 9.99 -> 3.58")),
        ]
    )

    result = enrich_and_verify(
        report_path=report_path,
        metrics_path=metrics_path,
        draft_out_path=draft_path,
        api_key="test-key",
        models=["gemini-4-neon", "gemini-3.8-flash"],
        max_attempts=3,
    )

    assert neon_route.call_count == 3
    assert result["verified"] is True
    assert result["attempts"] == 2
    assert result["newsScanCount"] == 1

    updated = json.loads(report_path.read_text(encoding="utf-8"))
    assert len(updated["newsScan"]) == 1
    assert updated["newsScan"][0]["url"] == canonical_url
    assert "UNVERIFIED" not in draft_path.read_text(encoding="utf-8")


@respx.mock
def test_enrich_and_verify_flags_unverified_and_falls_back_on_503(tmp_path: Path) -> None:
    report_path = tmp_path / "2026-W51.json"
    metrics_path = tmp_path / "metrics_2026-W51.json"
    draft_path = tmp_path / "draft.md"
    report_path.write_text(json.dumps(_sample_report()), encoding="utf-8")
    metrics_path.write_text(json.dumps(_sample_metrics()), encoding="utf-8")

    news_json = json.dumps(
        [
            {
                "headline": "Fed Hikes 25bp",
                "region": "United States",
                "source": "Federal Reserve",
                "publishedDate": "2026-12-16",
                "url": "https://www.federalreserve.gov/newsevents/pressreleases/monetary20261209a.htm",
                "takeaway": "FOMC lifted the target range by 25bp.",
                "tags": ["USA", "FOMC"],
            }
        ]
    )
    stubborn_bad_draft = (
        "### What Changed in Official Data\n"
        "- **United Kingdom (`GBR`, 2026-11)**: Headline CPI printed **88.88% YoY**.\n\n"
        "### How CORE (23-Economy) Forecasts Moved & Top Banbura–Modugno Variable Drivers\n"
        "- **EA20 (`2026-Q4`)**: Nowcast at **1.04% SAAR**.\n\n"
        "### What Others Are Saying\n"
        "- Fed hiked ([Federal Reserve](https://www.federalreserve.gov/newsevents/pressreleases/monetary20261209a.htm)).\n"
    )

    # Primary model returns 503 -> falls back cleanly to gemini-3.8-flash
    respx.post(f"{GEMINI_API_BASE}/gemini-4-neon:generateContent").mock(
        return_value=httpx.Response(503, text="Service unavailable")
    )
    respx.post(f"{GEMINI_API_BASE}/gemini-3.8-flash:generateContent").mock(
        side_effect=[
            httpx.Response(200, json=_gemini_response(news_json)),
            httpx.Response(200, json=_gemini_response(stubborn_bad_draft)),
            httpx.Response(200, json=_gemini_response(stubborn_bad_draft)),
        ]
    )

    result = enrich_and_verify(
        report_path=report_path,
        metrics_path=metrics_path,
        draft_out_path=draft_path,
        api_key="test-key",
        models=["gemini-4-neon", "gemini-3.8-flash"],
        max_attempts=2,
    )

    assert result["verified"] is False
    assert result["attempts"] == 2
    assert result["newsModel"] == "gemini-3.8-flash"
    assert result["mismatchesCount"] >= 1
    assert "[UNVERIFIED - NEEDS REVIEW]" in draft_path.read_text(encoding="utf-8")
    # Unverified run must NOT silently overwrite reports/weekly/<ID>.json
    assert json.loads(report_path.read_text(encoding="utf-8"))["newsScan"] == []


def test_root_and_web_wrangler_crons_stay_in_sync() -> None:
    root_cfg = json.loads((_REPO_ROOT / "wrangler.jsonc").read_text(encoding="utf-8"))
    web_cfg = json.loads((_REPO_ROOT / "web" / "wrangler.jsonc").read_text(encoding="utf-8"))
    assert root_cfg["triggers"]["crons"] == web_cfg["triggers"]["crons"]
    assert len(web_cfg["triggers"]["crons"]) == 3
    # Cloudflare Cron Triggers use 1=SUN..7=SAT, so weekday crons must use mon-fri (never 1-5)
    for expr in web_cfg["triggers"]["crons"]:
        assert not expr.endswith(" 1-5"), f"Cloudflare interprets 1-5 as Sun-Thu: {expr}"


def test_prompts_enforce_shared_ecb_rate_and_effective_date_guardrails() -> None:
    from enrich_weekly_report import _build_draft_prompt, _build_news_scan_prompt

    metrics = _sample_metrics()
    news_prompt = _build_news_scan_prompt(metrics)
    draft_prompt = _build_draft_prompt(metrics, [])
    for prompt in (news_prompt, draft_prompt):
        assert "ECB deposit facility rate" in prompt
        assert "effective date" in prompt.lower()


@respx.mock
def test_neon_uses_32k_token_budget_and_retries_thought_only_empty_response(tmp_path: Path) -> None:
    from enrich_weekly_report import DEFAULT_HTTP_TIMEOUT_SEC, DEFAULT_MAX_OUTPUT_TOKENS, call_gemini

    assert DEFAULT_MAX_OUTPUT_TOKENS >= 32768
    assert DEFAULT_HTTP_TIMEOUT_SEC >= 300.0

    thought_only_payload = {
        "candidates": [
            {
                "content": {"parts": [{"text": "long internal reasoning...", "thought": True}]},
                "finishReason": "MAX_TOKENS",
            }
        ],
        "usageMetadata": {"thoughtsTokenCount": 8192},
    }
    route = respx.post(f"{GEMINI_API_BASE}/gemini-4-neon:generateContent").mock(
        side_effect=[
            httpx.Response(200, json=thought_only_payload),
            httpx.Response(200, json=_gemini_response("Recovered output", thought="concise thought")),
        ]
    )

    with httpx.Client() as client:
        text, _, used_model = call_gemini(
            client,
            "test-key",
            "Draft briefing",
            models=["gemini-4-neon", "gemini-3.8-flash"],
        )

    assert route.call_count == 2
    assert used_model == "gemini-4-neon"
    assert text == "Recovered output"
    sent_body = json.loads(route.calls[0].request.content.decode("utf-8"))
    assert sent_body["generationConfig"]["maxOutputTokens"] == DEFAULT_MAX_OUTPUT_TOKENS


def test_refresh_workflow_runs_gar_across_all_data_modes() -> None:
    wf_text = (_REPO_ROOT / ".github" / "workflows" / "econwatch-refresh.yml").read_text(
        encoding="utf-8"
    )
    assert wf_text.count("uv run econwatch gar run") == 3

