#!/usr/bin/env python3
"""Headless Gemini 4 Neon enrichment & deterministic verification for EconWatch weekly reports.

Performs two stages using the official Gemini REST API (`GEMINI_API_KEY`):
1. Grounded `newsScan` generation (`tools: [{"google_search": {}}]`) covering the edition
   window's top central bank developments, PMI commentary, and major GDP/CPI surprises,
   resolving all Google Search grounding redirect URLs to clean canonical publisher URLs
   and updating `reports/weekly/<EDITION_ID>.json`.
2. Closed-book weekly summary drafting strictly from `reports/weekly/metrics/<EDITION_ID>.json`
   paired with a deterministic `verify_summary.py` self-repair loop (up to `--max-attempts`,
   default 3). On failure after all attempts, writes an `[UNVERIFIED - NEEDS REVIEW]` banner
   with the exact verifier mismatches and exits with code 1.

Also supports `--smoke-test` to validate `GEMINI_API_KEY` and live Search Grounding without
touching any report files.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

# Allow importing verify_draft whether invoked from repo root or scripts/
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from verify_summary import verify_draft

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_PRIMARY_MODEL = "gemini-4-neon"
DEFAULT_FALLBACK_MODEL = "gemini-3.8-flash"
# Gemini 4 Neon counts internal `thought` tokens toward `maxOutputTokens`; 32,768 tokens and
# a 300s read timeout prevent premature truncation or 120s ReadTimeouts on 7-day Monday editions.
DEFAULT_MAX_OUTPUT_TOKENS = 32768
DEFAULT_HTTP_TIMEOUT_SEC = 300.0
REDIRECT_HOSTS = {
    "vertexaisearch.cloud.google.com",
    "grounding.googleapis.com",
}
USER_AGENT = "econwatch/0.1 (+https://github.com/vrraiv/econwatch)"
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


class GeminiAPIError(RuntimeError):
    """Raised when a Gemini API call fails."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"Gemini HTTP {status_code}: {message}")
        self.status_code = status_code


def is_redirect_url(url: str) -> bool:
    """Return True if URL is a Google Search grounding or generic Google redirect link."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return True
    host = (parsed.hostname or "").lower()
    if host in REDIRECT_HOSTS:
        return True
    return bool(host in {"www.google.com", "google.com"} and parsed.path.startswith("/url"))


def is_valid_canonical_url(url: str) -> bool:
    """Return True if URL is a clean direct http(s) publisher URL."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False
    return not is_redirect_url(url)


def resolve_canonical_url(client: httpx.Client, url: str) -> str:
    """Follow Google Search grounding redirects to the canonical publisher URL."""
    clean = url.strip()
    if not clean or not is_redirect_url(clean):
        return clean
    for method in ("HEAD", "GET"):
        try:
            resp = client.request(method, clean, follow_redirects=True, timeout=12.0)
            final_url = str(resp.url).strip()
            if is_valid_canonical_url(final_url):
                return final_url
        except httpx.HTTPError:
            continue
    return clean


def _extract_response_text(payload: dict[str, Any]) -> str:
    candidates = payload.get("candidates") or []
    if not candidates:
        return ""
    parts = (candidates[0].get("content") or {}).get("parts") or []
    # Skip thought parts (part.get("thought") is True) so only final output text is returned
    text_chunks = [
        str(p.get("text") or "")
        for p in parts
        if isinstance(p, dict) and not p.get("thought") and p.get("text")
    ]
    return "".join(text_chunks).strip()


def _extract_grounding_sources(
    client: httpx.Client,
    payload: dict[str, Any],
) -> list[dict[str, str]]:
    """Extract and resolve canonical URLs from Gemini `groundingMetadata.groundingChunks`."""
    candidates = payload.get("candidates") or []
    if not candidates:
        return []
    grounding = candidates[0].get("groundingMetadata") or {}
    chunks = grounding.get("groundingChunks") or []
    resolved: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for ch in chunks:
        web = ch.get("web") or {}
        raw_uri = str(web.get("uri") or "").strip()
        title = str(web.get("title") or "").strip()
        if not raw_uri:
            continue
        canonical = resolve_canonical_url(client, raw_uri)
        if not is_valid_canonical_url(canonical) or canonical in seen_urls:
            continue
        seen_urls.add(canonical)
        resolved.append({"url": canonical, "title": title})
    return resolved


def call_gemini(
    client: httpx.Client,
    api_key: str,
    prompt: str,
    *,
    models: list[str],
    use_search: bool = False,
    system_instruction: str | None = None,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    temperature: float = 0.1,
    timeout_sec: float = DEFAULT_HTTP_TIMEOUT_SEC,
) -> tuple[str, dict[str, Any], str]:
    """Call Gemini REST API with ordered model fallback; returns (text, raw_payload, model_used)."""
    body: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        },
    }
    if system_instruction:
        body["systemInstruction"] = {"parts": [{"text": system_instruction}]}
    if use_search:
        body["tools"] = [{"google_search": {}}]

    req_timeout = httpx.Timeout(timeout_sec, connect=20.0)
    last_err: Exception | None = None
    for model in models:
        for attempt in range(2):
            try:
                resp = client.post(
                    f"{GEMINI_API_BASE}/{model}:generateContent",
                    headers={
                        "x-goog-api-key": api_key,
                        "Content-Type": "application/json",
                    },
                    json=body,
                    timeout=req_timeout,
                )
            except httpx.HTTPError as exc:
                last_err = exc
                print(
                    f"[enrich_weekly_report] {model} attempt {attempt + 1}/2 transport error: {exc!r}",
                    file=sys.stderr,
                )
                if attempt == 0:
                    time.sleep(2.0)
                    continue
                break

            if resp.status_code == 200:
                payload = resp.json()
                text = _extract_response_text(payload)
                if text:
                    return text, payload, model
                cands = payload.get("candidates") or []
                finish_reason = cands[0].get("finishReason") if cands else None
                usage = payload.get("usageMetadata") or {}
                detail = (
                    f"Empty text response from {model} "
                    f"(finishReason={finish_reason}, usageMetadata={usage})"
                )
                last_err = GeminiAPIError(200, detail)
                print(
                    f"[enrich_weekly_report] {model} attempt {attempt + 1}/2: {detail}",
                    file=sys.stderr,
                )
                if attempt == 0:
                    time.sleep(2.0)
                    continue
                break

            last_err = GeminiAPIError(resp.status_code, resp.text[:400])
            print(
                f"[enrich_weekly_report] {model} attempt {attempt + 1}/2 HTTP {resp.status_code}: "
                f"{resp.text[:240]}",
                file=sys.stderr,
            )
            if resp.status_code in {429, 500, 502, 503, 504} and attempt == 0:
                time.sleep(3.0)
                continue
            break

    raise RuntimeError(f"All Gemini models failed ({models}): {last_err}")


def _extract_json_array(raw_text: str) -> list[dict[str, Any]]:
    """Parse a JSON array (possibly fenced in markdown or wrapped in {'newsScan': [...]}) from model text."""
    candidates_txt = [raw_text.strip()]
    for m in _JSON_FENCE_RE.finditer(raw_text):
        candidates_txt.insert(0, m.group(1).strip())

    # Also try locating the outermost [...] block
    first_b = raw_text.find("[")
    last_b = raw_text.rfind("]")
    if first_b != -1 and last_b > first_b:
        candidates_txt.append(raw_text[first_b : last_b + 1])

    for txt in candidates_txt:
        try:
            parsed = json.loads(txt)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
        if isinstance(parsed, dict) and isinstance(parsed.get("newsScan"), list):
            return [x for x in parsed["newsScan"] if isinstance(x, dict)]
    raise ValueError(f"Could not extract JSON array from Gemini output: {raw_text[:300]}")


def _best_grounding_url(
    item: dict[str, Any],
    grounding_sources: list[dict[str, str]],
    used_urls: set[str],
) -> str | None:
    """Match an item without a direct canonical URL to the closest unused grounding chunk."""
    haystack = " ".join(
        str(item.get(k) or "").lower() for k in ("source", "headline", "region")
    )
    tokens = {t for t in re.findall(r"[a-z0-9]{3,}", haystack) if t not in {"the", "and", "for"}}
    best_url: str | None = None
    best_score = -1
    for src in grounding_sources:
        u = src["url"]
        if u in used_urls:
            continue
        src_text = f"{src['title']} {u}".lower()
        score = sum(1 for tok in tokens if tok in src_text)
        if score > best_score:
            best_score = score
            best_url = u
    return best_url


def normalize_news_scan_items(
    client: httpx.Client,
    raw_items: list[dict[str, Any]],
    grounding_sources: list[dict[str, str]],
    *,
    as_of_date: str,
) -> list[dict[str, Any]]:
    """Validate, sanitize, and canonicalize 4-6 `newsScan` items (no redirect URLs)."""
    cleaned: list[dict[str, Any]] = []
    used_urls: set[str] = set()

    for item in raw_items:
        headline = str(item.get("headline") or "").strip()
        takeaway = str(item.get("takeaway") or "").strip()
        source = str(item.get("source") or "").strip()
        region = str(item.get("region") or "Global").strip()
        pub_date = str(item.get("publishedDate") or as_of_date).strip()
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", pub_date):
            pub_date = as_of_date

        raw_url = str(item.get("url") or "").strip()
        resolved_url = resolve_canonical_url(client, raw_url) if raw_url else ""
        if not is_valid_canonical_url(resolved_url) or resolved_url in used_urls:
            matched = _best_grounding_url(item, grounding_sources, used_urls)
            resolved_url = matched or ""

        if not headline or not takeaway or not source or not is_valid_canonical_url(resolved_url):
            continue

        raw_tags = item.get("tags")
        tags = (
            [str(t).strip() for t in raw_tags if str(t).strip()][:6]
            if isinstance(raw_tags, list)
            else []
        )
        if not tags:
            tags = ["Macro"]

        used_urls.add(resolved_url)
        cleaned.append(
            {
                "headline": headline,
                "region": region,
                "source": source,
                "publishedDate": pub_date,
                "url": resolved_url,
                "takeaway": takeaway,
                "tags": tags,
            }
        )
        if len(cleaned) >= 6:
            break

    return cleaned


def _build_news_scan_prompt(metrics: dict[str, Any]) -> str:
    ed = metrics.get("edition") if isinstance(metrics.get("edition"), dict) else {}
    week_id = ed.get("weekId") or metrics.get("weekId") or ""
    as_of = ed.get("asOfDate") or metrics.get("asOfDate") or ""
    window_start = ed.get("windowStartDate") or ""
    window_days = int(ed.get("windowDays") or metrics.get("windowDays") or 7)
    window_desc = (
        f"the past {window_days} days ({window_start} to {as_of})"
        if window_start
        else f"the past {window_days} days ending {as_of}"
    )

    top_releases = (metrics.get("releases") or [])[:12]
    top_forecasts = (metrics.get("forecasts") or [])[:10]
    context_blob = json.dumps(
        {
            "edition": ed,
            "stats": metrics.get("stats"),
            "sampleReleases": [
                {
                    "countryIso": r.get("countryIso"),
                    "indicatorCode": r.get("indicatorCode"),
                    "period": r.get("period"),
                    "actual": r.get("actual"),
                    "prior": r.get("prior"),
                    "delta": r.get("delta"),
                    "unit": r.get("displayUnit"),
                }
                for r in top_releases
            ],
            "sampleForecasts": [
                {
                    "countryIso": f.get("countryIso"),
                    "targetPeriod": f.get("targetPeriod"),
                    "ensembleGdpSaarPct": f.get("ensembleGdpSaarPct"),
                    "revision45dSaarPp": f.get("revision45dSaarPp"),
                    "topDriverLabel": f.get("topDriverLabel"),
                    "topDriverImpactSaarPp": f.get("topDriverImpactSaarPp"),
                }
                for f in top_forecasts
            ],
        },
        indent=2,
    )

    return (
        f"Use Google Search to gather the 5 most important global macroeconomic developments "
        f"from {window_desc} for EconWatch edition `{week_id}`.\n\n"
        "Cover:\n"
        "1. Major central bank policy decisions or guidance (Fed, ECB, BoE, BoC, BoJ, RBA, SNB, RBI, etc.)\n"
        "2. Global / regional manufacturing & services PMI releases or commentary\n"
        "3. Major sovereign GDP, CPI/inflation, or labor-market surprises\n\n"
        "Requirements:\n"
        "- Return ONLY a valid JSON array of 4 to 6 objects (no prose outside the JSON).\n"
        "- Each object MUST have keys: `headline`, `region`, `source`, `publishedDate` (YYYY-MM-DD), "
        "`url` (direct canonical publisher URL — prefer primary official central bank, statistical "
        "agency, S&P Global PMI, Reuters, Bloomberg, FT, or institutional research URLs; NEVER redirect links), "
        "`takeaway` (2 concise sentences summarizing the external event and briefly noting how it connects "
        "to EconWatch context below without inventing EconWatch numbers), and `tags` (3-5 short strings).\n"
        "- Every date must fall within the edition window.\n"
        "- SHARED MONETARY-UNION POLICY RATES: All Eurozone members (`DEU`, `FRA`, `ITA`, `ESP`, `NLD`, `BEL`, "
        "`AUT`, `IRL`, `FIN`, `PRT`) share the single ECB deposit facility rate (`EA20`). NEVER describe a "
        "Eurozone member's `POLICY_RATE` as a separate national policy rate or say the ECB moved past a member's rate.\n"
        "- ANNOUNCEMENT DATE VS. EFFECTIVE DATE: Central bank decisions often take effect days after announcement "
        "(e.g., ECB announced Dec 17, effective Dec 23). Always distinguish announcement dates from effective dates "
        "when comparing press releases against EconWatch `POLICY_RATE` (which tracks the live effective rate and "
        "remains at the prior level until the effective date).\n\n"
        f"EconWatch context:\n```json\n{context_blob}\n```"
    )


def _compact_metrics_for_draft(metrics: dict[str, Any]) -> dict[str, Any]:
    """Return canonical metrics payload trimmed cleanly for closed-book drafting."""
    return {
        "schemaVersion": metrics.get("schemaVersion"),
        "edition": metrics.get("edition"),
        "stats": metrics.get("stats"),
        "releases": (metrics.get("releases") or [])[:45],
        "forecasts": metrics.get("forecasts") or [],
        "globalPulse": metrics.get("globalPulse"),
    }


def _build_draft_prompt(
    metrics: dict[str, Any],
    news_scan: list[dict[str, Any]],
) -> str:
    compact = _compact_metrics_for_draft(metrics)
    return (
        "Write the EconWatch weekly macro tracking briefing in Markdown for a GitHub PR description.\n\n"
        "CRITICAL VERIFICATION RULES (enforced automatically by `verify_summary.py` with ±0.05 tolerance):\n"
        "1. In every section EXCEPT `### What Others Are Saying`, use ONLY numbers, percentages, basis points, "
        "and dates that appear verbatim (within ±0.05 rounding) in the `metrics.json` block below.\n"
        "2. DO NOT perform any new arithmetic (no sums, differences, averages, or custom conversions).\n"
        "3. Keep every numeric figure on the same line/bullet as its economy ISO3 code (e.g. `USA`, `EA20`, `GBR`, `CAN`, `BRA`) "
        "or Global Pulse series name, and ensure every directional word ('accelerated', 'slowed', 'rose', 'fell', "
        "'upgraded', 'downgraded') matches the exact sign of `delta` / `delta45dSaar` in `metrics.json`.\n"
        "4. Use the exact three H3 headings below:\n"
        "   - `### What Changed in Official Data`\n"
        "   - `### How CORE (23-Economy) Forecasts Moved & Top Banbura–Modugno Variable Drivers`\n"
        "   - `### What Others Are Saying`\n"
        "5. In `### What Others Are Saying`, summarize each item from the `newsScan` JSON below with clickable "
        "Markdown citations (`[Source](url)`).\n"
        "6. Keep the briefing concise, institutional, and scannable (lead summary + bulleted highlights + compact "
        "Markdown table of top forecast upgrades/downgrades with their top Banbura–Modugno driver).\n"
        "7. Treat Eurozone members (`DEU`, `FRA`, `ITA`, `ESP`, `NLD`, `BEL`, `AUT`, `IRL`, `FIN`, `PRT`) as sharing "
        "the single ECB deposit facility rate (`EA20`), never separate national policy rates, and always distinguish "
        "central bank announcement dates from effective dates when comparing decisions against live EconWatch `POLICY_RATE`.\n\n"
        f"Canonical `metrics.json`:\n```json\n{json.dumps(compact, indent=2)}\n```\n\n"
        f"Verified `newsScan` items:\n```json\n{json.dumps(news_scan, indent=2)}\n```"
    )


def _build_repair_prompt(
    previous_draft: str,
    verification_report: dict[str, Any],
    metrics: dict[str, Any],
) -> str:
    compact = _compact_metrics_for_draft(metrics)
    mismatches = verification_report.get("mismatches") or []
    return (
        "Your previous EconWatch weekly summary failed deterministic numeric/date verification "
        "(`verify_summary.py`). Fix ONLY the flagged errors using exact values from `metrics.json` "
        "(do NOT perform any new arithmetic, and keep `### What Others Are Saying` intact).\n\n"
        f"Exact `verify_summary.py` mismatches ({len(mismatches)}):\n"
        f"```json\n{json.dumps(mismatches, indent=2)}\n```\n\n"
        f"Previous draft:\n```markdown\n{previous_draft}\n```\n\n"
        f"Canonical `metrics.json`:\n```json\n{json.dumps(compact, indent=2)}\n```\n\n"
        "Return ONLY the corrected Markdown briefing (no outer markdown fences or commentary)."
    )


def _strip_outer_markdown_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```markdown"):
        stripped = stripped[len("```markdown") :].strip()
        if stripped.endswith("```"):
            stripped = stripped[:-3].strip()
    elif stripped.startswith("```md"):
        stripped = stripped[len("```md") :].strip()
        if stripped.endswith("```"):
            stripped = stripped[:-3].strip()
    return stripped


def enrich_and_verify(
    *,
    report_path: Path,
    metrics_path: Path,
    draft_out_path: Path,
    api_key: str,
    models: list[str],
    max_attempts: int = 3,
    tolerance: float = 0.05,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Run Stage A (grounded newsScan) and Stage B (draft + verify loop)."""
    report_data = json.loads(report_path.read_text(encoding="utf-8"))
    metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
    ed = metrics_data.get("edition") if isinstance(metrics_data.get("edition"), dict) else {}
    as_of_date = str(ed.get("asOfDate") or report_data.get("asOfDate") or "")

    own_client = client is None
    http = client or httpx.Client(headers={"User-Agent": USER_AGENT})
    try:
        # Stage A: Grounded newsScan generation
        news_prompt = _build_news_scan_prompt(metrics_data)
        news_raw, news_payload, news_model = call_gemini(
            http,
            api_key,
            news_prompt,
            models=models,
            use_search=True,
            max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
            temperature=0.1,
        )
        grounding_sources = _extract_grounding_sources(http, news_payload)
        parsed_news = _extract_json_array(news_raw)
        news_scan = normalize_news_scan_items(
            http,
            parsed_news,
            grounding_sources,
            as_of_date=as_of_date,
        )
        if not news_scan:
            raise RuntimeError("Gemini produced 0 valid canonical newsScan items")

        # Stage B: Draft + deterministic verify_summary.py loop (max_attempts)
        draft_text = ""
        draft_model = models[0]
        last_report: dict[str, Any] = {"status": "fail", "mismatches": []}
        verified = False
        attempts_used = 0

        for attempt in range(1, max_attempts + 1):
            attempts_used = attempt
            if attempt == 1:
                prompt = _build_draft_prompt(metrics_data, news_scan)
            else:
                prompt = _build_repair_prompt(draft_text, last_report, metrics_data)

            raw_draft, _, draft_model = call_gemini(
                http,
                api_key,
                prompt,
                models=models,
                use_search=False,
                max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
                temperature=0.0,
            )
            draft_text = _strip_outer_markdown_fence(raw_draft)
            last_report = verify_draft(
                metrics_data,
                draft_text,
                tolerance=tolerance,
                ignore_sections=["What Others Are Saying"],
                metrics_path=str(metrics_path),
                draft_path=str(draft_out_path),
            )
            if last_report.get("status") == "pass":
                verified = True
                break

        if verified:
            report_data["newsScan"] = news_scan
            report_path.write_text(
                json.dumps(report_data, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            final_body = (
                draft_text
                + f"\n\n---\n_Generated by `{draft_model}` (`newsScan` via `{news_model}` + "
                f"Google Search Grounding) and verified by `verify_summary.py` "
                f"(attempt {attempts_used}/{max_attempts}, 0 mismatches)._\n"
            )
        else:
            err_json = json.dumps(last_report.get("mismatches") or [], indent=2, ensure_ascii=False)
            banner = (
                "> **[UNVERIFIED - NEEDS REVIEW]** `verify_summary.py` still detected "
                f"{len(last_report.get('mismatches') or [])} mismatch(es) after "
                f"{attempts_used} attempts. Auto-merge and R2 report publish were skipped.\n\n"
                f"<details>\n<summary>Verifier mismatches</summary>\n\n```json\n{err_json}\n```\n</details>\n\n"
            )
            final_body = banner + draft_text + "\n"

        draft_out_path.parent.mkdir(parents=True, exist_ok=True)
        draft_out_path.write_text(final_body, encoding="utf-8")

        return {
            "verified": verified,
            "attempts": attempts_used,
            "newsModel": news_model,
            "draftModel": draft_model,
            "newsScanCount": len(news_scan),
            "verificationSummary": last_report.get("summary"),
            "mismatchesCount": len(last_report.get("mismatches") or []),
        }
    finally:
        if own_client:
            http.close()


def run_smoke_test(api_key: str, models: list[str]) -> int:
    """Verify GEMINI_API_KEY auth, model availability, and Google Search Grounding."""
    results: list[dict[str, Any]] = []
    with httpx.Client(headers={"User-Agent": USER_AGENT}) as client:
        for model in models:
            t0 = time.monotonic()
            try:
                text, payload, used = call_gemini(
                    client,
                    api_key,
                    "In one sentence, state the latest Federal Reserve FOMC target rate decision "
                    "from December 2026 and cite the source.",
                    models=[model],
                    use_search=True,
                    max_output_tokens=4096,
                    temperature=0.0,
                )
                sources = _extract_grounding_sources(client, payload)
                results.append(
                    {
                        "model": used,
                        "ok": True,
                        "elapsed_ms": round((time.monotonic() - t0) * 1000),
                        "text_preview": text[:240],
                        "resolved_urls": [s["url"] for s in sources[:3]],
                    }
                )
            except RuntimeError as exc:
                results.append(
                    {
                        "model": model,
                        "ok": False,
                        "elapsed_ms": round((time.monotonic() - t0) * 1000),
                        "error": str(exc)[:300],
                    }
                )
    print(json.dumps({"results": results}, indent=2))
    return 0 if any(r["ok"] for r in results) else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Enrich EconWatch weekly report via Gemini 4 Neon + verify_summary.py loop."
    )
    parser.add_argument("--smoke-test", action="store_true", help="Run read-only API & Search Grounding smoke test.")
    parser.add_argument("--report", type=Path, help="Path to reports/weekly/<EDITION_ID>.json")
    parser.add_argument("--metrics", type=Path, help="Path to reports/weekly/metrics/<EDITION_ID>.json")
    parser.add_argument("--draft-out", type=Path, help="Output path for verified Markdown PR body")
    parser.add_argument("--max-attempts", type=int, default=3, help="Max verify/repair loop attempts (default: 3)")
    parser.add_argument("--tolerance", type=float, default=0.05, help="Numeric verification tolerance (default: 0.05)")
    parser.add_argument(
        "--model",
        default=os.environ.get("GEMINI_MODEL", DEFAULT_PRIMARY_MODEL),
        help=f"Primary Gemini model (default: {DEFAULT_PRIMARY_MODEL})",
    )
    parser.add_argument(
        "--fallback-model",
        default=os.environ.get("GEMINI_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL),
        help=f"Fallback Gemini model (default: {DEFAULT_FALLBACK_MODEL})",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        print(json.dumps({"status": "error", "error": "GEMINI_API_KEY is not set"}), file=sys.stderr)
        return 2

    models = [args.model]
    if args.fallback_model and args.fallback_model != args.model:
        models.append(args.fallback_model)

    if args.smoke_test:
        return run_smoke_test(api_key, models)

    if not args.report or not args.metrics or not args.draft_out:
        parser.error("--report, --metrics, and --draft-out are required unless --smoke-test is set")

    result = enrich_and_verify(
        report_path=args.report,
        metrics_path=args.metrics,
        draft_out_path=args.draft_out,
        api_key=api_key,
        models=models,
        max_attempts=args.max_attempts,
        tolerance=args.tolerance,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
