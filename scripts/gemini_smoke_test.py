"""Smoke test GEMINI_API_KEY auth, model access, and Google Search Grounding."""

from __future__ import annotations

import json
import os
import sys
import time

import httpx

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


def resolve_canonical_url(client: httpx.Client, url: str) -> str:
    """Follow Google Search grounding redirect URLs to the canonical publisher URL."""
    if "vertexaisearch.cloud.google.com/grounding-api-redirect" not in url:
        return url
    try:
        resp = client.head(url, follow_redirects=True, timeout=10.0)
        return str(resp.url)
    except httpx.HTTPError:
        try:
            resp = client.get(url, follow_redirects=True, timeout=10.0)
            return str(resp.url)
        except httpx.HTTPError:
            return url


def test_model(
    client: httpx.Client,
    api_key: str,
    model: str,
    *,
    use_search: bool,
) -> dict:
    t0 = time.monotonic()
    body: dict = {
        "contents": [
            {
                "parts": [
                    {
                        "text": (
                            "In one sentence, state the latest Federal Reserve FOMC target rate "
                            "decision from December 2026 and cite the source."
                            if use_search
                            else "Reply with exactly: OK"
                        )
                    }
                ]
            }
        ],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 256},
    }
    if use_search:
        body["tools"] = [{"google_search": {}}]

    resp = client.post(
        f"{GEMINI_API_BASE}/{model}:generateContent",
        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
        json=body,
        timeout=45.0,
    )
    elapsed_ms = round((time.monotonic() - t0) * 1000)

    if resp.status_code != 200:
        err_preview = resp.text[:400]
        return {
            "model": model,
            "use_search": use_search,
            "ok": False,
            "status": resp.status_code,
            "elapsed_ms": elapsed_ms,
            "error": err_preview,
        }

    data = resp.json()
    cand = (data.get("candidates") or [{}])[0]
    parts = (cand.get("content") or {}).get("parts") or []
    text = "".join(str(p.get("text") or "") for p in parts).strip()
    usage = data.get("usageMetadata") or {}

    grounding = cand.get("groundingMetadata") or {}
    chunks = grounding.get("groundingChunks") or []
    resolved_urls: list[str] = []
    for ch in chunks[:3]:
        raw_uri = (ch.get("web") or {}).get("uri")
        if raw_uri:
            resolved_urls.append(resolve_canonical_url(client, str(raw_uri)))

    return {
        "model": model,
        "use_search": use_search,
        "ok": True,
        "status": 200,
        "elapsed_ms": elapsed_ms,
        "text_preview": text[:240],
        "grounding_chunks": len(chunks),
        "resolved_sample_urls": resolved_urls,
        "usage": {
            "prompt": usage.get("promptTokenCount"),
            "candidates": usage.get("candidatesTokenCount"),
        },
    }


def list_available_models(client: httpx.Client, api_key: str) -> list[str]:
    resp = client.get(
        GEMINI_API_BASE,
        headers={"x-goog-api-key": api_key},
        params={"pageSize": "100"},
        timeout=20.0,
    )
    if resp.status_code != 200:
        return [f"LIST_ERROR_{resp.status_code}: {resp.text[:200]}"]
    models = resp.json().get("models") or []
    out: list[str] = []
    for m in models:
        name = str(m.get("name") or "").removeprefix("models/")
        methods = m.get("supportedGenerationMethods") or []
        if "generateContent" in methods and "gemini" in name:
            out.append(name)
    return sorted(out)


def main() -> int:
    api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        print("ERROR: GEMINI_API_KEY is not set in environment.", file=sys.stderr)
        return 1

    results: list[dict] = []
    with httpx.Client(headers={"User-Agent": "econwatch/0.1"}) as client:
        available = list_available_models(client, api_key)
        for model, use_search in [
            ("gemini-3.5-flash-lite", False),
            ("gemini-3.5-flash-lite", True),
            ("gemini-3.8-flash", True),
        ]:
            results.append(test_model(client, api_key, model, use_search=use_search))

    print(json.dumps({"available_models": available, "results": results}, indent=2))
    # Pass if at least one search-grounded model succeeded
    any_grounded_ok = any(r["ok"] and r["use_search"] for r in results)
    return 0 if any_grounded_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
