#!/usr/bin/env python3
"""Deterministic, plain-Python verification layer for EconWatch weekly summaries.

Extracts numbers, percentages, basis points, currency figures, and dates from a
Markdown/text draft and validates each against a canonical `metrics.json` export
within a strict rounding tolerance (default: +/- 0.05).

Exit codes:
    0 - All extracted metrics and dates match `metrics.json` within tolerance.
    1 - One or more numeric, unit, sign, or date mismatches detected.
    2 - CLI / I/O error (invalid arguments, missing file, malformed JSON).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

MONTH_NAMES_RE = (
    r"January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)

# Fixed methodological/horizon tokens that contain digits but are labels, not metrics
STRUCTURAL_LABEL_RE = re.compile(
    r"\b(?:"
    r"G7|G10|G20|EA20|EU27|2s10s|"
    r"\d{4}-W\d{2}(?:-Thu)?|"
    r"Q0|H[12]|"
    r"[+-]?[1-9]\d?[YMWDQ]|"
    r"\d+-(?:year|yr|month|mo|week|wk|day|economy|pillar|factor|quarter)s?"
    r")\b",
    re.IGNORECASE,
)

# Downward prose verbs that allow an unsigned magnitude (e.g. "fell 2.61%") to match -2.61
DOWNWARD_VERB_RE = re.compile(
    r"\b(?:fell|falling|drop(?:ped|ping)?|declin(?:ed|ing)|eas(?:ed|ing)|"
    r"contract(?:ed|ing)|slid(?:e|ing)?|down|cut|lower(?:ed|ing)|"
    r"shrink(?:ing)?|shrank|retreat(?:ed|ing)|dip(?:ped|ping)?|minus)\b",
    re.IGNORECASE,
)

# Known human-readable aliases for Global Pulse series keys
GLOBAL_SERIES_ALIASES: dict[str, list[str]] = {
    "OFR_FSI": ["OFR FSI", "OFR Financial Stress"],
    "ECB_CISS_EA20": ["EA20 CISS", "Euro Area CISS", "ECB CISS", "CISS"],
    "US_NFCI": ["US NFCI", "Chicago Fed NFCI", "NFCI"],
    "FED_FCIG_3YR": ["Fed FCI-G (3Y)", "FCI-G 3Y", "FCI-G"],
    "FED_FCIG_1YR": ["Fed FCI-G (1Y)", "FCI-G 1Y"],
    "US_BAA10Y": ["Baa-10Y", "Baa–10Y", "Moody's Baa"],
    "CPB_VOL_WORLD_TRADE": ["CPB world trade", "world trade volume", "CPB"],
    "CPB_PX_WORLD_TRADE": ["world trade prices", "CPB trade prices"],
    "CPB_IP_WORLD": ["world industrial production", "world IP"],
    "NYFED_GSCPI": ["NY Fed GSCPI", "GSCPI"],
    "BDRY_FREIGHT_ETF": ["BDRY", "Dry Bulk"],
    "WB_IDX_TOTAL": ["World Bank Commodity", "WB Total"],
    "WB_IDX_ENERGY": ["WB Energy", "World Bank Energy"],
    "WB_IDX_METALS": ["WB Metals", "World Bank Metals"],
    "WB_IDX_FOOD": ["WB Food", "World Bank Food"],
    "COMM_BRENT_ICE": ["Brent crude", "Brent"],
    "COMM_COPPER_COMEX": ["Copper"],
    "COMM_GOLD_COMEX": ["Gold"],
}


@dataclass(frozen=True)
class MetricValue:
    path: str
    value: float
    unit_group: str  # "pct" | "bps" | "number"


@dataclass
class EntityPool:
    entity_id: str
    values: list[MetricValue]
    dates: set[str]  # canonical YYYY-MM-DD, YYYY-MM, YYYY-Qn, MM-DD


@dataclass(frozen=True)
class ExtractedToken:
    line: int
    col: int
    kind: str  # "percentage" | "bps" | "currency" | "number" | "date"
    raw: str
    parsed_value: float | str
    has_explicit_sign: bool = False
    allow_negated: bool = False


class MetricsIndex:
    """Entity-scoped and global lookup tables built from canonical `metrics.json`."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.edition_year = self._infer_edition_year(payload)
        self.edition_week_id = str((payload.get("edition") or {}).get("weekId") or "")
        self.pools: dict[str, EntityPool] = {}
        self.global_values: list[MetricValue] = []
        self.global_dates: set[str] = set()
        self.all_values: list[MetricValue] = []
        self.all_dates: set[str] = set()
        # (regex, entity_id, priority) ordered longest/most-specific first
        self.entity_matchers: list[tuple[re.Pattern[str], str]] = []
        self._build()

    @staticmethod
    def _infer_edition_year(payload: dict[str, Any]) -> int:
        ed = payload.get("edition") or {}
        as_of = str(ed.get("asOfDate") or "")
        if len(as_of) >= 4 and as_of[:4].isdigit():
            return int(as_of[:4])
        return date.today().year

    def _pool(self, entity_id: str) -> EntityPool:
        p = self.pools.get(entity_id)
        if p is None:
            p = EntityPool(entity_id=entity_id, values=[], dates=set())
            self.pools[entity_id] = p
        return p

    def _add_val(
        self,
        path: str,
        raw_val: Any,
        unit_group: str,
        *,
        entities: list[str],
        is_global: bool = False,
    ) -> None:
        if raw_val is None or isinstance(raw_val, bool):
            return
        try:
            fval = float(raw_val)
        except (TypeError, ValueError):
            return
        if not math.isfinite(fval):
            return
        mv = MetricValue(path=path, value=fval, unit_group=unit_group)
        self.all_values.append(mv)
        if is_global:
            self.global_values.append(mv)
        for ent in entities:
            self._pool(ent).values.append(mv)

    def _add_date(
        self,
        raw_dt: Any,
        *,
        entities: list[str],
        is_global: bool = False,
    ) -> None:
        if not isinstance(raw_dt, str) or not raw_dt.strip():
            return
        s = raw_dt.strip()
        norms: set[str] = set()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
            norms.add(s)
            norms.add(s[:7])
            norms.add(s[5:])  # MM-DD
            norms.add(s[:4])
        elif re.fullmatch(r"\d{4}-\d{2}", s) or re.fullmatch(r"\d{4}-Q[1-4]", s):
            norms.add(s)
            norms.add(s[:4])
        else:
            norms.add(s)

        self.all_dates.update(norms)
        if is_global:
            self.global_dates.update(norms)
        for ent in entities:
            self._pool(ent).dates.update(norms)

    def _build(self) -> None:
        alias_pairs: list[tuple[str, str]] = []

        # 1. Edition metadata & window dates
        ed = self.payload.get("edition") or {}
        self._add_val("edition.windowDays", ed.get("windowDays"), "number", entities=[], is_global=True)
        for k in ("asOfDate", "windowStartDate", "windowEndDate"):
            self._add_date(ed.get(k), entities=[], is_global=True)
        ws = ed.get("windowStartDate")
        we = ed.get("windowEndDate")
        if isinstance(ws, str) and isinstance(we, str):
            try:
                d_cur = date.fromisoformat(ws)
                d_end = date.fromisoformat(we)
                while d_cur <= d_end:
                    self._add_date(d_cur.isoformat(), entities=[], is_global=True)
                    d_cur += timedelta(days=1)
            except ValueError:
                pass

        # 2. Aggregate stats
        stats = self.payload.get("stats") or {}
        for k, v in stats.items():
            self._add_val(f"stats.{k}", v, "number", entities=[], is_global=True)

        # 3. Releases
        seen_country_names: dict[str, str] = {}
        for rel in self.payload.get("releases") or []:
            cid = str(rel.get("canonicalId") or "")
            iso = str(rel.get("countryIso") or "")
            cname = str(rel.get("countryName") or "")
            unit = str(rel.get("displayUnit") or "")
            if not cid:
                continue
            rel_ent = f"release:{cid}"
            c_ent = f"country:{iso}" if iso else ""
            ents = [e for e in (rel_ent, c_ent) if e]

            alias_pairs.append((cid, rel_ent))
            if iso:
                alias_pairs.append((iso, c_ent))
                if cname:
                    seen_country_names[cname] = c_ent

            is_pct_display = "%" in unit or "pp" in unit.lower()
            is_bps_display = "bps" in unit.lower() or unit.lower() == "bp"
            primary_group = "pct" if is_pct_display else ("bps" if is_bps_display else "number")

            self._add_val(f"releases[{cid}].level", rel.get("level"), "number", entities=ents)
            self._add_val(f"releases[{cid}].actual", rel.get("actual"), primary_group, entities=ents)
            self._add_val(f"releases[{cid}].prior", rel.get("prior"), primary_group, entities=ents)
            self._add_val(f"releases[{cid}].delta", rel.get("delta"), primary_group, entities=ents)
            self._add_val(f"releases[{cid}].deltaBps", rel.get("deltaBps"), "bps", entities=ents)
            self._add_val(f"releases[{cid}].wowPct", rel.get("wowPct"), "pct", entities=ents)
            self._add_val(f"releases[{cid}].momPct", rel.get("momPct"), "pct", entities=ents)
            self._add_val(f"releases[{cid}].qoqSaarPct", rel.get("qoqSaarPct"), "pct", entities=ents)
            self._add_val(f"releases[{cid}].yoyPct", rel.get("yoyPct"), "pct", entities=ents)
            self._add_val(f"releases[{cid}].zscore5y", rel.get("zscore5y"), "number", entities=ents)
            self._add_val(
                f"releases[{cid}].percentile10y", rel.get("percentile10y"), "pct", entities=ents
            )
            for dk in ("period", "obsDate", "releaseDate"):
                self._add_date(rel.get(dk), entities=ents)

        # 4. Forecasts
        for fc in self.payload.get("forecasts") or []:
            iso = str(fc.get("countryIso") or "")
            cname = str(fc.get("countryName") or "")
            if not iso:
                continue
            c_ent = f"country:{iso}"
            ents = [c_ent]
            alias_pairs.append((iso, c_ent))
            if cname:
                seen_country_names[cname] = c_ent

            for fk in (
                "ensembleGdpYoyPct",
                "ensembleGdpSaarPct",
                "dfmNowcastSaarPct",
                "revision45dSaarPp",
                "revision45dYoyPp",
                "revision30dSaarPp",
                "topDriverImpactSaarPp",
                "cpiNext4qYoyPct",
                "yield10yNext4qPct",
            ):
                self._add_val(f"forecasts[{iso}].{fk}", fc.get(fk), "pct", entities=ents)
            for dk in ("targetPeriod", "topDriverPeriod"):
                self._add_date(fc.get(dk), entities=ents, is_global=(dk == "targetPeriod"))

        for cname, c_ent in seen_country_names.items():
            alias_pairs.append((cname, c_ent))

        # 5. Global Pulse
        gp = self.payload.get("globalPulse") or {}
        if isinstance(gp, dict) and gp:
            self._add_date(gp.get("asOfDate"), entities=[], is_global=True)
            for gs in gp.get("series") or []:
                skey = str(gs.get("seriesKey") or "")
                label = str(gs.get("label") or "")
                unit = str(gs.get("unit") or "").lower()
                if not skey:
                    continue
                g_ent = f"global:{skey}"
                ents = [g_ent]
                alias_pairs.append((skey, g_ent))
                if label:
                    alias_pairs.append((label, g_ent))
                for alias in GLOBAL_SERIES_ALIASES.get(skey, []):
                    alias_pairs.append((alias, g_ent))

                lvl_group = "bps" if "bps" in unit else ("pct" if unit in {"%", "pp"} else "number")
                self._add_val(
                    f"globalPulse[{skey}].level", gs.get("level"), lvl_group, entities=ents, is_global=True
                )
                self._add_val(
                    f"globalPulse[{skey}].wowChg", gs.get("wowChg"), lvl_group, entities=ents, is_global=True
                )
                self._add_val(
                    f"globalPulse[{skey}].momChg", gs.get("momChg"), lvl_group, entities=ents, is_global=True
                )
                for pk in ("wowPct", "momPct", "qoq3m3mPct", "yoyPct", "ytdPct", "percentile2000"):
                    self._add_val(
                        f"globalPulse[{skey}].{pk}", gs.get(pk), "pct", entities=ents, is_global=True
                    )
                for dk in ("date", "period"):
                    self._add_date(gs.get(dk), entities=ents, is_global=True)

        # 6. GaR Pulse
        gar = self.payload.get("garPulse") or {}
        if isinstance(gar, dict) and gar:
            gar_ent = "global:GAR_PULSE"
            alias_pairs.extend(
                [("Growth-at-Risk", gar_ent), ("GaR", gar_ent), ("GaR Pulse", gar_ent)]
            )
            self._add_date(gar.get("asOfDate"), entities=[gar_ent], is_global=True)
            self._add_val(
                "garPulse.g10MedianFci", gar.get("g10MedianFci"), "number", entities=[gar_ent], is_global=True
            )
            self._add_val(
                "garPulse.emMedianFci", gar.get("emMedianFci"), "number", entities=[gar_ent], is_global=True
            )
            self._add_val(
                "garPulse.medianGar5_4qPct", gar.get("medianGar5_4qPct"), "pct", entities=[gar_ent], is_global=True
            )
            self._add_val(
                "garPulse.stressedCount", gar.get("stressedCount"), "number", entities=[gar_ent], is_global=True
            )
            ts = gar.get("largest4wTailShift")
            if isinstance(ts, dict):
                ts_iso = str(ts.get("countryIso") or "")
                ts_ents = [gar_ent] + ([f"country:{ts_iso}"] if ts_iso else [])
                self._add_val(
                    "garPulse.largest4wTailShift.chg4wGar5Pp",
                    ts.get("chg4wGar5Pp"),
                    "pct",
                    entities=ts_ents,
                    is_global=True,
                )

        # Deduplicate aliases and compile word-boundary regexes (longest match first)
        dedup: dict[tuple[str, str], None] = {}
        for text, ent_id in alias_pairs:
            if text.strip():
                dedup[(text.strip(), ent_id)] = None
        sorted_aliases = sorted(dedup.keys(), key=lambda x: len(x[0]), reverse=True)
        for text, ent_id in sorted_aliases:
            # Exact-case for short 3-letter ISO codes / uppercase keys so "IND" != "in", "NOR" != "nor"
            if text.isupper() and len(text) <= 4 and text.isalpha():
                pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(text)}(?![A-Za-z0-9_])")
            else:
                pat = re.compile(
                    rf"(?<![A-Za-z0-9_]){re.escape(text)}(?![A-Za-z0-9_])",
                    re.IGNORECASE,
                )
            self.entity_matchers.append((pat, ent_id))

    def find_entity_mentions(self, line: str) -> list[tuple[int, int, str]]:
        """Return non-overlapping (start, end, entity_id) spans detected on `line`."""
        hits: list[tuple[int, int, str]] = []
        occupied = [False] * len(line)
        for pat, ent_id in self.entity_matchers:
            for m in pat.finditer(line):
                s, e = m.start(), m.end()
                if any(occupied[s:e]):
                    continue
                for i in range(s, e):
                    occupied[i] = True
                hits.append((s, e, ent_id))
        hits.sort(key=lambda x: x[0])
        return hits


def _mask_span(buf: list[str], start: int, end: int) -> None:
    for i in range(start, end):
        buf[i] = " "


def _strip_urls(line: str) -> str:
    """Blank out Markdown link target URLs and bare URLs while preserving column alignment."""
    chars = list(line)
    # Markdown link destination: [label](https://...)
    for m in re.finditer(r"\]\((https?://[^)\s]+)\)", line):
        _mask_span(chars, m.start(1), m.end(1))
    # Bare URLs
    cur = "".join(chars)
    for m in re.finditer(r"https?://[^\s)>]+", cur):
        _mask_span(chars, m.start(), m.end())
    return "".join(chars)


def _is_table_header_or_divider(line: str, next_line: str | None) -> bool:
    stripped = line.strip()
    if not stripped.startswith("|"):
        return False
    # Divider row like | :--- | :---: |
    if re.fullmatch(r"[\|\s:\-]+", stripped):
        return True
    # Header row immediately followed by a markdown table divider
    return bool(next_line is not None and re.fullmatch(r"[\|\s:\-]+", next_line.strip()))


def _extract_tokens_from_line(
    line: str,
    line_no: int,
    *,
    edition_year: int,
    edition_week_id: str,
) -> list[ExtractedToken]:
    """Extract dates, basis points, percentages, currency figures, and plain numbers."""
    clean = _strip_urls(line)
    chars = list(clean)
    tokens: list[ExtractedToken] = []

    # Mask edition weekId (e.g. 2026-W50-Thu)
    if edition_week_id:
        for m in re.finditer(re.escape(edition_week_id), clean):
            _mask_span(chars, m.start(), m.end())

    # 1. Dates & Periods (extracted BEFORE structural masking so 2026-Q4 / Q3 2026 are verified)
    cur = "".join(chars)
    # 1a. ISO dates: YYYY-MM-DD
    for m in re.finditer(r"(?<![A-Za-z0-9_])(20\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])(?![A-Za-z0-9_])", cur):
        tokens.append(ExtractedToken(line_no, m.start(), "date", m.group(0), m.group(0)))
        _mask_span(chars, m.start(), m.end())

    # 1b. ISO quarters: YYYY-Q[1-4]
    cur = "".join(chars)
    for m in re.finditer(r"(?<![A-Za-z0-9_])(20\d{2})-Q([1-4])(?![A-Za-z0-9_])", cur):
        tokens.append(ExtractedToken(line_no, m.start(), "date", m.group(0), m.group(0)))
        _mask_span(chars, m.start(), m.end())

    # 1c. Prose quarters: Q3 2026
    cur = "".join(chars)
    for m in re.finditer(r"\bQ([1-4])\s+(20\d{2})\b", cur):
        norm = f"{m.group(2)}-Q{m.group(1)}"
        tokens.append(ExtractedToken(line_no, m.start(), "date", m.group(0), norm))
        _mask_span(chars, m.start(), m.end())

    # 1d. ISO year-month: YYYY-MM
    cur = "".join(chars)
    for m in re.finditer(r"(?<![A-Za-z0-9_])(20\d{2})-(0[1-9]|1[0-2])(?![A-Za-z0-9_-])", cur):
        tokens.append(ExtractedToken(line_no, m.start(), "date", m.group(0), m.group(0)))
        _mask_span(chars, m.start(), m.end())

    # 1e. Prose Month + Day range: Dec 10-11 / Dec 10–11, 2026
    cur = "".join(chars)
    for m in re.finditer(
        rf"\b({MONTH_NAMES_RE})\.?\s+([0-3]?\d)\s*[–-]\s*([0-3]?\d)(?:,?\s*(20\d{{2}}))?\b",
        cur,
    ):
        mon = MONTH_MAP[m.group(1).lower()]
        d1, d2 = int(m.group(2)), int(m.group(3))
        yr = int(m.group(4)) if m.group(4) else edition_year
        if 1 <= d1 <= 31 and 1 <= d2 <= 31:
            tokens.append(
                ExtractedToken(line_no, m.start(), "date", m.group(0), f"{yr:04d}-{mon:02d}-{d1:02d}")
            )
            tokens.append(
                ExtractedToken(line_no, m.start(), "date", m.group(0), f"{yr:04d}-{mon:02d}-{d2:02d}")
            )
            _mask_span(chars, m.start(), m.end())

    # 1f. Prose Month + Day: Dec 10 / December 10, 2026
    cur = "".join(chars)
    for m in re.finditer(
        rf"\b({MONTH_NAMES_RE})\.?\s+([0-3]?\d)(?:,?\s*(20\d{{2}}))?\b",
        cur,
    ):
        mon = MONTH_MAP[m.group(1).lower()]
        day = int(m.group(2))
        yr = int(m.group(3)) if m.group(3) else edition_year
        if 1 <= day <= 31:
            norm = f"{yr:04d}-{mon:02d}-{day:02d}" if m.group(3) else f"{mon:02d}-{day:02d}"
            tokens.append(ExtractedToken(line_no, m.start(), "date", m.group(0), norm))
            _mask_span(chars, m.start(), m.end())

    # 1g. Prose Month + Year: Nov 2026 / October 2026
    cur = "".join(chars)
    for m in re.finditer(rf"\b({MONTH_NAMES_RE})\.?\s+(20\d{{2}})\b", cur):
        mon = MONTH_MAP[m.group(1).lower()]
        yr = int(m.group(2))
        tokens.append(ExtractedToken(line_no, m.start(), "date", m.group(0), f"{yr:04d}-{mon:02d}"))
        _mask_span(chars, m.start(), m.end())

    # 2. Mask structural labels (G10, EA20, 45D, 10Y, +4Q, 5-year, etc.)
    cur = "".join(chars)
    for m in STRUCTURAL_LABEL_RE.finditer(cur):
        _mask_span(chars, m.start(), m.end())

    # Mask backticked identifier codes containing digits (e.g. `YIELD_10Y`, `GDP_QOQ_LOG`, `EA20.POLICY_RATE`)
    cur = "".join(chars)
    for m in re.finditer(r"`[A-Za-z][A-Za-z0-9_.\-]*`", cur):
        _mask_span(chars, m.start(), m.end())

    # 3. Basis points: -9bp, +25 bps, 157.0 bps
    cur = "".join(chars)
    for m in re.finditer(r"(?<![A-Za-z0-9_])([+-]?\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:bps|bp)\b", cur, re.IGNORECASE):
        raw = m.group(0)
        num_str = m.group(1)
        val = float(num_str.replace(",", ""))
        has_sign = num_str.startswith(("+", "-"))
        prefix = clean[max(0, m.start() - 35) : m.start()]
        allow_neg = (not has_sign) and bool(DOWNWARD_VERB_RE.search(prefix))
        tokens.append(ExtractedToken(line_no, m.start(), "bps", raw, val, has_sign, allow_neg))
        _mask_span(chars, m.start(), m.end())

    # 4. Percentages & percentage points: +3.73%, -0.35pp
    cur = "".join(chars)
    for m in re.finditer(r"(?<![A-Za-z0-9_])([+-]?\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:%|pp\b)", cur, re.IGNORECASE):
        raw = m.group(0)
        num_str = m.group(1)
        val = float(num_str.replace(",", ""))
        has_sign = num_str.startswith(("+", "-"))
        prefix = clean[max(0, m.start() - 35) : m.start()]
        allow_neg = (not has_sign) and bool(DOWNWARD_VERB_RE.search(prefix))
        tokens.append(ExtractedToken(line_no, m.start(), "percentage", raw, val, has_sign, allow_neg))
        _mask_span(chars, m.start(), m.end())

    # 5. Currency / dollar amounts: -$120.27, $83.33, $12,232.35
    cur = "".join(chars)
    for m in re.finditer(r"([+-]?)\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)", cur):
        raw = m.group(0)
        sign = m.group(1)
        val = float(f"{sign}{m.group(2).replace(',', '')}")
        has_sign = sign in {"+", "-"}
        tokens.append(ExtractedToken(line_no, m.start(), "currency", raw, val, has_sign, False))
        _mask_span(chars, m.start(), m.end())

    # 6. Plain numbers (including z=-0.33, counts like 618, table cells like +0.64)
    cur = "".join(chars)
    for m in re.finditer(r"(?<![A-Za-z0-9_.])([+-]?\d+(?:,\d{3})*(?:\.\d+)?)(?![A-Za-z0-9_])", cur):
        raw = m.group(0)
        val = float(raw.replace(",", ""))
        has_sign = raw.startswith(("+", "-"))
        prefix = clean[max(0, m.start() - 35) : m.start()]
        allow_neg = (not has_sign) and bool(DOWNWARD_VERB_RE.search(prefix))
        tokens.append(ExtractedToken(line_no, m.start(), "number", raw, val, has_sign, allow_neg))
        _mask_span(chars, m.start(), m.end())

    tokens.sort(key=lambda t: t.col)
    return tokens


def _resolve_scope(
    tok: ExtractedToken,
    mentions: list[tuple[int, int, str]],
    index: MetricsIndex,
) -> tuple[str, list[MetricValue], set[str]]:
    """Determine the entity scope (label, candidate values, candidate dates) for a token."""
    if not mentions:
        return "global", list(index.global_values), set(index.global_dates)

    # Check if the line starts with a bold/header country + canonicalId prefix (e.g. "United States (`USA.CPI_HEADLINE`, `USA.CPI_CORE`)")
    # vs. a multi-country prose list ("Netherlands jumped ..., Italy rebounded ..., Austria firmed ...").
    preceding = [m for m in mentions if m[0] < tok.col]
    following = [m for m in mentions if m[0] >= tok.col]

    active_ids: list[str] = []
    if preceding:
        # Take the nearest preceding non-release entity (country/global) AND any release IDs belonging to that same country
        last_ent = preceding[-1][2]
        if last_ent.startswith("release:"):
            # Include all release IDs for the same country listed together before this token
            c_iso = last_ent.split(":", 1)[1].split(".", 1)[0]
            same_c_releases = [
                m[2]
                for m in preceding
                if m[2].startswith(f"release:{c_iso}.")
            ]
            # If the same line mentions multiple releases for that country, check all of them;
            # if only one release was named, scope tightly to that single release.
            active_ids = list(dict.fromkeys(same_c_releases))
            # Include country dates (e.g. release dates) without widening numeric pool if single release
        else:
            active_ids = [last_ent]
            # If a country was named right before release IDs, prefer specific release IDs only if they precede token
            if last_ent.startswith("country:"):
                c_iso = last_ent.split(":", 1)[1]
                rel_matches = [m[2] for m in preceding if m[2].startswith(f"release:{c_iso}.")]
                if rel_matches:
                    active_ids = list(dict.fromkeys(rel_matches))
    elif following:
        active_ids = [following[0][2]]

    vals: list[MetricValue] = []
    dts: set[str] = set(index.global_dates)
    for eid in active_ids:
        pool = index.pools.get(eid)
        if pool is not None:
            vals.extend(pool.values)
            dts.update(pool.dates)

    # Also allow global stats/edition counts when a line mentions a country in headline summary
    # (e.g. "Largest 45D 2026-Q4 upgrade: GBR (+0.64pp)") — global dates are already included.
    if not vals:
        return "global", list(index.global_values), set(index.global_dates)

    scope_label = ",".join(active_ids)
    return scope_label, vals, dts


def _unit_compatible(token_kind: str, metric_unit_group: str) -> bool:
    if token_kind == "percentage":
        return metric_unit_group == "pct"
    if token_kind == "bps":
        return metric_unit_group == "bps"
    if token_kind == "currency":
        return metric_unit_group == "number"
    # Plain numbers (e.g. table cells like "+0.64" or counts like "618" or "z=-0.33")
    return True


def _check_numeric_token(
    tok: ExtractedToken,
    candidates: list[MetricValue],
    tolerance: float,
) -> tuple[bool, dict[str, Any] | None]:
    """Check numeric token against candidate pool; return (matched, closest_candidate_info)."""
    assert isinstance(tok.parsed_value, float)
    val = tok.parsed_value

    compat = [c for c in candidates if _unit_compatible(tok.kind, c.unit_group)]
    search_pool = compat if compat else candidates
    if not search_pool:
        return False, None

    best_cand: MetricValue | None = None
    best_diff = float("inf")

    for cand in compat:
        diff = abs(val - cand.value)
        if tok.allow_negated:
            diff = min(diff, abs(-val - cand.value))
        if diff < best_diff:
            best_diff = diff
            best_cand = cand
        if diff <= tolerance + 1e-12:
            return True, None

    # If no unit-compatible match, still find closest overall candidate for diagnostics
    if best_cand is None:
        for cand in search_pool:
            diff = abs(val - cand.value)
            if diff < best_diff:
                best_diff = diff
                best_cand = cand

    closest = (
        {
            "path": best_cand.path,
            "value": best_cand.value,
            "unitGroup": best_cand.unit_group,
            "diff": round(best_diff, 4),
        }
        if best_cand is not None
        else None
    )
    return False, closest


def _check_date_token(tok: ExtractedToken, valid_dates: set[str]) -> bool:
    assert isinstance(tok.parsed_value, str)
    norm = tok.parsed_value
    if norm in valid_dates:
        return True
    # Also allow MM-DD match if full YYYY-MM-DD exists in valid_dates
    return bool(len(norm) == 10 and norm[5:] in valid_dates)


def verify_draft(
    metrics_payload: dict[str, Any],
    draft_text: str,
    *,
    tolerance: float = 0.05,
    ignore_sections: list[str] | None = None,
    metrics_path: str = "",
    draft_path: str = "",
) -> dict[str, Any]:
    """Verify every extracted number, percentage, bps, currency figure, and date in `draft_text`."""
    index = MetricsIndex(metrics_payload)
    ignored = [s.strip().lower() for s in (ignore_sections or []) if s.strip()]

    lines = draft_text.splitlines()
    in_ignored_section = False
    ignored_heading_level = 0
    in_code_fence = False

    total_extracted = 0
    matched_count = 0
    numbers_checked = 0
    dates_checked = 0
    mismatches: list[dict[str, Any]] = []

    for i, line in enumerate(lines):
        line_no = i + 1
        stripped = line.strip()

        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence:
            continue

        # Track Markdown headings for optional --ignore-section filtering
        heading_match = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading_match:
            lvl = len(heading_match.group(1))
            title_low = heading_match.group(2).strip().lower()
            if ignored and any(ig in title_low for ig in ignored):
                in_ignored_section = True
                ignored_heading_level = lvl
                continue
            if in_ignored_section and lvl <= ignored_heading_level:
                in_ignored_section = False
                ignored_heading_level = 0

        if in_ignored_section:
            continue

        next_line = lines[i + 1] if i + 1 < len(lines) else None
        if _is_table_header_or_divider(line, next_line):
            continue

        mentions = index.find_entity_mentions(_strip_urls(line))
        tokens = _extract_tokens_from_line(
            line,
            line_no,
            edition_year=index.edition_year,
            edition_week_id=index.edition_week_id,
        )

        for tok in tokens:
            total_extracted += 1
            scope_label, cand_vals, cand_dates = _resolve_scope(tok, mentions, index)

            if tok.kind == "date":
                dates_checked += 1
                if _check_date_token(tok, cand_dates):
                    matched_count += 1
                else:
                    mismatches.append(
                        {
                            "line": tok.line,
                            "kind": "date",
                            "raw": tok.raw,
                            "parsedValue": tok.parsed_value,
                            "entity": scope_label,
                            "reason": f"Date/period '{tok.parsed_value}' not found in metrics for scope '{scope_label}'",
                            "closestCandidate": None,
                            "context": stripped[:160],
                        }
                    )
            else:
                numbers_checked += 1
                ok, closest = _check_numeric_token(tok, cand_vals, tolerance)
                # If a country-scoped line also references aggregate edition stats (e.g., global headline line),
                # fall back to global stats ONLY for integer counts when no entity-specific candidate is close.
                if (
                    not ok
                    and scope_label != "global"
                    and tok.kind == "number"
                    and not tok.has_explicit_sign
                    and isinstance(tok.parsed_value, float)
                    and tok.parsed_value.is_integer()
                ):
                    ok_global, _ = _check_numeric_token(tok, index.global_values, tolerance)
                    if ok_global:
                        ok = True
                if ok:
                    matched_count += 1
                else:
                    mismatches.append(
                        {
                            "line": tok.line,
                            "kind": tok.kind,
                            "raw": tok.raw,
                            "parsedValue": tok.parsed_value,
                            "entity": scope_label,
                            "reason": (
                                f"Value {tok.raw} ({tok.parsed_value}) not within +/-{tolerance} "
                                f"of any compatible metric in scope '{scope_label}'"
                            ),
                            "closestCandidate": closest,
                            "context": stripped[:160],
                        }
                    )

    return {
        "status": "pass" if not mismatches else "fail",
        "metricsPath": metrics_path,
        "draftPath": draft_path,
        "tolerance": tolerance,
        "summary": {
            "totalExtracted": total_extracted,
            "matched": matched_count,
            "mismatches": len(mismatches),
            "numbersChecked": numbers_checked,
            "datesChecked": dates_checked,
        },
        "mismatches": mismatches,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify numbers, percentages, basis points, and dates in a weekly draft against canonical metrics.json."
    )
    parser.add_argument(
        "--metrics",
        required=True,
        type=Path,
        help="Path to canonical rounded metrics.json generated by econwatch report weekly.",
    )
    parser.add_argument(
        "--draft",
        required=True,
        type=Path,
        help="Path to Markdown or text weekly summary draft to verify.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.05,
        help="Strict absolute rounding tolerance for numeric checks (default: 0.05).",
    )
    parser.add_argument(
        "--ignore-section",
        action="append",
        default=[],
        help="Optional Markdown heading substring to skip (repeatable, e.g. 'What Others Are Saying').",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.tolerance < 0:
        print(json.dumps({"status": "error", "error": "--tolerance must be non-negative"}), file=sys.stderr)
        return 2

    try:
        metrics_payload = json.loads(args.metrics.read_text(encoding="utf-8"))
        draft_text = args.draft.read_text(encoding="utf-8")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}), file=sys.stderr)
        return 2

    report = verify_draft(
        metrics_payload,
        draft_text,
        tolerance=args.tolerance,
        ignore_sections=args.ignore_section,
        metrics_path=str(args.metrics),
        draft_path=str(args.draft),
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
