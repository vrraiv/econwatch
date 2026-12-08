"""Direct OECD SDMX 3.0 Dissemination API connector (live 2026-Q3 QNA & 2026-10/11 CPI)."""

from __future__ import annotations

import csv
import io
import time
from datetime import date

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from econwatch.config import CompiledRegistryRow, Settings
from econwatch.connectors.base import (
    BaseConnector,
    ConnectorFetchResult,
    RawObservation,
    normalize_period,
    parse_clean_float,
)

OECD_SDMX_URL = "https://sdmx.oecd.org/public/rest/data"


class _TransientOECDError(Exception):
    pass


class OECDDirectConnector(BaseConnector):
    """Batched direct OECD SDMX CSV connector bypassing DBnomics mirror lag."""

    provider_name = "OECD_DIRECT"

    def __init__(self, settings: Settings, *, min_interval_sec: float = 0.6) -> None:
        super().__init__(settings)
        self.min_interval_sec = min_interval_sec
        self._last_req_ts = 0.0

    def _pace(self) -> None:
        elapsed = time.monotonic() - self._last_req_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_req_ts = time.monotonic()

    @retry(
        retry=retry_if_exception_type((_TransientOECDError, httpx.TransportError)),
        wait=wait_exponential(multiplier=1.5, min=2.0, max=20.0),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _fetch_csv(self, client: httpx.Client, url: str, params: dict[str, str]) -> str:
        self._pace()
        resp = client.get(url, params=params)
        if resp.status_code in {429, 500, 502, 503, 504}:
            raise _TransientOECDError(f"OECD SDMX HTTP {resp.status_code}")
        if resp.status_code == 404:
            return ""
        resp.raise_for_status()
        return resp.text

    def fetch_batch(
        self,
        series_rows: list[CompiledRegistryRow],
        *,
        start_date: date | None = None,
    ) -> ConnectorFetchResult:
        res = ConnectorFetchResult(provider=self.provider_name)
        if not series_rows:
            return res

        min_dt = start_date or date(1995, 1, 1)

        # Group series by (provider_dataset, key_template_with_{REF_AREA}) so all countries share 1 HTTP call
        groups: dict[tuple[str, str], list[tuple[str, CompiledRegistryRow]]] = {}
        for row in series_rows:
            ds = row.provider_dataset  # e.g. "OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA"
            if not ds:
                res.failed_uids[row.series_uid] = "Missing OECD agency,dataflow in provider_dataset"
                continue
            ref_area = str((row.metadata_json or {}).get("oecd_ref_area") or row.country_iso)
            # Replace ref_area token in series_id to form a batch template
            parts = row.series_id.split(".")
            replaced = False
            tmpl_parts: list[str] = []
            for p in parts:
                if not replaced and p == ref_area:
                    tmpl_parts.append("{REF_AREA}")
                    replaced = True
                else:
                    tmpl_parts.append(p)
            key_tmpl = ".".join(tmpl_parts) if replaced else row.series_id
            groups.setdefault((ds, key_tmpl), []).append((ref_area, row))

        with httpx.Client(
            timeout=40.0,
            follow_redirects=True,
            headers={"User-Agent": "econwatch/0.1 (+https://github.com/vrraiv/econwatch)"},
        ) as client:
            for (ds, key_tmpl), items in groups.items():
                ref_map: dict[str, list[CompiledRegistryRow]] = {}
                for ref_area, row in items:
                    ref_map.setdefault(ref_area, []).append(row)

                freq = items[0][1].frequency
                since_str = (
                    f"{min_dt.year}-Q{(min_dt.month - 1) // 3 + 1}"
                    if freq == "Q"
                    else min_dt.strftime("%Y-%m")
                )

                # Batch up to 16 countries per request to keep URL concise and fast
                ref_list = sorted(ref_map.keys())
                counts: dict[str, int] = {r.series_uid: 0 for _, r in items}

                for chunk_i in range(0, len(ref_list), 16):
                    chunk_refs = ref_list[chunk_i : chunk_i + 16]
                    if "{REF_AREA}" in key_tmpl:
                        full_key = key_tmpl.replace("{REF_AREA}", "+".join(chunk_refs))
                    else:
                        full_key = key_tmpl

                    url = f"{OECD_SDMX_URL}/{ds},/{full_key}"
                    try:
                        text = self._fetch_csv(
                            client,
                            url,
                            {"startPeriod": since_str, "format": "csvfile"},
                        )
                        res.http_requests_count += 1
                        if not text.strip():
                            continue

                        reader = csv.DictReader(io.StringIO(text))
                        for rec in reader:
                            ref = rec.get("REF_AREA") or rec.get("LOCATION") or ""
                            raw_t = rec.get("TIME_PERIOD") or ""
                            val = parse_clean_float(rec.get("OBS_VALUE"))
                            if val is None or not raw_t or ref not in ref_map:
                                continue
                            for row in ref_map[ref]:
                                try:
                                    obs_dt, label = normalize_period(raw_t, row.frequency)
                                except ValueError:
                                    continue
                                if obs_dt < min_dt:
                                    continue
                                res.observations.append(
                                    RawObservation(
                                        series_uid=row.series_uid,
                                        canonical_id=row.canonical_id,
                                        obs_date=obs_dt,
                                        period_label=label,
                                        value_raw=val,
                                    )
                                )
                                counts[row.series_uid] += 1
                    except Exception as exc:
                        for ref in chunk_refs:
                            for row in ref_map[ref]:
                                res.failed_uids[row.series_uid] = str(exc)

                for _, row in items:
                    if counts[row.series_uid] > 0:
                        res.succeeded_uids.add(row.series_uid)
                    elif row.series_uid not in res.failed_uids:
                        res.failed_uids[row.series_uid] = (
                            f"OECD_DIRECT {ds} returned 0 observations for {row.series_id}"
                        )

        return res
