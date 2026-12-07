"""Batched DBnomics v22 multi-series connector with strict pagination handling."""

from __future__ import annotations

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

DBNOMICS_SERIES_URL = "https://api.db.nomics.world/v22/series"


class _TransientDBnomicsError(Exception):
    pass


class DBnomicsConnector(BaseConnector):
    """Chunked multi-series fetcher for DBnomics v22 (OECD, Eurostat, IMF, World Bank, BIS)."""

    provider_name = "DBNOMICS"

    def __init__(
        self,
        settings: Settings,
        *,
        chunk_size: int = 30,
        min_interval_sec: float = 0.2,
    ) -> None:
        super().__init__(settings)
        self.chunk_size = chunk_size
        self.min_interval_sec = min_interval_sec
        self._last_req_ts = 0.0

    def _pace(self) -> None:
        elapsed = time.monotonic() - self._last_req_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_req_ts = time.monotonic()

    @retry(
        retry=retry_if_exception_type((_TransientDBnomicsError, httpx.TransportError)),
        wait=wait_exponential(multiplier=1.0, min=1.0, max=12.0),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _get_page(self, client: httpx.Client, full_ids: list[str], offset: int, limit: int) -> dict:
        self._pace()
        resp = client.get(
            DBNOMICS_SERIES_URL,
            params={
                "series_ids": ",".join(full_ids),
                "observations": "1",
                "offset": str(offset),
                "limit": str(limit),
            },
        )
        if resp.status_code in {429, 500, 502, 503, 504}:
            raise _TransientDBnomicsError(f"DBnomics HTTP {resp.status_code}")
        resp.raise_for_status()
        return resp.json()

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

        # Map full DBnomics identifier '{provider}/{dataset}/{series_id}' -> matching registry rows
        full_id_map: dict[str, list[CompiledRegistryRow]] = {}
        for row in series_rows:
            if not row.provider_dataset:
                res.failed_uids[row.series_uid] = "Missing provider_dataset for DBNOMICS row"
                continue
            full_id = f"{row.provider_dataset}/{row.series_id}"
            full_id_map.setdefault(full_id, []).append(row)

        all_full_ids = list(full_id_map.keys())
        page_limit = max(100, self.chunk_size * 2)

        with httpx.Client(timeout=35.0) as client:
            for idx in range(0, len(all_full_ids), self.chunk_size):
                chunk_ids = all_full_ids[idx : idx + self.chunk_size]
                try:
                    offset = 0
                    docs_collected: list[dict] = []
                    while True:
                        payload = self._get_page(client, chunk_ids, offset=offset, limit=page_limit)
                        res.http_requests_count += 1
                        series_block = payload.get("series", {})
                        page_docs = series_block.get("docs", [])
                        num_found = int(series_block.get("num_found", len(page_docs)))
                        docs_collected.extend(page_docs)
                        offset += len(page_docs)
                        if not page_docs or offset >= num_found:
                            break

                    seen_full_ids: set[str] = set()
                    for doc in docs_collected:
                        full_id = f"{doc['provider_code']}/{doc['dataset_code']}/{doc['series_code']}"
                        seen_full_ids.add(full_id)
                        target_rows = full_id_map.get(full_id, [])
                        if not target_rows:
                            continue

                        periods = doc.get("period") or []
                        values = doc.get("value") or []
                        indexed_at = doc.get("indexed_at")
                        rel_dt: date | None = None
                        if isinstance(indexed_at, str) and len(indexed_at) >= 10:
                            try:
                                rel_dt = date.fromisoformat(indexed_at[:10])
                            except ValueError:
                                rel_dt = None

                        for row in target_rows:
                            added = 0
                            for raw_p, raw_v in zip(periods, values):
                                val = parse_clean_float(raw_v)
                                if val is None:
                                    continue
                                try:
                                    obs_dt, label = normalize_period(str(raw_p), row.frequency)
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
                                        official_release_date=rel_dt,
                                    )
                                )
                                added += 1
                            if added > 0:
                                res.succeeded_uids.add(row.series_uid)
                            else:
                                res.failed_uids[row.series_uid] = (
                                    "DBnomics series contained 0 observations after start_date"
                                )

                    for missing_id in set(chunk_ids) - seen_full_ids:
                        for row in full_id_map[missing_id]:
                            res.failed_uids[row.series_uid] = (
                                f"Not found on DBnomics: {missing_id}"
                            )
                except Exception as exc:
                    for fid in chunk_ids:
                        for row in full_id_map[fid]:
                            res.failed_uids[row.series_uid] = str(exc)

        return res
