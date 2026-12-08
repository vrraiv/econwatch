"""Direct ASEAN Open Data connectors: Malaysia OpenDOSM and Singapore SingStat TableBuilder."""

from __future__ import annotations

import re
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

OPENDOSM_URL = "https://api.data.gov.my/data-catalogue"
SINGSTAT_URL = "https://tablebuilder.singstat.gov.sg/api/table/tabledata"


class _TransientAseanError(Exception):
    pass


class OpenDOSMConnector(BaseConnector):
    """Official Department of Statistics Malaysia OpenDOSM JSON API (live 2026-Q3 Real GDP)."""

    provider_name = "OPENDOSM"

    def __init__(self, settings: Settings, *, min_interval_sec: float = 0.3) -> None:
        super().__init__(settings)
        self.min_interval_sec = min_interval_sec
        self._last_req_ts = 0.0

    def _pace(self) -> None:
        elapsed = time.monotonic() - self._last_req_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_req_ts = time.monotonic()

    @retry(
        retry=retry_if_exception_type((_TransientAseanError, httpx.TransportError)),
        wait=wait_exponential(multiplier=1.0, min=1.0, max=12.0),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _fetch_catalogue(self, client: httpx.Client, dataset_id: str) -> list[dict]:
        self._pace()
        resp = client.get(
            OPENDOSM_URL,
            params={"id": dataset_id, "limit": "500", "sort": "-date"},
            headers={"User-Agent": "econwatch/0.1"},
        )
        if resp.status_code in {429, 500, 502, 503, 504}:
            raise _TransientAseanError(f"OpenDOSM HTTP {resp.status_code}")
        resp.raise_for_status()
        data = resp.json()
        return data if isinstance(data, list) else []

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
        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            for row in series_rows:
                ds_id = row.provider_dataset or row.series_id.split(":")[0]
                target_series = str((row.metadata_json or {}).get("series_filter", "abs"))
                try:
                    items = self._fetch_catalogue(client, ds_id)
                    res.http_requests_count += 1
                    count = 0
                    for rec in items:
                        if target_series and str(rec.get("series", "")) != target_series:
                            continue
                        raw_dt = str(rec.get("date", "")).strip()
                        val = parse_clean_float(rec.get("value"))
                        if val is None or not raw_dt:
                            continue
                        try:
                            obs_dt, label = normalize_period(raw_dt, row.frequency)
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
                        count += 1
                    if count > 0:
                        res.succeeded_uids.add(row.series_uid)
                    else:
                        res.failed_uids[row.series_uid] = (
                            f"OpenDOSM {ds_id} returned 0 rows for series={target_series}"
                        )
                except Exception as exc:
                    res.failed_uids[row.series_uid] = str(exc)

        return res


class SingStatConnector(BaseConnector):
    """Official Singapore Department of Statistics TableBuilder API (live chained quarterly GDP)."""

    provider_name = "SINGSTAT"

    def __init__(self, settings: Settings, *, min_interval_sec: float = 0.3) -> None:
        super().__init__(settings)
        self.min_interval_sec = min_interval_sec
        self._last_req_ts = 0.0

    def _pace(self) -> None:
        elapsed = time.monotonic() - self._last_req_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_req_ts = time.monotonic()

    @retry(
        retry=retry_if_exception_type((_TransientAseanError, httpx.TransportError)),
        wait=wait_exponential(multiplier=1.0, min=1.0, max=12.0),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _fetch_table(self, client: httpx.Client, table_id: str) -> dict:
        self._pace()
        resp = client.get(
            f"{SINGSTAT_URL}/{table_id}",
            headers={"User-Agent": "econwatch/0.1"},
        )
        if resp.status_code in {429, 500, 502, 503, 504}:
            raise _TransientAseanError(f"SingStat HTTP {resp.status_code}")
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
        q_re = re.compile(r"^(\d{4})\s*([1-4])Q$")

        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            for row in series_rows:
                tid = row.provider_dataset or row.series_id.split(":")[0]
                row_match = str((row.metadata_json or {}).get("row_text", "GDP")).lower()
                try:
                    payload = self._fetch_table(client, tid)
                    res.http_requests_count += 1
                    rows_data = (payload.get("Data") or {}).get("row") or []
                    chosen = None
                    for rw in rows_data:
                        if row_match in str(rw.get("rowText", "")).lower():
                            chosen = rw
                            break
                    if chosen is None and rows_data:
                        chosen = rows_data[0]

                    count = 0
                    if chosen:
                        for col in chosen.get("columns") or []:
                            key = str(col.get("key", "")).strip()
                            val = parse_clean_float(col.get("value"))
                            if val is None or not key:
                                continue
                            m = q_re.match(key)
                            raw_t = f"{m.group(1)}-Q{m.group(2)}" if m else key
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
                            count += 1

                    if count > 0:
                        res.succeeded_uids.add(row.series_uid)
                    else:
                        res.failed_uids[row.series_uid] = f"SingStat {tid} returned 0 observations"
                except Exception as exc:
                    res.failed_uids[row.series_uid] = str(exc)

        return res
