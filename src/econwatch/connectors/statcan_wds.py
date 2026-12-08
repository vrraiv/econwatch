"""Direct Statistics Canada Web Data Service (WDS) vector connector."""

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

STATCAN_WDS_URL = "https://www150.statcan.gc.ca/t1/wds/rest/getDataFromVectorsAndLatestNPeriods"


class _TransientStatCanError(Exception):
    pass


class StatCanWDSConnector(BaseConnector):
    """Official Statistics Canada Web Data Service connector (live 2026-Q3 GDP & CPI vectors)."""

    provider_name = "STATCAN_WDS"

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
        retry=retry_if_exception_type((_TransientStatCanError, httpx.TransportError)),
        wait=wait_exponential(multiplier=1.0, min=1.0, max=12.0),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _post_vectors(self, client: httpx.Client, payload: list[dict[str, int]]) -> list[dict]:
        self._pace()
        resp = client.post(
            STATCAN_WDS_URL,
            json=payload,
            headers={"User-Agent": "econwatch/0.1"},
        )
        if resp.status_code in {429, 500, 502, 503, 504}:
            raise _TransientStatCanError(f"StatCan WDS HTTP {resp.status_code}")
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
        vec_map: dict[int, CompiledRegistryRow] = {}
        payload: list[dict[str, int]] = []
        for row in series_rows:
            vid_str = row.series_id.lstrip("vV").strip()
            if not vid_str.isdigit():
                res.failed_uids[row.series_uid] = f"Invalid StatCan vector id: {row.series_id}"
                continue
            vid = int(vid_str)
            vec_map[vid] = row
            n_periods = 400 if row.frequency == "M" else 160
            payload.append({"vectorId": vid, "latestN": n_periods})

        if not payload:
            return res

        with httpx.Client(timeout=35.0, follow_redirects=True) as client:
            for i in range(0, len(payload), 25):
                chunk = payload[i : i + 25]
                try:
                    items = self._post_vectors(client, chunk)
                    res.http_requests_count += 1
                    for item in items:
                        if item.get("status") != "SUCCESS":
                            continue
                        obj = item.get("object") or {}
                        vid = int(obj.get("vectorId", -1))
                        row = vec_map.get(vid)
                        if row is None:
                            continue
                        count = 0
                        for dp in obj.get("vectorDataPoint") or []:
                            ref_per = str(dp.get("refPer") or "")
                            val = parse_clean_float(dp.get("value"))
                            if val is None or not ref_per:
                                continue
                            try:
                                obs_dt, label = normalize_period(ref_per, row.frequency)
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
                                f"StatCan v{vid} returned 0 observations"
                            )
                except Exception as exc:
                    for entry in chunk:
                        row = vec_map.get(entry["vectorId"])
                        if row:
                            res.failed_uids[row.series_uid] = str(exc)

        for row in vec_map.values():
            if row.series_uid not in res.succeeded_uids and row.series_uid not in res.failed_uids:
                res.failed_uids[row.series_uid] = f"StatCan vector {row.series_id} missing in response"

        return res
