"""Bank of Canada Valet REST API connector."""

from __future__ import annotations

from datetime import date

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from econwatch.config import CompiledRegistryRow
from econwatch.connectors.base import (
    BaseConnector,
    ConnectorFetchResult,
    RawObservation,
    normalize_period,
    parse_clean_float,
)

BOC_VALET_URL = "https://www.bankofcanada.ca/valet/observations"


class _TransientBoCError(Exception):
    pass


class BoCValetConnector(BaseConnector):
    """Official Bank of Canada Valet API connector for Canadian yields and macro series."""

    provider_name = "BOC_VALET"

    @retry(
        retry=retry_if_exception_type((_TransientBoCError, httpx.TransportError)),
        wait=wait_exponential(multiplier=0.8, min=0.8, max=8.0),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _fetch(self, client: httpx.Client, series_Ids: list[str], start_iso: str) -> dict:
        joined = ",".join(series_Ids)
        resp = client.get(f"{BOC_VALET_URL}/{joined}/json", params={"start_date": start_iso})
        if resp.status_code in {429, 500, 502, 503, 504}:
            raise _TransientBoCError(f"BoC Valet HTTP {resp.status_code}")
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

        start_iso = (start_date or date(1995, 1, 1)).isoformat()
        by_id: dict[str, list[CompiledRegistryRow]] = {}
        for r in series_rows:
            by_id.setdefault(r.series_id, []).append(r)

        with httpx.Client(timeout=25.0) as client:
            try:
                payload = self._fetch(client, list(by_id.keys()), start_iso)
                res.http_requests_count += 1
                counts: dict[str, int] = {r.series_uid: 0 for r in series_rows}

                for obs in payload.get("observations", []):
                    raw_d = obs.get("d")
                    if not raw_d:
                        continue
                    for sid, target_rows in by_id.items():
                        cell = obs.get(sid)
                        if not isinstance(cell, dict):
                            continue
                        val = parse_clean_float(cell.get("v"))
                        if val is None:
                            continue
                        for row in target_rows:
                            obs_dt, label = normalize_period(raw_d, row.frequency)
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

                for r in series_rows:
                    if counts[r.series_uid] > 0:
                        res.succeeded_uids.add(r.series_uid)
                    else:
                        res.failed_uids[r.series_uid] = "0 observations returned from BoC Valet"
            except Exception as exc:
                for r in series_rows:
                    res.failed_uids[r.series_uid] = str(exc)

        return res
