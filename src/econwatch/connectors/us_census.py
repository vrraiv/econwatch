"""US Census Bureau Economic Indicators Time Series (EITS) connector."""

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

CENSUS_BASE_URL = "https://api.census.gov/data/timeseries"


class _TransientCensusError(Exception):
    pass


class USCensusConnector(BaseConnector):
    """Connector for US Census Bureau EITS endpoints (MARTS, MWTS, FTD, etc.)."""

    provider_name = "US_CENSUS"

    @retry(
        retry=retry_if_exception_type((_TransientCensusError, httpx.TransportError)),
        wait=wait_exponential(multiplier=0.8, min=0.8, max=8.0),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _fetch_table(self, client: httpx.Client, url: str, params: dict[str, str]) -> list[list[str]]:
        resp = client.get(url, params=params)
        if resp.status_code in {429, 500, 502, 503, 504}:
            raise _TransientCensusError(f"Census HTTP {resp.status_code}")
        if resp.status_code == 204:
            return []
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

        start_ym = (start_date or date(1995, 1, 1)).strftime("%Y-%m")

        with httpx.Client(timeout=25.0) as client:
            for row in series_rows:
                try:
                    dataset = row.provider_dataset
                    if not dataset:
                        raise ValueError(f"Missing provider_dataset on {row.series_uid}")

                    url = f"{CENSUS_BASE_URL}/{dataset}"
                    meta = row.metadata_json or {}
                    params: dict[str, str] = {
                        "get": "cell_value",
                        "time_slot_id": str(meta.get("time_slot_id", "0")),
                        "error_data": "no",
                        "time": f"from {start_ym}",
                    }
                    for key in ("data_type_code", "category_code", "seasonally_adj", "geo_level_code"):
                        if key in meta:
                            params[key] = str(meta[key])
                    if self.settings.census_api_key:
                        params["key"] = self.settings.census_api_key

                    rows = self._fetch_table(client, url, params)
                    res.http_requests_count += 1
                    if len(rows) <= 1:
                        res.failed_uids[row.series_uid] = "Empty payload returned by US Census API"
                        continue

                    headers = rows[0]
                    val_idx = headers.index("cell_value")
                    time_idx = headers.index("time")

                    count = 0
                    for r in rows[1:]:
                        val = parse_clean_float(r[val_idx])
                        if val is None:
                            continue
                        obs_dt, label = normalize_period(r[time_idx], row.frequency)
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
                        res.failed_uids[row.series_uid] = "No valid numeric points in Census payload"
                except Exception as exc:
                    res.failed_uids[row.series_uid] = str(exc)

        return res
