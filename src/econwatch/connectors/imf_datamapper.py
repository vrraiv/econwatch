"""Direct IMF DataMapper API connector (WEO global macro incl. Taiwan & non-OECD EMs)."""

from __future__ import annotations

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

IMF_DATAMAPPER_URL = "https://www.imf.org/external/datamapper/api/v1"


class _TransientIMFError(Exception):
    pass


class IMFDataMapperConnector(BaseConnector):
    """Official IMF DataMapper REST API (1 request per indicator across all economies incl. TWN).

    Strictly filters out future WEO projection years (> current_year) so only realized/current-year
    observations enter the `observations` table.
    """

    provider_name = "IMF_DATAMAPPER"

    @retry(
        retry=retry_if_exception_type((_TransientIMFError, httpx.TransportError)),
        wait=wait_exponential(multiplier=0.8, min=0.8, max=10.0),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _fetch_indicator(self, client: httpx.Client, imf_ind: str) -> dict:
        resp = client.get(f"{IMF_DATAMAPPER_URL}/{imf_ind}")
        if resp.status_code in {429, 500, 502, 503, 504}:
            raise _TransientIMFError(f"IMF DataMapper HTTP {resp.status_code}")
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

        min_year = (start_date or date(1995, 1, 1)).year
        # Strictly completed historical years only (exclude current-year & future WEO projections)
        max_year = date.today().year - 1

        by_indicator: dict[str, list[CompiledRegistryRow]] = {}
        for row in series_rows:
            by_indicator.setdefault(row.series_id, []).append(row)

        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            for imf_ind, rows in by_indicator.items():
                try:
                    payload = self._fetch_indicator(client, imf_ind)
                    res.http_requests_count += 1
                    country_map = payload.get("values", {}).get(imf_ind, {})

                    for row in rows:
                        # IMF DataMapper uses standard ISO3 (and 'EURO' for Euro Area)
                        key_iso = str(
                            (row.metadata_json or {}).get("imf_dm_code")
                            or ("EURO" if row.country_iso == "EA20" else row.country_iso)
                        )
                        yr_dict = country_map.get(key_iso, {})
                        added = 0
                        for yr_str, raw_v in sorted(yr_dict.items()):
                            if not yr_str.isdigit():
                                continue
                            yr = int(yr_str)
                            if yr < min_year or yr > max_year:
                                continue
                            val = parse_clean_float(raw_v)
                            if val is None:
                                continue
                            obs_dt, label = normalize_period(yr_str, row.frequency)
                            res.observations.append(
                                RawObservation(
                                    series_uid=row.series_uid,
                                    canonical_id=row.canonical_id,
                                    obs_date=obs_dt,
                                    period_label=label,
                                    value_raw=val,
                                    is_provisional=(yr == max_year),
                                )
                            )
                            added += 1
                        if added > 0:
                            res.succeeded_uids.add(row.series_uid)
                        else:
                            res.failed_uids[row.series_uid] = (
                                f"IMF DataMapper {imf_ind} absent for {key_iso}"
                            )
                except Exception as exc:
                    for row in rows:
                        res.failed_uids[row.series_uid] = str(exc)

        return res
