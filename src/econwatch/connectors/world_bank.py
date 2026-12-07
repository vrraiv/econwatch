"""Direct World Bank API v2 connector for global & emerging-market macro fallback coverage."""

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

WB_API_V2 = "https://api.worldbank.org/v2/country"


class _TransientWBError(Exception):
    pass


class WorldBankConnector(BaseConnector):
    """Batched World Bank v2 JSON connector (WDI real GDP components, CPI, labor, external)."""

    provider_name = "WORLD_BANK"

    @retry(
        retry=retry_if_exception_type((_TransientWBError, httpx.TransportError)),
        wait=wait_exponential(multiplier=0.8, min=0.8, max=10.0),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _fetch_page(
        self,
        client: httpx.Client,
        iso_list: str,
        wb_indicator: str,
        year_range: str,
        page: int,
    ) -> list:
        url = f"{WB_API_V2}/{iso_list}/indicator/{wb_indicator}"
        resp = client.get(
            url,
            params={"format": "json", "date": year_range, "per_page": "1000", "page": str(page)},
        )
        if resp.status_code in {429, 500, 502, 503, 504}:
            raise _TransientWBError(f"World Bank HTTP {resp.status_code}")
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
        max_year = date.today().year
        year_range = f"{min_year}:{max_year}"

        # Group rows by WB indicator code (stored in series_id, e.g., 'NY.GDP.MKTP.KD')
        by_indicator: dict[str, dict[str, list[CompiledRegistryRow]]] = {}
        for row in series_rows:
            wb_ind = row.series_id
            wb_iso = str((row.metadata_json or {}).get("wb_iso3") or row.country_iso)
            by_indicator.setdefault(wb_ind, {}).setdefault(wb_iso, []).append(row)

        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            for wb_ind, iso_map in by_indicator.items():
                iso_joined = ";".join(sorted(iso_map.keys()))
                counts: dict[str, int] = {
                    r.series_uid: 0 for rows in iso_map.values() for r in rows
                }
                try:
                    page = 1
                    while True:
                        payload = self._fetch_page(client, iso_joined, wb_ind, year_range, page)
                        res.http_requests_count += 1
                        if not isinstance(payload, list) or len(payload) < 2 or not payload[1]:
                            break
                        meta_block, records = payload[0], payload[1]
                        for rec in records:
                            val = parse_clean_float(rec.get("value"))
                            if val is None:
                                continue
                            iso3 = rec.get("countryiso3code")
                            yr_str = str(rec.get("date", "")).strip()
                            if not iso3 or iso3 not in iso_map or not yr_str:
                                continue
                            for row in iso_map[iso3]:
                                try:
                                    obs_dt, label = normalize_period(yr_str, row.frequency)
                                except ValueError:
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

                        total_pages = int(meta_block.get("pages", 1))
                        if page >= total_pages:
                            break
                        page += 1

                    for rows in iso_map.values():
                        for r in rows:
                            if counts[r.series_uid] > 0:
                                res.succeeded_uids.add(r.series_uid)
                            else:
                                res.failed_uids[r.series_uid] = (
                                    f"World Bank {wb_ind} had 0 points for {r.country_iso}"
                                )
                except Exception as exc:
                    for rows in iso_map.values():
                        for r in rows:
                            res.failed_uids[r.series_uid] = str(exc)

        return res
