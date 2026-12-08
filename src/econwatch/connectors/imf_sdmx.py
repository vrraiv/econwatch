"""Direct IMF Statistics Department SDMX 3.0 API connector (IMF.STA:QNEA live quarterly GDP)."""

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

IMF_SDMX_URL = "https://api.imf.org/external/sdmx/2.1/data"


class _TransientIMFSDMXError(Exception):
    pass


class IMFSDMXConnector(BaseConnector):
    """Official IMF SDMX 3.0 CSV connector (IMF.STA,QNEA live 2026-Q3 for Asia & EMs)."""

    provider_name = "IMF_SDMX"

    def __init__(self, settings: Settings, *, min_interval_sec: float = 0.4) -> None:
        super().__init__(settings)
        self.min_interval_sec = min_interval_sec
        self._last_req_ts = 0.0

    def _pace(self) -> None:
        elapsed = time.monotonic() - self._last_req_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_req_ts = time.monotonic()

    @retry(
        retry=retry_if_exception_type((_TransientIMFSDMXError, httpx.TransportError)),
        wait=wait_exponential(multiplier=1.0, min=1.5, max=15.0),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _fetch_csv(self, client: httpx.Client, url: str, params: dict[str, str]) -> str:
        self._pace()
        resp = client.get(
            url,
            params=params,
            headers={
                "Accept": "application/vnd.sdmx.data+csv;version=1.0.0",
                "User-Agent": "econwatch/0.1",
            },
        )
        if resp.status_code in {429, 500, 502, 503, 504}:
            raise _TransientIMFSDMXError(f"IMF SDMX HTTP {resp.status_code}")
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

        with httpx.Client(timeout=35.0, follow_redirects=True) as client:
            for row in series_rows:
                ds = row.provider_dataset or "IMF.STA,QNEA"
                if row.frequency == "Q":
                    since_str = f"{min_dt.year}-Q{(min_dt.month - 1) // 3 + 1}"
                elif row.frequency == "M":
                    since_str = f"{min_dt.year}-M{min_dt.month:02d}"
                else:
                    since_str = str(min_dt.year)
                url = f"{IMF_SDMX_URL}/{ds}/{row.series_id}"
                try:
                    text = self._fetch_csv(client, url, {"startPeriod": since_str})
                    res.http_requests_count += 1
                    count = 0
                    seen_dates: set[date] = set()
                    if text.strip():
                        for rec in csv.DictReader(io.StringIO(text)):
                            if not rec.get("COUNTRY"):
                                continue
                            raw_t = rec.get("TIME_PERIOD") or ""
                            val = parse_clean_float(rec.get("OBS_VALUE"))
                            if val is None or not raw_t:
                                continue
                            try:
                                obs_dt, label = normalize_period(raw_t, row.frequency)
                            except ValueError:
                                continue
                            if obs_dt < min_dt or obs_dt in seen_dates:
                                continue
                            seen_dates.add(obs_dt)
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
                            f"IMF_SDMX {ds}/{row.series_id} returned 0 observations"
                        )
                except Exception as exc:
                    res.failed_uids[row.series_uid] = str(exc)

        return res
