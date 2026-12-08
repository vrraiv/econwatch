"""Direct Central Bank of Argentina (BCRA) official Estadísticas v4.0 REST JSON API connector."""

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

BCRA_V4_URL = "https://api.bcra.gob.ar/estadisticas/v4.0/monetarias"


class _TransientBCRAError(Exception):
    pass


class BCRAArgentinaConnector(BaseConnector):
    """Official BCRA v4.0 JSON API connector (live rates, official INDEC IPC, reserves)."""

    provider_name = "BCRA_ARG"

    def __init__(self, settings: Settings, *, min_interval_sec: float = 0.35) -> None:
        super().__init__(settings)
        self.min_interval_sec = min_interval_sec
        self._last_req_ts = 0.0

    def _pace(self) -> None:
        elapsed = time.monotonic() - self._last_req_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_req_ts = time.monotonic()

    @retry(
        retry=retry_if_exception_type((_TransientBCRAError, httpx.TransportError)),
        wait=wait_exponential(multiplier=1.0, min=1.5, max=15.0),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _fetch_page(self, client: httpx.Client, url: str, params: dict[str, object]) -> dict:
        self._pace()
        resp = client.get(url, params=params)
        if resp.status_code in {429, 500, 502, 503, 504}:
            raise _TransientBCRAError(f"BCRA HTTP {resp.status_code}")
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

        min_dt = start_date or date(2005, 1, 1)
        today = date.today()
        limit = 1000

        with httpx.Client(
            timeout=30.0,
            follow_redirects=True,
            headers={"User-Agent": "econwatch/0.1"},
        ) as client:
            for row in series_rows:
                var_id = row.series_id.strip()
                url = f"{BCRA_V4_URL}/{var_id}"
                try:
                    # Collect (raw_fecha, val) across paginated pages; deduplicate to latest raw_fecha per normalized obs_date
                    by_obs_date: dict[date, tuple[str, str, float]] = {}
                    offset = 0
                    for _ in range(25):
                        payload = self._fetch_page(
                            client,
                            url,
                            {
                                "desde": min_dt.isoformat(),
                                "hasta": today.isoformat(),
                                "limit": limit,
                                "offset": offset,
                            },
                        )
                        res.http_requests_count += 1
                        results = payload.get("results") or []
                        if not results:
                            break
                        detalle = results[0].get("detalle") or []
                        if not detalle:
                            break
                        for rec in detalle:
                            fecha = str(rec.get("fecha") or "").strip()
                            val = parse_clean_float(rec.get("valor"))
                            if not fecha or val is None:
                                continue
                            try:
                                obs_dt, label = normalize_period(fecha, row.frequency)
                            except ValueError:
                                continue
                            if obs_dt < min_dt:
                                continue
                            prev = by_obs_date.get(obs_dt)
                            if prev is None or fecha >= prev[0]:
                                by_obs_date[obs_dt] = (fecha, label, val)
                        if len(detalle) < limit:
                            break
                        offset += limit

                    for obs_dt in sorted(by_obs_date):
                        _, label, val = by_obs_date[obs_dt]
                        res.observations.append(
                            RawObservation(
                                series_uid=row.series_uid,
                                canonical_id=row.canonical_id,
                                obs_date=obs_dt,
                                period_label=label,
                                value_raw=val,
                            )
                        )

                    if by_obs_date:
                        res.succeeded_uids.add(row.series_uid)
                    else:
                        res.failed_uids[row.series_uid] = f"BCRA_ARG id={var_id} returned 0 observations"
                except Exception as exc:
                    res.failed_uids[row.series_uid] = str(exc)

        return res
