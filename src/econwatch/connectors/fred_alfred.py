"""FRED and ALFRED point-in-time vintage connector."""

from __future__ import annotations

import time
from datetime import date, timedelta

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

FRED_OBS_URL = "https://api.stlouisfed.org/fred/series/observations"


class _TransientHTTPError(Exception):
    pass


class FREDConnector(BaseConnector):
    """Connector for St. Louis Fed FRED and ALFRED real-time vintage histories."""

    provider_name = "FRED"

    def __init__(self, settings: Settings, *, min_interval_sec: float = 0.25) -> None:
        super().__init__(settings)
        self.min_interval_sec = min_interval_sec
        self._last_req_ts = 0.0

    def _pace(self) -> None:
        elapsed = time.monotonic() - self._last_req_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_req_ts = time.monotonic()

    @retry(
        retry=retry_if_exception_type((_TransientHTTPError, httpx.TransportError)),
        wait=wait_exponential(multiplier=0.8, min=0.8, max=10.0),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _get_json(self, client: httpx.Client, params: dict[str, str]) -> dict:
        self._pace()
        resp = client.get(FRED_OBS_URL, params=params)
        if resp.status_code in {429, 500, 502, 503, 504}:
            raise _TransientHTTPError(f"FRED HTTP {resp.status_code}")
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

        if not self.settings.fred_api_key:
            for row in series_rows:
                res.failed_uids[row.series_uid] = "Missing FRED_API_KEY in .env / environment"
            return res

        obs_start = (start_date or date(1995, 1, 1)).isoformat()
        today = date.today()

        with httpx.Client(timeout=25.0) as client:
            for row in series_rows:
                try:
                    params = {
                        "series_id": row.series_id,
                        "api_key": self.settings.fred_api_key,
                        "file_type": "json",
                        "observation_start": obs_start,
                    }
                    payload = self._get_json(client, params)
                    res.http_requests_count += 1

                    raw_list = payload.get("observations", [])
                    points_by_key: dict[tuple[date, date | None], RawObservation] = {}

                    for item in raw_list:
                        val = parse_clean_float(item.get("value"))
                        if val is None:
                            continue
                        obs_dt, label = normalize_period(item["date"], row.frequency)
                        # Default non-ALFRED pull returns realtime_start=today for every row;
                        # keep vintage_date=None so checks.py skips unchanged history instead of
                        # stamping redundant daily vintages across thousands of rows!
                        points_by_key[(obs_dt, None)] = RawObservation(
                            series_uid=row.series_uid,
                            canonical_id=row.canonical_id,
                            obs_date=obs_dt,
                            period_label=label,
                            value_raw=val,
                            vintage_date=None,
                            official_release_date=None,
                        )

                    # Optional ALFRED multi-vintage pull over fixed calendar anchor (prevents daily
                    # sliding-window clipped realtime_start from creating redundant daily vintages!)
                    if row.metadata_json.get("track_alfred_vintages"):
                        alfred_anchor = date(today.year - 2, 1, 1)
                        alfred_params = {
                            "series_id": row.series_id,
                            "api_key": self.settings.fred_api_key,
                            "file_type": "json",
                            "observation_start": alfred_anchor.isoformat(),
                            "realtime_start": alfred_anchor.isoformat(),
                            "realtime_end": "9999-12-31",
                        }
                        alfred_payload = self._get_json(client, alfred_params)
                        res.http_requests_count += 1
                        alfred_obs_dates: set[date] = set()
                        for item in alfred_payload.get("observations", []):
                            val = parse_clean_float(item.get("value"))
                            if val is None:
                                continue
                            obs_dt, label = normalize_period(item["date"], row.frequency)
                            rt_dt = date.fromisoformat(item["realtime_start"][:10])
                            # When FRED clips an older release to `alfred_anchor`, treat as untagged baseline
                            is_clipped = rt_dt == alfred_anchor
                            v_dt = None if is_clipped else rt_dt
                            alfred_obs_dates.add(obs_dt)
                            points_by_key[(obs_dt, v_dt)] = RawObservation(
                                series_uid=row.series_uid,
                                canonical_id=row.canonical_id,
                                obs_date=obs_dt,
                                period_label=label,
                                value_raw=val,
                                vintage_date=v_dt,
                                official_release_date=v_dt,
                            )
                        # Drop untagged default copy for dates covered by authentic ALFRED vintages
                        for odt in alfred_obs_dates:
                            if any(k[0] == odt and k[1] is not None for k in points_by_key):
                                points_by_key.pop((odt, None), None)

                    if points_by_key:
                        res.observations.extend(points_by_key.values())
                        res.succeeded_uids.add(row.series_uid)
                    else:
                        res.failed_uids[row.series_uid] = "Empty observation list returned by FRED"
                except Exception as exc:
                    res.failed_uids[row.series_uid] = str(exc)

        return res
