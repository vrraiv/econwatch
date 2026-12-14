"""Direct UK Office for National Statistics (ONS) timeseries JSON connector.

Uses official keyless ONS timeseries JSON endpoints (`https://www.ons.gov.uk/<path>/data`)
for headline UK macro releases: GDP (QNA/PN2), CPI & Core CPI (MM23), Unemployment &
Employment (LMS), Average Weekly Earnings (EMP), Retail Sales (DRSI), and Industrial
Production (DIOP).
"""

from __future__ import annotations

import time
from datetime import date
from typing import Any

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

ONS_BASE_URL = "https://www.ons.gov.uk"
USER_AGENT = "econwatch/0.1 (+https://github.com/vrraiv/econwatch)"

_MONTH_ABBR = {
    "JAN": "01",
    "FEB": "02",
    "MAR": "03",
    "APR": "04",
    "MAY": "05",
    "JUN": "06",
    "JUL": "07",
    "AUG": "08",
    "SEP": "09",
    "OCT": "10",
    "NOV": "11",
    "DEC": "12",
}


class _TransientONSError(Exception):
    pass


def parse_ons_timeseries_json(
    payload: Any,
    frequency: str,
) -> dict[date, tuple[str, float]]:
    """Parse an ONS timeseries JSON payload into `{obs_date: (period_label, value)}`."""
    out: dict[date, tuple[str, float]] = {}
    if not isinstance(payload, dict):
        return out

    freq = frequency.upper()
    if freq == "M":
        records = payload.get("months") or []
    elif freq == "Q":
        records = payload.get("quarters") or []
    else:
        records = payload.get("years") or []

    for rec in records:
        if not isinstance(rec, dict):
            continue
        raw_d = str(rec.get("date") or "").strip().upper()
        val = parse_clean_float(rec.get("value"))
        if not raw_d or val is None:
            continue

        parts = raw_d.split()
        normalized_raw = raw_d
        if freq == "M" and len(parts) == 2 and parts[0].isdigit() and parts[1] in _MONTH_ABBR:
            normalized_raw = f"{parts[0]}-{_MONTH_ABBR[parts[1]]}"
        elif freq == "Q" and len(parts) == 2 and parts[0].isdigit() and parts[1].startswith("Q"):
            normalized_raw = f"{parts[0]}-{parts[1]}"

        try:
            obs_dt, label = normalize_period(normalized_raw, freq)
        except ValueError:
            continue
        out[obs_dt] = (label, val)

    return out


class ONSDirectConnector(BaseConnector):
    """Direct UK Office for National Statistics (ONS) JSON timeseries connector."""

    provider_name = "ONS_DIRECT"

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
        retry=retry_if_exception_type((_TransientONSError, httpx.TransportError)),
        wait=wait_exponential(multiplier=1.0, min=1.0, max=12.0),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _fetch_json(self, client: httpx.Client, ons_path: str) -> dict[str, Any]:
        self._pace()
        clean = ons_path.strip("/")
        url = f"{ONS_BASE_URL}/{clean}/data"
        resp = client.get(url)
        if resp.status_code in {429, 500, 502, 503, 504}:
            raise _TransientONSError(f"ONS HTTP {resp.status_code} for {clean}")
        resp.raise_for_status()
        data = resp.json()
        return data if isinstance(data, dict) else {}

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

        with httpx.Client(
            timeout=30.0,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT},
        ) as client:
            for row in series_rows:
                meta = row.metadata_json or {}
                primary_path = str(meta.get("ons_path") or "").strip()
                if not primary_path:
                    res.failed_uids[row.series_uid] = "Missing metadata.ons_path for ONS_DIRECT"
                    continue
                supp_path = str(meta.get("ons_supplement_path") or "").strip()

                try:
                    payload = self._fetch_json(client, primary_path)
                    res.http_requests_count += 1
                    pts = parse_ons_timeseries_json(payload, row.frequency)

                    # Optional fresher-estimate path (e.g. PN2 first estimate vs QNA final):
                    # pick whichever single vintage has the newer latest observation date so
                    # historical revisions remain internally consistent.
                    if supp_path:
                        try:
                            supp_payload = self._fetch_json(client, supp_path)
                            res.http_requests_count += 1
                            supp_pts = parse_ons_timeseries_json(supp_payload, row.frequency)
                            if supp_pts and (not pts or max(supp_pts) > max(pts)):
                                pts = supp_pts
                        except (_TransientONSError, httpx.HTTPError, ValueError):
                            # Keep primary QNA vintage if supplement fails transiently
                            pass
                except (_TransientONSError, httpx.HTTPError, ValueError) as exc:
                    res.failed_uids[row.series_uid] = str(exc)
                    continue

                added = 0
                for obs_dt in sorted(pts):
                    if obs_dt < min_dt:
                        continue
                    label, val = pts[obs_dt]
                    res.observations.append(
                        RawObservation(
                            series_uid=row.series_uid,
                            canonical_id=row.canonical_id,
                            obs_date=obs_dt,
                            period_label=label,
                            value_raw=val,
                        )
                    )
                    added += 1

                if added > 0:
                    res.succeeded_uids.add(row.series_uid)
                else:
                    res.failed_uids[row.series_uid] = (
                        f"ONS_DIRECT {row.series_id} returned 0 observations >= {min_dt.isoformat()}"
                    )

        return res
