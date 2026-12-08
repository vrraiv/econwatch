"""Direct Central Bank of Peru (BCRP) official REST JSON API connector."""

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

BCRP_API_URL = "https://estadisticas.bcrp.gob.pe/estadisticas/series/api"

_BCRP_Q_RE = re.compile(r"^T([1-4])\.(\d{2,4})$", re.IGNORECASE)
_BCRP_M_RE = re.compile(r"^([A-Za-z]{3})\.(\d{2,4})$")
_BCRP_MONTHS: dict[str, int] = {
    "ene": 1,
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "abr": 4,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "ago": 8,
    "aug": 8,
    "sep": 9,
    "set": 9,
    "oct": 10,
    "nov": 11,
    "dic": 12,
    "dec": 12,
}


class _TransientBCRPError(Exception):
    pass


def _expand_year(yr_str: str) -> int:
    yr = int(yr_str)
    if len(yr_str) == 2:
        return 1900 + yr if yr >= 70 else 2000 + yr
    return yr


def _parse_bcrp_period(raw_name: str, freq: str) -> tuple[date, str] | None:
    token = raw_name.strip()
    mq = _BCRP_Q_RE.match(token)
    if mq:
        q = int(mq.group(1))
        yr = _expand_year(mq.group(2))
        return normalize_period(f"{yr}-Q{q}", "Q")

    mm = _BCRP_M_RE.match(token)
    if mm:
        mo = _BCRP_MONTHS.get(mm.group(1).lower())
        if mo is not None:
            yr = _expand_year(mm.group(2))
            return normalize_period(f"{yr:04d}-{mo:02d}", "M")

    try:
        return normalize_period(token, freq)  # type: ignore[arg-type]
    except ValueError:
        return None


class BCRPPeruConnector(BaseConnector):
    """Official BCRPData REST JSON API connector (live quarterly GDP, monthly CPI, policy rate)."""

    provider_name = "BCRP_PERU"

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
        retry=retry_if_exception_type((_TransientBCRPError, httpx.TransportError)),
        wait=wait_exponential(multiplier=1.0, min=1.5, max=15.0),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _fetch_json(self, client: httpx.Client, url: str) -> dict:
        self._pace()
        resp = client.get(url)
        if resp.status_code in {429, 500, 502, 503, 504}:
            raise _TransientBCRPError(f"BCRP HTTP {resp.status_code}")
        resp.raise_for_status()
        text = resp.text.strip()
        if not text.startswith("{"):
            return {}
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
        today = date.today()

        with httpx.Client(
            timeout=30.0,
            follow_redirects=True,
            headers={"User-Agent": "econwatch/0.1"},
        ) as client:
            for row in series_rows:
                code = row.series_id.strip()
                if row.frequency == "Q":
                    start_tok = f"{min_dt.year}-1"
                    end_tok = f"{today.year}-4"
                elif row.frequency == "M":
                    start_tok = f"{min_dt.year}-1"
                    end_tok = f"{today.year}-12"
                elif row.frequency == "A":
                    start_tok = str(min_dt.year)
                    end_tok = str(today.year)
                else:
                    start_tok = min_dt.isoformat()
                    end_tok = today.isoformat()

                url = f"{BCRP_API_URL}/{code}/json/{start_tok}/{end_tok}"
                try:
                    payload = self._fetch_json(client, url)
                    res.http_requests_count += 1
                    periods = payload.get("periods") or []
                    count = 0
                    seen_dates: set[date] = set()
                    for item in periods:
                        vals = item.get("values") or []
                        if not vals:
                            continue
                        raw_v = vals[0]
                        if isinstance(raw_v, str) and raw_v.strip().lower() == "n.d.":
                            continue
                        val = parse_clean_float(raw_v)
                        if val is None:
                            continue
                        parsed = _parse_bcrp_period(str(item.get("name") or ""), row.frequency)
                        if parsed is None:
                            continue
                        obs_dt, label = parsed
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
                        res.failed_uids[row.series_uid] = f"BCRP_PERU {code} returned 0 observations"
                except Exception as exc:
                    res.failed_uids[row.series_uid] = str(exc)

        return res
