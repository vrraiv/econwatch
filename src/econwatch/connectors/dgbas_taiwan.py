"""Direct Taiwan DGBAS National Statistics Database (nstatdb.dgbas.gov.tw) JSON connector."""

from __future__ import annotations

import json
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

DGBAS_JSON_URL = "https://nstatdb.dgbas.gov.tw/dgbasAll/webMain.aspx"

_ROC_Q_RE = re.compile(r"^(\d{2,3})年第([1-4])季$")
_ROC_M_RE = re.compile(r"^(\d{2,3})年(\d{1,2})月$")
_ROC_A_RE = re.compile(r"^(\d{2,3})年$")


class _TransientDGBASError(Exception):
    pass


def _parse_roc_period(raw_label: str, freq: str) -> tuple[date, str] | None:
    token = raw_label.strip()
    if freq == "Q":
        m = _ROC_Q_RE.match(token)
        if m:
            yr = int(m.group(1)) + 1911
            q = int(m.group(2))
            return normalize_period(f"{yr}-Q{q}", "Q")
        return None
    if freq == "M":
        m = _ROC_M_RE.match(token)
        if m:
            yr = int(m.group(1)) + 1911
            mo = int(m.group(2))
            return normalize_period(f"{yr:04d}-{mo:02d}", "M")
        return None
    if freq == "A":
        m = _ROC_A_RE.match(token)
        if m:
            yr = int(m.group(1)) + 1911
            return normalize_period(f"{yr:04d}", "A")
        return None
    return None


class DGBASTaiwanConnector(BaseConnector):
    """Official Taiwan DGBAS JSON connector (live quarterly GDP, monthly CPI, Unemp, IP, Trade)."""

    provider_name = "DGBAS_TAIWAN"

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
        retry=retry_if_exception_type((_TransientDGBASError, httpx.TransportError)),
        wait=wait_exponential(multiplier=1.0, min=1.5, max=15.0),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _fetch_table(self, client: httpx.Client, params: dict[str, str]) -> dict:
        self._pace()
        resp = client.get(DGBAS_JSON_URL, params=params)
        if resp.status_code in {429, 500, 502, 503, 504}:
            raise _TransientDGBASError(f"DGBAS HTTP {resp.status_code}")
        resp.raise_for_status()
        return json.loads(resp.text)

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

        # Group series sharing identical DGBAS table query parameters into 1 HTTP request
        groups: dict[tuple[tuple[str, str], ...], list[CompiledRegistryRow]] = {}
        for row in series_rows:
            meta = row.metadata_json or {}
            qparams = dict(meta.get("query_params") or {})
            if not qparams:
                res.failed_uids[row.series_uid] = "DGBAS_TAIWAN series missing metadata.query_params"
                continue
            qparams.setdefault("sys", "220")
            qparams.setdefault("outmode", "8")
            key = tuple(sorted((str(k), str(v)) for k, v in qparams.items()))
            groups.setdefault(key, []).append(row)

        with httpx.Client(
            timeout=30.0,
            follow_redirects=True,
            headers={"User-Agent": "econwatch/0.1"},
        ) as client:
            for key, rows in groups.items():
                params = dict(key)
                try:
                    payload = self._fetch_table(client, params)
                    res.http_requests_count += 1
                except Exception as exc:
                    for row in rows:
                        res.failed_uids[row.series_uid] = str(exc)
                    continue

                row_labels = payload.get("row") or []
                orgdata = payload.get("orgdata") or []
                n_rows = len(row_labels)

                for row in rows:
                    meta = row.metadata_json or {}
                    col_idx = int(meta.get("col_idx", 0))
                    count = 0
                    seen_dates: set[date] = set()

                    # orgdata is column-major [col_idx][row_idx] in DGBAS sys=220 JSON
                    if col_idx < len(orgdata) and len(orgdata[col_idx]) == n_rows:
                        col_vals = orgdata[col_idx]
                    elif len(orgdata) == n_rows and n_rows > 0 and col_idx < len(orgdata[0]):
                        col_vals = [orgdata[i][col_idx] for i in range(n_rows)]
                    else:
                        res.failed_uids[row.series_uid] = (
                            f"DGBAS_TAIWAN col_idx={col_idx} out of bounds for table {params.get('funid')}"
                        )
                        continue

                    for r_idx, raw_r in enumerate(row_labels):
                        lbl = str(raw_r[0] if isinstance(raw_r, list) and raw_r else raw_r)
                        parsed = _parse_roc_period(lbl, row.frequency)
                        if parsed is None:
                            continue
                        obs_dt, period_label = parsed
                        if obs_dt < min_dt or obs_dt in seen_dates:
                            continue
                        val = parse_clean_float(col_vals[r_idx])
                        if val is None:
                            continue
                        seen_dates.add(obs_dt)
                        res.observations.append(
                            RawObservation(
                                series_uid=row.series_uid,
                                canonical_id=row.canonical_id,
                                obs_date=obs_dt,
                                period_label=period_label,
                                value_raw=val,
                            )
                        )
                        count += 1

                    if count > 0:
                        res.succeeded_uids.add(row.series_uid)
                    else:
                        res.failed_uids[row.series_uid] = (
                            f"DGBAS_TAIWAN {row.series_id} returned 0 observations"
                        )

        return res
