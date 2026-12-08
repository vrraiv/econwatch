"""Direct Hong Kong Census & Statistics Department (C&SD) Open Data API connector."""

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

HK_CENSTATD_URL = "https://www.censtatd.gov.hk/api/get.php"


class _TransientHKError(Exception):
    pass


class HKCenstatdConnector(BaseConnector):
    """Official Hong Kong C&SD JSON API connector (live 2026-Q3 chained-volume GDP)."""

    provider_name = "HK_CENSTATD"

    def __init__(self, settings: Settings, *, min_interval_sec: float = 0.3) -> None:
        super().__init__(settings)
        self.min_interval_sec = min_interval_sec
        self._last_req_ts = 0.0

    def _pace(self) -> None:
        elapsed = time.monotonic() - self._last_req_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_req_ts = time.monotonic()

    @retry(
        retry=retry_if_exception_type((_TransientHKError, httpx.TransportError)),
        wait=wait_exponential(multiplier=1.0, min=1.0, max=12.0),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _fetch_table(self, client: httpx.Client, table_id: str) -> dict:
        self._pace()
        resp = client.get(
            HK_CENSTATD_URL,
            params={"id": table_id, "lang": "en", "full_series": "1"},
            headers={"User-Agent": "econwatch/0.1"},
        )
        if resp.status_code in {429, 500, 502, 503, 504}:
            raise _TransientHKError(f"HK C&SD HTTP {resp.status_code}")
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

        min_dt = start_date or date(1995, 1, 1)
        by_table: dict[str, list[CompiledRegistryRow]] = {}
        for row in series_rows:
            tid = row.provider_dataset or row.series_id.split(":")[0]
            by_table.setdefault(tid, []).append(row)

        with httpx.Client(timeout=35.0, follow_redirects=True) as client:
            for tid, rows in by_table.items():
                try:
                    payload = self._fetch_table(client, tid)
                    res.http_requests_count += 1
                    dataset = payload.get("dataSet") or []

                    for row in rows:
                        meta = row.metadata_json or {}
                        target_sv = str(meta.get("sv", "CON"))
                        sv_desc_contains = str(meta.get("sv_desc_contains", "million")).lower()
                        target_freq = str(meta.get("hk_freq", row.frequency))
                        target_comp = meta.get("gdp_component", None)

                        count = 0
                        for item in dataset:
                            if str(item.get("freq", "")) != target_freq:
                                continue
                            if str(item.get("sv", "")) != target_sv:
                                continue
                            if sv_desc_contains and sv_desc_contains not in str(
                                item.get("svDesc", "")
                            ).lower():
                                continue
                            if target_comp is not None and str(item.get("GDP_COMPONENT", "")) != str(
                                target_comp
                            ):
                                continue
                            val = parse_clean_float(item.get("figure"))
                            per = str(item.get("period", "")).strip()
                            if val is None or len(per) != 6 or not per.isdigit():
                                continue
                            # HK C&SD quarterly periods use quarter-end YYYYMM (202603, 202606, 202609, 202612)
                            yr = int(per[:4])
                            mo = int(per[4:6])
                            if row.frequency == "Q":
                                q = (mo - 1) // 3 + 1
                                raw_t = f"{yr}-Q{q}"
                            else:
                                raw_t = f"{yr:04d}-{mo:02d}"
                            try:
                                obs_dt, label = normalize_period(raw_t, row.frequency)
                            except ValueError:
                                continue
                            if obs_dt < min_dt:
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
                            count += 1

                        if count > 0:
                            res.succeeded_uids.add(row.series_uid)
                        else:
                            res.failed_uids[row.series_uid] = (
                                f"HK_CENSTATD {tid} matched 0 rows for {row.series_id}"
                            )
                except Exception as exc:
                    for row in rows:
                        res.failed_uids[row.series_uid] = str(exc)

        return res
