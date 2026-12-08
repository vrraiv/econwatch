"""Direct Eurostat Dissemination Statistics API (JSON-stat 2.0) connector."""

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

EUROSTAT_JSONSTAT_URL = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"


class _TransientEurostatError(Exception):
    pass


def _decode_jsonstat_observations(payload: dict) -> list[tuple[dict[str, str], float]]:
    """Decode a JSON-stat 2.0 response into (dim_name -> category_code, float_value) tuples."""
    dim_ids: list[str] = payload.get("id", [])
    sizes: list[int] = payload.get("size", [])
    dimensions: dict = payload.get("dimension", {})
    raw_values = payload.get("value", {})

    if not dim_ids or not sizes or not raw_values:
        return []

    # Assert every dimension other than geo and time is pinned to size 1 so mixed units/adjustments
    # can never silently collide into one series_uid
    unpinned = [
        f"{d_id}(size={sz})"
        for d_id, sz in zip(dim_ids, sizes)
        if d_id not in {"geo", "time"} and sz > 1
    ]
    if unpinned:
        raise ValueError(
            f"Eurostat response contains unpinned multi-value dimension(s): {', '.join(unpinned)}"
        )

    # Build index -> code lookup per dimension
    code_by_pos: list[list[str]] = []
    for d_id in dim_ids:
        cat_index = dimensions[d_id]["category"]["index"]
        if isinstance(cat_index, dict):
            inv = [""] * len(cat_index)
            for code, pos in cat_index.items():
                inv[int(pos)] = str(code)
            code_by_pos.append(inv)
        else:
            code_by_pos.append([str(c) for c in cat_index])

    # Precompute C-order strides
    strides = [1] * len(sizes)
    for i in range(len(sizes) - 2, -1, -1):
        strides[i] = strides[i + 1] * sizes[i + 1]

    items_iter = (
        ((int(k), v) for k, v in raw_values.items())
        if isinstance(raw_values, dict)
        else enumerate(raw_values)
    )

    out: list[tuple[dict[str, str], float]] = []
    for flat_idx, raw_v in items_iter:
        val = parse_clean_float(raw_v)
        if val is None:
            continue
        coords: dict[str, str] = {}
        rem = flat_idx
        for d_i, d_id in enumerate(dim_ids):
            pos = rem // strides[d_i]
            rem = rem % strides[d_i]
            coords[d_id] = code_by_pos[d_i][pos]
        out.append((coords, val))
    return out


class EurostatDirectConnector(BaseConnector):
    """Batched direct Eurostat JSON-stat 2.0 connector (live 2026 European GDP, HICP, ESI, Labor)."""

    provider_name = "EUROSTAT_DIRECT"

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
        retry=retry_if_exception_type((_TransientEurostatError, httpx.TransportError)),
        wait=wait_exponential(multiplier=1.0, min=1.0, max=12.0),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _fetch_dataset(
        self,
        client: httpx.Client,
        dataset: str,
        params: list[tuple[str, str]],
    ) -> dict:
        self._pace()
        resp = client.get(f"{EUROSTAT_JSONSTAT_URL}/{dataset}", params=params)
        if resp.status_code in {429, 500, 502, 503, 504}:
            raise _TransientEurostatError(f"Eurostat HTTP {resp.status_code}")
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

        # Group by (provider_dataset, sorted_fixed_filters_tuple) so all geos fetch in 1 request
        groups: dict[tuple[str, tuple[tuple[str, str], ...]], list[CompiledRegistryRow]] = {}
        for row in series_rows:
            ds = row.provider_dataset
            if not ds:
                res.failed_uids[row.series_uid] = "Missing Eurostat dataset in provider_dataset"
                continue
            filters = (row.metadata_json or {}).get("eurostat_filters", {})
            if not isinstance(filters, dict):
                res.failed_uids[row.series_uid] = "Missing eurostat_filters dict in metadata"
                continue
            filter_key = tuple(sorted((str(k), str(v)) for k, v in filters.items()))
            groups.setdefault((ds, filter_key), []).append(row)

        with httpx.Client(timeout=35.0, follow_redirects=True) as client:
            for (ds, filter_key), group_rows in groups.items():
                # Map eurostat geo code (stored in series_id) -> list of matching registry rows
                geo_map: dict[str, list[CompiledRegistryRow]] = {}
                for row in group_rows:
                    geo = str((row.metadata_json or {}).get("geo") or row.series_id.split(".")[-1])
                    geo_map.setdefault(geo, []).append(row)

                freq = group_rows[0].frequency
                since_str = (
                    f"{min_dt.year}-Q{(min_dt.month - 1) // 3 + 1}"
                    if freq == "Q"
                    else min_dt.strftime("%Y-%m")
                )
                params: list[tuple[str, str]] = [("sinceTimePeriod", since_str)]
                for k, v in filter_key:
                    params.append((k, v))
                for geo in sorted(geo_map.keys()):
                    params.append(("geo", geo))

                try:
                    payload = self._fetch_dataset(client, ds, params)
                    res.http_requests_count += 1
                    decoded = _decode_jsonstat_observations(payload)

                    counts: dict[str, int] = {r.series_uid: 0 for r in group_rows}
                    for coords, val in decoded:
                        geo = coords.get("geo")
                        raw_time = coords.get("time")
                        if not geo or not raw_time or geo not in geo_map:
                            continue
                        for row in geo_map[geo]:
                            try:
                                obs_dt, label = normalize_period(raw_time, row.frequency)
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
                            counts[row.series_uid] += 1

                    for row in group_rows:
                        if counts[row.series_uid] > 0:
                            res.succeeded_uids.add(row.series_uid)
                        else:
                            res.failed_uids[row.series_uid] = (
                                f"Eurostat {ds} returned 0 observations for geo={row.series_id}"
                            )
                except Exception as exc:
                    for row in group_rows:
                        res.failed_uids[row.series_uid] = str(exc)

        return res
