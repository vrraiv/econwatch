"""Direct Bank for International Settlements (BIS) SDMX-JSON v2 connector."""

from __future__ import annotations

from datetime import date

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from econwatch.config import CompiledRegistryRow
from econwatch.connectors.base import (
    BaseConnector,
    ConnectorFetchResult,
    RawObservation,
    normalize_period,
    parse_clean_float,
)

BIS_API_V2 = "https://stats.bis.org/api/v2/data/dataflow/BIS"


class _TransientBISError(Exception):
    pass


def _combine_sdmx_keys(series_ids: list[str]) -> str:
    """Combine compatible SDMX keys (e.g. ['M.US', 'M.XM'] -> 'M.US+XM') for single-request pull."""
    split_keys = [s.split(".") for s in series_ids]
    arity = len(split_keys[0])
    dim_sets: list[list[str]] = [[] for _ in range(arity)]
    for parts in split_keys:
        for idx, token in enumerate(parts):
            if token not in dim_sets[idx]:
                dim_sets[idx].append(token)
    return ".".join("+".join(tokens) for tokens in dim_sets)


class BISSDMXConnector(BaseConnector):
    """Batched SDMX-JSON v2 connector for BIS policy rates (WS_CBPOL) & property prices (WS_SPP)."""

    provider_name = "BIS_SDMX"

    @retry(
        retry=retry_if_exception_type((_TransientBISError, httpx.TransportError)),
        wait=wait_exponential(multiplier=1.0, min=1.0, max=10.0),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _fetch_flow(
        self,
        client: httpx.Client,
        dataflow: str,
        combined_key: str,
        start_period: str,
        version: str = "1.0",
    ) -> dict:
        url = f"{BIS_API_V2}/{dataflow}/{version}/{combined_key}"
        resp = client.get(
            url,
            params={"startPeriod": start_period, "format": "sdmx-json"},
        )
        if resp.status_code in {429, 500, 502, 503, 504}:
            raise _TransientBISError(f"BIS HTTP {resp.status_code}")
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

        default_min_dt = start_date or date(1995, 1, 1)

        # Group rows by (BIS dataflow, version, key arity) so incompatible keys never mix
        by_flow: dict[tuple[str, str, int], dict[str, list[CompiledRegistryRow]]] = {}
        for row in series_rows:
            raw_ds = row.provider_dataset or ""
            flow = raw_ds.split("/")[-1] if "/" in raw_ds else raw_ds
            if not flow:
                res.failed_uids[row.series_uid] = "Missing BIS dataflow in provider_dataset"
                continue
            version = str((row.metadata_json or {}).get("bis_version", "1.0")).strip() or "1.0"
            arity = len(row.series_id.split("."))
            by_flow.setdefault((flow, version, arity), {}).setdefault(row.series_id, []).append(row)

        with httpx.Client(timeout=45.0) as client:
            for (flow, version, arity), key_map in by_flow.items():
                try:
                    # Honor earliest per-row start_date override (e.g., 1990-01-01 for BIS credit ratio)
                    row_min_dts: dict[str, date] = {}
                    flow_min_dt = default_min_dt
                    for rows in key_map.values():
                        for r in rows:
                            override_str = (r.metadata_json or {}).get("start_date")
                            r_dt = (
                                date.fromisoformat(str(override_str))
                                if override_str
                                else default_min_dt
                            )
                            row_min_dts[r.series_uid] = r_dt
                            if r_dt < flow_min_dt:
                                flow_min_dt = r_dt

                    combined_key = _combine_sdmx_keys(list(key_map.keys()))
                    start_period = flow_min_dt.strftime("%Y-%m")
                    payload = self._fetch_flow(client, flow, combined_key, start_period, version=version)
                    res.http_requests_count += 1

                    data = payload.get("data", payload)
                    datasets = data.get("dataSets", [])
                    if not datasets:
                        for rows in key_map.values():
                            for r in rows:
                                res.failed_uids[r.series_uid] = f"Empty BIS dataSets for {flow}"
                        continue

                    struct = (
                        data["structures"][0]
                        if "structures" in data
                        else data["structure"]
                    )
                    series_dims = struct["dimensions"]["series"]
                    if len(series_dims) != arity:
                        raise ValueError(
                            f"BIS {flow} v{version} dimension mismatch: expected {arity}, got {len(series_dims)}"
                        )
                    obs_values = struct["dimensions"]["observation"][0]["values"]
                    obs_periods = [v["id"] for v in obs_values]

                    seen_keys: set[str] = set()
                    for idx_tuple_str, series_obj in datasets[0].get("series", {}).items():
                        indices = [int(x) for x in idx_tuple_str.split(":")]
                        reconstructed_key = ".".join(
                            series_dims[dim_i]["values"][val_i]["id"]
                            for dim_i, val_i in enumerate(indices)
                        )
                        seen_keys.add(reconstructed_key)
                        target_rows = key_map.get(reconstructed_key, [])
                        if not target_rows:
                            continue

                        obs_dict = series_obj.get("observations", {})
                        for row in target_rows:
                            added = 0
                            r_min_dt = row_min_dts[row.series_uid]
                            for obs_idx_str, obs_arr in obs_dict.items():
                                val = parse_clean_float(obs_arr[0] if obs_arr else None)
                                if val is None:
                                    continue
                                raw_period = obs_periods[int(obs_idx_str)]
                                obs_dt, label = normalize_period(raw_period, row.frequency)
                                if obs_dt < r_min_dt:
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
                                added += 1
                            if added > 0:
                                res.succeeded_uids.add(row.series_uid)
                            else:
                                res.failed_uids[row.series_uid] = (
                                    f"BIS series {reconstructed_key} had 0 valid observations"
                                )

                    for missing_key in set(key_map.keys()) - seen_keys:
                        for row in key_map[missing_key]:
                            res.failed_uids[row.series_uid] = (
                                f"Series {missing_key} absent from BIS {flow} response"
                            )
                except Exception as exc:
                    for rows in key_map.values():
                        for r in rows:
                            res.failed_uids[r.series_uid] = str(exc)

        return res
