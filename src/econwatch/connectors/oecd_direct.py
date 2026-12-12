"""Direct OECD SDMX Dissemination API connector.

Follows OECD Data API best practices (Sept 2026 specification & 60 downloads/hr limit):
- Multi-dimension `+` batching per dataflow (~22 -> ~7 data downloads on full refresh).
- Standard SDMX-CSV HTTP content negotiation (`Accept`, `Accept-Language: en`,
  `Accept-Encoding: gzip, deflate`) and `detail=DataOnly` payload minimization.
- RFC 4180 / SDMX-CSV delimiter sniffing from the header row (handles `,` and `;`).
- `Retry-After`-aware HTTP 429 rate-limit protection (short-circuits on hourly blocks).
- Optional `contentconstraint` (`validFrom`) metadata pre-check persisted in DuckDB
  `provider_sync_state` to skip downloading unchanged dataflows on daily runs.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import time
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import duckdb
import httpx

from econwatch.config import CompiledRegistryRow, Settings
from econwatch.connectors.base import (
    BaseConnector,
    ConnectorFetchResult,
    RawObservation,
    normalize_period,
    parse_clean_float,
)

OECD_SDMX_DATA_URL = "https://sdmx.oecd.org/public/rest/data"
OECD_SDMX_CONSTRAINT_URL = "https://sdmx.oecd.org/public/rest/contentconstraint"
# Backward-compatible constant alias
OECD_SDMX_URL = OECD_SDMX_DATA_URL

OECD_USER_AGENT = "econwatch/0.1 (+https://github.com/vrraiv/econwatch)"
SDMX_CSV_ACCEPT = "application/vnd.sdmx.data+csv; charset=utf-8"
SDMX_STRUCT_JSON_ACCEPT = "application/vnd.sdmx.structure+json; charset=utf-8; version=1.0"

# Guardrail against HTTP 414 URI-too-long while still keeping nearly all dataflows in 1 request
MAX_KEY_CHARS = 1500
MAX_INLINE_RETRY_AFTER_SEC = 30.0


class _TransientOECDError(Exception):
    pass


class _RateLimitedOECDError(Exception):
    def __init__(self, message: str, retry_after_sec: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_sec = retry_after_sec


def parse_retry_after(header_value: str | None, *, now: datetime | None = None) -> float | None:
    """Parse HTTP `Retry-After` header (delta-seconds or HTTP-date) into non-negative seconds."""
    if not header_value:
        return None
    val = header_value.strip()
    if not val:
        return None
    try:
        return max(0.0, float(val))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(val)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        ref = now or datetime.now(UTC)
        return max(0.0, (dt - ref).total_seconds())
    except (TypeError, ValueError):
        return None


def sniff_sdmx_csv_delimiter(csv_text: str) -> str:
    """Detect SDMX-CSV field separator per OECD spec p. 2.

    The separator immediately follows the fixed first column header term
    `DATAFLOW` or `STRUCTURE` (which may optionally carry a `[...]` suffix).
    """
    for line in csv_text.splitlines():
        s = line.lstrip("\ufeff").strip()
        if not s:
            continue
        for prefix in ("STRUCTURE", "DATAFLOW"):
            if s.startswith(prefix):
                idx = len(prefix)
                if idx < len(s) and s[idx] == "[":
                    close = s.find("]", idx)
                    if close != -1:
                        idx = close + 1
                if idx < len(s) and s[idx] in {",", ";", "\t", "|"}:
                    return s[idx]
        if ";" in s and "," not in s:
            return ";"
        return ","
    return ","


def extract_sdmx_dimension_columns(fieldnames: list[str] | None) -> list[str]:
    """Return ordered SDMX dimension column names between `DATAFLOW`/`ACTION` and `TIME_PERIOD`."""
    if not fieldnames:
        return []
    cleaned = [f.lstrip("\ufeff").strip() for f in fieldnames]
    if "TIME_PERIOD" not in cleaned:
        return []
    tp_idx = cleaned.index("TIME_PERIOD")
    start_idx = 0
    if "ACTION" in cleaned[:tp_idx]:
        start_idx = cleaned.index("ACTION") + 1
    elif cleaned and (cleaned[0].startswith("DATAFLOW") or cleaned[0].startswith("STRUCTURE")):
        start_idx = 1
        if start_idx < tp_idx and cleaned[start_idx].startswith("STRUCTURE_ID"):
            start_idx += 1
    return cleaned[start_idx:tp_idx]


def build_dataflow_batches(
    rows: list[CompiledRegistryRow],
    *,
    max_key_chars: int = MAX_KEY_CHARS,
) -> list[tuple[tuple[int, ...], str, list[CompiledRegistryRow]]]:
    """Group rows of one dataflow into compact multi-dimension `+` query batches.

    Groups rows by `(n_dims, empty_positions_tuple)` so series with different wildcard
    positions or trailing-dimension lengths (e.g. CHN 15-dim vs 13-dim QNA) stay cleanly
    aligned. Returns tuples of `(fixed_dim_indices, sdmx_key, batch_rows)`.
    """
    by_mask: dict[tuple[int, tuple[int, ...]], list[CompiledRegistryRow]] = {}
    for row in rows:
        parts = row.series_id.split(".")
        empty_pos = tuple(i for i, p in enumerate(parts) if p == "")
        by_mask.setdefault((len(parts), empty_pos), []).append(row)

    batches: list[tuple[tuple[int, ...], str, list[CompiledRegistryRow]]] = []
    for (n_dims, empty_pos), mask_rows in by_mask.items():
        empty_set = set(empty_pos)
        fixed_indices = tuple(i for i in range(n_dims) if i not in empty_set)
        batches.extend(_pack_mask_rows(mask_rows, n_dims, fixed_indices, max_key_chars))
    return batches


def _combine_sdmx_key(rows: list[CompiledRegistryRow], n_dims: int) -> str:
    dim_vals: list[set[str]] = [set() for _ in range(n_dims)]
    for row in rows:
        parts = row.series_id.split(".")
        for i, p in enumerate(parts):
            if p:
                dim_vals[i].add(p)
    return ".".join("+".join(sorted(vals)) if vals else "" for vals in dim_vals)


def _pack_mask_rows(
    rows: list[CompiledRegistryRow],
    n_dims: int,
    fixed_indices: tuple[int, ...],
    max_key_chars: int,
) -> list[tuple[tuple[int, ...], str, list[CompiledRegistryRow]]]:
    full_key = _combine_sdmx_key(rows, n_dims)
    if len(full_key) <= max_key_chars or len(rows) <= 1:
        return [(fixed_indices, full_key, rows)]

    # Split along the dimension with the highest cardinality (usually REF_AREA)
    dim_buckets: list[dict[str, list[CompiledRegistryRow]]] = [{} for _ in range(n_dims)]
    for row in rows:
        parts = row.series_id.split(".")
        for i in fixed_indices:
            dim_buckets[i].setdefault(parts[i], []).append(row)

    split_dim = max(fixed_indices, key=lambda i: len(dim_buckets[i]))
    val_keys = sorted(dim_buckets[split_dim].keys())
    if len(val_keys) <= 1:
        mid = len(rows) // 2
        return _pack_mask_rows(rows[:mid], n_dims, fixed_indices, max_key_chars) + _pack_mask_rows(
            rows[mid:], n_dims, fixed_indices, max_key_chars
        )

    mid = len(val_keys) // 2
    left_rows = [r for k in val_keys[:mid] for r in dim_buckets[split_dim][k]]
    right_rows = [r for k in val_keys[mid:] for r in dim_buckets[split_dim][k]]
    return _pack_mask_rows(left_rows, n_dims, fixed_indices, max_key_chars) + _pack_mask_rows(
        right_rows, n_dims, fixed_indices, max_key_chars
    )


def _dataset_request_signature(rows: list[CompiledRegistryRow], min_dt: date) -> str:
    payload = {
        "start_date": min_dt.isoformat(),
        "series": sorted((r.series_uid, r.series_id, r.frequency) for r in rows),
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class OECDDirectConnector(BaseConnector):
    """Batched direct OECD SDMX CSV connector compliant with OECD API best practices."""

    provider_name = "OECD_DIRECT"

    def __init__(
        self,
        settings: Settings,
        *,
        min_interval_sec: float = 0.8,
        use_content_constraint: bool = True,
    ) -> None:
        super().__init__(settings)
        self.min_interval_sec = min_interval_sec
        self.use_content_constraint = use_content_constraint
        self._last_req_ts = 0.0
        self._sync_conn: duckdb.DuckDBPyConnection | None = None
        self._force_refresh: bool = False
        self._pending_sync_updates: list[tuple[str, str, str, list[str]]] = []

    def set_sync_context(
        self,
        conn: duckdb.DuckDBPyConnection,
        *,
        force_refresh: bool = False,
    ) -> None:
        """Attach active DuckDB connection for `contentconstraint` skip checks."""
        self._sync_conn = conn
        self._force_refresh = force_refresh
        self._pending_sync_updates = []

    def commit_sync_state(self) -> None:
        """Persist updated `contentconstraint` timestamps after observations commit cleanly."""
        if self._sync_conn is None or not self._pending_sync_updates:
            return
        cur = self._sync_conn.cursor()
        try:
            cur.executemany(
                """
                INSERT OR REPLACE INTO provider_sync_state (
                    provider, dataset_key, remote_version, request_signature,
                    succeeded_uids, last_synced_at
                ) VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                [
                    [self.provider_name, ds, vf, sig, json.dumps(sorted(uids))]
                    for ds, vf, sig, uids in self._pending_sync_updates
                ],
            )
        except duckdb.Error:
            pass
        finally:
            cur.close()
            self._pending_sync_updates = []

    def _load_cached_sync_state(
        self,
        dataset_key: str,
        request_sig: str,
    ) -> tuple[str, set[str]] | None:
        """Return `(stored_valid_from, intact_succeeded_uids)` if cached & still present in DuckDB."""
        if self._sync_conn is None or self._force_refresh:
            return None
        try:
            row = self._sync_conn.execute(
                """
                SELECT remote_version, request_signature, succeeded_uids
                FROM provider_sync_state
                WHERE provider = ? AND dataset_key = ?
                """,
                [self.provider_name, dataset_key],
            ).fetchone()
        except duckdb.Error:
            return None
        if not row or not row[0] or row[1] != request_sig:
            return None
        stored_vf = str(row[0])
        try:
            raw_uids = json.loads(row[2]) if isinstance(row[2], str) else (row[2] or [])
            cached_uids = [str(u) for u in raw_uids]
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
        if not cached_uids:
            return None

        # Verify all previously populated series still exist in DuckDB (never skip on empty DB)
        placeholders = ", ".join(["?"] * len(cached_uids))
        present = self._sync_conn.execute(
            f"""
            SELECT COUNT(DISTINCT series_uid)
            FROM observations
            WHERE series_uid IN ({placeholders})
              AND is_latest_vintage = TRUE
              AND quality_status != 'QUARANTINED'
            """,
            cached_uids,
        ).fetchone()[0]
        if int(present or 0) < len(cached_uids):
            return None
        return stored_vf, set(cached_uids)

    def _pace(self) -> None:
        elapsed = time.monotonic() - self._last_req_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_req_ts = time.monotonic()

    def _request_with_retry(
        self,
        client: httpx.Client,
        url: str,
        *,
        params: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        max_attempts: int = 3,
    ) -> httpx.Response:
        """Execute HTTP GET with Retry-After-aware 429 handling and exponential backoff on 5xx."""
        attempt = 0
        while True:
            attempt += 1
            self._pace()
            try:
                resp = client.get(url, params=params, headers=headers)
            except httpx.TransportError as exc:
                if attempt >= max_attempts:
                    raise _TransientOECDError(f"OECD SDMX transport error: {exc}") from exc
                time.sleep(min(2.0 * (2 ** (attempt - 1)), 15.0))
                continue

            if resp.status_code == 429:
                retry_after = parse_retry_after(resp.headers.get("Retry-After"))
                if (
                    retry_after is not None
                    and retry_after <= MAX_INLINE_RETRY_AFTER_SEC
                    and attempt < max_attempts
                ):
                    time.sleep(max(retry_after, 1.0))
                    continue
                wait_hint = f" (Retry-After={retry_after:.0f}s)" if retry_after is not None else ""
                raise _RateLimitedOECDError(
                    f"OECD SDMX HTTP 429 rate-limited{wait_hint}",
                    retry_after_sec=retry_after,
                )

            if resp.status_code in {500, 502, 503, 504}:
                if attempt >= max_attempts:
                    raise _TransientOECDError(f"OECD SDMX HTTP {resp.status_code}")
                time.sleep(min(2.0 * (2 ** (attempt - 1)), 15.0))
                continue

            return resp

    def _fetch_content_constraint_valid_from(
        self,
        client: httpx.Client,
        provider_dataset: str,
    ) -> tuple[str | None, int]:
        """Fetch lightweight SDMX `contentconstraint` `validFrom` timestamp for a dataflow."""
        if "," not in provider_dataset:
            return None, 0
        agency, dataflow = provider_dataset.split(",", 1)
        url = f"{OECD_SDMX_CONSTRAINT_URL}/{agency}/CR_A_{dataflow}"
        try:
            resp = self._request_with_retry(
                client,
                url,
                headers={"Accept": SDMX_STRUCT_JSON_ACCEPT},
                max_attempts=2,
            )
        except _RateLimitedOECDError:
            raise
        except (_TransientOECDError, httpx.HTTPError, ValueError):
            return None, 1

        if resp.status_code != 200:
            return None, 1
        try:
            payload: dict[str, Any] = resp.json()
            ccs = (payload.get("data") or {}).get("contentConstraints") or []
            if ccs and isinstance(ccs[0], dict) and ccs[0].get("validFrom"):
                return str(ccs[0]["validFrom"]), 1
        except (ValueError, KeyError, TypeError):
            pass
        return None, 1

    def _fetch_csv(
        self,
        client: httpx.Client,
        url: str,
        params: dict[str, str],
    ) -> str:
        resp = self._request_with_retry(
            client,
            url,
            params=params,
            headers={"Accept": SDMX_CSV_ACCEPT},
            max_attempts=3,
        )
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
        self._pending_sync_updates = []
        if not series_rows:
            return res

        min_dt = start_date or date(1995, 1, 1)

        # Group all requested series strictly by OECD dataflow (`agency,dataflow`)
        by_dataset: dict[str, list[CompiledRegistryRow]] = {}
        for row in series_rows:
            ds = row.provider_dataset  # e.g. "OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA"
            if not ds:
                res.failed_uids[row.series_uid] = "Missing OECD agency,dataflow in provider_dataset"
                continue
            by_dataset.setdefault(ds, []).append(row)

        rate_limit_error: str | None = None

        with httpx.Client(
            timeout=45.0,
            follow_redirects=True,
            headers={
                "User-Agent": OECD_USER_AGENT,
                "Accept-Language": "en",
                "Accept-Encoding": "gzip, deflate",
            },
        ) as client:
            for ds, ds_rows in by_dataset.items():
                if rate_limit_error is not None:
                    for row in ds_rows:
                        res.failed_uids[row.series_uid] = rate_limit_error
                    continue

                req_sig = _dataset_request_signature(ds_rows, min_dt)
                remote_valid_from: str | None = None

                # Optional lightweight contentconstraint pre-check to skip unchanged dataflows
                if self.use_content_constraint and self._sync_conn is not None:
                    cached = self._load_cached_sync_state(ds, req_sig)
                    try:
                        remote_valid_from, meta_reqs = self._fetch_content_constraint_valid_from(
                            client, ds
                        )
                        res.http_requests_count += meta_reqs
                    except _RateLimitedOECDError as exc:
                        rate_limit_error = str(exc)
                        for row in ds_rows:
                            res.failed_uids[row.series_uid] = rate_limit_error
                        continue

                    if (
                        cached is not None
                        and remote_valid_from is not None
                        and cached[0] == remote_valid_from
                    ):
                        cached_succ = cached[1]
                        for row in ds_rows:
                            if row.series_uid in cached_succ:
                                res.succeeded_uids.add(row.series_uid)
                            else:
                                res.failed_uids[row.series_uid] = (
                                    f"OECD_DIRECT {ds} unchanged (validFrom={remote_valid_from}); "
                                    f"0 observations for {row.series_id}"
                                )
                        continue

                batches = build_dataflow_batches(ds_rows)
                counts: dict[str, int] = {r.series_uid: 0 for r in ds_rows}
                ds_had_transport_err = False

                for fixed_indices, sdmx_key, batch_rows in batches:
                    if rate_limit_error is not None:
                        for row in batch_rows:
                            res.failed_uids[row.series_uid] = rate_limit_error
                        ds_had_transport_err = True
                        continue

                    freqs = {r.frequency for r in batch_rows}
                    if freqs == {"Q"}:
                        since_str = f"{min_dt.year}-Q{(min_dt.month - 1) // 3 + 1}"
                    elif freqs == {"M"}:
                        since_str = min_dt.strftime("%Y-%m")
                    else:
                        # ISO date works across mixed M+Q queries per OECD API spec p. 4
                        since_str = min_dt.isoformat()

                    url = f"{OECD_SDMX_DATA_URL}/{ds},/{sdmx_key}"
                    try:
                        text = self._fetch_csv(
                            client,
                            url,
                            {"startPeriod": since_str, "detail": "DataOnly"},
                        )
                        res.http_requests_count += 1
                        if not text.strip():
                            continue

                        delim = sniff_sdmx_csv_delimiter(text)
                        reader = csv.DictReader(io.StringIO(text), delimiter=delim)
                        dim_cols = extract_sdmx_dimension_columns(reader.fieldnames)
                        if not dim_cols:
                            raise ValueError(
                                f"OECD SDMX CSV for {ds} missing dimension/TIME_PERIOD columns "
                                f"(headers={reader.fieldnames})"
                            )

                        # Match across all specified dimension positions present in the CSV DSD.
                        # Legacy series IDs may include extra trailing attribute slots beyond
                        # the dataflow's dimension count (e.g. CHN DF_QNA '..CNY' on 13-dim QNA),
                        # which OECD's REST endpoint ignores.
                        active_indices = tuple(i for i in fixed_indices if i < len(dim_cols))
                        if not active_indices:
                            raise ValueError(
                                f"OECD SDMX CSV for {ds} has {len(dim_cols)} dimensions "
                                f"({dim_cols}), none overlapping requested key indices"
                            )
                        active_key_map: dict[tuple[str, ...], list[CompiledRegistryRow]] = {}
                        for row in batch_rows:
                            parts = row.series_id.split(".")
                            row_key = tuple(parts[i] for i in active_indices)
                            active_key_map.setdefault(row_key, []).append(row)

                        for rec in reader:
                            if rec.get("ACTION") == "D":
                                continue
                            rec_key = tuple(
                                (rec.get(dim_cols[i]) or "").strip() for i in active_indices
                            )
                            matched_rows = active_key_map.get(rec_key)
                            if not matched_rows:
                                continue
                            raw_t = (rec.get("TIME_PERIOD") or "").strip()
                            val = parse_clean_float(rec.get("OBS_VALUE"))
                            if val is None or not raw_t:
                                continue
                            for row in matched_rows:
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
                                counts[row.series_uid] += 1
                    except _RateLimitedOECDError as exc:
                        rate_limit_error = str(exc)
                        ds_had_transport_err = True
                        for row in batch_rows:
                            res.failed_uids[row.series_uid] = rate_limit_error
                    except (_TransientOECDError, httpx.HTTPError, ValueError, csv.Error) as exc:
                        ds_had_transport_err = True
                        for row in batch_rows:
                            res.failed_uids[row.series_uid] = str(exc)

                ds_succ_uids: list[str] = []
                for row in ds_rows:
                    if counts[row.series_uid] > 0:
                        res.succeeded_uids.add(row.series_uid)
                        ds_succ_uids.append(row.series_uid)
                    elif row.series_uid not in res.failed_uids:
                        res.failed_uids[row.series_uid] = (
                            f"OECD_DIRECT {ds} returned 0 observations for {row.series_id}"
                        )

                if not ds_had_transport_err and remote_valid_from and ds_succ_uids:
                    self._pending_sync_updates.append((ds, remote_valid_from, req_sig, ds_succ_uids))

        return res
