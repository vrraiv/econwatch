"""Declarative derived canonical series evaluator (e.g. Non-Res GFCF = GFCF - Dwellings)."""

from __future__ import annotations

from datetime import date

import duckdb

from econwatch.config import CompiledRegistryRow
from econwatch.connectors.base import RawObservation


def compute_derived_observations(
    conn: duckdb.DuckDBPyConnection,
    derived_rows: list[CompiledRegistryRow],
) -> tuple[list[RawObservation], set[str], dict[str, str]]:
    """Compute observations for `provider == 'DERIVED'` rows from canonical Gold series."""
    observations: list[RawObservation] = []
    succeeded: set[str] = set()
    failed: dict[str, str] = {}

    for row in derived_rows:
        meta = row.metadata_json or {}
        formula = str(meta.get("formula", "")).lower()
        lhs_ind = meta.get("lhs_indicator")
        rhs_ind = meta.get("rhs_indicator")

        if not formula or not lhs_ind or not rhs_ind:
            failed[row.series_uid] = (
                "Derived series missing required metadata keys: formula, lhs_indicator, rhs_indicator"
            )
            continue

        lhs_cid = f"{row.country_iso}.{lhs_ind}"
        rhs_cid = f"{row.country_iso}.{rhs_ind}"

        cur = conn.cursor()
        try:
            # Verify LHS and RHS selected series share compatible units, currency, frequency, and provider
            meta_check = cur.execute(
                """
                SELECT r.canonical_id, r.provider, r.frequency, r.units, r.currency
                FROM v_selected_series s
                JOIN series_registry r ON s.series_uid = r.series_uid
                WHERE r.canonical_id IN (?, ?)
                """,
                [lhs_cid, rhs_cid],
            ).fetchall()
            meta_by_cid = {r[0]: (r[1], r[2], r[3], r[4]) for r in meta_check}
            if lhs_cid not in meta_by_cid or rhs_cid not in meta_by_cid:
                failed[row.series_uid] = f"Missing active selected source for {lhs_cid} or {rhs_cid}"
                continue
            l_prov, l_freq, l_units, l_curr = meta_by_cid[lhs_cid]
            r_prov, r_freq, r_units, r_curr = meta_by_cid[rhs_cid]
            if formula in {"subtract", "add"}:
                if l_freq != r_freq or l_units != r_units or l_curr != r_curr:
                    failed[row.series_uid] = (
                        f"Incompatible units/currency/freq for {formula}: "
                        f"{lhs_cid}=({l_freq},{l_units},{l_curr}) vs {rhs_cid}=({r_freq},{r_units},{r_curr})"
                    )
                    continue
                if l_prov != r_prov:
                    failed[row.series_uid] = (
                        f"Provider mismatch on {formula} ({lhs_cid}={l_prov} vs {rhs_cid}={r_prov}); "
                        "refusing to subtract across potentially different base years."
                    )
                    continue

            joined = cur.execute(
                """
                SELECT
                    l.obs_date,
                    l.period_label,
                    l.value_canonical AS lhs_val,
                    r.value_canonical AS rhs_val
                FROM v_gold_observations l
                JOIN v_gold_observations r
                  ON l.obs_date = r.obs_date
                WHERE l.canonical_id = ?
                  AND r.canonical_id = ?
                ORDER BY l.obs_date ASC
                """,
                [lhs_cid, rhs_cid],
            ).fetchall()
        finally:
            cur.close()

        if not joined:
            failed[row.series_uid] = f"No overlapping observations for {lhs_cid} and {rhs_cid}"
            continue

        added = 0
        for obs_dt, period_label, lhs_val, rhs_val in joined:
            lv = float(lhs_val)
            rv = float(rhs_val)
            if formula == "subtract":
                val = lv - rv
            elif formula == "add":
                val = lv + rv
            elif formula == "ratio":
                if abs(rv) < 1e-12:
                    continue
                val = lv / rv
            elif formula == "pct_share":
                if abs(rv) < 1e-12:
                    continue
                val = (lv / rv) * 100.0
            else:
                failed[row.series_uid] = f"Unsupported derived formula '{formula}'"
                added = -1
                break

            observations.append(
                RawObservation(
                    series_uid=row.series_uid,
                    canonical_id=row.canonical_id,
                    obs_date=obs_dt if isinstance(obs_dt, date) else date.fromisoformat(str(obs_dt)),
                    period_label=str(period_label),
                    value_raw=round(val, 6),
                )
            )
            added += 1

        if added > 0:
            succeeded.add(row.series_uid)
        elif added == 0:
            failed[row.series_uid] = f"Derived formula produced 0 valid points for {row.canonical_id}"

    return observations, succeeded, failed
