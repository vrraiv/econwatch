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
