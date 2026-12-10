"""Pure read-only analytics & shared Global Backdrop snapshot engine."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import duckdb
import numpy as np

from econwatch.global_pulse.config import GlobalSeriesSpec, load_global_series_specs

PERCENTILE_BASELINE = date(2000, 1, 1)

CPB_REGION_META: list[tuple[str, str, str, str]] = [
    ("WLD", "WORLD", "World", "World"),
    ("ADV", "ADVANCED", "Advanced Economies", "Advanced"),
    ("USA", "ADVANCED", "United States", "US"),
    ("EA20", "ADVANCED", "Euro Area", "Euro Area"),
    ("GBR", "ADVANCED", "United Kingdom", "UK"),
    ("JPN", "ADVANCED", "Japan", "Japan"),
    ("ASIA_ADV", "ADVANCED", "Advanced Asia ex-Japan", "Adv. Asia"),
    ("OAE", "ADVANCED", "Other Advanced Economies", "Other AE"),
    ("EM", "EMERGING", "Emerging Economies", "Emerging"),
    ("CHN", "EMERGING", "China", "China"),
    ("EM_ASIA", "EMERGING", "Emerging Asia ex-China", "EM Asia"),
    ("EE_CIS", "EMERGING", "Eastern Europe / CIS", "EE / CIS"),
    ("LATAM", "EMERGING", "Latin America", "LatAm"),
    ("AFR_ME", "EMERGING", "Africa & Middle East", "Africa & ME"),
]


@dataclass
class SeriesData:
    spec: GlobalSeriesSpec
    dates: list[date]
    periods: list[str]
    values: list[float]


def _round_sig(val: float | None, decimals: int = 4) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), decimals)


def _table_exists(conn: duckdb.DuckDBPyConnection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM information_schema.tables WHERE table_schema = 'main' AND table_name = ?",
        [table_name],
    ).fetchone()
    return row is not None


def load_global_series_map(
    conn: duckdb.DuckDBPyConnection,
    specs: list[GlobalSeriesSpec] | None = None,
    *,
    strict_alias: bool = False,
) -> dict[str, SeriesData]:
    """Read all global series from `global_observations` + aliased `observations.value_canonical`."""
    spec_list = specs if specs is not None else load_global_series_specs()
    out: dict[str, SeriesData] = {}

    if _table_exists(conn, "global_observations"):
        rows = conn.execute(
            """
            SELECT series_key, obs_date, period_label, value
            FROM global_observations
            ORDER BY series_key, obs_date ASC
            """
        ).fetchall()
        grouped: dict[str, tuple[list[date], list[str], list[float]]] = {}
        for sk, odt, plbl, val in rows:
            if val is None or not math.isfinite(float(val)):
                continue
            bucket = grouped.get(sk)
            if bucket is None:
                bucket = ([], [], [])
                grouped[sk] = bucket
            bucket[0].append(odt)
            bucket[1].append(str(plbl))
            bucket[2].append(float(val))
        for spec in spec_list:
            if not spec.is_alias and spec.series_key in grouped:
                dts, pers, vals = grouped[spec.series_key]
                out[spec.series_key] = SeriesData(spec=spec, dates=dts, periods=pers, values=vals)

    # Resolve natural-key aliases from existing `observations` (zero duplicate ingestion)
    if _table_exists(conn, "series_registry") and _table_exists(conn, "observations"):
        for spec in spec_list:
            if not spec.is_alias:
                continue
            matches = conn.execute(
                """
                SELECT series_uid
                FROM series_registry
                WHERE provider = ? AND series_id = ? AND is_active = TRUE
                """,
                [spec.alias_provider, spec.alias_series_id],
            ).fetchall()
            if len(matches) != 1:
                if strict_alias:
                    raise RuntimeError(
                        f"Alias {spec.series_key} ({spec.alias_provider}:{spec.alias_series_id}) "
                        f"expected 1 active series_registry match, found {len(matches)}"
                    )
                if not matches:
                    continue
            uid = matches[0][0]
            obs_rows = conn.execute(
                """
                SELECT obs_date, period_label, value_canonical
                FROM observations
                WHERE series_uid = ?
                  AND is_latest_vintage = TRUE
                  AND quality_status != 'QUARANTINED'
                ORDER BY obs_date ASC
                """,
                [uid],
            ).fetchall()
            if not obs_rows:
                continue
            mult = spec.display_multiplier
            dts: list[date] = []
            pers: list[str] = []
            vals: list[float] = []
            for odt, plbl, v in obs_rows:
                if v is None or not math.isfinite(float(v)):
                    continue
                dts.append(odt)
                pers.append(str(plbl))
                vals.append(float(v) * mult)
            if dts:
                out[spec.series_key] = SeriesData(spec=spec, dates=dts, periods=pers, values=vals)

    return out


def load_ingest_statuses(conn: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    if not _table_exists(conn, "global_ingest_status"):
        return []
    rows = conn.execute(
        """
        SELECT connector_id, last_run_at, last_success_at, status,
               rows_written, source_vintage, error_message
        FROM global_ingest_status
        ORDER BY connector_id
        """
    ).fetchall()
    return [
        {
            "connectorId": r[0],
            "lastRunAt": r[1].isoformat() if r[1] else None,
            "lastSuccessAt": r[2].isoformat() if r[2] else None,
            "status": r[3],
            "rowsWritten": int(r[4] or 0),
            "sourceVintage": r[5],
            "errorMessage": r[6],
        }
        for r in rows
    ]


def _find_value_on_or_before(
    dates: list[date],
    values: list[float],
    target: date,
    *,
    max_gap_days: int = 45,
) -> float | None:
    best_idx = -1
    for i in range(len(dates) - 1, -1, -1):
        if dates[i] <= target:
            best_idx = i
            break
    if best_idx < 0:
        return None
    if (target - dates[best_idx]).days > max_gap_days:
        return None
    return values[best_idx]


def _classify_regime(
    spec: GlobalSeriesSpec,
    latest_val: float,
    pct: float | None,
) -> str | None:
    if pct is None or spec.polarity not in {"higher_is_stress", "higher_is_tighter"}:
        return None

    # Bounded [0, 1] ECB CISS / SovCISS: apply raw-level floor so micro-moves near 0.04 never alarm
    if spec.scale_kind == "bounded_01":
        if latest_val < 0.08:
            return "Calm"
        if latest_val < 0.14:
            return "Normal"
        if latest_val >= 0.45 or (pct >= 90.0 and latest_val >= 0.30):
            return "Stressed"
        if latest_val >= 0.25 or (pct >= 75.0 and latest_val >= 0.18):
            return "Elevated"
        return "Normal"

    if spec.polarity == "higher_is_tighter":
        if pct >= 85.0:
            return "Restrictive"
        if pct >= 65.0:
            return "Tight"
        if pct <= 25.0:
            return "Loose"
        return "Normal"

    # higher_is_stress (OFR FSI, STLFSI4, BAA10Y, VIX, GSCPI)
    if pct >= 85.0:
        return "Stressed"
    if pct >= 65.0:
        return "Elevated"
    if pct <= 25.0:
        return "Calm"
    return "Normal"


def compute_series_stats(
    data: SeriesData,
    *,
    as_of: date | None = None,
) -> dict[str, Any]:
    """Compute standardized latest metrics, deltas, 2000+ percentile, and regime label."""
    spec = data.spec
    dts = data.dates
    pers = data.periods
    vals = data.values
    today = as_of or date.today()

    latest_dt = dts[-1]
    latest_per = pers[-1]
    latest_val = vals[-1]

    v_1w = _find_value_on_or_before(dts, vals, latest_dt - timedelta(days=5), max_gap_days=14) if spec.frequency in {"D", "W"} else None
    v_1m = _find_value_on_or_before(dts, vals, latest_dt - timedelta(days=27), max_gap_days=45)
    v_3m = _find_value_on_or_before(dts, vals, latest_dt - timedelta(days=85), max_gap_days=45)
    v_ytd = _find_value_on_or_before(dts, vals, date(latest_dt.year - 1, 12, 31), max_gap_days=65)
    v_1y = _find_value_on_or_before(dts, vals, latest_dt - timedelta(days=360), max_gap_days=50)

    def _diff(prev: float | None) -> float | None:
        return _round_sig(latest_val - prev, 3) if prev is not None else None

    def _pct_chg(prev: float | None) -> float | None:
        if prev is None or abs(prev) < 1e-9:
            return None
        return _round_sig((latest_val / prev - 1.0) * 100.0, 2)

    # CPB native non-annualized 3M/3M % (for monthly indices/volumes)
    mom_3m3m: float | None = None
    if spec.frequency == "M" and len(vals) >= 6:
        s_curr = sum(vals[-3:])
        s_prev = sum(vals[-6:-3])
        if abs(s_prev) > 1e-9:
            mom_3m3m = _round_sig((s_curr / s_prev - 1.0) * 100.0, 2)

    # History length & 2000-01-01 baseline percentile
    history_years = (latest_dt - dts[0]).days / 365.25
    history_capped = history_years < 9.5

    pct_2000: float | None = None
    regime: str | None = None
    range_3y_pct: float | None = None
    range_3y_min: float | None = None
    range_3y_max: float | None = None

    if history_capped:
        cutoff_3y = latest_dt - timedelta(days=365 * 3 + 5)
        w3 = [v for d, v in zip(dts, vals) if d >= cutoff_3y]
        if w3:
            lo, hi = min(w3), max(w3)
            range_3y_min = _round_sig(lo, 2)
            range_3y_max = _round_sig(hi, 2)
            if hi - lo > 1e-9:
                range_3y_pct = _round_sig((latest_val - lo) / (hi - lo) * 100.0, 1)
    else:
        base_vals = [v for d, v in zip(dts, vals) if d >= PERCENTILE_BASELINE]
        if len(base_vals) >= 24:
            arr = np.asarray(base_vals, dtype=float)
            pct_2000 = _round_sig(float(np.mean(arr <= latest_val) * 100.0), 1)
            regime = _classify_regime(spec, latest_val, pct_2000)

    above_avg = (
        bool(latest_val > 0.0)
        if spec.scale_kind in {"zero_centered", "gdp_pp"}
        else None
    )
    is_stale = (today - latest_dt).days > spec.staleness_days

    return {
        "seriesKey": spec.series_key,
        "name": spec.name,
        "shortName": spec.short_name,
        "region": spec.region_or_iso,
        "subgroup": spec.subgroup,
        "frequency": spec.frequency,
        "units": spec.units,
        "scaleKind": spec.scale_kind,
        "polarity": spec.polarity,
        "latestDate": latest_dt.isoformat(),
        "latestPeriod": latest_per,
        "latestValue": _round_sig(latest_val, 3),
        "chg1w": _diff(v_1w),
        "chg1m": _diff(v_1m),
        "chg3m": _diff(v_3m),
        "pctChg1m": _pct_chg(v_1m),
        "pctChg3m": _pct_chg(v_3m),
        "pctChgYtd": _pct_chg(v_ytd),
        "pctChgYoy": _pct_chg(v_1y),
        "mom3m3m": mom_3m3m,
        "percentile2000": pct_2000,
        "regimeLabel": regime,
        "aboveAvg": above_avg,
        "historyCapped": history_capped,
        "range3yPct": range_3y_pct,
        "range3yMin": range_3y_min,
        "range3yMax": range_3y_max,
        "isStale": is_stale,
    }


def compact_history(
    dates: list[date],
    values: list[float],
    *,
    frequency: str,
    daily_years: int = 3,
    prior_bucket: str = "week",
    min_date: date = date(1998, 1, 1),
    decimals: int = 3,
) -> tuple[list[str], list[float]]:
    """Compact daily histories to trailing daily + weekly/monthly prior; keep full monthly/weekly."""
    if not dates:
        return [], []
    if frequency != "D":
        out_d: list[str] = []
        out_v: list[float] = []
        for d, v in zip(dates, values):
            if d < min_date:
                continue
            out_d.append(d.isoformat())
            out_v.append(round(float(v), decimals))
        return out_d, out_v

    cutoff_daily = dates[-1] - timedelta(days=365 * daily_years)
    prior_buckets: dict[tuple[int, int], tuple[date, float]] = {}
    recent: list[tuple[date, float]] = []
    for d, v in zip(dates, values):
        if d < min_date:
            continue
        if d >= cutoff_daily:
            recent.append((d, v))
        elif prior_bucket == "month":
            prior_buckets[(d.year, d.month)] = (d, v)
        else:
            iso = d.isocalendar()
            prior_buckets[(iso.year, iso.week)] = (d, v)

    combined = sorted(prior_buckets.values(), key=lambda x: x[0]) + recent
    return [d.isoformat() for d, _ in combined], [round(float(v), decimals) for _, v in combined]


def compute_monthly_yoy_series(
    dates: list[date],
    values: list[float],
) -> list[float | None]:
    by_ym = {(d.year, d.month): v for d, v in zip(dates, values)}
    out: list[float | None] = []
    for d, v in zip(dates, values):
        prev = by_ym.get((d.year - 1, d.month))
        if prev is None or abs(prev) < 1e-9:
            out.append(None)
        else:
            out.append(round((v / prev - 1.0) * 100.0, 2))
    return out


def compute_monthly_3m3m_series(values: list[float]) -> list[float | None]:
    out: list[float | None] = []
    for i in range(len(values)):
        if i < 5:
            out.append(None)
            continue
        s_curr = values[i] + values[i - 1] + values[i - 2]
        s_prev = values[i - 3] + values[i - 4] + values[i - 5]
        if abs(s_prev) < 1e-9:
            out.append(None)
        else:
            out.append(round((s_curr / s_prev - 1.0) * 100.0, 2))
    return out


def build_global_backdrop_snapshot(
    conn: duckdb.DuckDBPyConnection,
    *,
    series_map: dict[str, SeriesData] | None = None,
    as_of: date | None = None,
) -> dict[str, Any]:
    """Pure read-only summary shared by `weekly.py`, `overview/heatmap_latest.json`, and shards."""
    today = as_of or date.today()
    smap = series_map if series_map is not None else load_global_series_map(conn)

    def _stat(key: str) -> dict[str, Any] | None:
        sd = smap.get(key)
        return compute_series_stats(sd, as_of=today) if sd else None

    ofr = _stat("OFR_FSI")
    ea_ciss = _stat("ECB_CISS_EA20")
    nfci = _stat("US_NFCI")
    fcig_3y = _stat("FED_FCIG_3YR")
    fcig_1y = _stat("FED_FCIG_1YR")
    baa10y = _stat("US_BAA10Y")

    # Headline financial conditions regime driven strictly by OFR (global), NFCI (US), EA20 CISS (EA)
    regime_rank = {"Calm": 0, "Loose": 0, "Normal": 1, "Elevated": 2, "Tight": 2, "Stressed": 3, "Restrictive": 3}
    headline_regimes = [
        x["regimeLabel"] for x in (ofr, ea_ciss, nfci) if x and x.get("regimeLabel")
    ]
    if headline_regimes:
        worst = max(regime_rank.get(r, 1) for r in headline_regimes)
        fc_regime = {0: "Calm", 1: "Normal", 2: "Elevated", 3: "Stressed"}[worst]
    else:
        fc_regime = None

    wt_vol = _stat("CPB_VOL_WORLD_TRADE")
    wt_px = _stat("CPB_PX_WORLD_TRADE")
    wip = _stat("CPB_IP_WORLD")
    gscpi = _stat("NYFED_GSCPI")
    bdry = _stat("BDRY_FREIGHT_ETF")

    wb_tot = _stat("WB_IDX_TOTAL")
    wb_nrg = _stat("WB_IDX_ENERGY")
    wb_met = _stat("WB_IDX_METALS")
    wb_food = _stat("WB_IDX_FOOD")
    brent = _stat("COMM_BRENT_ICE")
    copper = _stat("COMM_COPPER_COMEX")
    gold = _stat("COMM_GOLD_COMEX")

    has_any = any(x is not None for x in (ofr, ea_ciss, nfci, wt_vol, gscpi, wb_tot, brent))
    if not has_any:
        return {}

    return {
        "asOfDate": today.isoformat(),
        "financialConditions": {
            "regimeLabel": fc_regime,
            "ofrFsi": ofr["latestValue"] if ofr else None,
            "ofrFsiChg1w": ofr["chg1w"] if ofr else None,
            "ofrFsiChg1m": ofr["chg1m"] if ofr else None,
            "ofrFsiPct": ofr["percentile2000"] if ofr else None,
            "ofrFsiDate": ofr["latestDate"] if ofr else None,
            "ea20Ciss": ea_ciss["latestValue"] if ea_ciss else None,
            "ea20CissChg1m": ea_ciss["chg1m"] if ea_ciss else None,
            "ea20CissRegime": ea_ciss["regimeLabel"] if ea_ciss else None,
            "ea20CissDate": ea_ciss["latestDate"] if ea_ciss else None,
            "usNfci": nfci["latestValue"] if nfci else None,
            "usNfciChg1m": nfci["chg1m"] if nfci else None,
            "usNfciRegime": nfci["regimeLabel"] if nfci else None,
            "fedFciG3y": fcig_3y["latestValue"] if fcig_3y else None,
            "fedFciG1y": fcig_1y["latestValue"] if fcig_1y else None,
            "fedFciGPeriod": fcig_3y["latestPeriod"] if fcig_3y else None,
            "baa10yBps": baa10y["latestValue"] if baa10y else None,
            "baa10yRegime": baa10y["regimeLabel"] if baa10y else None,
        },
        "globalTrade": {
            "worldTrade3m3m": wt_vol["mom3m3m"] if wt_vol else None,
            "worldTradeYoy": wt_vol["pctChgYoy"] if wt_vol else None,
            "worldTradePricesYoy": wt_px["pctChgYoy"] if wt_px else None,
            "worldIpYoy": wip["pctChgYoy"] if wip else None,
            "cpbPeriod": wt_vol["latestPeriod"] if wt_vol else None,
            "gscpi": gscpi["latestValue"] if gscpi else None,
            "gscpiRegime": gscpi["regimeLabel"] if gscpi else None,
            "gscpiPeriod": gscpi["latestPeriod"] if gscpi else None,
            "bdry": bdry["latestValue"] if bdry else None,
            "bdryChg1mPct": bdry["pctChg1m"] if bdry else None,
        },
        "commodities": {
            "wbTotalYoy": wb_tot["pctChgYoy"] if wb_tot else None,
            "wbEnergyYoy": wb_nrg["pctChgYoy"] if wb_nrg else None,
            "wbMetalsYoy": wb_met["pctChgYoy"] if wb_met else None,
            "wbFoodYoy": wb_food["pctChgYoy"] if wb_food else None,
            "wbPeriod": wb_tot["latestPeriod"] if wb_tot else None,
            "brent": brent["latestValue"] if brent else None,
            "brentChg1mPct": brent["pctChg1m"] if brent else None,
            "brentDate": brent["latestDate"] if brent else None,
            "copper": copper["latestValue"] if copper else None,
            "copperChg1mPct": copper["pctChg1m"] if copper else None,
            "gold": gold["latestValue"] if gold else None,
            "goldChg1mPct": gold["pctChg1m"] if gold else None,
        },
    }


def extract_trade_pulse_scalars(backdrop: dict[str, Any]) -> dict[str, Any] | None:
    """Tiny 5-field scalar object embedded in `overview/heatmap_latest.json` for zero-fetch Matrix pill."""
    gt = backdrop.get("globalTrade")
    if not isinstance(gt, dict):
        return None
    if gt.get("worldTrade3m3m") is None and gt.get("gscpi") is None:
        return None
    return {
        "worldTrade3m3m": gt.get("worldTrade3m3m"),
        "worldTradeYoy": gt.get("worldTradeYoy"),
        "cpbPeriod": gt.get("cpbPeriod"),
        "gscpi": gt.get("gscpi"),
        "gscpiPeriod": gt.get("gscpiPeriod"),
    }
