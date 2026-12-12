"""Generate version-controlled weekly global macro & forecast tracking reports."""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from econwatch.config import Settings, get_settings
from econwatch.db.connection import connect_warehouse
from econwatch.gar.compiler import extract_gar_pulse_summary
from econwatch.global_pulse.analytics import (
    build_global_backdrop_snapshot,
    compute_series_stats,
    load_global_series_map,
)
from econwatch.quality.transforms import summarize_series

THEME_LABELS: dict[str, str] = {
    "NATIONAL_ACCOUNTS": "National Accounts & Activity",
    "CONSUMER_DEMAND": "Consumer & Domestic Demand",
    "HOUSING_CONSTRUCTION": "Housing & Construction",
    "EXTERNAL_SECTOR": "External Sector & Trade",
    "INFLATION_LABOR": "Inflation & Labor Markets",
    "SURVEYS_LEADING": "Surveys & Leading Indicators",
    "MONETARY_MARKETS": "Monetary Policy & Financial Markets",
}

FORECAST_ORDER = [
    "USA",
    "EA20",
    "DEU",
    "FRA",
    "ITA",
    "ESP",
    "NLD",
    "GBR",
    "JPN",
    "CAN",
    "AUS",
    "NZL",
    "CHE",
    "SWE",
    "NOR",
    "POL",
    "CHN",
    "IND",
    "KOR",
    "TWN",
    "IDN",
    "BRA",
    "MEX",
]

PRIORITY_INDICATORS: dict[str, int] = {
    "GDP_REAL": 100,
    "CPI_HEADLINE": 95,
    "CPI_CORE": 92,
    "UNEMPLOYMENT_RATE": 90,
    "PMI_MFG_SURVEY": 88,
    "POLICY_RATE": 86,
    "IND_PROD": 84,
    "RETAIL_SALES": 82,
    "OECD_CLI": 80,
    "BUSINESS_CONFIDENCE": 78,
    "CONSUMER_CONFIDENCE": 75,
    "EXPORTS_GOODS": 72,
    "HOUSING_STARTS_PERMITS": 70,
    "WAGE_GROWTH": 68,
    "YIELD_10Y": 65,
}

# Headline Global Pulse series exported to canonical metrics.json:
# (series_key, display_label, reporting_unit, level_decimals)
GLOBAL_PULSE_METRIC_SPECS: list[tuple[str, str, str, int]] = [
    ("OFR_FSI", "OFR Financial Stress Index", "index", 3),
    ("ECB_CISS_EA20", "Euro Area CISS", "index", 3),
    ("US_NFCI", "Chicago Fed NFCI", "index", 3),
    ("FED_FCIG_3YR", "Fed FCI-G (3Y)", "pp", 3),
    ("FED_FCIG_1YR", "Fed FCI-G (1Y)", "pp", 3),
    ("US_BAA10Y", "Moody's Baa-10Y Spread", "bps", 1),
    ("CPB_VOL_WORLD_TRADE", "CPB World Trade Volume", "index", 2),
    ("CPB_PX_WORLD_TRADE", "CPB World Trade Prices", "index", 2),
    ("CPB_IP_WORLD", "CPB World Industrial Production", "index", 2),
    ("NYFED_GSCPI", "NY Fed GSCPI", "sd", 3),
    ("BDRY_FREIGHT_ETF", "BDRY Dry Bulk Freight", "USD", 2),
    ("WB_IDX_TOTAL", "World Bank Commodity Index (Total)", "index", 2),
    ("WB_IDX_ENERGY", "World Bank Commodity Index (Energy)", "index", 2),
    ("WB_IDX_METALS", "World Bank Commodity Index (Metals)", "index", 2),
    ("WB_IDX_FOOD", "World Bank Commodity Index (Food)", "index", 2),
    ("COMM_BRENT_ICE", "Brent Crude", "USD/bbl", 2),
    ("COMM_COPPER_COMEX", "Copper", "USD/mt", 2),
    ("COMM_GOLD_COMEX", "Gold", "USD/oz", 2),
]


def _round_clean(val: Any, ndigits: int = 2) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    r = round(f, ndigits)
    return 0.0 if r == 0.0 else r


def _compute_wow_pct(
    dates: list[date],
    vals: list[float],
    frequency: str,
    is_rate_or_level: bool,
) -> float | None:
    if is_rate_or_level or len(vals) < 2:
        return None
    latest_v = vals[-1]
    if frequency == "W":
        prev_v = vals[-2]
    elif frequency == "D":
        target = dates[-1] - timedelta(days=5)
        prev_v = None
        for i in range(len(dates) - 2, -1, -1):
            if dates[i] <= target:
                if (target - dates[i]).days <= 14:
                    prev_v = vals[i]
                break
        if prev_v is None:
            return None
    else:
        return None
    if abs(prev_v) < 1e-12:
        return None
    return _round_clean((latest_v / prev_v - 1.0) * 100.0, 2)


def _build_global_pulse_metrics(
    global_pulse_snapshot: dict[str, Any],
    global_series_map: dict[str, Any],
    *,
    as_of: date,
) -> dict[str, Any] | None:
    if not global_pulse_snapshot:
        return None

    fc = global_pulse_snapshot.get("financialConditions") or {}
    gt = global_pulse_snapshot.get("globalTrade") or {}
    regime_flags = {
        "financialConditions": fc.get("regimeLabel"),
        "ea20Ciss": fc.get("ea20CissRegime"),
        "usNfci": fc.get("usNfciRegime"),
        "baa10y": fc.get("baa10yRegime"),
        "gscpi": gt.get("gscpiRegime"),
    }

    series_entries: list[dict[str, Any]] = []
    for skey, label, unit, lvl_dec in GLOBAL_PULSE_METRIC_SPECS:
        sdata = global_series_map.get(skey)
        if sdata is None:
            continue
        st = compute_series_stats(sdata, as_of=as_of)
        latest_val = st.get("latestValue")
        chg_1w = st.get("chg1w")
        wow_pct: float | None = None
        if (
            latest_val is not None
            and chg_1w is not None
            and st.get("scaleKind") not in {"zero_centered", "gdp_pp"}
        ):
            prev_1w = float(latest_val) - float(chg_1w)
            if abs(prev_1w) > 1e-9:
                wow_pct = _round_clean((float(latest_val) / prev_1w - 1.0) * 100.0, 2)

        series_entries.append(
            {
                "seriesKey": skey,
                "label": label,
                "date": st.get("latestDate"),
                "period": st.get("latestPeriod"),
                "unit": unit,
                "level": _round_clean(latest_val, lvl_dec),
                "wowChg": _round_clean(chg_1w, lvl_dec),
                "wowPct": wow_pct,
                "momChg": _round_clean(st.get("chg1m"), lvl_dec),
                "momPct": _round_clean(st.get("pctChg1m"), 2),
                "qoq3m3mPct": _round_clean(st.get("mom3m3m"), 2),
                "yoyPct": _round_clean(st.get("pctChgYoy"), 2),
                "ytdPct": _round_clean(st.get("pctChgYtd"), 2),
                "percentile2000": _round_clean(st.get("percentile2000"), 1),
                "flags": {
                    "regime": st.get("regimeLabel"),
                    "isStale": bool(st.get("isStale", False)),
                },
            }
        )

    return {
        "asOfDate": global_pulse_snapshot.get("asOfDate", as_of.isoformat()),
        "regimeFlags": regime_flags,
        "series": series_entries,
    }


def build_weekly_metrics(
    *,
    week_id: str,
    edition_type: str,
    as_of_date: date,
    generated_at: str,
    window_days: int,
    stats: dict[str, Any],
    release_metrics: list[dict[str, Any]],
    forecast_moves: list[dict[str, Any]],
    global_pulse_metrics: dict[str, Any] | None = None,
    gar_pulse_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build canonical, rounded `metrics.json` payload in exact weekly reporting units."""
    window_start = (as_of_date - timedelta(days=max(window_days, 1))).isoformat()

    forecasts_out: list[dict[str, Any]] = []
    for fm in forecast_moves:
        rev45 = fm.get("revision45dSaarPp")
        if rev45 is None:
            rev_dir = "unavailable"
        elif rev45 > 0.02:
            rev_dir = "upgraded"
        elif rev45 < -0.02:
            rev_dir = "downgraded"
        else:
            rev_dir = "unchanged"

        forecasts_out.append(
            {
                "countryIso": fm["countryIso"],
                "countryName": fm["countryName"],
                "targetPeriod": fm["targetPeriod"],
                "targetKind": fm["targetKind"],
                "ensembleGdpYoyPct": _round_clean(fm.get("ensembleGdpYoy"), 2),
                "ensembleGdpSaarPct": _round_clean(fm.get("ensembleGdpSaar"), 2),
                "dfmNowcastSaarPct": _round_clean(fm.get("dfmNowcastSaar"), 2),
                "revision45dSaarPp": _round_clean(rev45, 2),
                "revision45dYoyPp": _round_clean(fm.get("revision45dYoyPp"), 2),
                "revision30dSaarPp": _round_clean(fm.get("revision30dSaarPp"), 2),
                "topDriverVariable": fm.get("topDriverVariable"),
                "topDriverLabel": fm.get("topDriverLabel"),
                "topDriverImpactSaarPp": _round_clean(fm.get("topDriverImpactSaarPp"), 2),
                "topDriverPeriod": fm.get("topDriverPeriod"),
                "cpiNext4qYoyPct": _round_clean(fm.get("cpiNext4qYoy"), 2),
                "yield10yNext4qPct": _round_clean(fm.get("yield10yNext4q"), 2),
                "flags": {
                    "revisionDirection": rev_dir,
                    "isBackcast": fm.get("targetKind") == "backcast",
                },
            }
        )

    payload: dict[str, Any] = {
        "schemaVersion": "1.0.0",
        "edition": {
            "weekId": week_id,
            "editionType": edition_type,
            "asOfDate": as_of_date.isoformat(),
            "generatedAt": generated_at,
            "windowDays": int(window_days),
            "windowStartDate": window_start,
            "windowEndDate": as_of_date.isoformat(),
        },
        "stats": {k: int(v) for k, v in stats.items()},
        "releases": release_metrics,
        "forecasts": forecasts_out,
    }
    if global_pulse_metrics is not None:
        payload["globalPulse"] = global_pulse_metrics
    if gar_pulse_snapshot:
        tail_shift = gar_pulse_snapshot.get("largest4wTailShift")
        payload["garPulse"] = {
            "asOfDate": gar_pulse_snapshot.get("asOfDate"),
            "g10MedianFci": _round_clean(gar_pulse_snapshot.get("g10MedianFci"), 2),
            "emMedianFci": _round_clean(gar_pulse_snapshot.get("emMedianFci"), 2),
            "medianGar5_4qPct": _round_clean(gar_pulse_snapshot.get("medianGar5_4q"), 2),
            "stressedCount": int(gar_pulse_snapshot.get("stressedCount", 0)),
            "largest4wTailShift": (
                {
                    "countryIso": tail_shift.get("countryIso"),
                    "chg4wGar5Pp": _round_clean(tail_shift.get("chg4wGar5Pp"), 2),
                }
                if isinstance(tail_shift, dict)
                else None
            ),
        }
    return payload


def is_late_week_edition(as_of: date | None = None, *, edition: str = "auto") -> bool:
    """Return True when generating the Thursday late-week update (`<YYYY-Www>-Thu`)."""
    ed = edition.strip().lower()
    if ed in {"thu", "thursday", "late"}:
        return True
    if ed in {"mon", "monday", "weekly"}:
        return False
    if ed != "auto":
        raise ValueError(f"Unsupported edition '{edition}'. Expected 'auto', 'mon', or 'thu'.")
    d = as_of or date.today()
    # ISO weekday: 1=Mon..3=Wed -> Monday edition; 4=Thu..6=Sat -> Thursday late-week update; 7=Sun -> weekly
    return d.isoweekday() in {4, 5, 6}


def default_week_id(as_of: date | None = None, *, edition: str = "auto") -> str:
    d = as_of or date.today()
    iso = d.isocalendar()
    base = f"{iso.year}-W{iso.week:02d}"
    return f"{base}-Thu" if is_late_week_edition(d, edition=edition) else base


def _classify_direction(
    delta: float | None,
    higher_is_expansionary: bool | None,
) -> str:
    if delta is None or abs(delta) < 1e-6 or higher_is_expansionary is None:
        return "neutral"
    is_pos = delta > 0
    return "improving" if (is_pos == higher_is_expansionary) else "declining"


def generate_weekly_report(
    settings: Settings | None = None,
    *,
    days: int | None = None,
    edition: str = "auto",
    week_id: str | None = None,
    as_of: date | None = None,
    preserve_existing_news: bool = True,
    metrics_path: Path | None = None,
) -> dict[str, Any]:
    """Build and persist `reports/weekly/<YYYY-Www[-Thu]>.json` and canonical `metrics.json`."""
    cfg = settings or get_settings()
    today_dt = as_of or date.today()
    wid = week_id or default_week_id(today_dt, edition=edition)
    is_thu = wid.lower().endswith("-thu") or (
        week_id is None and is_late_week_edition(today_dt, edition=edition)
    )
    req_days = days if days is not None else (4 if is_thu else 7)
    fallback_days = max(req_days * 2, 7) if req_days <= 4 else max(req_days * 2, 14)
    cutoff_dt = today_dt - timedelta(days=max(req_days, 1))
    # Fallback wider window for release highlights if quiet weekend/holiday stretch
    wide_cutoff_dt = today_dt - timedelta(days=fallback_days)

    reports_dir = cfg.repo_root / "reports" / "weekly"
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / f"{wid}.json"

    existing_news: list[dict[str, Any]] = []
    if preserve_existing_news and out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(prev.get("newsScan"), list):
                existing_news = prev["newsScan"]
        except Exception:
            existing_news = []

    with connect_warehouse(cfg, read_only=True) as conn:
        countries = {
            r[0]: {"iso3": r[0], "name": r[1], "tier": r[2], "isG10": bool(r[3])}
            for r in conn.execute(
                "SELECT country_iso, name, tier, is_g10 FROM dim_countries"
            ).fetchall()
        }
        indicators = {
            r[0]: {
                "name": r[1],
                "shortName": r[2],
                "category": r[3],
                "higherIsExpansionary": r[4],
            }
            for r in conn.execute(
                "SELECT indicator_code, name, short_name, category, higher_is_expansionary FROM dim_indicators"
            ).fetchall()
        }
        selected = conn.execute(
            """
            SELECT
                r.canonical_id, r.country_iso, r.indicator_code, r.category,
                r.frequency, r.transform, r.units, r.expected_release_lag_days
            FROM v_selected_series s
            JOIN series_registry r ON s.series_uid = r.series_uid
            WHERE s.obs_count > 0
            ORDER BY r.country_iso, r.indicator_code
            """
        ).fetchall()

        obs_rows = conn.execute(
            """
            SELECT canonical_id, obs_date, period_label, value_canonical, vintage_date
            FROM v_gold_observations
            ORDER BY canonical_id, obs_date ASC
            """
        ).fetchall()

        fcst_rows = conn.execute(
            """
            SELECT canonical_id, model_id, target_date, target_period_label, horizon_steps,
                   horizon_bucket, point_forecast, drivers_json
            FROM forecasts
            WHERE is_backtest = FALSE
            QUALIFY origin_date = MAX(origin_date) OVER (PARTITION BY split_part(canonical_id, '.', 1))
            """
        ).fetchall()

        global_series_map = load_global_series_map(conn)
        global_pulse_snapshot = build_global_backdrop_snapshot(
            conn, series_map=global_series_map, as_of=today_dt
        )
        gar_pulse_snapshot = extract_gar_pulse_summary(conn)

    # Group observations by canonical_id
    obs_by_cid: dict[str, tuple[list[date], list[str], list[float], list[date | None]]] = {}
    for cid, odt, plbl, val, vdt in obs_rows:
        b = obs_by_cid.get(cid)
        if b is None:
            b = ([], [], [], [])
            obs_by_cid[cid] = b
        b[0].append(odt)
        b[1].append(plbl)
        b[2].append(float(val))
        b[3].append(vdt)

    # 1. Identify releases inside window
    strict_releases: list[dict[str, Any]] = []
    wide_releases: list[dict[str, Any]] = []

    for cid, c_iso, ind_code, cat, freq, tfm, units, lag_days in selected:
        # Exclude daily market ticks from macro release highlights (keep monthly/quarterly/policy prints)
        if freq == "D" and ind_code not in {"POLICY_RATE", "YIELD_10Y"}:
            continue
        tup = obs_by_cid.get(cid)
        if not tup:
            continue
        dates, labels, vals, vints = tup
        arr = np.array(vals, dtype=float)
        summary = summarize_series(cid, dates, labels, arr, frequency=freq, transform=tfm, units=units)
        if summary is None or summary.latest_display_value is None:
            continue

        last_odt = dates[-1]
        last_vdt = vints[-1]
        if freq == "D":
            rel_d = last_odt
        elif (
            last_vdt is not None
            and last_vdt.year >= 2000
            and last_vdt <= last_odt + timedelta(days=max(int(lag_days or 0) * 3, 120))
        ):
            rel_d = last_vdt
        else:
            rel_d = min(last_odt + timedelta(days=int(lag_days or 0)), today_dt)

        if rel_d < wide_cutoff_dt:
            continue

        ind_meta = indicators.get(ind_code, {})
        c_meta = countries.get(c_iso, {"name": c_iso, "isG10": False})
        act = float(summary.latest_display_value)
        prior = float(summary.prior_display_value) if summary.prior_display_value is not None else None
        delta = round(act - prior, 3) if prior is not None else None
        direction = _classify_direction(delta, ind_meta.get("higherIsExpansionary"))

        is_rate_or_level = units in {"PCT", "BPS"} or tfm in {
            "LEVEL",
            "DIFF_BPS",
            "YOY_DIFF_PP",
            "MOM_DIFF",
        }
        delta_bps = (
            _round_clean((act - prior) * 100.0, 1)
            if prior is not None and summary.display_unit_label == "%"
            else None
        )
        wow_pct = _compute_wow_pct(dates, vals, freq, is_rate_or_level)
        mom_pct = (
            _round_clean(summary.seq_value, 2)
            if not is_rate_or_level and freq == "M" and summary.seq_value is not None
            else None
        )
        qoq_saar_pct = (
            _round_clean(summary.seq_value, 2)
            if not is_rate_or_level
            and freq == "Q"
            and tfm == "QOQ_SAAR"
            and summary.seq_value is not None
            else None
        )
        if summary.display_unit_label == "% YoY":
            yoy_pct = _round_clean(act, 2)
        elif not is_rate_or_level and summary.yoy_value is not None:
            yoy_pct = _round_clean(summary.yoy_value, 2)
        else:
            yoy_pct = None

        item = {
            "canonicalId": cid,
            "countryIso": c_iso,
            "countryName": c_meta["name"],
            "indicatorCode": ind_code,
            "indicatorName": ind_meta.get("name", ind_code),
            "category": cat,
            "categoryLabel": THEME_LABELS.get(cat, cat),
            "period": summary.latest_period_label,
            "releaseDate": rel_d.isoformat(),
            "actualValue": round(act, 3),
            "priorValue": round(prior, 3) if prior is not None else None,
            "delta": delta,
            "displayUnit": summary.display_unit_label,
            "direction": direction,
            "zscore5y": round(float(summary.zscore_5y), 2) if summary.zscore_5y is not None else None,
            "_metric": {
                "canonicalId": cid,
                "countryIso": c_iso,
                "countryName": c_meta["name"],
                "indicatorCode": ind_code,
                "indicatorName": ind_meta.get("name", ind_code),
                "category": cat,
                "period": summary.latest_period_label,
                "obsDate": summary.latest_obs_date.isoformat(),
                "releaseDate": rel_d.isoformat(),
                "displayUnit": summary.display_unit_label,
                "level": _round_clean(summary.latest_level, 2),
                "actual": _round_clean(act, 2),
                "prior": _round_clean(prior, 2) if prior is not None else None,
                "delta": _round_clean(act - prior, 2) if prior is not None else None,
                "deltaBps": delta_bps,
                "wowPct": wow_pct,
                "momPct": mom_pct,
                "qoqSaarPct": qoq_saar_pct,
                "yoyPct": yoy_pct,
                "zscore5y": _round_clean(summary.zscore_5y, 2),
                "percentile10y": _round_clean(summary.percentile_10y, 1),
                "flags": {
                    "direction": direction,
                    "isHighlight": False,
                    "isG10": bool(c_meta.get("isG10", False)),
                },
            },
            "_rankScore": (
                PRIORITY_INDICATORS.get(ind_code, 30)
                + (20 if c_meta.get("isG10") else 0)
                + min(abs(float(summary.zscore_5y or 0.0)) * 8.0, 25.0)
                + (5 if direction != "neutral" else 0)
            ),
        }
        wide_releases.append(item)
        if rel_d >= cutoff_dt:
            strict_releases.append(item)

    chosen_releases = strict_releases if len(strict_releases) >= 12 else wide_releases
    effective_days = req_days if len(strict_releases) >= 12 else fallback_days

    improving_count = sum(1 for r in chosen_releases if r["direction"] == "improving")
    declining_count = sum(1 for r in chosen_releases if r["direction"] == "declining")
    neutral_count = len(chosen_releases) - improving_count - declining_count
    economies_with_data = len({r["countryIso"] for r in chosen_releases})

    chosen_releases.sort(key=lambda r: (r["releaseDate"], r["_rankScore"]), reverse=True)
    release_highlights = [
        {k: v for k, v in r.items() if not k.startswith("_")}
        for r in chosen_releases[:45]
    ]
    release_metrics: list[dict[str, Any]] = []
    for idx, r in enumerate(chosen_releases[:45]):
        m = dict(r["_metric"])
        m["flags"] = {**m["flags"], "isHighlight": idx < 45}
        release_metrics.append(m)

    # 2. Extract G10/Core forecast moves anchored on the FIRST unpublished GDP quarter per economy
    from econwatch.forecasting.panel import date_to_quarter_end

    last_gdp_q_by_iso: dict[str, date] = {}
    for cid_o, (dts_o, _, _, _) in obs_by_cid.items():
        if cid_o.endswith(".GDP_REAL") and dts_o:
            iso_o = cid_o.split(".", 1)[0]
            last_gdp_q_by_iso[iso_o] = date_to_quarter_end(dts_o[-1])

    # Map (iso, ind, mid) -> list of (target_date, target_period, h, bucket, pt, drv) sorted by target_date
    fcst_by_key: dict[tuple[str, str, str], list[tuple[date, str, int, str, float, dict[str, Any] | None]]] = {}
    fcst_by_h: dict[tuple[str, str, str, int], tuple[str, float, dict[str, Any] | None]] = {}
    for cid, mid, tdt, tper, h, bkt, pt, djson in fcst_rows:
        iso, ind = cid.split(".", 1) if "." in cid else (cid, "")
        if ind in {"GDP_REAL", "GDP_REAL_QOQ_SAAR"}:
            last_g = last_gdp_q_by_iso.get(iso)
            if last_g is not None and tdt <= last_g:
                continue
        drv = json.loads(djson) if isinstance(djson, str) and djson else (djson if isinstance(djson, dict) else None)
        fcst_by_key.setdefault((iso, ind, mid), []).append((tdt, tper, int(h), str(bkt or ""), float(pt), drv))
        fcst_by_h[(iso, ind, mid, int(h))] = (tper, float(pt), drv)

    for rows_k in fcst_by_key.values():
        rows_k.sort(key=lambda x: x[0])

    forecast_moves: list[dict[str, Any]] = []
    g10_up = 0
    g10_down = 0
    extra_isos = sorted({k[0] for k in fcst_by_key if k[0] not in FORECAST_ORDER})
    for iso in [*FORECAST_ORDER, *extra_isos]:
        ens_yoy_list = fcst_by_key.get((iso, "GDP_REAL", "ENSEMBLE_STACKED"), [])
        ens_saar_list = fcst_by_key.get((iso, "GDP_REAL_QOQ_SAAR", "ENSEMBLE_STACKED"), [])
        if not ens_yoy_list and not ens_saar_list:
            continue

        # Anchor on the earliest unpublished GDP quarter (h=-1 backcast in Jan/Feb, else h=0 nowcast)
        anchor_row = ens_saar_list[0] if ens_saar_list else ens_yoy_list[0]
        anchor_tdt, target_per, _, anchor_bkt, _, _ = anchor_row
        target_kind = "backcast" if anchor_bkt == "BACKCAST" else "nowcast"

        ens_yoy = next((r for r in ens_yoy_list if r[0] == anchor_tdt), None)
        ens_saar = next((r for r in ens_saar_list if r[0] == anchor_tdt), None)
        dfm_saar = next(
            (r for r in fcst_by_key.get((iso, "GDP_REAL_QOQ_SAAR", "DFM_NOWCAST"), []) if r[0] == anchor_tdt),
            None,
        )
        dfm_yoy = next(
            (r for r in fcst_by_key.get((iso, "GDP_REAL", "DFM_NOWCAST"), []) if r[0] == anchor_tdt),
            None,
        )
        cpi_4q = fcst_by_h.get((iso, "CPI_HEADLINE", "ENSEMBLE_STACKED", 4))
        y10_4q = fcst_by_h.get((iso, "YIELD_10Y", "ENSEMBLE_STACKED", 4))

        drv_src = (dfm_saar[5] if dfm_saar else None) or (dfm_yoy[5] if dfm_yoy else None) or {}
        w_attr = drv_src.get("window_attribution") if isinstance(drv_src, dict) else None
        b45 = w_attr.get("45d") if isinstance(w_attr, dict) else None
        b30 = w_attr.get("30d") if isinstance(w_attr, dict) else None

        rev45_saar = float(b45["totalRevisionSaarPp"]) if isinstance(b45, dict) and b45.get("totalRevisionSaarPp") is not None else None
        rev45_yoy = float(b45["totalRevisionYoyPp"]) if isinstance(b45, dict) and b45.get("totalRevisionYoyPp") is not None else None
        rev30_saar = float(b30["totalRevisionSaarPp"]) if isinstance(b30, dict) and b30.get("totalRevisionSaarPp") is not None else None

        if rev45_saar is not None:
            if rev45_saar > 0.02:
                g10_up += 1
            elif rev45_saar < -0.02:
                g10_down += 1

        top_drv = (
            b45["drivers"][0]
            if isinstance(b45, dict) and isinstance(b45.get("drivers"), list) and b45["drivers"]
            else None
        )

        forecast_moves.append(
            {
                "countryIso": iso,
                "countryName": countries.get(iso, {}).get("name", iso),
                "targetPeriod": target_per,
                "targetKind": target_kind,
                "ensembleGdpYoy": round(ens_yoy[4], 2) if ens_yoy else None,
                "ensembleGdpSaar": round(ens_saar[4], 2) if ens_saar else None,
                "dfmNowcastSaar": round(dfm_saar[4], 2) if dfm_saar else None,
                "revision45dSaarPp": round(rev45_saar, 2) if rev45_saar is not None else None,
                "revision45dYoyPp": round(rev45_yoy, 2) if rev45_yoy is not None else None,
                "revision30dSaarPp": round(rev30_saar, 2) if rev30_saar is not None else None,
                "topDriverLabel": top_drv.get("label") if top_drv else None,
                "topDriverVariable": top_drv.get("variable") if top_drv else None,
                "topDriverImpactSaarPp": (
                    round(float(top_drv["impactSaarPp"]), 2)
                    if top_drv and top_drv.get("impactSaarPp") is not None
                    else None
                ),
                "topDriverPeriod": top_drv.get("latestPeriod") if top_drv else None,
                "cpiNext4qYoy": round(cpi_4q[1], 2) if cpi_4q else None,
                "yield10yNext4q": round(y10_4q[1], 2) if y10_4q else None,
            }
        )

    # Compose concise executive headline summary
    movers = [m for m in forecast_moves if m["revision45dSaarPp"] is not None]
    movers_up = sorted([m for m in movers if m["revision45dSaarPp"] > 0], key=lambda x: x["revision45dSaarPp"], reverse=True)
    movers_dn = sorted([m for m in movers if m["revision45dSaarPp"] < 0], key=lambda x: x["revision45dSaarPp"])

    parts = [
        f"Captured {len(chosen_releases)} macro prints across {economies_with_data} economies over the last {effective_days} days ({improving_count} improving vs. {declining_count} declining)."
    ]
    if movers_up:
        u = movers_up[0]
        drv_txt = f" led by {u['topDriverLabel']}" if u.get("topDriverLabel") else ""
        parts.append(
            f"Largest 45D {u['targetPeriod']} upgrade: {u['countryIso']} ({u['revision45dSaarPp']:+.2f}pp SAAR{drv_txt})."
        )
    if movers_dn:
        d = movers_dn[0]
        drv_txt = f" weighed down by {d['topDriverLabel']}" if d.get("topDriverLabel") else ""
        parts.append(
            f"Largest 45D {d['targetPeriod']} downgrade: {d['countryIso']} ({d['revision45dSaarPp']:+.2f}pp SAAR{drv_txt})."
        )

    generated_at = datetime.now(UTC).isoformat()
    stats_payload = {
        "releasesCaptured": len(chosen_releases),
        "improvingCount": improving_count,
        "decliningCount": declining_count,
        "neutralCount": neutral_count,
        "economiesWithData": economies_with_data,
        "g10UpgradedCount": g10_up,
        "g10DowngradedCount": g10_down,
    }
    report = {
        "weekId": wid,
        "generatedAt": generated_at,
        "asOfDate": today_dt.isoformat(),
        "windowDays": effective_days,
        "headlineSummary": " ".join(parts),
        "stats": stats_payload,
        "releaseHighlights": release_highlights,
        "forecastMoves": forecast_moves,
        "newsScan": existing_news,
    }
    if global_pulse_snapshot:
        report["globalPulse"] = global_pulse_snapshot
    if gar_pulse_snapshot:
        report["garPulse"] = gar_pulse_snapshot

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Export canonical rounded metrics.json for deterministic summary verification
    global_pulse_metrics = _build_global_pulse_metrics(
        global_pulse_snapshot, global_series_map, as_of=today_dt
    )
    metrics_payload = build_weekly_metrics(
        week_id=wid,
        edition_type="thu" if is_thu else "mon",
        as_of_date=today_dt,
        generated_at=generated_at,
        window_days=effective_days,
        stats=stats_payload,
        release_metrics=release_metrics,
        forecast_moves=forecast_moves,
        global_pulse_metrics=global_pulse_metrics,
        gar_pulse_snapshot=gar_pulse_snapshot,
    )
    metrics_json_text = (
        json.dumps(metrics_payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    if metrics_path is not None:
        metrics_out_path = Path(metrics_path)
        metrics_out_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_out_path.write_text(metrics_json_text, encoding="utf-8")
    else:
        metrics_dir = reports_dir / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        metrics_out_path = metrics_dir / f"{wid}.json"
        metrics_out_path.write_text(metrics_json_text, encoding="utf-8")
        (metrics_dir / "metrics.json").write_text(metrics_json_text, encoding="utf-8")

    return {
        "path": str(out_path),
        "metrics_path": str(metrics_out_path),
        "report": report,
        "metrics": metrics_payload,
    }
