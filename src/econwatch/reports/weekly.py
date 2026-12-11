"""Generate version-controlled weekly global macro & forecast tracking reports."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from econwatch.config import Settings, get_settings
from econwatch.db.connection import connect_warehouse
from econwatch.gar.compiler import extract_gar_pulse_summary
from econwatch.global_pulse.analytics import build_global_backdrop_snapshot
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
) -> dict[str, Any]:
    """Build and persist `reports/weekly/<YYYY-Www[-Thu]>.json` from DuckDB warehouse data."""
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

        global_pulse_snapshot = build_global_backdrop_snapshot(conn, as_of=today_dt)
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

    report = {
        "weekId": wid,
        "generatedAt": datetime.now(UTC).isoformat(),
        "asOfDate": today_dt.isoformat(),
        "windowDays": effective_days,
        "headlineSummary": " ".join(parts),
        "stats": {
            "releasesCaptured": len(chosen_releases),
            "improvingCount": improving_count,
            "decliningCount": declining_count,
            "neutralCount": neutral_count,
            "economiesWithData": economies_with_data,
            "g10UpgradedCount": g10_up,
            "g10DowngradedCount": g10_down,
        },
        "releaseHighlights": release_highlights,
        "forecastMoves": forecast_moves,
        "newsScan": existing_news,
    }
    if global_pulse_snapshot:
        report["globalPulse"] = global_pulse_snapshot
    if gar_pulse_snapshot:
        report["garPulse"] = gar_pulse_snapshot

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"path": str(out_path), "report": report}
