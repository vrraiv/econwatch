"""Compile `overview/global_trade.json` and `markets/global_markets.json` static shards."""

from __future__ import annotations

import json
import time
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import duckdb

from econwatch.global_pulse.analytics import (
    CPB_REGION_META,
    SeriesData,
    build_global_backdrop_snapshot,
    compact_history,
    compute_monthly_3m3m_series,
    compute_monthly_yoy_series,
    compute_series_stats,
    extract_trade_pulse_scalars,
    load_global_series_map,
    load_ingest_statuses,
)
from econwatch.global_pulse.config import load_global_series_specs

MAX_SHARD_BYTES = 24 * 1024 * 1024


def _write_json(path: Path, payload: Any) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    encoded = text.encode("utf-8")
    if len(encoded) > MAX_SHARD_BYTES:
        raise RuntimeError(f"Shard {path.name} exceeds 24 MiB limit.")
    tmp.write_text(text, encoding="utf-8")
    for attempt in range(5):
        try:
            tmp.replace(path)
            break
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.1 * (attempt + 1))
    return len(encoded)


def _align_shared_axis(
    series_dict: dict[str, tuple[list[str], list[float]]],
    *,
    anchor_dates: list[str] | None = None,
) -> tuple[list[str], dict[str, list[float | None]]]:
    """Align named series onto a shared sorted date array with nulls where missing."""
    if anchor_dates is not None:
        axis = list(anchor_dates)
    else:
        all_dts: set[str] = set()
        for dts, _ in series_dict.values():
            all_dts.update(dts)
        axis = sorted(all_dts)

    aligned: dict[str, list[float | None]] = {}
    for name, (dts, vals) in series_dict.items():
        by_d = dict(zip(dts, vals))
        aligned[name] = [by_d.get(d) for d in axis]
    return axis, aligned


def _region_key_suffix(code: str) -> str:
    return "EA" if code == "EA20" else code


def compile_global_trade_shard(
    conn: duckdb.DuckDBPyConnection,
    target_dir: Path,
    *,
    built_at: str | None = None,
    as_of: date | None = None,
    series_map: dict[str, SeriesData] | None = None,
) -> tuple[dict[str, Any], int]:
    """Compile `overview/global_trade.json` for `Monitor -> Matrix` sibling card."""
    ts = built_at or datetime.now(UTC).isoformat()
    today = as_of or date.today()
    smap = series_map if series_map is not None else load_global_series_map(conn)
    statuses = [
        st
        for st in load_ingest_statuses(conn)
        if st["connectorId"] in {"CPB_WTM", "NYFED_GSCPI", "FRED_GLOBAL_MONTHLY", "YFINANCE_GLOBAL"}
    ]
    backdrop = build_global_backdrop_snapshot(conn, series_map=smap, as_of=today)

    # World Trade vs IP vs Prices chart (monthly from 2000-01)
    world_keys = {
        "worldTradeVol": "CPB_VOL_WORLD_TRADE",
        "worldTradePrices": "CPB_PX_WORLD_TRADE",
        "worldIp": "CPB_IP_WORLD",
        "advIp": "CPB_IP_ADV",
        "emIp": "CPB_IP_EM",
    }
    world_raw: dict[str, tuple[list[str], list[float]]] = {}
    world_yoy: dict[str, tuple[list[str], list[float | None]]] = {}
    world_3m3m: dict[str, tuple[list[str], list[float | None]]] = {}

    for field_name, sk in world_keys.items():
        sd = smap.get(sk)
        if not sd:
            continue
        dts_s, vals_s = compact_history(sd.dates, sd.values, frequency="M", min_date=date(2000, 1, 1), decimals=2)
        world_raw[field_name] = (dts_s, vals_s)
        yoy_all = compute_monthly_yoy_series(sd.dates, sd.values)
        m3_all = compute_monthly_3m3m_series(sd.values)
        # Filter to >= 2000-01-01
        d_filt = [d.isoformat() for d in sd.dates if d >= date(2000, 1, 1)]
        y_filt = [y for d, y in zip(sd.dates, yoy_all) if d >= date(2000, 1, 1)]
        m_filt = [m for d, m in zip(sd.dates, m3_all) if d >= date(2000, 1, 1)]
        world_yoy[field_name] = (d_filt, y_filt)
        world_3m3m[field_name] = (d_filt, m_filt)

    axis_w, aligned_level = _align_shared_axis(world_raw)
    periods_w = [d[:7] for d in axis_w]
    aligned_yoy: dict[str, list[float | None]] = {}
    aligned_3m3m: dict[str, list[float | None]] = {}
    for k, (d_f, y_f) in world_yoy.items():
        by_d = dict(zip(d_f, y_f))
        aligned_yoy[k] = [by_d.get(d) for d in axis_w]
    for k, (d_f, m_f) in world_3m3m.items():
        by_d = dict(zip(d_f, m_f))
        aligned_3m3m[k] = [by_d.get(d) for d in axis_w]

    # Supply chain & freight charts
    sc_monthly_raw: dict[str, tuple[list[str], list[float]]] = {}
    for label, sk in (("gscpi", "NYFED_GSCPI"), ("kilian", "KILIAN_IGREA")):
        sd = smap.get(sk)
        if sd:
            sc_monthly_raw[label] = compact_history(sd.dates, sd.values, frequency="M", min_date=date(1998, 1, 1), decimals=3)
    sc_dates, sc_aligned = _align_shared_axis(sc_monthly_raw)

    bdry_sd = smap.get("BDRY_FREIGHT_ETF")
    bdry_dates, bdry_vals = (
        compact_history(bdry_sd.dates, bdry_sd.values, frequency="D", daily_years=3, min_date=date(2018, 1, 1), decimals=2)
        if bdry_sd
        else ([], [])
    )

    # 13-region CPB breakdown table + 10Y monthly inline detail chart per region
    regions_payload: list[dict[str, Any]] = []
    for code, grp, label, short_lbl in CPB_REGION_META:
        suf = _region_key_suffix(code)
        imp_vol = smap.get(f"CPB_VOL_IMP_{suf}")
        exp_vol = smap.get(f"CPB_VOL_EXP_{suf}")
        imp_px = smap.get(f"CPB_PX_IMP_{suf}")
        exp_px = smap.get(f"CPB_PX_EXP_{suf}")
        if not imp_vol or not exp_vol:
            continue

        # Build combined regional trade volume index (WLD uses official tgz_w1; sub-regions use avg(exp, imp))
        if code == "WLD" and "CPB_VOL_WORLD_TRADE" in smap:
            tot_sd = smap["CPB_VOL_WORLD_TRADE"]
            tot_stats = compute_series_stats(tot_sd, as_of=today)
            latest_period = tot_stats["latestPeriod"]
            vol_3m3m = tot_stats["mom3m3m"]
            vol_yoy = tot_stats["pctChgYoy"]
        else:
            common_dts = sorted(set(imp_vol.dates) & set(exp_vol.dates))
            imp_map = dict(zip(imp_vol.dates, imp_vol.values))
            exp_map = dict(zip(exp_vol.dates, exp_vol.values))
            avg_vals = [(imp_map[d] + exp_map[d]) / 2.0 for d in common_dts]
            pseudo_sd = SeriesData(
                spec=imp_vol.spec,
                dates=common_dts,
                periods=[f"{d.year:04d}-{d.month:02d}" for d in common_dts],
                values=avg_vals,
            )
            tot_stats = compute_series_stats(pseudo_sd, as_of=today)
            latest_period = tot_stats["latestPeriod"]
            vol_3m3m = tot_stats["mom3m3m"]
            vol_yoy = tot_stats["pctChgYoy"]

        exp_stats = compute_series_stats(exp_vol, as_of=today)
        imp_stats = compute_series_stats(imp_vol, as_of=today)

        # Trade Price YoY & Terms of Trade (100 * Export Price / Import Price)
        px_yoy: float | None = None
        tot_yoy: float | None = None
        tot_idx: float | None = None
        tot_by_dt: dict[date, float] = {}
        if imp_px and exp_px:
            ip_map = dict(zip(imp_px.dates, imp_px.values))
            ep_map = dict(zip(exp_px.dates, exp_px.values))
            p_dts = sorted(set(imp_px.dates) & set(exp_px.dates))
            tot_vals: list[float] = []
            avg_px_vals: list[float] = []
            valid_p_dts: list[date] = []
            for d in p_dts:
                iv, ev = ip_map[d], ep_map[d]
                if iv > 1e-6 and ev > 1e-6:
                    tval = round(100.0 * ev / iv, 2)
                    tot_by_dt[d] = tval
                    tot_vals.append(tval)
                    avg_px_vals.append((iv + ev) / 2.0)
                    valid_p_dts.append(d)
            if valid_p_dts:
                tot_idx = tot_vals[-1]
                tot_sd_px = SeriesData(
                    spec=exp_px.spec,
                    dates=valid_p_dts,
                    periods=[f"{d.year:04d}-{d.month:02d}" for d in valid_p_dts],
                    values=tot_vals,
                )
                tot_yoy = compute_series_stats(tot_sd_px, as_of=today)["pctChgYoy"]
                if code == "WLD" and "CPB_PX_WORLD_TRADE" in smap:
                    px_yoy = compute_series_stats(smap["CPB_PX_WORLD_TRADE"], as_of=today)["pctChgYoy"]
                else:
                    avg_px_sd = SeriesData(
                        spec=exp_px.spec,
                        dates=valid_p_dts,
                        periods=[f"{d.year:04d}-{d.month:02d}" for d in valid_p_dts],
                        values=avg_px_vals,
                    )
                    px_yoy = compute_series_stats(avg_px_sd, as_of=today)["pctChgYoy"]

        # Inline 10-year monthly detail chart per region
        cutoff_10y = date(today.year - 10, 1, 1)
        exp_yoy_arr = compute_monthly_yoy_series(exp_vol.dates, exp_vol.values)
        imp_yoy_arr = compute_monthly_yoy_series(imp_vol.dates, imp_vol.values)
        exp_yoy_map = dict(zip(exp_vol.dates, exp_yoy_arr))
        imp_yoy_map = dict(zip(imp_vol.dates, imp_yoy_arr))
        hist_dts = [d for d in sorted(set(exp_vol.dates) | set(imp_vol.dates)) if d >= cutoff_10y]

        regions_payload.append(
            {
                "code": code,
                "group": grp,
                "label": label,
                "shortLabel": short_lbl,
                "latestPeriod": latest_period,
                "tradeVol3m3m": vol_3m3m,
                "tradeVolYoy": vol_yoy,
                "exportsYoy": exp_stats["pctChgYoy"],
                "importsYoy": imp_stats["pctChgYoy"],
                "exports3m3m": exp_stats["mom3m3m"],
                "imports3m3m": imp_stats["mom3m3m"],
                "tradePriceYoy": px_yoy,
                "totIndex": tot_idx,
                "totYoy": tot_yoy,
                "history": {
                    "dates": [d.isoformat() for d in hist_dts],
                    "exportsYoy": [exp_yoy_map.get(d) for d in hist_dts],
                    "importsYoy": [imp_yoy_map.get(d) for d in hist_dts],
                    "totIndex": [tot_by_dt.get(d) for d in hist_dts],
                },
            }
        )

    kilian_st = compute_series_stats(smap["KILIAN_IGREA"], as_of=today) if "KILIAN_IGREA" in smap else None
    gscpi_st = compute_series_stats(smap["NYFED_GSCPI"], as_of=today) if "NYFED_GSCPI" in smap else None
    bdry_st = compute_series_stats(smap["BDRY_FREIGHT_ETF"], as_of=today) if "BDRY_FREIGHT_ETF" in smap else None
    cpb_status = next((s for s in statuses if s["connectorId"] == "CPB_WTM"), None)

    gt_snap = backdrop.get("globalTrade", {})
    payload = {
        "builtAt": ts,
        "asOfDate": today.isoformat(),
        "cpbPeriod": gt_snap.get("cpbPeriod"),
        "cpbVintage": cpb_status["sourceVintage"] if cpb_status else None,
        "tradePulse": extract_trade_pulse_scalars(backdrop),
        "headlineKpis": {
            "worldTrade3m3m": gt_snap.get("worldTrade3m3m"),
            "worldTradeYoy": gt_snap.get("worldTradeYoy"),
            "worldTradePricesYoy": gt_snap.get("worldTradePricesYoy"),
            "worldIpYoy": gt_snap.get("worldIpYoy"),
            "gscpi": gscpi_st["latestValue"] if gscpi_st else None,
            "gscpiPeriod": gscpi_st["latestPeriod"] if gscpi_st else None,
            "gscpiRegime": gscpi_st["regimeLabel"] if gscpi_st else None,
            "kilian": kilian_st["latestValue"] if kilian_st else None,
            "kilianPeriod": kilian_st["latestPeriod"] if kilian_st else None,
            "bdry": bdry_st["latestValue"] if bdry_st else None,
            "bdryChg1mPct": bdry_st["pctChg1m"] if bdry_st else None,
            "bdryDate": bdry_st["latestDate"] if bdry_st else None,
        },
        "worldChart": {
            "dates": axis_w,
            "periods": periods_w,
            "level": aligned_level,
            "yoy": aligned_yoy,
            "mom3m3m": aligned_3m3m,
        },
        "supplyChainChart": {
            "monthlyDates": sc_dates,
            "gscpi": sc_aligned.get("gscpi", []),
            "kilian": sc_aligned.get("kilian", []),
            "bdryDates": bdry_dates,
            "bdryValues": bdry_vals,
        },
        "regions": regions_payload,
        "sourceStatuses": statuses,
    }

    n_bytes = _write_json(target_dir / "overview" / "global_trade.json", payload)
    return payload, n_bytes


def compile_global_markets_shard(
    conn: duckdb.DuckDBPyConnection,
    target_dir: Path,
    *,
    built_at: str | None = None,
    as_of: date | None = None,
    series_map: dict[str, SeriesData] | None = None,
) -> tuple[dict[str, Any], int]:
    """Compile `markets/global_markets.json` for `Markets -> Global` (Financial Conditions + Commodities)."""
    ts = built_at or datetime.now(UTC).isoformat()
    today = as_of or date.today()
    specs = load_global_series_specs()
    smap = series_map if series_map is not None else load_global_series_map(conn, specs=specs)
    statuses = [
        st
        for st in load_ingest_statuses(conn)
        if st["connectorId"] != "CPB_WTM" and st["connectorId"] != "NYFED_GSCPI"
    ]
    backdrop = build_global_backdrop_snapshot(conn, series_map=smap, as_of=today)

    # ------------------------------------------------------------------
    # PART A: FINANCIAL CONDITIONS & STRESS
    # ------------------------------------------------------------------
    def _stat_or_none(k: str) -> dict[str, Any] | None:
        sd = smap.get(k)
        return compute_series_stats(sd, as_of=today) if sd else None

    fc_kpis = {
        "ofrFsi": _stat_or_none("OFR_FSI"),
        "ea20Ciss": _stat_or_none("ECB_CISS_EA20"),
        "usNfci": _stat_or_none("US_NFCI"),
        "fedFciG3y": _stat_or_none("FED_FCIG_3YR"),
        "fedFciG1y": _stat_or_none("FED_FCIG_1YR"),
        "baa10y": _stat_or_none("US_BAA10Y"),
    }

    # OFR FSI stacked contribution chart (3Y daily + weekly prior)
    ofr_keys = {
        "headline": "OFR_FSI",
        "Credit": "OFR_FSI_CREDIT",
        "Equity Val.": "OFR_FSI_EQUITY",
        "Safe Assets": "OFR_FSI_SAFE_ASSETS",
        "Funding": "OFR_FSI_FUNDING",
        "Volatility": "OFR_FSI_VOLATILITY",
        "United States": "OFR_FSI_US",
        "Other AE": "OFR_FSI_OAE",
        "Emerging Mkts": "OFR_FSI_EM",
    }
    ofr_compacted: dict[str, tuple[list[str], list[float]]] = {}
    for lbl, sk in ofr_keys.items():
        sd = smap.get(sk)
        if sd:
            ofr_compacted[lbl] = compact_history(sd.dates, sd.values, frequency="D", daily_years=3, min_date=date(2000, 1, 1), decimals=3)
    ofr_dates, ofr_aligned = _align_shared_axis(ofr_compacted)

    # Fed FCI-G 7-channel monthly growth impulse chart
    fcig_keys = {
        "headline3y": "FED_FCIG_3YR",
        "headline1y": "FED_FCIG_1YR",
        "Fed Funds": "FED_FCIG_3YR_FFR",
        "10Y Treasury": "FED_FCIG_3YR_UST10",
        "Mortgage Rate": "FED_FCIG_3YR_MORT",
        "BBB Corp": "FED_FCIG_3YR_BBB",
        "Equities": "FED_FCIG_3YR_EQ",
        "House Prices": "FED_FCIG_3YR_HOUSE",
        "US Dollar": "FED_FCIG_3YR_USD",
    }
    fcig_compacted: dict[str, tuple[list[str], list[float]]] = {}
    for lbl, sk in fcig_keys.items():
        sd = smap.get(sk)
        if sd:
            fcig_compacted[lbl] = compact_history(sd.dates, sd.values, frequency="M", min_date=date(1995, 1, 1), decimals=3)
    fcig_dates, fcig_aligned = _align_shared_axis(fcig_compacted)

    # Cross-Country Daily CISS chart (8 major economies, compacted 3Y daily + weekly prior)
    ciss_chart_keys = {
        "EA20": "ECB_CISS_EA20",
        "USA": "ECB_CISS_USA",
        "CHN": "ECB_CISS_CHN",
        "GBR": "ECB_CISS_GBR",
        "DEU": "ECB_CISS_DEU",
        "FRA": "ECB_CISS_FRA",
        "ITA": "ECB_CISS_ITA",
        "ESP": "ECB_CISS_ESP",
    }
    ciss_compacted: dict[str, tuple[list[str], list[float]]] = {}
    for lbl, sk in ciss_chart_keys.items():
        sd = smap.get(sk)
        if sd:
            ciss_compacted[lbl] = compact_history(sd.dates, sd.values, frequency="D", daily_years=3, min_date=date(2000, 1, 1), decimals=3)
    ciss_dates, ciss_aligned = _align_shared_axis(ciss_compacted)

    # Financial Conditions Matrix Rows + compacted focus history for row click inspection
    matrix_order_groups: list[tuple[str, list[str]]] = [
        (
            "GLOBAL_US_CONDITIONS",
            [
                "OFR_FSI",
                "US_NFCI",
                "US_ANFCI",
                "US_NFCI_CREDIT",
                "US_NFCI_LEVERAGE",
                "US_NFCI_RISK",
                "US_STLFSI4",
                "FED_FCIG_3YR",
                "FED_FCIG_1YR",
            ],
        ),
        (
            "CREDIT_VOL",
            [
                "US_BAA10Y",
                "US_VIX",
                "US_IG_OAS",
                "US_HY_OAS",
                "EA_HY_OAS",
                "EM_CORP_OAS",
            ],
        ),
        (
            "ECB_CISS",
            [s.series_key for s in specs if s.subgroup == "ECB_CISS"],
        ),
        (
            "ECB_SOVCISS",
            [s.series_key for s in specs if s.subgroup == "ECB_SOVCISS"],
        ),
    ]

    fc_matrix_rows: list[dict[str, Any]] = []
    fc_focus_histories: dict[str, dict[str, Any]] = {}
    for grp_id, keys in matrix_order_groups:
        for sk in keys:
            sd = smap.get(sk)
            if not sd:
                continue
            st = compute_series_stats(sd, as_of=today)
            st["matrixGroup"] = grp_id
            fc_matrix_rows.append(st)
            # Compact focus history (trailing 2Y daily + monthly prior keeps full shard < 300 KB gzipped)
            dec = 3 if sd.spec.scale_kind == "bounded_01" else 2
            dts_c, vals_c = compact_history(
                sd.dates,
                sd.values,
                frequency=sd.spec.frequency,
                daily_years=2,
                prior_bucket="month",
                min_date=date(2000, 1, 1),
                decimals=dec,
            )
            fc_focus_histories[sk] = {"dates": dts_c, "values": vals_c}

    # ------------------------------------------------------------------
    # PART B: COMMODITY PRICES (WB Pink Sheet Composites + Sector Scoreboard)
    # ------------------------------------------------------------------
    wb_specs = [s for s in specs if s.subgroup == "WB_INDICES"]
    wb_raw: dict[str, tuple[list[str], list[float]]] = {}
    wb_yoy_raw: dict[str, tuple[list[str], list[float | None]]] = {}
    wb_meta: list[dict[str, Any]] = []

    for sp in wb_specs:
        sd = smap.get(sp.series_key)
        if not sd:
            continue
        wb_raw[sp.series_key] = compact_history(sd.dates, sd.values, frequency="M", min_date=date(2000, 1, 1), decimals=2)
        yoy_all = compute_monthly_yoy_series(sd.dates, sd.values)
        d_f = [d.isoformat() for d in sd.dates if d >= date(2000, 1, 1)]
        y_f = [y for d, y in zip(sd.dates, yoy_all) if d >= date(2000, 1, 1)]
        wb_yoy_raw[sp.series_key] = (d_f, y_f)
        wb_meta.append(compute_series_stats(sd, as_of=today))

    wb_dates, wb_aligned_idx = _align_shared_axis(wb_raw)
    wb_aligned_yoy: dict[str, list[float | None]] = {}
    for sk, (d_f, y_f) in wb_yoy_raw.items():
        by_d = dict(zip(d_f, y_f))
        wb_aligned_yoy[sk] = [by_d.get(d) for d in wb_dates]

    # Sector-grouped commodity benchmarks
    sector_order = ["ENERGY", "INDUSTRIAL_METALS", "PRECIOUS_METALS", "AGRI_FERTILIZERS"]
    scoreboard: list[dict[str, Any]] = []
    for sec in sector_order:
        for sp in [s for s in specs if s.domain == "COMMODITIES" and s.subgroup == sec]:
            sd = smap.get(sp.series_key)
            if not sd:
                continue
            st = compute_series_stats(sd, as_of=today)
            dts_c, vals_c = compact_history(
                sd.dates,
                sd.values,
                frequency=sd.spec.frequency,
                daily_years=3,
                min_date=date(2000, 1, 1),
                decimals=2,
            )
            st["sector"] = sec
            st["dates"] = dts_c
            st["values"] = vals_c
            scoreboard.append(st)

    comm_kpis = {
        "wbTotal": _stat_or_none("WB_IDX_TOTAL"),
        "wbEnergy": _stat_or_none("WB_IDX_ENERGY"),
        "wbMetals": _stat_or_none("WB_IDX_METALS"),
        "wbFood": _stat_or_none("WB_IDX_FOOD"),
        "brent": _stat_or_none("COMM_BRENT_ICE"),
        "copper": _stat_or_none("COMM_COPPER_COMEX"),
        "gold": _stat_or_none("COMM_GOLD_COMEX"),
    }

    payload = {
        "builtAt": ts,
        "asOfDate": today.isoformat(),
        "percentileBaseline": "2000-01-01",
        "backdrop": backdrop,
        "financialConditions": {
            "headlineRegime": backdrop.get("financialConditions", {}).get("regimeLabel"),
            "kpis": fc_kpis,
            "ofrChart": {
                "dates": ofr_dates,
                "headline": ofr_aligned.get("headline", []),
                "factors": {
                    k: ofr_aligned.get(k, [])
                    for k in ("Credit", "Equity Val.", "Safe Assets", "Funding", "Volatility")
                },
                "regions": {
                    k: ofr_aligned.get(k, [])
                    for k in ("United States", "Other AE", "Emerging Mkts")
                },
            },
            "fcigChart": {
                "dates": fcig_dates,
                "headline3y": fcig_aligned.get("headline3y", []),
                "headline1y": fcig_aligned.get("headline1y", []),
                "channels": {
                    k: fcig_aligned.get(k, [])
                    for k in (
                        "Fed Funds",
                        "10Y Treasury",
                        "Mortgage Rate",
                        "BBB Corp",
                        "Equities",
                        "House Prices",
                        "US Dollar",
                    )
                },
            },
            "cissChart": {
                "dates": ciss_dates,
                "series": ciss_aligned,
            },
            "matrixRows": fc_matrix_rows,
            "focusHistories": fc_focus_histories,
        },
        "commodities": {
            "kpis": comm_kpis,
            "wbIndices": {
                "dates": wb_dates,
                "meta": wb_meta,
                "level": wb_aligned_idx,
                "yoy": wb_aligned_yoy,
            },
            "scoreboard": scoreboard,
        },
        "sourceStatuses": statuses,
    }

    n_bytes = _write_json(target_dir / "markets" / "global_markets.json", payload)
    return payload, n_bytes
