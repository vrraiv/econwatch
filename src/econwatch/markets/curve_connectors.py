"""Official G10 sovereign zero-coupon, TIPS/real, and benchmark yield curve connectors."""

from __future__ import annotations

import csv
import io
import time
import zipfile
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import httpx
import openpyxl

from econwatch.config import Settings
from econwatch.connectors.base import parse_clean_float
from econwatch.markets.nss import NSSParams

_HEADERS = {"User-Agent": "Mozilla/5.0 (EconWatch/0.1; Research)"}


@dataclass(slots=True)
class YieldCurvePoint:
    country_iso: str
    curve_type: str  # 'NOMINAL_ZERO' | 'REAL_ZERO' | 'BENCHMARK_PAR'
    obs_date: date
    tenor_years: float
    yield_pct: float
    source_method: str  # 'OFFICIAL_ZERO_COUPON' | 'OFFICIAL_BENCHMARK' | 'NSS_FITTED'
    provider: str


@dataclass(slots=True)
class OfficialSvenssonRow:
    country_iso: str
    curve_type: str
    obs_date: date
    provider: str
    params: NSSParams


@dataclass
class CurveFetchResult:
    country_iso: str
    provider: str
    points: list[YieldCurvePoint] = field(default_factory=list)
    official_params: list[OfficialSvenssonRow] = field(default_factory=list)
    http_requests: int = 0
    error: str | None = None


def _parse_iso_or_slash_date(raw: str) -> date | None:
    s = raw.strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d %b %Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


# =============================================================================
# 1. UNITED STATES — FRB Gurkaynak-Sack-Wright (Nominal & TIPS Real Zero-Coupon + Svensson)
# =============================================================================
def fetch_us_frb_gsw(start_date: date) -> CurveFetchResult:
    """Fetch official FRB GSW Nominal (feds200628.csv) and TIPS Real (feds200805.csv) curves."""
    res = CurveFetchResult(country_iso="USA", provider="FRB_GSW")
    configs = [
        (
            "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv",
            "NOMINAL_ZERO",
            {
                1.0: "SVENY01",
                2.0: "SVENY02",
                3.0: "SVENY03",
                5.0: "SVENY05",
                7.0: "SVENY07",
                10.0: "SVENY10",
                15.0: "SVENY15",
                20.0: "SVENY20",
                30.0: "SVENY30",
            },
        ),
        (
            "https://www.federalreserve.gov/data/yield-curve-tables/feds200805.csv",
            "REAL_ZERO",
            {
                2.0: "TIPSY02",
                3.0: "TIPSY03",
                5.0: "TIPSY05",
                7.0: "TIPSY07",
                10.0: "TIPSY10",
                15.0: "TIPSY15",
                20.0: "TIPSY20",
            },
        ),
    ]

    with httpx.Client(timeout=45.0, follow_redirects=True, headers=_HEADERS) as client:
        for url, curve_type, col_map in configs:
            try:
                resp = client.get(url)
                res.http_requests += 1
                resp.raise_for_status()
                lines = resp.text.splitlines()
                hdr_idx = next(
                    (i for i, ln in enumerate(lines) if ln.startswith("Date,")),
                    None,
                )
                if hdr_idx is None:
                    continue

                reader = csv.DictReader(lines[hdr_idx:])
                for row in reader:
                    obs_dt = _parse_iso_or_slash_date(row.get("Date", ""))
                    if obs_dt is None or obs_dt < start_date:
                        continue

                    for tenor, col in col_map.items():
                        val = parse_clean_float(row.get(col))
                        if val is not None:
                            res.points.append(
                                YieldCurvePoint(
                                    country_iso="USA",
                                    curve_type=curve_type,
                                    obs_date=obs_dt,
                                    tenor_years=tenor,
                                    yield_pct=round(val, 5),
                                    source_method="OFFICIAL_ZERO_COUPON",
                                    provider="FRB_GSW",
                                )
                            )

                    b0 = parse_clean_float(row.get("BETA0"))
                    b1 = parse_clean_float(row.get("BETA1"))
                    b2 = parse_clean_float(row.get("BETA2"))
                    b3 = parse_clean_float(row.get("BETA3"))
                    t1 = parse_clean_float(row.get("TAU1"))
                    t2 = parse_clean_float(row.get("TAU2"))
                    if None not in (b0, b1, b2, b3, t1, t2):
                        res.official_params.append(
                            OfficialSvenssonRow(
                                country_iso="USA",
                                curve_type=curve_type,
                                obs_date=obs_dt,
                                provider="FRB_GSW",
                                params=NSSParams(
                                    beta0=b0,
                                    beta1=b1,
                                    beta2=b2,
                                    beta3=b3,
                                    tau1=t1,
                                    tau2=t2,
                                    fit_rmse_bps=0.0,
                                    param_source="OFFICIAL_CENTRAL_BANK",
                                ),
                            )
                        )
            except Exception as exc:
                res.error = str(exc)

    return res


# =============================================================================
# 2. EURO AREA — ECB Official Zero-Coupon Curves (AAA `G_N_A`, All Govts `G_N_C`) & €STR Short Rate
# =============================================================================
_ESTR_LAUNCH_DATE = date(2019, 10, 1)
_EONIA_TO_ESTR_SPREAD_PCT = 0.085  # Official ECB fixed 8.5 bp EONIA - €STR calibration spread


def _ecb_get_with_retry(
    client: httpx.Client,
    url: str,
    *,
    params: dict[str, str],
    max_attempts: int = 4,
) -> tuple[httpx.Response, int]:
    """GET from ECB SDMX Data Portal with polite pacing and exponential backoff on transient 503/429s."""
    reqs = 0
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        if attempt > 0:
            time.sleep(1.5 * (2 ** (attempt - 1)))
        try:
            resp = client.get(url, params=params)
            reqs += 1
            if resp.status_code in {429, 500, 502, 503, 504} and attempt + 1 < max_attempts:
                continue
            resp.raise_for_status()
            return resp, reqs
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= max_attempts:
                raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"ECB request failed: {url}")


def fetch_ecb_estr_short_rate(
    start_date: date,
    *,
    client: httpx.Client | None = None,
) -> tuple[list[YieldCurvePoint], int]:
    """Fetch daily euro overnight rate on a consistent €STR basis (`EONIA - 8.5bp` pre-2019-10, then `€STR`)."""
    eff_start = max(start_date, date(1999, 1, 1))
    by_dt: dict[date, float] = {}
    reqs = 0
    own_client = client is None
    http = client or httpx.Client(timeout=45.0, follow_redirects=True, headers=_HEADERS)
    try:
        if eff_start < _ESTR_LAUNCH_DATE:
            time.sleep(0.5)
            r_eon, n_req = _ecb_get_with_retry(
                http,
                "https://data-api.ecb.europa.eu/service/data/EON/D.EONIA_TO.RATE",
                params={
                    "startPeriod": eff_start.isoformat(),
                    "endPeriod": "2019-09-30",
                    "format": "csvdata",
                },
            )
            reqs += n_req
            for row in csv.DictReader(io.StringIO(r_eon.text)):
                odt = _parse_iso_or_slash_date(row.get("TIME_PERIOD", ""))
                val = parse_clean_float(row.get("OBS_VALUE"))
                if odt is not None and val is not None and eff_start <= odt < _ESTR_LAUNCH_DATE:
                    by_dt[odt] = round(val - _EONIA_TO_ESTR_SPREAD_PCT, 5)

        time.sleep(0.5)
        r_est, n_req2 = _ecb_get_with_retry(
            http,
            "https://data-api.ecb.europa.eu/service/data/EST/B.EU000A2X2A25.WT",
            params={
                "startPeriod": max(eff_start, _ESTR_LAUNCH_DATE).isoformat(),
                "format": "csvdata",
            },
        )
        reqs += n_req2
        for row in csv.DictReader(io.StringIO(r_est.text)):
            odt = _parse_iso_or_slash_date(row.get("TIME_PERIOD", ""))
            val = parse_clean_float(row.get("OBS_VALUE"))
            if odt is not None and val is not None and odt >= max(eff_start, _ESTR_LAUNCH_DATE):
                by_dt[odt] = round(val, 5)
    finally:
        if own_client:
            http.close()

    pts = [
        YieldCurvePoint(
            country_iso="EA20",
            curve_type="SHORT_RATE_ESTR",
            obs_date=odt,
            tenor_years=round(1.0 / 365.0, 6),
            yield_pct=rate,
            source_method="OFFICIAL_OVERNIGHT",
            provider="ECB_ESTR",
        )
        for odt, rate in sorted(by_dt.items())
    ]
    return pts, reqs


def _fetch_ecb_yc_variant(
    start_date: date,
    *,
    country_iso: str,
    instrument_code: str,
    include_estr_short_rate: bool = False,
) -> CurveFetchResult:
    """Fetch official ECB Euro Area Zero-Coupon spot curve (`G_N_A` AAA or `G_N_C` All Govts) & Svensson weights."""
    res = CurveFetchResult(country_iso=country_iso, provider="ECB_YC")
    tenor_tokens = {
        "SR_3M": 0.25,
        "SR_6M": 0.5,
        "SR_1Y": 1.0,
        "SR_2Y": 2.0,
        "SR_3Y": 3.0,
        "SR_5Y": 5.0,
        "SR_7Y": 7.0,
        "SR_10Y": 10.0,
        "SR_15Y": 15.0,
        "SR_20Y": 20.0,
        "SR_30Y": 30.0,
    }
    param_tokens = ("BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2")
    all_keys = "+".join([*tenor_tokens.keys(), *param_tokens])
    url = f"https://data-api.ecb.europa.eu/service/data/YC/B.U2.EUR.4F.{instrument_code}.SV_C_YM.{all_keys}"

    with httpx.Client(timeout=45.0, follow_redirects=True, headers=_HEADERS) as client:
        try:
            time.sleep(0.5)
            resp, n_reqs = _ecb_get_with_retry(
                client,
                url,
                params={"startPeriod": max(start_date, date(2004, 9, 1)).isoformat(), "format": "csvdata"},
            )
            res.http_requests += n_reqs

            params_by_dt: dict[date, dict[str, float]] = {}
            reader = csv.DictReader(io.StringIO(resp.text))
            for row in reader:
                dt_str = row.get("TIME_PERIOD", "")
                obs_dt = _parse_iso_or_slash_date(dt_str)
                val = parse_clean_float(row.get("OBS_VALUE"))
                token = row.get("DATA_TYPE_FM", "")
                if obs_dt is None or val is None or obs_dt < start_date:
                    continue

                if token in tenor_tokens:
                    res.points.append(
                        YieldCurvePoint(
                            country_iso=country_iso,
                            curve_type="NOMINAL_ZERO",
                            obs_date=obs_dt,
                            tenor_years=tenor_tokens[token],
                            yield_pct=round(val, 5),
                            source_method="OFFICIAL_ZERO_COUPON",
                            provider="ECB_YC",
                        )
                    )
                elif token in param_tokens:
                    params_by_dt.setdefault(obs_dt, {})[token] = val

            for obs_dt, p in sorted(params_by_dt.items()):
                if all(k in p for k in param_tokens):
                    res.official_params.append(
                        OfficialSvenssonRow(
                            country_iso=country_iso,
                            curve_type="NOMINAL_ZERO",
                            obs_date=obs_dt,
                            provider="ECB_YC",
                            params=NSSParams(
                                beta0=p["BETA0"],
                                beta1=p["BETA1"],
                                beta2=p["BETA2"],
                                beta3=p["BETA3"],
                                tau1=p["TAU1"],
                                tau2=p["TAU2"],
                                fit_rmse_bps=0.0,
                                param_source="OFFICIAL_CENTRAL_BANK",
                            ),
                        )
                    )

            if include_estr_short_rate:
                estr_pts, estr_reqs = fetch_ecb_estr_short_rate(start_date, client=client)
                res.points.extend(estr_pts)
                res.http_requests += estr_reqs
        except Exception as exc:
            res.error = str(exc)

    return res


def fetch_ecb_yc(start_date: date) -> CurveFetchResult:
    """Fetch official ECB Euro Area AAA Zero-Coupon spot curve (`G_N_A`) + spliced €STR short rate."""
    return _fetch_ecb_yc_variant(
        start_date,
        country_iso="EA20",
        instrument_code="G_N_A",
        include_estr_short_rate=True,
    )


def fetch_ecb_yc_all(start_date: date) -> CurveFetchResult:
    """Fetch official ECB All-Euro-Area-Sovereigns Zero-Coupon spot curve (`G_N_C`) & Svensson weights."""
    return _fetch_ecb_yc_variant(
        start_date,
        country_iso="EA20_ALL",
        instrument_code="G_N_C",
        include_estr_short_rate=False,
    )


# =============================================================================
# 3. GERMANY — Deutsche Bundesbank Official Bund Zero-Coupon & Svensson Weights (BBSIS)
# =============================================================================
def fetch_bundesbank_bbsis(start_date: date) -> CurveFetchResult:
    """Fetch official Bundesbank daily German Bund zero-coupon curve (1Y-30Y) & Svensson weights."""
    res = CurveFetchResult(country_iso="DEU", provider="BUNDESBANK_BBSIS")
    tenor_map = {
        "R01XX": 1.0,
        "R02XX": 2.0,
        "R03XX": 3.0,
        "R05XX": 5.0,
        "R07XX": 7.0,
        "R10XX": 10.0,
        "R15XX": 15.0,
        "R20XX": 20.0,
        "R30XX": 30.0,
    }
    yields_key = "+".join(tenor_map.keys())
    url_yields = (
        f"https://api.statistiken.bundesbank.de/rest/data/BBSIS/"
        f"D.I.ZST.ZI.EUR.S1311.B.A604.{yields_key}.R.A.A._Z._Z.A"
    )
    url_params = (
        "https://api.statistiken.bundesbank.de/rest/data/BBSIS/"
        "D.I.ZST.B0+B1+B2+B3+T1+T2.EUR.S1311.B.A604._Z.R.A.A._Z._Z.A"
    )

    with httpx.Client(timeout=45.0, follow_redirects=True, headers=_HEADERS) as client:
        try:
            ry = client.get(
                url_yields,
                params={"startPeriod": start_date.isoformat(), "format": "sdmx_csv"},
            )
            res.http_requests += 1
            ry.raise_for_status()
            for row in csv.DictReader(io.StringIO(ry.text.lstrip("\ufeff")), delimiter=";"):
                obs_dt = _parse_iso_or_slash_date(row.get("TIME_PERIOD", ""))
                val = parse_clean_float(row.get("OBS_VALUE"))
                mat = (row.get("BBK_SEIS_MATURITY") or "").strip()
                if obs_dt is None or val is None or mat not in tenor_map:
                    continue
                res.points.append(
                    YieldCurvePoint(
                        country_iso="DEU",
                        curve_type="NOMINAL_ZERO",
                        obs_date=obs_dt,
                        tenor_years=tenor_map[mat],
                        yield_pct=round(val, 5),
                        source_method="OFFICIAL_ZERO_COUPON",
                        provider="BUNDESBANK_BBSIS",
                    )
                )

            rp = client.get(
                url_params,
                params={"startPeriod": start_date.isoformat(), "format": "sdmx_csv"},
            )
            res.http_requests += 1
            rp.raise_for_status()
            params_by_dt: dict[date, dict[str, float]] = {}
            for row in csv.DictReader(io.StringIO(rp.text.lstrip("\ufeff")), delimiter=";"):
                obs_dt = _parse_iso_or_slash_date(row.get("TIME_PERIOD", ""))
                val = parse_clean_float(row.get("OBS_VALUE"))
                token = (row.get("BBK_SEIS_VALUATION") or "").strip()
                if obs_dt is None or val is None or token not in {"B0", "B1", "B2", "B3", "T1", "T2"}:
                    continue
                params_by_dt.setdefault(obs_dt, {})[token] = val

            for obs_dt, p in sorted(params_by_dt.items()):
                if all(k in p for k in ("B0", "B1", "B2", "B3", "T1", "T2")):
                    res.official_params.append(
                        OfficialSvenssonRow(
                            country_iso="DEU",
                            curve_type="NOMINAL_ZERO",
                            obs_date=obs_dt,
                            provider="BUNDESBANK_BBSIS",
                            params=NSSParams(
                                beta0=p["B0"],
                                beta1=p["B1"],
                                beta2=p["B2"],
                                beta3=p["B3"],
                                tau1=p["T1"],
                                tau2=p["T2"],
                                fit_rmse_bps=0.0,
                                param_source="OFFICIAL_CENTRAL_BANK",
                            ),
                        )
                    )
        except Exception as exc:
            res.error = str(exc)

    return res


# =============================================================================
# 4. UNITED KINGDOM — Bank of England Official GLC Nominal & Real Zero-Coupon Curves
# =============================================================================
def _parse_boe_spot_workbook(
    xlsx_bytes: bytes,
    *,
    curve_type: str,
    start_date: date,
    target_tenors: set[float],
) -> list[YieldCurvePoint]:
    out: list[YieldCurvePoint] = []
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes), read_only=True, data_only=True)
    try:
        # Match both 1979-2015 ('3. nominal spot, short end' / '4. nominal spot curve')
        # and 2016-present ('3. spot, short end' / '4. spot curve') sheet names.
        candidate_sheets = [
            s
            for s in wb.sheetnames
            if "spot" in s.lower() and (s.strip().startswith("3.") or s.strip().startswith("4."))
        ]
        for sheet_name in candidate_sheets:
            is_short_sheet = sheet_name.strip().startswith("3.")
            if is_short_sheet and 0.25 not in target_tenors:
                continue
            ws = wb[sheet_name]
            col_tenors: dict[int, float] = {}
            for row in ws.iter_rows(values_only=True):
                if not row:
                    continue
                first = row[0]
                if isinstance(first, str) and first.strip().lower().startswith("years"):
                    for col_i, cell in enumerate(row[1:], start=1):
                        t = parse_clean_float(cell)
                        if t is not None:
                            rounded_t = round(t, 2)
                            # Short-end sheet only contributes <0.5Y (e.g. 0.25Y) so 0.5Y+ comes from sheet 4
                            if is_short_sheet and rounded_t >= 0.5:
                                continue
                            if rounded_t in target_tenors:
                                col_tenors[col_i] = rounded_t
                    continue

                if not col_tenors:
                    continue

                obs_dt: date | None = None
                if isinstance(first, datetime):
                    obs_dt = first.date()
                elif isinstance(first, date):
                    obs_dt = first
                elif isinstance(first, str):
                    obs_dt = _parse_iso_or_slash_date(first)

                if obs_dt is None or obs_dt < start_date:
                    continue

                for col_i, tenor in col_tenors.items():
                    if col_i < len(row):
                        val = parse_clean_float(row[col_i])
                        if val is not None:
                            out.append(
                                YieldCurvePoint(
                                    country_iso="GBR",
                                    curve_type=curve_type,
                                    obs_date=obs_dt,
                                    tenor_years=tenor,
                                    yield_pct=round(val, 5),
                                    source_method="OFFICIAL_ZERO_COUPON",
                                    provider="BOE_GLC",
                                )
                            )
    finally:
        wb.close()
    return out


def fetch_boe_glc(settings: Settings, start_date: date) -> CurveFetchResult:
    """Fetch official Bank of England GLC Nominal & Real Zero-Coupon Gilt curves (0.25Y-30Y)."""
    import polars as pl

    res = CurveFetchResult(country_iso="GBR", provider="BOE_GLC")
    cache_dir = settings.bronze_dir / "provider=BOE_GLC"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Dense official BoE VRP zero-coupon maturities <=10Y preserve all 5 principal components for ACM_5F
    nom_tenors = {
        0.25,
        0.5,
        1.0,
        1.5,
        2.0,
        2.5,
        3.0,
        3.5,
        4.0,
        4.5,
        5.0,
        6.0,
        7.0,
        8.0,
        9.0,
        10.0,
        15.0,
        20.0,
        30.0,
    }
    real_tenors = {3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0}
    dedup: dict[tuple[str, date, float], YieldCurvePoint] = {}

    with httpx.Client(timeout=60.0, follow_redirects=True, headers=_HEADERS) as client:
        # 1. Historical ZIPs (cached locally in data/bronze/provider=BOE_GLC with parsed Parquet cache)
        hist_sources = [
            ("glcnominalddata.zip", "NOMINAL_ZERO", nom_tenors),
            ("glcrealddata.zip", "REAL_ZERO", real_tenors),
        ]
        for fname, ctype, tenors in hist_sources:
            local_zip = cache_dir / fname
            parsed_cache = cache_dir / f"{fname}.parsed_v2.parquet"
            try:
                need_download = (
                    not local_zip.exists()
                    or (datetime.now().timestamp() - local_zip.stat().st_mtime) > 86400 * 7
                )
                if need_download:
                    r = client.get(
                        f"https://www.bankofengland.co.uk/-/media/boe/files/statistics/yield-curves/{fname}"
                    )
                    res.http_requests += 1
                    r.raise_for_status()
                    local_zip.write_bytes(r.content)

                if (
                    not need_download
                    and parsed_cache.exists()
                    and parsed_cache.stat().st_mtime >= local_zip.stat().st_mtime
                ):
                    cached_df = pl.read_parquet(parsed_cache).filter(pl.col("obs_date") >= start_date)
                    for odt, t_yr, y_pct in cached_df.select(["obs_date", "tenor_years", "yield_pct"]).iter_rows():
                        dedup[(ctype, odt, float(t_yr))] = YieldCurvePoint(
                            country_iso="GBR",
                            curve_type=ctype,
                            obs_date=odt,
                            tenor_years=float(t_yr),
                            yield_pct=float(y_pct),
                            source_method="OFFICIAL_ZERO_COUPON",
                            provider="BOE_GLC",
                        )
                else:
                    parsed_all: list[YieldCurvePoint] = []
                    with zipfile.ZipFile(local_zip, "r") as zf:
                        xlsx_files = sorted(n for n in zf.namelist() if n.lower().endswith(".xlsx"))
                        for xlsx_name in xlsx_files:
                            # Skip pre-1990 legacy sheets unless explicitly requested via start_date < 1990
                            if ("1979" in xlsx_name or "1985" in xlsx_name) and start_date >= date(1990, 1, 1):
                                continue
                            parsed_all.extend(
                                _parse_boe_spot_workbook(
                                    zf.read(xlsx_name),
                                    curve_type=ctype,
                                    start_date=min(start_date, date(1990, 1, 1)),
                                    target_tenors=tenors,
                                )
                            )
                    if parsed_all and start_date >= date(1990, 1, 1):
                        pl.DataFrame(
                            {
                                "obs_date": [p.obs_date for p in parsed_all],
                                "tenor_years": [p.tenor_years for p in parsed_all],
                                "yield_pct": [p.yield_pct for p in parsed_all],
                            }
                        ).write_parquet(parsed_cache)
                    for pt in parsed_all:
                        if pt.obs_date >= start_date:
                            dedup[(pt.curve_type, pt.obs_date, pt.tenor_years)] = pt
            except Exception as exc:
                res.error = str(exc)

        # 2. Always fetch tiny 232KB current-month ZIP for freshest live trading days
        try:
            rl = client.get(
                "https://www.bankofengland.co.uk/-/media/boe/files/statistics/yield-curves/latest-yield-curve-data.zip"
            )
            res.http_requests += 1
            rl.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(rl.content), "r") as zf:
                for xlsx_name in zf.namelist():
                    if "GLC Nominal" in xlsx_name:
                        for pt in _parse_boe_spot_workbook(
                            zf.read(xlsx_name),
                            curve_type="NOMINAL_ZERO",
                            start_date=start_date,
                            target_tenors=nom_tenors,
                        ):
                            dedup[(pt.curve_type, pt.obs_date, pt.tenor_years)] = pt
                    elif "GLC Real" in xlsx_name:
                        for pt in _parse_boe_spot_workbook(
                            zf.read(xlsx_name),
                            curve_type="REAL_ZERO",
                            start_date=start_date,
                            target_tenors=real_tenors,
                        ):
                            dedup[(pt.curve_type, pt.obs_date, pt.tenor_years)] = pt
        except Exception as exc:
            res.error = str(exc)

    res.points = list(dedup.values())
    return res


# =============================================================================
# 5. AUSTRALIA — RBA Official Zero-Coupon Curve (F17-1 via DBnomics)
# =============================================================================
def fetch_rba_f17(start_date: date) -> CurveFetchResult:
    """Fetch official Reserve Bank of Australia Zero-Coupon Government Bond Curve (0.25Y-10Y)."""
    res = CurveFetchResult(country_iso="AUS", provider="RBA_F17")
    series_map = {
        "RBA/F17-1/FZCY25D": 0.25,
        "RBA/F17-1/FZCY50D": 0.5,
        "RBA/F17-1/FZCY100D": 1.0,
        "RBA/F17-1/FZCY200D": 2.0,
        "RBA/F17-1/FZCY300D": 3.0,
        "RBA/F17-1/FZCY500D": 5.0,
        "RBA/F17-1/FZCY700D": 7.0,
        "RBA/F17-1/FZCY1000D": 10.0,
    }
    with httpx.Client(timeout=35.0, follow_redirects=True, headers=_HEADERS) as client:
        try:
            resp = client.get(
                "https://api.db.nomics.world/v22/series",
                params={"series_ids": ",".join(series_map.keys()), "observations": "1", "limit": "50"},
            )
            res.http_requests += 1
            resp.raise_for_status()
            for doc in resp.json().get("series", {}).get("docs", []):
                full_id = f"{doc['provider_code']}/{doc['dataset_code']}/{doc['series_code']}"
                tenor = series_map.get(full_id)
                if tenor is None:
                    continue
                for p, v in zip(doc.get("period", []), doc.get("value", [])):
                    obs_dt = _parse_iso_or_slash_date(str(p))
                    val = parse_clean_float(v)
                    if obs_dt is None or val is None or obs_dt < start_date:
                        continue
                    res.points.append(
                        YieldCurvePoint(
                            country_iso="AUS",
                            curve_type="NOMINAL_ZERO",
                            obs_date=obs_dt,
                            tenor_years=tenor,
                            yield_pct=round(val, 5),
                            source_method="OFFICIAL_ZERO_COUPON",
                            provider="RBA_F17",
                        )
                    )
        except Exception as exc:
            res.error = str(exc)
    return res


# =============================================================================
# 6. FRANCE — Banque de France Direct Webstat Constant-Maturity OAT Curve (TEC 1Y-30Y)
# =============================================================================
_BDF_TEC_TENOR_BY_KEY: dict[str, float] = {
    "FM.D.FR.EUR.FR2.BB.FRMOYTEC1.HSTA": 1.0,
    "FM.D.FR.EUR.FR2.BB.FRMOYTEC2.HSTA": 2.0,
    "FM.D.FR.EUR.FR2.BB.FRMOYTEC3.HSTA": 3.0,
    "FM.D.FR.EUR.FR2.BB.FRMOYTEC5.HSTA": 5.0,
    "FM.D.FR.EUR.FR2.BB.FRMOYTEC7.HSTA": 7.0,
    "FM.D.FR.EUR.FR2.BB.FRMOYTEC10.HSTA": 10.0,
    "FM.D.FR.EUR.FR2.BB.FRMOYTEC15.HSTA": 15.0,
    "FM.D.FR.EUR.FR2.BB.FRMOYTEC20.HSTA": 20.0,
    "FM.D.FR.EUR.FR2.BB.FRMOYTEC25.HSTA": 25.0,
    "FM.D.FR.EUR.FR2.BB.FRMOYTEC30.HSTA": 30.0,
}
_BDF_DEFAULT_TEC_BASKET = "5385693"


def _parse_bdf_webstat_csv(csv_text: str, *, start_date: date) -> list[YieldCurvePoint]:
    """Parse Banque de France Webstat column-export CSV (`Series key:,FM.D.FR.EUR.FR2.BB.FRMOYTEC...`)."""
    points: list[YieldCurvePoint] = []
    lines = csv_text.lstrip("\ufeff").splitlines()
    col_tenors: dict[int, float] = {}

    for row in csv.reader(lines):
        if not row:
            continue
        first = row[0].strip()
        if first.lower().startswith("series key"):
            for col_i, raw_key in enumerate(row[1:], start=1):
                tenor = _BDF_TEC_TENOR_BY_KEY.get(raw_key.strip())
                if tenor is not None:
                    col_tenors[col_i] = tenor
            continue

        if not col_tenors:
            continue

        obs_dt = _parse_iso_or_slash_date(first)
        if obs_dt is None or obs_dt < start_date:
            continue

        for col_i, tenor in col_tenors.items():
            if col_i < len(row):
                val = parse_clean_float(row[col_i])
                if val is not None:
                    points.append(
                        YieldCurvePoint(
                            country_iso="FRA",
                            curve_type="BENCHMARK_PAR",
                            obs_date=obs_dt,
                            tenor_years=tenor,
                            yield_pct=round(val, 5),
                            source_method="OFFICIAL_BENCHMARK",
                            provider="BDF_WEBSTAT",
                        )
                    )
    return points


def fetch_france_oat(start_date: date) -> CurveFetchResult:
    """Fetch official Banque de France daily Constant-Maturity OAT yields (TEC 1Y-30Y).

    Uses Banque de France's direct Webstat CSV export (`selection/5385693`, with automatic basket-ID
    discovery via Webstat Explore v2.1 metadata if rotated) so French OAT curves stay zero-lag daily,
    falling back to DBnomics only if Webstat is unreachable.
    """
    res = CurveFetchResult(country_iso="FRA", provider="BDF_WEBSTAT")

    with httpx.Client(timeout=35.0, follow_redirects=True, headers=_HEADERS) as client:
        basket_id = _BDF_DEFAULT_TEC_BASKET
        try:
            resp = client.get(
                f"https://webstat.banque-france.fr/export/csv-columns/en/selection/{basket_id}"
            )
            res.http_requests += 1
            if resp.status_code != 200:
                meta_resp = client.get(
                    "https://webstat.banque-france.fr/api/explore/v2.1/catalog/datasets/"
                    "fm-d-fr-eur-fr2-bb-frmoytec10-hsta"
                )
                res.http_requests += 1
                if meta_resp.status_code == 200:
                    baskets_str = (
                        meta_resp.json()
                        .get("metas", {})
                        .get("custom", {})
                        .get("series_baskets")
                        or ""
                    )
                    discovered = str(baskets_str).split(",")[0].strip()
                    if discovered and discovered != basket_id:
                        resp = client.get(
                            f"https://webstat.banque-france.fr/export/csv-columns/en/selection/{discovered}"
                        )
                        res.http_requests += 1
            resp.raise_for_status()
            res.points = _parse_bdf_webstat_csv(resp.text, start_date=start_date)
            if res.points:
                return res
        except Exception as exc:
            res.error = str(exc)

        # Fallback: DBnomics mirror if Webstat direct export is temporarily unavailable
        res.provider = "BDF_FM"
        dbn_map = {
            f"BDF/FM/{k[3:]}": t for k, t in _BDF_TEC_TENOR_BY_KEY.items() if t != 25.0
        }
        try:
            resp_fb = client.get(
                "https://api.db.nomics.world/v22/series",
                params={"series_ids": ",".join(dbn_map.keys()), "observations": "1", "limit": "50"},
            )
            res.http_requests += 1
            resp_fb.raise_for_status()
            for doc in resp_fb.json().get("series", {}).get("docs", []):
                full_id = f"{doc['provider_code']}/{doc['dataset_code']}/{doc['series_code']}"
                tenor = dbn_map.get(full_id)
                if tenor is None:
                    continue
                for p, v in zip(doc.get("period", []), doc.get("value", [])):
                    obs_dt = _parse_iso_or_slash_date(str(p))
                    val = parse_clean_float(v)
                    if obs_dt is None or val is None or obs_dt < start_date:
                        continue
                    res.points.append(
                        YieldCurvePoint(
                            country_iso="FRA",
                            curve_type="BENCHMARK_PAR",
                            obs_date=obs_dt,
                            tenor_years=tenor,
                            yield_pct=round(val, 5),
                            source_method="OFFICIAL_BENCHMARK",
                            provider="BDF_FM",
                        )
                    )
            if res.points:
                res.error = None
        except Exception as exc:
            res.error = str(exc)
    return res


# =============================================================================
# 7. JAPAN — Ministry of Finance Daily JGB Curve (1Y-40Y)
# =============================================================================
def fetch_japan_mof(start_date: date) -> CurveFetchResult:
    """Fetch official Japan MOF historical + current month JGB yields (1Y-30Y)."""
    res = CurveFetchResult(country_iso="JPN", provider="JAPAN_MOF")
    urls = [
        "https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/historical/jgbcme_all.csv",
        "https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/jgbcme.csv",
    ]
    tenor_cols = {
        "1Y": 1.0,
        "2Y": 2.0,
        "3Y": 3.0,
        "5Y": 5.0,
        "7Y": 7.0,
        "10Y": 10.0,
        "15Y": 15.0,
        "20Y": 20.0,
        "30Y": 30.0,
    }
    dedup: dict[tuple[date, float], YieldCurvePoint] = {}

    with httpx.Client(timeout=35.0, follow_redirects=True, headers=_HEADERS) as client:
        for url in urls:
            try:
                resp = client.get(url)
                res.http_requests += 1
                resp.raise_for_status()
                lines = resp.text.splitlines()
                hdr_idx = next((i for i, ln in enumerate(lines) if ln.startswith("Date,")), None)
                if hdr_idx is None:
                    continue
                for row in csv.DictReader(lines[hdr_idx:]):
                    obs_dt = _parse_iso_or_slash_date(row.get("Date", ""))
                    if obs_dt is None or obs_dt < start_date:
                        continue
                    for col, tenor in tenor_cols.items():
                        val = parse_clean_float(row.get(col))
                        if val is not None:
                            dedup[(obs_dt, tenor)] = YieldCurvePoint(
                                country_iso="JPN",
                                curve_type="BENCHMARK_PAR",
                                obs_date=obs_dt,
                                tenor_years=tenor,
                                yield_pct=round(val, 5),
                                source_method="OFFICIAL_BENCHMARK",
                                provider="JAPAN_MOF",
                            )
            except Exception as exc:
                res.error = str(exc)

    res.points = list(dedup.values())
    return res


# =============================================================================
# 8. CANADA — Bank of Canada Valet Benchmark Yields (3M-30Y) + Optional Zero-Coupon CSV
# =============================================================================
def fetch_canada_boc(settings: Settings, start_date: date) -> CurveFetchResult:
    """Fetch official BoC Valet benchmark curve (3M-30Y) plus optional manual BoC zero-coupon CSV."""
    res = CurveFetchResult(country_iso="CAN", provider="BOC_VALET")
    series_map = {
        "V80691303": 0.25,
        "V80691304": 0.5,
        "V80691305": 1.0,
        "BD.CDN.2YR.DQ.YLD": 2.0,
        "BD.CDN.3YR.DQ.YLD": 3.0,
        "BD.CDN.5YR.DQ.YLD": 5.0,
        "BD.CDN.7YR.DQ.YLD": 7.0,
        "BD.CDN.10YR.DQ.YLD": 10.0,
        "BD.CDN.LONG.DQ.YLD": 30.0,
    }
    joined = ",".join(series_map.keys())
    with httpx.Client(timeout=35.0, follow_redirects=True, headers=_HEADERS) as client:
        try:
            resp = client.get(
                f"https://www.bankofcanada.ca/valet/observations/{joined}/json",
                params={"start_date": start_date.isoformat()},
            )
            res.http_requests += 1
            resp.raise_for_status()
            for obs in resp.json().get("observations", []):
                obs_dt = _parse_iso_or_slash_date(obs.get("d", ""))
                if obs_dt is None or obs_dt < start_date:
                    continue
                for sid, tenor in series_map.items():
                    cell = obs.get(sid)
                    if isinstance(cell, dict):
                        val = parse_clean_float(cell.get("v"))
                        if val is not None:
                            res.points.append(
                                YieldCurvePoint(
                                    country_iso="CAN",
                                    curve_type="BENCHMARK_PAR",
                                    obs_date=obs_dt,
                                    tenor_years=tenor,
                                    yield_pct=round(val, 5),
                                    source_method="OFFICIAL_BENCHMARK",
                                    provider="BOC_VALET",
                                )
                            )
        except Exception as exc:
            res.error = str(exc)

    # Optional: ingest official BoC Zero-Coupon CSV if placed locally in data/bronze/manual/
    manual_csv = settings.bronze_dir / "manual" / "boc_yield_curves.csv"
    if manual_csv.exists():
        zc_cols = {
            "ZC025YR": 0.25,
            "ZC050YR": 0.5,
            "ZC100YR": 1.0,
            "ZC200YR": 2.0,
            "ZC300YR": 3.0,
            "ZC500YR": 5.0,
            "ZC700YR": 7.0,
            "ZC1000YR": 10.0,
            "ZC1500YR": 15.0,
            "ZC2000YR": 20.0,
            "ZC3000YR": 30.0,
        }
        try:
            lines = manual_csv.read_text(encoding="utf-8", errors="ignore").splitlines()
            hdr_i = next((i for i, ln in enumerate(lines) if ln.startswith("Date,")), None)
            if hdr_i is not None:
                for row in csv.DictReader(lines[hdr_i:], skipinitialspace=True):
                    obs_dt = _parse_iso_or_slash_date((row.get("Date") or "").strip())
                    if obs_dt is None or obs_dt < start_date:
                        continue
                    for col, tenor in zc_cols.items():
                        raw_cell = row.get(col)
                        if raw_cell is None or raw_cell.strip().lower() == "na":
                            continue
                        val = parse_clean_float(raw_cell)
                        if val is not None:
                            # BoC zero-coupon CSV expresses yields in decimals (e.g. 0.035 -> 3.5%)
                            pct_val = val * 100.0 if abs(val) < 0.5 else val
                            res.points.append(
                                YieldCurvePoint(
                                    country_iso="CAN",
                                    curve_type="NOMINAL_ZERO",
                                    obs_date=obs_dt,
                                    tenor_years=tenor,
                                    yield_pct=round(pct_val, 5),
                                    source_method="OFFICIAL_ZERO_COUPON",
                                    provider="BOC_ZERO_COUPON",
                                )
                            )
        except Exception:
            pass
    return res


# =============================================================================
# 9. NORWAY — Norges Bank Daily Sovereign T-Bills & Bond Yields (3M-10Y)
# =============================================================================
def fetch_norway_norges(start_date: date) -> CurveFetchResult:
    """Fetch official Norges Bank daily Treasury Bill (3M, 6M, 12M) & Govt Bond (3Y, 5Y, 7Y, 10Y) yields."""
    res = CurveFetchResult(country_iso="NOR", provider="NORGES_BANK")
    tenor_map = {
        "3M": 0.25,
        "6M": 0.5,
        "12M": 1.0,
        "3Y": 3.0,
        "5Y": 5.0,
        "7Y": 7.0,
        "10Y": 10.0,
    }
    with httpx.Client(timeout=35.0, follow_redirects=True, headers=_HEADERS) as client:
        try:
            resp = client.get(
                "https://data.norges-bank.no/api/data/GOVT_GENERIC_RATES/B...",
                params={"startPeriod": start_date.isoformat(), "format": "csv-ts"},
            )
            res.http_requests += 1
            resp.raise_for_status()
            lines = resp.text.splitlines()
            if not lines:
                return res
            reader = csv.reader(lines, delimiter=";")
            headers = next(reader)
            date_cols: list[tuple[int, date]] = []
            for idx, col in enumerate(headers):
                dt = _parse_iso_or_slash_date(col)
                if dt is not None and dt >= start_date:
                    date_cols.append((idx, dt))
            tenor_col_idx = headers.index("TENOR") if "TENOR" in headers else 2
            for row in reader:
                if len(row) <= tenor_col_idx:
                    continue
                t_code = row[tenor_col_idx].strip()
                tenor = tenor_map.get(t_code)
                if tenor is None:
                    continue
                for idx, obs_dt in date_cols:
                    if idx < len(row):
                        val = parse_clean_float(row[idx])
                        if val is not None:
                            res.points.append(
                                YieldCurvePoint(
                                    country_iso="NOR",
                                    curve_type="BENCHMARK_PAR",
                                    obs_date=obs_dt,
                                    tenor_years=tenor,
                                    yield_pct=round(val, 5),
                                    source_method="OFFICIAL_BENCHMARK",
                                    provider="NORGES_BANK",
                                )
                            )
        except Exception as exc:
            res.error = str(exc)
    return res


# =============================================================================
# 10. SWITZERLAND — Swiss National Bank Confederation Spot Rates (rendeiduebd 1Y-30Y)
# =============================================================================
def fetch_swiss_snb(start_date: date) -> CurveFetchResult:
    """Fetch official SNB Swiss Confederation spot yields (1Y-30Y) from `rendeiduebd`."""
    res = CurveFetchResult(country_iso="CHE", provider="SNB")
    tenor_map = {
        "1J": 1.0,
        "2J": 2.0,
        "3J": 3.0,
        "4J": 4.0,
        "5J": 5.0,
        "6J": 6.0,
        "7J": 7.0,
        "8J": 8.0,
        "9J": 9.0,
        "10J": 10.0,
        "10J0": 10.0,
        "15J": 15.0,
        "20J": 20.0,
        "30J": 30.0,
    }
    with httpx.Client(timeout=45.0, follow_redirects=True, headers=_HEADERS) as client:
        try:
            resp = client.get(
                "https://data.snb.ch/api/cube/rendeiduebd/data/csv/en",
                params={"dimSel": "D0(CHF)", "fromDate": start_date.isoformat()},
            )
            res.http_requests += 1
            resp.raise_for_status()
            text = resp.text.lstrip("\ufeff")
            lines = text.splitlines()
            hdr_idx = next((i for i, ln in enumerate(lines) if ln.startswith('"Date";')), None)
            if hdr_idx is None:
                return res
            for row in csv.DictReader(lines[hdr_idx:], delimiter=";"):
                if row.get("D0", "").strip() not in {"", "CHF"}:
                    continue
                obs_dt = _parse_iso_or_slash_date(row.get("Date", ""))
                tenor = tenor_map.get(row.get("D1", "").strip())
                val = parse_clean_float(row.get("Value"))
                if obs_dt is None or tenor is None or val is None or obs_dt < start_date:
                    continue
                res.points.append(
                    YieldCurvePoint(
                        country_iso="CHE",
                        curve_type="NOMINAL_ZERO",
                        obs_date=obs_dt,
                        tenor_years=tenor,
                        yield_pct=round(val, 5),
                        source_method="OFFICIAL_ZERO_COUPON",
                        provider="SNB",
                    )
                )
        except Exception as exc:
            res.error = str(exc)
    return res


# =============================================================================
# 11. SPAIN — Banco de España Official Secondary-Market Letras & Bonos/Obligaciones (TI_1_3 3M-15Y)
# =============================================================================
_BDE_SPANISH_MONTHS: dict[str, int] = {
    "ENE": 1,
    "FEB": 2,
    "MAR": 3,
    "ABR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AGO": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DIC": 12,
}
_BDE_TENOR_BY_SERIES_CODE: dict[str, float] = {
    "D_DTES00B7": 0.25,  # Letras del Tesoro 3M
    "D_DTES00S7": 0.5,   # Letras del Tesoro 6M
    "D_DTES00U7": 1.0,   # Letras del Tesoro 1Y
    "D_G0B1F0ZD": 2.0,   # Bonos del Estado 1-2Y
    "D_G0B1F0ZN": 3.0,   # Bonos del Estado 3Y
    "D_G0B1F0ZO": 5.0,   # Bonos del Estado 5Y
    "D_G0B1F0ZP": 10.0,  # Obligaciones del Estado 10Y
    "D_G0B1F0ZQ": 15.0,  # Obligaciones del Estado 15Y
}


def _parse_spanish_bde_date(raw: str) -> date | None:
    parts = raw.strip().strip('"').split()
    if len(parts) != 3:
        return _parse_iso_or_slash_date(raw)
    try:
        day = int(parts[0])
        month = _BDE_SPANISH_MONTHS.get(parts[1].upper())
        year = int(parts[2])
        if month is None:
            return None
        return date(year, month, day)
    except ValueError:
        return None


def _parse_bde_ti_1_3_csv(csv_text: str, *, start_date: date) -> list[YieldCurvePoint]:
    """Parse Banco de España `ti_1_3.csv` daily secondary-market Letras & Bonos/Obligaciones table."""
    points: list[YieldCurvePoint] = []
    rows = list(csv.reader(io.StringIO(csv_text)))
    if not rows:
        return points

    col_tenors: dict[int, float] = {}
    for idx, code in enumerate(rows[0]):
        tenor = _BDE_TENOR_BY_SERIES_CODE.get(code.strip().strip('"'))
        if tenor is not None:
            col_tenors[idx] = tenor
    if not col_tenors:
        return points

    for row in rows[1:]:
        if not row:
            continue
        obs_dt = _parse_spanish_bde_date(row[0])
        if obs_dt is None or obs_dt < start_date:
            continue
        for col_i, tenor in col_tenors.items():
            if col_i < len(row):
                cell = row[col_i].strip().strip('"')
                if not cell or cell == "_":
                    continue
                val = parse_clean_float(cell)
                if val is not None:
                    points.append(
                        YieldCurvePoint(
                            country_iso="ESP",
                            curve_type="BENCHMARK_PAR",
                            obs_date=obs_dt,
                            tenor_years=tenor,
                            yield_pct=round(val, 5),
                            source_method="OFFICIAL_BENCHMARK",
                            provider="BDE_TI_1_3",
                        )
                    )
    return points


def fetch_spain_bde(start_date: date) -> CurveFetchResult:
    """Fetch official Banco de España daily Letras & Bonos/Obligaciones curve (3M-15Y)."""
    res = CurveFetchResult(country_iso="ESP", provider="BDE_TI_1_3")
    with httpx.Client(timeout=45.0, follow_redirects=True, headers=_HEADERS) as client:
        try:
            resp = client.get(
                "https://www.bde.es/webbe/es/estadisticas/compartido/datos/csv/ti_1_3.csv"
            )
            res.http_requests += 1
            resp.raise_for_status()
            res.points = _parse_bde_ti_1_3_csv(
                resp.content.decode("latin-1", errors="ignore"),
                start_date=start_date,
            )
        except Exception as exc:
            res.error = str(exc)
    return res
