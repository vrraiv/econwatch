"""Self-contained institutional connectors & pure parsers for Global Indicators."""

from __future__ import annotations

import calendar
import csv
import io
import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import httpx
import openpyxl
import pandas as pd
import xlrd
import yfinance as yf

from econwatch.global_pulse.config import GlobalSeriesSpec

BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

OFR_FSI_URL = "https://www.financialresearch.gov/financial-stress-index/data/fsi.csv"
FED_FCIG_3YR_URL = "https://www.federalreserve.gov/econres/notes/feds-notes/fci_g_public_monthly_3yr.csv"
FED_FCIG_1YR_URL = "https://www.federalreserve.gov/econres/notes/feds-notes/fci_g_public_monthly_1yr.csv"
ECB_CISS_BASE_URL = "https://data-api.ecb.europa.eu/service/data/CISS"
CPB_INDEX_URL = "https://www.cpb.nl/en/international-trade"
CPB_FALLBACK_XLSX_URL = (
    "https://www.cpb.nl/system/files/cpbmedia/CPB-world-trade-monitor-september-2026.xlsx"
)
NYFED_GSCPI_URL = (
    "https://www.newyorkfed.org/medialibrary/research/interactives/gscpi/downloads/gscpi_data.xlsx"
)
WB_COMMODITY_PAGE_URL = "https://www.worldbank.org/en/research/commodity-markets"
WB_FALLBACK_XLSX_URL = (
    "https://thedocs.worldbank.org/en/doc/18675f1d1639c7a34d463f59263ba0a2-0050012025/related/"
    "CMO-Historical-Data-Monthly.xlsx"
)

ECB_CISS_AREAS = "U2+US+CN+GB+DE+FR+IT+ES+NL+BE+AT+FI+PT+IE"
ECB_SOVCISS_AREAS = "DE+FR+IT+ES+NL+BE+AT+FI+PT+IE+GR"


@dataclass
class GlobalObs:
    series_key: str
    obs_date: date
    period_label: str
    value: float


@dataclass
class ConnectorPayload:
    connector_id: str
    observations: list[GlobalObs] = field(default_factory=list)
    source_vintage: str | None = None
    source_url: str | None = None


def _month_end(year: int, month: int) -> date:
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, last_day)


def _clean_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    s = str(val).strip()
    if not s or s in {".", "..", "...", "…", "NA", "N/A", "NaN", "nan", "-", "—"}:
        return None
    s = s.replace(",", "")
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def _norm_header(text: Any) -> str:
    s = str(text or "").strip().lower()
    s = s.replace("*", "")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def _http_client(timeout: float = 30.0) -> httpx.Client:
    return httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        headers={"User-Agent": BROWSER_UA, "Accept": "*/*"},
    )


# ==============================================================================
# 1. OFR Financial Stress Index (Daily CSV)
# ==============================================================================


def parse_ofr_fsi_csv(csv_text: str, specs: list[GlobalSeriesSpec]) -> list[GlobalObs]:
    code_to_spec = {s.provider_code: s for s in specs if s.provider == "OFR_FSI" and s.provider_code}
    out: list[GlobalObs] = []
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        dt_str = (row.get("Date") or "").strip()
        if len(dt_str) < 10:
            continue
        try:
            odt = date.fromisoformat(dt_str[:10])
        except ValueError:
            continue
        plbl = odt.isoformat()
        for col_name, spec in code_to_spec.items():
            val = _clean_float(row.get(col_name))
            if val is None:
                continue
            out.append(GlobalObs(spec.series_key, odt, plbl, val * spec.display_multiplier))
    return out


def fetch_ofr_fsi(specs: list[GlobalSeriesSpec]) -> ConnectorPayload:
    with _http_client() as client:
        resp = client.get(OFR_FSI_URL)
        resp.raise_for_status()
    obs = parse_ofr_fsi_csv(resp.text, specs)
    max_dt = max((o.obs_date for o in obs), default=None)
    return ConnectorPayload(
        connector_id="OFR_FSI",
        observations=obs,
        source_vintage=max_dt.isoformat() if max_dt else None,
        source_url=OFR_FSI_URL,
    )


# ==============================================================================
# 2. ECB CISS & SovCISS (Daily SDMX CSV — Explicit Pinned Keys)
# ==============================================================================


def parse_ecb_ciss_csv(csv_text: str, specs: list[GlobalSeriesSpec]) -> list[GlobalObs]:
    code_to_spec = {
        s.provider_code: s for s in specs if s.provider == "ECB_CISS" and s.provider_code
    }
    # Also map (REF_AREA, indicator_token) -> spec as resilient fallback if KEY format shifts
    area_kind_to_spec: dict[tuple[str, str], GlobalSeriesSpec] = {}
    for code, spec in code_to_spec.items():
        parts = code.split(".")
        if len(parts) >= 6:
            area_kind_to_spec[(parts[1], parts[5])] = spec

    out: list[GlobalObs] = []
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        key_raw = (row.get("KEY") or "").strip()
        key_clean = key_raw[5:] if key_raw.startswith("CISS.") else key_raw
        spec = code_to_spec.get(key_clean)
        if spec is None:
            ref_area = (row.get("REF_AREA") or "").strip()
            for token in ("SS_CIN", "SOV_CIN"):
                if token in key_clean and (ref_area, token) in area_kind_to_spec:
                    spec = area_kind_to_spec[(ref_area, token)]
                    break
        if spec is None:
            continue

        tp = (row.get("TIME_PERIOD") or "").strip()
        if len(tp) < 10:
            continue
        try:
            odt = date.fromisoformat(tp[:10])
        except ValueError:
            continue
        val = _clean_float(row.get("OBS_VALUE"))
        if val is None:
            continue
        out.append(GlobalObs(spec.series_key, odt, odt.isoformat(), val * spec.display_multiplier))
    return out


def fetch_ecb_ciss(specs: list[GlobalSeriesSpec], *, start_period: str = "1999-01-01") -> ConnectorPayload:
    ciss_url = (
        f"{ECB_CISS_BASE_URL}/D.{ECB_CISS_AREAS}.Z0Z.4F.EC.SS_CIN.IDX"
    )
    sov_url = (
        f"{ECB_CISS_BASE_URL}/D.{ECB_SOVCISS_AREAS}.Z0Z.4F.EC.SOV_CIN.IDX"
    )
    obs: list[GlobalObs] = []
    with _http_client(timeout=45.0) as client:
        for url in (ciss_url, sov_url):
            resp = client.get(url, params={"format": "csvdata", "startPeriod": start_period})
            resp.raise_for_status()
            obs.extend(parse_ecb_ciss_csv(resp.text, specs))
    max_dt = max((o.obs_date for o in obs), default=None)
    return ConnectorPayload(
        connector_id="ECB_CISS",
        observations=obs,
        source_vintage=max_dt.isoformat() if max_dt else None,
        source_url=ciss_url,
    )


# ==============================================================================
# 3. Federal Reserve Board FCI-G (Monthly CSV, 3yr & 1yr)
# ==============================================================================


def parse_fed_fcig_csv(
    csv_text: str,
    prefix: str,
    specs: list[GlobalSeriesSpec],
) -> list[GlobalObs]:
    col_to_spec: dict[str, GlobalSeriesSpec] = {}
    for s in specs:
        if s.provider == "FED_FCIG" and s.provider_code and s.provider_code.startswith(f"{prefix}::"):
            col_name = s.provider_code.split("::", 1)[1]
            col_to_spec[col_name] = s

    out: list[GlobalObs] = []
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        dt_str = (row.get("date") or row.get("Date") or "").strip()
        if len(dt_str) < 7:
            continue
        try:
            raw_dt = date.fromisoformat(dt_str[:10])
        except ValueError:
            continue
        odt = _month_end(raw_dt.year, raw_dt.month)
        plbl = f"{odt.year:04d}-{odt.month:02d}"
        for col_name, spec in col_to_spec.items():
            val = _clean_float(row.get(col_name))
            if val is None:
                continue
            out.append(GlobalObs(spec.series_key, odt, plbl, val * spec.display_multiplier))
    return out


def fetch_fed_fci_g(specs: list[GlobalSeriesSpec]) -> ConnectorPayload:
    obs: list[GlobalObs] = []
    with _http_client() as client:
        for prefix, url in (("3yr", FED_FCIG_3YR_URL), ("1yr", FED_FCIG_1YR_URL)):
            resp = client.get(url)
            resp.raise_for_status()
            obs.extend(parse_fed_fcig_csv(resp.text, prefix, specs))
    max_dt = max((o.obs_date for o in obs), default=None)
    return ConnectorPayload(
        connector_id="FED_FCIG",
        observations=obs,
        source_vintage=f"{max_dt.year:04d}-{max_dt.month:02d}" if max_dt else None,
        source_url=FED_FCIG_3YR_URL,
    )


# ==============================================================================
# 4. CPB World Trade Monitor (Monthly XLSX, matched strictly by CPB code)
# ==============================================================================

_CPB_MONTH_RE = re.compile(r"^(\d{4})m(\d{2})$", re.IGNORECASE)


def parse_cpb_wtm_xlsx(
    raw_bytes: bytes,
    specs: list[GlobalSeriesSpec],
) -> tuple[list[GlobalObs], str | None]:
    wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), data_only=True, read_only=True)
    by_sheet: dict[str, dict[str, GlobalSeriesSpec]] = {}
    for s in specs:
        if s.provider == "CPB_WTM" and s.provider_code and "::" in s.provider_code:
            sh, code = s.provider_code.split("::", 1)
            by_sheet.setdefault(sh, {})[code.strip().lower()] = s

    out: list[GlobalObs] = []
    vintage_str: str | None = None

    for sheet_name, code_map in by_sheet.items():
        if sheet_name not in wb.sheetnames:
            continue
        ws = wb[sheet_name]
        ws.reset_dimensions()
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            continue

        # Discover release timestamp in top rows (e.g. "20 November 2026 10:15:57")
        if vintage_str is None:
            for r in rows[:6]:
                for cell in r[:4]:
                    if isinstance(cell, str) and re.search(r"\b20\d{2}\b", cell) and "CPB" not in cell.upper():
                        if any(m in cell for m in ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")):
                            vintage_str = cell.strip()
                            break

        # Discover date header row containing YYYY m MM tokens (e.g. 2000m01 .. 2026m09)
        date_cols: list[tuple[int, date, str]] = []
        for r in rows[:10]:
            found: list[tuple[int, date, str]] = []
            for idx, cell in enumerate(r):
                if cell is None:
                    continue
                m = _CPB_MONTH_RE.match(str(cell).strip())
                if m:
                    yr, mo = int(m.group(1)), int(m.group(2))
                    if 1 <= mo <= 12:
                        found.append((idx, _month_end(yr, mo), f"{yr:04d}-{mo:02d}"))
            if len(found) >= 12:
                date_cols = found
                break

        if not date_cols:
            continue

        # Match rows strictly by exact CPB series code in columns 0..3
        for r in rows:
            matched_spec: GlobalSeriesSpec | None = None
            for cell in r[:4]:
                if cell is None:
                    continue
                cand = str(cell).strip().lower()
                if cand in code_map:
                    matched_spec = code_map[cand]
                    break
            if matched_spec is None:
                continue

            row_len = len(r)
            for col_idx, odt, plbl in date_cols:
                if col_idx >= row_len:
                    continue
                val = _clean_float(r[col_idx])
                if val is None:
                    continue
                out.append(
                    GlobalObs(
                        matched_spec.series_key,
                        odt,
                        plbl,
                        val * matched_spec.display_multiplier,
                    )
                )

    wb.close()
    if vintage_str is None and out:
        max_dt = max(o.obs_date for o in out)
        vintage_str = f"{max_dt.year:04d}-{max_dt.month:02d}"
    return out, vintage_str


def discover_cpb_xlsx_url(client: httpx.Client) -> str:
    try:
        r_home = client.get(CPB_INDEX_URL)
        r_home.raise_for_status()
        wtm_links = re.findall(r'href="([^"]*world-trade-monitor[^"]*)"', r_home.text, re.I)
        if wtm_links:
            target = wtm_links[0]
            if not target.startswith("http"):
                target = f"https://www.cpb.nl{target}"
            r_page = client.get(target)
            r_page.raise_for_status()
            xls_links = re.findall(r'href="([^"]+\.xlsx?[^"]*)"', r_page.text, re.I)
            if xls_links:
                xurl = xls_links[0]
                return xurl if xurl.startswith("http") else f"https://www.cpb.nl{xurl}"
    except Exception:
        pass
    return CPB_FALLBACK_XLSX_URL


def fetch_cpb_wtm(specs: list[GlobalSeriesSpec]) -> ConnectorPayload:
    with _http_client(timeout=45.0) as client:
        xlsx_url = discover_cpb_xlsx_url(client)
        resp = client.get(xlsx_url)
        resp.raise_for_status()
    obs, vintage = parse_cpb_wtm_xlsx(resp.content, specs)
    return ConnectorPayload(
        connector_id="CPB_WTM",
        observations=obs,
        source_vintage=vintage,
        source_url=xlsx_url,
    )


# ==============================================================================
# 5. NY Fed Global Supply Chain Pressure Index (OLE2 .xls via xlrd + openpyxl fallback)
# ==============================================================================


def _parse_gscpi_date(raw_val: Any, *, datemode: int | None = None) -> date | None:
    if raw_val is None:
        return None
    if isinstance(raw_val, datetime):
        return _month_end(raw_val.year, raw_val.month)
    if isinstance(raw_val, date):
        return _month_end(raw_val.year, raw_val.month)
    if isinstance(raw_val, (int, float)) and datemode is not None and raw_val > 10000:
        try:
            dt = xlrd.xldate_as_datetime(float(raw_val), datemode)
            return _month_end(dt.year, dt.month)
        except Exception:
            return None
    s = str(raw_val).strip()
    if not s:
        return None
    for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%b-%Y"):
        try:
            dt = datetime.strptime(s, fmt)
            return _month_end(dt.year, dt.month)
        except ValueError:
            continue
    return None


def parse_nyfed_gscpi_bytes(raw_bytes: bytes, specs: list[GlobalSeriesSpec]) -> list[GlobalObs]:
    target_spec = next((s for s in specs if s.provider == "NYFED_GSCPI"), None)
    if target_spec is None:
        return []

    rows: list[tuple[Any, Any]] = []
    datemode: int | None = None

    if raw_bytes[:2] == b"PK":
        wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), data_only=True, read_only=False)
        sheet_name = next((n for n in wb.sheetnames if "gscpi" in n.lower()), wb.sheetnames[0])
        ws = wb[sheet_name]
        for r in ws.iter_rows(values_only=True):
            if len(r) >= 2:
                rows.append((r[0], r[1]))
        wb.close()
    else:
        book = xlrd.open_workbook(file_contents=raw_bytes)
        datemode = book.datemode
        sheet_name = next((n for n in book.sheet_names() if "gscpi" in n.lower()), book.sheet_names()[0])
        sh = book.sheet_by_name(sheet_name)
        for rx in range(sh.nrows):
            if sh.ncols >= 2:
                rows.append((sh.cell_value(rx, 0), sh.cell_value(rx, 1)))

    out: list[GlobalObs] = []
    for raw_dt, raw_v in rows:
        odt = _parse_gscpi_date(raw_dt, datemode=datemode)
        val = _clean_float(raw_v)
        if odt is None or val is None:
            continue
        plbl = f"{odt.year:04d}-{odt.month:02d}"
        out.append(GlobalObs(target_spec.series_key, odt, plbl, val * target_spec.display_multiplier))
    return out


def fetch_nyfed_gscpi(specs: list[GlobalSeriesSpec]) -> ConnectorPayload:
    with _http_client() as client:
        resp = client.get(NYFED_GSCPI_URL)
        resp.raise_for_status()
    obs = parse_nyfed_gscpi_bytes(resp.content, specs)
    max_dt = max((o.obs_date for o in obs), default=None)
    return ConnectorPayload(
        connector_id="NYFED_GSCPI",
        observations=obs,
        source_vintage=f"{max_dt.year:04d}-{max_dt.month:02d}" if max_dt else None,
        source_url=NYFED_GSCPI_URL,
    )


# ==============================================================================
# 6. World Bank Pink Sheet (Monthly Indices + Monthly Prices)
# ==============================================================================

_WB_MONTH_RE = re.compile(r"^(\d{4})M(\d{2})$", re.IGNORECASE)


def parse_wb_pink_sheet_xlsx(
    raw_bytes: bytes,
    specs: list[GlobalSeriesSpec],
    *,
    min_year: int = 1990,
) -> list[GlobalObs]:
    wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), data_only=True, read_only=False)
    by_sheet: dict[str, dict[str, GlobalSeriesSpec]] = {}
    for s in specs:
        if s.provider == "WB_PINK_SHEET" and s.provider_code and "::" in s.provider_code:
            sh, label = s.provider_code.split("::", 1)
            by_sheet.setdefault(sh, {})[_norm_header(label)] = s

    out: list[GlobalObs] = []
    for sheet_name, label_map in by_sheet.items():
        if sheet_name not in wb.sheetnames:
            continue
        ws = wb[sheet_name]
        rows = list(ws.iter_rows(values_only=True))
        if len(rows) < 5:
            continue

        # Find first data row matching YYYYM## in col 0
        data_start = None
        for idx, r in enumerate(rows[:20]):
            if r and r[0] is not None and _WB_MONTH_RE.match(str(r[0]).strip()):
                data_start = idx
                break
        if data_start is None:
            continue

        # Map column index -> spec by scanning header rows [3..data_start-1]
        col_to_spec: dict[int, GlobalSeriesSpec] = {}
        max_cols = max(len(r) for r in rows[3:data_start])
        for c_idx in range(1, max_cols):
            for r_idx in range(3, data_start):
                if c_idx < len(rows[r_idx]) and rows[r_idx][c_idx] is not None:
                    norm = _norm_header(rows[r_idx][c_idx])
                    if norm in label_map:
                        col_to_spec[c_idx] = label_map[norm]
                        break

        for r in rows[data_start:]:
            if not r or r[0] is None:
                continue
            m = _WB_MONTH_RE.match(str(r[0]).strip())
            if not m:
                continue
            yr, mo = int(m.group(1)), int(m.group(2))
            if yr < min_year or not (1 <= mo <= 12):
                continue
            odt = _month_end(yr, mo)
            plbl = f"{yr:04d}-{mo:02d}"
            rlen = len(r)
            for c_idx, spec in col_to_spec.items():
                if c_idx >= rlen:
                    continue
                val = _clean_float(r[c_idx])
                if val is None:
                    continue
                out.append(GlobalObs(spec.series_key, odt, plbl, val * spec.display_multiplier))

    wb.close()
    return out


def discover_wb_pink_sheet_url(client: httpx.Client) -> str:
    try:
        r = client.get(WB_COMMODITY_PAGE_URL)
        r.raise_for_status()
        matches = re.findall(
            r'https://thedocs\.worldbank\.org/[^"\']+CMO-Historical-Data-Monthly\.xlsx',
            r.text,
            re.I,
        )
        if matches:
            return matches[0]
    except Exception:
        pass
    return WB_FALLBACK_XLSX_URL


def fetch_wb_pink_sheet(specs: list[GlobalSeriesSpec]) -> ConnectorPayload:
    with _http_client(timeout=45.0) as client:
        url = discover_wb_pink_sheet_url(client)
        resp = client.get(url)
        resp.raise_for_status()
    obs = parse_wb_pink_sheet_xlsx(resp.content, specs)
    max_dt = max((o.obs_date for o in obs), default=None)
    return ConnectorPayload(
        connector_id="WB_PINK_SHEET",
        observations=obs,
        source_vintage=f"{max_dt.year:04d}-{max_dt.month:02d}" if max_dt else None,
        source_url=url,
    )


# ==============================================================================
# 7. FRED Global Series (NFCI, STLFSI4, BAA10Y, VIX, ICE OAS, IGREA)
# ==============================================================================


def fetch_fred_global(
    specs: list[GlobalSeriesSpec],
    *,
    api_key: str,
    start_date: str = "1990-01-01",
) -> ConnectorPayload:
    fred_specs = [s for s in specs if s.provider == "FRED" and s.provider_code]
    if not fred_specs:
        return ConnectorPayload(connector_id="FRED_GLOBAL")
    if not api_key:
        raise RuntimeError("FRED_API_KEY is not configured; cannot fetch FRED global series.")

    obs: list[GlobalObs] = []
    with _http_client(timeout=30.0) as client:
        for spec in fred_specs:
            resp = client.get(
                "https://api.stlouisfed.org/fred/series/observations",
                params={
                    "series_id": spec.provider_code,
                    "api_key": api_key,
                    "file_type": "json",
                    "observation_start": start_date,
                },
            )
            resp.raise_for_status()
            data = resp.json().get("observations", [])
            for item in data:
                dt_str = str(item.get("date", ""))[:10]
                val = _clean_float(item.get("value"))
                if len(dt_str) < 10 or val is None:
                    continue
                odt = date.fromisoformat(dt_str)
                if spec.frequency == "M":
                    odt = _month_end(odt.year, odt.month)
                    plbl = f"{odt.year:04d}-{odt.month:02d}"
                else:
                    plbl = odt.isoformat()
                obs.append(GlobalObs(spec.series_key, odt, plbl, val * spec.display_multiplier))

    max_dt = max((o.obs_date for o in obs), default=None)
    return ConnectorPayload(
        connector_id="FRED_GLOBAL",
        observations=obs,
        source_vintage=max_dt.isoformat() if max_dt else None,
        source_url="https://api.stlouisfed.org/fred/series/observations",
    )


# ==============================================================================
# 7B. Federal Reserve Board Gilchrist-Zakrajsek EBP & GZ Spread (Monthly CSV)
# ==============================================================================

FED_EBP_URL = "https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv"


def parse_fed_ebp_csv(text: str, specs: list[GlobalSeriesSpec]) -> list[GlobalObs]:
    """Parse FRB Gilchrist-Zakrajsek CSV (month-start dates normalized to month-end)."""
    ebp_specs = [s for s in specs if s.provider == "FED_EBP" and s.provider_code]
    if not ebp_specs:
        return []

    df = pd.read_csv(io.StringIO(text))
    df.columns = [str(c).strip().lower() for c in df.columns]
    date_col = "date" if "date" in df.columns else df.columns[0]

    obs: list[GlobalObs] = []
    for _, row in df.iterrows():
        raw_dt = str(row.get(date_col, "")).strip()[:10]
        if len(raw_dt) < 10:
            continue
        try:
            d0 = date.fromisoformat(raw_dt)
        except ValueError:
            continue
        odt = _month_end(d0.year, d0.month)
        plbl = f"{odt.year:04d}-{odt.month:02d}"
        for spec in ebp_specs:
            col = (spec.provider_code or "").strip().lower()
            if col not in df.columns:
                continue
            val = _clean_float(row.get(col))
            if val is None:
                continue
            obs.append(GlobalObs(spec.series_key, odt, plbl, val * spec.display_multiplier))
    return obs


def fetch_fed_ebp(specs: list[GlobalSeriesSpec]) -> ConnectorPayload:
    ebp_specs = [s for s in specs if s.provider == "FED_EBP"]
    if not ebp_specs:
        return ConnectorPayload(connector_id="FED_EBP")
    with _http_client(timeout=30.0) as client:
        resp = client.get(FED_EBP_URL)
        resp.raise_for_status()
    obs = parse_fed_ebp_csv(resp.text, ebp_specs)
    max_dt = max((o.obs_date for o in obs), default=None)
    return ConnectorPayload(
        connector_id="FED_EBP",
        observations=obs,
        source_vintage=f"{max_dt.year:04d}-{max_dt.month:02d}" if max_dt else None,
        source_url=FED_EBP_URL,
    )


# ==============================================================================
# 8. YFinance Global Series (CL=F, NG=F, SI=F, ZC=F, ZW=F, BDRY)
# ==============================================================================


def fetch_yfinance_global(
    specs: list[GlobalSeriesSpec],
    *,
    start_date: str = "1995-01-01",
) -> ConnectorPayload:
    yf_specs = [s for s in specs if s.provider == "YFINANCE" and s.provider_code]
    if not yf_specs:
        return ConnectorPayload(connector_id="YFINANCE_GLOBAL")

    tickers = [s.provider_code for s in yf_specs if s.provider_code]
    df = yf.download(
        tickers=tickers,
        start=start_date,
        auto_adjust=True,
        progress=False,
        threads=False,
        group_by="ticker",
    )
    obs: list[GlobalObs] = []
    if df is not None and not df.empty:
        single_ticker = len(tickers) == 1
        for spec in yf_specs:
            tk = spec.provider_code
            if not tk:
                continue
            try:
                if single_ticker and not isinstance(df.columns, pd.MultiIndex):
                    close = df["Close"].dropna()
                else:
                    close = df[tk]["Close"].dropna()
            except Exception:
                continue
            for idx_ts, raw_v in close.items():
                val = _clean_float(raw_v)
                if val is None:
                    continue
                odt = pd.Timestamp(idx_ts).date()
                obs.append(
                    GlobalObs(spec.series_key, odt, odt.isoformat(), val * spec.display_multiplier)
                )

    max_dt = max((o.obs_date for o in obs), default=None)
    return ConnectorPayload(
        connector_id="YFINANCE_GLOBAL",
        observations=obs,
        source_vintage=max_dt.isoformat() if max_dt else None,
        source_url="https://finance.yahoo.com",
    )
