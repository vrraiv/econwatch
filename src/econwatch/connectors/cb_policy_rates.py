"""Direct official Central Bank Policy Rate connector with seamless BIS daily back-splicing.

Bypasses BIS WS_CBPOL monthly/weekly batch lag for major central banks using free,
official direct feeds:
- Keyless feeds: BoC Valet (CAN), BoE IADB (GBR), RBA F1/F1.1 (AUS), Norges Bank SDMX (NOR),
  Riksbank SWEA (SWE), BCB SGS 432 (BRA), and RBI Current Rates (IND).
- Optional free-key feeds: BoK ECOS (`BOK_API_KEY`, KOR) and Banxico SIE (`BANXICO_TOKEN`, MEX).
  When keys are absent, those series cleanly fall back to Rank-2 BIS `D.*`.
"""

from __future__ import annotations

import csv
import io
import re
from datetime import date, datetime, timedelta
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from econwatch.config import CompiledRegistryRow, Settings
from econwatch.connectors.base import (
    BaseConnector,
    ConnectorFetchResult,
    RawObservation,
    parse_clean_float,
)

USER_AGENT = "econwatch/0.1 (+https://github.com/vrraiv/econwatch)"
BIS_CBPOL_V2_URL = "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0"
BOC_VALET_V39079_URL = "https://www.bankofcanada.ca/valet/observations/V39079/json"
BOE_IADB_URL = "https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp"
RBA_F1_DAILY_URL = "https://www.rba.gov.au/statistics/tables/csv/f1-data.csv"
RBA_F11_MONTHLY_URL = "https://www.rba.gov.au/statistics/tables/csv/f1.1-data.csv"
NORGES_BANK_IR_URL = "https://data.norges-bank.no/api/data/IR/B.KPRA.SD.R"
RIKSBANK_SWEA_URL = "https://api.riksbank.se/swea/v1/Observations/SECBREPOEFF"
BCB_SELIC_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.432/dados"
RBI_HOME_URL = "https://www.rbi.org.in/"
BOK_ECOS_BASE_URL = "https://ecos.bok.or.kr/api/StatisticSearch"
BANXICO_SIE_URL = "https://www.banxico.org.mx/SieAPIRest/service/v1/series/SF43939/datos"

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_RBI_REPO_RE = re.compile(
    r"Policy\s+Repo\s+Rate\s*</t[hd]>\s*<td[^>]*>\s*:?\s*([0-9]+(?:\.[0-9]+)?)\s*%",
    re.IGNORECASE | re.DOTALL,
)


class _TransientCBError(Exception):
    pass


def has_required_cb_credentials(row: CompiledRegistryRow, settings: Settings) -> bool:
    """Return False when an optional API-key direct feed lacks its configured secret."""
    if row.provider != "CB_POLICY_RATES":
        return True
    if row.series_id == "BOK_BASE_RATE":
        return bool(settings.bok_api_key)
    if row.series_id == "BANXICO_TARGET":
        return bool(settings.banxico_token)
    return True


def parse_boe_iadb_csv(csv_text: str) -> dict[date, float]:
    """Parse Bank of England IADB CSV (`DATE,IUDBEDR` with `03 Jan 1995` dates)."""
    out: dict[date, float] = {}
    reader = csv.reader(io.StringIO(csv_text))
    for parts in reader:
        if len(parts) < 2:
            continue
        raw_d = parts[0].lstrip("\ufeff").strip()
        if not raw_d or raw_d.upper() == "DATE":
            continue
        val = parse_clean_float(parts[1])
        if val is None:
            continue
        try:
            dt = datetime.strptime(raw_d, "%d %b %Y").date()
        except ValueError:
            continue
        out[dt] = val
    return out


def parse_rba_csv(csv_text: str, series_id: str) -> dict[date, float]:
    """Parse RBA statistical CSV (`f1-data.csv` or `f1.1-data.csv`) by `Series ID` column."""
    out: dict[date, float] = {}
    rows = list(csv.reader(io.StringIO(csv_text)))
    col_idx: int | None = None
    data_start = 0
    for idx, parts in enumerate(rows):
        if parts and parts[0].lstrip("\ufeff").strip().lower() == "series id":
            for j, cell in enumerate(parts):
                if cell.strip().upper() == series_id.upper():
                    col_idx = j
                    break
            data_start = idx + 1
            break
    if col_idx is None:
        return out

    for parts in rows[data_start:]:
        if len(parts) <= col_idx:
            continue
        raw_d = parts[0].strip()
        val = parse_clean_float(parts[col_idx])
        if not raw_d or val is None:
            continue
        dt: date | None = None
        for fmt in ("%d-%b-%Y", "%d/%m/%Y", "%Y-%m-%d"):
            try:
                dt = datetime.strptime(raw_d, fmt).date()
                break
            except ValueError:
                continue
        if dt is not None:
            out[dt] = val
    return out


def parse_norges_bank_csv(csv_text: str) -> dict[date, float]:
    """Parse Norges Bank SDMX semicolon-delimited wide CSV (`csv-ts` format)."""
    out: dict[date, float] = {}
    rows = list(csv.reader(io.StringIO(csv_text), delimiter=";"))
    if len(rows) < 2:
        return out
    header = [h.lstrip("\ufeff").strip() for h in rows[0]]
    data_row = rows[1]
    for col, raw_val in zip(header, data_row):
        if not _ISO_DATE_RE.match(col):
            continue
        val = parse_clean_float(raw_val)
        if val is None:
            continue
        out[date.fromisoformat(col)] = val
    return out


def parse_riksbank_json(payload: Any) -> dict[date, float]:
    """Parse Riksbank SWEA JSON array of `{'date': 'YYYY-MM-DD', 'value': float}`."""
    out: dict[date, float] = {}
    if not isinstance(payload, list):
        return out
    for item in payload:
        if not isinstance(item, dict):
            continue
        raw_d = str(item.get("date") or "").strip()
        val = parse_clean_float(item.get("value"))
        if val is None or not _ISO_DATE_RE.match(raw_d):
            continue
        out[date.fromisoformat(raw_d)] = val
    return out


def parse_bcb_sgs_json(payload: Any, *, max_date: date | None = None) -> dict[date, float]:
    """Parse BCB SGS JSON (`dd/mm/YYYY`, `valor`), clamping future Copom dates to `<= max_date`."""
    out: dict[date, float] = {}
    cap = max_date or date.today()
    if not isinstance(payload, list):
        return out
    for item in payload:
        if not isinstance(item, dict):
            continue
        raw_d = str(item.get("data") or "").strip()
        val = parse_clean_float(item.get("valor"))
        if val is None or not raw_d:
            continue
        try:
            dt = datetime.strptime(raw_d, "%d/%m/%Y").date()
        except ValueError:
            continue
        if dt <= cap:
            out[dt] = val
    return out


def parse_rbi_policy_repo_html(html_text: str) -> float | None:
    """Extract official RBI Policy Repo Rate (%) from the RBI Current Rates table."""
    m = _RBI_REPO_RE.search(html_text)
    if not m:
        return None
    val = parse_clean_float(m.group(1))
    if val is None or not (0.0 <= val <= 25.0):
        return None
    return val


def parse_bis_daily_sdmx_json(payload: dict[str, Any]) -> dict[date, float]:
    """Extract `{date: value}` from a single-series BIS `WS_CBPOL` SDMX-JSON v2 response."""
    out: dict[date, float] = {}
    data = payload.get("data", payload)
    datasets = data.get("dataSets") or []
    if not datasets:
        return out
    struct = data["structures"][0] if "structures" in data else data.get("structure", {})
    obs_dims = (struct.get("dimensions") or {}).get("observation") or []
    if not obs_dims:
        return out
    periods = [str(v.get("id") or "") for v in obs_dims[0].get("values", [])]
    series_map = datasets[0].get("series") or {}
    if not series_map:
        return out
    first_series = next(iter(series_map.values()))
    for idx_str, arr in (first_series.get("observations") or {}).items():
        val = parse_clean_float(arr[0] if arr else None)
        if val is None:
            continue
        raw_p = periods[int(idx_str)]
        if _ISO_DATE_RE.match(raw_p):
            out[date.fromisoformat(raw_p)] = val
    return out


class CBPolicyRatesConnector(BaseConnector):
    """Direct official central bank policy rate connector with BIS daily back-splicing."""

    provider_name = "CB_POLICY_RATES"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)

    @retry(
        retry=retry_if_exception_type((_TransientCBError, httpx.TransportError)),
        wait=wait_exponential(multiplier=1.0, min=1.0, max=10.0),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _get(
        self,
        client: httpx.Client,
        url: str,
        *,
        params: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        resp = client.get(url, params=params, headers=headers)
        if resp.status_code in {429, 500, 502, 503, 504}:
            raise _TransientCBError(f"HTTP {resp.status_code} from {url}")
        resp.raise_for_status()
        return resp

    def _fetch_bis_daily_backbone(
        self,
        client: httpx.Client,
        bis_code: str,
        min_dt: date,
    ) -> tuple[dict[date, float], int]:
        """Fetch historical BIS daily policy-rate backbone; degrade non-fatally if BIS is down."""
        url = f"{BIS_CBPOL_V2_URL}/D.{bis_code}"
        try:
            resp = self._get(
                client,
                url,
                params={"startPeriod": min_dt.strftime("%Y-%m"), "format": "sdmx-json"},
            )
            return parse_bis_daily_sdmx_json(resp.json()), 1
        except (_TransientCBError, httpx.HTTPError, ValueError, KeyError):
            return {}, 1

    def _fetch_rbi_html(self, client: httpx.Client) -> tuple[str, int]:
        """Fetch rbi.org.in homepage HTML, falling back to Chrome TLS impersonation on WAF 403/418."""
        try:
            resp = self._get(client, RBI_HOME_URL)
            return resp.text, 1
        except (_TransientCBError, httpx.HTTPError):
            from curl_cffi import requests as curl_requests

            c_resp = curl_requests.get(RBI_HOME_URL, impersonate="chrome", timeout=20.0)
            if c_resp.status_code >= 400:
                raise RuntimeError(f"HTTP {c_resp.status_code} from {RBI_HOME_URL}") from None
            return c_resp.text, 2

    def _fetch_series(
        self,
        client: httpx.Client,
        series_id: str,
        min_dt: date,
    ) -> tuple[dict[date, float], int]:
        today = date.today()
        reqs = 0

        if series_id == "BOC_TARGET":
            # Back-splice pre-2009 from BIS D.CA, overlaid by official BoC Valet V39079 (2009–today)
            pts: dict[date, float] = {}
            if min_dt < date(2009, 4, 21):
                pts, r_bis = self._fetch_bis_daily_backbone(client, "CA", min_dt)
                reqs += r_bis
            resp = self._get(
                client,
                BOC_VALET_V39079_URL,
                params={"start_date": max(min_dt, date(2009, 4, 21)).isoformat()},
            )
            reqs += 1
            for obs in resp.json().get("observations") or []:
                raw_d = str(obs.get("d") or "")
                val = parse_clean_float((obs.get("V39079") or {}).get("v"))
                if val is not None and _ISO_DATE_RE.match(raw_d):
                    pts[date.fromisoformat(raw_d)] = val
            return pts, reqs

        if series_id == "BOE_BANK_RATE":
            resp = self._get(
                client,
                BOE_IADB_URL,
                params={
                    "csv.x": "yes",
                    "Datefrom": min_dt.strftime("%d/%b/%Y"),
                    "Dateto": (today + timedelta(days=1)).strftime("%d/%b/%Y"),
                    "SeriesCodes": "IUDBEDR",
                    "CSVF": "TN",
                    "UsingCodes": "Y",
                    "VPD": "Y",
                    "VFD": "N",
                },
            )
            return parse_boe_iadb_csv(resp.text), 1

        if series_id == "RBA_CASH_RATE":
            pts = {}
            if min_dt < date(2011, 1, 4):
                r_m = self._get(client, RBA_F11_MONTHLY_URL)
                reqs += 1
                for dt, val in parse_rba_csv(r_m.text, "FIRMMCRT").items():
                    if dt < date(2011, 1, 4):
                        pts[dt] = val
            r_d = self._get(client, RBA_F1_DAILY_URL)
            reqs += 1
            pts.update(parse_rba_csv(r_d.text, "FIRMMCRTD"))
            return pts, reqs

        if series_id == "NORGES_KEY_RATE":
            resp = self._get(
                client,
                NORGES_BANK_IR_URL,
                params={"format": "csv-ts", "startPeriod": min_dt.isoformat()},
            )
            return parse_norges_bank_csv(resp.text), 1

        if series_id == "RIKSBANK_POLICY_RATE":
            resp = self._get(client, f"{RIKSBANK_SWEA_URL}/{min_dt.isoformat()}")
            return parse_riksbank_json(resp.json()), 1

        if series_id == "BCB_SELIC_TARGET":
            pts, r_bis = self._fetch_bis_daily_backbone(client, "BR", min_dt)
            reqs += r_bis
            window_start = max(min_dt, today - timedelta(days=365))
            resp = self._get(
                client,
                BCB_SELIC_URL,
                params={
                    "formato": "json",
                    "dataInicial": window_start.strftime("%d/%m/%Y"),
                    "dataFinal": today.strftime("%d/%m/%Y"),
                },
            )
            reqs += 1
            pts.update(parse_bcb_sgs_json(resp.json(), max_date=today))
            return pts, reqs

        if series_id == "RBI_POLICY_REPO":
            pts, r_bis = self._fetch_bis_daily_backbone(client, "IN", min_dt)
            reqs += r_bis
            rbi_html, r_rbi = self._fetch_rbi_html(client)
            reqs += r_rbi
            live_rate = parse_rbi_policy_repo_html(rbi_html)
            if live_rate is None:
                raise ValueError("Could not parse Policy Repo Rate from rbi.org.in")
            pts[today] = live_rate
            return pts, reqs

        if series_id == "BOK_BASE_RATE":
            api_key = self.settings.bok_api_key
            if not api_key:
                raise RuntimeError("BOK_API_KEY not configured (using Rank-2 BIS D.KR fallback)")
            pts, r_bis = self._fetch_bis_daily_backbone(client, "KR", min_dt)
            reqs += r_bis
            start_str = max(min_dt, today - timedelta(days=365 * 5)).strftime("%Y%m%d")
            end_str = today.strftime("%Y%m%d")
            url = f"{BOK_ECOS_BASE_URL}/{api_key}/json/en/1/5000/722Y001/D/{start_str}/{end_str}/0101000"
            resp = self._get(client, url)
            reqs += 1
            rows_bok = (resp.json().get("StatisticSearch") or {}).get("row") or []
            for item in rows_bok:
                t_raw = str(item.get("TIME") or "").strip()
                val = parse_clean_float(item.get("DATA_VALUE"))
                if val is not None and len(t_raw) == 8 and t_raw.isdigit():
                    pts[datetime.strptime(t_raw, "%Y%m%d").date()] = val
            return pts, reqs

        if series_id == "BANXICO_TARGET":
            token = self.settings.banxico_token
            if not token:
                raise RuntimeError("BANXICO_TOKEN not configured (using Rank-2 BIS D.MX fallback)")
            pts, r_bis = self._fetch_bis_daily_backbone(client, "MX", min_dt)
            reqs += r_bis
            start_str = max(min_dt, today - timedelta(days=365 * 5)).isoformat()
            end_str = today.isoformat()
            resp = self._get(
                client,
                f"{BANXICO_SIE_URL}/{start_str}/{end_str}",
                headers={"Bmx-Token": token},
            )
            reqs += 1
            bmx_series = (resp.json().get("bmx") or {}).get("series") or []
            if bmx_series:
                for item in bmx_series[0].get("datos") or []:
                    raw_d = str(item.get("fecha") or "").strip()
                    val = parse_clean_float(item.get("dato"))
                    if val is not None and raw_d:
                        try:
                            pts[datetime.strptime(raw_d, "%d/%m/%Y").date()] = val
                        except ValueError:
                            continue
            return pts, reqs

        raise ValueError(f"Unsupported CB_POLICY_RATES series_id '{series_id}'")

    def fetch_batch(
        self,
        series_rows: list[CompiledRegistryRow],
        *,
        start_date: date | None = None,
    ) -> ConnectorFetchResult:
        res = ConnectorFetchResult(provider=self.provider_name)
        if not series_rows:
            return res

        min_dt = start_date or date(1995, 1, 1)

        with httpx.Client(
            timeout=30.0,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT},
        ) as client:
            for row in series_rows:
                try:
                    pts, n_reqs = self._fetch_series(client, row.series_id, min_dt)
                    res.http_requests_count += n_reqs
                except (
                    _TransientCBError,
                    httpx.HTTPError,
                    ValueError,
                    RuntimeError,
                    KeyError,
                    csv.Error,
                ) as exc:
                    res.failed_uids[row.series_uid] = str(exc)
                    continue

                added = 0
                for obs_dt in sorted(pts):
                    if obs_dt < min_dt:
                        continue
                    res.observations.append(
                        RawObservation(
                            series_uid=row.series_uid,
                            canonical_id=row.canonical_id,
                            obs_date=obs_dt,
                            period_label=obs_dt.isoformat(),
                            value_raw=pts[obs_dt],
                        )
                    )
                    added += 1

                if added > 0:
                    res.succeeded_uids.add(row.series_uid)
                else:
                    res.failed_uids[row.series_uid] = (
                        f"CB_POLICY_RATES {row.series_id} returned 0 observations"
                    )

        return res
