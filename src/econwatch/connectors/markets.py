"""Daily FX and Equity Index market connector (yfinance batched + Stooq quota-aware fallback)."""

from __future__ import annotations

import csv
import io
from datetime import date

import httpx
import pandas as pd
import yfinance as yf

from econwatch.config import CompiledRegistryRow
from econwatch.connectors.base import (
    BaseConnector,
    ConnectorFetchResult,
    RawObservation,
    normalize_period,
    parse_clean_float,
)

# Map selected Yahoo tickers to Stooq fallback symbols if Yahoo omits or throttles a ticker
_STOOQ_FALLBACK_MAP: dict[str, str] = {
    "^GSPC": "^spx",
    "^GDAXI": "^dax",
    "^FCHI": "^cac",
    "^FTSE": "^ukx",
    "^N225": "^nkx",
    "EUR=X": "usdeur",
    "GBP=X": "usdgbp",
    "JPY=X": "usdjpy",
    "CAD=X": "usdcad",
    "AUD=X": "usdaud",
    "CHF=X": "usdchf",
    "SEK=X": "usdsek",
    "NOK=X": "usdnok",
    "NZD=X": "usdnzd",
}


def fetch_stooq_csv(symbol: str, min_dt: date) -> list[tuple[date, float]]:
    """Fetch Stooq daily CSV while guarding against HTTP-200 plain-text quota errors."""
    d1 = min_dt.strftime("%Y%m%d")
    d2 = date.today().strftime("%Y%m%d")
    url = f"https://stooq.com/q/d/l/?s={symbol}&d1={d1}&d2={d2}&i=d"
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        body = resp.text.strip()

    if not body or "Exceeded the daily hits limit" in body or body.startswith("No data"):
        raise RuntimeError(f"Stooq unavailable or quota exceeded for '{symbol}': {body[:80]}")

    reader = csv.DictReader(io.StringIO(body))
    if not reader.fieldnames or "Date" not in reader.fieldnames or "Close" not in reader.fieldnames:
        raise RuntimeError(f"Unexpected Stooq CSV header for '{symbol}': {reader.fieldnames}")

    out: list[tuple[date, float]] = []
    for item in reader:
        val = parse_clean_float(item.get("Close"))
        if val is None:
            continue
        dt = date.fromisoformat(item["Date"][:10])
        if dt >= min_dt:
            out.append((dt, val))
    return out


class YFinanceConnector(BaseConnector):
    """Batched daily market connector via yfinance with Stooq CSV fallback."""

    provider_name = "YFINANCE"

    def fetch_batch(
        self,
        series_rows: list[CompiledRegistryRow],
        *,
        start_date: date | None = None,
    ) -> ConnectorFetchResult:
        res = ConnectorFetchResult(provider=self.provider_name)
        if not series_rows:
            return res

        min_dt = start_date or date(2000, 1, 1)
        by_ticker: dict[str, list[CompiledRegistryRow]] = {}
        for row in series_rows:
            by_ticker.setdefault(row.series_id, []).append(row)

        tickers = list(by_ticker.keys())
        chunk_size = 20

        for idx in range(0, len(tickers), chunk_size):
            chunk = tickers[idx : idx + chunk_size]
            extracted: dict[str, pd.Series] = {}
            try:
                df = yf.download(
                    tickers=chunk,
                    start=min_dt.isoformat(),
                    auto_adjust=True,
                    progress=False,
                    threads=False,
                    group_by="ticker",
                )
                res.http_requests_count += 1

                if not df.empty:
                    if len(chunk) == 1 and "Close" in df.columns:
                        extracted[chunk[0]] = df["Close"].dropna()
                    elif isinstance(df.columns, pd.MultiIndex):
                        lvl0 = set(df.columns.get_level_values(0))
                        for tk in chunk:
                            if tk in lvl0 and "Close" in df[tk].columns:
                                extracted[tk] = df[tk]["Close"].dropna()
                            elif "Close" in lvl0 and tk in df["Close"].columns:
                                extracted[tk] = df["Close"][tk].dropna()
            except Exception:
                pass

            for tk in chunk:
                s = extracted.get(tk)
                points: list[tuple[date, float]] = []
                if s is not None and not s.empty:
                    for ts_idx, raw_val in s.items():
                        val = parse_clean_float(raw_val)
                        if val is None:
                            continue
                        dt = pd.Timestamp(ts_idx).date()
                        if dt >= min_dt:
                            points.append((dt, val))

                # Automatic Stooq fallback if Yahoo returned 0 points
                if not points and tk in _STOOQ_FALLBACK_MAP:
                    try:
                        points = fetch_stooq_csv(_STOOQ_FALLBACK_MAP[tk], min_dt)
                        res.http_requests_count += 1
                    except Exception:
                        points = []

                for row in by_ticker[tk]:
                    if points:
                        for dt, val in points:
                            obs_dt, label = normalize_period(dt.isoformat(), row.frequency)
                            res.observations.append(
                                RawObservation(
                                    series_uid=row.series_uid,
                                    canonical_id=row.canonical_id,
                                    obs_date=obs_dt,
                                    period_label=label,
                                    value_raw=round(val, 6),
                                    # Daily market closes are non-vintage series; anchor to baseline
                                    # epoch so ETF dividend adjustments update in place without bloat.
                                    vintage_date=date(1900, 1, 1),
                                )
                            )
                        res.succeeded_uids.add(row.series_uid)
                    else:
                        res.failed_uids[row.series_uid] = f"No market prices returned for {tk}"

        return res
