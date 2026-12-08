"""Base connector primitives, period-end date standardization, and Bronze Parquet archiving."""

from __future__ import annotations

import calendar
import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from econwatch.config import CompiledRegistryRow, FrequencyType, Settings

_QUARTER_RE = re.compile(r"^(\d{4})-?Q([1-4])$", re.IGNORECASE)
_MONTH_RE = re.compile(r"^(\d{4})-?M?(\d{2})$", re.IGNORECASE)
_YEAR_RE = re.compile(r"^(\d{4})$")
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")


def normalize_period(raw_period: str, frequency: FrequencyType) -> tuple[date, str]:
    """Normalize heterogeneous upstream period strings to (calendar_period_end_date, period_label).

    Examples:
        - ('2026-Q3', 'Q')     -> (date(2026, 9, 30), '2026-Q3')
        - ('2026-07-01', 'Q')  -> (date(2026, 9, 30), '2026-Q3')  [FRED start-of-quarter convention]
        - ('2026-03-01', 'M')  -> (date(2026, 3, 31), '2026-03')  [FRED start-of-month convention]
        - ('2026-03', 'M')     -> (date(2026, 3, 31), '2026-03')
        - ('2026-12-04', 'D')  -> (date(2026, 12, 4), '2026-12-04')
    """
    token = raw_period.strip()

    m_q = _QUARTER_RE.match(token)
    if m_q:
        year = int(m_q.group(1))
        q = int(m_q.group(2))
        end_month = q * 3
        last_day = calendar.monthrange(year, end_month)[1]
        return date(year, end_month, last_day), f"{year}-Q{q}"

    m_m = _MONTH_RE.match(token)
    if m_m:
        year = int(m_m.group(1))
        month = int(m_m.group(2))
        if frequency == "Q":
            q = (month - 1) // 3 + 1
            end_month = q * 3
            last_day = calendar.monthrange(year, end_month)[1]
            return date(year, end_month, last_day), f"{year}-Q{q}"
        last_day = calendar.monthrange(year, month)[1]
        return date(year, month, last_day), f"{year:04d}-{month:02d}"

    m_d = _ISO_DATE_RE.match(token[:10])
    if m_d:
        year, month, day = int(m_d.group(1)), int(m_d.group(2)), int(m_d.group(3))
        if frequency == "Q":
            q = (month - 1) // 3 + 1
            end_month = q * 3
            last_day = calendar.monthrange(year, end_month)[1]
            return date(year, end_month, last_day), f"{year}-Q{q}"
        if frequency == "M":
            last_day = calendar.monthrange(year, month)[1]
            return date(year, month, last_day), f"{year:04d}-{month:02d}"
        if frequency == "A":
            return date(year, 12, 31), f"{year:04d}"
        dt = date(year, month, day)
        return dt, dt.isoformat()

    m_y = _YEAR_RE.match(token)
    if m_y:
        year = int(m_y.group(1))
        return date(year, 12, 31), f"{year:04d}"

    raise ValueError(f"Unrecognized period token '{raw_period}' for frequency '{frequency}'")


def parse_clean_float(val: object) -> float | None:
    """Parse upstream numeric value, rejecting NaN, Inf, '.', 'NA', or empty strings."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    s = str(val).strip()
    if not s or s in {".", "NA", "N/A", "null", "None", "nan", "NaN", "-"}:
        return None
    try:
        f = float(s.replace(",", ""))
        return f if math.isfinite(f) else None
    except ValueError:
        return None


@dataclass(slots=True)
class RawObservation:
    series_uid: str
    canonical_id: str
    obs_date: date
    period_label: str
    value_raw: float
    vintage_date: date | None = None
    official_release_date: date | None = None
    is_provisional: bool = False


@dataclass
class ConnectorFetchResult:
    provider: str
    observations: list[RawObservation] = field(default_factory=list)
    succeeded_uids: set[str] = field(default_factory=set)
    failed_uids: dict[str, str] = field(default_factory=dict)
    http_requests_count: int = 0
    bronze_path: Path | None = None


def write_bronze_snapshot(
    settings: Settings,
    provider: str,
    run_id: str,
    observations: list[RawObservation],
) -> Path | None:
    """Persist immutable Bronze Parquet archive partitioned by provider and UTC pull date."""
    if not observations:
        return None
    today_utc = datetime.now(UTC).strftime("%Y-%m-%d")
    out_dir = settings.bronze_dir / f"provider={provider}" / f"dt={today_utc}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_id}.parquet"

    df = pl.DataFrame(
        {
            "series_uid": [o.series_uid for o in observations],
            "canonical_id": [o.canonical_id for o in observations],
            "obs_date": [o.obs_date for o in observations],
            "period_label": [o.period_label for o in observations],
            "value_raw": [o.value_raw for o in observations],
            "vintage_date": [o.vintage_date for o in observations],
            "official_release_date": [o.official_release_date for o in observations],
            "is_provisional": [o.is_provisional for o in observations],
        }
    )
    df.write_parquet(out_path, compression="zstd")
    return out_path


class BaseConnector(ABC):
    """Abstract provider connector contract."""

    provider_name: str

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @abstractmethod
    def fetch_batch(
        self,
        series_rows: list[CompiledRegistryRow],
        *,
        start_date: date | None = None,
    ) -> ConnectorFetchResult:
        """Fetch raw observations for a batch of registry rows belonging to this provider."""
