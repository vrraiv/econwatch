"""Common forecast data contracts and COVID shock-scaling helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

COVID_START = pd.Timestamp("2020-01-01")
COVID_END = pd.Timestamp("2021-06-30")


def horizon_bucket_for_quarter(h: int) -> str:
    if h <= 0:
        return "NOWCAST"
    if h <= 2:
        return "NEAR_TERM"
    return "MEDIUM_TERM"


def covid_scale_vector(index: pd.DatetimeIndex, covid_scale: float = 4.5) -> np.ndarray:
    """Return Lenza-Primiceri (2022) volatility scale factor s_t (>=1) per quarterly observation."""
    scales = np.ones(len(index), dtype=float)
    mask = (index >= COVID_START) & (index <= COVID_END)
    scales[mask] = float(covid_scale)
    return scales


@dataclass(slots=True)
class ForecastOutput:
    canonical_id: str
    country_iso: str
    indicator_code: str
    model_family: str  # 'NOWCAST' | 'MACRO_BVAR' | 'LOCAL_PROJECTION' | 'YIELD_CURVE_DNS' | 'TIME_SERIES_BENCHMARK' | 'ENSEMBLE'
    model_id: str
    model_version: str
    origin_date: date
    target_date: date
    target_period_label: str
    horizon_steps: int
    horizon_unit: str  # 'Q'
    horizon_bucket: str  # 'NOWCAST' | 'NEAR_TERM' | 'MEDIUM_TERM'
    target_transform: str  # 'YOY_PCT' | 'LEVEL' | 'SPREAD_BPS'
    point_forecast: float
    q10: float
    q25: float
    q50: float
    q75: float
    q90: float
    std_error: float
    is_backtest: bool = False
    backtest_rmse_ratio_vs_ar: float | None = None
    drivers: dict[str, Any] = field(default_factory=dict)


def quantiles_from_mean_se(mean: float, se: float) -> tuple[float, float, float, float, float]:
    """Compute Gaussian (q10, q25, q50, q75, q90) from point forecast and standard error."""
    s = max(float(se), 1e-4)
    return (
        round(mean - 1.2816 * s, 4),
        round(mean - 0.6745 * s, 4),
        round(mean, 4),
        round(mean + 0.6745 * s, 4),
        round(mean + 1.2816 * s, 4),
    )
