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
    if h < 0:
        return "BACKCAST"
    if h == 0:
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
    horizon_bucket: str  # 'BACKCAST' | 'NOWCAST' | 'NEAR_TERM' | 'MEDIUM_TERM'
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
    lead_steps: int | None = None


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


def qoq_log_to_saar(q_log_pct: np.ndarray | float) -> np.ndarray | float:
    """Convert quarterly log-growth `100 * ln(Y_t / Y_{t-1})` to exact QoQ SAAR % `((Y_t/Y_{t-1})^4 - 1)*100`."""
    clipped = np.clip(np.asarray(q_log_pct, dtype=float) * 4.0 / 100.0, -1.5, 1.5)
    out = (np.exp(clipped) - 1.0) * 100.0
    if np.ndim(q_log_pct) == 0:
        return float(out)
    return out


def compound_qoq_log_paths_to_yoy(
    hist_tail_3: np.ndarray,
    pred_qoq_log: np.ndarray,
) -> np.ndarray:
    """Compound realized trailing 3Q + predicted quarterly log-growth paths into exact YoY % growth.

    Accepts `pred_qoq_log` of shape `(S,)` or `(n_draws, S)` and returns matching shape.
    """
    tail = np.asarray(hist_tail_3, dtype=float).ravel()
    if len(tail) < 3:
        pad = np.zeros(3 - len(tail), dtype=float)
        tail = np.concatenate([pad, tail])
    else:
        tail = tail[-3:]

    arr = np.asarray(pred_qoq_log, dtype=float)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[None, :]
    n_draws, n_steps = arr.shape
    hist_mat = np.broadcast_to(tail[None, :], (n_draws, 3))
    full = np.concatenate([hist_mat, arr], axis=1)  # (n_draws, 3 + S)
    # 4-quarter rolling sum ending at each predicted step s = 0..S-1
    sum4 = np.zeros((n_draws, n_steps), dtype=float)
    for s in range(n_steps):
        sum4[:, s] = np.sum(full[:, s : s + 4], axis=1)
    yoy = (np.exp(np.clip(sum4 / 100.0, -1.5, 1.5)) - 1.0) * 100.0
    return yoy[0] if is_1d else yoy
