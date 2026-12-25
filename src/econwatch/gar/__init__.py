"""High-Frequency Growth-at-Risk (GaR) & Early Warning System (EWS) engine."""

from __future__ import annotations

GAR_G10_ISOS: tuple[str, ...] = (
    "USA", "EA20", "DEU", "FRA", "ITA", "GBR", "JPN",
    "CAN", "AUS", "CHE", "SWE", "NOR", "NZL",
)

GAR_G20_NON_G10_ISOS: tuple[str, ...] = (
    "CHN", "IND", "BRA", "KOR", "MEX",
    "IDN", "SAU", "TUR", "ARG", "ZAF",
)

GAR_CORE_ISOS: tuple[str, ...] = GAR_G10_ISOS + GAR_G20_NON_G10_ISOS

GAR_EXTENDED_EXTRA_ISOS: tuple[str, ...] = ("ESP", "NLD", "POL", "TWN")
GAR_EXTENDED_ISOS: tuple[str, ...] = GAR_CORE_ISOS + GAR_EXTENDED_EXTRA_ISOS

# 8 full-window daily curve economies (zero splicing needed across 2007-2026)
FULL_WINDOW_CURVE_ISOS: frozenset[str] = frozenset(
    {"USA", "CAN", "GBR", "JPN", "CHE", "DEU", "EA20", "FRA"}
)

# Economies with domestic ECB CISS / SovCISS daily systemic stress
CISS_ISOS: frozenset[str] = frozenset({"EA20", "DEU", "FRA", "ITA", "GBR", "CHN", "ESP", "NLD"})
SOVCISS_ISOS: frozenset[str] = frozenset({"DEU", "FRA", "ITA", "ESP", "NLD"})

# Late GDP publishers (observed >72d lag in warehouse; 95d backtest lag)
LATE_GDP_ISOS: frozenset[str] = frozenset({"NOR", "NZL", "TUR", "ARG"})

# Economies whose EQUITY_INDEX is a USD-denominated country ETF (deflate by US CPI)
USD_ETF_EQUITY_ISOS: frozenset[str] = frozenset({"ZAF", "SAU", "ARG", "THA"})

# Hard USD-pegged currencies: exclude bilateral FX_SPOT_USD quote jitter from FCI vol & external legs
PEGGED_USD_ISOS: frozenset[str] = frozenset({"SAU", "ARE", "HKG"})

# High-inflation economies requiring symmetric log compression on nominal short-rate changes
HIGH_INFL_RATE_ISOS: frozenset[str] = frozenset({"ARG", "TUR"})

# Commodity terms-of-trade net-export sensitivity (+1 = net exporter benefits from higher price;
# -1 = net importer hurt by higher price). Sign is negated in FCI (+ = tighter conditions).
COMMODITY_TOT_WEIGHTS: dict[str, tuple[float, float, float]] = {
    # (Brent, Copper, Gold)
    "AUS": (0.15, 0.55, 0.30),
    "CAN": (0.70, 0.15, 0.15),
    "NOR": (0.90, 0.05, 0.05),
    "SAU": (1.00, 0.00, 0.00),
    "BRA": (0.35, 0.40, 0.25),
    "ZAF": (-0.25, 0.35, 0.65),
    "IDN": (0.20, 0.55, 0.25),
    "MEX": (0.45, 0.30, 0.25),
    "ARG": (0.20, 0.30, 0.20),
    "NZL": (-0.30, 0.20, 0.10),
    "USA": (0.10, 0.00, 0.00),
    "EA20": (-0.70, -0.30, 0.00),
    "DEU": (-0.65, -0.35, 0.00),
    "FRA": (-0.70, -0.30, 0.00),
    "ITA": (-0.70, -0.30, 0.00),
    "GBR": (-0.45, -0.25, 0.00),
    "JPN": (-0.75, -0.25, 0.00),
    "CHE": (-0.50, -0.25, 0.00),
    "SWE": (-0.50, -0.25, 0.00),
    "CHN": (-0.55, -0.45, 0.00),
    "IND": (-0.80, -0.20, 0.00),
    "KOR": (-0.70, -0.30, 0.00),
    "TUR": (-0.80, -0.20, 0.00),
    "ESP": (-0.70, -0.30, 0.00),
    "NLD": (-0.65, -0.35, 0.00),
    "POL": (-0.65, -0.35, 0.00),
    "TWN": (-0.70, -0.30, 0.00),
}

FCI_BLOCK_WEIGHTS: dict[str, float] = {
    "rates_short": 0.18,
    "term_curve": 0.17,
    "credit_stress": 0.25,
    "equity_price": 0.18,
    "market_vol": 0.12,
    "external_fx": 0.10,
}

EWS_PILLAR_WEIGHTS: dict[str, float] = {
    "credit_boom": 0.35,
    "housing_val": 0.25,
    "external_deficit": 0.20,
    "reer_overval": 0.20,
}

GAR_TAUS: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90)
GAR_BENCH_TAUS: tuple[float, ...] = (0.05, 0.10, 0.50)

# Live publication gate (separate from backtest pooled minimum)
LIVE_MIN_TRAIN_PAIRS = 60
LIVE_MIN_FCI_COVERAGE = 0.70
BACKTEST_MIN_POOLED_PAIRS = 400
BACKTEST_MIN_COUNTRY_PAIRS = 24
