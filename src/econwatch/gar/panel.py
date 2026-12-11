"""Causal mixed-frequency warehouse loader & availability-clock slicer for GaR / EWS."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import duckdb
import numpy as np
import pandas as pd

from econwatch.forecasting.panel import (
    _to_qoq_saar,
    _to_yoy_pct,
    date_to_quarter_end,
    is_native_yoy,
)
from econwatch.gar import GAR_CORE_ISOS, LATE_GDP_ISOS

# Indicators loaded into the in-memory GaR warehouse cache
GAR_DOMESTIC_INDICATORS: tuple[str, ...] = (
    "GDP_REAL",
    "EQUITY_INDEX",
    "FX_SPOT_USD",
    "POLICY_RATE_DAILY",
    "POLICY_RATE",
    "YIELD_10Y",
    "YIELD_02Y",
    "RATE_3M_INTERBANK",
    "CPI_HEADLINE",
    "OECD_CLI",
    "PMI_MFG_SURVEY",
    "IND_PROD",
    "CREDIT_TO_GDP_GAP",
    "CREDIT_TO_GDP_RATIO",
    "PRIVATE_DSR",
    "PROPERTY_PRICES",
    "CURRENT_ACCOUNT_GDP",
    "REER",
)

GAR_COMMODITY_INDICATORS: tuple[str, ...] = (
    "COMM_BRENT",
    "COMM_COPPER",
    "COMM_GOLD",
)

GAR_GLOBAL_KEYS: tuple[str, ...] = (
    "US_BAA10Y",
    "US_AAA10Y",
    "US_VIX",
    "EM_VXEEM",
    "COMM_OVX",
    "COMM_GVZ",
    "ECB_CISS_EA20",
    "ECB_CISS_USA",
    "ECB_CISS_CHN",
    "ECB_CISS_GBR",
    "ECB_CISS_DEU",
    "ECB_CISS_FRA",
    "ECB_CISS_ITA",
    "ECB_CISS_ESP",
    "ECB_CISS_NLD",
    "ECB_SOVCISS_DEU",
    "ECB_SOVCISS_FRA",
    "ECB_SOVCISS_ITA",
    "ECB_SOVCISS_ESP",
    "ECB_SOVCISS_NLD",
    # Revising stress series (live display / optional ablation only)
    "OFR_FSI",
    "OFR_FSI_CREDIT",
    "OFR_FSI_US",
    "OFR_FSI_OAE",
    "OFR_FSI_EM",
    "US_NFCI",
    "US_NFCI_CREDIT",
    "US_STLFSI4",
    "US_GZ_SPREAD",
    "US_EBP",
    # Live display OAS (3Y rolling cap on FRED)
    "US_HY_OAS",
    "US_IG_OAS",
    "EA_HY_OAS",
    "EM_CORP_OAS",
)


@dataclass
class SeriesMeta:
    availability_rule: str
    gar_pub_lag_days: int
    revises_history: bool = False
    units: str = ""
    transform: str = ""
    frequency: str = "M"
    currency: str | None = None


@dataclass
class GarWarehouseCache:
    """In-memory snapshot of all domestic, curve, commodity, and global series for fast causal slicing."""

    economies: tuple[str, ...]
    country_names: dict[str, str]
    country_tiers: dict[str, str]
    country_regions: dict[str, str]
    # (iso3, indicator_code) -> Series indexed by pd.Timestamp
    domestic: dict[tuple[str, str], pd.Series]
    domestic_meta: dict[tuple[str, str], SeriesMeta]
    # (iso3, col_name) -> daily yield_curve_params Series ('y02', 'y10', 'slope_2s10s_bps')
    curves: dict[tuple[str, str], pd.Series]
    # indicator_code -> global commodity Series (COMM_BRENT, COMM_COPPER, COMM_GOLD)
    commodities: dict[str, pd.Series]
    # series_key -> global_observations Series
    globals_data: dict[str, pd.Series]
    globals_meta: dict[str, SeriesMeta]
    # Empirical lag floors computed from warehouse metadata
    empirical_ca_lag_days: dict[str, int] = field(default_factory=dict)
    as_of_max_date: date = field(default_factory=date.today)


def week_ending_friday(dt: date) -> date:
    """Map any calendar date to the Friday of its ISO trading week (Mon..Fri -> that Fri; Sat/Sun -> prev Fri)."""
    wd = dt.weekday()  # Mon=0 .. Fri=4, Sat=5, Sun=6
    if wd <= 4:
        return dt + timedelta(days=4 - wd)
    return dt - timedelta(days=wd - 4)


def week_of_quarter(dt: date) -> int:
    """Return 1-indexed week-of-quarter (1..13) for matching live & training origins."""
    q_start_month = ((dt.month - 1) // 3) * 3 + 1
    q_start = date(dt.year, q_start_month, 1)
    days_in = (dt - q_start).days
    return max(1, min(13, days_in // 7 + 1))


def quarter_week_date(q_end: date, woq: int) -> date:
    """Return the Friday corresponding to week-of-quarter `woq` (1..13) strictly inside `[q_start, q_end]`."""
    q_start_month = ((q_end.month - 1) // 3) * 3 + 1
    q_start = date(q_end.year, q_start_month, 1)
    # First Friday on or after q_start
    days_to_fri = (4 - q_start.weekday()) % 7
    first_fri = q_start + timedelta(days=days_to_fri)
    target = first_fri + timedelta(days=(max(1, min(13, woq)) - 1) * 7)
    # Clamp strictly to the last Friday <= q_end so the week never rolls into the next quarter
    last_fri = q_end - timedelta(days=(q_end.weekday() - 4) % 7)
    return min(target, last_fri)


def _effective_lag_days(
    iso3: str,
    indicator_code: str,
    meta: SeriesMeta | None,
    empirical_ca_lags: dict[str, int],
) -> int:
    """Resolve conservative publication lag in calendar days for causal backtest slicing."""
    if indicator_code == "GDP_REAL":
        return 95 if iso3 in LATE_GDP_ISOS else 65
    if indicator_code == "CURRENT_ACCOUNT_GDP":
        emp = empirical_ca_lags.get(iso3, 270)
        return max(emp, 180)
    if indicator_code in {"CREDIT_TO_GDP_GAP", "CREDIT_TO_GDP_RATIO", "PRIVATE_DSR", "PROPERTY_PRICES"}:
        return 165
    if meta is None:
        return 0
    if meta.availability_rule == "TRADING_DAY":
        return max(0, int(meta.gar_pub_lag_days))
    if meta.availability_rule == "MONTH_AVG_LAGGED":
        return max(45, int(meta.gar_pub_lag_days))
    return max(0, int(meta.gar_pub_lag_days))


def filter_series_as_of(
    s: pd.Series | None,
    as_of: date,
    lag_days: int = 0,
) -> pd.Series:
    """Strictly causal slice: keep observations where `obs_date + lag_days <= as_of`."""
    if s is None or s.empty:
        return pd.Series(dtype=float)
    cutoff = pd.Timestamp(as_of - timedelta(days=max(0, int(lag_days))))
    out = s.loc[s.index <= cutoff]
    return out.dropna()


def load_gar_warehouse_cache(
    conn: duckdb.DuckDBPyConnection,
    economies: tuple[str, ...] = GAR_CORE_ISOS,
) -> GarWarehouseCache:
    """Load all required series from DuckDB once into memory for fast, leak-free slicing."""
    iso_list = list(economies)
    # Always ensure USA, DEU, EA20 are available for cross-economy benchmarks (US CPI, Bund spread, Broad USD)
    fetch_isos = sorted(set(iso_list) | {"USA", "DEU", "EA20"})
    iso_sql = ",".join(f"'{c}'" for c in fetch_isos)
    ind_sql = ",".join(f"'{i}'" for i in GAR_DOMESTIC_INDICATORS)

    # 1. Country metadata
    c_df = conn.execute(
        f"""
        SELECT country_iso, name, tier, region
        FROM dim_countries
        WHERE country_iso IN ({iso_sql})
        """
    ).df()
    country_names = dict(zip(c_df["country_iso"], c_df["name"]))
    country_tiers = dict(zip(c_df["country_iso"], c_df["tier"]))
    country_regions = dict(zip(c_df["country_iso"], c_df["region"]))

    # 2. Selected series metadata (availability_rule & gar_pub_lag_days)
    m_df = conn.execute(
        f"""
        SELECT
            r.country_iso,
            r.indicator_code,
            COALESCE(r.availability_rule, i.availability_rule, 'PUBLISHED_LAG') AS availability_rule,
            COALESCE(r.gar_pub_lag_days, i.gar_pub_lag_days, r.expected_release_lag_days, 0) AS gar_pub_lag_days,
            r.units,
            r.transform,
            r.frequency,
            r.currency
        FROM v_selected_series s
        JOIN series_registry r ON s.series_uid = r.series_uid
        LEFT JOIN dim_indicators i ON r.indicator_code = i.indicator_code
        WHERE r.country_iso IN ({iso_sql})
          AND r.indicator_code IN ({ind_sql})
        """
    ).df()
    domestic_meta: dict[tuple[str, str], SeriesMeta] = {}
    for row in m_df.itertuples(index=False):
        domestic_meta[(row.country_iso, row.indicator_code)] = SeriesMeta(
            availability_rule=str(row.availability_rule),
            gar_pub_lag_days=int(row.gar_pub_lag_days or 0),
            revises_history=False,
            units=str(row.units or ""),
            transform=str(row.transform or ""),
            frequency=str(row.frequency or "M"),
            currency=str(row.currency) if row.currency else None,
        )

    # 3. Domestic gold observations
    obs_df = conn.execute(
        f"""
        SELECT country_iso, indicator_code, obs_date, value_canonical
        FROM v_gold_observations
        WHERE country_iso IN ({iso_sql})
          AND indicator_code IN ({ind_sql})
          AND obs_date >= '1988-01-01'
        ORDER BY country_iso, indicator_code, obs_date
        """
    ).df()
    domestic: dict[tuple[str, str], pd.Series] = {}
    max_obs_dt: date | None = None
    if not obs_df.empty:
        obs_df["obs_date"] = pd.to_datetime(obs_df["obs_date"])
        for (iso, ind), grp in obs_df.groupby(["country_iso", "indicator_code"], sort=False):
            s = pd.Series(grp["value_canonical"].to_numpy(dtype=float), index=grp["obs_date"])
            s = s[~s.index.duplicated(keep="last")].sort_index()
            domestic[(str(iso), str(ind))] = s
            if ind in {"EQUITY_INDEX", "FX_SPOT_USD"} and not s.empty:
                d_lat = s.index[-1].date()
                if max_obs_dt is None or d_lat > max_obs_dt:
                    max_obs_dt = d_lat

    # Empirical CURRENT_ACCOUNT_GDP lag from actual staleness relative to latest market date
    ref_today = max_obs_dt or date.today()
    empirical_ca_lag_days: dict[str, int] = {}
    for iso in fetch_isos:
        s_ca = domestic.get((iso, "CURRENT_ACCOUNT_GDP"))
        if s_ca is not None and not s_ca.empty:
            age = max(90, min(460, (ref_today - s_ca.index[-1].date()).days))
            empirical_ca_lag_days[iso] = age
        else:
            empirical_ca_lag_days[iso] = 270

    # 4. Daily yield curves (including EA20_ALL for EA20 instrument purity!)
    yc_isos = sorted(set(fetch_isos) | {"EA20_ALL"})
    yc_sql = ",".join(f"'{c}'" for c in yc_isos)
    yc_df = conn.execute(
        f"""
        SELECT country_iso, obs_date, y02, y10, slope_2s10s_bps
        FROM yield_curve_params
        WHERE country_iso IN ({yc_sql})
          AND curve_type = 'NOMINAL_ZERO'
          AND obs_date >= '1990-01-01'
        ORDER BY country_iso, obs_date
        """
    ).df()
    curves: dict[tuple[str, str], pd.Series] = {}
    if not yc_df.empty:
        yc_df["obs_date"] = pd.to_datetime(yc_df["obs_date"])
        for iso, grp in yc_df.groupby("country_iso", sort=False):
            g = grp.drop_duplicates(subset=["obs_date"], keep="last").set_index("obs_date").sort_index()
            for col in ("y02", "y10", "slope_2s10s_bps"):
                s = pd.to_numeric(g[col], errors="coerce").dropna()
                if not s.empty:
                    curves[(str(iso), col)] = s

    # 5. Global daily commodities (from v_gold_observations)
    comm_sql = ",".join(f"'{i}'" for i in GAR_COMMODITY_INDICATORS)
    comm_df = conn.execute(
        f"""
        SELECT indicator_code, obs_date, value_canonical
        FROM v_gold_observations
        WHERE indicator_code IN ({comm_sql})
          AND obs_date >= '1990-01-01'
        ORDER BY indicator_code, obs_date
        """
    ).df()
    commodities: dict[str, pd.Series] = {}
    if not comm_df.empty:
        comm_df["obs_date"] = pd.to_datetime(comm_df["obs_date"])
        for ind, grp in comm_df.groupby("indicator_code", sort=False):
            s = pd.Series(grp["value_canonical"].to_numpy(dtype=float), index=grp["obs_date"])
            commodities[str(ind)] = s[~s.index.duplicated(keep="last")].sort_index()

    # 6. Global financial stress series & metadata
    g_sql = ",".join(f"'{k}'" for k in GAR_GLOBAL_KEYS)
    gm_df = conn.execute(
        f"""
        SELECT
            series_key,
            COALESCE(availability_rule, CASE WHEN write_mode = 'full_replace' THEN 'REVISING_INDEX' ELSE 'TRADING_DAY' END) AS availability_rule,
            COALESCE(gar_pub_lag_days, 0) AS gar_pub_lag_days,
            COALESCE(revises_history, write_mode = 'full_replace') AS revises_history,
            frequency,
            units
        FROM global_series
        WHERE series_key IN ({g_sql})
        """
    ).df()
    globals_meta: dict[str, SeriesMeta] = {}
    for row in gm_df.itertuples(index=False):
        globals_meta[str(row.series_key)] = SeriesMeta(
            availability_rule=str(row.availability_rule),
            gar_pub_lag_days=int(row.gar_pub_lag_days or 0),
            revises_history=bool(row.revises_history),
            units=str(row.units or ""),
            frequency=str(row.frequency or "D"),
        )

    go_df = conn.execute(
        f"""
        SELECT series_key, obs_date, value
        FROM global_observations
        WHERE series_key IN ({g_sql})
          AND obs_date >= '1986-01-01'
        ORDER BY series_key, obs_date
        """
    ).df()
    globals_data: dict[str, pd.Series] = {}
    if not go_df.empty:
        go_df["obs_date"] = pd.to_datetime(go_df["obs_date"])
        for key, grp in go_df.groupby("series_key", sort=False):
            s = pd.Series(grp["value"].to_numpy(dtype=float), index=grp["obs_date"])
            globals_data[str(key)] = s[~s.index.duplicated(keep="last")].sort_index()

    return GarWarehouseCache(
        economies=tuple(economies),
        country_names=country_names,
        country_tiers=country_tiers,
        country_regions=country_regions,
        domestic=domestic,
        domestic_meta=domestic_meta,
        curves=curves,
        commodities=commodities,
        globals_data=globals_data,
        globals_meta=globals_meta,
        empirical_ca_lag_days=empirical_ca_lag_days,
        as_of_max_date=ref_today,
    )


def get_gdp_growth_series(
    cache: GarWarehouseCache,
    iso3: str,
    as_of: date | None = None,
) -> tuple[pd.Series, pd.Series, bool]:
    """Return `(gdp_qoq_saar, gdp_yoy, native_yoy_flag)` on quarter-end timestamps, strictly as-of `as_of`."""
    meta = cache.domestic_meta.get((iso3, "GDP_REAL"))
    s_raw = cache.domestic.get((iso3, "GDP_REAL"))
    if s_raw is None or s_raw.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float), False

    if as_of is not None:
        lag = _effective_lag_days(iso3, "GDP_REAL", meta, cache.empirical_ca_lag_days)
        s_raw = filter_series_as_of(s_raw, as_of, lag_days=lag)
    if s_raw.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float), False

    # Align to exact quarter-end timestamps
    s_q = s_raw.copy()
    s_q.index = pd.DatetimeIndex([pd.Timestamp(date_to_quarter_end(d.date())) for d in s_q.index])
    s_q = s_q[~s_q.index.duplicated(keep="last")].sort_index()

    native_yoy = bool(meta and is_native_yoy(meta.units, meta.transform))
    if native_yoy:
        # Native YoY series (e.g. CHN): never fabricate QoQ SAAR
        return pd.Series(dtype=float), s_q.astype(float), True

    # Build regular quarterly index so shift(1)/shift(4) never span missing quarters
    full_q = pd.date_range(s_q.index[0], s_q.index[-1], freq="QE")
    s_reg = s_q.reindex(full_q)
    qoq_saar = _to_qoq_saar(s_reg).dropna()
    yoy = _to_yoy_pct(s_reg, 4).dropna()
    return qoq_saar, yoy, False


def get_domestic_as_of(
    cache: GarWarehouseCache,
    iso3: str,
    indicator_code: str,
    as_of: date,
) -> pd.Series:
    meta = cache.domestic_meta.get((iso3, indicator_code))
    lag = _effective_lag_days(iso3, indicator_code, meta, cache.empirical_ca_lag_days)
    return filter_series_as_of(cache.domestic.get((iso3, indicator_code)), as_of, lag_days=lag)


def get_global_as_of(
    cache: GarWarehouseCache,
    series_key: str,
    as_of: date,
    *,
    allow_revising: bool = False,
) -> pd.Series:
    meta = cache.globals_meta.get(series_key)
    if meta is not None and meta.revises_history and not allow_revising:
        return pd.Series(dtype=float)
    lag = meta.gar_pub_lag_days if meta is not None else 0
    return filter_series_as_of(cache.globals_data.get(series_key), as_of, lag_days=lag)


def get_activity_momentum_as_of(
    cache: GarWarehouseCache,
    iso3: str,
    as_of: date,
) -> pd.Series:
    """Build strictly causal activity/survey momentum series (`OECD_CLI`, `PMI_MFG_SURVEY`, `IND_PROD`).

    Each leg is standardized causally on its monthly `obs_date` and then stamped onto its exact
    publication availability date (`obs_date + gar_pub_lag_days`), guaranteeing zero publication-lag
    lookahead at both historical `w(s)` and live `as_of` timestamps.
    """
    legs: list[pd.Series] = []
    for ind, mode in (("OECD_CLI", "level"), ("PMI_MFG_SURVEY", "level"), ("IND_PROD", "yoy")):
        meta = cache.domestic_meta.get((iso3, ind))
        lag = _effective_lag_days(iso3, ind, meta, cache.empirical_ca_lag_days)
        s = get_domestic_as_of(cache, iso3, ind, as_of)
        if len(s) < 24:
            continue
        sm = s.resample("ME").last().dropna()
        if mode == "yoy":
            sm = _to_yoy_pct(sm.asfreq("ME"), 12).dropna()
        if len(sm) < 24:
            continue
        # Strictly causal expanding/15Y rolling median/MAD standardization
        z = causal_robust_zscore(sm, min_periods=24, max_window=180, clip=4.0)
        if not z.empty:
            z_avail = z.copy()
            z_avail.index = z_avail.index + pd.Timedelta(days=lag)
            z_avail = z_avail.loc[z_avail.index <= pd.Timestamp(as_of)]
            if not z_avail.empty:
                legs.append(z_avail.rename(ind))
    if not legs:
        return pd.Series(dtype=float)
    # Align legs on union of publication dates, carrying each leg forward at most 1 release cycle (~65d)
    union_idx = legs[0].index
    for lg in legs[1:]:
        union_idx = union_idx.union(lg.index)
    union_idx = union_idx.sort_values()
    aligned = [lg.reindex(union_idx, method="ffill", tolerance=pd.Timedelta(days=65)) for lg in legs]
    df = pd.concat(aligned, axis=1)
    return df.mean(axis=1).dropna()


def causal_robust_zscore(
    s: pd.Series,
    *,
    min_periods: int,
    max_window: int,
    clip: float = 4.5,
    sigma_floor: float = 1e-4,
) -> pd.Series:
    """Strictly causal rolling median / 1.4826*MAD standardization using ONLY `tau <= t`.

    Guarantees zero lookahead: perturbing any observation after index `t` changes `z[:t+1]` by exactly 0.0.
    """
    clean = s.dropna().astype(float)
    n = len(clean)
    if n < min_periods:
        return pd.Series(dtype=float)

    vals = clean.to_numpy(dtype=float)
    out = np.full(n, np.nan, dtype=float)
    for i in range(min_periods - 1, n):
        lo = max(0, i - max_window + 1)
        win = vals[lo : i + 1]
        med = float(np.median(win))
        mad = float(np.median(np.abs(win - med))) * 1.4826
        scale = max(mad, sigma_floor)
        if mad < sigma_floor:
            # Fallback to causal IQR/1.349 or SD if MAD collapses on step-wise series (e.g., policy rates)
            iqr_s = float(np.percentile(win, 75) - np.percentile(win, 25)) / 1.349
            sd = float(np.std(win, ddof=1)) if len(win) > 2 else 0.0
            scale = max(iqr_s, sd, sigma_floor)
        out[i] = float(np.clip((vals[i] - med) / scale, -clip, clip))
    return pd.Series(out, index=clean.index).dropna()
