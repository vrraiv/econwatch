"""Mixed-frequency macro & yield-curve panel assembly and stationarity transformations."""

from __future__ import annotations

import calendar
from dataclasses import dataclass, field
from datetime import date

import duckdb
import numpy as np
import pandas as pd


def quarter_end_date(year: int, quarter: int) -> date:
    month = quarter * 3
    return date(year, month, calendar.monthrange(year, month)[1])


def date_to_quarter_end(dt: date) -> date:
    q = (dt.month - 1) // 3 + 1
    return quarter_end_date(dt.year, q)


def add_quarters(q_end: date, steps: int) -> date:
    q0 = (q_end.month - 1) // 3
    total_q = q_end.year * 4 + q0 + steps
    yr, q_rem = divmod(total_q, 4)
    return quarter_end_date(yr, q_rem + 1)


def quarter_diff(later: date, earlier: date) -> int:
    """Return exact integer quarter difference (later - earlier)."""
    return (later.year * 4 + (later.month - 1) // 3) - (
        earlier.year * 4 + (earlier.month - 1) // 3
    )


def quarter_label(q_end: date) -> str:
    q = (q_end.month - 1) // 3 + 1
    return f"{q_end.year}-Q{q}"


def _to_yoy_pct(s: pd.Series, periods: int) -> pd.Series:
    return (s / s.shift(periods) - 1.0) * 100.0


def _to_qoq_saar(s: pd.Series) -> pd.Series:
    ratio = s / s.shift(1)
    return (np.power(ratio.where(ratio > 0), 4.0) - 1.0) * 100.0


def _to_log_diff_pct(s: pd.Series, periods: int = 1) -> pd.Series:
    ratio = s / s.shift(periods)
    return np.log(ratio.where(ratio > 0)) * 100.0


FIXED_DL_TAU = 1.65  # Fixed Diebold-Li (2006) decay constant in years (~lambda=0.0505/mo)
# Major oil/energy exporters receive Brent Crude (`USA.COMM_BRENT`) in their monthly DFM panel
OIL_EXPORTER_DFM_ISOS: frozenset[str] = frozenset(
    {"SAU", "NOR", "CAN", "BRA", "MEX", "COL", "ARE", "NGA"}
)
# Hard USD-pegged currencies: ignore Yahoo bilateral FX_SPOT_USD quote jitter in macro panels
PEGGED_USD_ISOS: frozenset[str] = frozenset({"SAU", "ARE", "HKG"})


def fit_fixed_tau_diebold_li(
    tenors: np.ndarray,
    yields: np.ndarray,
    *,
    tau: float = FIXED_DL_TAU,
) -> tuple[float, float, float]:
    """Closed-form OLS projection onto fixed-tau Diebold-Li [Level, Slope, Curvature] factors.

    Because `tau` is held strictly constant across all time periods t, the resulting factors
    (L_t, S_t, C_t) are directly comparable over time and free of tau1~tau2 Svensson collinearity.
    """
    m = np.asarray(tenors, dtype=float)
    y = np.asarray(yields, dtype=float)
    x = np.maximum(m / tau, 1e-6)
    l1 = np.ones_like(x)
    l2 = (1.0 - np.exp(-x)) / x
    l3 = l2 - np.exp(-x)

    if len(m) >= 3:
        Phi = np.column_stack([l1, l2, l3])
        # Tiny ridge on curvature for numerical stability when only 3 maturities are observed
        reg = np.diag([0.0, 1e-5, 1e-4])
        beta = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ y)
        return float(beta[0]), float(beta[1]), float(beta[2])
    Phi2 = np.column_stack([l1, l2])
    beta2 = np.linalg.solve(Phi2.T @ Phi2 + np.diag([0.0, 1e-5]), Phi2.T @ y)
    return float(beta2[0]), float(beta2[1]), 0.0


def eval_fixed_tau_diebold_li(
    tenors: np.ndarray | list[float],
    level: float,
    slope: float,
    curv: float,
    *,
    tau: float = FIXED_DL_TAU,
) -> np.ndarray:
    """Evaluate zero-coupon yields at `tenors` from fixed-tau Diebold-Li factors."""
    m = np.asarray(tenors, dtype=float)
    x = np.maximum(m / tau, 1e-6)
    l2 = (1.0 - np.exp(-x)) / x
    l3 = l2 - np.exp(-x)
    return level + slope * l2 + curv * l3


def is_native_yoy(units: str | None, transform: str | None) -> bool:
    """Return True when a series is stored natively as a YoY % growth rate rather than a level/index."""
    return (transform == "LEVEL") and (units in {"PCT", "PCT_YOY"})


@dataclass
class CountryForecastPanel:
    """Clean aligned monthly, quarterly, expenditure, and Svensson-curve matrices for one economy."""

    country_iso: str
    as_of_date: date
    # Quarterly endogenous core DataFrame indexed by pandas Timestamp (quarter-end)
    # Columns include: GDP_YOY, CPI_YOY, CORE_CPI_YOY, UNEMP, POLICY_RATE, YIELD_10Y, YIELD_02Y,
    # SLOPE_2S10S, EQUITY_YOY, CLI, HY_OAS, BETA0, BETA1, BETA2, BETA3, TAU1, TAU2
    quarterly_core: pd.DataFrame
    # Quarterly real GDP expenditure levels (chained volume) & YoY growth rates
    gdp_components_level: pd.DataFrame
    gdp_components_yoy: pd.DataFrame
    # Monthly standardized indicators DataFrame indexed by month-end Timestamp (ragged edge preserved!)
    monthly_indicators: pd.DataFrame
    # Latest Svensson decay constants (tau1, tau2) & beta3 for DNS reconstruction
    latest_curve_meta: dict[str, float] = field(default_factory=dict)
    # True when GDP_REAL is published natively as YoY % (e.g. CHN OECD, TWN DGBAS) with no SA level/QoQ
    gdp_is_native_yoy: bool = False
    # Latest complete quarter-end date per quarterly_core column (ragged-edge & staleness calendar)
    complete_through: dict[str, date] = field(default_factory=dict)
    # Observed month counts (1..3) per quarter-end date for monthly-averaged quarterly macro columns
    months_observed: dict[str, dict[date, int]] = field(default_factory=dict)
    # Monthly target-scale series for monthly-averaged macro targets (CPI_YOY, CORE_CPI_YOY, UNEMP)
    partial_monthly_targets: dict[str, pd.Series] = field(default_factory=dict)


def _fetch_series_map(
    conn: duckdb.DuckDBPyConnection,
    country_iso: str,
    indicator_codes: list[str],
    *,
    as_of: date | None = None,
) -> dict[str, tuple[str, str, str, pd.Series]]:
    """Fetch canonical Gold observations -> {indicator_code: (frequency, units, transform, pd.Series)}."""
    ph = ",".join(["?"] * len(indicator_codes))
    params: list[object] = [country_iso, *indicator_codes]
    as_of_clause = ""
    if as_of is not None:
        as_of_clause = "AND o.obs_date <= ?"
        params.append(as_of)
    rows = conn.execute(
        f"""
        SELECT o.indicator_code, o.frequency, o.units, r.transform, o.obs_date, o.value_canonical
        FROM v_gold_observations o
        JOIN series_registry r ON o.series_uid = r.series_uid
        WHERE o.country_iso = ?
          AND o.indicator_code IN ({ph})
          {as_of_clause}
        ORDER BY o.indicator_code, o.obs_date ASC
        """,
        params,
    ).fetchall()

    grouped: dict[str, tuple[str, str, str, list[pd.Timestamp], list[float]]] = {}
    for code, freq, units, transform, dt, val in rows:
        entry = grouped.get(code)
        if entry is None:
            entry = (freq, units, transform, [], [])
            grouped[code] = entry
        entry[3].append(pd.Timestamp(dt))
        entry[4].append(float(val))

    out: dict[str, tuple[str, str, str, pd.Series]] = {}
    for code, (freq, units, transform, dts, vals) in grouped.items():
        s = pd.Series(vals, index=pd.DatetimeIndex(dts), name=code, dtype=float)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        out[code] = (freq, units, transform, s)
    return out


def _resample_to_quarter_end(s: pd.Series, how: str = "mean") -> pd.Series:
    if s.empty:
        return s
    if how == "last":
        return s.resample("QE").last()
    return s.resample("QE").mean()


def _resample_to_month_end(s: pd.Series, how: str = "mean") -> pd.Series:
    if s.empty:
        return s
    if how == "last":
        return s.resample("ME").last()
    return s.resample("ME").mean()


def _resample_complete_quarter(
    s: pd.Series,
    freq: str,
    how: str = "mean",
) -> tuple[pd.Series, dict[date, int]]:
    """Aggregate to quarter-end, setting only incomplete trailing monthly quarters (<3 months) to NaN.

    Interior single-month reporting gaps (e.g. a 1-month shutdown omission) are linearly interpolated
    on the month-end index before counting so a 1-month historical hole never poisons both that quarter
    and the same quarter a year later in YoY growth calculations.
    """
    if s.empty:
        return s, {}
    if freq == "M":
        s_m = _resample_to_month_end(s, how)
        s_m = s_m.interpolate(limit=1, limit_area="inside")
        counts = s_m.resample("QE").count()
        q_vals = s_m.resample("QE").last() if how == "last" else s_m.resample("QE").mean()
        q_vals = q_vals.where(counts >= 3)
        m_obs = {ts.date(): int(cnt) for ts, cnt in counts.items() if int(cnt) > 0}
        return q_vals, m_obs
    q_vals = _resample_to_quarter_end(s, how)
    m_obs = {ts.date(): 3 for ts, val in q_vals.items() if pd.notna(val)}
    return q_vals, m_obs


def build_country_panel(
    conn: duckdb.DuckDBPyConnection,
    country_iso: str,
    *,
    min_year: int = 2000,
    as_of: date | None = None,
) -> CountryForecastPanel:
    """Assemble aligned quarterly core, GDP expenditure components, monthly ragged-edge, and DNS curve panels.

    Note: `as_of` acts as an observation-date clock cutoff (`obs_date <= as_of`), not a historical
    ALFRED vintage filter.
    """
    needed_codes = [
        "GDP_REAL",
        "GDP_CONSUMPTION_REAL",
        "GDP_GFCF_REAL",
        "GDP_INV_RESIDENTIAL_REAL",
        "GDP_INV_NONRES_REAL",
        "GDP_GROSS_CAP_FORM_REAL",
        "GDP_INVENTORIES_REAL",
        "GDP_GOVT_REAL",
        "GDP_EXPORTS_REAL",
        "GDP_IMPORTS_REAL",
        "IND_PROD",
        "RETAIL_SALES",
        "CONSTRUCTION_OUTPUT",
        "HOUSING_STARTS_PERMITS",
        "PROPERTY_PRICES",
        "EXPORTS_GOODS",
        "IMPORTS_GOODS",
        "CPI_HEADLINE",
        "CPI_CORE",
        "WAGES_HOURLY",
        "UNEMPLOYMENT_RATE",
        "EMPLOYMENT_PAYROLLS",
        "OECD_CLI",
        "BUSINESS_CONFIDENCE",
        "CONSUMER_CONFIDENCE",
        "PMI_MFG_SURVEY",
        "POLICY_RATE",
        "MONEY_SUPPLY_BROAD",
        "YIELD_02Y",
        "YIELD_10Y",
        "CREDIT_SPREAD_HY",
        "FX_SPOT_USD",
        "EQUITY_INDEX",
    ]
    smap = _fetch_series_map(conn, country_iso, needed_codes, as_of=as_of)
    min_ts = pd.Timestamp(f"{min_year}-01-01")

    # 1. Quarterly Macro Core
    q_cols: dict[str, pd.Series] = {}
    months_observed: dict[str, dict[date, int]] = {}
    partial_monthly_targets: dict[str, pd.Series] = {}
    gdp_native_yoy = False

    if "GDP_REAL" in smap:
        gdp_freq, gdp_units, gdp_transform, s_gdp = smap["GDP_REAL"]
        s_gdp_q, gdp_m_obs = _resample_complete_quarter(s_gdp, gdp_freq, "last")
        if is_native_yoy(gdp_units, gdp_transform):
            # Native quarterly YoY % (e.g. CHN OECD, TWN DGBAS): emit GDP_YOY only so downstream
            # models never fabricate QoQ SAAR, double-smooth YoY, or misapply Mariano-Murasawa tent weights.
            gdp_native_yoy = True
            q_cols["GDP_YOY"] = s_gdp_q
            months_observed["GDP_YOY"] = gdp_m_obs
        else:
            q_cols["GDP_LEVEL"] = s_gdp_q
            q_cols["GDP_YOY"] = _to_yoy_pct(s_gdp_q, 4)
            q_cols["GDP_QOQ_SAAR"] = _to_qoq_saar(s_gdp_q)
            q_cols["GDP_QOQ_LOG"] = _to_log_diff_pct(s_gdp_q, 1)
            for gc in ("GDP_LEVEL", "GDP_YOY", "GDP_QOQ_SAAR", "GDP_QOQ_LOG"):
                months_observed[gc] = gdp_m_obs

    for key, out_col in [("CPI_HEADLINE", "CPI_YOY"), ("CPI_CORE", "CORE_CPI_YOY")]:
        if key in smap:
            cpi_freq, cpi_units, cpi_transform, s_raw = smap[key]
            native_yoy = is_native_yoy(cpi_units, cpi_transform)
            if cpi_freq == "M":
                s_m = _resample_to_month_end(s_raw, "mean").interpolate(limit=1, limit_area="inside")
                s_m_yoy = s_m if native_yoy else _to_yoy_pct(s_m, 12)
                s_m_yoy = s_m_yoy[s_m_yoy.index >= min_ts].dropna()
                if not s_m_yoy.empty:
                    partial_monthly_targets[out_col] = s_m_yoy
            s_q, c_m_obs = _resample_complete_quarter(s_raw, cpi_freq, "mean")
            q_cols[out_col] = s_q if native_yoy else _to_yoy_pct(s_q, 4)
            months_observed[out_col] = c_m_obs

    if "CORE_CPI_YOY" not in q_cols and "CPI_YOY" in q_cols:
        q_cols["CORE_CPI_YOY"] = q_cols["CPI_YOY"].copy()
        if "CPI_YOY" in months_observed:
            months_observed["CORE_CPI_YOY"] = dict(months_observed["CPI_YOY"])
        if "CPI_YOY" in partial_monthly_targets:
            partial_monthly_targets["CORE_CPI_YOY"] = partial_monthly_targets["CPI_YOY"].copy()

    if "UNEMPLOYMENT_RATE" in smap:
        u_freq, _, _, s_u = smap["UNEMPLOYMENT_RATE"]
        if u_freq == "M":
            s_m_u = _resample_to_month_end(s_u, "mean").interpolate(limit=1, limit_area="inside")
            s_m_u = s_m_u[s_m_u.index >= min_ts].dropna()
            if not s_m_u.empty:
                partial_monthly_targets["UNEMP"] = s_m_u
        s_q_u, u_m_obs = _resample_complete_quarter(s_u, u_freq, "mean")
        q_cols["UNEMP"] = s_q_u
        months_observed["UNEMP"] = u_m_obs

    if "POLICY_RATE" in smap:
        q_cols["POLICY_RATE"] = _resample_to_quarter_end(smap["POLICY_RATE"][3], "last")

    if "YIELD_10Y" in smap:
        q_cols["YIELD_10Y"] = _resample_to_quarter_end(smap["YIELD_10Y"][3], "mean")

    if "YIELD_02Y" in smap:
        q_cols["YIELD_02Y"] = _resample_to_quarter_end(smap["YIELD_02Y"][3], "mean")

    if "CREDIT_SPREAD_HY" in smap:
        q_cols["HY_OAS"] = _resample_to_quarter_end(smap["CREDIT_SPREAD_HY"][3], "mean")

    if "EQUITY_INDEX" in smap:
        eq_q = _resample_to_quarter_end(smap["EQUITY_INDEX"][3], "last")
        q_cols["EQUITY_YOY"] = _to_yoy_pct(eq_q, 4)

    if "FX_SPOT_USD" in smap and country_iso not in PEGGED_USD_ISOS:
        fx_q = _resample_to_quarter_end(smap["FX_SPOT_USD"][3], "mean")
        q_cols["FX_YOY"] = _to_yoy_pct(fx_q, 4)

    # Keep plain quarter means for predictor-only monthly indicators (CLI, IND_PROD) so LP
    # never lags behind a fresh GDP release waiting for the 3rd month of CLI/IP.
    if "OECD_CLI" in smap:
        q_cols["CLI"] = _resample_to_quarter_end(smap["OECD_CLI"][3], "mean")

    if "IND_PROD" in smap:
        ip_q = _resample_to_quarter_end(smap["IND_PROD"][3], "mean")
        q_cols["IND_PROD_YOY"] = _to_yoy_pct(ip_q, 4)

    # 2. Integrate Official / Fitted Yield Curve Parameters (Svensson beta0, beta1, beta2, y02, y10, y30)
    yc_params: list[object] = [country_iso]
    yc_as_of_clause = ""
    if as_of is not None:
        yc_as_of_clause = "AND obs_date <= ?"
        yc_params.append(as_of)
    yc_rows = conn.execute(
        f"""
        SELECT obs_date, beta0, beta1, beta2, beta3, tau1, tau2, y02, y05, y10, y30
        FROM yield_curve_params
        WHERE country_iso = ?
          AND curve_type = 'NOMINAL_ZERO'
          AND beta0 IS NOT NULL
          {yc_as_of_clause}
        ORDER BY obs_date ASC
        """,
        yc_params,
    ).fetchall()

    latest_curve_meta: dict[str, float] = {}
    if yc_rows:
        yc_df = pd.DataFrame(
            yc_rows,
            columns=[
                "obs_date",
                "BETA0",
                "BETA1",
                "BETA2",
                "BETA3",
                "TAU1",
                "TAU2",
                "YC_Y02",
                "YC_Y05",
                "YC_Y10",
                "YC_Y30",
            ],
        )
        yc_df["obs_date"] = pd.to_datetime(yc_df["obs_date"])
        yc_df = yc_df.set_index("obs_date").sort_index()
        yc_q = yc_df.resample("QE").mean()
        for col in ["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2", "YC_Y02", "YC_Y05", "YC_Y10", "YC_Y30"]:
            if yc_q[col].notna().any():
                q_cols[col] = yc_q[col]

        # Backfill/extend YIELD_10Y and YIELD_02Y with official zero-coupon curves where fresher
        if "YC_Y10" in q_cols:
            q_cols["YIELD_10Y"] = (
                q_cols["YC_Y10"].combine_first(q_cols["YIELD_10Y"])
                if "YIELD_10Y" in q_cols
                else q_cols["YC_Y10"]
            )
        if "YC_Y02" in q_cols:
            q_cols["YIELD_02Y"] = (
                q_cols["YC_Y02"].combine_first(q_cols["YIELD_02Y"])
                if "YIELD_02Y" in q_cols
                else q_cols["YC_Y02"]
            )

        # Refit time-consistent fixed-tau Diebold-Li [DL_LEVEL, DL_SLOPE, DL_CURV] on ONE fixed
        # tenor set per economy across all quarters so factor definitions never jump when 30Y appears!
        dl_l: dict[pd.Timestamp, float] = {}
        dl_s: dict[pd.Timestamp, float] = {}
        dl_c: dict[pd.Timestamp, float] = {}
        tenor_col_pairs = [("YC_Y02", 2.0), ("YC_Y05", 5.0), ("YC_Y10", 10.0), ("YC_Y30", 30.0)]
        # Choose largest tenor set present in >= 75% of curve quarters
        base_n = max(int(yc_q["YC_Y10"].notna().sum()) if "YC_Y10" in yc_q.columns else 0, 1)
        fixed_pairs = [
            (cname, mat_yr)
            for cname, mat_yr in tenor_col_pairs
            if cname in yc_q.columns and int(yc_q[cname].notna().sum()) >= max(18, int(0.75 * base_n))
        ]
        fixed_cols: list[str] = []
        if len(fixed_pairs) >= 2:
            fixed_t = np.array([m for _, m in fixed_pairs], dtype=float)
            fixed_cols = [c for c, _ in fixed_pairs]
            yc_complete = yc_q[fixed_cols].dropna()
            for ts_q, qrow in yc_complete.iterrows():
                pts_y = np.array([float(qrow[c]) for c in fixed_cols], dtype=float)
                lv, sl, cv = fit_fixed_tau_diebold_li(fixed_t, pts_y)
                dl_l[ts_q] = lv
                dl_s[ts_q] = sl
                dl_c[ts_q] = cv
        if dl_l:
            q_cols["DL_LEVEL"] = pd.Series(dl_l).sort_index()
            q_cols["DL_SLOPE"] = pd.Series(dl_s).sort_index()
            q_cols["DL_CURV"] = pd.Series(dl_c).sort_index()

        last_valid = yc_df.dropna(subset=["BETA0", "BETA1", "BETA2", "TAU1"]).tail(1)
        if not last_valid.empty:
            r0 = last_valid.iloc[0]
            latest_curve_meta = {
                "beta3": float(r0["BETA3"]) if pd.notna(r0["BETA3"]) else 0.0,
                "tau1": FIXED_DL_TAU,
                "tau2": float(r0["TAU2"]) if pd.notna(r0["TAU2"]) else 6.0,
                "has_30y": 1.0 if "YC_Y30" in fixed_cols else 0.0,
            }

    if "YIELD_10Y" in q_cols and "YIELD_02Y" in q_cols:
        q_cols["SLOPE_2S10S"] = q_cols["YIELD_10Y"] - q_cols["YIELD_02Y"]

    quarterly_core = pd.DataFrame(q_cols).sort_index() if q_cols else pd.DataFrame(index=pd.DatetimeIndex([]))
    if not quarterly_core.empty:
        quarterly_core = quarterly_core[quarterly_core.index >= min_ts]

    # 3. Quarterly Real GDP Expenditure Components (Level & YoY %)
    comp_codes = [
        "GDP_CONSUMPTION_REAL",
        "GDP_GFCF_REAL",
        "GDP_INV_RESIDENTIAL_REAL",
        "GDP_INV_NONRES_REAL",
        "GDP_GOVT_REAL",
        "GDP_EXPORTS_REAL",
        "GDP_IMPORTS_REAL",
        "GDP_INVENTORIES_REAL",
    ]
    comp_lvl: dict[str, pd.Series] = {}
    comp_yoy: dict[str, pd.Series] = {}
    for code in comp_codes:
        if code in smap:
            s_q = _resample_to_quarter_end(smap[code][3], "last")
            comp_lvl[code] = s_q

    # Build a unit-consistent real GDP level denominator for GDP_INVENTORIES_REAL:
    # For OECD countries where GDP_LEVEL is a volume index (~100) while expenditure components are in LCU Bn,
    # dividing LCU inventories by index-100 GDP explodes by 1000x! Use same-unit implied GDP (C + GFCF + G + X - M).
    inv_denom_gdp: pd.Series | None = q_cols.get("GDP_LEVEL")
    if "GDP_CONSUMPTION_REAL" in comp_lvl and "GDP_LEVEL" in q_cols:
        c_ratio = (comp_lvl["GDP_CONSUMPTION_REAL"] / q_cols["GDP_LEVEL"]).dropna().tail(12)
        if not c_ratio.empty and not (0.25 <= float(c_ratio.median()) <= 0.95):
            # Unit mismatch detected between GDP_LEVEL index and component LCU volumes
            parts = [
                c
                for c in (
                    "GDP_CONSUMPTION_REAL",
                    "GDP_GFCF_REAL",
                    "GDP_GOVT_REAL",
                    "GDP_EXPORTS_REAL",
                    "GDP_IMPORTS_REAL",
                )
                if c in comp_lvl
            ]
            if len(parts) >= 3:
                lvl_tmp = pd.DataFrame({c: comp_lvl[c] for c in parts}).dropna()
                if not lvl_tmp.empty:
                    implied = pd.Series(0.0, index=lvl_tmp.index)
                    for c in parts:
                        implied = implied + (-1.0 if c == "GDP_IMPORTS_REAL" else 1.0) * lvl_tmp[c]
                    inv_denom_gdp = implied

    for code, s_q in comp_lvl.items():
        if code == "GDP_INVENTORIES_REAL":
            # Inventories cross zero: express as % of lagged same-unit Real GDP level
            if inv_denom_gdp is not None and not inv_denom_gdp.empty:
                denom_aligned = inv_denom_gdp.reindex(s_q.index)
                comp_yoy[code] = (s_q - s_q.shift(4)) / denom_aligned.shift(4) * 100.0
            else:
                comp_yoy[code] = s_q.diff(4)
        else:
            comp_yoy[code] = _to_yoy_pct(s_q, 4)

    gdp_components_level = (
        pd.DataFrame(comp_lvl).sort_index()
        if comp_lvl
        else pd.DataFrame(index=pd.DatetimeIndex([]))
    )
    if not gdp_components_level.empty:
        gdp_components_level = gdp_components_level[gdp_components_level.index >= min_ts]
    gdp_components_yoy = (
        pd.DataFrame(comp_yoy).sort_index()
        if comp_yoy
        else pd.DataFrame(index=pd.DatetimeIndex([]))
    )
    if not gdp_components_yoy.empty:
        gdp_components_yoy = gdp_components_yoy[gdp_components_yoy.index >= min_ts]

    # 4. Monthly Ragged-Edge Indicators Panel (for DFM Nowcast & Bottom-Up GDP Bridge)
    monthly_map: dict[str, pd.Series] = {}
    monthly_growth_codes = [
        "IND_PROD",
        "RETAIL_SALES",
        "CONSTRUCTION_OUTPUT",
        "HOUSING_STARTS_PERMITS",
        "EXPORTS_GOODS",
        "IMPORTS_GOODS",
        "CPI_HEADLINE",
        "CPI_CORE",
        "WAGES_HOURLY",
        "EMPLOYMENT_PAYROLLS",
        "MONEY_SUPPLY_BROAD",
        "EQUITY_INDEX",
        "FX_SPOT_USD",
    ]
    monthly_level_codes = [
        "UNEMPLOYMENT_RATE",
        "OECD_CLI",
        "BUSINESS_CONFIDENCE",
        "CONSUMER_CONFIDENCE",
        "PMI_MFG_SURVEY",
        "POLICY_RATE",
        "YIELD_02Y",
        "YIELD_10Y",
        "CREDIT_SPREAD_HY",
    ]

    for code in monthly_growth_codes:
        if code == "FX_SPOT_USD" and country_iso in PEGGED_USD_ISOS:
            continue
        if code in smap and smap[code][0] in {"D", "W", "M"}:
            _, m_units, m_tfm, m_ser = smap[code]
            s_m = _resample_to_month_end(m_ser, "mean" if code != "EQUITY_INDEX" else "last")
            if is_native_yoy(m_units, m_tfm):
                monthly_map[f"{code}_YOY"] = s_m
            else:
                monthly_map[f"{code}_YOY"] = _to_yoy_pct(s_m, 12)
                monthly_map[f"{code}_MOM"] = s_m.pct_change() * 100.0
                monthly_map[f"{code}_LOG_MOM"] = _to_log_diff_pct(s_m, 1)

    # Wire strictly causal monthly Brent Crude (`USA.COMM_BRENT`) into oil-exporter DFM panels
    if country_iso in OIL_EXPORTER_DFM_ISOS:
        brent_params: list[object] = ["USA.COMM_BRENT"]
        brent_as_of_sql = ""
        if as_of is not None:
            brent_as_of_sql = "AND obs_date <= ?"
            brent_params.append(as_of)
        brent_rows = conn.execute(
            f"""
            SELECT obs_date, value_canonical
            FROM v_gold_observations
            WHERE canonical_id = ?
              {brent_as_of_sql}
            ORDER BY obs_date ASC
            """,
            brent_params,
        ).fetchall()
        if brent_rows:
            brent_idx = pd.to_datetime([r[0] for r in brent_rows])
            brent_ser = pd.Series([float(r[1]) for r in brent_rows], index=brent_idx).sort_index()
            brent_ser = brent_ser[~brent_ser.index.duplicated(keep="last")]
            brent_m = _resample_to_month_end(brent_ser, "mean")
            monthly_map["BRENT_OIL_YOY"] = _to_yoy_pct(brent_m, 12)
            monthly_map["BRENT_OIL_LOG_MOM"] = _to_log_diff_pct(brent_m, 1)

    for code in monthly_level_codes:
        if code in smap and smap[code][0] in {"D", "W", "M"}:
            s_m = _resample_to_month_end(smap[code][3], "mean")
            monthly_map[code] = s_m

    monthly_indicators = (
        pd.DataFrame(monthly_map).sort_index()
        if monthly_map
        else pd.DataFrame(index=pd.DatetimeIndex([]))
    )
    if not monthly_indicators.empty:
        monthly_indicators = monthly_indicators[monthly_indicators.index >= min_ts]

    raw_latest_dates = [
        s.index.max().date()
        for _, _, _, s in smap.values()
        if not s.empty
    ]
    today_dt = as_of or date.today()
    panel_as_of = as_of if as_of is not None else (
        min(max(raw_latest_dates), today_dt) if raw_latest_dates else today_dt
    )

    complete_through: dict[str, date] = {}
    if not quarterly_core.empty:
        for col in quarterly_core.columns:
            valid_idx = quarterly_core[col].dropna().index
            if len(valid_idx) > 0:
                complete_through[col] = valid_idx.max().date()

    return CountryForecastPanel(
        country_iso=country_iso,
        as_of_date=panel_as_of,
        quarterly_core=quarterly_core,
        gdp_components_level=gdp_components_level,
        gdp_components_yoy=gdp_components_yoy,
        monthly_indicators=monthly_indicators,
        latest_curve_meta=latest_curve_meta,
        gdp_is_native_yoy=gdp_native_yoy,
        complete_through=complete_through,
        months_observed=months_observed,
        partial_monthly_targets=partial_monthly_targets,
    )
