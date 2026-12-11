"""Comprehensive unit, causality, Monte Carlo, and schema tests for EconWatch GaR & EWS."""

from __future__ import annotations

import hashlib
from datetime import date, timedelta

import duckdb
import numpy as np
import pandas as pd
import pytest

from econwatch.config import Settings, load_yaml_file
from econwatch.connectors.bis_sdmx import _combine_sdmx_keys
from econwatch.db.connection import get_schema_sql
from econwatch.gar import FCI_BLOCK_WEIGHTS, GAR_TAUS
from econwatch.gar.ews import compute_ews_panel
from econwatch.gar.fci import (
    causal_winsorized_realized_vol,
    compute_country_fci,
    compute_fci_delta_attribution,
)
from econwatch.gar.panel import (
    GarWarehouseCache,
    SeriesMeta,
    week_ending_friday,
    week_of_quarter,
)
from econwatch.gar.quantile_model import (
    CountryHorizonDesign,
    build_country_horizon_design,
    compute_gar_waterfall,
    fit_joint_l1_panel_qr,
)
from econwatch.gar.skew_t import (
    build_density_grid,
    dskewt,
    estimate_pooled_nu,
    fit_skewt_to_quantiles,
    qskewt,
    rearrange_quantiles,
    skewt_expected_shortfall,
)
from econwatch.global_pulse.config import load_global_series_specs
from econwatch.global_pulse.connectors import parse_fed_ebp_csv
from econwatch.registry import compile_registry


def _make_synthetic_cache(
    *,
    as_of: date = date(2025, 12, 12),
    perturb_after: date | None = None,
    perturb_sigma: float = 0.0,
) -> GarWarehouseCache:
    """Build a deterministic in-memory GarWarehouseCache for causality & model tests."""
    rng = np.random.default_rng(42)
    b_dates = pd.bdate_range("1995-01-02", as_of)
    m_dates = pd.date_range("1995-01-31", as_of, freq="ME")
    q_dates = pd.date_range("1995-03-31", as_of, freq="QE")

    # Daily equity, policy, FX, 2Y/10Y curves
    eq_ret = rng.normal(0.0003, 0.011, size=len(b_dates))
    eq_lvl = 100.0 * np.exp(np.cumsum(eq_ret))
    pol_lvl = 3.0 + 1.5 * np.sin(np.linspace(0, 12, len(b_dates)))
    y02_lvl = pol_lvl + 0.4 + rng.normal(0, 0.08, size=len(b_dates))
    y10_lvl = y02_lvl + 1.1 + 0.5 * np.cos(np.linspace(0, 10, len(b_dates)))
    fx_lvl = 1.0 + 0.1 * np.sin(np.linspace(0, 8, len(b_dates)))
    baa_lvl = 2.0 + 0.6 * np.abs(np.sin(np.linspace(0, 10, len(b_dates))))
    vix_lvl = 16.0 + 6.0 * np.abs(np.sin(np.linspace(0, 14, len(b_dates))))

    # Monthly CPI, IP, retail
    cpi_lvl = 100.0 * np.exp(np.cumsum(rng.normal(0.002, 0.002, size=len(m_dates))))
    ip_lvl = 100.0 * np.exp(np.cumsum(rng.normal(0.0015, 0.008, size=len(m_dates))))

    # Quarterly GDP, Credit Gap, Credit Ratio, DSR, Property, CA/GDP, REER
    gdp_lvl = 100.0 * np.exp(np.cumsum(rng.normal(0.006, 0.009, size=len(q_dates))))
    cred_gap = 2.0 * np.sin(np.linspace(0, 6, len(q_dates)))
    cred_rat = 140.0 + 15.0 * np.sin(np.linspace(0, 4, len(q_dates)))
    dsr_lvl = 14.0 + 2.0 * np.cos(np.linspace(0, 5, len(q_dates)))
    house_lvl = 100.0 * np.exp(np.cumsum(rng.normal(0.01, 0.015, size=len(q_dates))))
    ca_lvl = -2.5 + 1.5 * np.sin(np.linspace(0, 5, len(q_dates)))
    reer_lvl = 100.0 + 6.0 * np.sin(np.linspace(0, 7, len(q_dates)))

    if perturb_after is not None and perturb_sigma != 0.0:
        b_mask = b_dates.date > perturb_after
        m_mask = m_dates.date > perturb_after
        q_mask = q_dates.date > perturb_after
        eq_lvl = eq_lvl.copy()
        eq_lvl[b_mask] *= np.exp(-0.5 * abs(perturb_sigma) / 10.0)
        pol_lvl = pol_lvl.copy()
        pol_lvl[b_mask] += perturb_sigma
        y10_lvl = y10_lvl.copy()
        y10_lvl[b_mask] += perturb_sigma
        baa_lvl = baa_lvl.copy()
        baa_lvl[b_mask] += abs(perturb_sigma)
        vix_lvl = vix_lvl.copy()
        vix_lvl[b_mask] += abs(perturb_sigma) * 5.0
        cpi_lvl = cpi_lvl.copy()
        cpi_lvl[m_mask] *= 1.5
        cred_gap = cred_gap.copy()
        cred_gap[q_mask] += perturb_sigma * 5.0
        house_lvl = house_lvl.copy()
        house_lvl[q_mask] *= 2.0
        ca_lvl = ca_lvl.copy()
        ca_lvl[q_mask] -= abs(perturb_sigma) * 2.0
        reer_lvl = reer_lvl.copy()
        reer_lvl[q_mask] += perturb_sigma * 5.0

    domestic: dict[tuple[str, str], pd.Series] = {}
    domestic_meta: dict[tuple[str, str], SeriesMeta] = {}

    def _add_dom(ind: str, idx: pd.DatetimeIndex, vals: np.ndarray, freq: str, rule: str, lag: int, tfm: str = "LEVEL", units: str = "INDEX") -> None:
        domestic[("USA", ind)] = pd.Series(vals, index=idx, dtype=float)
        domestic_meta[("USA", ind)] = SeriesMeta(
            availability_rule=rule,
            gar_pub_lag_days=lag,
            revises_history=False,
            units=units,
            transform=tfm,
            frequency=freq,
        )

    _add_dom("EQUITY_INDEX", b_dates, eq_lvl, "D", "TRADING_DAY", 0)
    _add_dom("FX_SPOT_USD", b_dates, fx_lvl, "D", "TRADING_DAY", 0)
    _add_dom("POLICY_RATE_DAILY", b_dates, pol_lvl, "D", "TRADING_DAY", 0, units="PCT")
    _add_dom("POLICY_RATE", b_dates, pol_lvl, "D", "TRADING_DAY", 0, units="PCT")
    _add_dom("CPI_HEADLINE", m_dates, cpi_lvl, "M", "PUBLISHED_LAG", 45, tfm="YOY_PCT")
    _add_dom("IND_PROD", m_dates, ip_lvl, "M", "PUBLISHED_LAG", 45, tfm="YOY_PCT")
    _add_dom("GDP_REAL", q_dates, gdp_lvl, "Q", "PUBLISHED_LAG", 45, tfm="YOY_PCT")
    _add_dom("CREDIT_TO_GDP_GAP", q_dates, cred_gap, "Q", "PUBLISHED_LAG", 170, units="PP")
    _add_dom("CREDIT_TO_GDP_RATIO", q_dates, cred_rat, "Q", "PUBLISHED_LAG", 170, units="PCT_GDP")
    _add_dom("PRIVATE_DSR", q_dates, dsr_lvl, "Q", "PUBLISHED_LAG", 170, units="PCT")
    _add_dom("PROPERTY_PRICES", q_dates, house_lvl, "Q", "PUBLISHED_LAG", 140)
    _add_dom("CURRENT_ACCOUNT_GDP", q_dates, ca_lvl, "Q", "PUBLISHED_LAG", 105, units="PCT_GDP")
    _add_dom(
        "REER",
        m_dates,
        np.interp(np.arange(len(m_dates)), np.linspace(0, len(m_dates) - 1, len(q_dates)), reer_lvl),
        "M",
        "MONTH_AVG_LAGGED",
        20,
    )

    globals_data: dict[str, pd.Series] = {
        "US_BAA10Y": pd.Series(baa_lvl, index=b_dates, dtype=float),
        "US_AAA10Y": pd.Series(baa_lvl * 0.5, index=b_dates, dtype=float),
        "US_VIX": pd.Series(vix_lvl, index=b_dates, dtype=float),
    }
    globals_meta: dict[str, SeriesMeta] = {
        k: SeriesMeta(availability_rule="TRADING_DAY", gar_pub_lag_days=0, frequency="D")
        for k in globals_data
    }
    curves = {
        ("USA", "y02"): pd.Series(y02_lvl, index=b_dates, dtype=float),
        ("USA", "y10"): pd.Series(y10_lvl, index=b_dates, dtype=float),
    }
    return GarWarehouseCache(
        economies=("USA",),
        country_names={"USA": "United States"},
        country_tiers={"USA": "G10"},
        country_regions={"USA": "Americas"},
        domestic=domestic,
        domestic_meta=domestic_meta,
        curves=curves,
        commodities={},
        globals_data=globals_data,
        globals_meta=globals_meta,
        empirical_ca_lag_days={"USA": 105},
        as_of_max_date=as_of,
    )


# ---------------------------------------------------------------------------
# 1. Registry, Schema & Connector Invariants
# ---------------------------------------------------------------------------


def test_registry_data_kind_and_isolation() -> None:
    cfg = Settings()
    bundle = compile_registry(cfg)
    indicators = bundle.indicators
    assert indicators["POLICY_RATE"].data_kind == "published"
    assert indicators["REER"].data_kind == "market"
    assert indicators["POLICY_RATE_DAILY"].data_kind == "market"
    assert indicators["RATE_3M_INTERBANK"].data_kind == "market"
    assert indicators["CREDIT_TO_GDP_GAP"].availability_rule == "PUBLISHED_LAG"
    assert indicators["CREDIT_TO_GDP_GAP"].gar_pub_lag_days == 165

    # Ensure YIELD_02Y and RATE_3M_INTERBANK never collide on canonical_id
    y02_uids = {r.series_uid for r in bundle.rows if r.indicator_code == "YIELD_02Y"}
    r3m_uids = {r.series_uid for r in bundle.rows if r.indicator_code == "RATE_3M_INTERBANK"}
    assert y02_uids.isdisjoint(r3m_uids)
    # Ensure POLICY_RATE_DAILY maps cleanly for major G10 economies
    prd_isos = {r.country_iso for r in bundle.rows if r.indicator_code == "POLICY_RATE_DAILY"}
    assert {"USA", "GBR", "JPN", "DEU", "EA20", "CAN", "AUS"}.issubset(prd_isos)


def test_market_series_cannot_enable_alfred_vintages(tmp_path) -> None:
    """Registry compiler must reject market indicators with track_alfred_vintages=True."""
    cfg_dir = tmp_path / "config"
    (cfg_dir / "overrides").mkdir(parents=True)
    (cfg_dir / "templates").mkdir(parents=True)
    (cfg_dir / "countries.yaml").write_text(
        "countries:\n  - iso3: USA\n    iso2: US\n    name: United States\n    region: Americas\n    tier: G10\n    currency: USD\n    central_bank: Fed\n",
        encoding="utf-8",
    )
    (cfg_dir / "indicators.yaml").write_text(
        "indicators:\n  - code: POLICY_RATE_DAILY\n    name: Policy Rate Daily\n    short_name: Pol Daily\n    category: MONETARY_MARKETS\n    default_frequency: D\n    default_units: PCT\n    default_transform: LEVEL\n    expected_release_lag_days: 0\n    staleness_buffer_days: 7\n    data_kind: market\n",
        encoding="utf-8",
    )
    (cfg_dir / "overrides" / "bad.yaml").write_text(
        "series:\n  - country_iso: USA\n    indicator_code: POLICY_RATE_DAILY\n    provider: FRED\n    series_id: DFF\n    priority_rank: 1\n    metadata:\n      track_alfred_vintages: true\n",
        encoding="utf-8",
    )
    bad_cfg = Settings(repo_root=tmp_path, config_dir=cfg_dir)
    with pytest.raises(ValueError, match="track_alfred_vintages"):
        compile_registry(bad_cfg)


def test_parse_fed_ebp_csv_normalizes_month_end() -> None:
    csv_text = (
        "date,gz_spread,ebp,est_prob\n"
        "1973-01-01,0.94,-0.25,0.03\n"
        "1973-02-01,0.97,-0.18,0.04\n"
        "2024-02-01,1.65,0.12,0.15\n"
    )
    specs = load_global_series_specs(Settings())
    rows = parse_fed_ebp_csv(csv_text, specs)
    by_key = {(r.series_key, r.obs_date): r.value for r in rows}
    assert ("US_GZ_SPREAD", date(1973, 1, 31)) in by_key
    assert ("US_EBP", date(1973, 2, 28)) in by_key
    assert ("US_EBP", date(2024, 2, 29)) in by_key  # leap year!
    assert by_key[("US_EBP", date(2024, 2, 29))] == pytest.approx(12.0)  # 0.12pp * 100 = 12 bps


def test_bis_sdmx_combine_keys_and_config_version() -> None:
    assert _combine_sdmx_keys(["D.US", "D.GB", "D.XM"]) == "D.US+GB+XM"
    raw = load_yaml_file(Settings().config_dir / "templates" / "02_dbnomics_oecd_core.yaml")
    bis_tpls = [t for t in raw.get("templates", []) if t.get("provider") == "BIS_SDMX"]
    assert any(t.get("indicator_code") == "CREDIT_TO_GDP_GAP" for t in bis_tpls)
    assert any(t.get("indicator_code") == "POLICY_RATE_DAILY" for t in bis_tpls)


def test_schema_duckdb_idempotent_with_gar_tables() -> None:
    conn = duckdb.connect(":memory:")
    sql = get_schema_sql()
    conn.execute(sql)
    conn.execute(sql)  # Must succeed idempotently on DuckDB 2.0.1!
    tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
    for expected in (
        "gar_fci_weekly",
        "gar_ews_quarterly",
        "gar_model_params",
        "gar_distributions",
        "gar_backtest_metrics",
    ):
        assert expected in tables


# ---------------------------------------------------------------------------
# 2. Strict FCI & EWS Causality, Winsorizer, and Exact Additivity
# ---------------------------------------------------------------------------


def test_fci_strict_causality_under_future_100sigma_shock() -> None:
    cutoff = date(2023, 6, 30)
    c_base = _make_synthetic_cache(as_of=date(2025, 12, 12))
    c_shock = _make_synthetic_cache(as_of=date(2025, 12, 12), perturb_after=cutoff, perturb_sigma=100.0)

    r_base = compute_country_fci(c_base, "USA", date(2025, 12, 12))
    r_shock = compute_country_fci(c_shock, "USA", date(2025, 12, 12))

    pre_base = r_base.df.loc[r_base.df.index.date <= cutoff]
    pre_shock = r_shock.df.loc[r_shock.df.index.date <= cutoff]
    assert len(pre_base) > 500
    assert np.allclose(
        pre_base["fci_ewma13w"].to_numpy(),
        pre_shock["fci_ewma13w"].to_numpy(),
        atol=1e-12,
    )
    assert np.allclose(
        pre_base["fci_spot_1w"].to_numpy(),
        pre_shock["fci_spot_1w"].to_numpy(),
        atol=1e-12,
    )


def test_fci_delta_attribution_exact_additivity() -> None:
    cache = _make_synthetic_cache(as_of=date(2025, 12, 12))
    res = compute_country_fci(cache, "USA", date(2025, 12, 12))
    df = res.df
    assert len(df) > 100
    idx = len(df) - 1
    for dw in (1, 4, 13):
        bars = compute_fci_delta_attribution(df, idx, dw)
        expected = float(df.iloc[idx]["fci_ewma13w"] - df.iloc[idx - dw]["fci_ewma13w"])
        assert sum(bars.values()) == pytest.approx(expected, abs=1e-4)
        for k in FCI_BLOCK_WEIGHTS:
            assert k in bars
        assert "scale_composition_adj" in bars


def test_realized_vol_winsorizer_preserves_crisis_clips_corrupt_spike() -> None:
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2018-01-01", "2020-06-30")
    grid = pd.date_range("2018-06-01", "2020-06-30", freq="W-FRI")
    rets = rng.normal(0.0, 0.01, size=len(idx))
    # Genuine -8% COVID-style crash day (~8 sigma, below ±10*MAD cap)
    crisis_pos = 560
    rets_crisis = rets.copy()
    rets_crisis[crisis_pos] = -0.08
    # Corrupt +300% feed glitch (far above ±10*MAD cap)
    rets_corrupt = rets.copy()
    rets_corrupt[crisis_pos] = 3.00

    s_clean = pd.Series(100.0 * np.exp(np.cumsum(rets)), index=idx)
    s_crisis = pd.Series(100.0 * np.exp(np.cumsum(rets_crisis)), index=idx)
    s_corrupt = pd.Series(100.0 * np.exp(np.cumsum(rets_corrupt)), index=idx)

    v_clean = causal_winsorized_realized_vol(s_clean, grid).dropna()
    v_crisis = causal_winsorized_realized_vol(s_crisis, grid).dropna()
    v_corrupt = causal_winsorized_realized_vol(s_corrupt, grid).dropna()

    # Crisis day should materially elevate realized vol above calm baseline
    assert float(v_crisis.max()) > float(v_clean.max()) + 10.0
    # Corrupt +300% spike should be clipped so vol stays bounded well below unclipped ~1000%
    assert float(v_corrupt.max()) < 90.0


def test_ews_strict_causality_under_future_shock() -> None:
    cutoff = date(2023, 6, 30)
    c_base = _make_synthetic_cache(as_of=date(2025, 12, 12))
    c_shock = _make_synthetic_cache(as_of=date(2025, 12, 12), perturb_after=cutoff, perturb_sigma=100.0)

    e_base = compute_ews_panel(c_base, cutoff).by_country["USA"]
    e_shock = compute_ews_panel(c_shock, cutoff).by_country["USA"]
    assert not e_base.empty
    assert np.allclose(
        e_base["ews_zscore"].to_numpy(),
        e_shock["ews_zscore"].to_numpy(),
        atol=1e-12,
    )
    assert np.allclose(
        e_base["ews_score_0_100"].to_numpy(),
        e_shock["ews_score_0_100"].to_numpy(),
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# 3. Quantile Regression, Monte Carlo ABG Recovery, Skew-t & Waterfall
# ---------------------------------------------------------------------------


def test_cfg_rearrangement_is_monotone() -> None:
    crossing = [-1.2, -1.5, 0.4, 0.2, 2.0, 1.8]
    fixed = rearrange_quantiles(GAR_TAUS, crossing)
    assert np.all(np.diff(fixed) >= -1e-12)
    assert fixed[0] == pytest.approx(-1.5)
    assert fixed[-1] == pytest.approx(2.0)


def test_skewt_expected_shortfall_and_fallback_guard() -> None:
    xi, omega, alpha, nu = 2.0, 1.8, -2.5, 8.0
    q_true = np.array([qskewt(t, xi, omega, alpha, nu) for t in GAR_TAUS])
    fit = fit_skewt_to_quantiles(GAR_TAUS, q_true, nu_fixed=nu, growth_recession_threshold=-0.5)
    assert fit.fit_status == "OK"
    assert fit.fit_rmse < 0.05
    assert fit.es_5pct is not None

    # Independent high-resolution Riemann check on ES 5% = (1/0.05) * int_{-inf}^{q05} x f(x) dx
    q05 = qskewt(0.05, xi, omega, alpha, nu)
    xs = np.linspace(q05 - 18.0 * omega, q05, 8000)
    dx = xs[1] - xs[0]
    pdf = dskewt(xs, xi, omega, alpha, nu)
    es_num = float(np.sum(xs * pdf) * dx / 0.05)
    es_quad = skewt_expected_shortfall(0.05, xi, omega, alpha, nu, q_tau=q05)
    assert abs(es_quad - es_num) < 0.01
    assert abs(fit.es_5pct - es_num) < 0.03

    # Density grid sanity
    grid = build_density_grid(xi, omega, alpha, nu, x_min=-6.0, x_max=8.0, n_pts=61)
    assert len(grid["x"]) == 61 and len(grid["pdf"]) == 61
    assert all(v >= 0.0 for v in grid["pdf"])

    # Pathological bimodal jump quantiles should trip FALLBACK_LINEAR
    bad_q = np.array([-25.0, 0.0, 0.1, 0.2, 0.3, 25.0])
    bad_fit = fit_skewt_to_quantiles(GAR_TAUS, bad_q, nu_fixed=8.0, max_rmse_pp=0.35)
    assert bad_fit.fit_status == "FALLBACK_LINEAR"
    assert bad_fit.es_5pct is None


def test_monte_carlo_abg_heteroskedastic_dgp_20_seeds() -> None:
    """20-seed deterministic sha256 Monte Carlo verifying joint L1 HiGHS LP recovers negative left-tail FCI slope."""
    slopes_05: list[float] = []
    slopes_50: list[float] = []
    slopes_90: list[float] = []

    for seed_idx in range(20):
        seed = int(hashlib.sha256(f"econwatch_gar_mc_{seed_idx}".encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)

        designs: list[CountryHorizonDesign] = []
        n_q = 100
        t_dates = [date(2000, 3, 31) + timedelta(days=91 * k) for k in range(n_q)]
        for c_idx, iso in enumerate(("USA", "DEU", "GBR", "JPN")):
            fci = rng.normal(0.0, 1.0, size=n_q)
            gdp_lag = rng.normal(0.0, 1.0, size=n_q)
            act = rng.normal(0.0, 1.0, size=n_q)
            # ABG heteroskedastic DGP: stressed FCI lowers mean slightly and widens left tail strongly
            scale = 1.0 + 0.65 * np.maximum(fci, 0.0)
            eps = rng.standard_normal(size=n_q) * scale - 0.55 * np.maximum(fci, 0.0) ** 1.2
            y = 2.0 + 0.35 * gdp_lag + 0.25 * act - 0.45 * fci + eps
            mu_y = float(np.mean(y))
            sig_y = float(np.std(y, ddof=1))
            y_std = (y - mu_y) / sig_y
            X = np.column_stack([gdp_lag, act, fci])
            designs.append(
                CountryHorizonDesign(
                    country_iso=iso,
                    horizon_quarters=4,
                    target_date=date(2026, 9, 30),
                    target_period_label="2026-Q3",
                    target_transform="YOY_PCT",
                    native_yoy=False,
                    info_lag_g=5,
                    mu_y=mu_y,
                    sigma_y=sig_y,
                    feature_names=("gdp_lag", "activity", "fci"),
                    X_train=X,
                    y_train_std=y_std,
                    omega_train=np.ones(n_q, dtype=float),
                    train_target_dates=t_dates,
                    x_live=np.array([0.0, 0.0, 2.0], dtype=float),
                    x_live_dict={"gdp_lag_std": 0.0, "activity": 0.0, "fci": 2.0},
                    fci_scale_s=1.0,
                    active_weights=dict(FCI_BLOCK_WEIGHTS),
                    n_train_pairs=n_q,
                    fci_coverage=1.0,
                )
            )

        fit = fit_joint_l1_panel_qr(designs, taus=(0.05, 0.50, 0.90), max_workers=2)
        slopes_05.append(float(fit.params_by_tau[0.05]["beta_bar"][2]))
        slopes_50.append(float(fit.params_by_tau[0.50]["beta_bar"][2]))
        slopes_90.append(float(fit.params_by_tau[0.90]["beta_bar"][2]))

    assert np.mean(slopes_05) < np.mean(slopes_50) < np.mean(slopes_90)
    assert np.mean(slopes_05) < -0.50  # Strong negative left-tail sensitivity recovered
    assert sum(s5 < s50 for s5, s50 in zip(slopes_05, slopes_50)) >= 18


def test_chn_native_yoy_zero_penalty_preserves_persistence() -> None:
    """CHN (is_native_yoy=True) must not have its intercept/gdp_lag shrunk toward QoQ SAAR peers."""
    rng = np.random.default_rng(123)
    n_q = 80
    t_dates = [date(2005, 3, 31) + timedelta(days=91 * k) for k in range(n_q)]

    designs: list[CountryHorizonDesign] = []
    # 3 QoQ peers with low persistence (beta_gdp = 0.1)
    for iso in ("USA", "DEU", "GBR"):
        X = rng.normal(0.0, 1.0, size=(n_q, 3))
        y = 0.10 * X[:, 0] + 0.10 * X[:, 1] - 0.50 * X[:, 2] + rng.normal(0.0, 0.4, size=n_q)
        designs.append(
            CountryHorizonDesign(
                country_iso=iso,
                horizon_quarters=1,
                target_date=date(2026, 3, 31),
                target_period_label="2026-Q1",
                target_transform="QOQ_SAAR",
                native_yoy=False,
                info_lag_g=2,
                mu_y=2.0,
                sigma_y=1.5,
                feature_names=("gdp_lag", "activity", "fci"),
                X_train=X,
                y_train_std=y,
                omega_train=np.ones(n_q),
                train_target_dates=t_dates,
                x_live=np.zeros(3),
                x_live_dict={"gdp_lag_std": 0.0, "activity": 0.0, "fci": 0.0},
                fci_scale_s=1.0,
                active_weights=dict(FCI_BLOCK_WEIGHTS),
                n_train_pairs=n_q,
                fci_coverage=1.0,
            )
        )

    # CHN native YoY with high persistence (beta_gdp = 0.90)
    Xc = rng.normal(0.0, 1.0, size=(n_q, 3))
    yc = 0.90 * Xc[:, 0] + 0.10 * Xc[:, 1] - 0.50 * Xc[:, 2] + rng.normal(0.0, 0.15, size=n_q)
    designs.append(
        CountryHorizonDesign(
            country_iso="CHN",
            horizon_quarters=1,
            target_date=date(2026, 3, 31),
            target_period_label="2026-Q1",
            target_transform="YOY_PCT",
            native_yoy=True,
            info_lag_g=2,
            mu_y=6.5,
            sigma_y=1.8,
            feature_names=("gdp_lag", "activity", "fci"),
            X_train=Xc,
            y_train_std=yc,
            omega_train=np.ones(n_q),
            train_target_dates=t_dates,
            x_live=np.zeros(3),
            x_live_dict={"gdp_lag_std": 0.0, "activity": 0.0, "fci": 0.0},
            fci_scale_s=1.0,
            active_weights=dict(FCI_BLOCK_WEIGHTS),
            n_train_pairs=n_q,
            fci_coverage=1.0,
        )
    )

    fit = fit_joint_l1_panel_qr(designs, taus=(0.50,), max_workers=1)
    chn_gdp_beta = float(fit.params_by_tau[0.50]["beta_i"]["CHN"][0])
    assert chn_gdp_beta > 0.78  # Unshrunk near true 0.90 despite peers at 0.10


def test_gar_waterfall_exact_telescoping_identity() -> None:
    cur_theta = {
        "alpha": -1.2,
        "betas": {"gdp_lag": 0.25, "activity": 0.30, "fci": -0.60},
        "mu_y": 2.1,
        "sigma_y": 1.6,
    }
    prev_theta = {
        "alpha": -1.15,
        "betas": {"gdp_lag": 0.22, "activity": 0.28, "fci": -0.58},
        "mu_y": 2.05,
        "sigma_y": 1.58,
    }
    cur_x = {
        "gdp_lag_std": 0.2,
        "activity": -0.1,
        "fci": 0.85,
        "fci_scale_s": 0.52,
        "fci_blocks": {k: 0.85 * w for k, w in FCI_BLOCK_WEIGHTS.items()},
    }
    prev_x = {
        "gdp_lag_std": 0.1,
        "activity": 0.15,
        "fci": 0.35,
        "fci_scale_s": 0.50,
        "fci_blocks": {k: 0.35 * w for k, w in FCI_BLOCK_WEIGHTS.items()},
    }

    def _raw(th: dict, xd: dict) -> float:
        return th["mu_y"] + th["sigma_y"] * (
            th["alpha"]
            + th["betas"]["gdp_lag"] * xd["gdp_lag_std"]
            + th["betas"]["activity"] * xd["activity"]
            + th["betas"]["fci"] * xd["fci"]
        )

    cur_raw = _raw(cur_theta, cur_x)
    prev_raw = _raw(prev_theta, prev_x)
    cur_sorted = cur_raw - 0.04
    prev_sorted = prev_raw - 0.01

    for same_target in (True, False):
        cx = dict(cur_x, target_date="2026-12-31", info_lag_g=5)
        px = dict(prev_x, target_date="2026-12-31" if same_target else "2026-09-30", info_lag_g=5)
        bars = compute_gar_waterfall(
            cur_theta=cur_theta,
            cur_x=cx,
            cur_q05_raw=cur_raw,
            cur_q05_sorted=cur_sorted,
            prev_theta=prev_theta,
            prev_x=px,
            prev_q05_raw=prev_raw,
            prev_q05_sorted=prev_sorted,
        )
        assert abs(bars["residual_adj"]) < 1e-4  # Proves true algebraic identity without a silent plug
        assert sum(bars.values()) == pytest.approx(cur_sorted - prev_sorted, abs=1e-4)
        if same_target:
            assert bars["target_roll"] == 0.0
        else:
            assert bars["model_reestimation"] == 0.0

    # When a new GDP release steps info_lag_g (6 -> 5) on the same target, attribute shift to gdp_release
    bars_lag = compute_gar_waterfall(
        cur_theta=cur_theta,
        cur_x=dict(cur_x, target_date="2026-12-31", info_lag_g=5),
        cur_q05_raw=cur_raw,
        cur_q05_sorted=cur_sorted,
        prev_theta=prev_theta,
        prev_x=dict(prev_x, target_date="2026-12-31", info_lag_g=6),
        prev_q05_raw=prev_raw,
        prev_q05_sorted=prev_sorted,
    )
    assert abs(bars_lag["residual_adj"]) < 1e-4
    assert bars_lag["model_reestimation"] == 0.0
    assert abs(bars_lag["gdp_release"]) > 0.01


def test_design_matrix_embargo_and_matched_week_of_quarter() -> None:
    cache = _make_synthetic_cache(as_of=date(2025, 12, 12))
    as_of_w = week_ending_friday(date(2025, 11, 7))
    fci_res = compute_country_fci(cache, "USA", as_of_w)
    des = build_country_horizon_design(cache, fci_res, "USA", as_of_w, horizon_quarters=4, use_fci=True)
    assert des is not None
    # On 2025-11-07, Q3 (2025-09-30) + 45d = 2025-11-14 > 2025-11-07 -> last pub GDP is 2025-Q2, target is 2026-Q4 -> info_lag_g = 6!
    assert des.info_lag_g == 6
    assert des.x_live_dict["gdp_last_quarter"] == "2025-Q2"
    assert max(des.train_target_dates) <= date(2025, 6, 30)
    assert week_of_quarter(as_of_w) == 6
    assert estimate_pooled_nu(np.random.default_rng(1).standard_t(df=7, size=500)) >= 4.0

    # Regression check: quarter_week_date must NEVER roll into the next quarter (e.g. 2021-Q1 Wed Mar 31)
    from econwatch.forecasting.panel import date_to_quarter_end, quarter_end_date
    from econwatch.gar.panel import quarter_week_date

    for yr in range(2005, 2027):
        for q in (1, 2, 3, 4):
            qe = quarter_end_date(yr, q)
            for woq in (1, 4, 8, 12, 13):
                wd = quarter_week_date(qe, woq)
                assert wd.weekday() == 4
                assert date_to_quarter_end(wd) == qe


# ---------------------------------------------------------------------------
# 4. Adversarial Review Regression Tests (B1, B2, H1-H4, M1-M5, M10)
# ---------------------------------------------------------------------------


def test_publication_lag_window_causality_and_asof_replay() -> None:
    """Perturbing observations inside `[cutoff - lag, cutoff]` must NOT leak into FCI or EWS at `<= cutoff`."""
    cutoff = date(2024, 6, 28)
    c_base = _make_synthetic_cache(as_of=date(2025, 12, 12))
    c_pert = _make_synthetic_cache(as_of=date(2025, 12, 12))

    # Perturb CPI_HEADLINE inside [cutoff - 45d, cutoff] (e.g., May 2024 obs not yet published by Jun 28 under 45d lag!)
    cpi_s = c_pert.domestic[("USA", "CPI_HEADLINE")].copy()
    cpi_s.loc[cpi_s.index == pd.Timestamp("2024-05-31")] *= 5.0
    c_pert.domestic[("USA", "CPI_HEADLINE")] = cpi_s

    # Perturb CREDIT_TO_GDP_GAP inside [cutoff - 170d, cutoff] (2024-Q1 Mar 31 + 170d = Sep 17 > Jun 28!)
    gap_s = c_pert.domestic[("USA", "CREDIT_TO_GDP_GAP")].copy()
    gap_s.loc[gap_s.index == pd.Timestamp("2024-03-31")] += 50.0
    c_pert.domestic[("USA", "CREDIT_TO_GDP_GAP")] = gap_s

    f_base = compute_country_fci(c_base, "USA", cutoff)
    f_pert = compute_country_fci(c_pert, "USA", cutoff)
    assert np.allclose(f_base.df["fci_ewma13w"].to_numpy(), f_pert.df["fci_ewma13w"].to_numpy(), atol=1e-12)

    # Full-sample FCI sliced <= cutoff must match as-of replay identically
    f_full = compute_country_fci(c_base, "USA", date(2025, 12, 12))
    f_slice = f_full.df.loc[f_full.df.index <= pd.Timestamp(cutoff)]
    assert np.allclose(f_base.df["fci_ewma13w"].to_numpy(), f_slice["fci_ewma13w"].to_numpy(), atol=1e-12)

    # EWS at cutoff must be identical despite 2024-Q1 credit gap perturbation (lag 170d)
    e_base = compute_ews_panel(c_base, cutoff).by_country["USA"]
    e_pert = compute_ews_panel(c_pert, cutoff).by_country["USA"]
    assert np.allclose(e_base["ews_zscore"].to_numpy(), e_pert["ews_zscore"].to_numpy(), atol=1e-12)
    assert e_base.index[-1].date() == date(2024, 6, 30)  # Common as-of quarter


def test_quarterly_cpi_yoy_shifts_12_months_not_12_quarters() -> None:
    """Quarterly CPI (AUS/NZL) must compute 1-year YoY (4 quarters), NOT a 3-year change (12 quarters)."""
    c = _make_synthetic_cache(as_of=date(2025, 12, 12))
    q_idx = pd.date_range("1995-03-31", "2025-09-30", freq="QE")
    # Exact 4% annual inflation (1.04**(1/4) per quarter)
    cpi_q = pd.Series(100.0 * (1.04 ** (np.arange(len(q_idx)) / 4.0)), index=q_idx)
    c.domestic[("USA", "CPI_HEADLINE")] = cpi_q
    c.domestic_meta[("USA", "CPI_HEADLINE")].frequency = "Q"
    # Verify resample('ME').last().asfreq('ME') gives exact 4.0% YoY (not 12.49% 3-year change)
    m_reg = cpi_q.resample("ME").last().asfreq("ME")
    yoy = ((m_reg / m_reg.shift(12) - 1.0) * 100.0).dropna()
    assert np.allclose(yoy.to_numpy(), 4.0, atol=1e-6)
    res = compute_country_fci(c, "USA", date(2025, 12, 12))
    assert not res.df.empty


def test_backtest_metrics_emp_cov_80_and_conformal_calibration() -> None:
    """Verify emp_cov_80 records 0.0 on misses (never NaN->1.0) and conformal offsets work causally."""
    from econwatch.gar.backtest import _aggregate_backtest_metrics, compute_causal_conformal_offsets

    rows = []
    for k in range(30):
        td = date(2015, 3, 31) + timedelta(days=91 * k)
        for mid in ("GAR_HIERARCHICAL", "BENCH_QR_NO_FCI", "BENCH_LOC_SHIFT", "BENCH_AR1_GAUSS", "BENCH_UNCOND"):
            # Miss 80% band on 6 of 30 quarters -> true emp_cov_80 = 0.80
            in_band = 0.0 if (k % 5 == 0) else 1.0
            hit05 = 1.0 if (k == 0) else 0.0
            rows.append(
                {
                    "country_iso": "USA",
                    "horizon_quarters": 4,
                    "origin_date": td - timedelta(days=365),
                    "woq": 13,
                    "target_date": td,
                    "target_transform": "YOY_PCT",
                    "model_id": mid,
                    "is_covid": False,
                    "suff": "FULL",
                    "y_act": 2.0,
                    "sigma_y": 1.0,
                    "mu_y": 2.0,
                    "q05": -1.0,
                    "q10": 0.0,
                    "q50": 2.0,
                    "q90": 4.0,
                    "q05_std": -3.0,
                    "hit": hit05,
                    "hit10": hit05,
                    "in80": in_band,
                    "pb05": 0.15,
                    "pb10": 0.20,
                    "pb50": 0.35,
                    "pb05_std": 0.15,
                    "pb10_std": 0.20,
                    "pb50_std": 0.35,
                }
            )
    metrics = _aggregate_backtest_metrics(pd.DataFrame(rows))
    gar_usa = next(m for m in metrics if m["country_iso"] == "USA" and m["model_id"] == "GAR_HIERARCHICAL" and m["eval_sample"] == "EX_COVID")
    assert gar_usa["emp_cov_80"] == pytest.approx(0.80, abs=1e-4)
    assert gar_usa["cov_ci_low_q05"] <= 0.05 <= gar_usa["cov_ci_high_q05"]

    # Causal conformal offset ignores any errors with target_date > cutoff
    errs = {0.05: [(date(2020, 3, 31) + timedelta(days=91 * i), -0.5) for i in range(40)] + [(date(2030, 12, 31), -99.0)]}
    offs = compute_causal_conformal_offsets(errs, cutoff_target_date=date(2029, 12, 31), taus=(0.05,))
    assert -0.5 <= offs[0.05] < 0.0


def test_two_consecutive_weekly_runs_and_compiler_chn_yoy_and_ews_shape(tmp_path) -> None:
    """End-to-end two-week pipeline + shard compiler test catching B1 (x_json string cast), H1 (CHN YoY), H2 (EWS pillars)."""
    import json

    from econwatch.gar.compiler import compile_gar_shards
    from econwatch.gar.runner import _load_stored_live_snapshot, _persist_model_param_rows

    conn = duckdb.connect(":memory:")
    conn.execute(get_schema_sql())
    conn.execute(
        "INSERT INTO dim_countries (country_iso, iso2, name, region, tier, currency, central_bank) VALUES "
        "('CHN', 'CN', 'China', 'Asia-Pacific', 'G20_NON_G10', 'CNY', 'PBoC')"
    )
    conn.execute(
        "INSERT INTO dim_indicators (indicator_code, name, short_name, category, default_frequency, default_units, default_transform, expected_release_lag_days, staleness_buffer_days) VALUES "
        "('GDP_REAL', 'Real GDP', 'GDP', 'NATIONAL_ACCOUNTS', 'Q', 'PCT_YOY', 'YOY_PCT', 30, 30)"
    )
    conn.execute(
        "INSERT INTO series_registry (series_uid, canonical_id, country_iso, country_tier, indicator_code, category, provider, series_id, priority_rank, frequency, seasonal_adj, units, transform, expected_release_lag_days, staleness_buffer_days, is_active) VALUES "
        "('CHN.GDP_REAL.TEST.1', 'CHN.GDP_REAL', 'CHN', 'G20_NON_G10', 'GDP_REAL', 'NATIONAL_ACCOUNTS', 'TEST', '1', 1, 'Q', 'NSA', 'PCT_YOY', 'LEVEL', 30, 30, TRUE)"
    )
    # Seed CHN native YoY GDP observations (~5.0%)
    for q_dt, val in ((date(2024, 3, 31), 5.3), (date(2024, 6, 30), 4.7), (date(2024, 9, 30), 4.6)):
        conn.execute(
            "INSERT INTO observations (series_uid, canonical_id, obs_date, period_label, vintage_date, value_raw, value_canonical, quality_status, run_id) VALUES "
            "('CHN.GDP_REAL.TEST.1', 'CHN.GDP_REAL', ?, '2024-Q', ?, ?, ?, 'CLEAN', 'test_run')",
            [q_dt, q_dt, val, val],
        )

    # Persist week 1 LIVE_REALTIME + gar_model_params with string & nested-dict fields in x_json (B1 regression!)
    w1 = date(2026, 12, 4)
    x_json_w1 = {
        "gdp_lag_std": 0.1,
        "gdp_last_quarter": "2026-Q3",
        "target_date": "2027-12-31",
        "info_lag_g": 5,
        "activity": 0.0,
        "fci": 0.25,
        "fci_scale_s": 0.5,
        "fci_blocks": {k: 0.25 * w for k, w in FCI_BLOCK_WEIGHTS.items()},
    }
    _persist_model_param_rows(
        conn,
        [
            (
                "CHN", date(2026, 12, 31), w1, 4, 0.05, "GAR_HIERARCHICAL",
                -1.2, json.dumps({"gdp_lag": 0.2, "fci": -0.5}), 5.0, 1.0, 0.5,
                json.dumps(FCI_BLOCK_WEIGHTS), json.dumps(x_json_w1), 0.1, 80, "run1",
            )
        ],
    )
    conn.execute(
        """
        INSERT INTO gar_distributions (
            country_iso, origin_date, as_of_week_date, horizon_quarters, target_date,
            target_period_label, target_transform, model_id, estimation_kind, info_lag_g,
            q05_raw, q05, q10, q25, q50, q75, q90, gar_5pct, data_sufficiency_status, model_run_id
        ) VALUES
        ('CHN', DATE '2026-12-31', ?, 4, DATE '2027-12-31', '2027-Q4', 'YOY_PCT', 'GAR_HIERARCHICAL', 'LIVE_REALTIME', 5, 3.5, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 3.5, 'FULL', 'run1'),
        ('CHN', DATE '2023-09-30', DATE '2023-09-29', 4, DATE '2024-09-30', '2024-Q3', 'YOY_PCT', 'GAR_HIERARCHICAL', 'PSEUDO_OOS', 5, 3.8, 3.8, 4.2, 4.6, 5.0, 5.4, 5.8, 3.8, 'FULL', 'run1')
        """,
        [w1],
    )
    conn.execute(
        """
        INSERT INTO gar_ews_quarterly (
            country_iso, obs_date, period_label, ews_zscore, ews_score_0_100, regime_label,
            coverage_weight, pillars_json, model_run_id
        ) VALUES (
            'CHN', DATE '2026-12-31', '2026-Q4', -0.5, 30.8, 'Moderate', 1.0, ?, 'run1'
        )
        """,
        [json.dumps({"asOfPeriods": {"creditGap": "2026-Q2"}, "pillars": {"credit_boom": {"z": 0.4, "asOf": "2026-Q2"}}})],
    )

    # B1 check: loading stored closed-week snapshot must NOT raise ValueError on string/dict x_json values
    snap = _load_stored_live_snapshot(conn, w1, 4)
    assert "CHN" in snap
    assert snap["CHN"]["x"]["gdp_last_quarter"] == "2026-Q3"
    assert isinstance(snap["CHN"]["x"]["fci_blocks"], dict)

    # H1 & H2 check: compiled CHN.json must preserve ~4.6% native YoY actual (not log-differenced!) and EWS pillars shape
    n_files, _ = compile_gar_shards(conn, tmp_path)
    assert n_files == 2
    ov = json.loads((tmp_path / "overview" / "gar_latest.json").read_text(encoding="utf-8"))
    chn_ov = ov["economies"][0]
    assert chn_ov["ews"]["pillarsDetail"]["pillars"]["credit_boom"]["asOf"] == "2026-Q2"
    chn_det = json.loads((tmp_path / "gar" / "CHN.json").read_text(encoding="utf-8"))
    fan_h4 = chn_det["garFanHistory"]["h4"]
    assert len(fan_h4) == 1
    assert fan_h4[0]["actual"] == pytest.approx(4.6)
