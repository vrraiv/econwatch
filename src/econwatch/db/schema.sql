-- ============================================================================
-- EconWatch Analytical Warehouse Schema (DuckDB 1.1+)
-- Note: Referential links are enforced at the repository layer rather than
-- DuckDB FOREIGN KEY clauses so `INSERT OR REPLACE` / `ON CONFLICT DO UPDATE`
-- operations never collide with DuckDB's internal DELETE+INSERT update rule.
-- ============================================================================

CREATE TABLE IF NOT EXISTS dim_countries (
    country_iso                 VARCHAR PRIMARY KEY,
    iso2                        VARCHAR NOT NULL,
    name                        VARCHAR NOT NULL,
    region                      VARCHAR NOT NULL,
    tier                        VARCHAR NOT NULL,
    currency                    VARCHAR NOT NULL,
    central_bank                VARCHAR NOT NULL,
    is_g10                      BOOLEAN NOT NULL DEFAULT FALSE,
    is_g20                      BOOLEAN NOT NULL DEFAULT FALSE,
    is_oecd                     BOOLEAN NOT NULL DEFAULT FALSE,
    is_eurozone_member          BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at                  TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS dim_indicators (
    indicator_code              VARCHAR PRIMARY KEY,
    name                        VARCHAR NOT NULL,
    short_name                  VARCHAR NOT NULL,
    category                    VARCHAR NOT NULL,
    default_frequency           VARCHAR NOT NULL,
    default_units               VARCHAR NOT NULL,
    default_transform           VARCHAR NOT NULL,
    expected_release_lag_days   INTEGER NOT NULL,
    staleness_buffer_days       INTEGER NOT NULL,
    anomaly_mad_threshold       DOUBLE NOT NULL DEFAULT 6.0,
    higher_is_expansionary      BOOLEAN,
    data_kind                   VARCHAR NOT NULL DEFAULT 'published',
    availability_rule           VARCHAR DEFAULT 'PUBLISHED_LAG',
    gar_pub_lag_days            INTEGER,
    description                 TEXT,
    updated_at                  TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

ALTER TABLE dim_indicators ADD COLUMN IF NOT EXISTS data_kind VARCHAR DEFAULT 'published';
ALTER TABLE dim_indicators ADD COLUMN IF NOT EXISTS availability_rule VARCHAR;
ALTER TABLE dim_indicators ADD COLUMN IF NOT EXISTS gar_pub_lag_days INTEGER;

-- 1. CANONICAL SERIES REGISTRY
CREATE TABLE IF NOT EXISTS series_registry (
    series_uid                  VARCHAR PRIMARY KEY,
    canonical_id                VARCHAR NOT NULL,
    country_iso                 VARCHAR NOT NULL,
    country_tier                VARCHAR NOT NULL,
    indicator_code              VARCHAR NOT NULL,
    category                    VARCHAR NOT NULL,
    provider                    VARCHAR NOT NULL,
    provider_dataset            VARCHAR,
    series_id                   VARCHAR NOT NULL,
    priority_rank               SMALLINT NOT NULL DEFAULT 1,
    splice_with_series_uid      VARCHAR,
    frequency                   VARCHAR NOT NULL,
    period_alignment            VARCHAR NOT NULL DEFAULT 'END',
    seasonal_adj                VARCHAR NOT NULL,
    needs_pipeline_sa           BOOLEAN NOT NULL DEFAULT FALSE,
    units                       VARCHAR NOT NULL,
    currency                    VARCHAR,
    scale_multiplier            DOUBLE NOT NULL DEFAULT 1.0,
    transform                   VARCHAR NOT NULL,
    expected_release_lag_days   INTEGER NOT NULL,
    staleness_buffer_days       INTEGER NOT NULL,
    anomaly_mad_threshold       DOUBLE NOT NULL DEFAULT 6.0,
    availability_rule           VARCHAR DEFAULT 'PUBLISHED_LAG',
    gar_pub_lag_days            INTEGER,
    publication_status          VARCHAR NOT NULL DEFAULT 'ACTIVE',
    is_active                   BOOLEAN NOT NULL DEFAULT TRUE,
    metadata_json               JSON,
    updated_at                  TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

ALTER TABLE series_registry ADD COLUMN IF NOT EXISTS availability_rule VARCHAR;
ALTER TABLE series_registry ADD COLUMN IF NOT EXISTS gar_pub_lag_days INTEGER;

CREATE INDEX IF NOT EXISTS idx_registry_canonical_rank
    ON series_registry (canonical_id, priority_rank);

-- 2. INGESTION RUNS
CREATE TABLE IF NOT EXISTS ingestion_runs (
    run_id                      VARCHAR PRIMARY KEY,
    parent_run_id               VARCHAR,
    trigger_type                VARCHAR NOT NULL,
    provider                    VARCHAR NOT NULL,
    scope_filter                VARCHAR,
    started_at                  TIMESTAMPTZ NOT NULL,
    finished_at                 TIMESTAMPTZ,
    status                      VARCHAR NOT NULL,
    series_attempted            INTEGER NOT NULL DEFAULT 0,
    series_succeeded            INTEGER NOT NULL DEFAULT 0,
    series_failed               INTEGER NOT NULL DEFAULT 0,
    rows_inserted               INTEGER NOT NULL DEFAULT 0,
    rows_revised                INTEGER NOT NULL DEFAULT 0,
    flags_raised                INTEGER NOT NULL DEFAULT 0,
    http_requests_count         INTEGER NOT NULL DEFAULT 0,
    duration_ms                 BIGINT,
    bronze_snapshot_path        VARCHAR,
    error_summary               TEXT,
    diagnostics_json            JSON
);

-- 3. OBSERVATIONS (TIDY / LONG, VINTAGE-AWARE)
CREATE TABLE IF NOT EXISTS observations (
    series_uid                  VARCHAR NOT NULL,
    canonical_id                VARCHAR NOT NULL,
    obs_date                    DATE NOT NULL,
    period_label                VARCHAR NOT NULL,
    vintage_date                DATE NOT NULL,
    value_raw                   DOUBLE NOT NULL,
    value_canonical             DOUBLE NOT NULL,
    is_latest_vintage           BOOLEAN NOT NULL DEFAULT TRUE,
    is_provisional              BOOLEAN NOT NULL DEFAULT FALSE,
    quality_status              VARCHAR NOT NULL DEFAULT 'OK',
    run_id                      VARCHAR NOT NULL,
    ingested_at                 TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (series_uid, obs_date, vintage_date)
);

CREATE INDEX IF NOT EXISTS idx_obs_canonical_date
    ON observations (canonical_id, obs_date);

CREATE INDEX IF NOT EXISTS idx_obs_series_date
    ON observations (series_uid, obs_date);

-- 4. DATA QUALITY FLAGS
CREATE TABLE IF NOT EXISTS data_quality_flags (
    flag_id                     VARCHAR PRIMARY KEY,
    run_id                      VARCHAR NOT NULL,
    series_uid                  VARCHAR NOT NULL,
    canonical_id                VARCHAR NOT NULL,
    obs_date                    DATE,
    check_type                  VARCHAR NOT NULL,
    severity                    VARCHAR NOT NULL,
    observed_value              DOUBLE,
    reference_value             DOUBLE,
    metric_score                DOUBLE,
    threshold_value             DOUBLE,
    resolution_status           VARCHAR NOT NULL DEFAULT 'OPEN',
    details                     TEXT,
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 5. FORECASTS (MULTI-MODEL CLASS, MULTI-HORIZON, BACKTEST-READY)
CREATE TABLE IF NOT EXISTS forecasts (
    forecast_id                 VARCHAR PRIMARY KEY,
    model_run_id                VARCHAR NOT NULL,
    canonical_id                VARCHAR NOT NULL,
    model_family                VARCHAR NOT NULL,
    model_id                    VARCHAR NOT NULL,
    model_version               VARCHAR NOT NULL,
    origin_date                 DATE NOT NULL,
    is_backtest                 BOOLEAN NOT NULL DEFAULT FALSE,
    target_date                 DATE NOT NULL,
    target_period_label         VARCHAR NOT NULL,
    horizon_steps               SMALLINT NOT NULL,
    horizon_unit                VARCHAR NOT NULL,
    horizon_bucket              VARCHAR NOT NULL,
    target_transform            VARCHAR NOT NULL,
    point_forecast              DOUBLE NOT NULL,
    q10                         DOUBLE,
    q25                         DOUBLE,
    q50                         DOUBLE,
    q75                         DOUBLE,
    q90                         DOUBLE,
    std_error                   DOUBLE,
    backtest_rmse_ratio_vs_ar   DOUBLE,
    drivers_json                JSON,
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_forecasts_canonical_target
    ON forecasts (canonical_id, target_date);

-- 5B. OUT-OF-SAMPLE BACKTEST METRICS LEADERBOARD
CREATE TABLE IF NOT EXISTS model_backtest_metrics (
    metric_id                   VARCHAR PRIMARY KEY,
    model_run_id                VARCHAR NOT NULL,
    country_iso                 VARCHAR NOT NULL,
    canonical_id                VARCHAR NOT NULL,
    model_family                VARCHAR NOT NULL,
    model_id                    VARCHAR NOT NULL,
    horizon_steps               SMALLINT NOT NULL,
    n_eval_origins              INTEGER NOT NULL,
    rmse                        DOUBLE,
    mae                         DOUBLE,
    crps                        DOUBLE,
    rmse_ratio_vs_benchmark     DOUBLE,
    directional_hit_rate        DOUBLE,
    ensemble_weight             DOUBLE,
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 6. RELEASE EVENTS (POWERS "GROUPED BY RELEASE DATE" & SURPRISE TRACKING)
CREATE TABLE IF NOT EXISTS release_events (
    event_id                    VARCHAR PRIMARY KEY,
    canonical_id                VARCHAR NOT NULL,
    obs_date                    DATE NOT NULL,
    period_label                VARCHAR NOT NULL,
    release_date                DATE NOT NULL,
    release_source              VARCHAR NOT NULL,
    actual_transform_value      DOUBLE,
    prior_period_value          DOUBLE,
    prior_vintage_revision      DOUBLE,
    model_expected_value        DOUBLE,
    surprise_zscore             DOUBLE,
    next_expected_release_date  DATE,
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_releases_date
    ON release_events (release_date DESC, canonical_id);

-- 7. SOVEREIGN YIELD CURVES (OFFICIAL ZERO-COUPON, REAL/TIPS, & BENCHMARK CURVES)
CREATE TABLE IF NOT EXISTS yield_curves (
    country_iso                 VARCHAR NOT NULL,
    curve_type                  VARCHAR NOT NULL,           -- 'NOMINAL_ZERO' | 'REAL_ZERO' | 'BENCHMARK_PAR'
    obs_date                    DATE NOT NULL,
    tenor_years                 DOUBLE NOT NULL,            -- e.g. 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0
    yield_pct                   DOUBLE NOT NULL,
    source_method               VARCHAR NOT NULL,           -- 'OFFICIAL_ZERO_COUPON' | 'OFFICIAL_BENCHMARK' | 'NSS_FITTED'
    provider                    VARCHAR NOT NULL,           -- 'FRB_GSW' | 'ECB_YC' | 'BUNDESBANK_BBSIS' | 'BOE_GLC' | 'RBA_F17' | 'BDF_WEBSTAT' | 'JAPAN_MOF' | 'BOC_VALET' | 'NORGES_BANK' | 'SNB'
    ingested_at                 TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (country_iso, curve_type, obs_date, tenor_years)
);

CREATE INDEX IF NOT EXISTS idx_yc_country_date
    ON yield_curves (country_iso, curve_type, obs_date DESC);

-- 8. SVENSSON / NSS CURVE PARAMETERS & DAILY CURVE ANALYTICS
CREATE TABLE IF NOT EXISTS yield_curve_params (
    country_iso                 VARCHAR NOT NULL,
    curve_type                  VARCHAR NOT NULL,           -- 'NOMINAL_ZERO' | 'REAL_ZERO'
    obs_date                    DATE NOT NULL,
    param_source                VARCHAR NOT NULL,           -- 'OFFICIAL_CENTRAL_BANK' | 'ECONWATCH_NSS_FIT'
    provider                    VARCHAR NOT NULL,
    beta0                       DOUBLE,
    beta1                       DOUBLE,
    beta2                       DOUBLE,
    beta3                       DOUBLE,
    tau1                        DOUBLE,
    tau2                        DOUBLE,
    fit_rmse_bps                DOUBLE,
    y02                         DOUBLE,
    y05                         DOUBLE,
    y10                         DOUBLE,
    y30                         DOUBLE,
    slope_2s10s_bps             DOUBLE,
    slope_5s30s_bps             DOUBLE,
    fly_2s5s10s_bps             DOUBLE,
    carry_roll_3m_10y_bps       DOUBLE,
    ingested_at                 TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (country_iso, curve_type, obs_date)
);

-- 8B. DAILY SOVEREIGN TERM PREMIUM DECOMPOSITION (5-FACTOR ACM, EZ JOINT 5F, & 3-FACTOR NS)
CREATE TABLE IF NOT EXISTS yield_curve_term_premium (
    country_iso                 VARCHAR NOT NULL,
    curve_type                  VARCHAR NOT NULL,           -- 'NOMINAL_ZERO'
    obs_date                    DATE NOT NULL,
    model_id                    VARCHAR NOT NULL,           -- 'ACM_5F' | 'EZ_JOINT_5F' | 'NS_3F'
    n_factors                   SMALLINT NOT NULL,          -- 5 | 3
    y10_observed_pct            DOUBLE NOT NULL,
    y10_fitted_pct              DOUBLE NOT NULL,
    y10_expected_rate_pct       DOUBLE NOT NULL,
    term_premium_10y_pct        DOUBLE NOT NULL,
    term_premium_10y_bps        DOUBLE NOT NULL,
    core_term_premium_10y_bps   DOUBLE,
    sovereign_spread_10y_bps    DOUBLE,
    fit_rmse_bps                DOUBLE NOT NULL,
    sample_start_date           DATE NOT NULL,
    sample_obs_days             INTEGER NOT NULL,
    updated_at                  TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (country_iso, curve_type, obs_date)
);

-- 9. GLOBAL & CROSS-CUTTING INDICATORS (FINANCIAL CONDITIONS, GLOBAL TRADE, COMMODITIES)
CREATE TABLE IF NOT EXISTS global_series (
    series_key                  VARCHAR PRIMARY KEY,
    domain                      VARCHAR NOT NULL,           -- 'FINANCIAL_CONDITIONS' | 'GLOBAL_TRADE' | 'COMMODITIES'
    subgroup                    VARCHAR NOT NULL,           -- e.g. 'OFR_FSI' | 'ECB_CISS' | 'CPB_TRADE' | 'WB_INDICES'
    region_or_iso               VARCHAR,                    -- e.g. 'WLD' | 'USA' | 'EA20' | 'CPB_EA'
    name                        VARCHAR NOT NULL,
    short_name                  VARCHAR NOT NULL,
    provider                    VARCHAR NOT NULL,
    frequency                   VARCHAR NOT NULL,           -- 'D' | 'W' | 'M'
    cadence_group               VARCHAR NOT NULL DEFAULT 'hf', -- 'hf' | 'monthly'
    units                       VARCHAR NOT NULL,
    display_multiplier          DOUBLE NOT NULL DEFAULT 1.0,
    scale_kind                  VARCHAR NOT NULL,           -- 'zero_centered' | 'bounded_01' | 'gdp_pp' | 'bps' | 'index' | 'price'
    polarity                    VARCHAR,                    -- 'higher_is_stress' | 'higher_is_tighter' | 'higher_is_expansionary' | NULL
    write_mode                  VARCHAR NOT NULL DEFAULT 'upsert', -- 'full_replace' | 'upsert' | 'append_only'
    staleness_days              INTEGER NOT NULL DEFAULT 14,
    is_component                BOOLEAN NOT NULL DEFAULT FALSE,
    parent_key                  VARCHAR,
    alias_provider              VARCHAR,
    alias_series_id             VARCHAR,
    source_url                  VARCHAR,
    source_vintage              VARCHAR,
    availability_rule           VARCHAR DEFAULT 'TRADING_DAY',
    gar_pub_lag_days            INTEGER DEFAULT 0,
    revises_history             BOOLEAN DEFAULT FALSE,
    updated_at                  TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

ALTER TABLE global_series ADD COLUMN IF NOT EXISTS availability_rule VARCHAR;
ALTER TABLE global_series ADD COLUMN IF NOT EXISTS gar_pub_lag_days INTEGER;
ALTER TABLE global_series ADD COLUMN IF NOT EXISTS revises_history BOOLEAN;

CREATE TABLE IF NOT EXISTS global_observations (
    series_key                  VARCHAR NOT NULL,
    obs_date                    DATE NOT NULL,
    period_label                VARCHAR NOT NULL,
    value                       DOUBLE NOT NULL,
    ingested_at                 TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (series_key, obs_date)
);

CREATE INDEX IF NOT EXISTS idx_global_obs_key_date
    ON global_observations (series_key, obs_date DESC);

CREATE TABLE IF NOT EXISTS global_ingest_status (
    connector_id                VARCHAR PRIMARY KEY,
    last_run_at                 TIMESTAMPTZ NOT NULL,
    last_success_at             TIMESTAMPTZ,
    status                      VARCHAR NOT NULL,           -- 'OK' | 'FAILED' | 'STALE'
    rows_written                INTEGER NOT NULL DEFAULT 0,
    source_vintage              VARCHAR,
    error_message               TEXT
);

-- ============================================================================
-- CANONICAL GOLD SERIES SELECTION VIEW
-- Resolves active non-quarantined series per canonical_id by lowest priority_rank
-- that actually has ingested observations.
-- ============================================================================
CREATE OR REPLACE VIEW v_selected_series AS
WITH series_stats AS (
    SELECT
        r.series_uid,
        r.canonical_id,
        r.priority_rank,
        COUNT(o.obs_date) AS obs_count,
        MAX(o.obs_date) AS latest_obs_date,
        EXISTS (
            SELECT 1
            FROM data_quality_flags f
            WHERE f.series_uid = r.series_uid
              AND f.severity = 'CRITICAL_QUARANTINE'
              AND f.resolution_status = 'OPEN'
        ) AS has_open_quarantine
    FROM series_registry r
    LEFT JOIN observations o
        ON r.series_uid = o.series_uid
       AND o.is_latest_vintage = TRUE
       AND o.quality_status != 'QUARANTINED'
    WHERE r.is_active = TRUE
      AND r.publication_status != 'NOT_PUBLISHED_IN_ECONOMY'
    GROUP BY r.series_uid, r.canonical_id, r.priority_rank
),
ranked AS (
    SELECT
        series_uid,
        canonical_id,
        priority_rank,
        obs_count,
        latest_obs_date,
        has_open_quarantine,
        MAX(CASE WHEN obs_count > 0 AND NOT has_open_quarantine THEN latest_obs_date END)
            OVER (PARTITION BY canonical_id) AS max_fresh_obs_date
    FROM series_stats
),
ordered AS (
    SELECT
        series_uid,
        canonical_id,
        priority_rank,
        obs_count,
        latest_obs_date,
        ROW_NUMBER() OVER (
            PARTITION BY canonical_id
            ORDER BY
                CASE WHEN obs_count > 0 THEN 0 ELSE 1 END ASC,
                CASE WHEN has_open_quarantine THEN 1 ELSE 0 END ASC,
                -- Prevent broken 1-point rank-1 feeds from shadowing multi-year rank-2 peers
                CASE WHEN obs_count >= 12 THEN 0 ELSE 1 END ASC,
                -- Fail over automatically from a dead/frozen rank-1 series (>12 months staler than freshest peer)
                CASE
                    WHEN max_fresh_obs_date IS NOT NULL
                     AND latest_obs_date IS NOT NULL
                     AND (max_fresh_obs_date - latest_obs_date) > 365
                    THEN 1 ELSE 0
                END ASC,
                priority_rank ASC
        ) AS rn
    FROM ranked
)
SELECT series_uid, canonical_id, priority_rank, obs_count, latest_obs_date
FROM ordered
WHERE rn = 1;

CREATE OR REPLACE VIEW v_gold_observations AS
SELECT
    r.canonical_id,
    r.series_uid,
    r.country_iso,
    r.country_tier,
    r.indicator_code,
    r.category,
    r.provider,
    r.frequency,
    r.seasonal_adj,
    r.units,
    r.currency,
    r.transform,
    o.obs_date,
    o.period_label,
    o.vintage_date,
    o.value_raw,
    o.value_canonical,
    o.is_provisional,
    o.quality_status
FROM v_selected_series s
JOIN series_registry r ON s.series_uid = r.series_uid
JOIN observations o
    ON s.series_uid = o.series_uid
   AND o.is_latest_vintage = TRUE
   AND o.quality_status != 'QUARANTINED';

-- ============================================================================
-- 10. HIGH-FREQUENCY GROWTH-AT-RISK (GaR) & EARLY WARNING SYSTEM (EWS) MONITOR
-- ============================================================================
CREATE TABLE IF NOT EXISTS gar_fci_weekly (
    country_iso                 VARCHAR NOT NULL,
    obs_date                    DATE NOT NULL,              -- Always week-ending Friday
    data_through_date           DATE NOT NULL,              -- Actual latest trading date inside week
    is_partial                  BOOLEAN NOT NULL DEFAULT FALSE,
    period_label                VARCHAR NOT NULL,
    fci_ewma13w                 DOUBLE NOT NULL,            -- 13w-truncated causal EWMA (hl=4w, unit 15Y MAD)
    fci_spot_1w                 DOUBLE NOT NULL,            -- Unsmoothed weekly spot FCI (unit 15Y MAD)
    fci_percentile              DOUBLE,
    regime_label                VARCHAR NOT NULL,           -- 'Loose' | 'Normal' | 'Tight' | 'Stressed'
    fci_tier                    VARCHAR NOT NULL,           -- 'DAILY_CURVE_6LEG' | 'MONTHLY_YIELD_6LEG' | 'SHORT_RATE_5LEG'
    coverage_weight             DOUBLE NOT NULL,
    fci_scale_s                 DOUBLE NOT NULL,            -- Causal 15Y MAD denominator
    chg_1w                      DOUBLE,
    chg_4w                      DOUBLE,
    chg_13w                     DOUBLE,
    rates_short_contrib         DOUBLE,
    term_curve_contrib          DOUBLE,
    credit_stress_contrib       DOUBLE,
    equity_price_contrib        DOUBLE,
    market_vol_contrib          DOUBLE,
    external_fx_contrib         DOUBLE,
    components_json             JSON,
    model_run_id                VARCHAR NOT NULL,
    updated_at                  TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (country_iso, obs_date)
);

CREATE TABLE IF NOT EXISTS gar_ews_quarterly (
    country_iso                 VARCHAR NOT NULL,
    obs_date                    DATE NOT NULL,
    period_label                VARCHAR NOT NULL,
    ews_zscore                  DOUBLE NOT NULL,
    ews_score_0_100             DOUBLE NOT NULL,
    regime_label                VARCHAR NOT NULL,           -- 'Low' | 'Moderate' | 'Elevated' | 'High'
    coverage_weight             DOUBLE NOT NULL,
    credit_boom_z               DOUBLE,
    housing_val_z               DOUBLE,
    external_deficit_z          DOUBLE,
    reer_overval_z              DOUBLE,
    credit_gap_pp               DOUBLE,
    credit_3y_chg_pp            DOUBLE,
    private_dsr_pct             DOUBLE,
    real_house_3y_pct           DOUBLE,
    ca_gdp_pct                  DOUBLE,
    reer_misalign_pct           DOUBLE,
    pillars_json                JSON,
    model_run_id                VARCHAR NOT NULL,
    updated_at                  TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (country_iso, obs_date)
);

CREATE TABLE IF NOT EXISTS gar_model_params (
    country_iso                 VARCHAR NOT NULL,
    origin_date                 DATE NOT NULL,
    as_of_week_date             DATE NOT NULL,
    horizon_quarters            SMALLINT NOT NULL,          -- 1 | 4
    tau                         DOUBLE NOT NULL,            -- 0.05 | 0.10 | 0.25 | 0.50 | 0.75 | 0.90
    model_id                    VARCHAR NOT NULL,           -- 'GAR_HIERARCHICAL' | ...
    alpha                       DOUBLE NOT NULL,
    beta_json                   JSON NOT NULL,
    mu_y                        DOUBLE NOT NULL,
    sigma_y                     DOUBLE NOT NULL,
    fci_scale_s                 DOUBLE NOT NULL,
    active_weights_json         JSON NOT NULL,
    x_json                      JSON NOT NULL,              -- Exact X_w snapshot (lagged GDP, activity, 6 FCI blocks, g)
    lambda_used                 DOUBLE NOT NULL,
    n_train_pairs               INTEGER NOT NULL,
    model_run_id                VARCHAR NOT NULL,
    updated_at                  TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (country_iso, origin_date, as_of_week_date, horizon_quarters, tau, model_id)
);

CREATE TABLE IF NOT EXISTS gar_distributions (
    country_iso                 VARCHAR NOT NULL,
    origin_date                 DATE NOT NULL,
    as_of_week_date             DATE NOT NULL,
    horizon_quarters            SMALLINT NOT NULL,          -- 1 | 4
    target_date                 DATE NOT NULL,
    target_period_label         VARCHAR NOT NULL,
    target_transform            VARCHAR NOT NULL,           -- 'QOQ_SAAR' | 'YOY_PCT'
    model_id                    VARCHAR NOT NULL,           -- 'GAR_HIERARCHICAL' | 'BENCH_QR_NO_FCI' | 'BENCH_LOC_SHIFT' | 'BENCH_AR1_GAUSS' | 'BENCH_UNCOND'
    estimation_kind             VARCHAR NOT NULL,           -- 'LIVE_REALTIME' | 'PSEUDO_OOS' | 'INSAMPLE_REFIT'
    info_lag_g                  SMALLINT NOT NULL,
    q05_raw                     DOUBLE NOT NULL,
    q05                         DOUBLE NOT NULL,            -- Official CFG-sorted GaR 5%
    q10                         DOUBLE NOT NULL,
    q25                         DOUBLE,
    q50                         DOUBLE NOT NULL,
    q75                         DOUBLE,
    q90                         DOUBLE,
    skewt_xi                    DOUBLE,
    skewt_omega                 DOUBLE,
    skewt_alpha                 DOUBLE,
    skewt_nu                    DOUBLE,
    fit_status                  VARCHAR,                    -- 'OK' | 'FALLBACK_LINEAR' | 'SKIPPED_HISTORY'
    fit_rmse                    DOUBLE,
    gar_5pct                    DOUBLE NOT NULL,            -- Identical to q05
    es_5pct                     DOUBLE,                     -- Skew-t implied ES 5% (fixed pooled nu)
    prob_below_zero             DOUBLE,
    prob_growth_recession       DOUBLE,
    downside_skew               DOUBLE,
    data_sufficiency_status     VARCHAR NOT NULL DEFAULT 'FULL', -- 'FULL' | 'PRIOR_DOMINATED'
    chg_1w_gar5                 DOUBLE,
    chg_4w_gar5                 DOUBLE,
    chg_13w_gar5                DOUBLE,
    attribution_json            JSON,
    density_grid_json           JSON,                       -- Precomputed 61-pt server PDF grids (live only)
    model_run_id                VARCHAR NOT NULL,
    updated_at                  TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (country_iso, origin_date, as_of_week_date, horizon_quarters, target_date, model_id, estimation_kind)
);

CREATE TABLE IF NOT EXISTS gar_backtest_metrics (
    country_iso                 VARCHAR NOT NULL,           -- ISO3 or '__POOLED__'
    horizon_quarters            SMALLINT NOT NULL,          -- 1 | 4
    model_id                    VARCHAR NOT NULL,
    eval_sample                 VARCHAR NOT NULL,           -- 'FULL' | 'EX_COVID'
    target_transform            VARCHAR NOT NULL,           -- 'QOQ_SAAR' | 'YOY_PCT' | 'STANDARDIZED'
    n_eval_origins              INTEGER NOT NULL,
    n_hits_q05                  INTEGER NOT NULL,
    emp_cov_q05                 DOUBLE NOT NULL,
    cov_ci_low_q05              DOUBLE NOT NULL,            -- Clopper-Pearson 95% low (or block-bootstrap for pooled)
    cov_ci_high_q05             DOUBLE NOT NULL,            -- Clopper-Pearson 95% high
    emp_cov_q10                 DOUBLE,
    emp_cov_80                  DOUBLE,
    pinball_q05                 DOUBLE NOT NULL,
    pinball_q10                 DOUBLE,
    pinball_q50                 DOUBLE NOT NULL,
    tail_qw_crps                DOUBLE,
    qsr_q05_vs_nofci            DOUBLE,
    qsr_q05_vs_locshift         DOUBLE,
    qsr_q05_vs_ar1              DOUBLE,
    qsr_q05_vs_uncond           DOUBLE,
    dm_pval_vs_nofci            DOUBLE,                     -- Time-clustered Diebold-Mariano p-value
    dm_pval_vs_ar1              DOUBLE,
    dq_pooled_pval              DOUBLE,                     -- Pooled time-clustered DQ (lags >= h)
    model_run_id                VARCHAR NOT NULL,
    updated_at                  TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (country_iso, horizon_quarters, model_id, eval_sample)
);

-- ============================================================================
-- PROVIDER DATASET SYNC STATE (e.g. OECD SDMX contentconstraint ValidFrom)
-- Allows incremental metadata pre-checks to skip unchanged dataflow downloads.
-- ============================================================================
CREATE TABLE IF NOT EXISTS provider_sync_state (
    provider                    VARCHAR NOT NULL,
    dataset_key                 VARCHAR NOT NULL,
    remote_version              VARCHAR,
    request_signature           VARCHAR,
    succeeded_uids              JSON,
    last_synced_at              TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (provider, dataset_key)
);
