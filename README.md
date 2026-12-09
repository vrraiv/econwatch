# EconWatch

**Live Dashboard:** [https://econwatch.vikramrai.com](https://econwatch.vikramrai.com)

Local-first, **$0-data-cost Global Macro & Financial Forecasting Warehouse** and **Cloudflare Workers Static Edge Dashboard** tracking **49 global economies** across **7 macro & financial themes**, **10 official G10 sovereign yield curves**, **5 econometric forecasting models + Conformalized Stacked Ensemble**, and **weekly macro refresh & forecast-driver tracking**.

| Production Snapshot | Current Scale |
| :--- | :--- |
| **Live URL** | `https://econwatch.vikramrai.com` (Cloudflare Workers Static Assets) |
| **Active Economies** | **49** (13 G10 + Euro Area, G20 non-G10, OECD, and major EMs) |
| **Canonical Indicators** | **57** across 7 themes (`1,430` active canonical series, `3,634` provider mappings) |
| **Sovereign Yield Curves** | **12** official nominal zero-coupon/benchmark curves (incl. `EA20` AAA, `EA20_ALL` All Govts, `ESP` BdE) + **2** TIPS/Real zero curves + **Daily 10Y Term Premium (`5F ACM`, `EZ Joint 5F`, `3F NS`)** |
| **FX Fair Value Models** | **39** currency zones (`BEER` DOLS+ECM, `BS-PPP`, `STFV`, `BIS Broad REER`, `11` commodities) |
| **G10 Forecast Projections** | **3,325** active projections (`Q0` through `+8Q`, native QoQ SAAR & compounded YoY) |
| **Published Static Shards** | **66** JSON shards (~47 MB uncompressed; streamed from Cloudflare R2 `econwatch-data`) |
| **Recurring Cost** | **$0/month** data feeds + **$0/month** static edge hosting |

---

## Architecture ("Local Compute, Edge Static Delivery")

```text
  $0 Public APIs & Official National Sources (18 Macro/Market + 10 Yield Curve Feeds)
                                      │
                                      ▼
  ┌────────────────────────────────────────────────────────────────────────────┐
  │  LOCAL PYTHON WAREHOUSE (uv / Python 3.12 / Polars / DuckDB / Statsmodels) │
  │  1. Bronze Parquet  (data/bronze/)         Immutable raw provider pulls    │
  │  2. Silver DuckDB   (data/warehouse/)      Registry, vintages, hygiene,    │
  │                                            NSS curves, forecasts, backtests│
  │  3. Weekly Reports  (reports/weekly/*.json) Version-controlled briefings   │
  │  4. Static Compiler (econwatch publish --r2) Local cache + R2 sync         │
  └──────────────────────────┬─────────────────────────────┬───────────────────┘
                             │ UI (Git / Wrangler)         │ /data/v1/*.json (R2)
                             ▼                             ▼
  ┌────────────────────────────────────────────────────────────────────────────┐
  │  CLOUDFLARE WORKERS + R2 (`https://econwatch.vikramrai.com`)               │
  │  - Static Assets (`web/dist/`): Vite + React 19 + ECharts + Tailwind v4    │
  │  - Worker Entrypoint (`web/worker.ts`): streams `/data/*` from R2 bucket   │
  │    `econwatch-data` with ETag/304 & Cache-Control; decouples data from UI  │
  └────────────────────────────────────────────────────────────────────────────┘
```

---

## Dashboard Workspaces (10 Tabs)

All charts share a unified [ChartShell.tsx](web/src/components/ChartShell.tsx) template (de-duplicated 10-color high-contrast palette, HiDPI canvas rendering, `tabular-nums` self-hosted Inter Variable & JetBrains Mono Variable typography, non-overlapping titles/legends, and mobile touch-scroll safeguards).

| Tab | Purpose & Key Features |
| :--- | :--- |
| **1. Regime Matrix** | Cross-country heatmap across 49 economies with 5-year Z-score badges, Tier/Region/Search filters, Headline Core (12), Real GDP Expenditure Breakdown (10), and all 7 macro themes. |
| **2. Weekly Tracking** | Version-controlled weekly executive briefing ([WeeklyTracking.tsx](web/src/components/WeeklyTracking.tsx)): edition selector (`2026-W50`+), G10 forecast moves + top 45-day Banbura-Modugno drivers, filterable official release highlights, and curated Macro & PMI news scan. |
| **3. Change Monitor** | Vintage-aware since-date theme heatmap ([ChangeHeatmap.tsx](web/src/components/ChangeHeatmap.tsx)) showing improving vs. declining indicator counts by economy & theme since any chosen date, with `Release / Vintage Date` vs. `Reference Period` basis selector and drill-down drawer. |
| **4. By Economy** | Deep-dive single-economy terminal with Canonical / YoY / Sequential / Raw Level transforms, `3Y / 5Y / 10Y / MAX` ranges, CSV export, and ALFRED point-in-time vintage revision tables. |
| **5. By Theme** | Cross-country overlay chart with quick regional/group baskets (`G7 + EA20`, `Major EMs`, `APAC`, `Europe`, `LatAm`) and custom multi-country selection. |
| **6. Yield Curves** | Proportional `0–30Y` cross-country zero-coupon overlay, **Daily 10Y Term Premium Studio** (**5-Factor ACM** on `USA`, `GBR`; **Joint €STR+Bund 5-Factor (`r*=2%`)** enforcing one shared Eurozone `10Y EH` + exact `Core Bund TP + Sovereign Spread` decomposition across `DEU`, `EA20` AAA, `EA20_ALL` All Govts, `FRA`, `ESP`; **3-Factor Affine Nelson–Siegel** on `JPN`, `CAN`, `CHE`, `AUS`, `NOR`), Nominal vs. Real/TIPS toggle, historical curve replay + instantaneous forward curve, daily `2s10s` slope history, and Svensson $\beta_0/\beta_1$ + `3M` carry-and-roll matrix. |
| **7. FX Valuation** | Global FX Fair Value Studio ([FxValuationStudio.tsx](web/src/components/FxValuationStudio.tsx)) across **39 currency zones** (`G10 Float`, `Liquid EM`, `Managed/Peg`): cross-currency misalignment bar chart (`BEER`, `STFV`, `BS-PPP`, `BIS Broad REER`), historical Spot vs. BEER Fair Value (`±1σ` band) & Relative PPP chart, fundamental driver breakdown (real yield diffs, country-specific commodity Terms of Trade, CA/GDP, Balassa–Samuelson productivity), ECM half-life, and live USD commodity benchmark strip. |
| **8. Forecast Studio** | Interactive conformal fan chart (`50%` & `80%` bands) + model overlay toggles, **30D / 45D / 60D / 90D Banbura-Modugno forecast-driver attribution**, convex stacking weights, Bottom-Up GDP expenditure decomposition, IMF WEO-style regional GDP table (`YoY %` & `QoQ SAAR %` toggle), Nowcast Studio, Macro Horizon Matrix (`Q0–Q+8`), Yield Path Matrix, and sortable OOS Backtest Leaderboard. |
| **9. By Release Date** | Sortable, searchable stream of latest canonical prints with actual, prior, vintage revision $\Delta$, and next expected release date. |
| **10. Data Hygiene** | Live telemetry of recent ETL ingestion runs and open staleness/outlier/rebase quarantine flags. |

---

## Data Universe & Connectors ($0 Official Feeds)

Series resolution uses a declarative YAML registry ([config/](config/)) with priority-ranked providers (`priority_rank = 1, 2, ...`). If a Rank-1 feed is quarantined or unavailable, the Silver selection view (`v_selected_series`) automatically fails over to Rank-2.

### Macro, Survey & Market Connectors (`src/econwatch/connectors/`)

| Provider Key | Module | Coverage |
| :--- | :--- | :--- |
| `FRED` / `ALFRED` | [fred_alfred.py](src/econwatch/connectors/fred_alfred.py) | US macro, NY Fed Empire State Mfg (`PMI_MFG_SURVEY`), rates, spreads, and point-in-time ALFRED vintage revisions |
| `US_CENSUS` | [us_census.py](src/econwatch/connectors/us_census.py) | Official US Census Bureau retail sales, housing, and goods trade |
| `EUROSTAT_DIRECT` | [eurostat_direct.py](src/econwatch/connectors/eurostat_direct.py) | Direct Eurostat SDMX JSON for Euro Area + European national accounts, HICP, IP, retail, labor, and construction |
| `OECD_DIRECT` | [oecd_direct.py](src/econwatch/connectors/oecd_direct.py) | Direct OECD SDMX for quarterly GDP (incl. China, India, Indonesia, Saudi Arabia, South Africa, Korea, Chile, Brazil), monthly/quarterly Business Tendency Surveys (`PMI_MFG_SURVEY`, BoJ Tankan, BoC BOS, NAB, NZIER), and OECD Composite Leading Indicators (`OECD_CLI`) |
| `IMF_SDMX` | [imf_sdmx.py](src/econwatch/connectors/imf_sdmx.py) | Direct IMF SDMX monthly CPI sweep across 35 global economies + EM macro series |
| `STATCAN_WDS` | [statcan_wds.py](src/econwatch/connectors/statcan_wds.py) | Zero-lag Statistics Canada Web Data Service quarterly Real GDP |
| `ABS_DIRECT` | [abs_direct.py](src/econwatch/connectors/abs_direct.py) | Zero-lag Australian Bureau of Statistics SDMX quarterly Real GDP |
| `HK_CENSTATD` | [hk_censtatd.py](src/econwatch/connectors/hk_censtatd.py) | Hong Kong Census & Statistics Dept quarterly Real GDP |
| `SINGSTAT` / `OPENDOSM` | [singstat_opendosm.py](src/econwatch/connectors/singstat_opendosm.py) | Singapore SingStat & Malaysia OpenDOSM quarterly Real GDP |
| `DGBAS_TAIWAN` | [dgbas_taiwan.py](src/econwatch/connectors/dgbas_taiwan.py) | Taiwan DGBAS direct quarterly Real GDP & monthly CPI |
| `BCRP_PERU` | [bcrp_peru.py](src/econwatch/connectors/bcrp_peru.py) | Banco Central de Reserva del Perú quarterly GDP & monthly CPI |
| `BCRA_ARG` | [bcra_argentina.py](src/econwatch/connectors/bcra_argentina.py) | Banco Central de la República Argentina inflation & policy data |
| `BOC_VALET` | [boc_valet.py](src/econwatch/connectors/boc_valet.py) | Bank of Canada Valet rates, core CPI measures, and FX |
| `BIS_SDMX` | [bis_sdmx.py](src/econwatch/connectors/bis_sdmx.py) | BIS central bank policy rates, real property prices, and **Broad REER (`WS_EER`, 46 economies)** |
| `DBNOMICS` | [dbnomics.py](src/econwatch/connectors/dbnomics.py) | Broad OECD/Eurostat/IMF/BIS fallback templates |
| `WORLD_BANK` | [world_bank.py](src/econwatch/connectors/world_bank.py) | World Bank WDI annual structural fallbacks |
| `IMF_DATAMAPPER` | [imf_datamapper.py](src/econwatch/connectors/imf_datamapper.py) | IMF WEO fiscal/external ratio fallbacks |
| `YFINANCE` / `STOOQ` | [markets.py](src/econwatch/connectors/markets.py) | Daily equity benchmarks and spot FX rates |

### Official G10 Yield Curve Feeds (`src/econwatch/markets/curve_connectors.py`)

- **Official Zero-Coupon & Svensson Weights:** US Federal Reserve GSW (Nominal + TIPS Real), ECB Euro Area (`YC` `G_N_A` AAA + `G_N_C` All Sovereigns + spliced `EONIA`/`€STR`), Deutsche Bundesbank (`BBSIS`), Bank of England GLC (Nominal + Real), RBA (`F17-1`), and Swiss National Bank (`rendoblid`).
- **Official Benchmark Curves + Par-to-Zero Bootstrap & Variable-Projection NSS Fitter ([nss.py](src/econwatch/markets/nss.py)):** Banque de France Webstat direct OAT (`FRMOYTEC` `1Y–30Y`), Banco de España Letras & Bonos/Obligaciones (`TI_1_3` `3M–15Y`), Japan Ministry of Finance JGB (`1Y–40Y`), Bank of Canada Valet (`3M–30Y`), and Norges Bank (`3M–10Y`).

### Note on PMI Coverage
S&P Global PMI release PDFs are copyright/ToS-restricted for automated scraping and lack multi-year historical data tables for backtesting. EconWatch instead models **free official manufacturing & business survey proxies** (`PMI_MFG_SURVEY` + `OECD_CLI`, 15–55 years of history) inside the econometric panel while capturing qualitative S&P Global / ISM / NBS PMI headlines inside the **Weekly Tracking** news scan.

---

## Data Hygiene, Vintages & Transforms

- **Strict Period-End Alignment:** All quarterly, monthly, and annual observations normalize to calendar period-end dates (`YYYY-MM-DD`).
- **Automated Hygiene Gates ([checks.py](src/econwatch/quality/checks.py)):**
  - **12-Period Overlap Base-Shift Quarantine:** Detects unannounced index rebases or `100x` unit shifts (`> 20%` median ratio jump) and quarantines the pull before Gold Parquet export, triggering automatic Rank-2 failover (bypassable explicitly with `--allow-rebase`).
  - **Rolling MAD Z-Score Outlier Flagging:** Computed on stationary innovations rather than raw levels.
  - **Lag-Aware Staleness Audit:** Accounts for frequency + `expected_release_lag_days`.
- **Seasonal Adjustment & Splicing ([transforms.py](src/econwatch/quality/transforms.py)):** Automatic STL seasonal adjustment for unadjusted NSA series and backwards splicing where needed.
- **Vintage & Change-Monitor Semantics:**
  - `Release / Vintage Date` tracks when information became known (ALFRED/stored vintages where trustworthy, `obs_date + expected_lag` fallback, and market-close date for daily prices).
  - `Reference Period` filters strictly by economic measurement period (`obs_date`).

---

## Quantitative Forecasting & Driver Attribution Engine (`src/econwatch/forecasting/`)

All 5 model classes operate on **native quarterly log-growth (`GDP_QOQ_LOG` / `GDP_REAL_QOQ_SAAR`)** and compound quarterly growth paths across 4 quarters to produce `GDP_REAL` YoY — eliminating 4-quarter base-effect echoes and cutting `h=0` `BVAR_GLP` YoY RMSE by ~40%.

1. **`BVAR_GLP_SV_GLOBAL` ([bvar_glp.py](src/econwatch/forecasting/models/bvar_glp.py)):** Giannone–Lenza–Primiceri empirical-Bayes Minnesota BVAR with Lenza–Primiceri COVID stochastic volatility scaling and USA global spillover block for ex-US G10 economies.
2. **`DFM_NOWCAST` ([dfm_nowcast.py](src/econwatch/forecasting/models/dfm_nowcast.py)):** Mixed-frequency `DynamicFactorMQ` with exact Mariano–Murasawa `(1, 2, 3, 2, 1)` tent weights on `GDP_QOQ_LOG`, automatic `|r| > 0.985` collinear-survey deduplication, and **fixed-parameter Banbura–Modugno 2-way Shapley Kalman attribution** over `(30, 45, 60, 90)`-day windows answering *"which variable drove the GDP forecast change the most in the last N days?"*
3. **`BOTTOM_UP_GDP` ([bottom_up_gdp.py](src/econwatch/forecasting/models/bottom_up_gdp.py)):** Real GDP expenditure bridge across Consumption, Residential & Non-Residential GFCF, Government, Exports, Imports, and Inventories.
4. **`LP_NONLINEAR` ([local_projections.py](src/econwatch/forecasting/models/local_projections.py)):** Smooth-transition state-dependent Jordà local projections conditioned on financial stress regimes.
5. **`DRA_MACRO_DNS` ([dra_macro_dns.py](src/econwatch/forecasting/models/dra_macro_dns.py)):** Macro-yield Dynamic Nelson–Siegel model using fixed-$\tau$ Diebold–Li Level, Slope, and Curvature factors (`2Y, 5Y, 10Y, 30Y, 2s10s`).
6. **`ENSEMBLE_STACKED` ([backtest_ensemble.py](src/econwatch/forecasting/backtest_ensemble.py)):** Expanding-window out-of-sample backtest solving convex simplex stacking weights against `AR_BENCHMARK` / `RW_YIELD` with finite-sample split-conformal prediction intervals (`q10, q25, q50, q75, q90`).

---

## Cloud Orchestration & Twice-Weekly Tracking Workflow

EconWatch runs completely off-device via a three-part cloud pipeline so GitHub Actions' free-tier `schedule` queue delays never affect timing:

1. **Private R2 Warehouse Sync (`r2://econwatch-data/_warehouse/`):**
   - `uv run econwatch warehouse push` checkpoints DuckDB, gzip-compresses `data/warehouse/econwatch.duckdb` (~72 MB compressed), `data/bronze/manual/boc_yield_curves.csv`, and `.r2_sync_econwatch-data_v1.json`, and uploads them to the private `_warehouse/` prefix (unreachable from [web/worker.ts](web/worker.ts), which restricts public reads to `v1/`).
   - `uv run econwatch warehouse pull` restores the snapshot cleanly on GitHub Actions runners so multi-vintage revision history (`release_events`) and BoC history persist across runs.
2. **Twice-Weekly Full Refresh & Editorial PR (Antigravity Remote Agent → GitHub Actions `workflow_dispatch`):**
   - An **Antigravity Remote Agent** scheduled automation (**Mondays & Thursdays at 7:00 AM `America/New_York`**) dispatches [.github/workflows/econwatch-refresh.yml](.github/workflows/econwatch-refresh.yml) (`mode=full`, `edition=mon|thu`, `open_pr=true`) immediately via GitHub's `workflow_dispatch` API, avoiding multi-hour GitHub cron drift.
   - GitHub Actions pulls `_warehouse/` from R2, runs `registry sync` → `ingest --tier ALL` → `curves ingest` → `quality check --tier ALL` → `forecast run --tier CORE` → `fx run` → `report weekly` → `pytest` → `publish --r2` → `warehouse push`, and opens/updates the PR on `weekly/<YYYY-Www>` (Monday, 7d lookback) or `weekly/<YYYY-Www>-thu` (Thursday, 4d lookback) with `reports/weekly/<EDITION_ID>.json`.
   - Once the workflow completes, the Remote Agent checks out the PR branch, inspects the freshly computed releases & 23-economy 45D Banbura–Modugno forecast movers, runs web searches to populate `newsScan`, commits `reports/weekly/<EDITION_ID>.json`, and writes the PR summary.
   - Pushing `reports/weekly/*.json` triggers [.github/workflows/econwatch-publish-reports.yml](.github/workflows/econwatch-publish-reports.yml), which runs `uv run econwatch report publish --r2` (~15s, no DuckDB required) to push the enriched `v1/reports/weekly_index.json` straight to R2.
3. **Daily Weekday Markets Refresh (Cloudflare Worker Cron → GitHub Actions `workflow_dispatch`):**
   - [web/wrangler.jsonc](web/wrangler.jsonc) runs a weekday cron (`0 22 * * 1-5`, 5:00 PM EST / 6:00 PM EDT) handled by `scheduled()` in [web/worker.ts](web/worker.ts), which dispatches `econwatch-refresh.yml` with `mode=markets_only` (`ingest --provider YFINANCE` + `curves ingest` + `fx run` + `publish --r2` + `warehouse push`) so daily yield curves, 10Y term premia, and FX fair values stay fresh every trading day without waking an AI agent or disturbing weekly report windows.

### Required Cloud Secrets

- **GitHub Repository Secrets (`Settings → Secrets and variables → Actions`):** `CLOUDFLARE_API_TOKEN` (R2 read/write), `CLOUDFLARE_ACCOUNT_ID`, `FRED_API_KEY`, `CENSUS_BUREAU_API_KEY`, and optional `BEA_API_KEY`.
- **Cloudflare Worker Secret (`web/`):** `npx wrangler secret put GH_WORKFLOW_TOKEN` — a fine-grained GitHub PAT with **Actions: Read & Write** on `vrraiv/econwatch` (used by the weekday cron trigger).
- **Antigravity Remote Agent Project:** Attach `vrraiv/econwatch` via GitHub OAuth and (if OAuth lacks `workflow` scope) store the same fine-grained `Actions: Read & Write` PAT as a **Network secret** scoped strictly to `api.github.com`. No FRED, Census, or Cloudflare R2 secrets are needed in the Remote Agent.

---

## Operations Playbook & CLI Reference

### 1. First-Time Setup

```powershell
# Install Python 3.12 dependencies
uv sync

# Configure optional free API keys (FRED & US Census)
Copy-Item .env.example .env

# Install frontend dependencies
npm --prefix web install
```

### 2. Routine Data Refresh, Forecast & Deploy Commands

```powershell
# Sync YAML registry changes into DuckDB
uv run econwatch registry sync

# Full global refresh (49 economies) or targeted refresh
uv run econwatch ingest --tier ALL --start-date 1995-01-01
uv run econwatch ingest --country USA --indicator PMI_MFG_SURVEY
uv run econwatch ingest --provider OECD_DIRECT --tier ALL

# Refresh official G10 sovereign yield curves & NSS parameters
uv run econwatch curves ingest

# Run staleness/outlier hygiene audit & refresh release stream
uv run econwatch quality check --tier ALL

# Re-run CORE (23-economy G10 + Wave 2) multi-model forecasts + backtest + 45D Shapley attribution
uv run econwatch forecast run --tier CORE
uv run econwatch forecast run --country USA

# Re-run FX Fair Value suite (BEER, BS-PPP, STFV, BIS REER & Commodity ToT)
uv run econwatch fx run

# Generate Monday weekly (`YYYY-Www`, 7d) or Thursday late-week (`YYYY-Www-Thu`, 4d) briefing in reports/weekly/
uv run econwatch report weekly --edition mon --days 7
uv run econwatch report weekly --edition thu --days 4

# Fast-publish `v1/reports/weekly_index.json` to R2 from `reports/weekly/*.json` (no DuckDB needed)
uv run econwatch report publish --r2

# Sync private compressed DuckDB warehouse snapshot with Cloudflare R2 (`_warehouse/`)
uv run econwatch warehouse push
uv run econwatch warehouse pull

# Compile static JSON shards locally (for `npm run dev`), or also push live to Cloudflare R2 (`econwatch-data`)
uv run econwatch publish
uv run econwatch publish --r2

# Run unit & pipeline tests (isolated from live web/public/data/v1/)
uv run pytest -v

# Local preview (serves local web/public/data/v1/)
npm --prefix web run dev

# Deploy UI + Worker manually (or push to `main` for Cloudflare Workers Git auto-deploy)
npm run deploy
```

### 3. Ongoing Maintenance & Extension Recipes

- **Add or override a data series for an economy:** Edit the relevant file in [config/overrides/](config/overrides/) or [config/templates/](config/templates/), then run `uv run econwatch registry sync` → `uv run econwatch ingest --country <ISO3>` → `uv run econwatch publish`.
- **Add a new canonical indicator:** Add its metadata to [config/indicators.yaml](config/indicators.yaml), map provider series in `config/overrides/` or `config/templates/`, optionally include it in [panel.py](src/econwatch/forecasting/panel.py) and [dfm_nowcast.py](src/econwatch/forecasting/models/dfm_nowcast.py) if it should feed the DFM, and run `registry sync` + `ingest`.
- **Add a new upstream source connector:** Implement `BaseConnector` in `src/econwatch/connectors/<provider>.py`, register it in [pipeline.py](src/econwatch/pipeline.py), add mappings in `config/`, and run `uv run econwatch ingest --provider <PROVIDER>`.
- **Add a manual rebase exemption:** If an official agency intentionally re-indexes a series (e.g. `2015=100` → `2020=100`), re-ingest that specific series with `--allow-rebase`.
- **Edit or curate weekly commentary:** Update the `newsScan` array in `reports/weekly/<YYYY-Www>.json`, then run `uv run econwatch publish` and redeploy `web/`.

---

## Repository Structure

```text
econwatch/
├── config/                    # Canonical countries (49), indicators (45), templates & overrides
├── reports/weekly/            # Version-controlled weekly tracking briefings (YYYY-Www.json)
├── src/econwatch/
│   ├── cli.py                 # Typer CLI (`registry`, `ingest`, `curves`, `quality`, `forecast`, `report`, `publish`)
│   ├── connectors/            # 18 public macro, survey & market API connectors
│   ├── db/                    # DuckDB Silver schema, views & Gold Parquet exporter
│   ├── forecasting/           # Panel builder, 5 models, Shapley attribution & conformal stacking
│   ├── markets/               # Official G10 yield curve connectors & variable-projection NSS fitter
│   ├── publish/               # Static columnar JSON shard compiler (`compiler.py`)
│   ├── quality/               # Quarantine gates, staleness audits, transforms & STL SA
│   └── reports/               # Weekly tracking report generator (`weekly.py`)
├── tests/                     # Pytest regression suite (forecasting, attribution, hygiene, NSS)
├── web/                       # React 19 + TypeScript + ECharts + Tailwind v4 SPA + wrangler.jsonc
└── data/                      # Local-only Bronze Parquet & Silver DuckDB warehouse (gitignored)
```

### Public Repository Guardrails
Local credentials, raw warehouse artifacts, compiled static shards, and scratch notes are excluded from Git (`.env`, `data/`, `web/public/data/`, `web/dist/`, `REVIEW_NOTES.md`). Only source code, declarative YAML configs, tests, and structured `reports/weekly/*.json` briefings are tracked in `vrraiv/econwatch`.
