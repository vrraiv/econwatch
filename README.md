# EconWatch

Live dashboard: [https://econwatch.vikramrai.com](https://econwatch.vikramrai.com).

EconWatch is a local-first global macroeconomic and financial forecasting warehouse paired with a Cloudflare Workers static edge dashboard, built at $0 data cost. It tracks 49 global economies across 7 macroeconomic and financial themes, 10 official G10 sovereign yield curves, 5 econometric forecasting models with a Conformalized Stacked Ensemble, and twice-weekly macroeconomic tracking with forecast-driver attribution.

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

All charts share a unified [ChartShell.tsx](web/src/components/ChartShell.tsx) template. It provides a de-duplicated 10-colour high-contrast palette, HiDPI canvas rendering, `tabular-nums` self-hosted Inter Variable and JetBrains Mono Variable typography, non-overlapping titles and legends, and mobile touch-scroll safeguards.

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

Series resolution uses a declarative YAML registry in [config/](config/) with priority-ranked providers ordered by `priority_rank = 1, 2, ...`. If a Rank-1 feed is quarantined or unavailable, the Silver selection view, `v_selected_series`, automatically fails over to Rank-2.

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

### Official G10 Yield Curve Feeds

The sovereign curve connectors live in [curve_connectors.py](src/econwatch/markets/curve_connectors.py) and fall into two groups.

- **Official Zero-Coupon and Svensson Weights:** We pull official curves directly from the US Federal Reserve GSW release for nominal and TIPS real yields, the ECB Euro Area `YC` curves for `G_N_A` AAA and `G_N_C` All Sovereigns alongside spliced `EONIA` and `€STR`, Deutsche Bundesbank `BBSIS`, Bank of England GLC for nominal and real yields, RBA `F17-1`, and Swiss National Bank `rendoblid`.
- **Official Benchmark Curves and Variable-Projection NSS Fitting:** Where central banks publish benchmark par yields, we apply a par-to-zero bootstrap and the variable-projection Nelson–Siegel–Svensson fitter in [nss.py](src/econwatch/markets/nss.py). These benchmark sources cover Banque de France Webstat direct OAT `FRMOYTEC` across 1Y–30Y, Banco de España Letras and Bonos/Obligaciones `TI_1_3` across 3M–15Y, Japan Ministry of Finance JGB across 1Y–40Y, Bank of Canada Valet across 3M–30Y, and Norges Bank across 3M–10Y.

### Note on PMI Coverage

S&P Global PMI release PDFs are restricted by copyright and terms of service for automated scraping, and they lack multi-year historical data tables for backtesting. We instead model free official manufacturing and business survey proxies, `PMI_MFG_SURVEY` and `OECD_CLI`, which provide 15 to 55 years of history inside the econometric panel. Qualitative S&P Global, ISM and NBS PMI headlines are captured separately inside the Weekly Tracking news scan.

---

## Data Hygiene, Vintages and Transforms

- **Strict Period-End Alignment:** All quarterly, monthly and annual observations normalize to calendar period-end dates in `YYYY-MM-DD` format.
- **Automated Hygiene Gates:** The checks in [checks.py](src/econwatch/quality/checks.py) guard the warehouse against silent upstream breaks.
  - **12-Period Overlap Base-Shift Quarantine:** The gate detects unannounced index rebases or `100x` unit shifts where the median overlap ratio jumps by more than 20%, quarantining the pull before Gold Parquet export and triggering automatic Rank-2 failover. This gate can be bypassed explicitly with `--allow-rebase`.
  - **Rolling MAD Z-Score Outlier Flagging:** Outlier scores are computed on stationary innovations rather than raw levels.
  - **Lag-Aware Staleness Audit:** Staleness thresholds account for series frequency and `expected_release_lag_days`.
- **Seasonal Adjustment and Splicing:** The transform module in [transforms.py](src/econwatch/quality/transforms.py) applies automatic STL seasonal adjustment to unadjusted NSA series and performs backwards splicing where needed.
- **Vintage and Change-Monitor Semantics:**
  - `Release / Vintage Date` tracks when information became known, using ALFRED or stored vintages where trustworthy, falling back to `obs_date + expected_lag`, and using the market-close date for daily prices.
  - `Reference Period` filters strictly by the economic measurement period, `obs_date`.

---

## Quantitative Forecasting and Driver Attribution Engine

The forecasting modules live in `src/econwatch/forecasting/`. All five model classes operate on native quarterly log-growth – `GDP_QOQ_LOG` and `GDP_REAL_QOQ_SAAR` – and compound quarterly growth paths across four quarters to produce `GDP_REAL` YoY. That formulation removes 4-quarter base-effect echoes and cuts `h=0` `BVAR_GLP` YoY RMSE by roughly 40%.

1. **BVAR_GLP_SV_GLOBAL:** Implemented in [bvar_glp.py](src/econwatch/forecasting/models/bvar_glp.py), this is a Giannone–Lenza–Primiceri empirical-Bayes Minnesota BVAR with Lenza–Primiceri COVID stochastic volatility scaling and a USA global spillover block for ex-US G10 economies.
2. **DFM_NOWCAST:** Implemented in [dfm_nowcast.py](src/econwatch/forecasting/models/dfm_nowcast.py), this is a mixed-frequency `DynamicFactorMQ` with exact Mariano–Murasawa `(1, 2, 3, 2, 1)` tent weights on `GDP_QOQ_LOG` and automatic deduplication of collinear surveys with `|r| > 0.985`. It also computes fixed-parameter Banbura–Modugno 2-way Shapley Kalman attribution over 30-, 45-, 60- and 90-day windows to show which variable drove the GDP forecast revision over each window.
3. **BOTTOM_UP_GDP:** Implemented in [bottom_up_gdp.py](src/econwatch/forecasting/models/bottom_up_gdp.py), this is a real GDP expenditure bridge across Consumption, Residential and Non-Residential GFCF, Government, Exports, Imports and Inventories.
4. **LP_NONLINEAR:** Implemented in [local_projections.py](src/econwatch/forecasting/models/local_projections.py), these are smooth-transition state-dependent Jordà local projections conditioned on financial stress regimes.
5. **DRA_MACRO_DNS:** Implemented in [dra_macro_dns.py](src/econwatch/forecasting/models/dra_macro_dns.py), this is a macro-yield Dynamic Nelson–Siegel model using fixed-$\tau$ Diebold–Li Level, Slope and Curvature factors across `2Y, 5Y, 10Y, 30Y, 2s10s`.
6. **ENSEMBLE_STACKED:** Implemented in [backtest_ensemble.py](src/econwatch/forecasting/backtest_ensemble.py), this expanding-window out-of-sample backtest solves convex simplex stacking weights against `AR_BENCHMARK` and `RW_YIELD`, and produces finite-sample split-conformal prediction intervals at `q10, q25, q50, q75, q90`.

---

## Cloud Orchestration and Twice-Weekly Tracking Workflow

EconWatch runs off-device through a three-part cloud pipeline so that free-tier GitHub Actions `schedule` queue delays do not disrupt timing.

1. **Private R2 Warehouse Sync:**
   - Running `uv run econwatch warehouse push` checkpoints DuckDB, gzip-compresses `data/warehouse/econwatch.duckdb` at roughly 72 MB compressed alongside `data/bronze/manual/boc_yield_curves.csv` and `.r2_sync_econwatch-data_v1.json`, and uploads them to the private `r2://econwatch-data/_warehouse/` prefix. Public reads in [web/worker.ts](web/worker.ts) are restricted to `v1/`, so this prefix is unreachable from the public site.
   - Running `uv run econwatch warehouse pull` restores the snapshot on GitHub Actions runners so multi-vintage revision history in `release_events` and BoC curve history persist across runs.
2. **Twice-Weekly Full Refresh and Editorial PR:**
   - An Antigravity Remote Agent scheduled automation runs on Mondays and Thursdays at 7:00 AM `America/New_York`, dispatching [.github/workflows/econwatch-refresh.yml](.github/workflows/econwatch-refresh.yml) with `mode=full`, `edition=mon|thu` and `open_pr=true` via the GitHub `workflow_dispatch` API. Calling `workflow_dispatch` directly avoids multi-hour GitHub cron drift.
   - GitHub Actions pulls `_warehouse/` from R2, runs `registry sync` → `ingest --tier ALL` → `curves ingest` → `quality check --tier ALL` → `forecast run --tier CORE` → `fx run` → `report weekly` → `pytest` → `publish --r2` → `warehouse push`, and opens or updates a PR with `reports/weekly/<EDITION_ID>.json`. The Monday edition targets `weekly/<YYYY-Www>` with a 7-day lookback, while the Thursday late-week edition targets `weekly/<YYYY-Www>-thu` with a 4-day lookback.
   - After the workflow completes, the Remote Agent checks out the PR branch, inspects the newly computed releases and 23-economy 45D Banbura–Modugno forecast movers, runs web searches to populate `newsScan`, commits `reports/weekly/<EDITION_ID>.json` and writes the PR summary.
   - Pushing `reports/weekly/*.json` triggers [.github/workflows/econwatch-publish-reports.yml](.github/workflows/econwatch-publish-reports.yml), which runs `uv run econwatch report publish --r2` in roughly 15 seconds without touching DuckDB to push the updated `v1/reports/weekly_index.json` straight to R2.
3. **Daily Weekday Markets Refresh:**
   - The schedule in [web/wrangler.jsonc](web/wrangler.jsonc) runs a weekday cron (`0 22 * * 1-5`, corresponding to 5:00 PM EST or 6:00 PM EDT) handled by `scheduled()` in [web/worker.ts](web/worker.ts). It dispatches `econwatch-refresh.yml` with `mode=markets_only`, running `ingest --provider YFINANCE`, `curves ingest`, `fx run`, `publish --r2` and `warehouse push` so daily yield curves, 10Y term premia and FX fair values stay current every trading day without waking an AI agent or disturbing weekly report windows.

### Required Cloud Secrets

- **GitHub Repository Secrets:** Under `Settings → Secrets and variables → Actions`, configure `CLOUDFLARE_API_TOKEN` with R2 read and write access, `CLOUDFLARE_ACCOUNT_ID`, `FRED_API_KEY`, `CENSUS_BUREAU_API_KEY` and an optional `BEA_API_KEY`.
- **Cloudflare Worker Secret:** Under `web/`, run `npx wrangler secret put GH_WORKFLOW_TOKEN` with a fine-grained GitHub PAT granting Actions Read and Write permissions on `vrraiv/econwatch` for the weekday cron trigger.
- **Antigravity Remote Agent Project:** Attach `vrraiv/econwatch` via GitHub OAuth; if OAuth lacks `workflow` scope, store the same fine-grained Actions Read and Write PAT as a Network secret scoped strictly to `api.github.com`. No FRED, Census or Cloudflare R2 secrets are needed in the Remote Agent.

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

### 3. Ongoing Maintenance and Extension Recipes

- **Add or override a data series for an economy:** Edit the relevant file in [config/overrides/](config/overrides/) or [config/templates/](config/templates/), then run `uv run econwatch registry sync` → `uv run econwatch ingest --country <ISO3>` → `uv run econwatch publish`.
- **Add a new canonical indicator:** Add its metadata to [config/indicators.yaml](config/indicators.yaml), map provider series in `config/overrides/` or `config/templates/`, optionally include it in [panel.py](src/econwatch/forecasting/panel.py) and [dfm_nowcast.py](src/econwatch/forecasting/models/dfm_nowcast.py) if it should feed the DFM, and run `registry sync` and `ingest`.
- **Add a new upstream source connector:** Implement `BaseConnector` in `src/econwatch/connectors/<provider>.py`, register it in [pipeline.py](src/econwatch/pipeline.py), add mappings in `config/`, and run `uv run econwatch ingest --provider <PROVIDER>`.
- **Add a manual rebase exemption:** If an official agency intentionally re-indexes a series, for example from `2015=100` to `2020=100`, re-ingest that specific series with `--allow-rebase`.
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

Local credentials, raw warehouse artifacts, compiled static shards and scratch notes are excluded from Git, including `.env`, `data/`, `web/public/data/`, `web/dist/` and `REVIEW_NOTES.md`. Only source code, declarative YAML configs, tests and structured `reports/weekly/*.json` briefings are tracked in `vrraiv/econwatch`.
