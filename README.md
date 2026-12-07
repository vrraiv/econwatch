# EconWatch

Local-first **$0-data-cost Global Macro & Financial Forecasting Dashboard** covering top global economies across 7 macro & financial themes.

## Architecture ("Local Compute, Edge Static Delivery")

1. **Upstream Ingestion (`$0` Public Feeds):** Modular rate-limited Python connectors pulling from **DBnomics v22** (OECD, Eurostat, BIS, IMF, World Bank), **FRED / ALFRED**, **US Census Bureau**, official central bank / ministry yield curve feeds, and daily FX/equity feeds (`BIS`, `yfinance`, `Stooq`).
2. **Medallion Analytical Warehouse:**
   - **Bronze (`data/bronze/`):** Immutable raw Parquet snapshots partitioned by provider and pull date.
   - **Silver (`data/warehouse/econwatch.duckdb`):** Canonical `series_registry`, vintage-aware `observations`, `ingestion_runs`, `data_quality_flags` (staleness, rolling MAD Z-score on stationary innovations, 12-period overlap base-shift quarantine), `release_events`, and multi-model `forecasts`.
   - **Published Shards (`web/public/data/v1/`):** Compact, Brotli-friendly columnar JSON shards grouped by **Economy**, **Theme**, and **Release Date** — zero live upstream API calls from the UI.
3. **Interactive Edge Frontend (`web/`):** Vite + React 19 + TypeScript + Apache ECharts + TanStack Table deployed to **Cloudflare Workers Static Assets** (`$0/month`).

## Quickstart

```powershell
# 1. Sync Python environment (Python 3.12 via uv)
uv sync

# 2. Configure API keys (.env)
Copy-Item .env.example .env

# 3. Compile canonical series registry into DuckDB
uv run econwatch registry sync

# 4. Ingest G10 headline macro & market universe + run hygiene checks
uv run econwatch ingest --tier G10
uv run econwatch quality check

# 5. Publish static data shards for the web terminal
uv run econwatch publish

# 6. Start local dashboard
cd web
npm install
npm run dev
```
