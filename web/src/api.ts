import type {
  Catalog,
  ChangeTrackerShard,
  EconomyShard,
  ForecastsShard,
  FxValuationShard,
  HeatmapCell,
  Manifest,
  QualityHealthShard,
  ReleaseEvent,
  ThemeShard,
  WeeklyReportsIndexShard,
  YieldCurvesShard,
} from "./types";

const shardCache = new Map<string, Promise<unknown>>();

async function fetchShard<T>(relativePath: string): Promise<T> {
  const url = `/data/v1/${relativePath}`;
  if (!shardCache.has(url)) {
    const req = fetch(url).then(async (res) => {
      if (!res.ok) {
        shardCache.delete(url);
        throw new Error(`Failed to load static shard ${url} (HTTP ${res.status})`);
      }
      return (await res.json()) as T;
    });
    shardCache.set(url, req);
  }
  return shardCache.get(url) as Promise<T>;
}

export const api = {
  getManifest: () => fetchShard<Manifest>("manifest.json"),
  getCatalog: () => fetchShard<Catalog>("catalog.json"),
  getHeatmap: () =>
    fetchShard<{ builtAt: string; cells: HeatmapCell[] }>("overview/heatmap_latest.json"),
  getChangeTracker: () => fetchShard<ChangeTrackerShard>("overview/change_tracker.json"),
  getEconomy: (iso3: string) => fetchShard<EconomyShard>(`economies/${iso3}.json`),
  getTheme: (category: string) => fetchShard<ThemeShard>(`themes/${category}.json`),
  getReleases: () =>
    fetchShard<{ builtAt: string; events: ReleaseEvent[] }>("releases/release_stream.json"),
  getForecasts: () => fetchShard<ForecastsShard>("forecasts/matrix_latest.json"),
  getHealth: () => fetchShard<QualityHealthShard>("quality/health.json"),
  getYieldCurves: () => fetchShard<YieldCurvesShard>("markets/yield_curves_g10.json"),
  getFxValuation: () => fetchShard<FxValuationShard>("markets/fx_valuation.json"),
  getWeeklyReports: () => fetchShard<WeeklyReportsIndexShard>("reports/weekly_index.json"),
};
