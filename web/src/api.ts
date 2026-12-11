import type {
  Catalog,
  ChangeTrackerShard,
  EconomyShard,
  ForecastsShard,
  FxValuationShard,
  GarDetailShard,
  GarOverviewShard,
  GarPulseSummary,
  GlobalMarketsShard,
  GlobalTradeShard,
  HeatmapCell,
  Manifest,
  QualityHealthShard,
  ReleaseEvent,
  ThemeShard,
  TradePulseScalars,
  WeeklyReportsIndexShard,
  YieldCurvesShard,
} from "./types";

const shardCache = new Map<string, Promise<unknown>>();
const NO_CACHE_SHARDS = new Set(["manifest.json", "reports/weekly_index.json"]);

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  if (!shardCache.has(url)) {
    const req = fetch(url, init).then(async (res) => {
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

function getManifestInternal(): Promise<Manifest> {
  return fetchJson<Manifest>("/data/v1/manifest.json", { cache: "no-cache" });
}

async function fetchShard<T>(relativePath: string): Promise<T> {
  if (relativePath === "manifest.json") {
    return getManifestInternal() as Promise<T>;
  }
  if (NO_CACHE_SHARDS.has(relativePath)) {
    return fetchJson<T>(`/data/v1/${relativePath}`, { cache: "no-cache" });
  }
  let versionSuffix = "";
  try {
    const manifest = await getManifestInternal();
    if (manifest?.builtAt) {
      versionSuffix = `?v=${encodeURIComponent(manifest.builtAt)}`;
    }
  } catch {
    // Fall back to unversioned URL if manifest fails transiently
  }
  return fetchJson<T>(`/data/v1/${relativePath}${versionSuffix}`);
}

export const api = {
  getManifest: () => fetchShard<Manifest>("manifest.json"),
  getCatalog: () => fetchShard<Catalog>("catalog.json"),
  getHeatmap: () =>
    fetchShard<{
      builtAt: string;
      cells: HeatmapCell[];
      tradePulse?: TradePulseScalars | null;
      garPulse?: GarPulseSummary | null;
    }>("overview/heatmap_latest.json"),
  getGar: () => fetchShard<GarOverviewShard>("overview/gar_latest.json"),
  getGarDetail: (iso3: string) => fetchShard<GarDetailShard>(`gar/${iso3}.json`),
  getGlobalTrade: () => fetchShard<GlobalTradeShard>("overview/global_trade.json"),
  getGlobalMarkets: () => fetchShard<GlobalMarketsShard>("markets/global_markets.json"),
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
