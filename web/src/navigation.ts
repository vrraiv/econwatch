import type { WorkspaceTab } from "./components/AppHeader";
import type { GlobalMarketsSubTab } from "./components/GlobalMarketsStudio";

export type WeeklyReleaseFilter = "all" | "improving" | "declining";

export interface DrilldownOrigin {
  fromTab: WorkspaceTab;
  fromLabel: string;
  contextLabel?: string;
}

export interface NavSnapshot {
  __ewNav: 1;
  tab: WorkspaceTab;
  selectedIso?: string;
  selectedIndicatorCode?: string;
  forecastIso?: string;
  forecastIndicator?: string;
  globalMarketsSubTab?: GlobalMarketsSubTab;
  weeklyEdition?: string;
  weeklyReleaseFilter?: WeeklyReleaseFilter;
  garIso?: string;
  garHorizon?: 1 | 4;
  section?: "global_trade";
  scrollY: number;
  innerScrolls?: Record<string, number>;
  drilldown?: DrilldownOrigin | null;
}

export const TAB_LABELS: Record<WorkspaceTab, string> = {
  heatmap: "Regime Matrix",
  weekly: "Weekly Tracking",
  changes: "Change Monitor",
  gar: "Growth-at-Risk",
  economy: "By Economy",
  theme: "By Theme",
  releases: "By Release Date",
  fx: "FX Valuation",
  yield_curves: "Yield Curves",
  global_markets: "Global Markets",
  forecasts: "Forecast Studio",
  health: "Data Hygiene",
};

const VALID_TABS = new Set<string>(Object.keys(TAB_LABELS));

export function isValidTab(value: string | null | undefined): value is WorkspaceTab {
  return typeof value === "string" && VALID_TABS.has(value);
}

export function isNavSnapshot(value: unknown): value is NavSnapshot {
  if (!value || typeof value !== "object") return false;
  const candidate = value as Partial<NavSnapshot>;
  return candidate.__ewNav === 1 && isValidTab(candidate.tab);
}

export function parseNavFromUrl(search: string): Partial<NavSnapshot> {
  const params = new URLSearchParams(search);
  const rawTab = params.get("tab");
  const tab: WorkspaceTab = isValidTab(rawTab) ? rawTab : "heatmap";
  const out: Partial<NavSnapshot> = { tab };

  const iso = params.get("iso")?.trim().toUpperCase();
  const ind = params.get("ind")?.trim().toUpperCase();
  const sub = params.get("sub");
  const week = params.get("week")?.trim();
  const hParam = params.get("h")?.trim();
  const section = params.get("section");

  if (tab === "economy") {
    if (iso) out.selectedIso = iso;
    if (ind) out.selectedIndicatorCode = ind;
  } else if (tab === "forecasts") {
    if (iso) out.forecastIso = iso;
    if (ind) out.forecastIndicator = ind;
  } else if (tab === "gar") {
    if (iso) out.garIso = iso;
    if (hParam === "1") out.garHorizon = 1;
    else if (hParam === "4") out.garHorizon = 4;
  } else if (tab === "global_markets") {
    if (sub === "financial" || sub === "commodities") {
      out.globalMarketsSubTab = sub;
    }
  } else if (tab === "weekly") {
    if (week) out.weeklyEdition = week;
  } else if (tab === "heatmap" && section === "global_trade") {
    out.section = "global_trade";
  }

  return out;
}

export function buildNavUrl(snap: NavSnapshot): string {
  const params = new URLSearchParams();

  if (snap.tab !== "heatmap" || snap.section === "global_trade") {
    params.set("tab", snap.tab);
  }

  if (snap.tab === "economy") {
    if (snap.selectedIso) params.set("iso", snap.selectedIso);
    if (snap.selectedIndicatorCode) params.set("ind", snap.selectedIndicatorCode);
  } else if (snap.tab === "forecasts") {
    if (snap.forecastIso) params.set("iso", snap.forecastIso);
    if (snap.forecastIndicator) params.set("ind", snap.forecastIndicator);
  } else if (snap.tab === "gar") {
    if (snap.garIso) params.set("iso", snap.garIso);
    if (snap.garHorizon === 1 || snap.garHorizon === 4) {
      params.set("h", String(snap.garHorizon));
    }
  } else if (snap.tab === "global_markets") {
    if (snap.globalMarketsSubTab && snap.globalMarketsSubTab !== "financial") {
      params.set("sub", snap.globalMarketsSubTab);
    }
  } else if (snap.tab === "weekly") {
    if (snap.weeklyEdition) params.set("week", snap.weeklyEdition);
  } else if (snap.tab === "heatmap" && snap.section === "global_trade") {
    params.set("section", "global_trade");
  }

  const qs = params.toString();
  return qs ? `/?${qs}` : "/";
}

export function captureInnerScrolls(): Record<string, number> {
  if (typeof document === "undefined") return {};
  const result: Record<string, number> = {};
  document.querySelectorAll<HTMLElement>("[data-scroll-restore]").forEach((el) => {
    const key = el.dataset.scrollRestore;
    if (key && el.scrollTop > 0) {
      result[key] = Math.round(el.scrollTop);
    }
  });
  return result;
}

let cancelActiveRestore: (() => void) | null = null;

export function scheduleScrollRestore(
  targetScrollY: number,
  innerScrolls?: Record<string, number>,
): void {
  if (typeof window === "undefined") return;

  if (cancelActiveRestore) {
    cancelActiveRestore();
    cancelActiveRestore = null;
  }

  const desiredY = Math.max(0, Math.round(targetScrollY));
  const innerEntries = Object.entries(innerScrolls ?? {}).filter(([, top]) => top > 0);

  let cancelled = false;
  let rafId = 0;
  let attempts = 0;
  const maxAttempts = 14; // ~230ms across frames for newly mounted tables/charts

  const cleanup = () => {
    cancelled = true;
    if (rafId) window.cancelAnimationFrame(rafId);
    window.removeEventListener("wheel", onUserInterrupt);
    window.removeEventListener("touchstart", onUserInterrupt);
    window.removeEventListener("keydown", onUserInterrupt);
  };

  const onUserInterrupt = () => {
    cleanup();
    cancelActiveRestore = null;
  };

  window.addEventListener("wheel", onUserInterrupt, { passive: true });
  window.addEventListener("touchstart", onUserInterrupt, { passive: true });
  window.addEventListener("keydown", onUserInterrupt, { passive: true });
  cancelActiveRestore = cleanup;

  const apply = () => {
    if (cancelled) return;
    attempts += 1;

    window.scrollTo({ top: desiredY, behavior: "auto" });

    let allInnerMatched = true;
    for (const [key, top] of innerEntries) {
      const el = document.querySelector<HTMLElement>(`[data-scroll-restore="${key}"]`);
      if (!el) {
        allInnerMatched = false;
        continue;
      }
      el.scrollTop = top;
      const maxInner = Math.max(0, el.scrollHeight - el.clientHeight);
      if (maxInner + 4 < top) {
        allInnerMatched = false;
      }
    }

    const maxDocY = Math.max(
      0,
      document.documentElement.scrollHeight - window.innerHeight,
    );
    const outerMatched = desiredY === 0 || Math.abs(window.scrollY - Math.min(desiredY, maxDocY)) <= 4;
    const outerReady = desiredY === 0 || maxDocY + 4 >= desiredY;

    if ((outerMatched && outerReady && allInnerMatched) || attempts >= maxAttempts) {
      cleanup();
      cancelActiveRestore = null;
      return;
    }

    rafId = window.requestAnimationFrame(apply);
  };

  rafId = window.requestAnimationFrame(() => {
    if (!cancelled) {
      rafId = window.requestAnimationFrame(apply);
    }
  });
}
