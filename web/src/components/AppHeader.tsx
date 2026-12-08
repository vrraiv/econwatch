import { useEffect, useRef } from "react";
import {
  Activity,
  Calendar,
  CalendarClock,
  Globe,
  Layers,
  LineChart,
  Newspaper,
  Scale,
  ShieldCheck,
  Sparkles,
  TrendingUp,
  type LucideIcon,
} from "lucide-react";
import type { Manifest } from "../types";

export type WorkspaceTab =
  | "heatmap"
  | "weekly"
  | "changes"
  | "economy"
  | "theme"
  | "yield_curves"
  | "fx"
  | "forecasts"
  | "releases"
  | "health";

export type NavDomainId = "monitor" | "explore" | "markets" | "forecasts";

interface SubViewSpec {
  tab: WorkspaceTab;
  shortLabel: string;
  label: string;
  Icon: LucideIcon;
}

interface DomainSpec {
  id: NavDomainId;
  shortLabel: string;
  label: string;
  Icon: LucideIcon;
  defaultTab: WorkspaceTab;
  views: readonly SubViewSpec[];
}

export const NAV_DOMAINS: readonly DomainSpec[] = [
  {
    id: "monitor",
    shortLabel: "Monitor",
    label: "Monitor",
    Icon: Globe,
    defaultTab: "heatmap",
    views: [
      { tab: "heatmap", shortLabel: "Matrix", label: "Regime Matrix", Icon: Globe },
      { tab: "weekly", shortLabel: "Weekly", label: "Weekly Tracking", Icon: Newspaper },
      { tab: "changes", shortLabel: "Changes", label: "Change Monitor", Icon: CalendarClock },
    ],
  },
  {
    id: "explore",
    shortLabel: "Explore",
    label: "Explore",
    Icon: Layers,
    defaultTab: "economy",
    views: [
      { tab: "economy", shortLabel: "Economy", label: "By Economy", Icon: TrendingUp },
      { tab: "theme", shortLabel: "Theme", label: "By Theme", Icon: Layers },
      { tab: "releases", shortLabel: "Releases", label: "By Release Date", Icon: Calendar },
    ],
  },
  {
    id: "markets",
    shortLabel: "Markets",
    label: "Markets",
    Icon: LineChart,
    defaultTab: "fx",
    views: [
      { tab: "fx", shortLabel: "FX", label: "FX Valuation", Icon: Scale },
      { tab: "yield_curves", shortLabel: "Curves", label: "Yield Curves", Icon: LineChart },
    ],
  },
  {
    id: "forecasts",
    shortLabel: "Forecast",
    label: "Forecasts",
    Icon: Sparkles,
    defaultTab: "forecasts",
    views: [
      { tab: "forecasts", shortLabel: "Forecast Studio", label: "Forecast Studio", Icon: Sparkles },
    ],
  },
];

export const GROUP_OF: Record<WorkspaceTab, NavDomainId | null> = {
  heatmap: "monitor",
  weekly: "monitor",
  changes: "monitor",
  economy: "explore",
  theme: "explore",
  releases: "explore",
  yield_curves: "markets",
  fx: "markets",
  forecasts: "forecasts",
  health: null,
};

interface AppHeaderProps {
  tab: WorkspaceTab;
  onSelectTab: (next: WorkspaceTab) => void;
  manifest: Manifest | null;
  forecastOriginLabel?: string | null;
}

export function AppHeader({
  tab,
  onSelectTab,
  manifest,
  forecastOriginLabel,
}: AppHeaderProps) {
  const stickyRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    const el = stickyRef.current;
    if (!el || typeof window === "undefined") return;
    const syncHeight = () => {
      const h = Math.ceil(el.getBoundingClientRect().height);
      if (h > 0) {
        document.documentElement.style.setProperty("--header-h", `${h}px`);
      }
    };
    syncHeight();
    const ro = new ResizeObserver(syncHeight);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const activeDomainId = GROUP_OF[tab];
  const activeDomain =
    NAV_DOMAINS.find((d) => d.id === activeDomainId) ?? NAV_DOMAINS[0];

  const criticalCount = manifest?.criticalQuarantinesCount ?? 0;
  const openFlagsCount = manifest?.openQualityFlagsCount ?? 0;
  const badgeCount = criticalCount > 0 ? criticalCount : openFlagsCount;
  const healthActive = tab === "health";

  return (
    <>
      {/* Mobile non-sticky brand row — scrolls away naturally to maximize viewport height */}
      <div className="border-b border-slate-800/80 bg-slate-950 px-3 py-2 md:hidden">
        <div className="mx-auto flex max-w-[1600px] min-w-0 items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-2">
            <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-cyan-500/40 bg-cyan-500/15 text-cyan-300">
              <Activity className="h-3.5 w-3.5" />
            </div>
            <span className="truncate text-sm font-bold tracking-tight text-white">
              ECONWATCH
            </span>
            <span className="shrink-0 rounded border border-cyan-500/35 bg-cyan-500/15 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-cyan-200">
              v1
            </span>
          </div>
          {manifest && (
            <span className="min-w-0 truncate font-mono text-[11px] text-slate-400">
              {manifest.activeEconomiesCount} Econ · {manifest.activeCanonicalSeriesCount} Ser
            </span>
          )}
        </div>
      </div>

      {/* Unified Two-Tier Sticky Navigation Header (zero horizontal scroll across 320px -> 1600px) */}
      <header
        ref={stickyRef}
        className="sticky top-0 z-30 border-b border-slate-700/80 bg-slate-950/95 backdrop-blur"
      >
        <div className="mx-auto max-w-[1600px] px-3 py-1.5 md:px-4 md:py-2">
          {/* Tier 1: 4 Primary Domains (+ Brand & Full Telemetry on >=md) */}
          <div className="flex min-w-0 items-center justify-between gap-3">
            <div className="flex min-w-0 flex-1 items-center gap-3">
              {/* Desktop Brand */}
              <div className="hidden shrink-0 items-center gap-2.5 md:flex">
                <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-cyan-500/40 bg-cyan-500/15 text-cyan-300">
                  <Activity className="h-4 w-4" />
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-sm font-bold tracking-tight text-white lg:text-base">
                    ECONWATCH
                  </span>
                  <span className="hidden rounded border border-cyan-500/35 bg-cyan-500/15 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-cyan-200 xl:inline-block">
                    EDGE v1
                  </span>
                </div>
              </div>

              {/* 4-Domain Grid on <md, Inline Segmented Bar on >=md */}
              <nav
                aria-label="Primary sections"
                className="grid w-full min-w-0 grid-cols-4 gap-1 md:flex md:w-auto md:items-center md:gap-1.5"
              >
                {NAV_DOMAINS.map((domain) => {
                  const isDomainActive = activeDomainId === domain.id;
                  const DomainIcon = domain.Icon;
                  return (
                    <button
                      key={domain.id}
                      type="button"
                      aria-current={isDomainActive ? "true" : undefined}
                      onClick={() => {
                        if (activeDomainId !== domain.id) {
                          onSelectTab(domain.defaultTab);
                        }
                      }}
                      className={`flex min-h-9 min-w-0 items-center justify-center gap-1.5 rounded-lg px-1 py-1.5 text-[11px] font-semibold transition sm:text-xs md:px-3 ${
                        isDomainActive
                          ? "bg-cyan-500/20 text-cyan-100 ring-1 ring-cyan-500/50"
                          : "bg-slate-900/80 text-slate-300 hover:bg-slate-800 hover:text-white"
                      }`}
                    >
                      <DomainIcon className="hidden h-3.5 w-3.5 shrink-0 sm:inline-block" />
                      <span className="truncate sm:hidden">{domain.shortLabel}</span>
                      <span className="hidden truncate sm:inline">{domain.label}</span>
                    </button>
                  );
                })}
              </nav>
            </div>

            {/* Full Manifest Sentence on Wide Desktop (xl:+) */}
            <p className="hidden min-w-0 truncate text-[11px] text-slate-300 xl:block">
              {manifest
                ? `${manifest.activeEconomiesCount} Economies · ${manifest.activeCanonicalSeriesCount} Series · Built ${manifest.builtAt.slice(0, 16).replace("T", " ")} UTC`
                : "Loading static warehouse shards..."}
            </p>
          </div>

          {/* Tier 2: Active Domain Sub-Views + Persistent Data Hygiene Utility Button */}
          <div className="mt-1.5 flex min-w-0 items-center justify-between gap-1.5 border-t border-slate-800/80 pt-1.5">
            {healthActive ? (
              <div className="flex min-h-8 min-w-0 flex-1 items-center gap-2 px-1">
                <ShieldCheck className="h-3.5 w-3.5 shrink-0 text-cyan-300" />
                <span className="truncate text-xs font-semibold text-cyan-100">
                  Data Hygiene &amp; Pipeline Health
                </span>
              </div>
            ) : activeDomain.views.length === 1 ? (
              <div className="flex min-h-8 min-w-0 flex-1 items-center gap-2 px-1">
                <Sparkles className="h-3.5 w-3.5 shrink-0 text-cyan-300" />
                <span className="truncate text-xs font-semibold text-cyan-100">
                  Forecast Studio
                </span>
                {forecastOriginLabel && (
                  <span className="truncate rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 font-mono text-[11px] text-slate-300">
                    {forecastOriginLabel}
                  </span>
                )}
              </div>
            ) : (
              <nav
                aria-label={`${activeDomain.label} views`}
                style={{
                  gridTemplateColumns: `repeat(${activeDomain.views.length}, minmax(0, 1fr))`,
                }}
                className="grid min-w-0 flex-1 gap-1 md:flex md:flex-none md:items-center md:gap-1.5"
              >
                {activeDomain.views.map((view) => {
                  const isViewActive = tab === view.tab;
                  const ViewIcon = view.Icon;
                  return (
                    <button
                      key={view.tab}
                      type="button"
                      aria-current={isViewActive ? "page" : undefined}
                      onClick={() => onSelectTab(view.tab)}
                      className={`flex min-h-8 min-w-0 items-center justify-center gap-1.5 rounded-md px-1.5 py-1 text-xs font-medium transition md:px-3 ${
                        isViewActive
                          ? "bg-slate-800 text-white ring-1 ring-cyan-400/55"
                          : "text-slate-300 hover:bg-slate-900 hover:text-white"
                      }`}
                    >
                      <ViewIcon className="hidden h-3.5 w-3.5 shrink-0 sm:inline-block" />
                      <span className="truncate sm:hidden">{view.shortLabel}</span>
                      <span className="hidden truncate sm:inline">{view.label}</span>
                    </button>
                  );
                })}
              </nav>
            )}

            {/* Right Utility Cluster: Mid-screen telemetry + Data Hygiene Shield */}
            <div className="flex shrink-0 items-center gap-2">
              {manifest && (
                <span className="hidden font-mono text-[11px] text-slate-400 md:inline xl:hidden">
                  {manifest.activeEconomiesCount} Econ · {manifest.activeCanonicalSeriesCount} Ser
                </span>
              )}
              <button
                type="button"
                aria-current={healthActive ? "page" : undefined}
                onClick={() => onSelectTab("health")}
                title="Data Hygiene & Pipeline Health"
                aria-label="Data Hygiene & Pipeline Health"
                className={`relative inline-flex min-h-8 shrink-0 items-center gap-1.5 rounded-md border px-2 py-1 text-[11px] font-medium transition ${
                  healthActive
                    ? "border-cyan-400/60 bg-cyan-500/20 text-cyan-100"
                    : "border-slate-700/80 bg-slate-900 text-slate-300 hover:border-slate-600 hover:text-white"
                }`}
              >
                <ShieldCheck className="h-3.5 w-3.5 shrink-0" />
                <span className="hidden lg:inline">Hygiene</span>
                {badgeCount > 0 && (
                  <span
                    className={`rounded px-1 font-mono text-[11px] font-semibold ${
                      criticalCount > 0
                        ? "bg-rose-500/25 text-rose-200"
                        : "bg-amber-500/20 text-amber-200"
                    }`}
                  >
                    {badgeCount}
                  </span>
                )}
              </button>
            </div>
          </div>
        </div>
      </header>
    </>
  );
}
