import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, ArrowLeft, ArrowUpRight, Download, ExternalLink, X } from "lucide-react";
import { api } from "./api";
import { AppHeader, type WorkspaceTab } from "./components/AppHeader";
import { ChangeHeatmap, type ChangeHeatmapPersistedState } from "./components/ChangeHeatmap";
import { ForecastStudio } from "./components/ForecastStudio";
import { FxValuationStudio } from "./components/FxValuationStudio";
import { GarMonitorStudio } from "./components/GarMonitorStudio";
import { GlobalMarketsStudio, type GlobalMarketsSubTab } from "./components/GlobalMarketsStudio";
import { GlobalTradeSection } from "./components/GlobalTradeSection";
import { TimeSeriesChart, type PlotLine } from "./components/TimeSeriesChart";
import { WeeklyTracking } from "./components/WeeklyTracking";
import { YieldCurveChart, type CurveLineSpec } from "./components/YieldCurveChart";
import {
  buildNavUrl,
  captureInnerScrolls,
  isNavSnapshot,
  parseNavFromUrl,
  scheduleScrollRestore,
  TAB_LABELS,
  type DrilldownOrigin,
  type NavSnapshot,
  type WeeklyReleaseFilter,
} from "./navigation";
import { Card, CardBleed, CardSection } from "./components/ui/Card";
import { useRevealDetail } from "./components/ui/DetailSheet";
import {
  MobileIndicatorPicker,
  MultiEconomyPicker,
  SingleEconomyPicker,
} from "./components/ui/EconomyPicker";
import { Segmented } from "./components/ui/Segmented";
import {
  InlineDetailRow,
  LensSwitcherBar,
  MobileSortSelect,
  type TableLensOption,
  useResponsiveLens,
} from "./components/ui/TablePrimitives";
import { TierRegionFilter } from "./components/ui/TierRegionFilter";
import {
  compactNumber,
  compactPeriod,
  filterCountries,
  shortThemeLabel,
  type RegionFilter,
  type TierFilter,
} from "./components/ui/constants";
import type {
  Catalog,
  ChangeTrackerShard,
  EconomyShard,
  ForecastsShard,
  FxValuationShard,
  GarOverviewShard,
  GlobalMarketsShard,
  GlobalTradeShard,
  HeatmapCell,
  IndicatorMeta,
  Manifest,
  QualityHealthShard,
  ReleaseEvent,
  SeriesDetail,
  ThemeShard,
  TradePulseScalars,
  WeeklyReportsIndexShard,
  YieldCurveEntry,
} from "./types";

type ChartTransformMode = "default" | "yoy" | "seq" | "level";
type RangeWindow = "3Y" | "5Y" | "10Y" | "MAX";
type YcRangeWindow = "1Y" | "3Y" | "5Y" | "10Y" | "MAX";
type YieldTableLens = "tenors" | "term_premium" | "spreads" | "nss" | "all";
type ReleaseSortId =
  | "releaseDate"
  | "countryIso"
  | "indicatorName"
  | "actualValue"
  | "revisionDelta"
  | "nextExpectedReleaseDate";

const HEADLINE_MATRIX_CODES = [
  "GDP_REAL",
  "IND_PROD",
  "RETAIL_SALES",
  "CPI_HEADLINE",
  "CPI_CORE",
  "UNEMPLOYMENT_RATE",
  "OECD_CLI",
  "POLICY_RATE",
  "YIELD_10Y",
  "PROPERTY_PRICES",
  "CURRENT_ACCOUNT_GDP",
  "EQUITY_INDEX",
];

const HEADLINE_LENS_META: readonly { label: string; shortLabel: string; codes: string[] }[] = [
  {
    label: "Activity & Demand",
    shortLabel: "Activity",
    codes: ["GDP_REAL", "IND_PROD", "RETAIL_SALES"],
  },
  {
    label: "Prices & Labor",
    shortLabel: "Inflation",
    codes: ["CPI_HEADLINE", "CPI_CORE", "UNEMPLOYMENT_RATE"],
  },
  {
    label: "Rates & Surveys",
    shortLabel: "Rates/CLI",
    codes: ["OECD_CLI", "POLICY_RATE", "YIELD_10Y"],
  },
  {
    label: "Assets & External",
    shortLabel: "Assets/CA",
    codes: ["PROPERTY_PRICES", "CURRENT_ACCOUNT_GDP", "EQUITY_INDEX"],
  },
];

const GDP_BREAKDOWN_CODES = [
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
];

const GDP_LENS_META: readonly { label: string; shortLabel: string; codes: string[] }[] = [
  {
    label: "GDP, Cons. & Govt",
    shortLabel: "Core/Cons",
    codes: ["GDP_REAL", "GDP_CONSUMPTION_REAL", "GDP_GOVT_REAL"],
  },
  {
    label: "Fixed Investment",
    shortLabel: "Fixed Inv",
    codes: ["GDP_GFCF_REAL", "GDP_INV_RESIDENTIAL_REAL", "GDP_INV_NONRES_REAL"],
  },
  {
    label: "Cap. Form. & Inv.",
    shortLabel: "Inventories",
    codes: ["GDP_GROSS_CAP_FORM_REAL", "GDP_INVENTORIES_REAL"],
  },
  {
    label: "Exports & Imports",
    shortLabel: "Trade",
    codes: ["GDP_EXPORTS_REAL", "GDP_IMPORTS_REAL"],
  },
];

const THEME_BASKETS: Record<string, { label: string; isos: string[] }> = {
  g7: { label: "G7 + EA20", isos: ["USA", "EA20", "DEU", "GBR", "JPN", "CAN", "FRA", "ITA"] },
  em_core: { label: "Major EMs", isos: ["CHN", "IND", "BRA", "MEX", "IDN", "KOR", "TUR", "ZAF"] },
  apac: { label: "APAC", isos: ["JPN", "CHN", "IND", "KOR", "TWN", "AUS", "SGP", "IDN"] },
  europe: { label: "Europe", isos: ["EA20", "DEU", "FRA", "ITA", "ESP", "NLD", "GBR", "POL", "SWE"] },
  latam: { label: "LatAm", isos: ["BRA", "MEX", "CHL", "COL", "PER", "ARG"] },
};

const YIELD_LENSES: readonly TableLensOption<YieldTableLens>[] = [
  { id: "tenors", label: "Tenors & 10Y TP", shortLabel: "Tenors" },
  { id: "term_premium", label: "10Y Term Premium", shortLabel: "10Y TP" },
  { id: "spreads", label: "Spreads & Carry", shortLabel: "Spreads" },
  { id: "nss", label: "Model & Source", shortLabel: "Model" },
];

const YC_RANGE_OPTIONS = [
  { value: "1Y", label: "1Y" },
  { value: "3Y", label: "3Y" },
  { value: "5Y", label: "5Y" },
  { value: "10Y", label: "10Y" },
  { value: "MAX", label: "MAX" },
] as const;

const RELEASE_SORT_OPTIONS: readonly { id: ReleaseSortId; label: string }[] = [
  { id: "releaseDate", label: "Release Date" },
  { id: "countryIso", label: "Economy (ISO)" },
  { id: "indicatorName", label: "Indicator" },
  { id: "actualValue", label: "Actual Print" },
  { id: "revisionDelta", label: "Vintage Rev Δ" },
  { id: "nextExpectedReleaseDate", label: "Next Expected" },
];

const RANGE_OPTIONS = [
  { value: "3Y", label: "3Y" },
  { value: "5Y", label: "5Y" },
  { value: "10Y", label: "10Y" },
  { value: "MAX", label: "MAX" },
] as const;

function formatVal(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return v.toFixed(digits);
}

function zscoreBadgeClass(z: number | null, higherIsExpansionary: boolean | null): string {
  if (z === null || z === undefined) return "bg-slate-800/80 text-slate-300 border-slate-700/80";
  const absZ = Math.abs(z);
  if (absZ < 0.5) return "bg-slate-800/85 text-slate-100 border-slate-700/80";

  if (higherIsExpansionary === null) {
    return z > 0
      ? "bg-cyan-500/18 text-cyan-100 border-cyan-500/45"
      : "bg-indigo-500/18 text-indigo-100 border-indigo-500/45";
  }

  const favorable = higherIsExpansionary ? z > 0 : z < 0;
  if (favorable) {
    return absZ > 1.5
      ? "bg-emerald-500/24 text-emerald-100 border-emerald-500/55"
      : "bg-emerald-500/14 text-emerald-200 border-emerald-500/40";
  }
  return absZ > 1.5
    ? "bg-rose-500/24 text-rose-100 border-rose-500/55"
    : "bg-amber-500/16 text-amber-100 border-amber-500/45";
}

function sliceByRange(
  dates: string[],
  values: (number | null)[],
  range: RangeWindow | YcRangeWindow,
): { dates: string[]; values: (number | null)[] } {
  if (range === "MAX" || dates.length === 0) return { dates, values };
  const years = range === "1Y" ? 1 : range === "3Y" ? 3 : range === "5Y" ? 5 : 10;
  const lastDate = new Date(dates[dates.length - 1]);
  const cutoffIso = new Date(
    lastDate.getFullYear() - years,
    lastDate.getMonth(),
    lastDate.getDate(),
  )
    .toISOString()
    .slice(0, 10);

  const startIdx = dates.findIndex((d) => d >= cutoffIso);
  if (startIdx <= 0) return { dates, values };
  return {
    dates: dates.slice(startIdx),
    values: values.slice(startIdx),
  };
}

function exportSeriesCsv(s: SeriesDetail) {
  const header = "date,period,level,display_value,yoy_value,seq_value\n";
  const rows = s.dates
    .map(
      (d, i) =>
        `${d},${s.periods[i] ?? ""},${s.levels[i] ?? ""},${s.displayValues[i] ?? ""},${s.yoyValues[i] ?? ""},${s.seqValues?.[i] ?? ""}`,
    )
    .join("\n");
  const blob = new Blob([header + rows], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${s.canonicalId}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

export interface ForecastFocusRequest {
  iso: string;
  indicator?: string;
  nonce: number;
}

function readInitialNav(): Partial<NavSnapshot> {
  if (typeof window === "undefined") return { tab: "heatmap" };
  if (isNavSnapshot(window.history.state)) {
    return window.history.state;
  }
  return parseNavFromUrl(window.location.search);
}

export default function App() {
  const initialNavRef = useRef<Partial<NavSnapshot> | null>(null);
  if (initialNavRef.current === null) {
    initialNavRef.current = readInitialNav();
  }
  const initialNav = initialNavRef.current;

  const [tab, setTab] = useState<WorkspaceTab>(initialNav.tab ?? "heatmap");
  const [activeDrilldown, setActiveDrilldown] = useState<DrilldownOrigin | null>(
    initialNav.drilldown ?? null,
  );
  const [manifest, setManifest] = useState<Manifest | null>(null);
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [heatmap, setHeatmap] = useState<HeatmapCell[]>([]);
  const [tradePulse, setTradePulse] = useState<TradePulseScalars | null>(null);
  const [globalTradeShard, setGlobalTradeShard] = useState<GlobalTradeShard | null>(null);
  const [globalTradeLoading, setGlobalTradeLoading] = useState<boolean>(false);
  const [globalTradeFocusNonce, setGlobalTradeFocusNonce] = useState<number>(
    initialNav.tab === "heatmap" && initialNav.section === "global_trade" ? 1 : 0,
  );
  const globalTradeRef = useRef<HTMLDivElement | null>(null);
  const [globalMarketsShard, setGlobalMarketsShard] = useState<GlobalMarketsShard | null>(null);
  const [globalMarketsSubTab, setGlobalMarketsSubTab] = useState<GlobalMarketsSubTab>(
    initialNav.globalMarketsSubTab ?? "financial",
  );
  const [error, setError] = useState<string | null>(null);

  // Economy workspace state
  const [selectedIso, setSelectedIso] = useState<string>(initialNav.selectedIso ?? "USA");
  const [economyShard, setEconomyShard] = useState<EconomyShard | null>(null);
  const [selectedThemeFilter, setSelectedThemeFilter] = useState<string>("ALL");
  const [selectedIndicatorCode, setSelectedIndicatorCode] = useState<string>(
    initialNav.selectedIndicatorCode ?? "GDP_REAL",
  );
  const [transformMode, setTransformMode] = useState<ChartTransformMode>("default");
  const [rangeWindow, setRangeWindow] = useState<RangeWindow>("10Y");
  const [vintageView, setVintageView] = useState<"impact" | "history">("impact");

  // Theme workspace state
  const [activeThemeCat, setActiveThemeCat] = useState<string>("INFLATION_LABOR");
  const [themeShard, setThemeShard] = useState<ThemeShard | null>(null);
  const [themeIndicator, setThemeIndicator] = useState<string>("CPI_HEADLINE");
  const [comparedIsos, setComparedIsos] = useState<string[]>([
    "USA",
    "EA20",
    "GBR",
    "JPN",
    "CAN",
  ]);

  // Releases workspace state
  const [releases, setReleases] = useState<ReleaseEvent[]>([]);
  const [releaseSearch, setReleaseSearch] = useState<string>("");
  const [releaseTheme, setReleaseTheme] = useState<string>("ALL");
  const [releaseSortId, setReleaseSortId] = useState<ReleaseSortId>("releaseDate");
  const [releaseSortDesc, setReleaseSortDesc] = useState<boolean>(true);
  const [expandedReleaseId, setExpandedReleaseId] = useState<string | null>(null);

  // Forecasts, FX Valuation, Change Tracker, Weekly Tracking & Hygiene state
  const [forecastsShard, setForecastsShard] = useState<ForecastsShard | null>(null);
  const [forecastFocus, setForecastFocus] = useState<ForecastFocusRequest | null>(() =>
    initialNav.forecastIso
      ? {
          iso: initialNav.forecastIso,
          indicator: initialNav.forecastIndicator,
          nonce: Date.now(),
        }
      : null,
  );
  const [fxValuation, setFxValuation] = useState<FxValuationShard | null>(null);
  const [changeTracker, setChangeTracker] = useState<ChangeTrackerShard | null>(null);
  const [changeHeatmapState, setChangeHeatmapState] =
    useState<ChangeHeatmapPersistedState | null>(null);
  const [weeklyReports, setWeeklyReports] = useState<WeeklyReportsIndexShard | null>(null);
  const [weeklyEdition, setWeeklyEdition] = useState<string>(initialNav.weeklyEdition ?? "");
  const [weeklyReleaseFilter, setWeeklyReleaseFilter] = useState<WeeklyReleaseFilter>(
    initialNav.weeklyReleaseFilter ?? "all",
  );
  const [garShard, setGarShard] = useState<GarOverviewShard | null>(null);
  const [garIso, setGarIso] = useState<string>(initialNav.garIso ?? "USA");
  const [garHorizon, setGarHorizon] = useState<1 | 4>(initialNav.garHorizon ?? 4);
  const [health, setHealth] = useState<QualityHealthShard | null>(null);
  const [heatmapTheme, setHeatmapTheme] = useState<string>("HEADLINE");
  const [heatmapLens, setHeatmapLens] = useResponsiveLens<string>("0", "ALL", 1280);
  const [isTabletBand, setIsTabletBand] = useState<boolean>(() =>
    typeof window !== "undefined" ? window.innerWidth >= 768 && window.innerWidth < 1280 : false,
  );
  const [tierFilter, setTierFilter] = useState<TierFilter>("ALL");
  const [regionFilter, setRegionFilter] = useState<RegionFilter>("ALL");
  const [countrySearch, setCountrySearch] = useState<string>("");

  // Yield Curves Studio state
  const [yieldCurves, setYieldCurves] = useState<YieldCurveEntry[]>([]);
  const [ycMode, setYcMode] = useState<"cross_country" | "term_premium" | "replay">(
    "cross_country",
  );
  const [ycTpView, setYcTpView] = useState<"compare" | "decompose">("compare");
  const [ycCompanionMetric, setYcCompanionMetric] = useState<"tp10" | "slope2s10s">("tp10");
  const [ycRange, setYcRange] = useState<YcRangeWindow>("10Y");
  const [ycType, setYcType] = useState<"NOMINAL_ZERO" | "REAL_ZERO">("NOMINAL_ZERO");
  const [ycSelectedIsos, setYcSelectedIsos] = useState<string[]>([
    "USA",
    "DEU",
    "GBR",
    "FRA",
    "ESP",
    "JPN",
    "CAN",
  ]);
  const [ycReplayIso, setYcReplayIso] = useState<string>("USA");
  const [ycShowForward, setYcShowForward] = useState<boolean>(true);
  const [ycLens, setYcLens] = useResponsiveLens<YieldTableLens>("tenors", "all", 1280);
  const [expandedYcKey, setExpandedYcKey] = useState<string | null>(null);
  const { detailRef: ycDetailRef, revealDetail: revealYcDetail } = useRevealDetail();

  useEffect(() => {
    if (typeof window === "undefined") return;
    const onResize = () =>
      setIsTabletBand(window.innerWidth >= 768 && window.innerWidth < 1280);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  const navStateRef = useRef({
    tab,
    selectedIso,
    selectedIndicatorCode,
    forecastFocus,
    globalMarketsSubTab,
    weeklyEdition,
    weeklyReleaseFilter,
    garIso,
    garHorizon,
    activeDrilldown,
  });
  navStateRef.current = {
    tab,
    selectedIso,
    selectedIndicatorCode,
    forecastFocus,
    globalMarketsSubTab,
    weeklyEdition,
    weeklyReleaseFilter,
    garIso,
    garHorizon,
    activeDrilldown,
  };

  const buildCurrentSnapshot = useCallback(
    (overrides?: Partial<NavSnapshot>): NavSnapshot => {
      const cur = navStateRef.current;
      return {
        __ewNav: 1,
        tab: cur.tab,
        selectedIso: cur.selectedIso,
        selectedIndicatorCode: cur.selectedIndicatorCode,
        forecastIso: cur.forecastFocus?.iso,
        forecastIndicator: cur.forecastFocus?.indicator,
        globalMarketsSubTab: cur.globalMarketsSubTab,
        weeklyEdition: cur.weeklyEdition || undefined,
        weeklyReleaseFilter: cur.weeklyReleaseFilter,
        garIso: cur.garIso,
        garHorizon: cur.garHorizon,
        scrollY: typeof window !== "undefined" ? Math.round(window.scrollY) : 0,
        innerScrolls: captureInnerScrolls(),
        drilldown: cur.activeDrilldown,
        ...overrides,
      };
    },
    [],
  );

  const pendingScrollRestoreRef = useRef<{
    tab: WorkspaceTab;
    scrollY: number;
    innerScrolls?: Record<string, number>;
  } | null>(null);

  const pushHistoryEntry = useCallback(
    (nextSnap: NavSnapshot) => {
      pendingScrollRestoreRef.current = null;
      if (typeof window === "undefined") return;
      const currentSnap = buildCurrentSnapshot();
      try {
        window.history.replaceState(currentSnap, "", buildNavUrl(currentSnap));
        window.history.pushState(nextSnap, "", buildNavUrl(nextSnap));
      } catch {
        // Ignore history restrictions in sandboxed/opaque origins
      }
      setActiveDrilldown(nextSnap.drilldown ?? null);
    },
    [buildCurrentSnapshot],
  );

  const replaceHistoryEntry = useCallback(
    (overrides: Partial<NavSnapshot>) => {
      if (typeof window === "undefined") return;
      const nextSnap = buildCurrentSnapshot(overrides);
      try {
        window.history.replaceState(nextSnap, "", buildNavUrl(nextSnap));
      } catch {
        // Ignore history restrictions in sandboxed/opaque origins
      }
    },
    [buildCurrentSnapshot],
  );

  useEffect(() => {
    if (typeof window === "undefined") return;
    const prevScrollRestoration = window.history.scrollRestoration;
    if ("scrollRestoration" in window.history) {
      window.history.scrollRestoration = "manual";
    }

    if (!isNavSnapshot(window.history.state)) {
      const seeded = buildCurrentSnapshot({
        scrollY: Math.round(window.scrollY),
        section:
          initialNavRef.current?.tab === "heatmap" &&
          initialNavRef.current?.section === "global_trade"
            ? "global_trade"
            : undefined,
      });
      try {
        window.history.replaceState(seeded, "", buildNavUrl(seeded));
      } catch {
        // Ignore history restrictions in sandboxed/opaque origins
      }
    }

    const onPopState = (event: PopStateEvent) => {
      const snap: NavSnapshot = isNavSnapshot(event.state)
        ? event.state
        : {
            __ewNav: 1,
            tab: "heatmap",
            scrollY: 0,
            drilldown: null,
            ...parseNavFromUrl(window.location.search),
          };

      setTab(snap.tab);
      setActiveDrilldown(snap.drilldown ?? null);

      if (snap.tab === "economy") {
        if (snap.selectedIso) setSelectedIso(snap.selectedIso);
        if (snap.selectedIndicatorCode) setSelectedIndicatorCode(snap.selectedIndicatorCode);
      } else if (snap.tab === "forecasts") {
        if (snap.forecastIso) {
          setForecastFocus({
            iso: snap.forecastIso,
            indicator: snap.forecastIndicator,
            nonce: Date.now(),
          });
        } else {
          setForecastFocus(null);
        }
      } else if (snap.tab === "global_markets" && snap.globalMarketsSubTab) {
        setGlobalMarketsSubTab(snap.globalMarketsSubTab);
      } else if (snap.tab === "weekly") {
        if (snap.weeklyEdition !== undefined) setWeeklyEdition(snap.weeklyEdition);
        if (snap.weeklyReleaseFilter) setWeeklyReleaseFilter(snap.weeklyReleaseFilter);
      } else if (snap.tab === "gar") {
        if (snap.garIso) setGarIso(snap.garIso);
        if (snap.garHorizon === 1 || snap.garHorizon === 4) setGarHorizon(snap.garHorizon);
      }

      if (snap.tab === "heatmap" && snap.section === "global_trade" && snap.scrollY === 0) {
        pendingScrollRestoreRef.current = null;
        setGlobalTradeFocusNonce((n) => n + 1);
      } else {
        const scrollY = snap.scrollY ?? 0;
        const innerScrolls = snap.innerScrolls;
        const hasTarget =
          scrollY > 0 || (innerScrolls !== undefined && Object.keys(innerScrolls).length > 0);
        pendingScrollRestoreRef.current = hasTarget
          ? { tab: snap.tab, scrollY, innerScrolls }
          : null;
        scheduleScrollRestore(scrollY, innerScrolls);
      }
    };

    window.addEventListener("popstate", onPopState);
    return () => {
      window.removeEventListener("popstate", onPopState);
      if ("scrollRestoration" in window.history && prevScrollRestoration) {
        window.history.scrollRestoration = prevScrollRestoration;
      }
    };
  }, [buildCurrentSnapshot]);

  useEffect(() => {
    const pending = pendingScrollRestoreRef.current;
    if (!pending || pending.tab !== tab) return;
    const shardReady =
      (tab === "heatmap" && heatmap.length > 0) ||
      (tab === "weekly" && weeklyReports !== null) ||
      (tab === "changes" && changeTracker !== null) ||
      (tab === "gar" && garShard !== null) ||
      (tab === "economy" && economyShard !== null) ||
      (tab === "theme" && themeShard !== null) ||
      (tab === "releases" && releases.length > 0) ||
      (tab === "forecasts" && forecastsShard !== null) ||
      (tab === "fx" && fxValuation !== null) ||
      (tab === "global_markets" && globalMarketsShard !== null) ||
      (tab === "yield_curves" && yieldCurves.length > 0) ||
      (tab === "health" && health !== null);
    if (!shardReady) return;
    pendingScrollRestoreRef.current = null;
    scheduleScrollRestore(pending.scrollY, pending.innerScrolls);
  }, [
    tab,
    heatmap.length,
    weeklyReports,
    changeTracker,
    garShard,
    economyShard,
    themeShard,
    releases.length,
    forecastsShard,
    fxValuation,
    globalMarketsShard,
    yieldCurves.length,
    health,
  ]);

  const goTo = useCallback(
    (nextTab: WorkspaceTab) => {
      const cur = navStateRef.current;
      if (nextTab === cur.tab) {
        if (typeof window !== "undefined") {
          window.scrollTo({ top: 0, behavior: "smooth" });
        }
        return;
      }
      const nextSnap: NavSnapshot = {
        __ewNav: 1,
        tab: nextTab,
        selectedIso: cur.selectedIso,
        selectedIndicatorCode: cur.selectedIndicatorCode,
        forecastIso: nextTab === "forecasts" ? cur.forecastFocus?.iso : undefined,
        forecastIndicator: nextTab === "forecasts" ? cur.forecastFocus?.indicator : undefined,
        globalMarketsSubTab: cur.globalMarketsSubTab,
        weeklyEdition: cur.weeklyEdition || undefined,
        weeklyReleaseFilter: cur.weeklyReleaseFilter,
        garIso: cur.garIso,
        garHorizon: cur.garHorizon,
        scrollY: 0,
        drilldown: null,
      };
      pushHistoryEntry(nextSnap);
      setTab(nextTab);
      if (typeof window !== "undefined") {
        window.scrollTo({ top: 0 });
      }
    },
    [pushHistoryEntry],
  );

  const jumpToSeries = useCallback(
    (iso3: string, indicatorCode: string, contextLabel?: string) => {
      const cur = navStateRef.current;
      const drilldown: DrilldownOrigin | null =
        cur.tab !== "economy"
          ? {
              fromTab: cur.tab,
              fromLabel: TAB_LABELS[cur.tab],
              contextLabel: contextLabel ?? `${iso3} · ${indicatorCode}`,
            }
          : cur.activeDrilldown;

      const nextSnap: NavSnapshot = {
        __ewNav: 1,
        tab: "economy",
        selectedIso: iso3,
        selectedIndicatorCode: indicatorCode,
        scrollY: 0,
        drilldown,
      };
      pushHistoryEntry(nextSnap);
      setSelectedIso(iso3);
      setSelectedThemeFilter("ALL");
      setSelectedIndicatorCode(indicatorCode);
      setTab("economy");
      if (typeof window !== "undefined") {
        window.scrollTo({ top: 0 });
      }
    },
    [pushHistoryEntry],
  );

  const jumpToEconomy = useCallback(
    (iso3: string, contextLabel?: string) => {
      const cur = navStateRef.current;
      const drilldown: DrilldownOrigin | null =
        cur.tab !== "economy"
          ? {
              fromTab: cur.tab,
              fromLabel: TAB_LABELS[cur.tab],
              contextLabel: contextLabel ?? iso3,
            }
          : cur.activeDrilldown;

      const nextSnap: NavSnapshot = {
        __ewNav: 1,
        tab: "economy",
        selectedIso: iso3,
        selectedIndicatorCode: cur.selectedIndicatorCode,
        scrollY: 0,
        drilldown,
      };
      pushHistoryEntry(nextSnap);
      setSelectedIso(iso3);
      setTab("economy");
      if (typeof window !== "undefined") {
        window.scrollTo({ top: 0 });
      }
    },
    [pushHistoryEntry],
  );

  const openForecast = useCallback(
    (iso3?: string, indicatorCode?: string, contextLabel?: string) => {
      const cur = navStateRef.current;
      const drilldown: DrilldownOrigin | null =
        cur.tab !== "forecasts"
          ? {
              fromTab: cur.tab,
              fromLabel: TAB_LABELS[cur.tab],
              contextLabel: contextLabel ?? (iso3 ? `${iso3} Forecast` : undefined),
            }
          : cur.activeDrilldown;

      const nextSnap: NavSnapshot = {
        __ewNav: 1,
        tab: "forecasts",
        forecastIso: iso3,
        forecastIndicator: indicatorCode,
        scrollY: 0,
        drilldown,
      };
      pushHistoryEntry(nextSnap);
      if (iso3) {
        setForecastFocus({ iso: iso3, indicator: indicatorCode, nonce: Date.now() });
      } else {
        setForecastFocus(null);
      }
      setTab("forecasts");
      if (typeof window !== "undefined") {
        window.scrollTo({ top: 0 });
      }
    },
    [pushHistoryEntry],
  );

  const loadGlobalTrade = useCallback(() => {
    if (globalTradeShard || globalTradeLoading) return;
    setGlobalTradeLoading(true);
    api
      .getGlobalTrade()
      .then((gt) => setGlobalTradeShard(gt))
      .catch(() => setGlobalTradeShard(null))
      .finally(() => setGlobalTradeLoading(false));
  }, [globalTradeShard, globalTradeLoading]);

  const openGlobalTrade = useCallback(
    (contextLabel?: string) => {
      loadGlobalTrade();
      const cur = navStateRef.current;
      if (cur.tab !== "heatmap") {
        const nextSnap: NavSnapshot = {
          __ewNav: 1,
          tab: "heatmap",
          section: "global_trade",
          scrollY: 0,
          drilldown: {
            fromTab: cur.tab,
            fromLabel: TAB_LABELS[cur.tab],
            contextLabel: contextLabel ?? "Global Trade",
          },
        };
        pushHistoryEntry(nextSnap);
        setTab("heatmap");
      }
      setGlobalTradeFocusNonce((n) => n + 1);
    },
    [loadGlobalTrade, pushHistoryEntry],
  );

  const openGlobalMarkets = useCallback(
    (subTab: GlobalMarketsSubTab, contextLabel?: string) => {
      const cur = navStateRef.current;
      const drilldown: DrilldownOrigin | null =
        cur.tab !== "global_markets"
          ? {
              fromTab: cur.tab,
              fromLabel: TAB_LABELS[cur.tab],
              contextLabel:
                contextLabel ??
                (subTab === "commodities" ? "Commodities" : "Financial Conditions"),
            }
          : cur.activeDrilldown;

      const nextSnap: NavSnapshot = {
        __ewNav: 1,
        tab: "global_markets",
        globalMarketsSubTab: subTab,
        scrollY: 0,
        drilldown,
      };
      pushHistoryEntry(nextSnap);
      setGlobalMarketsSubTab(subTab);
      setTab("global_markets");
      if (typeof window !== "undefined") {
        window.scrollTo({ top: 0 });
      }
    },
    [pushHistoryEntry],
  );

  const handleDrilldownBack = useCallback(() => {
    if (typeof window !== "undefined") {
      window.history.back();
    }
  }, []);

  const dismissDrilldown = useCallback(() => {
    setActiveDrilldown(null);
    replaceHistoryEntry({ drilldown: null });
  }, [replaceHistoryEntry]);

  const handleSelectIso = useCallback(
    (iso: string) => {
      setSelectedIso(iso);
      replaceHistoryEntry({ selectedIso: iso });
    },
    [replaceHistoryEntry],
  );

  const handleSelectIndicator = useCallback(
    (code: string) => {
      setSelectedIndicatorCode(code);
      replaceHistoryEntry({ selectedIndicatorCode: code });
    },
    [replaceHistoryEntry],
  );

  const handleSelectWeeklyEdition = useCallback(
    (weekId: string) => {
      setWeeklyEdition(weekId);
      replaceHistoryEntry({ weeklyEdition: weekId || undefined });
    },
    [replaceHistoryEntry],
  );

  const handleChangeWeeklyFilter = useCallback(
    (filter: WeeklyReleaseFilter) => {
      setWeeklyReleaseFilter(filter);
      replaceHistoryEntry({ weeklyReleaseFilter: filter });
    },
    [replaceHistoryEntry],
  );

  const openGar = useCallback(
    (iso3?: string, horizon?: 1 | 4, contextLabel?: string) => {
      const cur = navStateRef.current;
      const nextIso = iso3 ?? cur.garIso ?? "USA";
      const nextH: 1 | 4 = horizon === 1 || horizon === 4 ? horizon : cur.garHorizon;
      const drilldown: DrilldownOrigin | null =
        cur.tab !== "gar"
          ? {
              fromTab: cur.tab,
              fromLabel: TAB_LABELS[cur.tab],
              contextLabel: contextLabel ?? `${nextIso} · Growth-at-Risk`,
            }
          : cur.activeDrilldown;

      const nextSnap: NavSnapshot = {
        __ewNav: 1,
        tab: "gar",
        garIso: nextIso,
        garHorizon: nextH,
        scrollY: 0,
        drilldown,
      };
      pushHistoryEntry(nextSnap);
      setGarIso(nextIso);
      setGarHorizon(nextH);
      setTab("gar");
      if (typeof window !== "undefined") {
        window.scrollTo({ top: 0 });
      }
    },
    [pushHistoryEntry],
  );

  const handleSelectGarIso = useCallback(
    (iso: string) => {
      setGarIso(iso);
      replaceHistoryEntry({ garIso: iso });
    },
    [replaceHistoryEntry],
  );

  const handleChangeGarHorizon = useCallback(
    (h: 1 | 4) => {
      setGarHorizon(h);
      replaceHistoryEntry({ garHorizon: h });
    },
    [replaceHistoryEntry],
  );

  const handleGlobalMarketsSubTabChange = useCallback(
    (subTab: GlobalMarketsSubTab) => {
      setGlobalMarketsSubTab(subTab);
      replaceHistoryEntry({ globalMarketsSubTab: subTab });
    },
    [replaceHistoryEntry],
  );

  useEffect(() => {
    if (globalTradeFocusNonce === 0 || tab !== "heatmap") return;
    loadGlobalTrade();
    const id = window.requestAnimationFrame(() => {
      globalTradeRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
    return () => window.cancelAnimationFrame(id);
  }, [globalTradeFocusNonce, tab, globalTradeShard, loadGlobalTrade]);

  useEffect(() => {
    Promise.all([api.getManifest(), api.getCatalog(), api.getHeatmap()])
      .then(([mf, cat, hm]) => {
        setManifest(mf);
        setCatalog(cat);
        setHeatmap(hm.cells);
        setTradePulse(hm.tradePulse ?? null);
        if (
          mf.activeEconomies.length > 0 &&
          !mf.activeEconomies.includes(navStateRef.current.selectedIso)
        ) {
          setSelectedIso(mf.activeEconomies[0]);
        }
      })
      .catch((err: unknown) => {
        setError(err instanceof Error ? err.message : String(err));
      });
  }, []);

  useEffect(() => {
    if (tab === "economy" && selectedIso) {
      api
        .getEconomy(selectedIso)
        .then((sh) => {
          setEconomyShard(sh);
          if (
            sh.series.length > 0 &&
            !sh.series.some((s) => s.indicatorCode === selectedIndicatorCode)
          ) {
            setSelectedIndicatorCode(sh.series[0].indicatorCode);
          }
        })
        .catch(() => setEconomyShard(null));
    }
  }, [tab, selectedIso, selectedIndicatorCode]);

  useEffect(() => {
    if (tab === "theme" && activeThemeCat) {
      api
        .getTheme(activeThemeCat)
        .then((sh) => {
          setThemeShard(sh);
          const codes = Array.from(new Set(sh.series.map((s) => s.indicatorCode)));
          if (codes.length > 0 && !codes.includes(themeIndicator)) {
            setThemeIndicator(codes[0]);
          }
        })
        .catch(() => setThemeShard(null));
    }
  }, [tab, activeThemeCat, themeIndicator]);

  useEffect(() => {
    if (tab === "yield_curves" && yieldCurves.length === 0) {
      api
        .getYieldCurves()
        .then((yc) => setYieldCurves(yc.curves))
        .catch(() => setYieldCurves([]));
    }
    if (tab === "releases" && releases.length === 0) {
      api
        .getReleases()
        .then((r) => setReleases(r.events))
        .catch(() => setReleases([]));
    }
    if (tab === "changes" && changeTracker === null) {
      api
        .getChangeTracker()
        .then((ct) => setChangeTracker(ct))
        .catch(() => setChangeTracker(null));
    }
    if (tab === "gar" && garShard === null) {
      api
        .getGar()
        .then((g) => setGarShard(g))
        .catch(() => setGarShard(null));
    }
    if (tab === "weekly" && weeklyReports === null) {
      api
        .getWeeklyReports()
        .then((wr) => setWeeklyReports(wr))
        .catch(() => setWeeklyReports({ builtAt: "", reportsCount: 0, reports: [] }));
    }
    if (tab === "fx" && fxValuation === null) {
      api
        .getFxValuation()
        .then((fx) => setFxValuation(fx))
        .catch(() => setFxValuation(null));
    }
    if (tab === "global_markets" && globalMarketsShard === null) {
      api
        .getGlobalMarkets()
        .then((gm) => setGlobalMarketsShard(gm))
        .catch(() => setGlobalMarketsShard(null));
    }
    if (tab === "forecasts" && forecastsShard === null) {
      api
        .getForecasts()
        .then((f) => setForecastsShard(f))
        .catch(() => setForecastsShard(null));
    }
    if (tab === "health" && health === null) {
      api
        .getHealth()
        .then((h) => setHealth(h))
        .catch(() => setHealth(null));
    }
  }, [
    tab,
    releases.length,
    yieldCurves.length,
    forecastsShard,
    fxValuation,
    globalMarketsShard,
    changeTracker,
    garShard,
    weeklyReports,
    health,
  ]);

  const activeCountries = useMemo(() => {
    if (!catalog) return [];
    return catalog.countries.filter((c) => (c.activeSeriesCount ?? 0) > 0);
  }, [catalog]);

  const filteredCountries = useMemo(
    () => filterCountries(activeCountries, tierFilter, regionFilter, countrySearch),
    [activeCountries, tierFilter, regionFilter, countrySearch],
  );

  // Heatmap matrix data + thematic 3-column lenses
  const heatmapMatrix = useMemo(() => {
    const byKey = new Map<string, HeatmapCell>();
    for (const cell of heatmap) {
      byKey.set(`${cell.countryIso}:${cell.indicatorCode}`, cell);
    }
    let cols = catalog?.indicators.filter((i) => i.category === heatmapTheme) ?? [];
    if (heatmapTheme === "HEADLINE") {
      cols = HEADLINE_MATRIX_CODES.map((code) =>
        catalog?.indicators.find((i) => i.code === code),
      ).filter((x): x is IndicatorMeta => Boolean(x));
    } else if (heatmapTheme === "GDP_BREAKDOWN") {
      cols = GDP_BREAKDOWN_CODES.map((code) =>
        catalog?.indicators.find((i) => i.code === code),
      ).filter((x): x is IndicatorMeta => Boolean(x));
    }

    const colByCode = new Map(cols.map((c) => [c.code, c]));
    let lensGroups: { id: string; label: string; shortLabel: string; cols: IndicatorMeta[] }[] = [];

    if (heatmapTheme === "HEADLINE") {
      lensGroups = HEADLINE_LENS_META.map((g, idx) => ({
        id: String(idx),
        label: g.label,
        shortLabel: g.shortLabel,
        cols: g.codes.map((c) => colByCode.get(c)).filter((x): x is IndicatorMeta => Boolean(x)),
      })).filter((g) => g.cols.length > 0);
    } else if (heatmapTheme === "GDP_BREAKDOWN") {
      lensGroups = GDP_LENS_META.map((g, idx) => ({
        id: String(idx),
        label: g.label,
        shortLabel: g.shortLabel,
        cols: g.codes.map((c) => colByCode.get(c)).filter((x): x is IndicatorMeta => Boolean(x)),
      })).filter((g) => g.cols.length > 0);
    } else {
      for (let i = 0; i < cols.length; i += 3) {
        const chunk = cols.slice(i, i + 3);
        const idx = Math.floor(i / 3);
        lensGroups.push({
          id: String(idx),
          label: chunk.map((c) => c.shortName.split(" ")[0]).join(" · "),
          shortLabel: `Set ${idx + 1} (${chunk.length})`,
          cols: chunk,
        });
      }
    }

    return { byKey, cols, lensGroups };
  }, [heatmap, heatmapTheme, catalog]);

  const visibleHeatmapCols = useMemo(() => {
    const all = heatmapMatrix.cols;
    if (heatmapLens === "ALL") return all;
    const foundIdx = heatmapMatrix.lensGroups.findIndex((g) => g.id === heatmapLens);
    const groupIdx = foundIdx >= 0 ? foundIdx : 0;
    const group = heatmapMatrix.lensGroups[groupIdx];
    if (!group) return all;
    if (isTabletBand && all.length > 3) {
      const firstCode = group.cols[0]?.code;
      const rawStart = firstCode ? Math.max(0, all.findIndex((c) => c.code === firstCode)) : 0;
      const winSize = Math.min(6, all.length);
      const clampedStart = Math.max(0, Math.min(rawStart, all.length - winSize));
      return all.slice(clampedStart, clampedStart + winSize);
    }
    return group.cols;
  }, [heatmapMatrix, heatmapLens, isTabletBand]);

  // Selected series in Economy View
  const activeEconomySeriesList = useMemo(() => {
    if (!economyShard) return [];
    if (selectedThemeFilter === "ALL") return economyShard.series;
    return economyShard.series.filter((s) => s.category === selectedThemeFilter);
  }, [economyShard, selectedThemeFilter]);

  const focusedSeries = useMemo(() => {
    if (!economyShard) return null;
    return (
      economyShard.series.find((s) => s.indicatorCode === selectedIndicatorCode) ??
      economyShard.series[0] ??
      null
    );
  }, [economyShard, selectedIndicatorCode]);

  const focusedChartPayload = useMemo(() => {
    if (!focusedSeries) return null;
    let rawVals = focusedSeries.displayValues;
    let unit = focusedSeries.displayUnit;
    if (transformMode === "yoy") {
      rawVals = focusedSeries.yoyValues;
      unit = focusedSeries.units === "PCT" ? "pp YoY" : "% YoY";
    } else if (transformMode === "seq") {
      rawVals = focusedSeries.seqValues ?? focusedSeries.displayValues;
      unit =
        focusedSeries.transform === "QOQ_SAAR" && focusedSeries.frequency === "Q"
          ? "% QoQ SAAR"
          : focusedSeries.frequency === "Q"
            ? "% QoQ"
            : "Seq Chg";
    } else if (transformMode === "level") {
      rawVals = focusedSeries.levels;
      unit = focusedSeries.currency
        ? `${focusedSeries.units} (${focusedSeries.currency})`
        : focusedSeries.units;
    }
    const sliced = sliceByRange(focusedSeries.dates, rawVals, rangeWindow);
    const lines: PlotLine[] = [
      {
        name: `${focusedSeries.countryName} — ${focusedSeries.shortName}`,
        dates: sliced.dates,
        values: sliced.values,
      },
    ];
    return { lines, unit };
  }, [focusedSeries, transformMode, rangeWindow]);

  // Theme multi-country overlay lines
  const themeOverlay = useMemo(() => {
    if (!themeShard) return { codes: [], lines: [], unit: "", rows: [] as SeriesDetail[] };
    const codes = Array.from(new Set(themeShard.series.map((s) => s.indicatorCode)));
    const matching = themeShard.series.filter((s) => s.indicatorCode === themeIndicator);
    const selected = matching.filter((s) => comparedIsos.includes(s.countryIso));
    const unitPool = selected.length > 0 ? selected : matching;
    let unit = "";
    if (transformMode === "level") {
      unit = unitPool[0]?.units ?? "";
    } else if (transformMode === "yoy") {
      unit = unitPool[0]?.units === "PCT" ? "pp YoY" : "% YoY";
    } else {
      const distinctUnits = Array.from(
        new Set(unitPool.map((s) => s.displayUnit).filter(Boolean)),
      );
      unit = distinctUnits.length <= 1 ? (distinctUnits[0] ?? "") : distinctUnits.join(" / ");
    }
    const lines: PlotLine[] = selected.map((s) => {
      const isNativeYoyPct =
        s.transform === "LEVEL" &&
        (s.units === "PCT" || s.units === "PCT_YOY") &&
        s.indicatorCode === "GDP_REAL";
      const vals =
        transformMode === "level"
          ? s.levels
          : transformMode === "yoy"
            ? isNativeYoyPct
              ? s.displayValues
              : s.yoyValues
            : s.displayValues;
      const sliced = sliceByRange(s.dates, vals, rangeWindow);
      const unitSuffix =
        transformMode === "default" && unit.includes("/") && s.displayUnit
          ? ` [${s.displayUnit}]`
          : "";
      return {
        name: `${s.countryIso} (${s.countryName})${unitSuffix}`,
        dates: sliced.dates,
        values: sliced.values,
      };
    });
    return { codes, lines, unit, rows: matching };
  }, [themeShard, themeIndicator, comparedIsos, transformMode, rangeWindow]);

  // Yield curves computed chart lines
  const filteredCurves = useMemo(
    () => yieldCurves.filter((c) => c.curveType === ycType),
    [yieldCurves, ycType],
  );

  const ycCrossLines = useMemo<CurveLineSpec[]>(() => {
    return filteredCurves
      .filter((c) => ycSelectedIsos.includes(c.countryIso) && c.snapshots.length > 0)
      .map((c) => ({
        name: c.countryIso,
        tenors: c.snapshots[0].tenors,
        yields: c.snapshots[0].yields,
      }));
  }, [filteredCurves, ycSelectedIsos]);

  const ycReplayEntry = useMemo(
    () =>
      filteredCurves.find((c) => c.countryIso === ycReplayIso) ??
      filteredCurves[0] ??
      null,
    [filteredCurves, ycReplayIso],
  );

  const ycReplayLines = useMemo<CurveLineSpec[]>(() => {
    if (!ycReplayEntry) return [];
    const lines: CurveLineSpec[] = [];
    const snapColors = [
      "#22d3ee",
      "#fbbf24",
      "#34d399",
      "#f472b6",
      "#a78bfa",
      "#60a5fa",
      "#a3e635",
    ];
    ycReplayEntry.snapshots.forEach((snap, idx) => {
      lines.push({
        name: `${snap.label} (${snap.date})`,
        tenors: snap.tenors,
        yields: snap.yields,
        dashed: idx > 0,
        width: idx === 0 ? 2.8 : 1.6,
        color: snapColors[idx % snapColors.length],
      });
    });
    if (ycShowForward && ycReplayEntry.forwardCurve) {
      lines.push({
        name: `Inst. Forward (${ycReplayEntry.latestDate})`,
        tenors: ycReplayEntry.forwardCurve.tenors,
        yields: ycReplayEntry.forwardCurve.yields,
        dashed: true,
        width: 2.0,
        color: "#fb923c",
      });
    }
    return lines;
  }, [ycReplayEntry, ycShowForward]);

  const ycHistorySlopeLines = useMemo<PlotLine[]>(() => {
    if (!ycReplayEntry) return [];
    const sl = sliceByRange(
      ycReplayEntry.history.dates,
      ycReplayEntry.history.slope2s10sBps,
      ycRange,
    );
    return [
      {
        name: `${ycReplayEntry.countryIso} 2s10s Slope`,
        dates: sl.dates,
        values: sl.values,
        color: "#22d3ee",
      },
    ];
  }, [ycReplayEntry, ycRange]);

  const ycHistorySingleTpLines = useMemo<PlotLine[]>(() => {
    if (!ycReplayEntry || !ycReplayEntry.history.termPremium10yBps) return [];
    const sl = sliceByRange(
      ycReplayEntry.history.dates,
      ycReplayEntry.history.termPremium10yBps,
      ycRange,
    );
    return [
      {
        name: `${ycReplayEntry.countryIso} 10Y Term Premium`,
        dates: sl.dates,
        values: sl.values,
        color: "#34d399",
      },
    ];
  }, [ycReplayEntry, ycRange]);

  const ycCrossTpLines = useMemo<PlotLine[]>(() => {
    return filteredCurves
      .filter(
        (c) =>
          ycSelectedIsos.includes(c.countryIso) &&
          c.termPremium?.supported &&
          (c.history.termPremium10yBps?.length ?? 0) > 0,
      )
      .map((c) => {
        const sl = sliceByRange(
          c.history.dates,
          c.history.termPremium10yBps ?? [],
          ycRange,
        );
        const mid = c.termPremium?.modelId;
        const tag =
          mid === "ACM_5F" ? "ACM-5F" : mid === "EZ_JOINT_5F" ? "EZ-5F" : "NS-3F";
        return {
          name: `${c.countryIso} (${tag})`,
          dates: sl.dates,
          values: sl.values,
        };
      });
  }, [filteredCurves, ycSelectedIsos, ycRange]);

  const ycDecompLines = useMemo<PlotLine[]>(() => {
    if (!ycReplayEntry || !ycReplayEntry.termPremium?.supported) return [];
    const tpMeta = ycReplayEntry.termPremium;
    const dts = ycReplayEntry.history.dates;
    const slY10 = sliceByRange(dts, ycReplayEntry.history.y10, ycRange);
    const slEh = sliceByRange(dts, ycReplayEntry.history.expectedRate10yPct ?? [], ycRange);
    const slTp = sliceByRange(dts, ycReplayEntry.history.termPremium10yPct ?? [], ycRange);
    const isEzNonBund =
      tpMeta.modelId === "EZ_JOINT_5F" &&
      ycReplayEntry.countryIso !== "DEU" &&
      (ycReplayEntry.history.coreTermPremium10yPct?.length ?? 0) > 0 &&
      (ycReplayEntry.history.sovereignSpread10yPct?.length ?? 0) > 0;

    const lines: PlotLine[] = [
      {
        name: "10Y Zero Yield",
        dates: slY10.dates,
        values: slY10.values,
        color: "#22d3ee",
      },
      {
        name:
          tpMeta.modelId === "EZ_JOINT_5F"
            ? "Common EZ Expected Rate (EH)"
            : "10Y Expected Short Rate (EH)",
        dates: slEh.dates,
        values: slEh.values,
        color: "#fbbf24",
        dashed: true,
      },
      {
        name:
          tpMeta.modelId === "EZ_JOINT_5F" && ycReplayEntry.countryIso !== "DEU"
            ? "Total 10Y Risk Premium"
            : "10Y Term Premium",
        dates: slTp.dates,
        values: slTp.values,
        color: "#34d399",
      },
    ];

    if (isEzNonBund) {
      const slCore = sliceByRange(
        dts,
        ycReplayEntry.history.coreTermPremium10yPct ?? [],
        ycRange,
      );
      const slSprd = sliceByRange(
        dts,
        ycReplayEntry.history.sovereignSpread10yPct ?? [],
        ycRange,
      );
      lines.push(
        {
          name: "Core Bund Term Premium",
          dates: slCore.dates,
          values: slCore.values,
          color: "#a78bfa",
          dashed: true,
        },
        {
          name: "Sovereign Spread vs. Bund",
          dates: slSprd.dates,
          values: slSprd.values,
          color: "#f472b6",
        },
      );
    }
    return lines;
  }, [ycReplayEntry, ycRange]);

  const ycTpSummaryStats = useMemo(() => {
    const supported = filteredCurves.filter((c) => c.termPremium?.supported && c.termPremium);
    if (supported.length === 0) return null;
    const sorted = [...supported].sort(
      (a, b) => (b.termPremium?.termPremium10yBps ?? 0) - (a.termPremium?.termPremium10yBps ?? 0),
    );
    const acmCount = supported.filter((c) => c.termPremium?.modelId === "ACM_5F").length;
    const ezCount = supported.filter((c) => c.termPremium?.modelId === "EZ_JOINT_5F").length;
    const nsCount = supported.length - acmCount - ezCount;
    const usEntry = supported.find((c) => c.countryIso === "USA") ?? sorted[0];
    const ezEntry = supported.find((c) => c.termPremium?.modelId === "EZ_JOINT_5F") ?? null;
    return {
      totalCount: supported.length,
      acmCount,
      ezCount,
      nsCount,
      usEntry,
      ezEntry,
      highest: sorted[0],
      lowest: sorted[sorted.length - 1],
    };
  }, [filteredCurves]);

  // Releases filtered & sorted list
  const sortedReleases = useMemo(() => {
    const q = releaseSearch.trim().toLowerCase();
    const filtered = releases.filter((r) => {
      if (releaseTheme !== "ALL" && r.category !== releaseTheme) return false;
      if (!q) return true;
      return (
        r.countryIso.toLowerCase().includes(q) ||
        r.countryName.toLowerCase().includes(q) ||
        r.indicatorName.toLowerCase().includes(q) ||
        r.indicatorCode.toLowerCase().includes(q)
      );
    });

    const dir = releaseSortDesc ? -1 : 1;
    return [...filtered].sort((a, b) => {
      if (releaseSortId === "actualValue" || releaseSortId === "revisionDelta") {
        const av = a[releaseSortId] ?? -Infinity;
        const bv = b[releaseSortId] ?? -Infinity;
        return (av - bv) * dir;
      }
      const as = String(a[releaseSortId] ?? "");
      const bs = String(b[releaseSortId] ?? "");
      return as.localeCompare(bs) * dir;
    });
  }, [releases, releaseSearch, releaseTheme, releaseSortId, releaseSortDesc]);

  if (error) {
    return (
      <div className="min-h-screen bg-slate-950 p-4 text-slate-200 md:p-8">
        <div className="mx-auto max-w-2xl rounded-xl border border-rose-800 bg-rose-950/40 p-6">
          <h1 className="text-lg font-semibold text-rose-200">Static Data Shards Not Found</h1>
          <p className="mt-2 text-sm break-words text-rose-300/90">{error}</p>
          <p className="mt-4 font-mono text-xs break-words text-slate-300">
            Run locally: <code>uv run econwatch ingest --tier G10</code> then{" "}
            <code>uv run econwatch publish</code>
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <AppHeader
        tab={tab}
        onSelectTab={goTo}
        manifest={manifest}
        forecastOriginLabel={
          forecastsShard ? `Built ${forecastsShard.builtAt.slice(0, 10)}` : null
        }
      />

      <main className="mx-auto max-w-[1600px] p-3 md:p-4">
        {activeDrilldown && (
          <div
            role="region"
            aria-label="Drill-down navigation"
            className="mb-3 flex min-w-0 items-center justify-between gap-2 rounded-xl border border-cyan-500/35 bg-cyan-950/35 px-2.5 py-2 sm:px-3"
          >
            <div className="flex min-w-0 flex-1 items-center gap-2">
              <button
                type="button"
                onClick={handleDrilldownBack}
                className="inline-flex min-h-8 shrink-0 items-center gap-1.5 rounded-lg border border-cyan-400/45 bg-cyan-500/20 px-2.5 py-1 text-xs font-semibold text-cyan-100 transition hover:bg-cyan-500/30"
              >
                <ArrowLeft className="h-3.5 w-3.5 shrink-0" />
                <span>Back to {activeDrilldown.fromLabel}</span>
              </button>
              {activeDrilldown.contextLabel && (
                <span className="hidden min-w-0 truncate font-mono text-[11px] text-slate-300 sm:inline">
                  from {activeDrilldown.contextLabel}
                </span>
              )}
            </div>
            <button
              type="button"
              onClick={dismissDrilldown}
              aria-label="Dismiss back banner"
              title="Dismiss"
              className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-md text-slate-400 transition hover:bg-slate-800/80 hover:text-slate-100"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {/* 1. GLOBAL REGIME MATRIX (Table #1 — Zero-Scroll Thematic 3-Col Lenses) */}
        {tab === "heatmap" && (
          <section className="space-y-4">
            <Card className="space-y-2.5">
              {/* Compact 2/3/flex Theme Grid */}
              <div className="grid min-w-0 grid-cols-2 gap-1 sm:grid-cols-3 lg:flex lg:flex-wrap lg:items-center lg:gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    setHeatmapTheme("HEADLINE");
                    if (heatmapLens !== "ALL") setHeatmapLens("0");
                  }}
                  className={`min-h-8 min-w-0 truncate rounded-md px-2 py-1 text-xs font-medium transition ${
                    heatmapTheme === "HEADLINE"
                      ? "bg-cyan-500/20 text-cyan-100 ring-1 ring-cyan-500/40"
                      : "bg-slate-950 text-slate-300 hover:bg-slate-800"
                  }`}
                >
                  {shortThemeLabel("HEADLINE")}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setHeatmapTheme("GDP_BREAKDOWN");
                    if (heatmapLens !== "ALL") setHeatmapLens("0");
                  }}
                  className={`min-h-8 min-w-0 truncate rounded-md px-2 py-1 text-xs font-medium transition ${
                    heatmapTheme === "GDP_BREAKDOWN"
                      ? "bg-indigo-500/25 text-indigo-100 ring-1 ring-indigo-500/50"
                      : "bg-slate-950 text-slate-300 hover:bg-slate-800"
                  }`}
                >
                  {shortThemeLabel("GDP_BREAKDOWN")}
                </button>
                {catalog?.themes.map((th) => (
                  <button
                    key={th.code}
                    type="button"
                    onClick={() => {
                      setHeatmapTheme(th.code);
                      if (heatmapLens !== "ALL") setHeatmapLens("0");
                    }}
                    className={`min-h-8 min-w-0 truncate rounded-md px-2 py-1 text-xs font-medium transition ${
                      heatmapTheme === th.code
                        ? "bg-cyan-500/20 text-cyan-100 ring-1 ring-cyan-500/40"
                        : "bg-slate-950 text-slate-300 hover:bg-slate-800"
                    }`}
                  >
                    {shortThemeLabel(th.code, th.label)}
                  </button>
                ))}
              </div>

              <CardSection className="flex min-w-0 flex-col gap-2 lg:flex-row lg:items-center lg:justify-between">
                <TierRegionFilter
                  tier={tierFilter}
                  onTierChange={setTierFilter}
                  region={regionFilter}
                  onRegionChange={setRegionFilter}
                  totalCount={activeCountries.length}
                />

                <div className="flex w-full min-w-0 flex-wrap items-center justify-between gap-2 lg:w-auto">
                  <input
                    type="text"
                    value={countrySearch}
                    onChange={(e) => setCountrySearch(e.target.value)}
                    placeholder="Search economy (e.g. TWN, BRA)..."
                    className="min-h-8 w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 placeholder:text-slate-400 focus:border-cyan-500 focus:outline-none sm:w-52"
                  />
                  <span className="text-[11px] text-slate-400">
                    {filteredCountries.length} economies
                  </span>
                </div>
              </CardSection>
            </Card>

            <Card className="space-y-2.5">
              {(heatmapMatrix.lensGroups.length > 1 || tradePulse) && (
                <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
                  {heatmapMatrix.lensGroups.length > 1 ? (
                    <LensSwitcherBar
                      lenses={heatmapMatrix.lensGroups}
                      activeLens={
                        heatmapLens === "ALL" ||
                        heatmapMatrix.lensGroups.some((g) => g.id === heatmapLens)
                          ? heatmapLens
                          : "0"
                      }
                      onChange={setHeatmapLens}
                      allLens={{
                        id: "ALL",
                        label: `All (${heatmapMatrix.cols.length})`,
                        minScreen: "xl",
                      }}
                      label="Indicators:"
                    />
                  ) : (
                    <span className="text-[11px] text-slate-400">
                      Tap any cell to inspect series history
                    </span>
                  )}

                  {tradePulse ? (
                    <button
                      type="button"
                      onClick={() => openGlobalTrade()}
                      className="inline-flex min-h-7 max-w-full items-center gap-1.5 rounded-md border border-cyan-500/35 bg-cyan-500/12 px-2 py-1 font-mono text-[11px] font-medium text-cyan-200 transition hover:bg-cyan-500/20"
                    >
                      <span className="truncate sm:hidden">
                        World trade{" "}
                        {tradePulse.worldTrade3m3m !== null
                          ? `${tradePulse.worldTrade3m3m >= 0 ? "+" : ""}${tradePulse.worldTrade3m3m.toFixed(1)}%`
                          : "—"}
                        {tradePulse.cpbPeriod ? ` · ${tradePulse.cpbPeriod.slice(5)}` : ""} ↓
                      </span>
                      <span className="hidden truncate sm:inline">
                        World trade{" "}
                        {tradePulse.worldTrade3m3m !== null
                          ? `${tradePulse.worldTrade3m3m >= 0 ? "+" : ""}${tradePulse.worldTrade3m3m.toFixed(1)}% 3m/3m`
                          : "—"}
                        {tradePulse.gscpi !== null
                          ? ` · GSCPI ${tradePulse.gscpi >= 0 ? "+" : ""}${tradePulse.gscpi.toFixed(2)}σ`
                          : ""}
                        {tradePulse.cpbPeriod ? ` · ${tradePulse.cpbPeriod}` : ""} ↓
                      </span>
                    </button>
                  ) : (
                    <span className="text-[11px] text-slate-400">
                      Tap any cell to inspect series history
                    </span>
                  )}
                </div>
              )}

              <CardBleed className={heatmapMatrix.lensGroups.length > 1 ? "border-t border-slate-800" : ""}>
                <table className="w-full table-fixed border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-700 bg-slate-900 text-[11px] text-slate-300">
                      <th className="w-[58px] px-2 py-2.5 font-semibold text-slate-100 sm:w-[132px] xl:w-[116px] md:px-3">
                        Econ
                      </th>
                      {visibleHeatmapCols.map((col) => (
                        <th key={col.code} className="px-1.5 py-2 font-medium sm:px-2">
                          <div className="truncate text-slate-100" title={col.name}>
                            {col.shortName}
                          </div>
                          <div className="truncate font-mono text-[11px] text-slate-400">
                            {col.defaultFrequency}·{col.defaultTransform}
                          </div>
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/80">
                    {filteredCountries.map((c) => (
                      <tr key={c.iso3} className="hover:bg-slate-800/55">
                        <td className="truncate px-2 py-2 font-medium md:px-3">
                          <button
                            type="button"
                            onClick={() => jumpToEconomy(c.iso3, `${c.iso3} · ${c.name}`)}
                            title={`${c.iso3} — ${c.name} (${c.activeSeriesCount} series)`}
                            className="max-w-full truncate text-left hover:text-cyan-300"
                          >
                            <span className="font-mono font-bold text-cyan-300">{c.iso3}</span>
                            <span className="hidden text-slate-200 sm:inline"> {c.name}</span>
                          </button>
                        </td>
                        {visibleHeatmapCols.map((col) => {
                          const cell = heatmapMatrix.byKey.get(`${c.iso3}:${col.code}`);
                          if (!cell) {
                            return (
                              <td
                                key={col.code}
                                className="px-1 py-2 text-center text-slate-500"
                              >
                                —
                              </td>
                            );
                          }
                          return (
                            <td key={col.code} className="p-1">
                              <button
                                type="button"
                                onClick={() =>
                                  jumpToSeries(c.iso3, col.code, `${c.iso3} · ${col.shortName}`)
                                }
                                title={`${c.name} — ${col.name}: ${formatVal(cell.latestValue)} ${cell.displayUnit} (${cell.latestPeriod})`}
                                className={`w-full min-w-0 rounded border px-1.5 py-1 text-left transition hover:ring-1 hover:ring-cyan-400 ${zscoreBadgeClass(cell.zscore5y, cell.higherIsExpansionary)}`}
                              >
                                <div className="flex min-w-0 items-baseline justify-between gap-0.5">
                                  <span className="font-mono text-[11px] font-semibold sm:text-xs">
                                    {compactNumber(cell.latestValue)}
                                  </span>
                                  {cell.zscore5y !== null && (
                                    <span className="hidden shrink-0 font-mono text-[11px] text-slate-200 sm:inline">
                                      {cell.zscore5y >= 0 ? "+" : ""}
                                      {cell.zscore5y.toFixed(1)}σ
                                    </span>
                                  )}
                                </div>
                                <div className="mt-0.5 flex min-w-0 items-center justify-between gap-0.5 text-[11px] text-slate-300">
                                  <span className="truncate sm:hidden">
                                    {cell.zscore5y !== null
                                      ? `${cell.zscore5y >= 0 ? "+" : ""}${cell.zscore5y.toFixed(1)}σ`
                                      : cell.displayUnit}
                                  </span>
                                  <span className="hidden truncate sm:inline">
                                    {cell.displayUnit}
                                  </span>
                                  <span className="shrink-0 font-mono">
                                    {compactPeriod(cell.latestPeriod)}
                                  </span>
                                </div>
                              </button>
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </CardBleed>
            </Card>

            {/* 1A-2. GLOBAL TRADE & SUPPLY CHAINS (Sibling Card — independent of country filters above) */}
            <GlobalTradeSection
              shard={globalTradeShard}
              loading={globalTradeLoading}
              onRequestLoad={loadGlobalTrade}
              sectionRef={globalTradeRef}
            />
          </section>
        )}

        {/* 1B. WEEKLY TRACKING BRIEFING */}
        {tab === "weekly" && (
          <WeeklyTracking
            shard={weeklyReports}
            selectedWeekId={weeklyEdition}
            onSelectWeekId={handleSelectWeeklyEdition}
            releaseFilter={weeklyReleaseFilter}
            onChangeReleaseFilter={handleChangeWeeklyFilter}
            onJumpToSeries={jumpToSeries}
            onOpenForecast={openForecast}
            onOpenGlobalTrade={openGlobalTrade}
            onOpenGlobalMarkets={openGlobalMarkets}
            onOpenGar={openGar}
          />
        )}

        {/* 1C. SINCE-DATE THEME CHANGE HEATMAP */}
        {tab === "changes" && (
          <ChangeHeatmap
            shard={changeTracker}
            themes={catalog?.themes ?? []}
            countries={catalog?.countries ?? []}
            persistedState={changeHeatmapState}
            onPersistState={setChangeHeatmapState}
            onJumpToSeries={jumpToSeries}
          />
        )}

        {/* 1D. GROWTH-AT-RISK & EARLY WARNING MONITOR */}
        {tab === "gar" && (
          <GarMonitorStudio
            shard={garShard}
            countries={catalog?.countries ?? []}
            selectedIso={garIso}
            horizon={garHorizon}
            onSelectIso={handleSelectGarIso}
            onChangeHorizon={handleChangeGarHorizon}
            onJumpToEconomy={jumpToEconomy}
            onOpenForecast={openForecast}
          />
        )}

        {/* 2. BY ECONOMY (Unified SingleEconomyPicker + MobileIndicatorPicker + Table #2 ALFRED) */}
        {tab === "economy" && (
          <section className="space-y-4">
            <Card>
              <SingleEconomyPicker
                countries={activeCountries}
                selectedIso={selectedIso}
                onSelect={handleSelectIso}
              />
            </Card>

            <div className="grid grid-cols-1 items-start gap-4 xl:grid-cols-12">
              {/* Mobile/Tablet Indicator Picker Trigger (< xl) */}
              <MobileIndicatorPicker
                allSeries={economyShard?.series ?? []}
                themes={catalog?.themes ?? []}
                selectedCode={focusedSeries?.indicatorCode ?? selectedIndicatorCode}
                selectedThemeFilter={selectedThemeFilter}
                onThemeFilterChange={setSelectedThemeFilter}
                onSelectIndicator={handleSelectIndicator}
              />

              {/* Wide Desktop Sticky Indicator Sidebar (xl:+) */}
              <div className="hidden min-w-0 space-y-2 xl:sticky xl:top-[calc(var(--header-h)+12px)] xl:col-span-4 xl:flex xl:max-h-[calc(100dvh-var(--header-h)-24px)] xl:flex-col">
                <Card className="p-2">
                  <div className="flex flex-wrap gap-1">
                    <button
                      type="button"
                      onClick={() => setSelectedThemeFilter("ALL")}
                      className={`min-h-7 rounded px-2 py-1 text-[11px] font-medium ${
                        selectedThemeFilter === "ALL"
                          ? "bg-slate-700 text-white"
                          : "text-slate-300 hover:bg-slate-800"
                      }`}
                    >
                      All ({economyShard?.series.length ?? 0})
                    </button>
                    {catalog?.themes.map((th) => (
                      <button
                        key={th.code}
                        type="button"
                        onClick={() => setSelectedThemeFilter(th.code)}
                        className={`min-h-7 rounded px-2 py-1 text-[11px] font-medium ${
                          selectedThemeFilter === th.code
                            ? "bg-cyan-500/20 text-cyan-100 ring-1 ring-cyan-500/45"
                            : "text-slate-300 hover:bg-slate-800"
                        }`}
                      >
                        {shortThemeLabel(th.code, th.label)}
                      </button>
                    ))}
                  </div>
                </Card>

                <div
                  data-scroll-restore="economy-indicator-list"
                  className="min-h-0 flex-1 divide-y divide-slate-800/80 overflow-x-hidden overflow-y-auto rounded-xl border border-slate-700/80 bg-slate-900"
                >
                  {activeEconomySeriesList.map((s) => {
                    const selected = s.indicatorCode === focusedSeries?.indicatorCode;
                    return (
                      <button
                        key={s.canonicalId}
                        type="button"
                        onClick={() => handleSelectIndicator(s.indicatorCode)}
                        className={`flex w-full min-w-0 items-center justify-between gap-2 px-3 py-2.5 text-left transition ${
                          selected
                            ? "bg-cyan-500/15 ring-1 ring-inset ring-cyan-500/40"
                            : "hover:bg-slate-800/70"
                        }`}
                      >
                        <div className="min-w-0 flex-1">
                          <div className="truncate text-xs font-medium text-slate-100">
                            {s.indicatorName}
                          </div>
                          <div className="truncate text-[11px] text-slate-400">
                            {shortThemeLabel(s.category, s.categoryLabel)} · {s.frequency} ·{" "}
                            {s.provider}
                          </div>
                        </div>
                        <div className="shrink-0 text-right">
                          <div className="font-mono text-xs font-semibold text-cyan-300">
                            {compactNumber(s.latestValue)}{" "}
                            <span className="text-[11px] font-normal text-slate-300">
                              {s.displayUnit}
                            </span>
                          </div>
                          <div className="font-mono text-[11px] text-slate-400">
                            {s.latestPeriod}
                          </div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Detail Chart + Metadata + Zero-Scroll ALFRED Revisions */}
              <div className="min-w-0 space-y-4 xl:col-span-8">
                {focusedSeries && focusedChartPayload && (
                  <Card className="space-y-3">
                    <div className="grid min-w-0 grid-cols-1 gap-2 sm:flex sm:flex-wrap sm:items-center sm:justify-between">
                      <Segmented
                        options={
                          focusedSeries.transform === "QOQ_SAAR" && focusedSeries.frequency === "Q"
                            ? [
                                { value: "default", shortLabel: "SAAR", label: "QoQ SAAR" },
                                { value: "yoy", shortLabel: "YoY", label: "YoY" },
                                { value: "level", shortLabel: "Level", label: "Raw Level" },
                              ]
                            : [
                                {
                                  value: "default",
                                  shortLabel: "Canon.",
                                  label: `Canonical (${focusedSeries.displayUnit || focusedSeries.transform})`,
                                },
                                { value: "yoy", shortLabel: "YoY", label: "YoY" },
                                { value: "seq", shortLabel: "Seq", label: "Sequential" },
                                { value: "level", shortLabel: "Level", label: "Raw Level" },
                              ]
                        }
                        value={
                          focusedSeries.transform === "QOQ_SAAR" &&
                          focusedSeries.frequency === "Q" &&
                          transformMode === "seq"
                            ? "default"
                            : transformMode
                        }
                        onChange={setTransformMode}
                        ariaLabel="Series transform"
                        className="w-full sm:w-auto"
                      />

                      <div className="flex min-w-0 items-center gap-1.5">
                        <Segmented
                          options={RANGE_OPTIONS}
                          value={rangeWindow}
                          onChange={setRangeWindow}
                          accent="slate"
                          ariaLabel="Date range"
                          className="min-w-0 flex-1 sm:w-52 sm:flex-none"
                        />
                        <button
                          type="button"
                          onClick={() => exportSeriesCsv(focusedSeries)}
                          className="inline-flex min-h-8 shrink-0 items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs font-medium text-slate-200 hover:border-cyan-500/50 hover:text-cyan-200"
                        >
                          <Download className="h-3.5 w-3.5" /> CSV
                        </button>
                      </div>
                    </div>

                    <TimeSeriesChart
                      title={`${focusedSeries.countryName} — ${focusedSeries.indicatorName}`}
                      subtitle={`Canonical: ${focusedSeries.canonicalId} · Source: ${focusedSeries.provider} (${focusedSeries.seriesId}) · Rank ${focusedSeries.priorityRank} · ${focusedSeries.seasonalAdj}`}
                      unitLabel={focusedChartPayload.unit}
                      lines={focusedChartPayload.lines}
                      height={400}
                    />

                    <CardSection>
                      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
                        <div className="min-w-0">
                          <div className="truncate text-[11px] text-slate-400">
                            Latest ({focusedSeries.latestPeriod})
                          </div>
                          <div className="truncate font-mono text-sm font-semibold text-white">
                            {formatVal(focusedSeries.latestValue)} {focusedSeries.displayUnit}
                          </div>
                        </div>
                        <div className="min-w-0">
                          <div className="truncate text-[11px] text-slate-400">Prior Period</div>
                          <div className="truncate font-mono text-sm text-slate-200">
                            {formatVal(focusedSeries.priorValue)} {focusedSeries.displayUnit}
                          </div>
                        </div>
                        <div className="min-w-0">
                          <div className="truncate text-[11px] text-slate-400">Raw Level</div>
                          <div className="truncate font-mono text-sm text-slate-200">
                            {compactNumber(focusedSeries.latestLevel)}
                          </div>
                        </div>
                        <div className="min-w-0">
                          <div className="truncate text-[11px] text-slate-400">5Y Z-Score</div>
                          <div className="truncate font-mono text-sm text-cyan-300">
                            {focusedSeries.zscore5y !== null ? `${focusedSeries.zscore5y}σ` : "—"}
                          </div>
                        </div>
                        <div className="min-w-0">
                          <div className="truncate text-[11px] text-slate-400">10Y Percentile</div>
                          <div className="truncate font-mono text-sm text-slate-200">
                            {focusedSeries.percentile10y !== null
                              ? `${focusedSeries.percentile10y}%`
                              : "—"}
                          </div>
                        </div>
                      </div>
                    </CardSection>
                  </Card>
                )}

                {/* Table #2: Zero-Scroll Point-in-Time Vintage & Benchmark Revisions */}
                {focusedSeries &&
                  ((focusedSeries.revisionSummary?.rows?.length ?? 0) > 0 ||
                    (focusedSeries.revisions?.length ?? 0) > 0) && (() => {
                    const summary = focusedSeries.revisionSummary;
                    const hasImpact = (summary?.rows?.length ?? 0) > 0;
                    const activeVintageTab = hasImpact ? vintageView : "history";
                    const latestRow = summary?.rows.find((r) => r.kind === "period");
                    const hasDivergence =
                      Boolean(summary?.hasHistoricalRevision) &&
                      latestRow != null &&
                      latestRow.levelPctDiff !== null &&
                      latestRow.growthDelta !== null &&
                      Math.abs(latestRow.levelPctDiff) >= 0.05 &&
                      Math.abs(latestRow.growthDelta) >= 0.05 &&
                      Math.sign(latestRow.levelPctDiff) !== Math.sign(latestRow.growthDelta);
                    const isRateSeries =
                      focusedSeries.units === "PCT" ||
                      focusedSeries.units === "BPS" ||
                      focusedSeries.transform === "LEVEL";
                    const growthDeltaUnit = isRateSeries
                      ? focusedSeries.units === "BPS"
                        ? "bps"
                        : "pp"
                      : "pp";
                    const titlePrefix =
                      focusedSeries.provider === "FRED"
                        ? "ALFRED Point-in-Time Vintage Revisions"
                        : "Point-in-Time Vintage & Benchmark Revisions";
                    const formatVintageTag = (vd: string) =>
                      vd.startsWith("1900-") ? "Baseline" : compactPeriod(vd);

                    return (
                      <Card className="space-y-2.5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="min-w-0 space-y-1">
                            <h3 className="break-words text-xs font-semibold tracking-wider text-cyan-300 uppercase">
                              {titlePrefix} ({focusedSeries.canonicalId})
                            </h3>
                            {summary && (
                              <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                                <span className="font-mono text-slate-400">
                                  {summary.priorVintageDate ?? "Prior Baseline"} →{" "}
                                  <span className="text-slate-200">{summary.latestVintageDate}</span>
                                </span>
                                {summary.hasHistoricalRevision ? (
                                  <span className="inline-flex items-center rounded bg-amber-500/15 px-1.5 py-0.5 font-medium text-amber-300 ring-1 ring-amber-500/30">
                                    Historical revision · {summary.historicalPeriodsRevised} prior{" "}
                                    {summary.historicalPeriodsRevised === 1 ? "period" : "periods"}
                                  </span>
                                ) : (
                                  <span className="inline-flex items-center rounded bg-slate-800 px-1.5 py-0.5 text-slate-400">
                                    Latest period only
                                  </span>
                                )}
                              </div>
                            )}
                          </div>

                          {hasImpact && (focusedSeries.revisions?.length ?? 0) > 0 && (
                            <Segmented
                              options={[
                                { value: "impact", shortLabel: "Impact", label: "Growth & Level" },
                                { value: "history", shortLabel: "Trail", label: "Period Trail" },
                              ]}
                              value={activeVintageTab}
                              onChange={setVintageView}
                              accent="slate"
                              ariaLabel="Vintage table view"
                              className="w-full sm:w-56"
                            />
                          )}
                        </div>

                        {hasDivergence && latestRow && (
                          <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
                            <span className="font-semibold">{latestRow.period} level moved </span>
                            <span className="font-mono font-semibold">
                              {latestRow.levelPctDiff! >= 0 ? "+" : ""}
                              {latestRow.levelPctDiff!.toFixed(2)}%
                            </span>
                            <span> while growth revised </span>
                            <span className="font-mono font-semibold">
                              {latestRow.growthDelta! >= 0 ? "+" : ""}
                              {latestRow.growthDelta!.toFixed(2)} {growthDeltaUnit}
                            </span>
                            <span>
                              {" "}
                              — driven by larger historical revisions in prior periods.
                            </span>
                          </div>
                        )}

                        <CardBleed className="border-t border-slate-800">
                          {activeVintageTab === "impact" && summary ? (
                            <div className="overflow-x-hidden">
                              <table className="w-full table-fixed text-left text-xs">
                                <thead className="border-b border-slate-700 bg-slate-900 text-[11px] text-slate-300">
                                  <tr>
                                    <th className="w-[23%] px-2.5 py-2 md:px-4">Period</th>
                                    <th className="w-[35%] px-1.5 py-2">Prior → Latest</th>
                                    <th className="w-[21%] px-1.5 py-2 text-right">
                                      {isRateSeries ? "Net Δ" : "Growth Δ"}
                                    </th>
                                    <th className="w-[21%] px-2.5 py-2 text-right md:px-4">
                                      {isRateSeries ? "Lvl Δ" : "Level % Δ"}
                                    </th>
                                  </tr>
                                </thead>
                                <tbody className="divide-y divide-slate-800/70 font-mono">
                                  {summary.rows.map((row) => {
                                    const gChanged =
                                      row.growthDelta !== null && Math.abs(row.growthDelta) >= 0.005;
                                    const gColor = !gChanged
                                      ? "text-slate-400"
                                      : row.growthDelta! > 0
                                        ? "text-emerald-400"
                                        : "text-rose-400";
                                    const lvlMetric = isRateSeries
                                      ? row.levelDiff
                                      : row.levelPctDiff;
                                    const lChanged =
                                      lvlMetric !== null && Math.abs(lvlMetric) >= 0.005;
                                    const lColor = !lChanged
                                      ? "text-slate-400"
                                      : lvlMetric! > 0
                                        ? "text-emerald-400"
                                        : "text-rose-400";
                                    const shortUnit =
                                      row.growthUnit === "% QoQ SAAR"
                                        ? "SAAR"
                                        : row.growthUnit === "% YoY"
                                          ? "YoY"
                                          : row.growthUnit;
                                    const pctSuffix =
                                      row.growthUnit.startsWith("%") ? "%" : "";

                                    return (
                                      <tr
                                        key={row.period}
                                        className={
                                          row.kind === "prior_year" ? "bg-slate-900/50" : undefined
                                        }
                                      >
                                        <td
                                          title={row.period}
                                          className="px-2.5 py-2 text-slate-200 md:px-4"
                                        >
                                          <div className="truncate font-semibold">
                                            <span className="sm:hidden">
                                              {row.kind === "prior_year"
                                                ? row.period
                                                : compactPeriod(row.period)}
                                            </span>
                                            <span className="hidden sm:inline">{row.period}</span>
                                          </div>
                                          <div className="truncate font-sans text-[10px] text-slate-400">
                                            {shortUnit}
                                          </div>
                                        </td>
                                        <td
                                          title={
                                            row.priorLevel !== null && row.latestLevel !== null
                                              ? `Level ${compactNumber(row.priorLevel)} -> ${compactNumber(row.latestLevel)}`
                                              : undefined
                                          }
                                          className="px-1.5 py-2 text-[11px]"
                                        >
                                          <div className="truncate text-slate-400">
                                            {row.priorGrowth !== null
                                              ? `${row.priorGrowth.toFixed(2)}${pctSuffix}`
                                              : "New"}
                                          </div>
                                          <div className="truncate font-semibold text-slate-100">
                                            {row.latestGrowth !== null
                                              ? `${row.latestGrowth.toFixed(2)}${pctSuffix}`
                                              : "—"}
                                          </div>
                                        </td>
                                        <td className={`px-1.5 py-2 text-right font-semibold ${gColor}`}>
                                          {row.growthDelta !== null
                                            ? `${row.growthDelta >= 0 ? "+" : ""}${row.growthDelta.toFixed(2)} ${growthDeltaUnit}`
                                            : "—"}
                                        </td>
                                        <td
                                          title={
                                            row.priorLevel !== null && row.latestLevel !== null
                                              ? `${compactNumber(row.priorLevel)} -> ${compactNumber(row.latestLevel)}`
                                              : undefined
                                          }
                                          className={`px-2.5 py-2 text-right font-semibold md:px-4 ${lColor}`}
                                        >
                                          {lvlMetric !== null
                                            ? isRateSeries
                                              ? `${lvlMetric >= 0 ? "+" : ""}${lvlMetric.toFixed(2)}`
                                              : `${lvlMetric >= 0 ? "+" : ""}${lvlMetric.toFixed(2)}%`
                                            : "—"}
                                        </td>
                                      </tr>
                                    );
                                  })}
                                </tbody>
                              </table>
                            </div>
                          ) : (
                            <div className="max-h-56 overflow-x-hidden overflow-y-auto">
                              <table className="w-full table-fixed text-left text-xs">
                                <thead className="sticky top-0 z-10 border-b border-slate-700 bg-slate-900 text-[11px] text-slate-300">
                                  <tr>
                                    <th className="w-[22%] px-2.5 py-2 md:px-4">Period</th>
                                    <th className="w-[54%] px-1.5 py-2">Initial → Latest Level</th>
                                    <th className="w-[24%] px-2.5 py-2 text-right md:px-4">
                                      {isRateSeries ? "Net Δ" : "Lvl % Δ"}
                                    </th>
                                  </tr>
                                </thead>
                                <tbody className="divide-y divide-slate-800/70 font-mono">
                                  {(focusedSeries.revisions ?? [])
                                    .slice(-12)
                                    .reverse()
                                    .map((rev) => {
                                      const first = rev.vintages[0];
                                      const last = rev.vintages[rev.vintages.length - 1];
                                      const diff = last.value - first.value;
                                      const pctDiff =
                                        !isRateSeries && Math.abs(first.value) > 1e-9
                                          ? ((last.value / first.value) - 1) * 100
                                          : null;
                                      return (
                                        <tr key={rev.period}>
                                          <td
                                            title={rev.period}
                                            className="px-2.5 py-1.5 text-slate-200 md:px-4"
                                          >
                                            <span className="sm:hidden">
                                              {compactPeriod(rev.period)}
                                            </span>
                                            <span className="hidden sm:inline">{rev.period}</span>
                                          </td>
                                          <td
                                            title={`Init ${first.value.toFixed(3)} (${first.vintageDate}) -> Curr ${last.value.toFixed(3)} (${last.vintageDate})`}
                                            className="px-1.5 py-1.5 text-[11px]"
                                          >
                                            <div className="truncate text-slate-400">
                                              {compactNumber(first.value)} ·{" "}
                                              {formatVintageTag(first.vintageDate)}
                                            </div>
                                            <div className="truncate text-slate-100">
                                              {compactNumber(last.value)} ·{" "}
                                              {formatVintageTag(last.vintageDate)}
                                            </div>
                                          </td>
                                          <td
                                            className={`px-2.5 py-1.5 text-right font-semibold md:px-4 ${
                                              diff >= 0 ? "text-emerald-400" : "text-rose-400"
                                            }`}
                                          >
                                            {pctDiff !== null
                                              ? `${pctDiff >= 0 ? "+" : ""}${pctDiff.toFixed(2)}%`
                                              : `${diff >= 0 ? "+" : ""}${diff.toFixed(2)}`}
                                          </td>
                                        </tr>
                                      );
                                    })}
                                </tbody>
                              </table>
                            </div>
                          )}
                        </CardBleed>
                      </Card>
                    );
                  })()}

                {focusedSeries &&
                  (focusedSeries.revisionSummary?.rows?.length ?? 0) === 0 &&
                  (focusedSeries.revisions?.length ?? 0) === 0 && (
                    <Card className="flex flex-wrap items-center justify-between gap-2 py-2.5">
                      <span className="text-xs font-semibold tracking-wider text-slate-400 uppercase">
                        Point-in-Time Vintage Revisions ({focusedSeries.canonicalId})
                      </span>
                      <span className="text-[11px] text-slate-400">
                        Tracking active — no revisions captured yet; prior vs. latest deltas will
                        appear automatically on the next upstream revision.
                      </span>
                    </Card>
                  )}
              </div>
            </div>
          </section>
        )}

        {/* 3. BY THEME (Unified MultiEconomyPicker + Segmented Controls) */}
        {tab === "theme" && (
          <section className="space-y-4">
            <Card className="space-y-3">
              <div className="grid min-w-0 grid-cols-2 gap-1 sm:grid-cols-4 lg:flex lg:flex-wrap lg:items-center lg:gap-1.5">
                {catalog?.themes.map((th) => (
                  <button
                    key={th.code}
                    type="button"
                    onClick={() => setActiveThemeCat(th.code)}
                    className={`min-h-8 min-w-0 truncate rounded-md px-2.5 py-1 text-xs font-medium transition ${
                      activeThemeCat === th.code
                        ? "bg-cyan-500/20 text-cyan-100 ring-1 ring-cyan-500/45"
                        : "bg-slate-950 text-slate-300 hover:bg-slate-800"
                    }`}
                  >
                    {shortThemeLabel(th.code, th.label)}
                  </button>
                ))}
              </div>

              <CardSection className="grid min-w-0 grid-cols-1 gap-2 sm:flex sm:flex-wrap sm:items-center sm:justify-between">
                <Segmented
                  options={[
                    {
                      value: "default",
                      shortLabel: "Default",
                      label: "Canonical (SAAR / YoY)",
                    },
                    { value: "yoy", shortLabel: "YoY", label: "YoY" },
                    { value: "level", shortLabel: "Level", label: "Raw Level" },
                  ]}
                  value={
                    transformMode === "level"
                      ? "level"
                      : transformMode === "yoy"
                        ? "yoy"
                        : "default"
                  }
                  onChange={(v) => setTransformMode(v)}
                  ariaLabel="Theme display mode"
                  className="w-full sm:w-80"
                />

                <Segmented
                  options={RANGE_OPTIONS}
                  value={rangeWindow}
                  onChange={setRangeWindow}
                  accent="slate"
                  ariaLabel="Date range"
                  className="w-full sm:w-56"
                />
              </CardSection>

              <CardSection className="space-y-1.5">
                <div className="text-[11px] font-semibold text-slate-400">Indicator:</div>
                <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                  {themeOverlay.codes.map((code) => {
                    const meta = catalog?.indicators.find((i) => i.code === code);
                    return (
                      <button
                        key={code}
                        type="button"
                        onClick={() => setThemeIndicator(code)}
                        className={`min-h-7 rounded-md px-2.5 py-1 text-xs font-medium transition ${
                          themeIndicator === code
                            ? "bg-indigo-500/25 text-indigo-100 ring-1 ring-indigo-400/50"
                            : "bg-slate-950 text-slate-300 hover:bg-slate-800 hover:text-white"
                        }`}
                      >
                        {meta?.shortName ?? code}
                      </button>
                    );
                  })}
                </div>
              </CardSection>

              <CardSection>
                <MultiEconomyPicker
                  countries={activeCountries}
                  selectedIsos={comparedIsos}
                  onChange={setComparedIsos}
                  baskets={THEME_BASKETS}
                />
              </CardSection>
            </Card>

            <Card>
              <TimeSeriesChart
                title={`${catalog?.indicators.find((i) => i.code === themeIndicator)?.name ?? themeIndicator} — Cross-Country Comparison`}
                subtitle={`${themeShard?.categoryLabel ?? ""} · ${themeOverlay.lines.length} economies overlaid`}
                unitLabel={themeOverlay.unit}
                lines={themeOverlay.lines}
                height={420}
              />
            </Card>
          </section>
        )}

        {/* 4. SOVEREIGN YIELD CURVE STUDIO (Table #3 — 4-Lens Matrix + Daily Term Premium Studio) */}
        {tab === "yield_curves" && (
          <section className="space-y-4">
            <Card className="space-y-3">
              <div className="grid min-w-0 grid-cols-1 gap-2 lg:flex lg:flex-wrap lg:items-center lg:justify-between">
                <Segmented
                  options={[
                    {
                      value: "cross_country",
                      shortLabel: "Curves",
                      label: "Zero-Coupon Curves",
                    },
                    {
                      value: "term_premium",
                      shortLabel: "Term Prem.",
                      label: "10Y Term Premium (Daily)",
                    },
                    {
                      value: "replay",
                      shortLabel: "Replay",
                      label: "Curve Replay & Forward",
                    },
                  ]}
                  value={ycMode}
                  onChange={setYcMode}
                  ariaLabel="Yield curve view mode"
                  className="w-full lg:w-auto"
                />

                <Segmented
                  options={[
                    {
                      value: "NOMINAL_ZERO",
                      shortLabel: `Nominal (${yieldCurves.filter((c) => c.curveType === "NOMINAL_ZERO").length})`,
                      label: `Nominal Zero-Coupon (${yieldCurves.filter((c) => c.curveType === "NOMINAL_ZERO").length})`,
                    },
                    {
                      value: "REAL_ZERO",
                      shortLabel: `Real TIPS (${yieldCurves.filter((c) => c.curveType === "REAL_ZERO").length})`,
                      label: `Real / TIPS Zero-Coupon (${yieldCurves.filter((c) => c.curveType === "REAL_ZERO").length})`,
                    },
                  ]}
                  value={ycType}
                  onChange={setYcType}
                  accent="indigo"
                  ariaLabel="Yield curve coupon basis"
                  className="w-full lg:w-auto"
                />
              </div>

              {/* Always-visible 10Y Term Premium Executive Strip across supported nominal curves */}
              {ycTpSummaryStats && (
                <CardSection>
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                    <div className="min-w-0">
                      <div className="truncate text-[11px] font-medium text-slate-400">
                        Daily TP Coverage
                      </div>
                      <div className="mt-0.5 font-mono text-sm font-bold text-white sm:text-base">
                        {ycTpSummaryStats.totalCount} Curves
                      </div>
                      <div className="truncate font-mono text-[11px] text-slate-400">
                        {ycTpSummaryStats.acmCount} ACM · {ycTpSummaryStats.ezCount} EZ-Joint ·{" "}
                        {ycTpSummaryStats.nsCount} NS
                      </div>
                    </div>

                    <div className="min-w-0">
                      <div className="truncate text-[11px] font-medium text-slate-400">
                        US TP / EZ Common EH
                      </div>
                      <div className="mt-0.5 font-mono text-sm font-bold text-cyan-200 sm:text-base">
                        {(ycTpSummaryStats.usEntry.termPremium?.termPremium10yBps ?? 0) >= 0
                          ? "+"
                          : ""}
                        {ycTpSummaryStats.usEntry.termPremium?.termPremium10yBps.toFixed(0)}bp{" "}
                        {ycTpSummaryStats.ezEntry?.termPremium && (
                          <span className="text-xs font-semibold text-amber-200">
                            · {ycTpSummaryStats.ezEntry.termPremium.expectedRate10yPct.toFixed(2)}%
                          </span>
                        )}
                      </div>
                      <div className="truncate font-mono text-[11px] text-slate-400">
                        US EH {ycTpSummaryStats.usEntry.termPremium?.expectedRate10yPct.toFixed(2)}%
                        {ycTpSummaryStats.ezEntry?.termPremium
                          ? ` · Bund +${ycTpSummaryStats.ezEntry.termPremium.coreTermPremium10yBps?.toFixed(0) ?? "0"}bp`
                          : ""}
                      </div>
                    </div>

                    <div className="min-w-0">
                      <div className="truncate text-[11px] font-medium text-slate-400">
                        Highest 10Y TP
                      </div>
                      <div className="mt-0.5 font-mono text-sm font-bold text-amber-300 sm:text-base">
                        {ycTpSummaryStats.highest.countryIso}{" "}
                        {(ycTpSummaryStats.highest.termPremium?.termPremium10yBps ?? 0) >= 0
                          ? "+"
                          : ""}
                        {ycTpSummaryStats.highest.termPremium?.termPremium10yBps.toFixed(0)}bp
                      </div>
                      <div className="truncate font-mono text-[11px] text-slate-400">
                        10Y {ycTpSummaryStats.highest.termPremium?.y10ObservedPct.toFixed(2)}% (
                        {ycTpSummaryStats.highest.termPremium?.modelId === "ACM_5F"
                          ? "ACM-5F"
                          : ycTpSummaryStats.highest.termPremium?.modelId === "EZ_JOINT_5F"
                            ? "EZ-5F"
                            : "NS-3F"}
                        )
                      </div>
                    </div>

                    <div className="min-w-0">
                      <div className="truncate text-[11px] font-medium text-slate-400">
                        Lowest 10Y TP
                      </div>
                      <div className="mt-0.5 font-mono text-sm font-bold text-emerald-300 sm:text-base">
                        {ycTpSummaryStats.lowest.countryIso}{" "}
                        {(ycTpSummaryStats.lowest.termPremium?.termPremium10yBps ?? 0) >= 0
                          ? "+"
                          : ""}
                        {ycTpSummaryStats.lowest.termPremium?.termPremium10yBps.toFixed(0)}bp
                      </div>
                      <div className="truncate font-mono text-[11px] text-slate-400">
                        10Y {ycTpSummaryStats.lowest.termPremium?.y10ObservedPct.toFixed(2)}% (
                        {ycTpSummaryStats.lowest.termPremium?.modelId === "ACM_5F"
                          ? "ACM-5F"
                          : ycTpSummaryStats.lowest.termPremium?.modelId === "EZ_JOINT_5F"
                            ? "EZ-5F"
                            : "NS-3F"}
                        )
                      </div>
                    </div>
                  </div>
                </CardSection>
              )}
            </Card>

            <div
              ref={ycDetailRef}
              className="min-w-0 scroll-mt-[calc(var(--header-h)+12px)] space-y-4"
            >
              {ycMode === "cross_country" ? (
                <Card className="space-y-3">
                  <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                    <span className="text-[11px] font-semibold text-slate-400">Curves:</span>
                    {filteredCurves.map((c) => {
                      const on = ycSelectedIsos.includes(c.countryIso);
                      const tp = c.termPremium;
                      return (
                        <button
                          key={`${c.countryIso}-${c.curveType}`}
                          type="button"
                          onClick={() =>
                            setYcSelectedIsos((prev) =>
                              prev.includes(c.countryIso)
                                ? prev.filter((x) => x !== c.countryIso)
                                : [...prev, c.countryIso],
                            )
                          }
                          className={`min-h-7 rounded-md px-2 py-1 font-mono text-xs transition ${
                            on
                              ? "bg-cyan-500/25 text-cyan-100 ring-1 ring-cyan-500/50"
                              : "bg-slate-950 text-slate-400 hover:text-slate-200"
                          }`}
                        >
                          {c.countryIso}
                          <span className="hidden font-sans sm:inline"> · {c.countryName}</span>
                          {tp?.supported && (
                            <span className="ml-1 hidden text-[11px] text-emerald-300 md:inline">
                              ({tp.termPremium10yBps >= 0 ? "+" : ""}
                              {tp.termPremium10yBps.toFixed(0)}bp)
                            </span>
                          )}
                        </button>
                      );
                    })}
                  </div>
                  <CardSection>
                    <YieldCurveChart
                      title={
                        ycType === "NOMINAL_ZERO"
                          ? "G10 Sovereign Zero-Coupon Yield Curves (0–30Y)"
                          : "Official Real / TIPS Zero-Coupon Yield Curves"
                      }
                      subtitle="Official Central Bank Zero-Coupon curves (FRB GSW, ECB YC, Bundesbank, BoE GLC, BoC, RBA, SNB) + EconWatch NSS fits"
                      lines={ycCrossLines}
                      height={410}
                    />
                  </CardSection>
                </Card>
              ) : ycMode === "term_premium" ? (
                <Card className="space-y-3">
                  <div className="grid min-w-0 grid-cols-1 gap-2 sm:flex sm:flex-wrap sm:items-center sm:justify-between">
                    <Segmented
                      options={[
                        {
                          value: "compare",
                          shortLabel: "Multi-Country TP",
                          label: "Cross-Country Daily 10Y TP",
                        },
                        {
                          value: "decompose",
                          shortLabel: "10Y Decomp.",
                          label: "10Y Yield = Expected Rate + TP",
                        },
                      ]}
                      value={ycTpView}
                      onChange={setYcTpView}
                      ariaLabel="Term premium chart mode"
                      className="w-full sm:w-auto"
                    />

                    <Segmented
                      options={YC_RANGE_OPTIONS}
                      value={ycRange}
                      onChange={setYcRange}
                      ariaLabel="Daily history window"
                      className="w-full sm:w-auto"
                    />
                  </div>

                  {ycType === "REAL_ZERO" ? (
                    <CardSection className="text-xs text-slate-300">
                      10-year term premium decomposition requires an observed short-rate anchor
                      (&le;1Y) and is supported on all{" "}
                      <button
                        type="button"
                        onClick={() => setYcType("NOMINAL_ZERO")}
                        className="font-semibold text-cyan-300 underline hover:text-cyan-200"
                      >
                        12 Nominal Zero-Coupon &amp; Sovereign curves
                      </button>{" "}
                      (FRB TIPS and BoE Real Gilt curves begin at 2Y–3Y due to indexation-lag
                      seasonality).
                    </CardSection>
                  ) : ycTpView === "compare" ? (
                    <>
                      <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                        <span className="text-[11px] font-semibold text-slate-400">Economies:</span>
                        {filteredCurves
                          .filter((c) => c.termPremium?.supported)
                          .map((c) => {
                            const on = ycSelectedIsos.includes(c.countryIso);
                            const mid = c.termPremium?.modelId;
                            const pillCls =
                              mid === "ACM_5F"
                                ? "text-emerald-300"
                                : mid === "EZ_JOINT_5F"
                                  ? "text-amber-300"
                                  : "text-indigo-300";
                            const pillTxt =
                              mid === "ACM_5F" ? "ACM5" : mid === "EZ_JOINT_5F" ? "EZ5" : "NS3";
                            return (
                              <button
                                key={c.countryIso}
                                type="button"
                                onClick={() =>
                                  setYcSelectedIsos((prev) =>
                                    prev.includes(c.countryIso)
                                      ? prev.filter((x) => x !== c.countryIso)
                                      : [...prev, c.countryIso],
                                  )
                                }
                                className={`min-h-7 rounded-md px-2 py-1 font-mono text-xs transition ${
                                  on
                                    ? "bg-cyan-500/25 text-cyan-100 ring-1 ring-cyan-500/50"
                                    : "bg-slate-950 text-slate-400 hover:text-slate-200"
                                }`}
                              >
                                {c.countryIso}{" "}
                                <span className={`text-[10px] ${pillCls}`}>{pillTxt}</span>
                              </button>
                            );
                          })}
                      </div>

                      <CardSection>
                        <TimeSeriesChart
                          title="Daily 10-Year Sovereign Term & Risk Premium Comparison (bps)"
                          subtitle="5F ACM (USA, GBR) · Joint €STR+Bund 5F (Eurozone, r*=2%) · 3F Affine Nelson–Siegel elsewhere"
                          unitLabel="bps"
                          lines={ycCrossTpLines}
                          height={400}
                        />
                      </CardSection>
                    </>
                  ) : (
                    <>
                      <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                        <span className="text-[11px] font-semibold text-slate-400">Economy:</span>
                        {filteredCurves
                          .filter((c) => c.termPremium?.supported)
                          .map((c) => {
                            const active = ycReplayEntry?.countryIso === c.countryIso;
                            const mid = c.termPremium?.modelId;
                            const pillCls =
                              mid === "ACM_5F"
                                ? "text-emerald-300"
                                : mid === "EZ_JOINT_5F"
                                  ? "text-amber-300"
                                  : "text-indigo-300";
                            const pillTxt =
                              mid === "ACM_5F" ? "ACM5" : mid === "EZ_JOINT_5F" ? "EZ5" : "NS3";
                            return (
                              <button
                                key={c.countryIso}
                                type="button"
                                onClick={() => setYcReplayIso(c.countryIso)}
                                className={`min-h-7 rounded-md px-2 py-1 font-mono text-xs transition ${
                                  active
                                    ? "bg-cyan-500/25 text-cyan-100 ring-1 ring-cyan-500/50"
                                    : "bg-slate-950 text-slate-400 hover:text-slate-200"
                                }`}
                              >
                                {c.countryIso}
                                <span className="hidden font-sans sm:inline">
                                  {" "}
                                  · {c.countryName}
                                </span>{" "}
                                <span className={`text-[10px] ${pillCls}`}>{pillTxt}</span>
                              </button>
                            );
                          })}
                      </div>

                      {ycReplayEntry?.termPremium && (
                        <CardSection>
                          <div className="mb-3 grid grid-cols-2 gap-3 border-b border-slate-800/80 pb-3 sm:grid-cols-4">
                            <div className="min-w-0">
                              <div className="truncate text-[11px] text-slate-400">
                                10Y Zero Yield
                              </div>
                              <div className="font-mono text-sm font-bold text-cyan-200">
                                {ycReplayEntry.termPremium.y10ObservedPct.toFixed(2)}%
                              </div>
                            </div>
                            <div className="min-w-0">
                              <div className="truncate text-[11px] text-slate-400">
                                {ycReplayEntry.termPremium.modelId === "EZ_JOINT_5F"
                                  ? "Common EZ 10Y EH"
                                  : "10Y Expected Rate"}
                              </div>
                              <div className="font-mono text-sm font-bold text-amber-300">
                                {ycReplayEntry.termPremium.expectedRate10yPct.toFixed(2)}%
                              </div>
                              {ycReplayEntry.termPremium.rStarPct != null && (
                                <div className="truncate font-mono text-[11px] text-slate-400">
                                  €STR r* = {ycReplayEntry.termPremium.rStarPct.toFixed(2)}%
                                </div>
                              )}
                            </div>
                            <div className="min-w-0">
                              <div className="truncate text-[11px] text-slate-400">
                                {ycReplayEntry.termPremium.modelId === "EZ_JOINT_5F" &&
                                ycReplayEntry.countryIso !== "DEU"
                                  ? "Total 10Y Risk Prem."
                                  : "10Y Term Premium"}
                              </div>
                              <div className="font-mono text-sm font-bold text-emerald-300">
                                {ycReplayEntry.termPremium.termPremium10yBps >= 0 ? "+" : ""}
                                {ycReplayEntry.termPremium.termPremium10yBps.toFixed(1)}bp
                              </div>
                              {ycReplayEntry.termPremium.coreTermPremium10yBps != null &&
                                ycReplayEntry.termPremium.sovereignSpread10yBps != null && (
                                  <div className="truncate font-mono text-[11px] text-slate-300">
                                    Core{" "}
                                    {ycReplayEntry.termPremium.coreTermPremium10yBps >= 0
                                      ? "+"
                                      : ""}
                                    {ycReplayEntry.termPremium.coreTermPremium10yBps.toFixed(0)}bp ·
                                    Sprd{" "}
                                    {ycReplayEntry.termPremium.sovereignSpread10yBps >= 0
                                      ? "+"
                                      : ""}
                                    {ycReplayEntry.termPremium.sovereignSpread10yBps.toFixed(0)}bp
                                  </div>
                                )}
                            </div>
                            <div className="min-w-0">
                              <div className="truncate text-[11px] text-slate-400">
                                Model &amp; Daily Sample
                              </div>
                              <div className="truncate font-mono text-xs font-semibold text-slate-100">
                                {ycReplayEntry.termPremium.modelLabel}
                              </div>
                              <div className="truncate font-mono text-[11px] text-slate-400">
                                {ycReplayEntry.termPremium.sampleStartDate.slice(0, 4)}–
                                {ycReplayEntry.termPremium.asOfDate.slice(0, 4)} (
                                {ycReplayEntry.termPremium.sampleObsDays.toLocaleString()}d · RMSE{" "}
                                {ycReplayEntry.termPremium.fitRmseBps.toFixed(1)}bp)
                              </div>
                            </div>
                          </div>

                          <TimeSeriesChart
                            title={`${ycReplayEntry.countryName} — Daily 10Y Yield Decomposition (%)`}
                            subtitle={
                              ycReplayEntry.termPremium.modelId === "EZ_JOINT_5F" &&
                              ycReplayEntry.countryIso !== "DEU"
                                ? `${ycReplayEntry.termPremium.modelLabel} · 10Y Zero = Common EZ Expected Rate + Core Bund TP + Sovereign Spread`
                                : `${ycReplayEntry.termPremium.modelLabel} · As of ${ycReplayEntry.termPremium.asOfDate} · 10Y Zero = Expected 10Y Short-Rate Path + 10Y Term Premium`
                            }
                            unitLabel="%"
                            lines={ycDecompLines}
                            height={390}
                          />
                        </CardSection>
                      )}
                    </>
                  )}
                </Card>
              ) : (
                <div className="space-y-4">
                  <Card className="flex min-w-0 flex-wrap items-center justify-between gap-2">
                    <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                      {filteredCurves.map((c) => (
                        <button
                          key={c.countryIso}
                          type="button"
                          onClick={() => setYcReplayIso(c.countryIso)}
                          className={`min-h-7 rounded-md px-2 py-1 font-mono text-xs transition ${
                            ycReplayEntry?.countryIso === c.countryIso
                              ? "bg-cyan-500/25 text-cyan-100 ring-1 ring-cyan-500/50"
                              : "bg-slate-950 text-slate-400 hover:text-slate-200"
                          }`}
                        >
                          {c.countryIso}
                          <span className="hidden font-sans sm:inline"> · {c.countryName}</span>
                        </button>
                      ))}
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      <Segmented
                        options={YC_RANGE_OPTIONS}
                        value={ycRange}
                        onChange={setYcRange}
                        ariaLabel="Daily history window"
                      />
                      <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-200">
                        <input
                          type="checkbox"
                          checked={ycShowForward}
                          onChange={(e) => setYcShowForward(e.target.checked)}
                          className="rounded border-slate-700 bg-slate-950"
                        />
                        Show Forward Curve
                      </label>
                    </div>
                  </Card>

                  {ycReplayEntry && (
                    <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
                      <Card className="xl:col-span-7">
                        <YieldCurveChart
                          title={`${ycReplayEntry.countryName} — Historical Curve Replay`}
                          subtitle={`Provider: ${ycReplayEntry.provider}${
                            ycReplayEntry.termPremium?.supported
                              ? ` · 10Y TP: ${
                                  ycReplayEntry.termPremium.termPremium10yBps >= 0 ? "+" : ""
                                }${ycReplayEntry.termPremium.termPremium10yBps.toFixed(0)}bp (${
                                  ycReplayEntry.termPremium.modelLabel
                                })`
                              : ""
                          } · Latest: ${ycReplayEntry.latestDate}`}
                          lines={ycReplayLines}
                          height={380}
                        />
                      </Card>
                      <Card className="space-y-2.5 xl:col-span-5">
                        {ycReplayEntry.termPremium?.supported && (
                          <Segmented
                            options={[
                              {
                                value: "tp10",
                                shortLabel: "10Y Term Prem.",
                                label: "10Y Term Premium (Daily)",
                              },
                              {
                                value: "slope2s10s",
                                shortLabel: "2s10s Slope",
                                label: "2s10s Slope (Daily)",
                              },
                            ]}
                            value={ycCompanionMetric}
                            onChange={setYcCompanionMetric}
                            ariaLabel="Companion daily history series"
                            className="w-full"
                          />
                        )}
                        {ycReplayEntry.termPremium?.supported && ycCompanionMetric === "tp10" ? (
                          <TimeSeriesChart
                            title={`${ycReplayEntry.countryIso} Daily 10Y Term Premium`}
                            subtitle={`${ycReplayEntry.termPremium.modelLabel} · Expected 10Y Short Rate: ${ycReplayEntry.termPremium.expectedRate10yPct.toFixed(2)}%`}
                            unitLabel="bps"
                            lines={ycHistorySingleTpLines}
                            height={340}
                          />
                        ) : (
                          <TimeSeriesChart
                            title={`${ycReplayEntry.countryIso} Daily 2s10s Curve Slope`}
                            subtitle="10Y minus 2Y Sovereign Yield Spread (basis points)"
                            unitLabel="bps"
                            lines={ycHistorySlopeLines}
                            height={ycReplayEntry.termPremium?.supported ? 340 : 380}
                          />
                        )}
                      </Card>
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Table #3: Zero-Scroll Sovereign Curve Metrics, 10Y Term Premium & Svensson Matrix */}
            <Card className="space-y-2.5">
              <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
                <LensSwitcherBar
                  lenses={YIELD_LENSES}
                  activeLens={ycLens}
                  onChange={setYcLens}
                  allLens={{ id: "all", label: "All (14)", minScreen: "xl" }}
                />
                <span className="text-[11px] text-slate-400">
                  Tap any row for full 10Y Term Premium &amp; NSS scorecard
                </span>
              </div>

              <CardBleed className="border-t border-slate-800">
                <table className="w-full table-fixed text-left text-xs">
                  <thead className="border-b border-slate-700 bg-slate-900 text-[11px] text-slate-300">
                    {ycLens === "tenors" && (
                      <tr>
                        <th className="w-[25%] px-3 py-2.5">Economy</th>
                        <th className="w-[17%] px-1.5 py-2.5 text-right">2Y</th>
                        <th className="w-[17%] px-1.5 py-2.5 text-right">5Y</th>
                        <th className="w-[22%] px-1.5 py-2.5 text-right">10Y / TP</th>
                        <th className="w-[19%] px-2.5 py-2.5 text-right">30Y</th>
                      </tr>
                    )}
                    {ycLens === "term_premium" && (
                      <tr>
                        <th className="w-[26%] px-3 py-2.5">Economy</th>
                        <th className="w-[24%] px-1.5 py-2.5 text-right">10Y / Exp.</th>
                        <th className="w-[26%] px-1.5 py-2.5 text-right">10Y TP / Split</th>
                        <th className="w-[24%] px-2.5 py-2.5 text-right">Model / 5Y Z</th>
                      </tr>
                    )}
                    {ycLens === "spreads" && (
                      <tr>
                        <th className="w-[24%] px-3 py-2.5">Economy</th>
                        <th className="w-[19%] px-1.5 py-2.5 text-right">2s10s</th>
                        <th className="w-[19%] px-1.5 py-2.5 text-right">5s30s</th>
                        <th className="w-[19%] px-1.5 py-2.5 text-right">2s5s10s</th>
                        <th className="w-[19%] px-2.5 py-2.5 text-right">3M C+R</th>
                      </tr>
                    )}
                    {ycLens === "nss" && (
                      <tr>
                        <th className="w-[24%] px-3 py-2.5">Economy</th>
                        <th className="w-[40%] px-2 py-2.5">Source &amp; TP Model</th>
                        <th className="w-[36%] px-3 py-2.5 text-right">β0 / β1 (RMSE)</th>
                      </tr>
                    )}
                    {ycLens === "all" && (
                      <tr>
                        <th className="w-[10%] px-3 py-2.5">Economy</th>
                        <th className="w-[14%] px-1.5 py-2.5">Source / TP</th>
                        <th className="w-[7%] px-1 py-2.5">As-Of</th>
                        <th className="w-[5.5%] px-1 py-2.5 text-right">2Y</th>
                        <th className="w-[5.5%] px-1 py-2.5 text-right">5Y</th>
                        <th className="w-[5.5%] px-1 py-2.5 text-right">10Y</th>
                        <th className="w-[5.5%] px-1 py-2.5 text-right">30Y</th>
                        <th className="w-[6.5%] px-1 py-2.5 text-right text-amber-200">10Y EH</th>
                        <th className="w-[7.5%] px-1 py-2.5 text-right text-emerald-300">10Y TP</th>
                        <th className="w-[6%] px-1 py-2.5 text-right">2s10s</th>
                        <th className="w-[6%] px-1 py-2.5 text-right">5s30s</th>
                        <th className="w-[6%] px-1 py-2.5 text-right">2s5s10s</th>
                        <th className="w-[6.5%] px-1 py-2.5 text-right">3M C+R</th>
                        <th className="w-[8.5%] px-2.5 py-2.5 text-right">β0 / β1</th>
                      </tr>
                    )}
                  </thead>
                  <tbody className="divide-y divide-slate-800/70 font-mono">
                    {filteredCurves.map((c) => {
                      const rowKey = `${c.countryIso}-${c.curveType}`;
                      const isExpanded = expandedYcKey === rowKey;
                      const isReplayActive =
                        (ycMode === "replay" ||
                          (ycMode === "term_premium" && ycTpView === "decompose")) &&
                        ycReplayEntry?.countryIso === c.countryIso;
                      const m = c.latestMetrics;
                      const tp = c.termPremium;
                      const isOfficialSvensson = m?.paramSource === "OFFICIAL_CENTRAL_BANK";
                      const isOfficialZero =
                        c.snapshots[0]?.sourceMethod === "OFFICIAL_ZERO_COUPON";
                      const methodShort = isOfficialSvensson
                        ? "CB SVENSSON"
                        : isOfficialZero
                          ? "CB ZERO"
                          : "NSS FIT";
                      const tpBadge = tp?.supported
                        ? tp.modelId === "ACM_5F"
                          ? "ACM-5F"
                          : tp.modelId === "EZ_JOINT_5F"
                            ? "EZ-5F"
                            : "NS-3F"
                        : null;
                      const hasEzSplit =
                        tp?.supported &&
                        tp.modelId === "EZ_JOINT_5F" &&
                        tp.coreTermPremium10yBps != null &&
                        tp.sovereignSpread10yBps != null &&
                        c.countryIso !== "DEU";

                      const fmtBp = (val: number | null | undefined, digits = 0, signed = true) =>
                        val !== null && val !== undefined
                          ? `${signed && val > 0 ? "+" : ""}${val.toFixed(digits)}bp`
                          : "—";

                      return (
                        <Fragment key={rowKey}>
                          <tr
                            tabIndex={0}
                            onClick={() =>
                              setExpandedYcKey((prev) => (prev === rowKey ? null : rowKey))
                            }
                            onKeyDown={(e) => {
                              if (e.key === "Enter" || e.key === " ") {
                                e.preventDefault();
                                setExpandedYcKey((prev) => (prev === rowKey ? null : rowKey));
                              }
                            }}
                            className={`cursor-pointer transition hover:bg-slate-800/60 focus:bg-slate-800/60 focus:outline-none ${
                              isExpanded || isReplayActive
                                ? "bg-cyan-500/10 ring-1 ring-inset ring-cyan-500/40"
                                : ""
                            }`}
                          >
                            <td className="truncate px-3 py-2 font-sans">
                              <div className="truncate">
                                <span className="font-mono font-bold text-cyan-300">
                                  {c.countryIso}
                                </span>
                                <span className="hidden text-slate-200 sm:inline">
                                  {" "}
                                  {c.countryName}
                                </span>
                              </div>
                              {ycLens !== "all" && (
                                <div className="truncate font-mono text-[11px] text-slate-400">
                                  {compactPeriod(c.latestDate)}
                                </div>
                              )}
                            </td>

                            {ycLens === "tenors" && (
                              <>
                                <td className="px-1.5 py-2 text-right">{formatVal(m?.y02)}</td>
                                <td className="px-1.5 py-2 text-right">{formatVal(m?.y05)}</td>
                                <td className="px-1.5 py-2 text-right">
                                  <div className="font-semibold text-white">
                                    {formatVal(m?.y10)}
                                  </div>
                                  {tp?.supported && (
                                    <div
                                      className={`text-[11px] ${
                                        tp.termPremium10yBps >= 0
                                          ? "text-emerald-300"
                                          : "text-amber-300"
                                      }`}
                                    >
                                      {fmtBp(tp.termPremium10yBps, 0)}
                                    </div>
                                  )}
                                </td>
                                <td className="px-2.5 py-2 text-right">{formatVal(m?.y30)}</td>
                              </>
                            )}

                            {ycLens === "term_premium" && (
                              <>
                                <td className="px-1.5 py-2 text-right">
                                  <div className="font-semibold text-white">
                                    {formatVal(tp?.y10ObservedPct ?? m?.y10)}%
                                  </div>
                                  <div className="text-[11px] text-amber-200/90">
                                    {tp?.supported
                                      ? `EH ${tp.expectedRate10yPct.toFixed(2)}%`
                                      : "—"}
                                  </div>
                                </td>
                                <td className="px-1.5 py-2 text-right">
                                  {tp?.supported ? (
                                    <>
                                      <div
                                        className={`font-semibold ${
                                          tp.termPremium10yBps >= 0
                                            ? "text-emerald-300"
                                            : "text-amber-300"
                                        }`}
                                      >
                                        {fmtBp(tp.termPremium10yBps, 0)}
                                      </div>
                                      {hasEzSplit ? (
                                        <div className="text-[11px] text-slate-300">
                                          <span className="sm:hidden">
                                            {tp.coreTermPremium10yBps?.toFixed(0)}/
                                            {(tp.sovereignSpread10yBps ?? 0) >= 0 ? "+" : ""}
                                            {tp.sovereignSpread10yBps?.toFixed(0)}
                                          </span>
                                          <span className="hidden sm:inline">
                                            C {fmtBp(tp.coreTermPremium10yBps, 0)} · S{" "}
                                            {fmtBp(tp.sovereignSpread10yBps, 0)}
                                          </span>
                                        </div>
                                      ) : (
                                        <div className="text-[11px] text-slate-400">
                                          1M {fmtBp(tp.change1mBps, 0)}
                                        </div>
                                      )}
                                    </>
                                  ) : (
                                    <span className="text-slate-500">—</span>
                                  )}
                                </td>
                                <td className="px-2.5 py-2 text-right">
                                  {tp?.supported ? (
                                    <>
                                      <div>
                                        <span
                                          className={`inline-block rounded border px-1.5 py-0.5 text-[10px] font-semibold ${
                                            tp.modelId === "ACM_5F"
                                              ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-200"
                                              : tp.modelId === "EZ_JOINT_5F"
                                                ? "border-amber-500/40 bg-amber-500/15 text-amber-200"
                                                : "border-indigo-500/40 bg-indigo-500/15 text-indigo-200"
                                          }`}
                                        >
                                          {tpBadge}
                                        </span>
                                      </div>
                                      <div className="mt-0.5 text-[11px] text-slate-400">
                                        {tp.zscore5y !== null
                                          ? `${tp.zscore5y >= 0 ? "+" : ""}${tp.zscore5y.toFixed(2)}σ`
                                          : "—"}
                                      </div>
                                    </>
                                  ) : (
                                    <span className="text-[11px] text-slate-500">N/A</span>
                                  )}
                                </td>
                              </>
                            )}

                            {ycLens === "spreads" && (
                              <>
                                <td
                                  className={`px-1.5 py-2 text-right ${
                                    (m?.slope2s10sBps ?? 0) < 0
                                      ? "text-rose-400"
                                      : "text-emerald-400"
                                  }`}
                                >
                                  {fmtBp(m?.slope2s10sBps)}
                                </td>
                                <td className="px-1.5 py-2 text-right text-slate-200">
                                  {fmtBp(m?.slope5s30sBps)}
                                </td>
                                <td className="px-1.5 py-2 text-right text-slate-300">
                                  {fmtBp(m?.fly2s5s10sBps, 0, false)}
                                </td>
                                <td className="px-2.5 py-2 text-right text-cyan-300">
                                  {fmtBp(m?.carryRoll3m10yBps, 1)}
                                </td>
                              </>
                            )}

                            {ycLens === "nss" && (
                              <>
                                <td className="px-2 py-2 font-sans">
                                  <div className="truncate text-slate-100">{c.provider}</div>
                                  <div className="mt-0.5 flex flex-wrap items-center gap-1">
                                    <span
                                      className={`inline-block rounded border px-1.5 py-0.5 font-mono text-[10px] ${
                                        isOfficialSvensson
                                          ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-200"
                                          : isOfficialZero
                                            ? "border-cyan-500/40 bg-cyan-500/15 text-cyan-200"
                                            : "border-indigo-500/40 bg-indigo-500/15 text-indigo-200"
                                      }`}
                                    >
                                      {methodShort}
                                    </span>
                                    {tpBadge && (
                                      <span className="inline-block rounded border border-amber-500/40 bg-amber-500/15 px-1.5 py-0.5 font-mono text-[10px] text-amber-200">
                                        {tpBadge}
                                      </span>
                                    )}
                                  </div>
                                </td>
                                <td className="px-3 py-2 text-right text-[11px] text-slate-200">
                                  {m?.beta0 !== null && m?.beta0 !== undefined ? (
                                    <>
                                      <div>
                                        {m.beta0.toFixed(2)} / {m.beta1?.toFixed(2)}
                                      </div>
                                      <div className="text-slate-400">
                                        RMSE {m.fitRmseBps?.toFixed(1) ?? "0.0"}bp
                                      </div>
                                    </>
                                  ) : (
                                    "—"
                                  )}
                                </td>
                              </>
                            )}

                            {ycLens === "all" && (
                              <>
                                <td className="truncate px-1.5 py-2 font-sans">
                                  <div className="truncate text-slate-100">{c.provider}</div>
                                  <div className="mt-0.5 flex flex-wrap items-center gap-1">
                                    <span
                                      className={`rounded border px-1 py-0.5 font-mono text-[10px] ${
                                        isOfficialSvensson
                                          ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-200"
                                          : isOfficialZero
                                            ? "border-cyan-500/40 bg-cyan-500/15 text-cyan-200"
                                            : "border-indigo-500/40 bg-indigo-500/15 text-indigo-200"
                                      }`}
                                    >
                                      {methodShort}
                                    </span>
                                    {tpBadge && (
                                      <span className="rounded border border-amber-500/40 bg-amber-500/15 px-1 py-0.5 font-mono text-[10px] text-amber-200">
                                        {tpBadge}
                                      </span>
                                    )}
                                  </div>
                                </td>
                                <td className="truncate px-1 py-2 text-slate-400">
                                  {compactPeriod(c.latestDate)}
                                </td>
                                <td className="px-1 py-2 text-right">{formatVal(m?.y02)}</td>
                                <td className="px-1 py-2 text-right">{formatVal(m?.y05)}</td>
                                <td className="px-1 py-2 text-right font-semibold text-white">
                                  {formatVal(m?.y10)}
                                </td>
                                <td className="px-1 py-2 text-right">{formatVal(m?.y30)}</td>
                                <td className="px-1 py-2 text-right text-amber-200">
                                  {tp?.supported ? `${tp.expectedRate10yPct.toFixed(2)}` : "—"}
                                </td>
                                <td
                                  className={`px-1 py-2 text-right font-semibold ${
                                    tp?.supported
                                      ? tp.termPremium10yBps >= 0
                                        ? "text-emerald-300"
                                        : "text-amber-300"
                                      : "text-slate-500"
                                  }`}
                                >
                                  {tp?.supported ? fmtBp(tp.termPremium10yBps, 0) : "—"}
                                </td>
                                <td
                                  className={`px-1 py-2 text-right ${
                                    (m?.slope2s10sBps ?? 0) < 0
                                      ? "text-rose-400"
                                      : "text-emerald-400"
                                  }`}
                                >
                                  {fmtBp(m?.slope2s10sBps)}
                                </td>
                                <td className="px-1 py-2 text-right text-slate-300">
                                  {fmtBp(m?.slope5s30sBps)}
                                </td>
                                <td className="px-1 py-2 text-right text-slate-400">
                                  {fmtBp(m?.fly2s5s10sBps, 0, false)}
                                </td>
                                <td className="px-1 py-2 text-right text-cyan-300">
                                  {fmtBp(m?.carryRoll3m10yBps, 1)}
                                </td>
                                <td className="truncate px-2.5 py-2 text-right text-[11px] text-slate-300">
                                  {m?.beta0 !== null && m?.beta0 !== undefined
                                    ? `${m.beta0.toFixed(2)}/${m.beta1?.toFixed(2)}`
                                    : "—"}
                                </td>
                              </>
                            )}
                          </tr>

                          {isExpanded && (
                            <InlineDetailRow
                              colSpan={
                                ycLens === "all"
                                  ? 14
                                  : ycLens === "term_premium"
                                    ? 4
                                    : ycLens === "nss"
                                      ? 3
                                      : 5
                              }
                              title={`${c.countryIso} — ${c.countryName} (${c.provider})`}
                              subtitle={`As of ${c.latestDate} · ${methodShort}${
                                tp?.supported ? ` · ${tp.modelLabel}` : ""
                              }`}
                              actions={
                                <>
                                  {tp?.supported && (
                                    <button
                                      type="button"
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        setYcReplayIso(c.countryIso);
                                        setYcTpView("decompose");
                                        setYcMode("term_premium");
                                        revealYcDetail();
                                      }}
                                      className="inline-flex min-h-7 items-center gap-1 rounded-md border border-emerald-500/50 bg-emerald-500/20 px-2.5 py-1 text-xs font-semibold text-emerald-100 hover:bg-emerald-500/30"
                                    >
                                      10Y Decomposition <ArrowUpRight className="h-3.5 w-3.5" />
                                    </button>
                                  )}
                                  <button
                                    type="button"
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      setYcReplayIso(c.countryIso);
                                      setYcMode("replay");
                                      revealYcDetail();
                                    }}
                                    className="inline-flex min-h-7 items-center gap-1 rounded-md border border-cyan-500/50 bg-cyan-500/20 px-2.5 py-1 text-xs font-semibold text-cyan-100 hover:bg-cyan-500/30"
                                  >
                                    Historical Replay <ArrowUpRight className="h-3.5 w-3.5" />
                                  </button>
                                </>
                              }
                              metrics={[
                                {
                                  label:
                                    tp?.modelId === "EZ_JOINT_5F" && c.countryIso !== "DEU"
                                      ? "10Y Risk Prem. (Total)"
                                      : "10Y Term Premium",
                                  value: tp?.supported
                                    ? `${fmtBp(tp.termPremium10yBps, 1)} (${
                                        tp.termPremium10yPct >= 0 ? "+" : ""
                                      }${tp.termPremium10yPct.toFixed(2)}%)`
                                    : "—",
                                },
                                {
                                  label:
                                    tp?.modelId === "EZ_JOINT_5F"
                                      ? "Common EZ 10Y EH"
                                      : "10Y Expected Rate",
                                  value: tp?.supported
                                    ? `${tp.expectedRate10yPct.toFixed(2)}%${
                                        tp.rStarPct != null ? ` (r*=${tp.rStarPct.toFixed(1)}%)` : ""
                                      }`
                                    : "—",
                                },
                                ...(tp?.modelId === "EZ_JOINT_5F" &&
                                tp.coreTermPremium10yBps != null &&
                                tp.sovereignSpread10yBps != null
                                  ? [
                                      {
                                        label: "Core Bund TP / Spread",
                                        value: `${fmtBp(tp.coreTermPremium10yBps, 1)} / ${fmtBp(
                                          tp.sovereignSpread10yBps,
                                          1,
                                        )}`,
                                      },
                                    ]
                                  : []),
                                {
                                  label: "TP Model",
                                  value: tp?.supported ? tp.modelLabel : "Unsupported (Real Curve)",
                                },
                                {
                                  label: "TP 1M / 1Y Δ",
                                  value: tp?.supported
                                    ? `${fmtBp(tp.change1mBps, 0)} / ${fmtBp(tp.change1yBps, 0)}`
                                    : "—",
                                },
                                {
                                  label: "TP 5Y Z-Score",
                                  value:
                                    tp?.supported && tp.zscore5y !== null
                                      ? `${tp.zscore5y >= 0 ? "+" : ""}${tp.zscore5y.toFixed(2)}σ`
                                      : "—",
                                },
                                {
                                  label: "TP Daily Sample",
                                  value: tp?.supported
                                    ? `${tp.sampleStartDate.slice(0, 4)}–${tp.asOfDate.slice(0, 4)} (${tp.sampleObsDays.toLocaleString()}d)`
                                    : "—",
                                },
                                { label: "2Y / 5Y Zero", value: `${formatVal(m?.y02)}% / ${formatVal(m?.y05)}%` },
                                { label: "10Y / 30Y Zero", value: `${formatVal(m?.y10)}% / ${formatVal(m?.y30)}%` },
                                { label: "2s10s / 5s30s", value: `${fmtBp(m?.slope2s10sBps)} / ${fmtBp(m?.slope5s30sBps)}` },
                                { label: "2s5s10s / 3M C+R", value: `${fmtBp(m?.fly2s5s10sBps, 0, false)} / ${fmtBp(m?.carryRoll3m10yBps, 1)}` },
                                {
                                  label: "Svensson β0 / β1",
                                  value:
                                    m?.beta0 !== null && m?.beta0 !== undefined
                                      ? `${m.beta0.toFixed(2)} / ${m.beta1?.toFixed(2)}`
                                      : "—",
                                },
                                {
                                  label: "TP / Curve RMSE",
                                  value: `${
                                    tp?.supported ? `${tp.fitRmseBps.toFixed(1)}bp` : "—"
                                  } / ${
                                    m?.fitRmseBps !== null && m?.fitRmseBps !== undefined
                                      ? `${m.fitRmseBps.toFixed(1)}bp`
                                      : "0.0bp"
                                  }`,
                                },
                              ]}
                            />
                          )}
                        </Fragment>
                      );
                    })}
                  </tbody>
                </table>
              </CardBleed>
            </Card>

            <footer className="border-t border-slate-800/80 pt-2.5 text-[11px] leading-relaxed text-slate-400">
              Curve calibration, par-to-zero bootstrapping, 10-year term premium models – ACM-5F,
              EZ-5F and NS-3F – and in-sample fit diagnostics are documented in the{" "}
              <a
                href="/docs/econwatch-methodology.pdf"
                target="_blank"
                rel="noopener noreferrer"
                className="font-medium text-cyan-300 underline decoration-cyan-500/40 underline-offset-2 hover:text-cyan-200"
              >
                EconWatch Technical Methodology (PDF)
              </a>
              .
            </footer>
          </section>
        )}

        {/* 5. BY RELEASE DATE (Table #4 — Zero-Scroll 3-Col Composite Table + InlineDetailRow) */}
        {tab === "releases" && (
          <section className="space-y-4">
            <Card className="grid min-w-0 grid-cols-1 gap-2 lg:flex lg:flex-wrap lg:items-center lg:justify-between">
              <div className="grid min-w-0 grid-cols-1 gap-2 sm:flex sm:flex-wrap sm:items-center">
                <input
                  type="text"
                  value={releaseSearch}
                  onChange={(e) => setReleaseSearch(e.target.value)}
                  placeholder="Filter by country or indicator (e.g. USA, CPI, GDP)..."
                  className="min-h-8 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100 placeholder:text-slate-400 focus:border-cyan-500 focus:outline-none sm:w-64"
                />
                <select
                  value={releaseTheme}
                  onChange={(e) => setReleaseTheme(e.target.value)}
                  className="min-h-8 w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 sm:w-auto"
                >
                  <option value="ALL">All 7 Themes</option>
                  {catalog?.themes.map((th) => (
                    <option key={th.code} value={th.code}>
                      {th.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
                <MobileSortSelect
                  options={RELEASE_SORT_OPTIONS}
                  sortId={releaseSortId}
                  desc={releaseSortDesc}
                  onChange={(id, desc) => {
                    setReleaseSortId(id as ReleaseSortId);
                    setReleaseSortDesc(desc);
                  }}
                />
                <span className="text-[11px] text-slate-400">
                  {sortedReleases.length} releases
                </span>
              </div>
            </Card>

            <Card>
              <CardBleed>
                <table className="w-full table-fixed text-left text-xs">
                  <thead className="border-b border-slate-700 bg-slate-900 text-[11px] text-slate-300">
                    <tr>
                      <th className="w-[26%] px-2.5 py-2.5 sm:w-[22%] md:px-4">Econ / Date</th>
                      <th className="w-[44%] px-2 py-2.5 sm:w-[44%] lg:w-[38%]">
                        Indicator / Period
                      </th>
                      <th className="w-[30%] px-2.5 py-2.5 text-right sm:w-[34%] lg:w-[24%] md:px-4">
                        Actual / Prior
                      </th>
                      <th className="hidden px-4 py-2.5 text-right lg:table-cell lg:w-[16%]">
                        Next Expected
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {sortedReleases.slice(0, 200).map((r) => {
                      const isExpanded = expandedReleaseId === r.eventId;
                      return (
                        <Fragment key={r.eventId}>
                          <tr
                            tabIndex={0}
                            onClick={() =>
                              setExpandedReleaseId((prev) =>
                                prev === r.eventId ? null : r.eventId,
                              )
                            }
                            onKeyDown={(e) => {
                              if (e.key === "Enter" || e.key === " ") {
                                e.preventDefault();
                                setExpandedReleaseId((prev) =>
                                  prev === r.eventId ? null : r.eventId,
                                );
                              }
                            }}
                            className={`cursor-pointer transition hover:bg-slate-800/65 focus:bg-slate-800/65 focus:outline-none ${
                              isExpanded ? "bg-cyan-500/10" : ""
                            }`}
                          >
                            <td className="px-2.5 py-2 md:px-4">
                              <div className="truncate">
                                <span className="font-mono font-bold text-cyan-300">
                                  {r.countryIso}
                                </span>
                                <span className="hidden text-slate-300 md:inline">
                                  {" "}
                                  {r.countryName}
                                </span>
                              </div>
                              <div className="truncate font-mono text-[11px] text-slate-400">
                                <span className="sm:hidden">{compactPeriod(r.releaseDate)}</span>
                                <span className="hidden sm:inline">{r.releaseDate}</span>
                              </div>
                            </td>

                            <td className="px-2 py-2">
                              <div className="line-clamp-2 break-words font-medium text-slate-100">
                                {r.indicatorName}
                              </div>
                              <div className="mt-0.5 truncate font-mono text-[11px] text-slate-400">
                                {compactPeriod(r.period)} ·{" "}
                                {shortThemeLabel(r.category, r.categoryLabel)}
                              </div>
                            </td>

                            <td className="px-2.5 py-2 text-right font-mono md:px-4">
                              <div className="truncate font-semibold text-white">
                                {compactNumber(r.actualValue)}{" "}
                                <span className="text-[11px] font-normal text-slate-400">
                                  {r.displayUnit}
                                </span>
                              </div>
                              <div className="truncate text-[11px] text-slate-400">
                                P: {compactNumber(r.priorValue)}
                                {r.revisionDelta !== null && Math.abs(r.revisionDelta) > 1e-6 && (
                                  <span
                                    className={`ml-1 ${
                                      r.revisionDelta > 0 ? "text-emerald-400" : "text-rose-400"
                                    }`}
                                  >
                                    ({r.revisionDelta > 0 ? "+" : ""}
                                    {r.revisionDelta.toFixed(2)}
                                    {r.displayUnit.startsWith("%") ? "pp" : ""})
                                  </span>
                                )}
                              </div>
                            </td>

                            <td className="hidden px-4 py-2 text-right font-mono text-slate-300 lg:table-cell">
                              {r.nextExpectedReleaseDate ?? "—"}
                            </td>
                          </tr>

                          {isExpanded && (
                            <InlineDetailRow
                              colSpan={4}
                              title={`${r.countryName} (${r.countryIso}) — ${r.indicatorName}`}
                              subtitle={`${r.categoryLabel} · Source: ${r.releaseSource}`}
                              actions={
                                <button
                                  type="button"
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    jumpToSeries(
                                      r.countryIso,
                                      r.indicatorCode,
                                      `${r.countryIso} · ${r.releaseDate}`,
                                    );
                                  }}
                                  className="inline-flex min-h-7 items-center gap-1 rounded-md border border-cyan-500/50 bg-cyan-500/20 px-2.5 py-1 text-xs font-semibold text-cyan-100 hover:bg-cyan-500/30"
                                >
                                  Open Series Chart <ExternalLink className="h-3.5 w-3.5" />
                                </button>
                              }
                              metrics={[
                                { label: "Release Date", value: r.releaseDate },
                                { label: "Ref Period", value: r.period },
                                {
                                  label: "Actual",
                                  value: `${formatVal(r.actualValue)} ${r.displayUnit}`,
                                },
                                {
                                  label: "Prior",
                                  value: `${formatVal(r.priorValue)} ${r.displayUnit}`,
                                },
                                {
                                  label: "Vintage Rev Δ",
                                  value:
                                    r.revisionDelta !== null && Math.abs(r.revisionDelta) > 1e-6
                                      ? `${r.revisionDelta > 0 ? "+" : ""}${r.revisionDelta.toFixed(2)}${r.displayUnit.startsWith("%") ? " pp" : ""}`
                                      : "—",
                                },
                                {
                                  label: "Next Expected",
                                  value: r.nextExpectedReleaseDate ?? "—",
                                },
                              ]}
                            />
                          )}
                        </Fragment>
                      );
                    })}
                  </tbody>
                </table>
              </CardBleed>
            </Card>
          </section>
        )}

        {/* 6. FX FAIR VALUE STUDIO */}
        {tab === "fx" && <FxValuationStudio shard={fxValuation} />}

        {/* 6B. GLOBAL MARKETS STUDIO (Financial Conditions & Commodities) */}
        {tab === "global_markets" && (
          <GlobalMarketsStudio
            shard={globalMarketsShard}
            activeSubTab={globalMarketsSubTab}
            onSubTabChange={handleGlobalMarketsSubTabChange}
          />
        )}

        {/* 7. MULTI-MODEL FORECAST STUDIO */}
        {tab === "forecasts" && (
          <ForecastStudio
            shard={forecastsShard}
            countries={catalog?.countries ?? []}
            focusRequest={forecastFocus}
          />
        )}

        {/* 8. DATA HYGIENE & ETL TELEMETRY CONSOLE (Tables #5 & #6) */}
        {tab === "health" && (
          <section className="space-y-4">
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              {/* Table #5: Zero-Scroll 3-Column Composite ETL Ingestion Runs */}
              <Card className="space-y-3">
                <h3 className="text-sm font-semibold text-white">Recent ETL Ingestion Runs</h3>
                <CardBleed className="border-t border-slate-800">
                  <table className="w-full table-fixed text-left text-xs">
                    <thead className="border-b border-slate-700 bg-slate-900 text-[11px] text-slate-300">
                      <tr>
                        <th className="w-[48%] px-3 py-2 md:px-4">Provider / Status</th>
                        <th className="w-[26%] px-2 py-2 text-right">Series / HTTP</th>
                        <th className="w-[26%] px-3 py-2 text-right md:px-4">Rows / Time</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70 font-mono">
                      {health?.recentRuns.map((r) => (
                        <tr key={r.runId}>
                          <td className="px-3 py-2 md:px-4">
                            <div className="break-all font-semibold text-cyan-300">
                              {r.provider}
                            </div>
                            <span
                              className={`mt-0.5 inline-block rounded border px-1.5 py-0.5 text-[11px] font-medium ${
                                r.status === "SUCCESS"
                                  ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-200"
                                  : "border-amber-500/40 bg-amber-500/15 text-amber-200"
                              }`}
                            >
                              {r.status}
                            </span>
                          </td>
                          <td className="px-2 py-2 text-right">
                            <div className="text-slate-100">
                              {r.seriesSucceeded}/{r.seriesAttempted}
                            </div>
                            <div className="text-[11px] text-slate-400">
                              {r.httpRequestsCount} HTTP
                            </div>
                          </td>
                          <td className="px-3 py-2 text-right md:px-4">
                            <div className="text-slate-100">{r.rowsInserted.toLocaleString()}</div>
                            <div className="text-[11px] text-slate-400">
                              {(r.durationMs / 1000).toFixed(1)}s
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </CardBleed>
              </Card>

              {/* Table #6: Fluid Zero-Overflow Data Hygiene Flag Feed */}
              <Card className="space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <h3 className="flex items-center gap-1.5 text-sm font-semibold text-white">
                    <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
                    <span>Active Data Hygiene Flags ({health?.flags.length ?? 0})</span>
                  </h3>
                </div>
                <CardBleed className="border-t border-slate-800">
                  <div className="max-h-96 divide-y divide-slate-800/80 overflow-x-hidden overflow-y-auto">
                    {health?.flags.slice(0, 50).map((fl) => {
                      const isQuarantine = fl.severity === "CRITICAL_QUARANTINE";
                      return (
                        <div key={fl.flagId} className="min-w-0 space-y-1 px-3 py-2.5 md:px-4">
                          <div className="flex min-w-0 items-start justify-between gap-2">
                            <span className="min-w-0 break-all font-mono text-xs font-semibold text-cyan-300">
                              {fl.canonicalId}
                            </span>
                            <span
                              className={`shrink-0 rounded border px-1.5 py-0.5 font-mono text-[11px] font-medium ${
                                isQuarantine
                                  ? "border-rose-500/45 bg-rose-500/18 text-rose-200"
                                  : "border-amber-500/45 bg-amber-500/18 text-amber-200"
                              }`}
                            >
                              {isQuarantine ? "QUARANTINE" : "WARN"}
                            </span>
                          </div>
                          <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px] text-slate-300">
                            <span className="rounded bg-slate-800 px-1.5 py-0.5">
                              {fl.checkType}
                            </span>
                            {fl.obsDate && <span className="text-slate-400">· {fl.obsDate}</span>}
                          </div>
                          <p className="text-[11px] leading-relaxed break-words text-slate-300">
                            {fl.details}
                          </p>
                        </div>
                      );
                    })}
                  </div>
                </CardBleed>
              </Card>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}
