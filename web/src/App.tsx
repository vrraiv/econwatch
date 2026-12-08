import { useEffect, useMemo, useState } from "react";
import {
  createColumnHelper,
  flexRender,
  getCoreRowModel,
  getFilteredRowModel,
  getSortedRowModel,
  type SortingState,
  useReactTable,
} from "@tanstack/react-table";
import {
  Activity,
  AlertTriangle,
  Calendar,
  CalendarClock,
  Download,
  Globe,
  Layers,
  LineChart,
  Newspaper,
  Scale,
  ShieldCheck,
  Sparkles,
  TrendingUp,
} from "lucide-react";
import { api } from "./api";
import { ChangeHeatmap } from "./components/ChangeHeatmap";
import { ForecastStudio } from "./components/ForecastStudio";
import { FxValuationStudio } from "./components/FxValuationStudio";
import { TimeSeriesChart, type PlotLine } from "./components/TimeSeriesChart";
import { WeeklyTracking } from "./components/WeeklyTracking";
import { YieldCurveChart, type CurveLineSpec } from "./components/YieldCurveChart";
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
  SeriesDetail,
  ThemeShard,
  WeeklyReportsIndexShard,
  YieldCurveEntry,
} from "./types";

type WorkspaceTab =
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
type ChartTransformMode = "default" | "yoy" | "seq" | "level";
type RangeWindow = "3Y" | "5Y" | "10Y" | "MAX";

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

type TierFilter = "ALL" | "G10" | "G20" | "OECD" | "EM";
type RegionFilter = "ALL" | "Americas" | "Europe" | "Asia-Pacific" | "EMEA";

const THEME_BASKETS: Record<string, { label: string; isos: string[] }> = {
  g7: { label: "G7 + EA20", isos: ["USA", "EA20", "DEU", "GBR", "JPN", "CAN", "FRA", "ITA"] },
  em_core: { label: "Major EMs", isos: ["CHN", "IND", "BRA", "MEX", "IDN", "KOR", "TUR", "ZAF"] },
  apac: { label: "APAC", isos: ["JPN", "CHN", "IND", "KOR", "TWN", "AUS", "SGP", "IDN"] },
  europe: { label: "Europe", isos: ["EA20", "DEU", "FRA", "ITA", "ESP", "NLD", "GBR", "POL", "SWE"] },
  latam: { label: "LatAm", isos: ["BRA", "MEX", "CHL", "COL", "PER", "ARG"] },
};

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
  range: RangeWindow,
): { dates: string[]; values: (number | null)[] } {
  if (range === "MAX" || dates.length === 0) return { dates, values };
  const years = range === "3Y" ? 3 : range === "5Y" ? 5 : 10;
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
  const header = "date,period,level,display_value,yoy_value\n";
  const rows = s.dates
    .map(
      (d, i) =>
        `${d},${s.periods[i] ?? ""},${s.levels[i] ?? ""},${s.displayValues[i] ?? ""},${s.yoyValues[i] ?? ""}`,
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

const releaseCol = createColumnHelper<ReleaseEvent>();

export default function App() {
  const [tab, setTab] = useState<WorkspaceTab>("heatmap");
  const [manifest, setManifest] = useState<Manifest | null>(null);
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [heatmap, setHeatmap] = useState<HeatmapCell[]>([]);
  const [error, setError] = useState<string | null>(null);

  // Economy workspace state
  const [selectedIso, setSelectedIso] = useState<string>("USA");
  const [economyShard, setEconomyShard] = useState<EconomyShard | null>(null);
  const [selectedThemeFilter, setSelectedThemeFilter] = useState<string>("ALL");
  const [selectedIndicatorCode, setSelectedIndicatorCode] = useState<string>("GDP_REAL");
  const [transformMode, setTransformMode] = useState<ChartTransformMode>("default");
  const [rangeWindow, setRangeWindow] = useState<RangeWindow>("10Y");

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
  const [releaseSorting, setReleaseSorting] = useState<SortingState>([
    { id: "releaseDate", desc: true },
  ]);

  // Forecasts, FX Valuation, Change Tracker, Weekly Tracking & Hygiene state
  const [forecastsShard, setForecastsShard] = useState<ForecastsShard | null>(null);
  const [fxValuation, setFxValuation] = useState<FxValuationShard | null>(null);
  const [changeTracker, setChangeTracker] = useState<ChangeTrackerShard | null>(null);
  const [weeklyReports, setWeeklyReports] = useState<WeeklyReportsIndexShard | null>(null);
  const [health, setHealth] = useState<QualityHealthShard | null>(null);
  const [heatmapTheme, setHeatmapTheme] = useState<string>("HEADLINE");
  const [tierFilter, setTierFilter] = useState<TierFilter>("ALL");
  const [regionFilter, setRegionFilter] = useState<RegionFilter>("ALL");
  const [countrySearch, setCountrySearch] = useState<string>("");

  // Yield Curves Studio state
  const [yieldCurves, setYieldCurves] = useState<YieldCurveEntry[]>([]);
  const [ycMode, setYcMode] = useState<"cross_country" | "replay">("cross_country");
  const [ycType, setYcType] = useState<"NOMINAL_ZERO" | "REAL_ZERO">("NOMINAL_ZERO");
  const [ycSelectedIsos, setYcSelectedIsos] = useState<string[]>([
    "USA",
    "DEU",
    "GBR",
    "FRA",
    "JPN",
    "CAN",
    "AUS",
  ]);
  const [ycReplayIso, setYcReplayIso] = useState<string>("USA");
  const [ycShowForward, setYcShowForward] = useState<boolean>(true);

  useEffect(() => {
    Promise.all([api.getManifest(), api.getCatalog(), api.getHeatmap()])
      .then(([mf, cat, hm]) => {
        setManifest(mf);
        setCatalog(cat);
        setHeatmap(hm.cells);
        if (mf.activeEconomies.length > 0 && !mf.activeEconomies.includes("USA")) {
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
  }, [tab, releases.length, yieldCurves.length, forecastsShard, fxValuation, changeTracker, weeklyReports, health]);

  const activeCountries = useMemo(() => {
    if (!catalog) return [];
    return catalog.countries.filter((c) => (c.activeSeriesCount ?? 0) > 0);
  }, [catalog]);

  const filteredCountries = useMemo(() => {
    const q = countrySearch.trim().toLowerCase();
    return activeCountries.filter((c) => {
      if (tierFilter === "G10" && !c.isG10) return false;
      if (tierFilter === "G20" && !c.isG20) return false;
      if (tierFilter === "OECD" && !c.isOecd) return false;
      if (tierFilter === "EM" && (c.tier === "G10" || c.tier === "OECD_OTHER")) return false;
      if (regionFilter !== "ALL" && c.region !== regionFilter) return false;
      if (q && !c.iso3.toLowerCase().includes(q) && !c.name.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [activeCountries, tierFilter, regionFilter, countrySearch]);

  // Heatmap matrix data
  const heatmapMatrix = useMemo(() => {
    const byKey = new Map<string, HeatmapCell>();
    for (const cell of heatmap) {
      byKey.set(`${cell.countryIso}:${cell.indicatorCode}`, cell);
    }
    let cols = catalog?.indicators.filter((i) => i.category === heatmapTheme) ?? [];
    if (heatmapTheme === "HEADLINE") {
      cols = HEADLINE_MATRIX_CODES.map((code) =>
        catalog?.indicators.find((i) => i.code === code),
      ).filter((x): x is NonNullable<typeof x> => Boolean(x));
    } else if (heatmapTheme === "GDP_BREAKDOWN") {
      cols = GDP_BREAKDOWN_CODES.map((code) =>
        catalog?.indicators.find((i) => i.code === code),
      ).filter((x): x is NonNullable<typeof x> => Boolean(x));
    }
    return { byKey, cols };
  }, [heatmap, heatmapTheme, catalog]);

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
      unit = focusedSeries.frequency === "Q" ? "QoQ" : "Seq Chg";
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
    const unit =
      transformMode === "level"
        ? (matching[0]?.units ?? "")
        : (matching[0]?.displayUnit ?? "");
    const lines: PlotLine[] = matching
      .filter((s) => comparedIsos.includes(s.countryIso))
      .map((s) => {
        const vals = transformMode === "level" ? s.levels : s.displayValues;
        const sliced = sliceByRange(s.dates, vals, rangeWindow);
        return {
          name: `${s.countryIso} (${s.countryName})`,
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
    const snapColors = ["#22d3ee", "#818cf8", "#34d399", "#fbbf24", "#f472b6", "#94a3b8", "#64748b"];
    ycReplayEntry.snapshots.forEach((snap, idx) => {
      lines.push({
        name: `${snap.label} (${snap.date})`,
        tenors: snap.tenors,
        yields: snap.yields,
        dashed: idx > 0,
        width: idx === 0 ? 2.8 : 1.5,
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
    return [
      {
        name: `${ycReplayEntry.countryIso} 2s10s Slope`,
        dates: ycReplayEntry.history.dates,
        values: ycReplayEntry.history.slope2s10sBps,
        color: "#22d3ee",
      },
    ];
  }, [ycReplayEntry]);

  // Releases filtered list & TanStack Table
  const filteredReleases = useMemo(() => {
    const q = releaseSearch.trim().toLowerCase();
    return releases.filter((r) => {
      if (releaseTheme !== "ALL" && r.category !== releaseTheme) return false;
      if (!q) return true;
      return (
        r.countryIso.toLowerCase().includes(q) ||
        r.countryName.toLowerCase().includes(q) ||
        r.indicatorName.toLowerCase().includes(q) ||
        r.indicatorCode.toLowerCase().includes(q)
      );
    });
  }, [releases, releaseSearch, releaseTheme]);

  const releaseColumns = useMemo(
    () => [
      releaseCol.accessor("releaseDate", {
        header: "Release Date",
        cell: (info) => <span className="font-mono text-xs text-slate-300">{info.getValue()}</span>,
      }),
      releaseCol.accessor("countryIso", {
        header: "Economy",
        cell: (info) => (
          <span className="font-mono font-semibold text-cyan-300">
            {info.getValue()}
            <span className="hidden font-sans font-normal text-slate-300 sm:inline">
              {" "}
              ({info.row.original.countryName})
            </span>
          </span>
        ),
      }),
      releaseCol.accessor("indicatorName", {
        header: "Indicator",
        cell: (info) => <span className="text-slate-100">{info.getValue()}</span>,
      }),
      releaseCol.accessor("categoryLabel", {
        header: "Theme",
        cell: (info) => <span className="text-xs text-slate-400">{info.getValue()}</span>,
      }),
      releaseCol.accessor("period", {
        header: "Ref Period",
        cell: (info) => <span className="font-mono text-xs text-slate-300">{info.getValue()}</span>,
      }),
      releaseCol.accessor("actualValue", {
        header: "Actual",
        cell: (info) => (
          <span className="font-mono font-semibold text-slate-100">
            {formatVal(info.getValue())}{" "}
            <span className="text-[11px] font-normal text-slate-400">
              {info.row.original.displayUnit}
            </span>
          </span>
        ),
      }),
      releaseCol.accessor("priorValue", {
        header: "Prior",
        cell: (info) => (
          <span className="font-mono text-xs text-slate-400">{formatVal(info.getValue())}</span>
        ),
      }),
      releaseCol.accessor("revisionDelta", {
        header: "Vintage Rev Δ",
        cell: (info) => {
          const v = info.getValue();
          if (v === null || v === 0) return <span className="text-slate-600">—</span>;
          return (
            <span
              className={`font-mono text-xs ${v > 0 ? "text-emerald-400" : "text-rose-400"}`}
            >
              {v > 0 ? `+${v.toFixed(3)}` : v.toFixed(3)}
            </span>
          );
        },
      }),
      releaseCol.accessor("nextExpectedReleaseDate", {
        header: "Next Expected",
        cell: (info) => (
          <span className="font-mono text-xs text-slate-400">{info.getValue() ?? "—"}</span>
        ),
      }),
    ],
    [],
  );

  const releaseTable = useReactTable({
    data: filteredReleases,
    columns: releaseColumns,
    state: { sorting: releaseSorting },
    onSortingChange: setReleaseSorting,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
    getFilteredRowModel: getFilteredRowModel(),
  });

  const jumpToSeries = (iso3: string, indicatorCode: string) => {
    setSelectedIso(iso3);
    setSelectedThemeFilter("ALL");
    setSelectedIndicatorCode(indicatorCode);
    setTab("economy");
  };

  if (error) {
    return (
      <div className="min-h-screen bg-slate-950 p-8 text-slate-200">
        <div className="mx-auto max-w-2xl rounded-xl border border-rose-800 bg-rose-950/40 p-6">
          <h1 className="text-lg font-semibold text-rose-200">Static Data Shards Not Found</h1>
          <p className="mt-2 text-sm text-rose-300/90">{error}</p>
          <p className="mt-4 font-mono text-xs text-slate-300">
            Run locally: <code>uv run econwatch ingest --tier G10</code> then{" "}
            <code>uv run econwatch publish</code>
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Top Terminal Header */}
      <header className="sticky top-0 z-30 border-b border-slate-700/80 bg-slate-950/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1600px] flex-col gap-2.5 px-3 py-2.5 md:flex-row md:flex-wrap md:items-center md:justify-between md:gap-3 md:px-4 md:py-3">
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-cyan-500/40 bg-cyan-500/15 text-cyan-300 md:h-9 md:w-9">
                <Activity className="h-4 w-4 md:h-5 md:w-5" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <span className="text-sm font-bold tracking-tight text-white md:text-base">
                    ECONWATCH
                  </span>
                  <span className="rounded border border-cyan-500/35 bg-cyan-500/15 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-cyan-200">
                    EDGE v1
                  </span>
                </div>
                <p className="hidden text-[11px] text-slate-300 md:block">
                  {manifest
                    ? `${manifest.activeEconomiesCount} Active Economies (${manifest.totalCountriesRegistered} Registered) · ${manifest.activeCanonicalSeriesCount} Live Series · Built ${manifest.builtAt.slice(0, 16).replace("T", " ")} UTC`
                    : "Loading local static warehouse shards..."}
                </p>
              </div>
            </div>
            {manifest && (
              <span className="font-mono text-[11px] text-slate-400 md:hidden">
                {manifest.activeEconomiesCount} Econ · {manifest.activeCanonicalSeriesCount} Ser
              </span>
            )}
          </div>

          <nav className="flex flex-nowrap items-center gap-1.5 overflow-x-auto pb-1 md:flex-wrap md:overflow-visible md:pb-0">
            {(
              [
                ["heatmap", "Regime Matrix", Globe],
                ["weekly", "Weekly Tracking", Newspaper],
                ["changes", "Change Monitor", CalendarClock],
                ["economy", "By Economy", TrendingUp],
                ["theme", "By Theme", Layers],
                ["yield_curves", "Yield Curves", LineChart],
                ["fx", "FX Valuation", Scale],
                ["forecasts", "Forecast Studio", Sparkles],
                ["releases", "By Release Date", Calendar],
                ["health", "Data Hygiene", ShieldCheck],
              ] as const
            ).map(([key, label, Icon]) => {
              const active = tab === key;
              return (
                <button
                  key={key}
                  onClick={() => setTab(key)}
                  className={`flex shrink-0 items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium whitespace-nowrap transition ${
                    active
                      ? "bg-cyan-500/20 text-cyan-100 ring-1 ring-cyan-500/50"
                      : "text-slate-300 hover:bg-slate-800 hover:text-white"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-[1600px] p-3 md:p-4">
        {/* 1. GLOBAL REGIME HEATMAP */}
        {tab === "heatmap" && (
          <section className="space-y-4">
            <div className="space-y-2.5 rounded-xl border border-slate-700/80 bg-slate-900 p-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    onClick={() => setHeatmapTheme("HEADLINE")}
                    className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                      heatmapTheme === "HEADLINE"
                        ? "bg-cyan-500/20 text-cyan-100 ring-1 ring-cyan-500/40"
                        : "text-slate-300 hover:bg-slate-800"
                    }`}
                  >
                    Headline Core (12)
                  </button>
                  <button
                    onClick={() => setHeatmapTheme("GDP_BREAKDOWN")}
                    className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                      heatmapTheme === "GDP_BREAKDOWN"
                        ? "bg-indigo-500/25 text-indigo-100 ring-1 ring-indigo-500/50"
                        : "text-slate-300 hover:bg-slate-800"
                    }`}
                  >
                    Real GDP Breakdown (10)
                  </button>
                  {catalog?.themes.map((th) => (
                    <button
                      key={th.code}
                      onClick={() => setHeatmapTheme(th.code)}
                      className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                        heatmapTheme === th.code
                          ? "bg-cyan-500/20 text-cyan-100 ring-1 ring-cyan-500/40"
                          : "text-slate-300 hover:bg-slate-800"
                      }`}
                    >
                      {th.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 pt-2.5">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-[11px] font-semibold text-slate-400">Tier:</span>
                  {(
                    [
                      ["ALL", `All (${activeCountries.length})`],
                      ["G10", "G10"],
                      ["G20", "G20"],
                      ["OECD", "OECD"],
                      ["EM", "Emerging Markets"],
                    ] as const
                  ).map(([tKey, tLbl]) => (
                    <button
                      key={tKey}
                      onClick={() => setTierFilter(tKey)}
                      className={`rounded px-2 py-1 text-[11px] font-medium ${
                        tierFilter === tKey
                          ? "bg-slate-700 text-white"
                          : "bg-slate-950 text-slate-300 hover:text-white"
                      }`}
                    >
                      {tLbl}
                    </button>
                  ))}

                  <span className="ml-2 text-[11px] font-semibold text-slate-400">Region:</span>
                  {(["ALL", "Americas", "Europe", "Asia-Pacific", "EMEA"] as const).map((reg) => (
                    <button
                      key={reg}
                      onClick={() => setRegionFilter(reg)}
                      className={`rounded px-2 py-1 text-[11px] font-medium ${
                        regionFilter === reg
                          ? "bg-slate-700 text-white"
                          : "bg-slate-950 text-slate-300 hover:text-white"
                      }`}
                    >
                      {reg === "ALL" ? "All" : reg}
                    </button>
                  ))}
                </div>

                <div className="flex w-full flex-wrap items-center gap-2 sm:w-auto">
                  <input
                    type="text"
                    value={countrySearch}
                    onChange={(e) => setCountrySearch(e.target.value)}
                    placeholder="Search economy (e.g. TWN, BRA)..."
                    className="w-full rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 placeholder:text-slate-400 focus:border-cyan-500 focus:outline-none sm:w-52"
                  />
                  <span className="text-[11px] text-slate-300">
                    Showing {filteredCountries.length} economies
                  </span>
                </div>
              </div>
            </div>

            <div className="overflow-x-auto rounded-xl border border-slate-700/80 bg-slate-900">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-700 bg-slate-900 text-[11px] text-slate-300">
                    <th className="sticky left-0 z-10 border-r border-slate-700/80 bg-slate-900 px-3 py-2.5 font-semibold text-slate-100">
                      Economy
                    </th>
                    {heatmapMatrix.cols.map((col) => (
                      <th key={col.code} className="min-w-[114px] px-2.5 py-2.5 font-medium">
                        <div className="text-slate-100">{col.shortName}</div>
                        <div className="font-mono text-[11px] text-slate-400">
                          {col.defaultFrequency} · {col.defaultTransform}
                        </div>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80">
                  {filteredCountries.map((c) => (
                    <tr key={c.iso3} className="hover:bg-slate-800/60">
                      <td className="sticky left-0 z-10 border-r border-slate-800 bg-slate-900 px-3 py-2 font-medium whitespace-nowrap">
                        <button
                          onClick={() => {
                            setSelectedIso(c.iso3);
                            setTab("economy");
                          }}
                          className="text-left hover:text-cyan-300"
                        >
                          <span className="font-mono font-bold text-cyan-300">{c.iso3}</span>
                          <span className="hidden text-slate-200 sm:inline"> {c.name}</span>
                          <span className="ml-1.5 hidden font-mono text-[11px] text-slate-400 sm:inline">
                            ({c.activeSeriesCount})
                          </span>
                        </button>
                      </td>
                      {heatmapMatrix.cols.map((col) => {
                        const cell = heatmapMatrix.byKey.get(`${c.iso3}:${col.code}`);
                        if (!cell) {
                          return (
                            <td key={col.code} className="px-2.5 py-2 text-center text-slate-500">
                              —
                            </td>
                          );
                        }
                        return (
                          <td key={col.code} className="p-1.5">
                            <button
                              onClick={() => jumpToSeries(c.iso3, col.code)}
                              className={`w-full rounded border px-2 py-1.5 text-left transition hover:ring-1 hover:ring-cyan-400 ${zscoreBadgeClass(cell.zscore5y, cell.higherIsExpansionary)}`}
                            >
                              <div className="flex items-baseline justify-between gap-1">
                                <span className="font-mono text-xs font-semibold">
                                  {formatVal(cell.latestValue)}
                                </span>
                                <span className="font-mono text-[11px] text-slate-200">
                                  {cell.zscore5y !== null
                                    ? `${cell.zscore5y >= 0 ? "+" : ""}${cell.zscore5y.toFixed(1)}σ`
                                    : ""}
                                </span>
                              </div>
                              <div className="mt-0.5 flex justify-between gap-1 text-[11px] text-slate-300">
                                <span>{cell.displayUnit}</span>
                                <span className="font-mono">{cell.latestPeriod}</span>
                              </div>
                            </button>
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {/* 1C. WEEKLY TRACKING BRIEFING */}
        {tab === "weekly" && (
          <WeeklyTracking
            shard={weeklyReports}
            onJumpToSeries={jumpToSeries}
            onOpenForecasts={() => setTab("forecasts")}
          />
        )}

        {/* 2. GROUPED BY ECONOMY */}
        {tab === "economy" && (
          <section className="space-y-4">
            <div className="space-y-2.5 rounded-xl border border-slate-700/80 bg-slate-900 p-3">
              {/* Mobile compact economy dropdown replacing 49-chip wall */}
              <div className="flex items-center gap-2 md:hidden">
                <label className="text-xs font-semibold text-slate-300" htmlFor="mobile-econ-select">
                  Economy:
                </label>
                <select
                  id="mobile-econ-select"
                  value={selectedIso}
                  onChange={(e) => setSelectedIso(e.target.value)}
                  className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs font-semibold text-white"
                >
                  {activeCountries.map((c) => (
                    <option key={c.iso3} value={c.iso3}>
                      {c.iso3} — {c.name} ({c.activeSeriesCount})
                    </option>
                  ))}
                </select>
              </div>

              <div className="hidden space-y-2 md:block">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5">
                    {(
                      [
                        ["ALL", `All (${activeCountries.length})`],
                        ["G10", "G10"],
                        ["G20", "G20"],
                        ["OECD", "OECD"],
                        ["EM", "EM"],
                      ] as const
                    ).map(([tKey, tLbl]) => (
                      <button
                        key={tKey}
                        onClick={() => setTierFilter(tKey)}
                        className={`rounded px-2 py-1 text-[11px] font-medium ${
                          tierFilter === tKey
                            ? "bg-slate-700 text-white"
                            : "bg-slate-950 text-slate-300 hover:text-white"
                        }`}
                      >
                        {tLbl}
                      </button>
                    ))}
                    {(["ALL", "Americas", "Europe", "Asia-Pacific", "EMEA"] as const).map((reg) => (
                      <button
                        key={reg}
                        onClick={() => setRegionFilter(reg)}
                        className={`rounded px-2 py-1 text-[11px] font-medium ${
                          regionFilter === reg
                            ? "bg-indigo-500/25 text-indigo-100"
                            : "bg-slate-950 text-slate-300 hover:text-white"
                        }`}
                      >
                        {reg === "ALL" ? "All Regions" : reg}
                      </button>
                    ))}
                  </div>
                  <input
                    type="text"
                    value={countrySearch}
                    onChange={(e) => setCountrySearch(e.target.value)}
                    placeholder="Filter economies..."
                    className="w-44 rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-100 placeholder:text-slate-400 focus:border-cyan-500 focus:outline-none"
                  />
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  {filteredCountries.map((c) => (
                    <button
                      key={c.iso3}
                      onClick={() => setSelectedIso(c.iso3)}
                      className={`rounded-md px-2 py-1 text-xs font-medium transition ${
                        selectedIso === c.iso3
                          ? "bg-cyan-500/20 text-cyan-100 ring-1 ring-cyan-500/50"
                          : "text-slate-300 hover:bg-slate-800 hover:text-white"
                      }`}
                    >
                      <span className="font-mono font-semibold">{c.iso3}</span> · {c.name}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
              {/* Indicator Selector Sidebar */}
              <div className="space-y-2 lg:col-span-4">
                <div className="flex flex-wrap gap-1 rounded-xl border border-slate-800 bg-slate-900/40 p-2">
                  <button
                    onClick={() => setSelectedThemeFilter("ALL")}
                    className={`rounded px-2 py-1 text-[11px] ${
                      selectedThemeFilter === "ALL"
                        ? "bg-slate-700 text-white"
                        : "text-slate-400 hover:bg-slate-800"
                    }`}
                  >
                    All ({economyShard?.series.length ?? 0})
                  </button>
                  {catalog?.themes.map((th) => (
                    <button
                      key={th.code}
                      onClick={() => setSelectedThemeFilter(th.code)}
                      className={`rounded px-2 py-1 text-[11px] ${
                        selectedThemeFilter === th.code
                          ? "bg-slate-700 text-white"
                          : "text-slate-400 hover:bg-slate-800"
                      }`}
                    >
                      {th.label.split(" ")[0]}
                    </button>
                  ))}
                </div>

                <div className="max-h-[620px] divide-y divide-slate-800/80 overflow-y-auto rounded-xl border border-slate-700/80 bg-slate-900">
                  {activeEconomySeriesList.map((s) => {
                    const selected = s.indicatorCode === focusedSeries?.indicatorCode;
                    return (
                      <button
                        key={s.canonicalId}
                        onClick={() => setSelectedIndicatorCode(s.indicatorCode)}
                        className={`flex w-full items-center justify-between px-3 py-2.5 text-left transition ${
                          selected ? "bg-cyan-500/15" : "hover:bg-slate-800/70"
                        }`}
                      >
                        <div>
                          <div className="text-xs font-medium text-slate-100">
                            {s.indicatorName}
                          </div>
                          <div className="text-[11px] text-slate-400">
                            {s.categoryLabel} · {s.frequency} · {s.provider}
                          </div>
                        </div>
                        <div className="text-right">
                          <div className="font-mono text-xs font-semibold text-cyan-300">
                            {formatVal(s.latestValue)}{" "}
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

              {/* Interactive Plot + Metadata + Vintage Revisions */}
              <div className="space-y-4 lg:col-span-8">
                {focusedSeries && focusedChartPayload && (
                  <div className="rounded-xl border border-slate-700/80 bg-slate-900 p-4">
                    <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1.5">
                        {(
                          [
                            ["default", `Canonical (${focusedSeries.transform})`],
                            ["yoy", "YoY"],
                            ["seq", "Sequential"],
                            ["level", "Raw Level"],
                          ] as const
                        ).map(([m, lbl]) => (
                          <button
                            key={m}
                            onClick={() => setTransformMode(m)}
                            className={`rounded px-2.5 py-1 text-xs ${
                              transformMode === m
                                ? "bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40"
                                : "bg-slate-900 text-slate-400 hover:text-slate-200"
                            }`}
                          >
                            {lbl}
                          </button>
                        ))}
                      </div>

                      <div className="flex flex-wrap items-center gap-1.5">
                        {(["3Y", "5Y", "10Y", "MAX"] as const).map((rw) => (
                          <button
                            key={rw}
                            onClick={() => setRangeWindow(rw)}
                            className={`rounded px-2 py-1 font-mono text-xs ${
                              rangeWindow === rw
                                ? "bg-slate-700 text-white"
                                : "text-slate-300 hover:bg-slate-800"
                            }`}
                          >
                            {rw}
                          </button>
                        ))}
                        <button
                          onClick={() => exportSeriesCsv(focusedSeries)}
                          className="ml-1 flex items-center gap-1 rounded border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs text-slate-200 hover:border-cyan-500/50 hover:text-cyan-200 sm:ml-2"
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
                      height={410}
                    />

                    <div className="mt-4 grid grid-cols-2 gap-3 border-t border-slate-800 pt-3 sm:grid-cols-5">
                      <div>
                        <div className="text-[11px] text-slate-500">Latest ({focusedSeries.latestPeriod})</div>
                        <div className="font-mono text-sm font-semibold text-white">
                          {formatVal(focusedSeries.latestValue)} {focusedSeries.displayUnit}
                        </div>
                      </div>
                      <div>
                        <div className="text-[11px] text-slate-500">Prior Period</div>
                        <div className="font-mono text-sm text-slate-300">
                          {formatVal(focusedSeries.priorValue)} {focusedSeries.displayUnit}
                        </div>
                      </div>
                      <div>
                        <div className="text-[11px] text-slate-500">Raw Level</div>
                        <div className="font-mono text-sm text-slate-300">
                          {formatVal(focusedSeries.latestLevel)}
                        </div>
                      </div>
                      <div>
                        <div className="text-[11px] text-slate-500">5Y Z-Score</div>
                        <div className="font-mono text-sm text-cyan-300">
                          {focusedSeries.zscore5y !== null ? `${focusedSeries.zscore5y}σ` : "—"}
                        </div>
                      </div>
                      <div>
                        <div className="text-[11px] text-slate-500">10Y Percentile</div>
                        <div className="font-mono text-sm text-slate-300">
                          {focusedSeries.percentile10y !== null
                            ? `${focusedSeries.percentile10y}%`
                            : "—"}
                        </div>
                      </div>
                    </div>
                  </div>
                )}

                {focusedSeries?.revisions && focusedSeries.revisions.length > 0 && (
                  <div className="rounded-xl border border-slate-700/80 bg-slate-900 p-4">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-cyan-300">
                      ALFRED Point-in-Time Vintage Revisions ({focusedSeries.canonicalId})
                    </h3>
                    <div className="mt-2 max-h-48 overflow-auto text-xs">
                      <table className="w-full text-left">
                        <thead className="text-[11px] text-slate-400">
                          <tr>
                            <th className="py-1">Ref Period</th>
                            <th className="py-1">Initial Release</th>
                            <th className="py-1">Latest Vintage</th>
                            <th className="py-1">Net Revision</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-800/60 font-mono">
                          {focusedSeries.revisions.slice(-8).reverse().map((rev) => {
                            const first = rev.vintages[0];
                            const last = rev.vintages[rev.vintages.length - 1];
                            const diff = last.value - first.value;
                            return (
                              <tr key={rev.period}>
                                <td className="py-1.5 text-slate-200">{rev.period}</td>
                                <td className="py-1.5 text-slate-400">
                                  {first.value.toFixed(2)} ({first.vintageDate})
                                </td>
                                <td className="py-1.5 text-slate-200">
                                  {last.value.toFixed(2)} ({last.vintageDate})
                                </td>
                                <td
                                  className={`py-1.5 ${diff >= 0 ? "text-emerald-400" : "text-rose-400"}`}
                                >
                                  {diff >= 0 ? `+${diff.toFixed(3)}` : diff.toFixed(3)}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </div>
            </div>
          </section>
        )}

        {/* 3. GROUPED BY THEME (CROSS-COUNTRY OVERLAY) */}
        {tab === "theme" && (
          <section className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/50 p-3">
              <div className="flex flex-wrap gap-1.5">
                {catalog?.themes.map((th) => (
                  <button
                    key={th.code}
                    onClick={() => setActiveThemeCat(th.code)}
                    className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                      activeThemeCat === th.code
                        ? "bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40"
                        : "text-slate-400 hover:bg-slate-800"
                    }`}
                  >
                    {th.label}
                  </button>
                ))}
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  onClick={() => setTransformMode("default")}
                  className={`rounded px-2.5 py-1 text-xs ${
                    transformMode !== "level"
                      ? "bg-cyan-500/20 text-cyan-100"
                      : "bg-slate-800 text-slate-300"
                  }`}
                >
                  Standardized Growth / Rate
                </button>
                <button
                  onClick={() => setTransformMode("level")}
                  className={`rounded px-2.5 py-1 text-xs ${
                    transformMode === "level"
                      ? "bg-cyan-500/20 text-cyan-100"
                      : "bg-slate-800 text-slate-300"
                  }`}
                >
                  Raw Level
                </button>
                {(["3Y", "5Y", "10Y", "MAX"] as const).map((rw) => (
                  <button
                    key={rw}
                    onClick={() => setRangeWindow(rw)}
                    className={`rounded px-2 py-1 font-mono text-xs ${
                      rangeWindow === rw ? "bg-slate-700 text-white" : "text-slate-300"
                    }`}
                  >
                    {rw}
                  </button>
                ))}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-800 bg-slate-900/30 p-3">
              <span className="text-xs font-semibold text-slate-400">Indicator:</span>
              {themeOverlay.codes.map((code) => {
                const meta = catalog?.indicators.find((i) => i.code === code);
                return (
                  <button
                    key={code}
                    onClick={() => setThemeIndicator(code)}
                    className={`rounded px-2.5 py-1 text-xs ${
                      themeIndicator === code
                        ? "bg-indigo-500/25 text-indigo-200 ring-1 ring-indigo-400/50"
                        : "bg-slate-900 text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {meta?.shortName ?? code}
                  </button>
                );
              })}
            </div>

            <div className="space-y-2 rounded-xl border border-slate-800 bg-slate-900/30 p-3">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="mr-1 text-xs font-semibold text-slate-400">Quick Baskets:</span>
                {Object.entries(THEME_BASKETS).map(([bKey, b]) => (
                  <button
                    key={bKey}
                    onClick={() => setComparedIsos(b.isos)}
                    className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-slate-300 hover:border-cyan-500/50 hover:text-cyan-200"
                  >
                    {b.label}
                  </button>
                ))}
                <button
                  onClick={() => setComparedIsos([])}
                  className="rounded border border-slate-800 px-2 py-0.5 text-[11px] text-slate-500 hover:text-slate-300"
                >
                  Clear
                </button>
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="mr-1 text-xs font-semibold text-slate-400">Compare Economies:</span>
                {activeCountries.map((c) => {
                  const on = comparedIsos.includes(c.iso3);
                  return (
                    <button
                      key={c.iso3}
                      onClick={() =>
                        setComparedIsos((prev) =>
                          prev.includes(c.iso3)
                            ? prev.filter((x) => x !== c.iso3)
                            : [...prev, c.iso3],
                        )
                      }
                      className={`rounded px-2 py-0.5 font-mono text-xs ${
                        on
                          ? "bg-cyan-500/25 text-cyan-200 ring-1 ring-cyan-500/50"
                          : "bg-slate-900 text-slate-500 hover:text-slate-300"
                      }`}
                    >
                      {c.iso3}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
              <TimeSeriesChart
                title={`${catalog?.indicators.find((i) => i.code === themeIndicator)?.name ?? themeIndicator} — Cross-Country Comparison`}
                subtitle={`${themeShard?.categoryLabel ?? ""} · ${themeOverlay.lines.length} economies overlaid`}
                unitLabel={themeOverlay.unit}
                lines={themeOverlay.lines}
                height={430}
              />
            </div>
          </section>
        )}

        {/* 3B. SOVEREIGN YIELD CURVE STUDIO */}
        {tab === "yield_curves" && (
          <section className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/50 p-3">
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  onClick={() => setYcMode("cross_country")}
                  className={`rounded-md px-3 py-1 text-xs font-medium ${
                    ycMode === "cross_country"
                      ? "bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40"
                      : "text-slate-400 hover:bg-slate-800"
                  }`}
                >
                  Cross-Country Curve Overlay
                </button>
                <button
                  onClick={() => setYcMode("replay")}
                  className={`rounded-md px-3 py-1 text-xs font-medium ${
                    ycMode === "replay"
                      ? "bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40"
                      : "text-slate-400 hover:bg-slate-800"
                  }`}
                >
                  Historical Replay & Forward Curve
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  onClick={() => setYcType("NOMINAL_ZERO")}
                  className={`rounded px-2.5 py-1 text-xs font-medium ${
                    ycType === "NOMINAL_ZERO"
                      ? "bg-indigo-500/25 text-indigo-200 ring-1 ring-indigo-500/50"
                      : "bg-slate-900 text-slate-400"
                  }`}
                >
                  Nominal Zero-Coupon ({yieldCurves.filter((c) => c.curveType === "NOMINAL_ZERO").length})
                </button>
                <button
                  onClick={() => setYcType("REAL_ZERO")}
                  className={`rounded px-2.5 py-1 text-xs font-medium ${
                    ycType === "REAL_ZERO"
                      ? "bg-indigo-500/25 text-indigo-200 ring-1 ring-indigo-500/50"
                      : "bg-slate-900 text-slate-400"
                  }`}
                >
                  Real / TIPS Zero-Coupon ({yieldCurves.filter((c) => c.curveType === "REAL_ZERO").length})
                </button>
              </div>
            </div>

            {ycMode === "cross_country" ? (
              <div className="space-y-3">
                <div className="flex flex-wrap items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-900/30 p-3">
                  <span className="mr-1 text-xs font-semibold text-slate-400">Curves:</span>
                  {filteredCurves.map((c) => {
                    const on = ycSelectedIsos.includes(c.countryIso);
                    return (
                      <button
                        key={`${c.countryIso}-${c.curveType}`}
                        onClick={() =>
                          setYcSelectedIsos((prev) =>
                            prev.includes(c.countryIso)
                              ? prev.filter((x) => x !== c.countryIso)
                              : [...prev, c.countryIso],
                          )
                        }
                        className={`rounded px-2.5 py-1 font-mono text-xs ${
                          on
                            ? "bg-cyan-500/25 text-cyan-200 ring-1 ring-cyan-500/50"
                            : "bg-slate-900 text-slate-500 hover:text-slate-300"
                        }`}
                      >
                        {c.countryIso} · {c.countryName}
                      </button>
                    );
                  })}
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
                  <YieldCurveChart
                    title={
                      ycType === "NOMINAL_ZERO"
                        ? "G10 Sovereign Zero-Coupon Yield Curves (Nominal, Proportional 0–30Y Axis)"
                        : "Official Real / TIPS Zero-Coupon Yield Curves (US FRB & UK BoE)"
                    }
                    subtitle="Official Central Bank Zero-Coupon curves (FRB GSW, ECB YC, Bundesbank BBSIS, BoE GLC, RBA F17, SNB) + EconWatch NSS fits (France OAT, Japan JGB, Canada, Norway)"
                    lines={ycCrossLines}
                    height={430}
                  />
                </div>
              </div>
            ) : (
              <div className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900/30 p-3">
                  <div className="flex flex-wrap items-center gap-1.5">
                    {filteredCurves.map((c) => (
                      <button
                        key={c.countryIso}
                        onClick={() => setYcReplayIso(c.countryIso)}
                        className={`rounded px-2.5 py-1 font-mono text-xs ${
                          ycReplayEntry?.countryIso === c.countryIso
                            ? "bg-cyan-500/25 text-cyan-200 ring-1 ring-cyan-500/50"
                            : "bg-slate-900 text-slate-400 hover:text-slate-200"
                        }`}
                      >
                        {c.countryIso} · {c.countryName}
                      </button>
                    ))}
                  </div>
                  <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-300">
                    <input
                      type="checkbox"
                      checked={ycShowForward}
                      onChange={(e) => setYcShowForward(e.target.checked)}
                      className="rounded border-slate-700 bg-slate-950"
                    />
                    Show Instantaneous Forward Curve
                  </label>
                </div>

                {ycReplayEntry && (
                  <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
                    <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 lg:col-span-7">
                      <YieldCurveChart
                        title={`${ycReplayEntry.countryName} — Historical Curve Replay`}
                        subtitle={`Provider: ${ycReplayEntry.provider} · Svensson Source: ${ycReplayEntry.latestMetrics?.paramSource ?? "—"} · Latest: ${ycReplayEntry.latestDate}`}
                        lines={ycReplayLines}
                        height={390}
                      />
                    </div>
                    <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 lg:col-span-5">
                      <TimeSeriesChart
                        title={`${ycReplayEntry.countryIso} 2s10s Curve Slope History`}
                        subtitle="10Y minus 2Y Sovereign Yield Spread (basis points)"
                        unitLabel="bps"
                        lines={ycHistorySlopeLines}
                        height={390}
                      />
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* Sovereign Curve Metrics & Svensson Parameters Matrix */}
            <div className="overflow-x-auto rounded-xl border border-slate-700/80 bg-slate-900">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-700 bg-slate-900 text-[11px] text-slate-300">
                  <tr>
                    <th className="sticky left-0 z-10 border-r border-slate-700/80 bg-slate-900 px-3 py-2.5">
                      Economy
                    </th>
                    <th className="px-3 py-2.5">Source & Svensson Weights</th>
                    <th className="px-3 py-2.5">As-Of</th>
                    <th className="px-2.5 py-2.5 text-right">2Y</th>
                    <th className="px-2.5 py-2.5 text-right">5Y</th>
                    <th className="px-2.5 py-2.5 text-right">10Y</th>
                    <th className="px-2.5 py-2.5 text-right">30Y</th>
                    <th className="px-2.5 py-2.5 text-right">2s10s</th>
                    <th className="px-2.5 py-2.5 text-right">5s30s</th>
                    <th className="px-2.5 py-2.5 text-right">2s5s10s</th>
                    <th className="px-2.5 py-2.5 text-right">3M C+R (10Y)</th>
                    <th className="px-3 py-2.5 text-right">Svensson β0 / β1 (RMSE)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 font-mono">
                  {filteredCurves.map((c) => {
                    const m = c.latestMetrics;
                    const isOfficialSvensson = m?.paramSource === "OFFICIAL_CENTRAL_BANK";
                    const isOfficialZero =
                      c.snapshots[0]?.sourceMethod === "OFFICIAL_ZERO_COUPON";
                    return (
                      <tr
                        key={`${c.countryIso}-${c.curveType}`}
                        onClick={() => {
                          setYcReplayIso(c.countryIso);
                          setYcMode("replay");
                        }}
                        className="cursor-pointer hover:bg-slate-800/60"
                      >
                        <td className="sticky left-0 z-10 border-r border-slate-800 bg-slate-900 px-3 py-2 font-sans font-semibold text-cyan-300 whitespace-nowrap">
                          {c.countryIso}
                          <span className="hidden font-normal text-slate-200 sm:inline">
                            {" "}
                            {c.countryName}
                          </span>
                        </td>
                        <td className="px-3 py-2 font-sans whitespace-nowrap">
                          <span className="text-slate-100">{c.provider}</span>{" "}
                          <span
                            className={`ml-1 rounded px-1.5 py-0.5 font-mono text-[11px] ${
                              isOfficialSvensson
                                ? "bg-emerald-500/20 text-emerald-200"
                                : isOfficialZero
                                  ? "bg-cyan-500/20 text-cyan-200"
                                  : "bg-indigo-500/20 text-indigo-200"
                            }`}
                          >
                            {isOfficialSvensson
                              ? "OFFICIAL CB SVENSSON"
                              : isOfficialZero
                                ? "OFFICIAL ZERO-COUPON"
                                : "NSS FITTED"}
                          </span>
                        </td>
                        <td className="px-3 py-2 text-slate-400">{c.latestDate}</td>
                        <td className="px-2.5 py-2 text-right">{formatVal(m?.y02)}</td>
                        <td className="px-2.5 py-2 text-right">{formatVal(m?.y05)}</td>
                        <td className="px-2.5 py-2 text-right font-semibold text-white">
                          {formatVal(m?.y10)}
                        </td>
                        <td className="px-2.5 py-2 text-right">{formatVal(m?.y30)}</td>
                        <td
                          className={`px-2.5 py-2 text-right ${
                            (m?.slope2s10sBps ?? 0) < 0 ? "text-rose-400" : "text-emerald-400"
                          }`}
                        >
                          {m?.slope2s10sBps !== null && m?.slope2s10sBps !== undefined
                            ? `${m.slope2s10sBps > 0 ? "+" : ""}${m.slope2s10sBps.toFixed(0)}bp`
                            : "—"}
                        </td>
                        <td className="px-2.5 py-2 text-right text-slate-300">
                          {m?.slope5s30sBps !== null && m?.slope5s30sBps !== undefined
                            ? `${m.slope5s30sBps > 0 ? "+" : ""}${m.slope5s30sBps.toFixed(0)}bp`
                            : "—"}
                        </td>
                        <td className="px-2.5 py-2 text-right text-slate-400">
                          {m?.fly2s5s10sBps !== null && m?.fly2s5s10sBps !== undefined
                            ? `${m.fly2s5s10sBps.toFixed(0)}bp`
                            : "—"}
                        </td>
                        <td className="px-2.5 py-2 text-right text-cyan-300">
                          {m?.carryRoll3m10yBps !== null && m?.carryRoll3m10yBps !== undefined
                            ? `${m.carryRoll3m10yBps > 0 ? "+" : ""}${m.carryRoll3m10yBps.toFixed(1)}bp`
                            : "—"}
                        </td>
                        <td className="px-3 py-2 text-right text-[11px] text-slate-400">
                          {m?.beta0 !== null && m?.beta0 !== undefined
                            ? `${m.beta0.toFixed(2)} / ${m.beta1?.toFixed(2)} (${m.fitRmseBps?.toFixed(1) ?? "0.0"}bp)`
                            : "—"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {/* 4. GROUPED BY RELEASE DATE */}
        {tab === "releases" && (
          <section className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-700/80 bg-slate-900 p-3">
              <div className="flex w-full flex-wrap items-center gap-2 sm:w-auto">
                <input
                  type="text"
                  value={releaseSearch}
                  onChange={(e) => setReleaseSearch(e.target.value)}
                  placeholder="Filter by country or indicator (e.g. USA, CPI, GDP)..."
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100 placeholder:text-slate-400 focus:border-cyan-500 focus:outline-none sm:w-72"
                />
                <select
                  value={releaseTheme}
                  onChange={(e) => setReleaseTheme(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 sm:w-auto"
                >
                  <option value="ALL">All 7 Themes</option>
                  {catalog?.themes.map((th) => (
                    <option key={th.code} value={th.code}>
                      {th.label}
                    </option>
                  ))}
                </select>
              </div>
              <span className="text-xs text-slate-400">
                Showing {filteredReleases.length} latest canonical releases · Click any row to open chart
              </span>
            </div>

            <div className="overflow-x-auto rounded-xl border border-slate-700/80 bg-slate-900">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-700 bg-slate-900 text-[11px] text-slate-300">
                  {releaseTable.getHeaderGroups().map((hg) => (
                    <tr key={hg.id}>
                      {hg.headers.map((header, idx) => (
                        <th
                          key={header.id}
                          onClick={header.column.getToggleSortingHandler()}
                          className={`cursor-pointer px-3 py-2.5 font-semibold select-none hover:text-cyan-300 ${
                            idx === 0
                              ? "sticky left-0 z-10 border-r border-slate-700/80 bg-slate-900"
                              : ""
                          }`}
                        >
                          {flexRender(header.column.columnDef.header, header.getContext())}
                          {{ asc: " ▲", desc: " ▼" }[header.column.getIsSorted() as string] ?? ""}
                        </th>
                      ))}
                    </tr>
                  ))}
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {releaseTable.getRowModel().rows.slice(0, 200).map((row) => (
                    <tr
                      key={row.id}
                      onClick={() =>
                        jumpToSeries(row.original.countryIso, row.original.indicatorCode)
                      }
                      className="cursor-pointer hover:bg-slate-800/70"
                    >
                      {row.getVisibleCells().map((cell, idx) => (
                        <td
                          key={cell.id}
                          className={`px-3 py-2 whitespace-nowrap ${
                            idx === 0
                              ? "sticky left-0 z-10 border-r border-slate-800 bg-slate-900"
                              : ""
                          }`}
                        >
                          {flexRender(cell.column.columnDef.cell, cell.getContext())}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {/* 1B. SINCE-DATE THEME CHANGE HEATMAP */}
        {tab === "changes" && (
          <ChangeHeatmap
            shard={changeTracker}
            themes={catalog?.themes ?? []}
            countries={catalog?.countries ?? []}
            onJumpToSeries={jumpToSeries}
          />
        )}

        {/* 4B. FX FAIR VALUE STUDIO */}
        {tab === "fx" && <FxValuationStudio shard={fxValuation} />}

        {/* 5. MULTI-MODEL FORECAST CENTER & FAN-CHART STUDIO */}
        {tab === "forecasts" && (
          <ForecastStudio shard={forecastsShard} countries={catalog?.countries ?? []} />
        )}

        {/* 6. DATA HYGIENE & ETL TELEMETRY CONSOLE */}
        {tab === "health" && (
          <section className="space-y-6">
            {/* Ingestion Runs Ledger */}
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
                <h3 className="text-sm font-semibold text-white">Recent ETL Ingestion Runs</h3>
                <div className="mt-3 overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-slate-800 text-[11px] text-slate-400">
                      <tr>
                        <th className="py-2">Provider</th>
                        <th className="py-2">Status</th>
                        <th className="py-2">Series (OK/Try)</th>
                        <th className="py-2">Rows</th>
                        <th className="py-2">HTTP</th>
                        <th className="py-2">Time</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60 font-mono">
                      {health?.recentRuns.map((r) => (
                        <tr key={r.runId}>
                          <td className="py-1.5 font-semibold text-cyan-300">{r.provider}</td>
                          <td className="py-1.5">
                            <span
                              className={`rounded px-1.5 py-0.5 text-[10px] ${
                                r.status === "SUCCESS"
                                  ? "bg-emerald-950 text-emerald-300"
                                  : "bg-amber-950 text-amber-300"
                              }`}
                            >
                              {r.status}
                            </span>
                          </td>
                          <td className="py-1.5 text-slate-300">
                            {r.seriesSucceeded}/{r.seriesAttempted}
                          </td>
                          <td className="py-1.5 text-slate-300">
                            {r.rowsInserted.toLocaleString()}
                          </td>
                          <td className="py-1.5 text-slate-400">{r.httpRequestsCount}</td>
                          <td className="py-1.5 text-slate-400">
                            {(r.durationMs / 1000).toFixed(1)}s
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Automated Hygiene Flags */}
              <div className="rounded-xl border border-slate-700/80 bg-slate-900 p-4">
                <div className="flex items-center justify-between">
                  <h3 className="flex items-center gap-1.5 text-sm font-semibold text-white">
                    <AlertTriangle className="h-4 w-4 text-amber-400" />
                    Active Data Hygiene Flags ({health?.flags.length ?? 0})
                  </h3>
                </div>
                <div className="mt-3 max-h-80 overflow-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-slate-800 text-[11px] text-slate-400">
                      <tr>
                        <th className="py-2">Severity</th>
                        <th className="py-2">Check</th>
                        <th className="py-2">Series</th>
                        <th className="py-2">Details</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60">
                      {health?.flags.slice(0, 50).map((fl) => (
                        <tr key={fl.flagId}>
                          <td className="py-1.5 pr-2 font-mono text-[10px]">
                            <span
                              className={`rounded px-1.5 py-0.5 ${
                                fl.severity === "CRITICAL_QUARANTINE"
                                  ? "bg-rose-950 text-rose-300"
                                  : "bg-amber-950 text-amber-300"
                              }`}
                            >
                              {fl.severity}
                            </span>
                          </td>
                          <td className="py-1.5 pr-2 font-mono text-[11px] text-slate-300">
                            {fl.checkType}
                          </td>
                          <td className="py-1.5 pr-2 font-mono text-xs text-cyan-300">
                            {fl.canonicalId}
                          </td>
                          <td className="py-1.5 text-[11px] text-slate-400">{fl.details}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}
