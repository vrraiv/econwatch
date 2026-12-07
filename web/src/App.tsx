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
  Download,
  Globe,
  Layers,
  ShieldCheck,
  TrendingUp,
} from "lucide-react";
import { api } from "./api";
import { TimeSeriesChart, type PlotLine } from "./components/TimeSeriesChart";
import type {
  Catalog,
  EconomyShard,
  ForecastRecord,
  HeatmapCell,
  Manifest,
  QualityHealthShard,
  ReleaseEvent,
  SeriesDetail,
  ThemeShard,
} from "./types";

type WorkspaceTab = "heatmap" | "economy" | "theme" | "releases" | "forecasts_health";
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
  if (z === null || z === undefined) return "bg-slate-900 text-slate-400 border-slate-800";
  const absZ = Math.abs(z);
  if (absZ < 0.5) return "bg-slate-900/90 text-slate-200 border-slate-800";

  if (higherIsExpansionary === null) {
    return z > 0
      ? "bg-cyan-950/70 text-cyan-200 border-cyan-800/60"
      : "bg-indigo-950/70 text-indigo-200 border-indigo-800/60";
  }

  const favorable = higherIsExpansionary ? z > 0 : z < 0;
  if (favorable) {
    return absZ > 1.5
      ? "bg-emerald-950/80 text-emerald-200 border-emerald-700/70"
      : "bg-emerald-950/45 text-emerald-300 border-emerald-800/50";
  }
  return absZ > 1.5
    ? "bg-rose-950/80 text-rose-200 border-rose-700/70"
    : "bg-amber-950/55 text-amber-200 border-amber-800/50";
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

  // Forecasts & Hygiene state
  const [forecasts, setForecasts] = useState<ForecastRecord[]>([]);
  const [health, setHealth] = useState<QualityHealthShard | null>(null);
  const [heatmapTheme, setHeatmapTheme] = useState<string>("HEADLINE");
  const [tierFilter, setTierFilter] = useState<TierFilter>("ALL");
  const [regionFilter, setRegionFilter] = useState<RegionFilter>("ALL");
  const [countrySearch, setCountrySearch] = useState<string>("");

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
    if (tab === "releases" && releases.length === 0) {
      api
        .getReleases()
        .then((r) => setReleases(r.events))
        .catch(() => setReleases([]));
    }
    if (tab === "forecasts_health") {
      api
        .getForecasts()
        .then((f) => setForecasts(f.forecasts))
        .catch(() => setForecasts([]));
      api
        .getHealth()
        .then((h) => setHealth(h))
        .catch(() => setHealth(null));
    }
  }, [tab, releases.length]);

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
          <span className="font-semibold text-cyan-300">
            {info.getValue()}{" "}
            <span className="font-normal text-slate-400">({info.row.original.countryName})</span>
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
          <span className="font-mono text-xs text-slate-500">{info.getValue() ?? "—"}</span>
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
      <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-slate-950/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-cyan-500/40 bg-cyan-500/10 text-cyan-400">
              <Activity className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-base font-bold tracking-tight text-white">ECONWATCH</span>
                <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-cyan-300">
                  STATIC EDGE v1
                </span>
              </div>
              <p className="text-[11px] text-slate-400">
                {manifest
                  ? `${manifest.activeEconomiesCount} Active Economies (${manifest.totalCountriesRegistered} Registered) · ${manifest.activeCanonicalSeriesCount} Live Series · Built ${manifest.builtAt.slice(0, 16).replace("T", " ")} UTC`
                  : "Loading local static warehouse shards..."}
              </p>
            </div>
          </div>

          <nav className="flex flex-wrap items-center gap-1.5">
            {(
              [
                ["heatmap", "Regime Matrix", Globe],
                ["economy", "By Economy", TrendingUp],
                ["theme", "By Theme", Layers],
                ["releases", "By Release Date", Calendar],
                ["forecasts_health", "Forecasts & Hygiene", ShieldCheck],
              ] as const
            ).map(([key, label, Icon]) => {
              const active = tab === key;
              return (
                <button
                  key={key}
                  onClick={() => setTab(key)}
                  className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                    active
                      ? "bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/50"
                      : "text-slate-400 hover:bg-slate-900 hover:text-slate-200"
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

      <main className="mx-auto max-w-[1600px] p-4">
        {/* 1. GLOBAL REGIME HEATMAP */}
        {tab === "heatmap" && (
          <section className="space-y-4">
            <div className="space-y-2.5 rounded-xl border border-slate-800 bg-slate-900/50 p-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    onClick={() => setHeatmapTheme("HEADLINE")}
                    className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                      heatmapTheme === "HEADLINE"
                        ? "bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40"
                        : "text-slate-400 hover:bg-slate-800"
                    }`}
                  >
                    Headline Core (12)
                  </button>
                  <button
                    onClick={() => setHeatmapTheme("GDP_BREAKDOWN")}
                    className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                      heatmapTheme === "GDP_BREAKDOWN"
                        ? "bg-indigo-500/25 text-indigo-200 ring-1 ring-indigo-500/50"
                        : "text-slate-400 hover:bg-slate-800"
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
                          ? "bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40"
                          : "text-slate-400 hover:bg-slate-800"
                      }`}
                    >
                      {th.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-2.5">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-[11px] font-semibold text-slate-500">Tier:</span>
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
                      className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                        tierFilter === tKey
                          ? "bg-slate-700 text-white"
                          : "bg-slate-950 text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      {tLbl}
                    </button>
                  ))}

                  <span className="ml-2 text-[11px] font-semibold text-slate-500">Region:</span>
                  {(["ALL", "Americas", "Europe", "Asia-Pacific", "EMEA"] as const).map((reg) => (
                    <button
                      key={reg}
                      onClick={() => setRegionFilter(reg)}
                      className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                        regionFilter === reg
                          ? "bg-slate-700 text-white"
                          : "bg-slate-950 text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      {reg === "ALL" ? "All" : reg}
                    </button>
                  ))}
                </div>

                <div className="flex items-center gap-2">
                  <input
                    type="text"
                    value={countrySearch}
                    onChange={(e) => setCountrySearch(e.target.value)}
                    placeholder="Search economy (e.g. TWN, BRA)..."
                    className="w-52 rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-500 focus:outline-none"
                  />
                  <span className="text-[11px] text-slate-400">
                    Showing {filteredCountries.length} economies
                  </span>
                </div>
              </div>
            </div>

            <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/40">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 bg-slate-900/90 text-[11px] text-slate-400">
                    <th className="sticky left-0 z-10 bg-slate-900 px-3 py-2.5 font-semibold text-slate-200">
                      Economy
                    </th>
                    {heatmapMatrix.cols.map((col) => (
                      <th key={col.code} className="min-w-[114px] px-2.5 py-2.5 font-medium">
                        <div className="text-slate-200">{col.shortName}</div>
                        <div className="font-mono text-[10px] text-slate-500">
                          {col.defaultFrequency} · {col.defaultTransform}
                        </div>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {filteredCountries.map((c) => (
                    <tr key={c.iso3} className="hover:bg-slate-900/60">
                      <td className="sticky left-0 z-10 bg-slate-950/95 px-3 py-2 font-medium whitespace-nowrap">
                        <button
                          onClick={() => {
                            setSelectedIso(c.iso3);
                            setTab("economy");
                          }}
                          className="text-left hover:text-cyan-300"
                        >
                          <span className="font-mono font-bold text-cyan-400">{c.iso3}</span>{" "}
                          <span className="text-slate-300">{c.name}</span>
                          <span className="ml-1.5 font-mono text-[10px] text-slate-500">
                            ({c.activeSeriesCount})
                          </span>
                        </button>
                      </td>
                      {heatmapMatrix.cols.map((col) => {
                        const cell = heatmapMatrix.byKey.get(`${c.iso3}:${col.code}`);
                        if (!cell) {
                          return (
                            <td key={col.code} className="px-2.5 py-2 text-center text-slate-700">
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
                                <span className="font-mono text-[10px] opacity-75">
                                  {cell.zscore5y !== null
                                    ? `${cell.zscore5y >= 0 ? "+" : ""}${cell.zscore5y.toFixed(1)}σ`
                                    : ""}
                                </span>
                              </div>
                              <div className="mt-0.5 flex justify-between text-[10px] opacity-70">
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

        {/* 2. GROUPED BY ECONOMY */}
        {tab === "economy" && (
          <section className="space-y-4">
            <div className="space-y-2 rounded-xl border border-slate-800 bg-slate-900/50 p-2.5">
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
                      className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                        tierFilter === tKey
                          ? "bg-slate-700 text-white"
                          : "bg-slate-950 text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      {tLbl}
                    </button>
                  ))}
                  {(["ALL", "Americas", "Europe", "Asia-Pacific", "EMEA"] as const).map((reg) => (
                    <button
                      key={reg}
                      onClick={() => setRegionFilter(reg)}
                      className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                        regionFilter === reg
                          ? "bg-indigo-500/25 text-indigo-200"
                          : "bg-slate-950 text-slate-400 hover:text-slate-200"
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
                  className="w-44 rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-500 focus:outline-none"
                />
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                {filteredCountries.map((c) => (
                  <button
                    key={c.iso3}
                    onClick={() => setSelectedIso(c.iso3)}
                    className={`rounded-md px-2 py-1 text-xs font-medium transition ${
                      selectedIso === c.iso3
                        ? "bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/50"
                        : "text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                    }`}
                  >
                    <span className="font-mono font-semibold">{c.iso3}</span> · {c.name}
                  </button>
                ))}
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

                <div className="max-h-[620px] divide-y divide-slate-800/70 overflow-y-auto rounded-xl border border-slate-800 bg-slate-900/40">
                  {activeEconomySeriesList.map((s) => {
                    const selected = s.indicatorCode === focusedSeries?.indicatorCode;
                    return (
                      <button
                        key={s.canonicalId}
                        onClick={() => setSelectedIndicatorCode(s.indicatorCode)}
                        className={`flex w-full items-center justify-between px-3 py-2.5 text-left transition ${
                          selected ? "bg-cyan-500/15" : "hover:bg-slate-900"
                        }`}
                      >
                        <div>
                          <div className="text-xs font-medium text-slate-100">
                            {s.indicatorName}
                          </div>
                          <div className="text-[11px] text-slate-500">
                            {s.categoryLabel} · {s.frequency} · {s.provider}
                          </div>
                        </div>
                        <div className="text-right">
                          <div className="font-mono text-xs font-semibold text-cyan-300">
                            {formatVal(s.latestValue)}{" "}
                            <span className="text-[10px] font-normal text-slate-400">
                              {s.displayUnit}
                            </span>
                          </div>
                          <div className="font-mono text-[10px] text-slate-500">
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
                  <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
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

                      <div className="flex items-center gap-1.5">
                        {(["3Y", "5Y", "10Y", "MAX"] as const).map((rw) => (
                          <button
                            key={rw}
                            onClick={() => setRangeWindow(rw)}
                            className={`rounded px-2 py-1 font-mono text-xs ${
                              rangeWindow === rw
                                ? "bg-slate-700 text-white"
                                : "text-slate-400 hover:bg-slate-800"
                            }`}
                          >
                            {rw}
                          </button>
                        ))}
                        <button
                          onClick={() => exportSeriesCsv(focusedSeries)}
                          className="ml-2 flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-300 hover:border-cyan-500/50 hover:text-cyan-200"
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
                  <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-4">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-cyan-300">
                      ALFRED Point-in-Time Vintage Revisions ({focusedSeries.canonicalId})
                    </h3>
                    <div className="mt-2 max-h-48 overflow-y-auto text-xs">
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

              <div className="flex items-center gap-1.5">
                <button
                  onClick={() => setTransformMode("default")}
                  className={`rounded px-2.5 py-1 text-xs ${
                    transformMode !== "level"
                      ? "bg-cyan-500/20 text-cyan-200"
                      : "bg-slate-900 text-slate-400"
                  }`}
                >
                  Standardized Growth / Rate
                </button>
                <button
                  onClick={() => setTransformMode("level")}
                  className={`rounded px-2.5 py-1 text-xs ${
                    transformMode === "level"
                      ? "bg-cyan-500/20 text-cyan-200"
                      : "bg-slate-900 text-slate-400"
                  }`}
                >
                  Raw Level
                </button>
                {(["3Y", "5Y", "10Y", "MAX"] as const).map((rw) => (
                  <button
                    key={rw}
                    onClick={() => setRangeWindow(rw)}
                    className={`rounded px-2 py-1 font-mono text-xs ${
                      rangeWindow === rw ? "bg-slate-700 text-white" : "text-slate-400"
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

        {/* 4. GROUPED BY RELEASE DATE */}
        {tab === "releases" && (
          <section className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/50 p-3">
              <div className="flex flex-wrap items-center gap-2">
                <input
                  type="text"
                  value={releaseSearch}
                  onChange={(e) => setReleaseSearch(e.target.value)}
                  placeholder="Filter by country or indicator (e.g. USA, CPI, GDP)..."
                  className="w-72 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-500 focus:outline-none"
                />
                <select
                  value={releaseTheme}
                  onChange={(e) => setReleaseTheme(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200"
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

            <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/40">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 bg-slate-900/90 text-[11px] text-slate-400">
                  {releaseTable.getHeaderGroups().map((hg) => (
                    <tr key={hg.id}>
                      {hg.headers.map((header) => (
                        <th
                          key={header.id}
                          onClick={header.column.getToggleSortingHandler()}
                          className="cursor-pointer px-3 py-2.5 font-semibold select-none hover:text-cyan-300"
                        >
                          {flexRender(header.column.columnDef.header, header.getContext())}
                          {{ asc: " ▲", desc: " ▼" }[header.column.getIsSorted() as string] ?? ""}
                        </th>
                      ))}
                    </tr>
                  ))}
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {releaseTable.getRowModel().rows.slice(0, 200).map((row) => (
                    <tr
                      key={row.id}
                      onClick={() =>
                        jumpToSeries(row.original.countryIso, row.original.indicatorCode)
                      }
                      className="cursor-pointer hover:bg-slate-800/60"
                    >
                      {row.getVisibleCells().map((cell) => (
                        <td key={cell.id} className="px-3 py-2 whitespace-nowrap">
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

        {/* 5. FORECAST MATRICES & DATA HYGIENE CONSOLE */}
        {tab === "forecasts_health" && (
          <section className="space-y-6">
            {/* Multi-Model Forecast Tables Panel */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="text-sm font-semibold text-white">
                    Multi-Model & Multi-Horizon Forecast Matrices
                  </h2>
                  <p className="text-xs text-slate-400">
                    Dedicated schema slots for Nowcasting (DFM / Bridge-MIDAS), Macro BVAR (Q1–Q8),
                    and Sovereign Yield Curve NSS Factor VAR
                  </p>
                </div>
                <span className="rounded bg-indigo-500/15 px-2.5 py-1 font-mono text-xs text-indigo-300">
                  {forecasts.length} Active Projections
                </span>
              </div>

              {forecasts.length === 0 ? (
                <div className="mt-4 rounded-lg border border-slate-800 bg-slate-950/70 p-4 text-xs text-slate-400">
                  Warehouse table <code className="text-cyan-300">forecasts</code> and static shard{" "}
                  <code className="text-cyan-300">/data/v1/forecasts/matrix_latest.json</code> are
                  online and wired. Phase 4 populates G10 pilot projections across{" "}
                  <strong className="text-slate-200">DFM_NOWCAST</strong>,{" "}
                  <strong className="text-slate-200">BRIDGE_MIDAS</strong>,{" "}
                  <strong className="text-slate-200">BVAR_MINNESOTA</strong>, and{" "}
                  <strong className="text-slate-200">NSS_VAR</strong>.
                </div>
              ) : (
                <div className="mt-3 overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-slate-800 text-slate-400">
                      <tr>
                        <th className="py-2">Series</th>
                        <th className="py-2">Model Family</th>
                        <th className="py-2">Model ID</th>
                        <th className="py-2">Target Period</th>
                        <th className="py-2">Point (q50)</th>
                        <th className="py-2">80% Band [q10, q90]</th>
                        <th className="py-2">RMSE vs AR</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60 font-mono">
                      {forecasts.map((f, i) => (
                        <tr key={`${f.canonicalId}-${f.modelId}-${f.targetPeriod}-${i}`}>
                          <td className="py-1.5 text-cyan-300">{f.canonicalId}</td>
                          <td className="py-1.5 text-slate-300">{f.modelFamily}</td>
                          <td className="py-1.5 text-slate-400">{f.modelId}</td>
                          <td className="py-1.5">{f.targetPeriod}</td>
                          <td className="py-1.5 font-semibold text-white">
                            {formatVal(f.pointForecast)}
                          </td>
                          <td className="py-1.5 text-slate-400">
                            [{formatVal(f.q10)}, {formatVal(f.q90)}]
                          </td>
                          <td className="py-1.5 text-emerald-400">
                            {formatVal(f.rmseRatioVsAr, 3)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>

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
              <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
                <div className="flex items-center justify-between">
                  <h3 className="flex items-center gap-1.5 text-sm font-semibold text-white">
                    <AlertTriangle className="h-4 w-4 text-amber-400" />
                    Active Data Hygiene Flags ({health?.flags.length ?? 0})
                  </h3>
                </div>
                <div className="mt-3 max-h-80 overflow-y-auto">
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
