import { Fragment, useMemo, useRef, useState } from "react";
import {
  createColumnHelper,
  flexRender,
  getCoreRowModel,
  getSortedRowModel,
  type SortingState,
  useReactTable,
} from "@tanstack/react-table";
import { Award, BarChart3, Clock, Download, Globe2, Layers, Sparkles, TrendingUp } from "lucide-react";
import type {
  BacktestMetricRecord,
  CountryMeta,
  ForecastRecord,
  ForecastsShard,
  WeoGdpRow,
  WindowAttributionBucket,
} from "../types";
import { FanChart, type FanPoint, type OverlayModelLine } from "./FanChart";

interface ForecastStudioProps {
  shard: ForecastsShard | null;
  countries: CountryMeta[];
}

type TableSubTab = "weo_gdp" | "nowcast" | "macro_matrix" | "yield_matrix" | "backtest";

const WEO_REGION_GROUPS: { title: string; isos: string[] }[] = [
  { title: "North America", isos: ["USA", "CAN", "MEX"] },
  {
    title: "Euro Area",
    isos: ["EA20", "DEU", "FRA", "ITA", "ESP", "NLD", "BEL", "AUT", "IRL", "FIN", "PRT"],
  },
  {
    title: "Other Advanced & Central Europe",
    isos: ["GBR", "CHE", "SWE", "NOR", "DNK", "POL", "CZE", "HUN", "ROU"],
  },
  {
    title: "Asia-Pacific Advanced",
    isos: ["JPN", "AUS", "NZL", "KOR", "SGP", "HKG", "TWN"],
  },
  {
    title: "Emerging Asia",
    isos: ["CHN", "IND", "IDN", "MYS", "THA", "PHL", "VNM"],
  },
  {
    title: "Latin America",
    isos: ["BRA", "CHL", "COL", "PER", "ARG"],
  },
  {
    title: "Middle East & Africa",
    isos: ["SAU", "ARE", "ISR", "TUR", "ZAF", "EGY", "NGA"],
  },
];

function exportWeoGdpCsv(rows: WeoGdpRow[], qHeaders: string[], qBasis: "yoy" | "saar") {
  const qSuffix = qBasis === "saar" ? "_saar" : "_yoy";
  const header = `country_iso,country_name,region,provider,latest_period,prior_year,current_year_est,next_year_fcst,${qHeaders.map((q) => `${q}${qSuffix}`).join(",")}\n`;
  const body = rows
    .map((r) => {
      const qArr = qBasis === "saar" && r.quartersSaar ? r.quartersSaar : r.quarters;
      return `${r.countryIso},"${r.countryName}",${r.region},${r.provider},${r.latestPeriod},${r.priorYearAvg ?? ""},${r.currentYearEst ?? ""},${r.nextYearFcst ?? ""},${qArr.map((q) => q.value ?? "").join(",")}`;
    })
    .join("\n");
  const blob = new Blob([header + body], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `econwatch_weo_gdp_${qBasis}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

const MODEL_META: Record<string, { label: string; short: string; color: string; badge: string }> = {
  ENSEMBLE_STACKED: {
    label: "Conformalized Stacked Ensemble",
    short: "Ensemble",
    color: "#22d3ee",
    badge: "bg-cyan-500/20 text-cyan-200 border-cyan-500/40",
  },
  BVAR_GLP_SV_GLOBAL: {
    label: "GLP-BVAR + COVID SV + Global",
    short: "GLP-BVAR",
    color: "#818cf8",
    badge: "bg-indigo-500/20 text-indigo-200 border-indigo-500/40",
  },
  LP_NONLINEAR: {
    label: "State-Dependent Nonlinear LP",
    short: "LP-Regime",
    color: "#fbbf24",
    badge: "bg-amber-500/20 text-amber-200 border-amber-500/40",
  },
  BOTTOM_UP_GDP: {
    label: "Bottom-Up GDP Expenditure Bridge",
    short: "Bottom-Up",
    color: "#34d399",
    badge: "bg-emerald-500/20 text-emerald-200 border-emerald-500/40",
  },
  DFM_NOWCAST: {
    label: "Dynamic Factor MQ Nowcaster",
    short: "DFM-MQ",
    color: "#f472b6",
    badge: "bg-pink-500/20 text-pink-200 border-pink-500/40",
  },
  DRA_MACRO_DNS: {
    label: "DRA Macro-Yield DNS Curve",
    short: "DRA-DNS",
    color: "#fb923c",
    badge: "bg-orange-500/20 text-orange-200 border-orange-500/40",
  },
  AR_BENCHMARK: {
    label: "Univariate AR(p) Benchmark",
    short: "AR(p)",
    color: "#94a3b8",
    badge: "bg-slate-800 text-slate-300 border-slate-700",
  },
  RW_YIELD: {
    label: "Random-Walk Yield Benchmark",
    short: "RW-Yield",
    color: "#38bdf8",
    badge: "bg-sky-500/15 text-sky-200 border-sky-500/40",
  },
};

const INDICATOR_META: Record<string, { label: string; unit: string; digits: number }> = {
  GDP_REAL: { label: "Real GDP (YoY)", unit: "% YoY", digits: 2 },
  GDP_REAL_QOQ_SAAR: { label: "Real GDP (QoQ SAAR)", unit: "% QoQ SAAR", digits: 2 },
  CPI_HEADLINE: { label: "Headline CPI (YoY)", unit: "% YoY", digits: 2 },
  CPI_CORE: { label: "Core CPI (YoY)", unit: "% YoY", digits: 2 },
  UNEMPLOYMENT_RATE: { label: "Unemployment Rate", unit: "%", digits: 2 },
  POLICY_RATE: { label: "Central Bank Policy Rate", unit: "%", digits: 2 },
  YIELD_02Y: { label: "2Y Sovereign Zero Yield", unit: "%", digits: 2 },
  YIELD_05Y: { label: "5Y Sovereign Zero Yield", unit: "%", digits: 2 },
  YIELD_10Y: { label: "10Y Sovereign Zero Yield", unit: "%", digits: 2 },
  YIELD_30Y: { label: "30Y Sovereign Zero Yield", unit: "%", digits: 2 },
  SLOPE_2S10S: { label: "2s10s Curve Slope", unit: "bps", digits: 0 },
};

const MACRO_INDICATORS = [
  "GDP_REAL",
  "GDP_REAL_QOQ_SAAR",
  "CPI_HEADLINE",
  "CPI_CORE",
  "UNEMPLOYMENT_RATE",
  "POLICY_RATE",
];
const YIELD_INDICATORS = ["POLICY_RATE", "YIELD_02Y", "YIELD_05Y", "YIELD_10Y", "YIELD_30Y", "SLOPE_2S10S"];
const MACRO_HORIZONS = [0, 1, 2, 3, 4, 6, 8];
const YIELD_HORIZONS = [1, 2, 4, 6, 8];

function fmt(v: number | null | undefined, digits = 2, suffix = ""): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return `${v.toFixed(digits)}${suffix}`;
}

function ratioClass(r: number | null | undefined): string {
  if (r === null || r === undefined) return "text-slate-400";
  if (r < 0.9) return "text-emerald-300 font-semibold";
  if (r < 1.0) return "text-emerald-400";
  if (r <= 1.15) return "text-amber-300";
  return "text-rose-400";
}

function exportForecastsCsv(rows: ForecastRecord[]) {
  const header =
    "country_iso,indicator_code,model_family,model_id,origin_date,target_period,horizon_q,point_forecast,q10,q25,q75,q90,rmse_ratio_vs_bench\n";
  const body = rows
    .map(
      (r) =>
        `${r.countryIso},${r.indicatorCode},${r.modelFamily},${r.modelId},${r.originDate},${r.targetPeriod},${r.horizonSteps},${r.pointForecast},${r.q10 ?? ""},${r.q25 ?? ""},${r.q75 ?? ""},${r.q90 ?? ""},${r.rmseRatioVsAr ?? ""}`,
    )
    .join("\n");
  const blob = new Blob([header + body], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "econwatch_g10_forecasts.csv";
  a.click();
  URL.revokeObjectURL(url);
}

const btCol = createColumnHelper<BacktestMetricRecord>();

export function ForecastStudio({ shard, countries }: ForecastStudioProps) {
  const forecasts = shard?.forecasts ?? [];
  const backtestMetrics = shard?.backtestMetrics ?? [];
  const actualHistory = shard?.actualHistory ?? {};

  const countryNameMap = useMemo(() => {
    const m = new Map<string, string>();
    for (const c of countries) m.set(c.iso3, c.name);
    return m;
  }, [countries]);

  const availableIsos = useMemo(() => {
    const s = Array.from(new Set(forecasts.map((f) => f.countryIso))).sort();
    if (s.includes("USA")) return ["USA", ...s.filter((x) => x !== "USA")];
    return s;
  }, [forecasts]);

  const availableIsoSet = useMemo(() => new Set(availableIsos), [availableIsos]);

  // Fan-Chart Studio focus state
  const fanCardRef = useRef<HTMLDivElement | null>(null);
  const [fanIso, setFanIso] = useState<string>("USA");
  const [fanIndicator, setFanIndicator] = useState<string>("GDP_REAL");
  const [fanPrimaryModel, setFanPrimaryModel] = useState<string>("ENSEMBLE_STACKED");
  const [fanOverlays, setFanOverlays] = useState<string[]>([
    "BVAR_GLP_SV_GLOBAL",
    "LP_NONLINEAR",
    "BOTTOM_UP_GDP",
    "AR_BENCHMARK",
  ]);
  const [attrWindow, setAttrWindow] = useState<"30d" | "45d" | "60d" | "90d">("45d");

  // Sub-table state
  const [subTab, setSubTab] = useState<TableSubTab>("weo_gdp");
  const [weoOnlyG10, setWeoOnlyG10] = useState<boolean>(false);
  const [weoQBasis, setWeoQBasis] = useState<"yoy" | "saar">("yoy");
  const [nowcastTarget, setNowcastTarget] = useState<
    "GDP_REAL" | "GDP_REAL_QOQ_SAAR" | "CPI_HEADLINE"
  >("GDP_REAL");
  const [nowcastHorizon, setNowcastHorizon] = useState<0 | 1>(0);

  const [macroMode, setMacroMode] = useState<"cross_country" | "model_compare">("cross_country");
  const [macroIndicator, setMacroIndicator] = useState<string>("GDP_REAL");
  const [macroModel, setMacroModel] = useState<string>("ENSEMBLE_STACKED");
  const [macroSingleIso, setMacroSingleIso] = useState<string>("USA");

  const [yieldMode, setYieldMode] = useState<"cross_country" | "curve_term">("cross_country");
  const [yieldIndicator, setYieldIndicator] = useState<string>("YIELD_10Y");
  const [yieldModel, setYieldModel] = useState<string>("ENSEMBLE_STACKED");
  const [yieldSingleIso, setYieldSingleIso] = useState<string>("USA");

  // Backtest leaderboard filters
  const [btIsoFilter, setBtIsoFilter] = useState<string>("ALL");
  const [btIndFilter, setBtIndFilter] = useState<string>("ALL");
  const [btHorizonFilter, setBtHorizonFilter] = useState<string>("ALL");
  const [btSorting, setBtSorting] = useState<SortingState>([
    { id: "rmseRatioVsBenchmark", desc: false },
  ]);

  const activeIso = availableIsos.includes(fanIso) ? fanIso : (availableIsos[0] ?? "USA");

  // Fast indexed lookup: `${iso}|${ind}|${model}|${h}` -> ForecastRecord
  const fcstIndex = useMemo(() => {
    const m = new Map<string, ForecastRecord>();
    for (const f of forecasts) {
      m.set(`${f.countryIso}|${f.indicatorCode}|${f.modelId}|${f.horizonSteps}`, f);
    }
    return m;
  }, [forecasts]);

  // Indicators available for focused economy
  const fanAvailableIndicators = useMemo(() => {
    const found = new Set(
      forecasts.filter((f) => f.countryIso === activeIso).map((f) => f.indicatorCode),
    );
    return Object.keys(INDICATOR_META).filter((k) => found.has(k));
  }, [forecasts, activeIso]);

  const activeFanIndicator = fanAvailableIndicators.includes(fanIndicator)
    ? fanIndicator
    : (fanAvailableIndicators[0] ?? "GDP_REAL");

  // Models available for (activeIso, activeFanIndicator)
  const fanAvailableModels = useMemo(() => {
    const order = [
      "ENSEMBLE_STACKED",
      "BVAR_GLP_SV_GLOBAL",
      "LP_NONLINEAR",
      "BOTTOM_UP_GDP",
      "DFM_NOWCAST",
      "DRA_MACRO_DNS",
      "AR_BENCHMARK",
      "RW_YIELD",
    ];
    const present = new Set(
      forecasts
        .filter((f) => f.countryIso === activeIso && f.indicatorCode === activeFanIndicator)
        .map((f) => f.modelId),
    );
    return order.filter((m) => present.has(m));
  }, [forecasts, activeIso, activeFanIndicator]);

  const activeFanModel = fanAvailableModels.includes(fanPrimaryModel)
    ? fanPrimaryModel
    : (fanAvailableModels[0] ?? "ENSEMBLE_STACKED");

  // Build Fan Chart data payload
  const fanPayload = useMemo(() => {
    const cid = `${activeIso}.${activeFanIndicator}`;
    const hist = actualHistory[cid];
    const matchingAll = forecasts.filter((f) => f.canonicalId === cid);
    const primRows = matchingAll
      .filter((f) => f.modelId === activeFanModel)
      .sort((a, b) => a.horizonSteps - b.horizonSteps);

    const primaryPoints: FanPoint[] = primRows.map((r) => ({
      period: r.targetPeriod,
      point: r.pointForecast,
      q10: r.q10,
      q25: r.q25,
      q75: r.q75,
      q90: r.q90,
    }));

    const overlayLines: OverlayModelLine[] = fanOverlays
      .filter((m) => m !== activeFanModel && fanAvailableModels.includes(m))
      .map((m) => {
        const pts = matchingAll
          .filter((f) => f.modelId === m)
          .sort((a, b) => a.horizonSteps - b.horizonSteps)
          .map((r) => ({ period: r.targetPeriod, value: r.pointForecast }));
        const meta = MODEL_META[m] ?? { short: m, color: "#94a3b8" };
        return { modelId: m, label: meta.short, color: meta.color, points: pts };
      })
      .filter((l) => l.points.length > 0);

    // Grab attribution records (primary h=0/1, plus Bottom-Up GDP & DFM if GDP_REAL or GDP_REAL_QOQ_SAAR is active)
    const primaryRef = primRows[0] ?? null;
    const buRef =
      activeFanIndicator === "GDP_REAL" || activeFanIndicator === "GDP_REAL_QOQ_SAAR"
        ? (matchingAll.find((f) => f.modelId === "BOTTOM_UP_GDP" && f.horizonSteps === 0) ??
          matchingAll.find((f) => f.modelId === "BOTTOM_UP_GDP") ??
          null)
        : null;
    const dfmRef =
      matchingAll.find((f) => f.modelId === "DFM_NOWCAST" && f.horizonSteps === 0) ??
      matchingAll.find((f) => f.modelId === "DFM_NOWCAST") ??
      null;
    const dfmGdpRef =
      forecasts.find(
        (f) =>
          f.countryIso === activeIso &&
          f.indicatorCode === "GDP_REAL_QOQ_SAAR" &&
          f.modelId === "DFM_NOWCAST" &&
          f.horizonSteps === 0,
      ) ??
      forecasts.find(
        (f) =>
          f.countryIso === activeIso &&
          f.indicatorCode === "GDP_REAL" &&
          f.modelId === "DFM_NOWCAST" &&
          f.horizonSteps === 0,
      ) ??
      null;

    return {
      cid,
      historyPeriods: hist?.periods ?? [],
      historyValues: hist?.values ?? [],
      primaryPoints,
      overlayLines,
      primaryRef,
      buRef,
      dfmRef,
      dfmGdpRef,
    };
  }, [activeIso, activeFanIndicator, activeFanModel, fanOverlays, fanAvailableModels, forecasts, actualHistory]);

  // Global Headline KPIs from Backtest Leaderboard
  const kpiStats = useMemo(() => {
    const ensRows = backtestMetrics.filter(
      (b) => b.modelId === "ENSEMBLE_STACKED" && b.rmseRatioVsBenchmark !== null,
    );
    const bvarRows = backtestMetrics.filter(
      (b) => b.modelId === "BVAR_GLP_SV_GLOBAL" && b.rmseRatioVsBenchmark !== null,
    );
    const ensBeats = ensRows.filter((b) => (b.rmseRatioVsBenchmark ?? 9) < 1.0).length;
    const ensAvgRatio =
      ensRows.length > 0
        ? ensRows.reduce((acc, r) => acc + (r.rmseRatioVsBenchmark ?? 1), 0) / ensRows.length
        : null;
    const bvarBeats = bvarRows.filter((b) => (b.rmseRatioVsBenchmark ?? 9) < 1.0).length;
    return {
      economiesCount: availableIsos.length,
      forecastsCount: forecasts.length,
      ensBeatsPct: ensRows.length ? Math.round((ensBeats / ensRows.length) * 100) : null,
      ensAvgRatio,
      bvarBeatsPct: bvarRows.length ? Math.round((bvarBeats / bvarRows.length) * 100) : null,
      originDate: forecasts[0]?.originDate ?? "—",
    };
  }, [backtestMetrics, availableIsos.length, forecasts]);

  // Filtered Backtest Table
  const filteredBtMetrics = useMemo(() => {
    return backtestMetrics.filter((r) => {
      if (btIsoFilter !== "ALL" && r.countryIso !== btIsoFilter) return false;
      if (btIndFilter !== "ALL" && r.indicatorCode !== btIndFilter) return false;
      if (btHorizonFilter !== "ALL" && String(r.horizonSteps) !== btHorizonFilter) return false;
      return true;
    });
  }, [backtestMetrics, btIsoFilter, btIndFilter, btHorizonFilter]);

  const btColumns = useMemo(
    () => [
      btCol.accessor("countryIso", {
        header: "Economy",
        cell: (info) => (
          <span className="font-mono font-semibold text-white">
            {info.getValue()}
            <span className="hidden font-sans font-normal text-slate-300 sm:inline">
              {" "}
              {countryNameMap.get(info.getValue()) ?? ""}
            </span>
          </span>
        ),
      }),
      btCol.accessor("indicatorCode", {
        header: "Indicator",
        cell: (info) => (
          <span className="text-slate-200">
            {INDICATOR_META[info.getValue()]?.label ?? info.getValue()}
          </span>
        ),
      }),
      btCol.accessor("horizonSteps", {
        header: "Horizon",
        cell: (info) => <span className="font-mono text-cyan-300">+{info.getValue()}Q</span>,
      }),
      btCol.accessor("modelId", {
        header: "Model",
        cell: (info) => {
          const mid = info.getValue();
          const m = MODEL_META[mid];
          return (
            <span
              className={`rounded border px-1.5 py-0.5 font-mono text-[11px] ${
                m?.badge ?? "border-slate-700 bg-slate-800 text-slate-200"
              }`}
            >
              {m?.short ?? mid}
            </span>
          );
        },
      }),
      btCol.accessor("nEvalOrigins", {
        header: "Origins",
        cell: (info) => <span className="font-mono text-slate-400">{info.getValue()}</span>,
      }),
      btCol.accessor("rmse", {
        header: "OOS RMSE",
        cell: (info) => <span className="font-mono text-slate-200">{fmt(info.getValue(), 3)}</span>,
      }),
      btCol.accessor("mae", {
        header: "MAE",
        cell: (info) => <span className="font-mono text-slate-300">{fmt(info.getValue(), 3)}</span>,
      }),
      btCol.accessor("crps", {
        header: "CRPS",
        cell: (info) => <span className="font-mono text-slate-300">{fmt(info.getValue(), 3)}</span>,
      }),
      btCol.accessor("rmseRatioVsBenchmark", {
        header: "RMSE vs Bench",
        cell: (info) => {
          const v = info.getValue();
          return (
            <span className={`font-mono ${ratioClass(v)}`}>
              {v !== null && v !== undefined ? `${v.toFixed(3)}x` : "—"}
            </span>
          );
        },
      }),
      btCol.accessor("directionalHitRate", {
        header: "Dir. Hit %",
        cell: (info) => {
          const v = info.getValue();
          return (
            <span className="font-mono text-slate-200">
              {v !== null && v !== undefined ? `${v.toFixed(1)}%` : "—"}
            </span>
          );
        },
      }),
      btCol.accessor("ensembleWeight", {
        header: "Stack Weight",
        cell: (info) => {
          const v = info.getValue();
          const row = info.row.original;
          if (row.modelId === "ENSEMBLE_STACKED") {
            return <span className="font-mono text-[11px] text-cyan-300">STACKED</span>;
          }
          if (v === null || v === undefined) return <span className="text-slate-500">—</span>;
          return (
            <div className="flex items-center gap-1.5">
              <div className="h-1.5 w-12 overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full rounded-full bg-cyan-400"
                  style={{ width: `${Math.round(v * 100)}%` }}
                />
              </div>
              <span className="font-mono text-[11px] text-slate-200">
                {(v * 100).toFixed(0)}%
              </span>
            </div>
          );
        },
      }),
    ],
    [countryNameMap],
  );

  const btTable = useReactTable({
    data: filteredBtMetrics,
    columns: btColumns,
    state: { sorting: btSorting },
    onSortingChange: setBtSorting,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
  });

  const focusFan = (iso: string, ind: string, model?: string) => {
    setFanIso(iso);
    setFanIndicator(ind);
    if (model) setFanPrimaryModel(model);
    if (typeof window !== "undefined" && window.innerWidth < 1280) {
      fanCardRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  };

  const toggleOverlay = (mid: string) => {
    setFanOverlays((prev) =>
      prev.includes(mid) ? prev.filter((x) => x !== mid) : [...prev, mid],
    );
  };

  if (!shard || forecasts.length === 0) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-6 text-xs text-slate-400">
        No forecasts published yet. Run{" "}
        <code className="text-cyan-300">uv run econwatch forecast run --tier G10</code> followed by{" "}
        <code className="text-cyan-300">uv run econwatch publish</code>.
      </div>
    );
  }

  const indMeta = INDICATOR_META[activeFanIndicator] ?? {
    label: activeFanIndicator,
    unit: "%",
    digits: 2,
  };
  const primaryMeta = MODEL_META[activeFanModel] ?? {
    label: activeFanModel,
    short: activeFanModel,
    color: "#22d3ee",
    badge: "",
  };

  // Extract attribution data for side panel
  const stackingWeights =
    fanPayload.primaryRef?.drivers &&
    typeof fanPayload.primaryRef.drivers.stacking_weights === "object" &&
    fanPayload.primaryRef.drivers.stacking_weights !== null
      ? (fanPayload.primaryRef.drivers.stacking_weights as Record<string, number>)
      : null;

  const buContribs =
    fanPayload.buRef?.drivers &&
    typeof fanPayload.buRef.drivers.component_contributions_pp === "object" &&
    fanPayload.buRef.drivers.component_contributions_pp !== null
      ? (fanPayload.buRef.drivers.component_contributions_pp as Record<string, number>)
      : null;

  const dfmNewsDelta =
    fanPayload.dfmRef?.drivers &&
    typeof fanPayload.dfmRef.drivers.news_1m_revision_pp === "number"
      ? fanPayload.dfmRef.drivers.news_1m_revision_pp
      : null;

  const dfmLatestReleases =
    fanPayload.dfmRef?.drivers && Array.isArray(fanPayload.dfmRef.drivers.latest_month_releases)
      ? (fanPayload.dfmRef.drivers.latest_month_releases as string[])
      : [];

  const windowAttributionMap =
    fanPayload.dfmGdpRef?.drivers &&
    typeof fanPayload.dfmGdpRef.drivers.window_attribution === "object" &&
    fanPayload.dfmGdpRef.drivers.window_attribution !== null
      ? (fanPayload.dfmGdpRef.drivers.window_attribution as Record<string, WindowAttributionBucket>)
      : null;

  const activeAttrBucket = windowAttributionMap
    ? (windowAttributionMap[attrWindow] ??
      windowAttributionMap["45d"] ??
      Object.values(windowAttributionMap)[0] ??
      null)
    : null;
  const showSaarAttr = activeFanIndicator === "GDP_REAL_QOQ_SAAR";

  return (
    <section className="space-y-5">
      {/* Top KPI Summary Strip */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        <div className="rounded-xl border border-slate-700/80 bg-slate-900 p-3">
          <div className="text-[11px] font-medium text-slate-400">Forecast Universe</div>
          <div className="mt-1 font-mono text-lg font-bold text-white">
            {kpiStats.economiesCount}{" "}
            <span className="text-xs font-normal text-cyan-300">Economies</span>
          </div>
        </div>
        <div className="rounded-xl border border-slate-700/80 bg-slate-900 p-3">
          <div className="text-[11px] font-medium text-slate-400">Active Projections</div>
          <div className="mt-1 font-mono text-lg font-bold text-white">
            {kpiStats.forecastsCount.toLocaleString()}
          </div>
        </div>
        <div className="rounded-xl border border-slate-700/80 bg-slate-900 p-3">
          <div className="text-[11px] font-medium text-slate-400">Model Suite</div>
          <div className="mt-1 font-mono text-lg font-bold text-indigo-300">
            5 + <span className="text-xs text-cyan-300">Stacked</span>
          </div>
        </div>
        <div className="rounded-xl border border-slate-700/80 bg-slate-900 p-3">
          <div className="text-[11px] font-medium text-slate-400">Ensemble Avg RMSE vs Bench</div>
          <div className={`mt-1 font-mono text-lg font-bold ${ratioClass(kpiStats.ensAvgRatio)}`}>
            {kpiStats.ensAvgRatio !== null ? `${kpiStats.ensAvgRatio.toFixed(3)}x` : "—"}
          </div>
        </div>
        <div className="rounded-xl border border-slate-700/80 bg-slate-900 p-3">
          <div className="text-[11px] font-medium text-slate-400">Ensemble Beats AR/RW</div>
          <div className="mt-1 font-mono text-lg font-bold text-emerald-300">
            {kpiStats.ensBeatsPct !== null ? `${kpiStats.ensBeatsPct}%` : "—"}{" "}
            <span className="text-[11px] font-normal text-slate-400">of cells</span>
          </div>
        </div>
        <div className="rounded-xl border border-slate-700/80 bg-slate-900 p-3">
          <div className="flex items-center justify-between text-[11px] font-medium text-slate-400">
            <span>Origin Date</span>
            <button
              onClick={() => exportForecastsCsv(forecasts)}
              className="flex items-center gap-1 rounded border border-slate-700 bg-slate-800 px-1.5 py-0.5 text-[11px] text-cyan-200 hover:bg-slate-700"
              title="Download all projections as CSV"
            >
              <Download className="h-3 w-3" /> CSV
            </button>
          </div>
          <div className="mt-1 font-mono text-base font-bold text-slate-100">
            {kpiStats.originDate}
          </div>
        </div>
      </div>

      {/* Interactive Fan-Chart Studio + Model Attribution Panel */}
      <div ref={fanCardRef} className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="rounded-xl border border-slate-700/80 bg-slate-900 p-4 xl:col-span-8">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex w-full flex-wrap items-center gap-2 sm:w-auto">
              <select
                value={activeIso}
                onChange={(e) => setFanIso(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs font-semibold text-white sm:w-auto"
              >
                {availableIsos.map((iso) => (
                  <option key={iso} value={iso}>
                    {iso} — {countryNameMap.get(iso) ?? iso}
                  </option>
                ))}
              </select>

              <select
                value={activeFanIndicator}
                onChange={(e) => setFanIndicator(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-cyan-200 sm:w-auto"
              >
                {fanAvailableIndicators.map((ind) => (
                  <option key={ind} value={ind}>
                    {INDICATOR_META[ind]?.label ?? ind}
                  </option>
                ))}
              </select>

              <select
                value={activeFanModel}
                onChange={(e) => setFanPrimaryModel(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-indigo-200 sm:w-auto"
              >
                {fanAvailableModels.map((mid) => (
                  <option key={mid} value={mid}>
                    Fan: {MODEL_META[mid]?.label ?? mid}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <span className="mr-1 text-[11px] font-medium uppercase tracking-wider text-slate-400">
                Overlays:
              </span>
              {fanAvailableModels
                .filter((m) => m !== activeFanModel)
                .map((mid) => {
                  const on = fanOverlays.includes(mid);
                  const meta = MODEL_META[mid];
                  return (
                    <button
                      key={mid}
                      onClick={() => toggleOverlay(mid)}
                      className={`rounded-md border px-2 py-1 text-[11px] font-medium transition ${
                        on
                          ? (meta?.badge ?? "border-cyan-500/40 bg-cyan-500/20 text-cyan-200")
                          : "border-slate-700 bg-slate-950 text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      {meta?.short ?? mid}
                    </button>
                  );
                })}
            </div>
          </div>

          <FanChart
            title={`${activeIso} (${countryNameMap.get(activeIso) ?? activeIso}) — ${indMeta.label}`}
            subtitle={`Primary: ${primaryMeta.label} · Shaded 50% [q25–q75] & 80% [q10–q90] Conformal Bands`}
            unitLabel={indMeta.unit}
            historyPeriods={fanPayload.historyPeriods}
            historyValues={fanPayload.historyValues}
            primaryModelLabel={primaryMeta.short}
            primaryPoints={fanPayload.primaryPoints}
            overlays={fanPayload.overlayLines}
            height={370}
          />
        </div>

        {/* Right Side Attribution & Drivers Inspector */}
        <div className="flex flex-col gap-3 rounded-xl border border-slate-700/80 bg-slate-900 p-4 xl:col-span-4">
          <div className="flex items-center justify-between border-b border-slate-700/80 pb-2">
            <h3 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-100">
              <Sparkles className="h-3.5 w-3.5 text-cyan-400" />
              Model Diagnostics &amp; Drivers
            </h3>
            <span className="font-mono text-[11px] text-cyan-300">{fanPayload.cid}</span>
          </div>

          {/* Banbura-Modugno Per-Variable N-Day Forecast Revision Attribution */}
          {activeAttrBucket && (
            <div className="space-y-2 rounded-lg border border-cyan-500/35 bg-slate-800/70 p-3">
              <div className="flex flex-wrap items-center justify-between gap-1.5">
                <span className="flex items-center gap-1.5 text-xs font-semibold text-cyan-200">
                  <Clock className="h-3.5 w-3.5 text-cyan-400" />
                  What Drove {activeIso} GDP Forecast?
                </span>
                <div className="flex rounded-md border border-slate-700 bg-slate-950 p-0.5 text-[11px]">
                  {(["30d", "45d", "60d", "90d"] as const).map((win) => (
                    <button
                      key={win}
                      onClick={() => setAttrWindow(win)}
                      disabled={!windowAttributionMap?.[win]}
                      className={`rounded px-1.5 py-0.5 font-mono font-medium transition ${
                        attrWindow === win
                          ? "bg-cyan-500/25 text-cyan-100"
                          : windowAttributionMap?.[win]
                            ? "text-slate-400 hover:text-slate-200"
                            : "cursor-not-allowed text-slate-600"
                      }`}
                    >
                      {win.toUpperCase()}
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex flex-wrap items-baseline justify-between gap-2 rounded-md border border-slate-700/80 bg-slate-900/90 px-2.5 py-1.5 text-[11px]">
                <span className="text-slate-300">
                  Since <span className="font-mono text-slate-100">{activeAttrBucket.cutoffDate}</span>{" "}
                  ({activeAttrBucket.baselineSaar.toFixed(2)}% → {activeAttrBucket.currentSaar.toFixed(2)}% SAAR)
                </span>
                <span
                  className={`font-mono font-bold ${
                    activeAttrBucket.totalRevisionSaarPp >= 0 ? "text-emerald-300" : "text-rose-300"
                  }`}
                >
                  {activeAttrBucket.totalRevisionSaarPp >= 0 ? "+" : ""}
                  {showSaarAttr
                    ? `${activeAttrBucket.totalRevisionSaarPp.toFixed(2)}pp SAAR`
                    : `${activeAttrBucket.totalRevisionYoyPp >= 0 ? "+" : ""}${activeAttrBucket.totalRevisionYoyPp.toFixed(2)}pp YoY (${activeAttrBucket.totalRevisionSaarPp >= 0 ? "+" : ""}${activeAttrBucket.totalRevisionSaarPp.toFixed(2)}pp SAAR)`}
                </span>
              </div>

              {activeAttrBucket.drivers.length > 0 ? (
                <div className="space-y-1.5 pt-0.5">
                  {(() => {
                    const topRows = activeAttrBucket.drivers.slice(0, 6);
                    const maxAbs = Math.max(
                      0.1,
                      ...topRows.map((d) => Math.abs(showSaarAttr ? d.impactSaarPp : d.impactYoyPp)),
                    );
                    return topRows.map((d, idx) => {
                      const val = showSaarAttr ? d.impactSaarPp : d.impactYoyPp;
                      const pos = val >= 0;
                      const barPct = Math.min(100, Math.max(5, Math.round((Math.abs(val) / maxAbs) * 100)));
                      return (
                        <div key={d.variable} className="space-y-0.5 text-[11px]">
                          <div className="flex items-center justify-between gap-2">
                            <span className="truncate font-medium text-slate-200">
                              {idx === 0 && (
                                <span className="mr-1 rounded bg-cyan-500/20 px-1 py-0.5 font-mono text-[11px] text-cyan-200">
                                  #1
                                </span>
                              )}
                              {d.label}{" "}
                              <span className="font-mono text-slate-400">({d.latestPeriod})</span>
                            </span>
                            <span
                              className={`shrink-0 font-mono font-semibold ${
                                pos ? "text-emerald-300" : "text-rose-300"
                              }`}
                            >
                              {pos ? "+" : ""}
                              {val.toFixed(2)}pp
                            </span>
                          </div>
                          <div className="flex items-center gap-2">
                            <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-900">
                              <div
                                className={`h-full rounded-full ${
                                  pos ? "bg-emerald-400" : "bg-rose-400"
                                }`}
                                style={{ width: `${barPct}%` }}
                              />
                            </div>
                            {d.surprise !== null && (
                              <span className="shrink-0 font-mono text-[11px] text-slate-400">
                                surp {d.surprise >= 0 ? "+" : ""}
                                {d.surprise.toFixed(2)}
                              </span>
                            )}
                          </div>
                        </div>
                      );
                    });
                  })()}
                </div>
              ) : (
                <div className="text-[11px] text-slate-400">
                  No new monthly indicator releases fell inside the last {activeAttrBucket.windowDays} days.
                </div>
              )}
              <div className="border-t border-slate-700/70 pt-1 text-[11px] text-slate-400">
                Exact fixed-parameter Banbura-Modugno 2-way Shapley Kalman decomposition of{" "}
                {fanPayload.dfmGdpRef?.targetPeriod ?? "Q0"} GDP nowcast.
              </div>
            </div>
          )}

          {/* Convex Stacking Weights (when Ensemble active) */}
          {stackingWeights && (
            <div className="space-y-1.5 rounded-lg border border-slate-700/80 bg-slate-800/65 p-3">
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-semibold text-cyan-200">
                  Learned OOS Convex Stacking Weights
                </span>
                <span className="rounded bg-cyan-500/20 px-1.5 py-0.5 font-mono text-[11px] text-cyan-200">
                  Conformal Bands
                </span>
              </div>
              {Object.entries(stackingWeights)
                .sort((a, b) => b[1] - a[1])
                .map(([mid, w]) => (
                  <div key={mid} className="space-y-0.5">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-slate-200">{MODEL_META[mid]?.short ?? mid}</span>
                      <span className="font-mono text-slate-100">{(w * 100).toFixed(1)}%</span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-900">
                      <div
                        className="h-full rounded-full"
                        style={{
                          width: `${Math.max(2, Math.round(w * 100))}%`,
                          backgroundColor: MODEL_META[mid]?.color ?? "#22d3ee",
                        }}
                      />
                    </div>
                  </div>
                ))}
            </div>
          )}

          {/* Bottom-Up Real GDP Expenditure Contributions (shown whenever GDP_REAL is inspected!) */}
          {buContribs && (
            <div className="space-y-1.5 rounded-lg border border-emerald-500/35 bg-slate-800/65 p-3">
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-semibold text-emerald-200">
                  Bottom-Up GDP Decomposition ({fanPayload.buRef?.targetPeriod})
                </span>
                <span className="font-mono font-bold text-white">
                  {fmt(fanPayload.buRef?.pointForecast, 2, "%")}
                </span>
              </div>
              <div className="space-y-1 pt-1">
                {Object.entries(buContribs)
                  .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
                  .map(([comp, pp]) => {
                    const pos = pp >= 0;
                    const barPct = Math.min(100, Math.round((Math.abs(pp) / 2.5) * 100));
                    return (
                      <div key={comp} className="flex items-center gap-2 text-[11px]">
                        <span className="w-28 truncate text-slate-200">{comp}</span>
                        <div className="flex flex-1 items-center">
                          <div className="h-2 w-full overflow-hidden rounded bg-slate-900">
                            <div
                              className={`h-full rounded ${
                                pos ? "bg-emerald-400" : "bg-rose-400"
                              }`}
                              style={{ width: `${Math.max(4, barPct)}%` }}
                            />
                          </div>
                        </div>
                        <span
                          className={`w-14 text-right font-mono ${
                            pos ? "text-emerald-300" : "text-rose-300"
                          }`}
                        >
                          {pos ? "+" : ""}
                          {pp.toFixed(2)}pp
                        </span>
                      </div>
                    );
                  })}
              </div>
            </div>
          )}

          {/* DFM 1-Month Release News Revision */}
          {fanPayload.dfmRef && !activeAttrBucket && (
            <div className="rounded-lg border border-pink-500/35 bg-slate-800/65 p-3 text-[11px]">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-pink-200">
                  DFM-MQ Kalman Nowcast ({fanPayload.dfmRef.targetPeriod})
                </span>
                <span className="font-mono font-bold text-white">
                  {fmt(fanPayload.dfmRef.pointForecast, 2, "%")}
                </span>
              </div>
              {dfmNewsDelta !== null && (
                <div className="mt-1.5 flex items-center justify-between text-slate-300">
                  <span>1-Month Release News Δ:</span>
                  <span
                    className={`font-mono font-semibold ${
                      dfmNewsDelta >= 0 ? "text-emerald-300" : "text-rose-300"
                    }`}
                  >
                    {dfmNewsDelta >= 0 ? "+" : ""}
                    {dfmNewsDelta.toFixed(3)} pp
                  </span>
                </div>
              )}
              {dfmLatestReleases.length > 0 && (
                <div className="mt-1.5 flex flex-wrap gap-1">
                  {dfmLatestReleases.slice(0, 4).map((rel) => (
                    <span
                      key={rel}
                      className="rounded bg-slate-900 px-1.5 py-0.5 font-mono text-[11px] text-slate-200"
                    >
                      {rel}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Raw Driver KV for non-ensemble individual models (BVAR, LP, DRA-DNS) */}
          {fanPayload.primaryRef?.drivers && !stackingWeights && (
            <div className="rounded-lg border border-slate-700/80 bg-slate-800/65 p-3 text-[11px]">
              <div className="mb-1.5 font-semibold text-indigo-200">
                {primaryMeta.short} Calibration Parameters
              </div>
              <div className="grid grid-cols-2 gap-x-3 gap-y-1 font-mono text-[11px]">
                {Object.entries(fanPayload.primaryRef.drivers)
                  .filter(([, v]) => typeof v === "number" || typeof v === "string")
                  .slice(0, 8)
                  .map(([k, v]) => (
                    <div key={k} className="flex justify-between gap-1">
                      <span className="truncate text-slate-300">{k.replaceAll("_", " ")}:</span>
                      <span className="text-slate-100">
                        {typeof v === "number" ? v.toFixed(3) : String(v)}
                      </span>
                    </div>
                  ))}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* 5 Dedicated Forecast Table Navigation */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2">
        <div className="flex flex-wrap items-center gap-1.5">
          {(
            [
              ["weo_gdp", "1. WEO Regional GDP Report", Globe2],
              ["nowcast", "2. Nowcast Studio (Q0 / +1Q)", Sparkles],
              ["macro_matrix", "3. Macro Horizon Matrix (Q0–Q+8)", TrendingUp],
              ["yield_matrix", "4. Sovereign Yield & Rate Paths", Layers],
              ["backtest", "5. Backtest Accuracy Leaderboard", Award],
            ] as const
          ).map(([key, label, Icon]) => (
            <button
              key={key}
              onClick={() => setSubTab(key)}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                subTab === key
                  ? "bg-indigo-500/25 text-indigo-200 ring-1 ring-indigo-500/50"
                  : "bg-slate-900/50 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {label}
            </button>
          ))}
        </div>
        <span className="text-[11px] text-slate-400">
          Click any economy or model row to load its Conformal Fan Chart above
        </span>
      </div>

      {/* TABLE 0 / 1: IMF WEO-STYLE REGIONAL REAL GDP REPORTING TABLE */}
      {subTab === "weo_gdp" && shard.weoGdpTable && (
        <div className="space-y-3 rounded-xl border border-slate-700/80 bg-slate-900 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-white">
                Global Real GDP Growth — Annual Averages &amp; Quarterly Path (
                {weoQBasis === "saar" ? "QoQ SAAR %" : "YoY %"})
              </h3>
              <p className="text-[11px] text-slate-300">
                IMF WEO geographic layout · Annual columns ({shard.weoGdpTable.priorYear},{" "}
                {shard.weoGdpTable.currentYear}E, {shard.weoGdpTable.nextYear}F) are annual-average
                YoY %; quarterly columns show{" "}
                {weoQBasis === "saar"
                  ? "native QoQ annualized (SAAR %) from quarterly log-growth models"
                  : "quarterly YoY % compounded from quarterly paths"}
                .{" "}
                <span className="rounded bg-cyan-500/15 px-1 font-medium text-cyan-200">
                  Cyan-tinted
                </span>{" "}
                = Model Forecast.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <div className="flex rounded-lg border border-slate-700 bg-slate-950 p-0.5 text-xs">
                <button
                  onClick={() => setWeoQBasis("yoy")}
                  className={`rounded-md px-2.5 py-1 ${
                    weoQBasis === "yoy" ? "bg-indigo-500/25 text-indigo-100" : "text-slate-300"
                  }`}
                >
                  Quarters: YoY %
                </button>
                <button
                  onClick={() => setWeoQBasis("saar")}
                  className={`rounded-md px-2.5 py-1 ${
                    weoQBasis === "saar" ? "bg-indigo-500/25 text-indigo-100" : "text-slate-300"
                  }`}
                >
                  Quarters: QoQ SAAR %
                </button>
              </div>
              <div className="flex rounded-lg border border-slate-700 bg-slate-950 p-0.5 text-xs">
                <button
                  onClick={() => setWeoOnlyG10(false)}
                  className={`rounded-md px-2.5 py-1 ${
                    !weoOnlyG10 ? "bg-cyan-500/20 text-cyan-100" : "text-slate-300"
                  }`}
                >
                  All 49 Economies
                </button>
                <button
                  onClick={() => setWeoOnlyG10(true)}
                  className={`rounded-md px-2.5 py-1 ${
                    weoOnlyG10 ? "bg-cyan-500/20 text-cyan-100" : "text-slate-300"
                  }`}
                >
                  Forecasted ({availableIsos.length})
                </button>
              </div>
              <button
                onClick={() =>
                  exportWeoGdpCsv(
                    shard.weoGdpTable!.rows.filter((r) => !weoOnlyG10 || availableIsoSet.has(r.countryIso)),
                    shard.weoGdpTable!.quarterHeaders,
                    weoQBasis,
                  )
                }
                className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-cyan-200 hover:bg-slate-800"
              >
                <Download className="h-3.5 w-3.5" /> CSV
              </button>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b-2 border-slate-700 bg-slate-900 text-[11px] text-slate-300">
                <tr>
                  <th className="sticky left-0 z-10 border-r border-slate-700/80 bg-slate-900 px-3 py-2.5 font-semibold text-slate-100">
                    Economy
                  </th>
                  <th className="px-2 py-2.5 text-center text-[11px] font-normal text-slate-400">
                    Source / Latest
                  </th>
                  <th className="border-l border-slate-700/80 px-2.5 py-2.5 text-right font-semibold text-slate-100">
                    {shard.weoGdpTable.priorYear}
                    <div className="text-[11px] font-normal text-slate-400">Annual Avg</div>
                  </th>
                  <th className="px-2.5 py-2.5 text-right font-semibold text-cyan-200">
                    {shard.weoGdpTable.currentYear}E
                    <div className="text-[11px] font-normal text-cyan-300/90">Curr Yr Est</div>
                  </th>
                  <th className="border-r border-slate-700/80 px-2.5 py-2.5 text-right font-semibold text-indigo-200">
                    {shard.weoGdpTable.nextYear}F
                    <div className="text-[11px] font-normal text-indigo-300/90">Next Yr Fcst</div>
                  </th>
                  {shard.weoGdpTable.quarterHeaders.map((qh, idx) => (
                    <th
                      key={qh}
                      className={`px-2 py-2.5 text-right font-mono ${
                        idx === 0 ? "text-slate-100" : "text-cyan-200"
                      }`}
                    >
                      {qh}
                      <div className="font-sans text-[11px] font-normal text-slate-400">
                        {idx === 0 ? "Actual" : idx === 1 ? "Nowcast" : `+${idx - 1}Q`}
                      </div>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {WEO_REGION_GROUPS.map((grp) => {
                  const rowByIso = new Map(shard.weoGdpTable!.rows.map((r) => [r.countryIso, r]));
                  const grpRows = grp.isos
                    .map((iso) => rowByIso.get(iso))
                    .filter((r): r is WeoGdpRow => Boolean(r) && (!weoOnlyG10 || availableIsoSet.has(r!.countryIso)));
                  if (grpRows.length === 0) return null;

                  const avgCol = (vals: (number | null)[]) => {
                    const clean = vals.filter((v): v is number => v !== null && Number.isFinite(v));
                    return clean.length > 0
                      ? clean.reduce((a, b) => a + b, 0) / clean.length
                      : null;
                  };
                  const regPrior = avgCol(grpRows.map((r) => r.priorYearAvg));
                  const regCurr = avgCol(grpRows.map((r) => r.currentYearEst));
                  const regNext = avgCol(grpRows.map((r) => r.nextYearFcst));

                  return (
                    <Fragment key={grp.title}>
                      <tr className="bg-slate-800/90 font-semibold text-cyan-200">
                        <td
                          colSpan={2}
                          className="sticky left-0 z-10 border-r border-slate-700/80 bg-slate-800 px-3 py-1.5 text-[11px] uppercase tracking-wider"
                        >
                          {grp.title} ({grpRows.length})
                        </td>
                        <td className="border-l border-slate-700/80 px-2.5 py-1.5 text-right font-mono text-[11px] text-slate-200">
                          {fmt(regPrior, 2, "%")}
                        </td>
                        <td className="px-2.5 py-1.5 text-right font-mono text-[11px] text-cyan-200">
                          {fmt(regCurr, 2, "%")}
                        </td>
                        <td className="border-r border-slate-700/80 px-2.5 py-1.5 text-right font-mono text-[11px] text-indigo-200">
                          {fmt(regNext, 2, "%")}
                        </td>
                        {shard.weoGdpTable!.quarterHeaders.map((qh, qi) => {
                          const qAvg = avgCol(
                            grpRows.map((r) => {
                              const qArr =
                                weoQBasis === "saar" && r.quartersSaar ? r.quartersSaar : r.quarters;
                              return qArr[qi]?.value ?? null;
                            }),
                          );
                          return (
                            <td
                              key={qh}
                              className="px-2 py-1.5 text-right font-mono text-[11px] text-slate-300"
                            >
                              {fmt(qAvg, 2, "%")}
                            </td>
                          );
                        })}
                      </tr>
                      {grpRows.map((r) => {
                        const clickable = availableIsos.includes(r.countryIso);
                        const targetGdpInd = weoQBasis === "saar" ? "GDP_REAL_QOQ_SAAR" : "GDP_REAL";
                        const qCells =
                          weoQBasis === "saar" && r.quartersSaar ? r.quartersSaar : r.quarters;
                        return (
                          <tr
                            key={r.countryIso}
                            onClick={() =>
                              clickable && focusFan(r.countryIso, targetGdpInd, "ENSEMBLE_STACKED")
                            }
                            className={`${
                              clickable ? "cursor-pointer hover:bg-slate-800/70" : ""
                            } ${
                              activeIso === r.countryIso && activeFanIndicator === targetGdpInd
                                ? "bg-cyan-500/15"
                                : ""
                            }`}
                          >
                            <td className="sticky left-0 z-10 border-r border-slate-800 bg-slate-900 px-3 py-1.5 whitespace-nowrap">
                              <span className="font-mono font-semibold text-white">
                                {r.countryIso}
                              </span>
                              <span className="hidden text-slate-300 sm:inline">
                                {" "}
                                {r.countryName}
                              </span>
                            </td>
                            <td className="px-2 py-1.5 text-center font-mono text-[11px] text-slate-400 whitespace-nowrap">
                              {r.provider.replace("_DIRECT", "").replace("_WDS", "")} ·{" "}
                              <span className="text-slate-200">{r.latestPeriod}</span>
                            </td>
                            <td className="border-l border-slate-800 px-2.5 py-1.5 text-right font-mono text-slate-200">
                              {fmt(r.priorYearAvg, 2, "%")}
                            </td>
                            <td
                              className={`px-2.5 py-1.5 text-right font-mono font-semibold ${
                                r.currentYearIsEst ? "bg-cyan-500/10 text-cyan-200" : "text-white"
                              }`}
                            >
                              {fmt(r.currentYearEst, 2, "%")}
                            </td>
                            <td className="border-r border-slate-800 bg-indigo-500/10 px-2.5 py-1.5 text-right font-mono font-medium text-indigo-200">
                              {fmt(r.nextYearFcst, 2, "%")}
                            </td>
                            {qCells.map((q) => (
                              <td
                                key={q.period}
                                className={`px-2 py-1.5 text-right font-mono ${
                                  q.value === null
                                    ? "text-slate-500"
                                    : q.isForecast
                                      ? "bg-cyan-500/10 font-medium text-cyan-200"
                                      : q.value < 0
                                        ? "text-rose-300"
                                        : "text-slate-100"
                                }`}
                              >
                                {fmt(q.value, 2, "%")}
                              </td>
                            ))}
                          </tr>
                        );
                      })}
                    </Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* TABLE 2: NOWCAST & NEAR-TERM STUDIO */}
      {subTab === "nowcast" && (
        <div className="space-y-3 rounded-xl border border-slate-700/80 bg-slate-900 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <button
                onClick={() => setNowcastTarget("GDP_REAL")}
                className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                  nowcastTarget === "GDP_REAL"
                    ? "bg-cyan-500/20 text-cyan-100 ring-1 ring-cyan-500/40"
                    : "text-slate-300 hover:bg-slate-800"
                }`}
              >
                Real GDP Nowcast (YoY %)
              </button>
              <button
                onClick={() => setNowcastTarget("GDP_REAL_QOQ_SAAR")}
                className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                  nowcastTarget === "GDP_REAL_QOQ_SAAR"
                    ? "bg-cyan-500/20 text-cyan-100 ring-1 ring-cyan-500/40"
                    : "text-slate-300 hover:bg-slate-800"
                }`}
              >
                Real GDP Nowcast (QoQ SAAR %)
              </button>
              <button
                onClick={() => setNowcastTarget("CPI_HEADLINE")}
                className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                  nowcastTarget === "CPI_HEADLINE"
                    ? "bg-cyan-500/20 text-cyan-100 ring-1 ring-cyan-500/40"
                    : "text-slate-300 hover:bg-slate-800"
                }`}
              >
                Headline CPI Nowcast (YoY %)
              </button>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-xs text-slate-300">Target:</span>
              <button
                onClick={() => setNowcastHorizon(0)}
                className={`rounded px-2.5 py-1 text-xs ${
                  nowcastHorizon === 0
                    ? "bg-slate-700 text-white"
                    : "bg-slate-800/70 text-slate-300 hover:text-white"
                }`}
              >
                Current Quarter (h=0)
              </button>
              <button
                onClick={() => setNowcastHorizon(1)}
                className={`rounded px-2.5 py-1 text-xs ${
                  nowcastHorizon === 1
                    ? "bg-slate-700 text-white"
                    : "bg-slate-800/70 text-slate-300 hover:text-white"
                }`}
              >
                Next Quarter (+1Q)
              </button>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-700 text-[11px] text-slate-300">
                <tr>
                  <th className="sticky left-0 z-10 border-r border-slate-700/80 bg-slate-900 px-2.5 py-2">
                    Economy
                  </th>
                  <th className="px-2 py-2 text-right">Last Actual</th>
                  <th className="px-2 py-2 text-right text-cyan-300">Stacked Ensemble</th>
                  <th className="px-2 py-2 text-right">80% Fan [q10, q90]</th>
                  <th className="px-2 py-2 text-right text-pink-300">DFM-MQ</th>
                  {(nowcastTarget === "GDP_REAL" || nowcastTarget === "GDP_REAL_QOQ_SAAR") && (
                    <th className="px-2 py-2 text-right text-emerald-300">Bottom-Up</th>
                  )}
                  <th className="px-2 py-2 text-right text-indigo-300">GLP-BVAR</th>
                  <th className="px-2 py-2 text-right text-amber-300">LP-Regime</th>
                  <th className="px-2 py-2 text-right text-slate-300">AR(p)</th>
                  <th className="px-2 py-2 text-right">45D Top Driver</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 font-mono">
                {availableIsos.map((iso) => {
                  const cid = `${iso}.${nowcastTarget}`;
                  const hist = actualHistory[cid];
                  const lastAct =
                    hist && hist.values.length > 0 ? hist.values[hist.values.length - 1] : null;
                  const lastPer =
                    hist && hist.periods.length > 0 ? hist.periods[hist.periods.length - 1] : "";
                  const ens = fcstIndex.get(`${iso}|${nowcastTarget}|ENSEMBLE_STACKED|${nowcastHorizon}`);
                  const dfm = fcstIndex.get(`${iso}|${nowcastTarget}|DFM_NOWCAST|${nowcastHorizon}`);
                  const dfm0 =
                    fcstIndex.get(`${iso}|GDP_REAL_QOQ_SAAR|DFM_NOWCAST|0`) ??
                    fcstIndex.get(`${iso}|GDP_REAL|DFM_NOWCAST|0`);
                  const bu = fcstIndex.get(`${iso}|${nowcastTarget}|BOTTOM_UP_GDP|${nowcastHorizon}`);
                  const bvar = fcstIndex.get(`${iso}|${nowcastTarget}|BVAR_GLP_SV_GLOBAL|${nowcastHorizon}`);
                  const lp = fcstIndex.get(`${iso}|${nowcastTarget}|LP_NONLINEAR|${nowcastHorizon}`);
                  const ar = fcstIndex.get(`${iso}|${nowcastTarget}|AR_BENCHMARK|${nowcastHorizon}`);
                  const attrMap =
                    dfm0?.drivers &&
                    typeof dfm0.drivers.window_attribution === "object" &&
                    dfm0.drivers.window_attribution !== null
                      ? (dfm0.drivers.window_attribution as Record<string, WindowAttributionBucket>)
                      : null;
                  const top45 = attrMap?.["45d"]?.drivers?.[0] ?? null;
                  const newsVal =
                    dfm?.drivers && typeof dfm.drivers.news_1m_revision_pp === "number"
                      ? dfm.drivers.news_1m_revision_pp
                      : null;

                  return (
                    <tr
                      key={iso}
                      onClick={() => focusFan(iso, nowcastTarget, "ENSEMBLE_STACKED")}
                      className={`cursor-pointer hover:bg-slate-800/70 ${
                        activeIso === iso && activeFanIndicator === nowcastTarget
                          ? "bg-cyan-500/15"
                          : ""
                      }`}
                    >
                      <td className="sticky left-0 z-10 border-r border-slate-800 bg-slate-900 px-2.5 py-2 whitespace-nowrap">
                        <span className="font-semibold text-white">{iso}</span>
                        <span className="hidden font-sans text-slate-300 sm:inline">
                          {" "}
                          {countryNameMap.get(iso) ?? ""}
                        </span>
                      </td>
                      <td className="px-2 py-2 text-right text-slate-200 whitespace-nowrap">
                        {fmt(lastAct, 2, "%")}{" "}
                        <span className="text-[11px] text-slate-400">{lastPer}</span>
                      </td>
                      <td className="px-2 py-2 text-right font-bold text-cyan-200">
                        {fmt(ens?.pointForecast, 2, "%")}
                      </td>
                      <td className="px-2 py-2 text-right text-[11px] text-slate-300 whitespace-nowrap">
                        {ens ? `[${fmt(ens.q10, 2)}, ${fmt(ens.q90, 2)}]` : "—"}
                      </td>
                      <td className="px-2 py-2 text-right text-pink-200">
                        {fmt(dfm?.pointForecast, 2, "%")}
                      </td>
                      {(nowcastTarget === "GDP_REAL" || nowcastTarget === "GDP_REAL_QOQ_SAAR") && (
                        <td className="px-2 py-2 text-right text-emerald-200">
                          {fmt(bu?.pointForecast, 2, "%")}
                        </td>
                      )}
                      <td className="px-2 py-2 text-right text-indigo-200">
                        {fmt(bvar?.pointForecast, 2, "%")}
                      </td>
                      <td className="px-2 py-2 text-right text-amber-200">
                        {fmt(lp?.pointForecast, 2, "%")}
                      </td>
                      <td className="px-2 py-2 text-right text-slate-300">
                        {fmt(ar?.pointForecast, 2, "%")}
                      </td>
                      <td className="px-2 py-2 text-right text-[11px] whitespace-nowrap">
                        {top45 && nowcastTarget !== "CPI_HEADLINE" ? (
                          <span
                            className={
                              top45.impactSaarPp >= 0 ? "text-emerald-300" : "text-rose-300"
                            }
                          >
                            <span className="font-sans text-slate-300">{top45.label}: </span>
                            {top45.impactSaarPp >= 0 ? "+" : ""}
                            {nowcastTarget === "GDP_REAL_QOQ_SAAR"
                              ? `${top45.impactSaarPp.toFixed(2)}pp`
                              : `${top45.impactYoyPp.toFixed(2)}pp`}
                          </span>
                        ) : newsVal !== null ? (
                          <span className={newsVal >= 0 ? "text-emerald-300" : "text-rose-300"}>
                            {newsVal >= 0 ? "+" : ""}
                            {newsVal.toFixed(2)}pp
                          </span>
                        ) : (
                          <span className="text-slate-500">—</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* TABLE 2: MULTI-QUARTER MACRO HORIZON MATRIX (Q0..Q+8) */}
      {subTab === "macro_matrix" && (
        <div className="space-y-3 rounded-xl border border-slate-700/80 bg-slate-900 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex w-full flex-wrap items-center gap-2 sm:w-auto">
              <div className="flex rounded-lg border border-slate-700 bg-slate-950 p-0.5 text-xs">
                <button
                  onClick={() => setMacroMode("cross_country")}
                  className={`rounded-md px-2.5 py-1 ${
                    macroMode === "cross_country"
                      ? "bg-cyan-500/20 text-cyan-100"
                      : "text-slate-300"
                  }`}
                >
                  Cross-Country Grid
                </button>
                <button
                  onClick={() => setMacroMode("model_compare")}
                  className={`rounded-md px-2.5 py-1 ${
                    macroMode === "model_compare"
                      ? "bg-cyan-500/20 text-cyan-100"
                      : "text-slate-300"
                  }`}
                >
                  Compare All Models (1 Economy)
                </button>
              </div>

              <select
                value={macroIndicator}
                onChange={(e) => setMacroIndicator(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-cyan-200 sm:w-auto"
              >
                {MACRO_INDICATORS.map((ind) => (
                  <option key={ind} value={ind}>
                    {INDICATOR_META[ind]?.label ?? ind}
                  </option>
                ))}
              </select>

              {macroMode === "cross_country" ? (
                <select
                  value={macroModel}
                  onChange={(e) => setMacroModel(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-indigo-200 sm:w-auto"
                >
                  {["ENSEMBLE_STACKED", "BVAR_GLP_SV_GLOBAL", "LP_NONLINEAR", "AR_BENCHMARK"].map(
                    (mid) => (
                      <option key={mid} value={mid}>
                        {MODEL_META[mid]?.label ?? mid}
                      </option>
                    ),
                  )}
                </select>
              ) : (
                <select
                  value={macroSingleIso}
                  onChange={(e) => setMacroSingleIso(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white sm:w-auto"
                >
                  {availableIsos.map((iso) => (
                    <option key={iso} value={iso}>
                      {iso} — {countryNameMap.get(iso) ?? iso}
                    </option>
                  ))}
                </select>
              )}
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-700 text-[11px] text-slate-300">
                <tr>
                  <th className="sticky left-0 z-10 border-r border-slate-700/80 bg-slate-900 px-2.5 py-2">
                    {macroMode === "cross_country" ? "Economy" : "Model Class"}
                  </th>
                  <th className="px-2 py-2 text-right">Last Actual</th>
                  {MACRO_HORIZONS.map((h) => {
                    const sample = fcstIndex.get(`USA|${macroIndicator}|ENSEMBLE_STACKED|${h}`);
                    return (
                      <th key={h} className="px-2 py-2 text-right">
                        {h === 0 ? "Q0" : `+${h}Q`}
                        {sample && (
                          <div className="font-mono text-[11px] font-normal text-slate-400">
                            {sample.targetPeriod}
                          </div>
                        )}
                      </th>
                    );
                  })}
                  <th className="px-2 py-2 text-right">+4Q 80% Band</th>
                  <th className="px-2 py-2 text-right">+4Q RMSE/Bench</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 font-mono">
                {(macroMode === "cross_country"
                  ? availableIsos.map((iso) => ({ iso, modelId: macroModel }))
                  : [
                      "ENSEMBLE_STACKED",
                      "BVAR_GLP_SV_GLOBAL",
                      "LP_NONLINEAR",
                      "BOTTOM_UP_GDP",
                      "DFM_NOWCAST",
                      "AR_BENCHMARK",
                    ]
                      .filter((m) =>
                        MACRO_HORIZONS.some((h) =>
                          fcstIndex.has(`${macroSingleIso}|${macroIndicator}|${m}|${h}`),
                        ),
                      )
                      .map((modelId) => ({ iso: macroSingleIso, modelId }))
                ).map(({ iso, modelId }) => {
                  const hist = actualHistory[`${iso}.${macroIndicator}`];
                  const lastAct =
                    hist && hist.values.length > 0 ? hist.values[hist.values.length - 1] : null;
                  const f4 = fcstIndex.get(`${iso}|${macroIndicator}|${modelId}|4`);
                  const mMeta = MODEL_META[modelId];
                  return (
                    <tr
                      key={`${iso}-${modelId}`}
                      onClick={() => focusFan(iso, macroIndicator, modelId)}
                      className="cursor-pointer hover:bg-slate-800/70"
                    >
                      <td className="sticky left-0 z-10 border-r border-slate-800 bg-slate-900 px-2.5 py-2 whitespace-nowrap">
                        {macroMode === "cross_country" ? (
                          <>
                            <span className="font-semibold text-white">{iso}</span>
                            <span className="hidden font-sans text-slate-300 sm:inline">
                              {" "}
                              {countryNameMap.get(iso) ?? ""}
                            </span>
                          </>
                        ) : (
                          <span
                            className={`rounded border px-1.5 py-0.5 text-[11px] ${
                              mMeta?.badge ?? ""
                            }`}
                          >
                            {mMeta?.label ?? modelId}
                          </span>
                        )}
                      </td>
                      <td className="px-2 py-2 text-right text-slate-300">
                        {fmt(lastAct, 2, "%")}
                      </td>
                      {MACRO_HORIZONS.map((h) => {
                        const rec = fcstIndex.get(`${iso}|${macroIndicator}|${modelId}|${h}`);
                        return (
                          <td
                            key={h}
                            className={`px-2 py-2 text-right ${
                              h === 4 ? "font-bold text-cyan-200" : "text-slate-100"
                            }`}
                          >
                            {fmt(rec?.pointForecast, 2, "%")}
                          </td>
                        );
                      })}
                      <td className="px-2 py-2 text-right text-[11px] text-slate-300 whitespace-nowrap">
                        {f4 ? `[${fmt(f4.q10, 2)}, ${fmt(f4.q90, 2)}]` : "—"}
                      </td>
                      <td className={`px-2 py-2 text-right ${ratioClass(f4?.rmseRatioVsAr)}`}>
                        {f4?.rmseRatioVsAr !== null && f4?.rmseRatioVsAr !== undefined
                          ? `${f4.rmseRatioVsAr.toFixed(3)}x`
                          : "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* TABLE 3: SOVEREIGN YIELD CURVE & POLICY RATE PATH MATRIX */}
      {subTab === "yield_matrix" && (
        <div className="space-y-3 rounded-xl border border-slate-700/80 bg-slate-900 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex w-full flex-wrap items-center gap-2 sm:w-auto">
              <div className="flex rounded-lg border border-slate-700 bg-slate-950 p-0.5 text-xs">
                <button
                  onClick={() => setYieldMode("cross_country")}
                  className={`rounded-md px-2.5 py-1 ${
                    yieldMode === "cross_country"
                      ? "bg-orange-500/20 text-orange-100"
                      : "text-slate-300"
                  }`}
                >
                  Cross-Country Tenor Grid
                </button>
                <button
                  onClick={() => setYieldMode("curve_term")}
                  className={`rounded-md px-2.5 py-1 ${
                    yieldMode === "curve_term"
                      ? "bg-orange-500/20 text-orange-100"
                      : "text-slate-300"
                  }`}
                >
                  Full Curve Term Structure (1 Economy)
                </button>
              </div>

              {yieldMode === "cross_country" ? (
                <>
                  <select
                    value={yieldIndicator}
                    onChange={(e) => setYieldIndicator(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-orange-200 sm:w-auto"
                  >
                    {YIELD_INDICATORS.map((ind) => (
                      <option key={ind} value={ind}>
                        {INDICATOR_META[ind]?.label ?? ind}
                      </option>
                    ))}
                  </select>
                  <select
                    value={yieldModel}
                    onChange={(e) => setYieldModel(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-indigo-200 sm:w-auto"
                  >
                    {["ENSEMBLE_STACKED", "DRA_MACRO_DNS", "BVAR_GLP_SV_GLOBAL", "RW_YIELD"].map(
                      (mid) => (
                        <option key={mid} value={mid}>
                          {MODEL_META[mid]?.label ?? mid}
                        </option>
                      ),
                    )}
                  </select>
                </>
              ) : (
                <select
                  value={yieldSingleIso}
                  onChange={(e) => setYieldSingleIso(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white sm:w-auto"
                >
                  {availableIsos.map((iso) => (
                    <option key={iso} value={iso}>
                      {iso} — {countryNameMap.get(iso) ?? iso}
                    </option>
                  ))}
                </select>
              )}
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-700 text-[11px] text-slate-300">
                <tr>
                  <th className="sticky left-0 z-10 border-r border-slate-700/80 bg-slate-900 px-2.5 py-2">
                    {yieldMode === "cross_country" ? "Economy" : "Curve Tenor / Policy"}
                  </th>
                  <th className="px-2 py-2 text-right">Spot / Last</th>
                  {YIELD_HORIZONS.map((h) => {
                    const sample = fcstIndex.get(`USA|YIELD_10Y|ENSEMBLE_STACKED|${h}`);
                    return (
                      <th key={h} className="px-2 py-2 text-right">
                        +{h}Q
                        {sample && (
                          <div className="font-mono text-[11px] font-normal text-slate-400">
                            {sample.targetPeriod}
                          </div>
                        )}
                      </th>
                    );
                  })}
                  <th className="px-2 py-2 text-right">+4Q Change</th>
                  <th className="px-2 py-2 text-right">+4Q 80% Band</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 font-mono">
                {(yieldMode === "cross_country"
                  ? availableIsos.map((iso) => ({
                      iso,
                      ind: yieldIndicator,
                      modelId: yieldModel,
                    }))
                  : YIELD_INDICATORS.map((ind) => ({
                      iso: yieldSingleIso,
                      ind,
                      modelId: "ENSEMBLE_STACKED",
                    }))
                )
                  .filter(({ iso, ind, modelId }) =>
                    YIELD_HORIZONS.some((h) => fcstIndex.has(`${iso}|${ind}|${modelId}|${h}`)),
                  )
                  .map(({ iso, ind, modelId }) => {
                    const meta = INDICATOR_META[ind] ?? { label: ind, unit: "%", digits: 2 };
                    const isBps = meta.unit === "bps";
                    const suffix = isBps ? " bps" : "%";
                    const hist = actualHistory[`${iso}.${ind}`];
                    const lastAct =
                      hist && hist.values.length > 0 ? hist.values[hist.values.length - 1] : null;
                    const f4 = fcstIndex.get(`${iso}|${ind}|${modelId}|4`);
                    const chg4 =
                      f4 && lastAct !== null ? f4.pointForecast - lastAct : null;

                    return (
                      <tr
                        key={`${iso}-${ind}-${modelId}`}
                        onClick={() => focusFan(iso, ind, modelId)}
                        className="cursor-pointer hover:bg-slate-800/70"
                      >
                        <td className="sticky left-0 z-10 border-r border-slate-800 bg-slate-900 px-2.5 py-2 whitespace-nowrap">
                          {yieldMode === "cross_country" ? (
                            <>
                              <span className="font-semibold text-white">{iso}</span>
                              <span className="hidden font-sans text-slate-300 sm:inline">
                                {" "}
                                {countryNameMap.get(iso) ?? ""}
                              </span>
                            </>
                          ) : (
                            <span className="font-sans font-medium text-white">{meta.label}</span>
                          )}
                        </td>
                        <td className="px-2 py-2 text-right text-slate-300">
                          {fmt(lastAct, meta.digits, suffix)}
                        </td>
                        {YIELD_HORIZONS.map((h) => {
                          const rec = fcstIndex.get(`${iso}|${ind}|${modelId}|${h}`);
                          return (
                            <td
                              key={h}
                              className={`px-2 py-2 text-right ${
                                h === 4 ? "font-bold text-orange-200" : "text-slate-100"
                              }`}
                            >
                              {fmt(rec?.pointForecast, meta.digits, suffix)}
                            </td>
                          );
                        })}
                        <td className="px-2 py-2 text-right whitespace-nowrap">
                          {chg4 !== null ? (
                            <span className={chg4 >= 0 ? "text-rose-300" : "text-emerald-300"}>
                              {chg4 >= 0 ? "+" : ""}
                              {isBps ? `${chg4.toFixed(0)} bps` : `${(chg4 * 100).toFixed(0)} bps`}
                            </span>
                          ) : (
                            "—"
                          )}
                        </td>
                        <td className="px-2 py-2 text-right text-[11px] text-slate-300 whitespace-nowrap">
                          {f4
                            ? `[${fmt(f4.q10, meta.digits)}, ${fmt(f4.q90, meta.digits)}]`
                            : "—"}
                        </td>
                      </tr>
                    );
                  })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* TABLE 4: OUT-OF-SAMPLE BACKTEST ACCURACY LEADERBOARD */}
      {subTab === "backtest" && (
        <div className="space-y-3 rounded-xl border border-slate-700/80 bg-slate-900 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex w-full flex-wrap items-center gap-2 sm:w-auto">
              <BarChart3 className="h-4 w-4 text-emerald-400" />
              <select
                value={btIsoFilter}
                onChange={(e) => setBtIsoFilter(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white sm:w-auto"
              >
                <option value="ALL">All Forecasted Economies ({availableIsos.length})</option>
                {availableIsos.map((iso) => (
                  <option key={iso} value={iso}>
                    {iso} — {countryNameMap.get(iso) ?? iso}
                  </option>
                ))}
              </select>
              <select
                value={btIndFilter}
                onChange={(e) => setBtIndFilter(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-cyan-200 sm:w-auto"
              >
                <option value="ALL">All Forecasted Indicators</option>
                {Object.entries(INDICATOR_META).map(([k, v]) => (
                  <option key={k} value={k}>
                    {v.label}
                  </option>
                ))}
              </select>
              <select
                value={btHorizonFilter}
                onChange={(e) => setBtHorizonFilter(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-indigo-200 sm:w-auto"
              >
                <option value="ALL">All Backtest Horizons</option>
                <option value="1">+1Q Horizon</option>
                <option value="2">+2Q Horizon</option>
                <option value="4">+4Q Horizon</option>
              </select>
            </div>
            <span className="text-xs text-slate-300">
              {filteredBtMetrics.length} expanding-window OOS evaluations · Green RMSE Ratio &lt; 1.00 beats AR/RW
            </span>
          </div>

          <div className="max-h-[540px] overflow-auto rounded-lg border border-slate-700/80">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 z-20 border-b border-slate-700 bg-slate-900 text-[11px] text-slate-300">
                {btTable.getHeaderGroups().map((hg) => (
                  <tr key={hg.id}>
                    {hg.headers.map((header, idx) => (
                      <th
                        key={header.id}
                        onClick={header.column.getToggleSortingHandler()}
                        className={`cursor-pointer px-3 py-2.5 font-semibold select-none hover:text-cyan-300 ${
                          idx === 0
                            ? "sticky left-0 z-30 border-r border-slate-700/80 bg-slate-900"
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
                {btTable.getRowModel().rows.slice(0, 300).map((row) => (
                  <tr
                    key={row.id}
                    onClick={() =>
                      focusFan(
                        row.original.countryIso,
                        row.original.indicatorCode,
                        row.original.modelId,
                      )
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
        </div>
      )}
    </section>
  );
}
