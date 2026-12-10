import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ArrowUpRight, Clock, Download, Sparkles } from "lucide-react";
import type { ForecastFocusRequest } from "../App";
import type {
  BacktestMetricRecord,
  CountryMeta,
  ForecastRecord,
  ForecastsShard,
  WeoGdpRow,
  WeoQuarterCell,
  WindowAttributionBucket,
} from "../types";
import { FanChart, type FanPoint, type OverlayModelLine } from "./FanChart";
import { Card, CardBleed, CardSection } from "./ui/Card";
import { useRevealDetail } from "./ui/DetailSheet";
import { Segmented } from "./ui/Segmented";
import {
  InlineDetailRow,
  LensSwitcherBar,
  MobileSortSelect,
  type TableLensOption,
  useResponsiveLens,
} from "./ui/TablePrimitives";
import { compactPeriod } from "./ui/constants";

interface ForecastStudioProps {
  shard: ForecastsShard | null;
  countries: CountryMeta[];
  focusRequest?: ForecastFocusRequest | null;
}

type TableSubTab = "weo_gdp" | "nowcast" | "macro_matrix" | "yield_matrix" | "backtest";
type WeoLens = "annual" | "near_q" | "outer_q" | "all";
type NowcastLens = "ensemble" | "structural" | "bench_driver" | "all";
type MacroMatrixLens = "near" | "outer" | "fan_acc" | "all";
type YieldMatrixLens = "near" | "outer" | "all";
type BacktestLens = "summary" | "errors" | "all";
type BtSortId =
  | "rmseRatioVsBenchmark"
  | "rmse"
  | "mae"
  | "crps"
  | "directionalHitRate"
  | "ensembleWeight"
  | "countryIso";

const SUB_TAB_OPTIONS = [
  { value: "weo_gdp", shortLabel: "GDP", label: "1. Regional GDP" },
  { value: "nowcast", shortLabel: "Nowcast", label: "2. Nowcast (Q0/+1Q)" },
  { value: "macro_matrix", shortLabel: "Macro", label: "3. Macro Path (Q0–+8Q)" },
  { value: "yield_matrix", shortLabel: "Yields", label: "4. Yield & Rate Path" },
  { value: "backtest", shortLabel: "Backtest", label: "5. OOS Backtest" },
] as const;

const WEO_LENSES: readonly TableLensOption<WeoLens>[] = [
  { id: "annual", label: "Annual Averages", shortLabel: "Annual" },
  { id: "near_q", label: "Near Quarters", shortLabel: "Near Qs" },
  { id: "outer_q", label: "Outer Quarters", shortLabel: "Outer Qs" },
];

const NOWCAST_LENSES: readonly TableLensOption<NowcastLens>[] = [
  { id: "ensemble", label: "Ensemble & 80% Fan", shortLabel: "Ensemble" },
  { id: "structural", label: "Structural Models", shortLabel: "Structural" },
  { id: "bench_driver", label: "Benchmarks & 45D Driver", shortLabel: "Drivers" },
];

const MACRO_LENSES: readonly TableLensOption<MacroMatrixLens>[] = [
  { id: "near", label: "Near Path (Q-1..+2Q)", shortLabel: "Q-1–+2Q" },
  { id: "outer", label: "Outer Path (+3Q..+8Q)", shortLabel: "+3Q–+8Q" },
  { id: "fan_acc", label: "+4Q Fan & RMSE", shortLabel: "+4Q/Acc" },
];

const YIELD_PATH_LENSES: readonly TableLensOption<YieldMatrixLens>[] = [
  { id: "near", label: "Near Path (Spot..+4Q)", shortLabel: "Spot–+4Q" },
  { id: "outer", label: "Outer (+6Q, +8Q, Δ, Fan)", shortLabel: "+6Q–+8Q/Δ" },
];

const BT_LENSES: readonly TableLensOption<BacktestLens>[] = [
  { id: "summary", label: "Accuracy & Stack Weight", shortLabel: "Accuracy" },
  { id: "errors", label: "RMSE / MAE / CRPS / Hit%", shortLabel: "Errors" },
];

const BT_SORT_OPTIONS: readonly { id: BtSortId; label: string }[] = [
  { id: "rmseRatioVsBenchmark", label: "RMSE vs Benchmark" },
  { id: "rmse", label: "OOS RMSE" },
  { id: "mae", label: "OOS MAE" },
  { id: "crps", label: "CRPS" },
  { id: "directionalHitRate", label: "Directional Hit %" },
  { id: "ensembleWeight", label: "Stack Weight" },
  { id: "countryIso", label: "Economy (ISO)" },
];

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
  a.download = `econwatch_regional_gdp_${qBasis}.csv`;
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

const INDICATOR_META: Record<
  string,
  { label: string; shortLabel: string; unit: string; digits: number }
> = {
  GDP_REAL: { label: "Real GDP (YoY)", shortLabel: "GDP YoY", unit: "% YoY", digits: 2 },
  GDP_REAL_QOQ_SAAR: {
    label: "Real GDP (QoQ SAAR)",
    shortLabel: "GDP SAAR",
    unit: "% QoQ SAAR",
    digits: 2,
  },
  CPI_HEADLINE: { label: "Headline CPI (YoY)", shortLabel: "CPI YoY", unit: "% YoY", digits: 2 },
  CPI_CORE: { label: "Core CPI (YoY)", shortLabel: "Core CPI", unit: "% YoY", digits: 2 },
  UNEMPLOYMENT_RATE: {
    label: "Unemployment Rate",
    shortLabel: "Unemp.",
    unit: "%",
    digits: 2,
  },
  POLICY_RATE: {
    label: "Central Bank Policy Rate",
    shortLabel: "Policy Rate",
    unit: "%",
    digits: 2,
  },
  YIELD_02Y: { label: "2Y Sovereign Zero Yield", shortLabel: "2Y Zero", unit: "%", digits: 2 },
  YIELD_05Y: { label: "5Y Sovereign Zero Yield", shortLabel: "5Y Zero", unit: "%", digits: 2 },
  YIELD_10Y: { label: "10Y Sovereign Zero Yield", shortLabel: "10Y Zero", unit: "%", digits: 2 },
  YIELD_30Y: { label: "30Y Sovereign Zero Yield", shortLabel: "30Y Zero", unit: "%", digits: 2 },
  SLOPE_2S10S: { label: "2s10s Curve Slope", shortLabel: "2s10s Slope", unit: "bps", digits: 0 },
};

const MACRO_INDICATORS = [
  "GDP_REAL",
  "GDP_REAL_QOQ_SAAR",
  "CPI_HEADLINE",
  "CPI_CORE",
  "UNEMPLOYMENT_RATE",
  "POLICY_RATE",
];
const YIELD_INDICATORS = [
  "POLICY_RATE",
  "YIELD_02Y",
  "YIELD_05Y",
  "YIELD_10Y",
  "YIELD_30Y",
  "SLOPE_2S10S",
];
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

function originDateToPeriod(isoDate: string): string {
  const m = /^(\d{4})-(\d{2})/.exec(isoDate);
  if (!m) return "";
  const yr = Number(m[1]);
  const q = Math.floor((Number(m[2]) - 1) / 3) + 1;
  return `${yr}-Q${q}`;
}

function shiftQuarterPeriod(period: string, offset: number): string {
  const m = /^(\d{4})-Q([1-4])$/.exec(period);
  if (!m) return "";
  const totalQ = Number(m[1]) * 4 + (Number(m[2]) - 1) + offset;
  const yr = Math.floor(totalQ / 4);
  const q = ((totalQ % 4) + 4) % 4;
  return `${yr}-Q${q + 1}`;
}

function weoQuarterCellClass(q: WeoQuarterCell): string {
  if (q.value === null) return "text-slate-500";
  if (q.status === "backcast") {
    return "bg-cyan-500/10 font-medium text-cyan-200 shadow-[inset_3px_0_0_#38bdf8]";
  }
  if (q.isForecast) return "bg-cyan-500/10 font-medium text-cyan-200";
  return q.value < 0 ? "text-rose-300" : "text-slate-100";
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
  a.download = "econwatch_forecasts.csv";
  a.click();
  URL.revokeObjectURL(url);
}

export function ForecastStudio({ shard, countries, focusRequest }: ForecastStudioProps) {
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
  const { detailRef: fanCardRef, revealDetail: revealFan } = useRevealDetail();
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

  // External deep-link focus handler (applied once per unique nonce)
  const lastHandledNonceRef = useRef<number | null>(null);
  useEffect(() => {
    if (!focusRequest || lastHandledNonceRef.current === focusRequest.nonce) return;
    lastHandledNonceRef.current = focusRequest.nonce;
    setFanIso(focusRequest.iso);
    if (focusRequest.indicator) {
      setFanIndicator(focusRequest.indicator);
    }
  }, [focusRequest]);

  // Sub-table state & responsive lenses (`All` unlocked at `lg:` 1024px)
  const [subTab, setSubTab] = useState<TableSubTab>("weo_gdp");
  const [weoOnlyG10, setWeoOnlyG10] = useState<boolean>(false);
  const [weoQBasis, setWeoQBasis] = useState<"yoy" | "saar">("yoy");
  const [weoLens, setWeoLens] = useResponsiveLens<WeoLens>("annual", "all", 1024);
  const [expandedWeoIso, setExpandedWeoIso] = useState<string | null>(null);

  const [nowcastTarget, setNowcastTarget] = useState<
    "GDP_REAL" | "GDP_REAL_QOQ_SAAR" | "CPI_HEADLINE"
  >("GDP_REAL");
  const [nowcastHorizon, setNowcastHorizon] = useState<-1 | 0 | 1>(0);
  const [nowcastLens, setNowcastLens] = useResponsiveLens<NowcastLens>("ensemble", "all", 1024);
  const [expandedNowcastIso, setExpandedNowcastIso] = useState<string | null>(null);

  const [macroMode, setMacroMode] = useState<"cross_country" | "model_compare">("cross_country");
  const [macroIndicator, setMacroIndicator] = useState<string>("GDP_REAL");
  const [macroModel, setMacroModel] = useState<string>("ENSEMBLE_STACKED");
  const [macroSingleIso, setMacroSingleIso] = useState<string>("USA");
  const [macroLens, setMacroLens] = useResponsiveLens<MacroMatrixLens>("near", "all", 1024);
  const [expandedMacroKey, setExpandedMacroKey] = useState<string | null>(null);

  const [yieldMode, setYieldMode] = useState<"cross_country" | "curve_term">("cross_country");
  const [yieldIndicator, setYieldIndicator] = useState<string>("YIELD_10Y");
  const [yieldModel, setYieldModel] = useState<string>("ENSEMBLE_STACKED");
  const [yieldSingleIso, setYieldSingleIso] = useState<string>("USA");
  const [yieldLens, setYieldLens] = useResponsiveLens<YieldMatrixLens>("near", "all", 1024);
  const [expandedYieldKey, setExpandedYieldKey] = useState<string | null>(null);

  // Backtest leaderboard filters, sorting & lens
  const [btIsoFilter, setBtIsoFilter] = useState<string>("ALL");
  const [btIndFilter, setBtIndFilter] = useState<string>("ALL");
  const [btHorizonFilter, setBtHorizonFilter] = useState<string>("ALL");
  const [btSortId, setBtSortId] = useState<BtSortId>("rmseRatioVsBenchmark");
  const [btSortDesc, setBtSortDesc] = useState<boolean>(false);
  const [btLens, setBtLens] = useResponsiveLens<BacktestLens>("summary", "all", 1024);
  const [expandedBtKey, setExpandedBtKey] = useState<string | null>(null);

  const activeIso = availableIsos.includes(fanIso) ? fanIso : (availableIsos[0] ?? "USA");

  const originPeriod = useMemo(() => {
    if (shard?.originPeriod) return shard.originPeriod;
    if (shard?.weoGdpTable?.originPeriod) return shard.weoGdpTable.originPeriod;
    const maxOrig = forecasts.reduce((acc, f) => (f.originDate > acc ? f.originDate : acc), "");
    return maxOrig ? originDateToPeriod(maxOrig) : "";
  }, [shard, forecasts]);

  const fcstByPeriodIndex = useMemo(() => {
    const m = new Map<string, ForecastRecord>();
    for (const f of forecasts) {
      m.set(`${f.countryIso}|${f.indicatorCode}|${f.modelId}|${f.targetPeriod}`, f);
    }
    return m;
  }, [forecasts]);

  const dfmAnchorByIso = useMemo(() => {
    const m = new Map<string, ForecastRecord>();
    const gdpDfms = forecasts
      .filter(
        (f) =>
          f.modelId === "DFM_NOWCAST" &&
          (f.indicatorCode === "GDP_REAL_QOQ_SAAR" || f.indicatorCode === "GDP_REAL"),
      )
      .sort((a, b) => {
        const aHasAttr = a.drivers && typeof a.drivers.window_attribution === "object" ? 0 : 1;
        const bHasAttr = b.drivers && typeof b.drivers.window_attribution === "object" ? 0 : 1;
        if (aHasAttr !== bHasAttr) return aHasAttr - bHasAttr;
        const aIsSaar = a.indicatorCode === "GDP_REAL_QOQ_SAAR" ? 0 : 1;
        const bIsSaar = b.indicatorCode === "GDP_REAL_QOQ_SAAR" ? 0 : 1;
        if (aIsSaar !== bIsSaar) return aIsSaar - bIsSaar;
        return a.targetPeriod.localeCompare(b.targetPeriod);
      });
    for (const f of gdpDfms) {
      if (!m.has(f.countryIso)) m.set(f.countryIso, f);
    }
    return m;
  }, [forecasts]);

  const getForecastByOffset = useCallback(
    (iso: string, ind: string, modelId: string, hOffset: number): ForecastRecord | undefined => {
      if (!originPeriod) return undefined;
      const targetPer = shiftQuarterPeriod(originPeriod, hOffset);
      return targetPer ? fcstByPeriodIndex.get(`${iso}|${ind}|${modelId}|${targetPer}`) : undefined;
    },
    [originPeriod, fcstByPeriodIndex],
  );

  const getActualForPeriod = useCallback(
    (cid: string, targetPeriod: string): number | null => {
      const hist = actualHistory[cid];
      if (!hist || !targetPeriod) return null;
      const idx = hist.periods.indexOf(targetPeriod);
      if (idx < 0) return null;
      const v = hist.values[idx];
      return typeof v === "number" && Number.isFinite(v) ? v : null;
    },
    [actualHistory],
  );

  const prevPeriod = useMemo(
    () => (originPeriod ? shiftQuarterPeriod(originPeriod, -1) : ""),
    [originPeriod],
  );
  const next1Period = useMemo(
    () => (originPeriod ? shiftQuarterPeriod(originPeriod, 1) : ""),
    [originPeriod],
  );
  const hasActiveBackcast = useMemo(
    () =>
      Boolean(prevPeriod) &&
      availableIsos.some((iso) =>
        fcstByPeriodIndex.has(`${iso}|${nowcastTarget}|ENSEMBLE_STACKED|${prevPeriod}`),
      ),
    [prevPeriod, availableIsos, fcstByPeriodIndex, nowcastTarget],
  );
  const activeNowcastHorizon: -1 | 0 | 1 =
    nowcastHorizon === -1 && !hasActiveBackcast ? 0 : nowcastHorizon;

  const fanAvailableIndicators = useMemo(() => {
    const found = new Set(
      forecasts.filter((f) => f.countryIso === activeIso).map((f) => f.indicatorCode),
    );
    return Object.keys(INDICATOR_META).filter((k) => found.has(k));
  }, [forecasts, activeIso]);

  const activeFanIndicator = fanAvailableIndicators.includes(fanIndicator)
    ? fanIndicator
    : (fanAvailableIndicators[0] ?? "GDP_REAL");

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

  const fanPayload = useMemo(() => {
    const cid = `${activeIso}.${activeFanIndicator}`;
    const hist = actualHistory[cid];
    const matchingAll = forecasts.filter((f) => f.canonicalId === cid);
    const primRows = matchingAll
      .filter((f) => f.modelId === activeFanModel)
      .sort((a, b) => a.targetPeriod.localeCompare(b.targetPeriod));

    const primaryPoints: FanPoint[] = primRows.map((r) => ({
      period: r.targetPeriod,
      point: r.pointForecast,
      q10: r.q10,
      q25: r.q25,
      q75: r.q75,
      q90: r.q90,
      isBackcast: r.horizonBucket === "BACKCAST",
    }));

    const overlayLines: OverlayModelLine[] = fanOverlays
      .filter((m) => m !== activeFanModel && fanAvailableModels.includes(m))
      .map((m) => {
        const pts = matchingAll
          .filter((f) => f.modelId === m)
          .sort((a, b) => a.targetPeriod.localeCompare(b.targetPeriod))
          .map((r) => ({ period: r.targetPeriod, value: r.pointForecast }));
        const meta = MODEL_META[m] ?? { short: m, color: "#94a3b8" };
        return { modelId: m, label: meta.short, color: meta.color, points: pts };
      })
      .filter((l) => l.points.length > 0);

    const primaryRef =
      primRows.find((r) => r.targetPeriod === originPeriod) ?? primRows[0] ?? null;
    const buSorted = matchingAll
      .filter((f) => f.modelId === "BOTTOM_UP_GDP")
      .sort((a, b) => a.targetPeriod.localeCompare(b.targetPeriod));
    const buRef =
      activeFanIndicator === "GDP_REAL" || activeFanIndicator === "GDP_REAL_QOQ_SAAR"
        ? (buSorted[0] ?? null)
        : null;
    const dfmSorted = matchingAll
      .filter((f) => f.modelId === "DFM_NOWCAST")
      .sort((a, b) => {
        const aHasNews =
          a.drivers &&
          (typeof a.drivers.window_attribution === "object" ||
            typeof a.drivers.news_1m_revision_pp === "number")
            ? 0
            : 1;
        const bHasNews =
          b.drivers &&
          (typeof b.drivers.window_attribution === "object" ||
            typeof b.drivers.news_1m_revision_pp === "number")
            ? 0
            : 1;
        if (aHasNews !== bHasNews) return aHasNews - bHasNews;
        return a.targetPeriod.localeCompare(b.targetPeriod);
      });
    const dfmRef = dfmSorted[0] ?? null;
    const dfmGdpRef = dfmAnchorByIso.get(activeIso) ?? null;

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
  }, [
    activeIso,
    activeFanIndicator,
    activeFanModel,
    fanOverlays,
    fanAvailableModels,
    forecasts,
    actualHistory,
    originPeriod,
    dfmAnchorByIso,
  ]);

  const kpiStats = useMemo(() => {
    const ensRows = backtestMetrics.filter(
      (b) => b.modelId === "ENSEMBLE_STACKED" && b.rmseRatioVsBenchmark !== null,
    );
    const ensBeats = ensRows.filter((b) => (b.rmseRatioVsBenchmark ?? 9) < 1.0).length;
    const ensAvgRatio =
      ensRows.length > 0
        ? ensRows.reduce((acc, r) => acc + (r.rmseRatioVsBenchmark ?? 1), 0) / ensRows.length
        : null;
    return {
      economiesCount: availableIsos.length,
      forecastsCount: forecasts.length,
      ensBeatsPct: ensRows.length ? Math.round((ensBeats / ensRows.length) * 100) : null,
      ensAvgRatio,
      originDate: forecasts[0]?.originDate ?? "—",
    };
  }, [backtestMetrics, availableIsos.length, forecasts]);

  // Filtered & Sorted Backtest Metrics
  const sortedBtMetrics = useMemo(() => {
    const filtered = backtestMetrics.filter((r) => {
      if (btIsoFilter !== "ALL" && r.countryIso !== btIsoFilter) return false;
      if (btIndFilter !== "ALL" && r.indicatorCode !== btIndFilter) return false;
      if (btHorizonFilter !== "ALL" && String(r.horizonSteps) !== btHorizonFilter) return false;
      return true;
    });

    const dir = btSortDesc ? -1 : 1;
    return [...filtered].sort((a, b) => {
      if (btSortId === "countryIso") {
        return a.countryIso.localeCompare(b.countryIso) * dir;
      }
      const av = (a[btSortId] as number | null | undefined) ?? (btSortDesc ? -Infinity : Infinity);
      const bv = (b[btSortId] as number | null | undefined) ?? (btSortDesc ? -Infinity : Infinity);
      return (av - bv) * dir;
    });
  }, [backtestMetrics, btIsoFilter, btIndFilter, btHorizonFilter, btSortId, btSortDesc]);

  const focusFan = (iso: string, ind: string, model?: string, reveal = false) => {
    setFanIso(iso);
    setFanIndicator(ind);
    if (model) setFanPrimaryModel(model);
    if (reveal) {
      revealFan();
    }
  };

  const toggleOverlay = (mid: string) => {
    setFanOverlays((prev) =>
      prev.includes(mid) ? prev.filter((x) => x !== mid) : [...prev, mid],
    );
  };

  if (!shard || forecasts.length === 0) {
    return (
      <Card className="text-xs text-slate-300">
        No forecasts published yet. Run{" "}
        <code className="text-cyan-300">uv run econwatch forecast run --tier CORE</code> followed by{" "}
        <code className="text-cyan-300">uv run econwatch publish</code>.
      </Card>
    );
  }

  const indMeta = INDICATOR_META[activeFanIndicator] ?? {
    label: activeFanIndicator,
    shortLabel: activeFanIndicator,
    unit: "%",
    digits: 2,
  };
  const primaryMeta = MODEL_META[activeFanModel] ?? {
    label: activeFanModel,
    short: activeFanModel,
    color: "#22d3ee",
    badge: "",
  };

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

  const toggleBtSort = (id: BtSortId) => {
    if (btSortId === id) {
      setBtSortDesc((p) => !p);
    } else {
      setBtSortId(id);
      setBtSortDesc(id === "directionalHitRate" || id === "ensembleWeight");
    }
  };

  return (
    <section className="space-y-4">
      {/* Top KPI Summary Card */}
      <Card>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          <div className="min-w-0">
            <div className="truncate text-[11px] font-medium text-slate-400">Forecast Universe</div>
            <div className="mt-0.5 font-mono text-base font-bold text-white sm:text-lg">
              {kpiStats.economiesCount}{" "}
              <span className="text-[11px] font-normal text-cyan-300">Econ</span>
            </div>
          </div>
          <div className="min-w-0">
            <div className="truncate text-[11px] font-medium text-slate-400">
              Active Projections
            </div>
            <div className="mt-0.5 font-mono text-base font-bold text-white sm:text-lg">
              {kpiStats.forecastsCount.toLocaleString()}
            </div>
          </div>
          <div className="min-w-0">
            <div className="truncate text-[11px] font-medium text-slate-400">Model Suite</div>
            <div className="mt-0.5 font-mono text-base font-bold text-indigo-300 sm:text-lg">
              5 + <span className="text-xs text-cyan-300">Stack</span>
            </div>
          </div>
          <div className="min-w-0">
            <div className="truncate text-[11px] font-medium text-slate-400">
              Ensemble RMSE/Bench
            </div>
            <div
              className={`mt-0.5 font-mono text-base font-bold sm:text-lg ${ratioClass(kpiStats.ensAvgRatio)}`}
            >
              {kpiStats.ensAvgRatio !== null ? `${kpiStats.ensAvgRatio.toFixed(3)}x` : "—"}
            </div>
          </div>
          <div className="min-w-0">
            <div className="truncate text-[11px] font-medium text-slate-400">Beats AR/RW</div>
            <div className="mt-0.5 font-mono text-base font-bold text-emerald-300 sm:text-lg">
              {kpiStats.ensBeatsPct !== null ? `${kpiStats.ensBeatsPct}%` : "—"}{" "}
              <span className="text-[11px] font-normal text-slate-400">cells</span>
            </div>
          </div>
          <div className="min-w-0">
            <div className="flex items-center justify-between gap-1 text-[11px] font-medium text-slate-400">
              <span className="truncate">Origin</span>
              <button
                type="button"
                onClick={() => exportForecastsCsv(forecasts)}
                className="inline-flex shrink-0 items-center gap-1 rounded border border-slate-700 bg-slate-800 px-1.5 py-0.5 text-[11px] text-cyan-200 hover:bg-slate-700"
                title="Download all projections as CSV"
              >
                <Download className="h-3 w-3" /> CSV
              </button>
            </div>
            <div className="mt-0.5 truncate font-mono text-sm font-bold text-slate-100 sm:text-base">
              {kpiStats.originDate}
            </div>
          </div>
        </div>
      </Card>

      {/* Interactive Fan-Chart Studio + Model Attribution Panel */}
      <div
        ref={fanCardRef}
        className="grid min-w-0 scroll-mt-[calc(var(--header-h)+12px)] grid-cols-1 gap-4 xl:grid-cols-12"
      >
        <Card className="space-y-3 xl:col-span-8">
          <div className="space-y-2">
            <div className="grid min-w-0 grid-cols-1 gap-2 sm:grid-cols-2 lg:flex lg:flex-wrap lg:items-center">
              <select
                aria-label="Forecast economy"
                value={activeIso}
                onChange={(e) => setFanIso(e.target.value)}
                className="min-h-8 w-full min-w-0 truncate rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs font-semibold text-white lg:w-auto"
              >
                {availableIsos.map((iso) => (
                  <option key={iso} value={iso}>
                    {iso} — {countryNameMap.get(iso) ?? iso}
                  </option>
                ))}
              </select>

              <select
                aria-label="Forecast indicator"
                value={activeFanIndicator}
                onChange={(e) => setFanIndicator(e.target.value)}
                className="min-h-8 w-full min-w-0 truncate rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-cyan-200 lg:w-auto"
              >
                {fanAvailableIndicators.map((ind) => (
                  <option key={ind} value={ind}>
                    {INDICATOR_META[ind]?.label ?? ind}
                  </option>
                ))}
              </select>

              <select
                aria-label="Primary fan model"
                value={activeFanModel}
                onChange={(e) => setFanPrimaryModel(e.target.value)}
                className="min-h-8 w-full min-w-0 truncate rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-indigo-200 sm:col-span-2 lg:w-auto"
              >
                {fanAvailableModels.map((mid) => (
                  <option key={mid} value={mid}>
                    Fan: {MODEL_META[mid]?.label ?? mid}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex min-w-0 flex-wrap items-center gap-1.5">
              <span className="text-[11px] font-medium tracking-wider text-slate-400 uppercase">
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
                      type="button"
                      onClick={() => toggleOverlay(mid)}
                      className={`min-h-7 rounded-md border px-2 py-0.5 text-[11px] font-medium transition ${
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
            subtitle={`Primary: ${primaryMeta.label} (${indMeta.unit}) · ${
              activeFanModel === "ENSEMBLE_STACKED" &&
              fanPayload.primaryRef?.drivers?.conformalized_bands === true
                ? "50% & 80% Conformal-Style Bands"
                : "50% & 80% Uncertainty Bands"
            }`}
            unitLabel={indMeta.unit}
            historyPeriods={fanPayload.historyPeriods}
            historyValues={fanPayload.historyValues}
            primaryModelLabel={primaryMeta.short}
            primaryPoints={fanPayload.primaryPoints}
            overlays={fanPayload.overlayLines}
            height={360}
          />
        </Card>

        {/* Right Side Attribution & Drivers Inspector (Flattened via CardSections) */}
        <Card className="space-y-3 xl:col-span-4">
          <div className="flex items-center justify-between gap-2">
            <h3 className="flex items-center gap-1.5 text-xs font-semibold tracking-wider text-slate-100 uppercase">
              <Sparkles className="h-3.5 w-3.5 shrink-0 text-cyan-400" />
              <span>Model Diagnostics &amp; Drivers</span>
            </h3>
            <span className="truncate font-mono text-[11px] text-cyan-300">{fanPayload.cid}</span>
          </div>

          {/* Banbura-Modugno Per-Variable N-Day Forecast Revision Attribution */}
          {activeAttrBucket && (
            <CardSection className="space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-1.5">
                <span className="flex items-center gap-1.5 text-xs font-semibold text-cyan-200">
                  <Clock className="h-3.5 w-3.5 shrink-0 text-cyan-400" />
                  <span>
                    What Drove {activeIso} GDP
                    {fanPayload.dfmGdpRef?.targetPeriod
                      ? ` (${compactPeriod(fanPayload.dfmGdpRef.targetPeriod)})`
                      : ""}
                    ?
                  </span>
                </span>
                <div className="grid grid-cols-4 gap-0.5 rounded-md border border-slate-700 bg-slate-950 p-0.5 text-[11px]">
                  {(["30d", "45d", "60d", "90d"] as const).map((win) => (
                    <button
                      key={win}
                      type="button"
                      onClick={() => setAttrWindow(win)}
                      disabled={!windowAttributionMap?.[win]}
                      className={`rounded px-1.5 py-0.5 font-mono font-medium transition ${
                        attrWindow === win
                          ? "bg-cyan-500/25 text-cyan-100"
                          : windowAttributionMap?.[win]
                            ? "text-slate-300 hover:text-white"
                            : "cursor-not-allowed text-slate-600"
                      }`}
                    >
                      {win.toUpperCase()}
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex flex-wrap items-baseline justify-between gap-1.5 rounded-md border border-slate-800 bg-slate-950/85 px-2.5 py-1.5 text-[11px]">
                <span className="text-slate-300">
                  Since <span className="font-mono text-slate-100">{activeAttrBucket.cutoffDate}</span>{" "}
                  ({activeAttrBucket.baselineSaar.toFixed(2)}% →{" "}
                  {activeAttrBucket.currentSaar.toFixed(2)}% SAAR)
                </span>
                <span
                  className={`font-mono font-bold ${
                    activeAttrBucket.totalRevisionSaarPp >= 0 ? "text-emerald-300" : "text-rose-300"
                  }`}
                >
                  {activeAttrBucket.totalRevisionSaarPp >= 0 ? "+" : ""}
                  {showSaarAttr
                    ? `${activeAttrBucket.totalRevisionSaarPp.toFixed(2)}pp SAAR`
                    : `${activeAttrBucket.totalRevisionYoyPp >= 0 ? "+" : ""}${activeAttrBucket.totalRevisionYoyPp.toFixed(2)}pp YoY`}
                </span>
              </div>

              {activeAttrBucket.drivers.length > 0 ? (
                <div className="space-y-1.5">
                  {(() => {
                    const topRows = activeAttrBucket.drivers.slice(0, 6);
                    const maxAbs = Math.max(
                      0.1,
                      ...topRows.map((d) =>
                        Math.abs(showSaarAttr ? d.impactSaarPp : d.impactYoyPp),
                      ),
                    );
                    return topRows.map((d, idx) => {
                      const val = showSaarAttr ? d.impactSaarPp : d.impactYoyPp;
                      const pos = val >= 0;
                      const barPct = Math.min(
                        100,
                        Math.max(5, Math.round((Math.abs(val) / maxAbs) * 100)),
                      );
                      return (
                        <div key={d.variable} className="space-y-0.5 text-[11px]">
                          <div className="flex min-w-0 items-center justify-between gap-2">
                            <span className="min-w-0 truncate font-medium text-slate-200">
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
                            <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-950">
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
                  No new monthly indicator releases fell inside the last{" "}
                  {activeAttrBucket.windowDays} days.
                </div>
              )}
            </CardSection>
          )}

          {/* Convex Stacking Weights */}
          {stackingWeights && (
            <CardSection className="space-y-1.5">
              <div className="flex items-center justify-between gap-2 text-[11px]">
                <span className="font-semibold text-cyan-200">OOS Convex Stacking Weights</span>
                <span className="rounded bg-cyan-500/20 px-1.5 py-0.5 font-mono text-[11px] text-cyan-200">
                  {fanPayload.primaryRef?.drivers?.conformalized_bands === true
                    ? "Empirical Bands"
                    : "Gaussian Fallback"}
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
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-950">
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
            </CardSection>
          )}

          {/* Bottom-Up Real GDP Expenditure Contributions */}
          {buContribs && (
            <CardSection className="space-y-1.5">
              <div className="flex items-center justify-between gap-2 text-[11px]">
                <span className="truncate font-semibold text-emerald-200">
                  Bottom-Up GDP Bridge ({fanPayload.buRef?.targetPeriod})
                </span>
                <span className="shrink-0 font-mono font-bold text-white">
                  {fmt(fanPayload.buRef?.pointForecast, 2, "%")}
                </span>
              </div>
              <div className="space-y-1">
                {Object.entries(buContribs)
                  .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
                  .map(([comp, pp]) => {
                    const pos = pp >= 0;
                    const barPct = Math.min(100, Math.round((Math.abs(pp) / 2.5) * 100));
                    return (
                      <div key={comp} className="flex min-w-0 items-center gap-2 text-[11px]">
                        <span className="w-24 shrink-0 truncate text-slate-200 sm:w-28">
                          {comp}
                        </span>
                        <div className="flex min-w-0 flex-1 items-center">
                          <div className="h-2 w-full overflow-hidden rounded bg-slate-950">
                            <div
                              className={`h-full rounded ${pos ? "bg-emerald-400" : "bg-rose-400"}`}
                              style={{ width: `${Math.max(4, barPct)}%` }}
                            />
                          </div>
                        </div>
                        <span
                          className={`w-13 shrink-0 text-right font-mono ${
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
            </CardSection>
          )}

          {/* DFM 1-Month Release News Revision */}
          {fanPayload.dfmRef && !activeAttrBucket && (
            <CardSection className="space-y-1.5 text-[11px]">
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold text-pink-200">
                  DFM-MQ Nowcast ({fanPayload.dfmRef.targetPeriod})
                </span>
                <span className="font-mono font-bold text-white">
                  {fmt(fanPayload.dfmRef.pointForecast, 2, "%")}
                </span>
              </div>
              {dfmNewsDelta !== null && (
                <div className="flex items-center justify-between text-slate-300">
                  <span>1-Month News Δ:</span>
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
                <div className="flex flex-wrap gap-1">
                  {dfmLatestReleases.slice(0, 4).map((rel) => (
                    <span
                      key={rel}
                      className="rounded bg-slate-950 px-1.5 py-0.5 font-mono text-[11px] text-slate-200"
                    >
                      {rel}
                    </span>
                  ))}
                </div>
              )}
            </CardSection>
          )}

          {/* Raw Driver KV for non-ensemble individual models */}
          {fanPayload.primaryRef?.drivers && !stackingWeights && (
            <CardSection className="space-y-1.5 text-[11px]">
              <div className="font-semibold text-indigo-200">
                {primaryMeta.short} Calibration Parameters
              </div>
              <div className="grid grid-cols-1 gap-x-3 gap-y-1 font-mono text-[11px] min-[380px]:grid-cols-2">
                {Object.entries(fanPayload.primaryRef.drivers)
                  .filter(([, v]) => typeof v === "number" || typeof v === "string")
                  .slice(0, 8)
                  .map(([k, v]) => (
                    <div key={k} className="flex min-w-0 justify-between gap-1">
                      <span className="truncate text-slate-300">{k.replaceAll("_", " ")}:</span>
                      <span className="max-w-[55%] truncate text-slate-100">
                        {typeof v === "number" ? v.toFixed(3) : String(v)}
                      </span>
                    </div>
                  ))}
              </div>
            </CardSection>
          )}
        </Card>
      </div>

      {/* 5 Dedicated Forecast Tables Switcher (Zero-Scroll Segmented Grid: 3+2 <380px, 5-col >=380px) */}
      <Segmented
        options={SUB_TAB_OPTIONS}
        value={subTab}
        onChange={setSubTab}
        wrapFiveBelow380
        accent="indigo"
        ariaLabel="Forecast matrix tables"
      />

      {/* TABLE #11: IMF WEO-STYLE REGIONAL REAL GDP REPORT */}
      {subTab === "weo_gdp" && shard.weoGdpTable && (
        <Card className="space-y-3">
          <div className="space-y-2">
            <div className="flex min-w-0 flex-wrap items-start justify-between gap-2">
              <div className="min-w-0">
                <h3 className="text-sm font-semibold text-white">
                  Global Real GDP Growth — Annual &amp; Quarterly Path (
                  {weoQBasis === "saar" ? "QoQ SAAR %" : "YoY %"})
                </h3>
                <p className="mt-0.5 text-[11px] text-slate-300">
                  Annual ({shard.weoGdpTable.priorYear}, {shard.weoGdpTable.currentYear}E,{" "}
                  {shard.weoGdpTable.nextYear}F) = annual-average YoY %.{" "}
                  <span className="rounded bg-cyan-500/15 px-1 font-medium text-cyan-200">
                    Cyan
                  </span>{" "}
                  = Forecast ·{" "}
                  <span className="rounded bg-cyan-500/10 px-1 font-medium text-cyan-200 shadow-[inset_3px_0_0_#38bdf8]">
                    Tick
                  </span>{" "}
                  = Backcast.
                </p>
              </div>
              <button
                type="button"
                onClick={() =>
                  exportWeoGdpCsv(
                    shard.weoGdpTable!.rows.filter(
                      (r) => !weoOnlyG10 || availableIsoSet.has(r.countryIso),
                    ),
                    shard.weoGdpTable!.quarterHeaders,
                    weoQBasis,
                  )
                }
                className="inline-flex min-h-8 shrink-0 items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-cyan-200 hover:bg-slate-800"
              >
                <Download className="h-3.5 w-3.5" /> CSV
              </button>
            </div>

            <div className="grid min-w-0 grid-cols-1 gap-2 sm:flex sm:flex-wrap sm:items-center sm:justify-between">
              <div className="grid min-w-0 grid-cols-1 gap-2 sm:flex sm:flex-wrap sm:items-center">
                <Segmented
                  options={[
                    { value: "yoy", shortLabel: "Qtr: YoY %", label: "Quarters: YoY %" },
                    { value: "saar", shortLabel: "Qtr: SAAR %", label: "Quarters: QoQ SAAR %" },
                  ]}
                  value={weoQBasis}
                  onChange={setWeoQBasis}
                  accent="indigo"
                  ariaLabel="Quarterly GDP growth basis"
                  className="w-full sm:w-auto"
                />

                <Segmented
                  options={[
                    { value: "all", shortLabel: "All 49", label: "All 49 Economies" },
                    {
                      value: "fcst",
                      shortLabel: `Modeled (${availableIsos.length})`,
                      label: `Forecasted (${availableIsos.length})`,
                    },
                  ]}
                  value={weoOnlyG10 ? "fcst" : "all"}
                  onChange={(v) => setWeoOnlyG10(v === "fcst")}
                  ariaLabel="Regional GDP universe filter"
                  className="w-full sm:w-auto"
                />
              </div>

              <LensSwitcherBar
                lenses={WEO_LENSES}
                activeLens={weoLens}
                onChange={setWeoLens}
                allLens={{ id: "all", label: "All (11)", minScreen: "lg" }}
                label="Period:"
              />
            </div>
          </div>

          <CardBleed className="border-t border-slate-800">
            <table className="w-full table-fixed text-left text-xs">
              <thead className="border-b-2 border-slate-700 bg-slate-900 text-[11px] text-slate-300">
                {weoLens === "annual" && (
                  <tr>
                    <th className="w-[34%] px-3 py-2 font-semibold text-slate-100 md:px-4">
                      Economy
                    </th>
                    <th className="w-[22%] px-1.5 py-2 text-right font-semibold text-slate-100">
                      {shard.weoGdpTable.priorYear}
                    </th>
                    <th className="w-[22%] px-1.5 py-2 text-right font-semibold text-cyan-200">
                      {shard.weoGdpTable.currentYear}E
                    </th>
                    <th className="w-[22%] px-3 py-2 text-right font-semibold text-indigo-200 md:px-4">
                      {shard.weoGdpTable.nextYear}F
                    </th>
                  </tr>
                )}
                {(weoLens === "near_q" || weoLens === "outer_q") && (
                  <tr>
                    <th className="w-[31%] px-3 py-2 font-semibold text-slate-100 md:px-4">
                      Economy
                    </th>
                    {shard.weoGdpTable.quarterHeaders
                      .slice(weoLens === "near_q" ? 0 : 3, weoLens === "near_q" ? 3 : 6)
                      .map((qh) => (
                        <th
                          key={qh}
                          className="w-[23%] px-1.5 py-2 text-right font-mono text-slate-200"
                        >
                          {compactPeriod(qh)}
                        </th>
                      ))}
                  </tr>
                )}
                {weoLens === "all" && (
                  <tr>
                    <th className="w-[14%] px-3 py-2 font-semibold text-slate-100">Economy</th>
                    <th className="w-[10%] px-1.5 py-2 text-center text-slate-400">Src/Latest</th>
                    <th className="w-[8%] border-l border-slate-700/80 px-1.5 py-2 text-right text-slate-200">
                      {shard.weoGdpTable.priorYear}
                    </th>
                    <th className="w-[8%] px-1.5 py-2 text-right text-cyan-200">
                      {shard.weoGdpTable.currentYear}E
                    </th>
                    <th className="w-[8%] border-r border-slate-700/80 px-1.5 py-2 text-right text-indigo-200">
                      {shard.weoGdpTable.nextYear}F
                    </th>
                    {shard.weoGdpTable.quarterHeaders.map((qh) => (
                      <th
                        key={qh}
                        className="w-[8.6%] px-1.5 py-2 text-right font-mono text-slate-200"
                      >
                        {compactPeriod(qh)}
                      </th>
                    ))}
                  </tr>
                )}
              </thead>

              <tbody className="divide-y divide-slate-800/70">
                {WEO_REGION_GROUPS.map((grp) => {
                  const rowByIso = new Map(shard.weoGdpTable!.rows.map((r) => [r.countryIso, r]));
                  const grpRows = grp.isos
                    .map((iso) => rowByIso.get(iso))
                    .filter(
                      (r): r is WeoGdpRow =>
                        Boolean(r) && (!weoOnlyG10 || availableIsoSet.has(r!.countryIso)),
                    );
                  if (grpRows.length === 0) return null;

                  const avgCol = (vals: (number | null)[]) => {
                    const clean = vals.filter((v): v is number => v !== null && Number.isFinite(v));
                    return clean.length > 0
                      ? clean.reduce((a, b) => a + b, 0) / clean.length
                      : null;
                  };
                  const regPrior = avgCol(grpRows.map((r) => r.priorYearAvg));
                  const regPriorIsEst = grpRows.some((r) => Boolean(r.priorYearIsEst));
                  const regCurr = avgCol(grpRows.map((r) => r.currentYearEst));
                  const regNext = avgCol(grpRows.map((r) => r.nextYearFcst));
                  const colCount = weoLens === "all" ? 11 : 4;

                  return (
                    <Fragment key={grp.title}>
                      <tr className="bg-slate-800/90 font-semibold text-cyan-200">
                        <td
                          colSpan={weoLens === "all" ? 2 : 1}
                          className="truncate px-3 py-1.5 text-[11px] tracking-wider uppercase md:px-4"
                        >
                          {grp.title} ({grpRows.length})
                        </td>
                        {weoLens === "annual" && (
                          <>
                            <td
                              className={`px-1.5 py-1.5 text-right font-mono text-[11px] ${
                                regPriorIsEst ? "text-cyan-200" : "text-slate-200"
                              }`}
                            >
                              {fmt(regPrior, 2, "%")}
                            </td>
                            <td className="px-1.5 py-1.5 text-right font-mono text-[11px] text-cyan-200">
                              {fmt(regCurr, 2, "%")}
                            </td>
                            <td className="px-3 py-1.5 text-right font-mono text-[11px] text-indigo-200 md:px-4">
                              {fmt(regNext, 2, "%")}
                            </td>
                          </>
                        )}
                        {(weoLens === "near_q" || weoLens === "outer_q") &&
                          [0, 1, 2].map((offset) => {
                            const qi = (weoLens === "near_q" ? 0 : 3) + offset;
                            const qHasEst = grpRows.some((r) => {
                              const qArr =
                                weoQBasis === "saar" && r.quartersSaar
                                  ? r.quartersSaar
                                  : r.quarters;
                              return Boolean(qArr[qi]?.isForecast);
                            });
                            const qAvg = avgCol(
                              grpRows.map((r) => {
                                const qArr =
                                  weoQBasis === "saar" && r.quartersSaar
                                    ? r.quartersSaar
                                    : r.quarters;
                                return qArr[qi]?.value ?? null;
                              }),
                            );
                            return (
                              <td
                                key={qi}
                                className={`px-1.5 py-1.5 text-right font-mono text-[11px] ${
                                  qHasEst ? "text-cyan-200" : "text-slate-200"
                                }`}
                              >
                                {fmt(qAvg, 2, "%")}
                              </td>
                            );
                          })}
                        {weoLens === "all" && (
                          <>
                            <td
                              className={`border-l border-slate-700/80 px-1.5 py-1.5 text-right font-mono text-[11px] ${
                                regPriorIsEst ? "text-cyan-200" : "text-slate-200"
                              }`}
                            >
                              {fmt(regPrior, 2, "%")}
                            </td>
                            <td className="px-1.5 py-1.5 text-right font-mono text-[11px] text-cyan-200">
                              {fmt(regCurr, 2, "%")}
                            </td>
                            <td className="border-r border-slate-700/80 px-1.5 py-1.5 text-right font-mono text-[11px] text-indigo-200">
                              {fmt(regNext, 2, "%")}
                            </td>
                            {shard.weoGdpTable!.quarterHeaders.map((qh, qi) => {
                              const qHasEst = grpRows.some((r) => {
                                const qArr =
                                  weoQBasis === "saar" && r.quartersSaar
                                    ? r.quartersSaar
                                    : r.quarters;
                                return Boolean(qArr[qi]?.isForecast);
                              });
                              const qAvg = avgCol(
                                grpRows.map((r) => {
                                  const qArr =
                                    weoQBasis === "saar" && r.quartersSaar
                                      ? r.quartersSaar
                                      : r.quarters;
                                  return qArr[qi]?.value ?? null;
                                }),
                              );
                              return (
                                <td
                                  key={qh}
                                  className={`px-1.5 py-1.5 text-right font-mono text-[11px] ${
                                    qHasEst ? "text-cyan-200" : "text-slate-200"
                                  }`}
                                >
                                  {fmt(qAvg, 2, "%")}
                                </td>
                              );
                            })}
                          </>
                        )}
                      </tr>

                      {grpRows.map((r) => {
                        const clickable = availableIsoSet.has(r.countryIso);
                        const targetGdpInd =
                          weoQBasis === "saar" ? "GDP_REAL_QOQ_SAAR" : "GDP_REAL";
                        const qCells =
                          weoQBasis === "saar" && r.quartersSaar ? r.quartersSaar : r.quarters;
                        const isExpanded = expandedWeoIso === r.countryIso;
                        const isFocused =
                          activeIso === r.countryIso && activeFanIndicator === targetGdpInd;

                        return (
                          <Fragment key={r.countryIso}>
                            <tr
                              tabIndex={0}
                              onClick={() => {
                                if (clickable) {
                                  focusFan(r.countryIso, targetGdpInd, "ENSEMBLE_STACKED", false);
                                }
                                setExpandedWeoIso((prev) =>
                                  prev === r.countryIso ? null : r.countryIso,
                                );
                              }}
                              onKeyDown={(e) => {
                                if (e.key === "Enter" || e.key === " ") {
                                  e.preventDefault();
                                  if (clickable) {
                                    focusFan(r.countryIso, targetGdpInd, "ENSEMBLE_STACKED", false);
                                  }
                                  setExpandedWeoIso((prev) =>
                                    prev === r.countryIso ? null : r.countryIso,
                                  );
                                }
                              }}
                              className={`cursor-pointer transition hover:bg-slate-800/65 focus:bg-slate-800/65 focus:outline-none ${
                                isFocused || isExpanded
                                  ? "bg-cyan-500/12 ring-1 ring-inset ring-cyan-500/35"
                                  : ""
                              }`}
                            >
                              <td className="truncate px-3 py-1.5 md:px-4">
                                <div className="truncate">
                                  <span className="font-mono font-semibold text-white">
                                    {r.countryIso}
                                  </span>
                                  <span className="hidden text-slate-300 sm:inline">
                                    {" "}
                                    {r.countryName}
                                  </span>
                                </div>
                                {weoLens !== "all" && (
                                  <div className="truncate font-mono text-[11px] text-slate-400">
                                    {compactPeriod(r.latestPeriod)}
                                  </div>
                                )}
                              </td>

                              {weoLens === "annual" && (
                                <>
                                  <td
                                    className={`px-1.5 py-1.5 text-right font-mono ${
                                      r.priorYearIsEst
                                        ? "bg-cyan-500/10 font-medium text-cyan-200 shadow-[inset_3px_0_0_#38bdf8]"
                                        : "text-slate-200"
                                    }`}
                                  >
                                    {fmt(r.priorYearAvg, 2, "%")}
                                  </td>
                                  <td
                                    className={`px-1.5 py-1.5 text-right font-mono font-semibold ${
                                      r.currentYearIsEst
                                        ? "bg-cyan-500/10 text-cyan-200"
                                        : "text-white"
                                    }`}
                                  >
                                    {fmt(r.currentYearEst, 2, "%")}
                                  </td>
                                  <td className="bg-indigo-500/10 px-3 py-1.5 text-right font-mono font-medium text-indigo-200 md:px-4">
                                    {fmt(r.nextYearFcst, 2, "%")}
                                  </td>
                                </>
                              )}

                              {(weoLens === "near_q" || weoLens === "outer_q") &&
                                qCells
                                  .slice(weoLens === "near_q" ? 0 : 3, weoLens === "near_q" ? 3 : 6)
                                  .map((q) => (
                                    <td
                                      key={q.period}
                                      className={`px-1.5 py-1.5 text-right font-mono ${weoQuarterCellClass(q)}`}
                                    >
                                      {fmt(q.value, 2, "%")}
                                    </td>
                                  ))}

                              {weoLens === "all" && (
                                <>
                                  <td className="truncate px-1.5 py-1.5 text-center font-mono text-[11px] text-slate-400">
                                    {r.provider.replace("_DIRECT", "").replace("_WDS", "")} ·{" "}
                                    {compactPeriod(r.latestPeriod)}
                                  </td>
                                  <td
                                    className={`border-l border-slate-800 px-1.5 py-1.5 text-right font-mono ${
                                      r.priorYearIsEst
                                        ? "bg-cyan-500/10 font-medium text-cyan-200 shadow-[inset_3px_0_0_#38bdf8]"
                                        : "text-slate-200"
                                    }`}
                                  >
                                    {fmt(r.priorYearAvg, 2, "%")}
                                  </td>
                                  <td
                                    className={`px-1.5 py-1.5 text-right font-mono font-semibold ${
                                      r.currentYearIsEst
                                        ? "bg-cyan-500/10 text-cyan-200"
                                        : "text-white"
                                    }`}
                                  >
                                    {fmt(r.currentYearEst, 2, "%")}
                                  </td>
                                  <td className="border-r border-slate-800 bg-indigo-500/10 px-1.5 py-1.5 text-right font-mono font-medium text-indigo-200">
                                    {fmt(r.nextYearFcst, 2, "%")}
                                  </td>
                                  {qCells.map((q) => (
                                    <td
                                      key={q.period}
                                      className={`px-1.5 py-1.5 text-right font-mono ${weoQuarterCellClass(q)}`}
                                    >
                                      {fmt(q.value, 2, "%")}
                                    </td>
                                  ))}
                                </>
                              )}
                            </tr>

                            {isExpanded && (
                              <InlineDetailRow
                                colSpan={colCount}
                                title={`${r.countryIso} — ${r.countryName} (${r.provider})`}
                                subtitle={`Latest Actual: ${r.latestPeriod} · Quarterly Basis: ${weoQBasis === "saar" ? "QoQ SAAR %" : "YoY %"}`}
                                actions={
                                  clickable ? (
                                    <button
                                      type="button"
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        focusFan(
                                          r.countryIso,
                                          targetGdpInd,
                                          "ENSEMBLE_STACKED",
                                          true,
                                        );
                                      }}
                                      className="inline-flex min-h-7 items-center gap-1 rounded-md border border-cyan-500/50 bg-cyan-500/20 px-2.5 py-1 text-xs font-semibold text-cyan-100 hover:bg-cyan-500/30"
                                    >
                                      Focus Fan Chart Above <ArrowUpRight className="h-3.5 w-3.5" />
                                    </button>
                                  ) : undefined
                                }
                                metrics={[
                                  {
                                    label: `${r.priorYearLabel} Avg`,
                                    value: fmt(r.priorYearAvg, 2, "%"),
                                  },
                                  {
                                    label: r.currentYearLabel,
                                    value: fmt(r.currentYearEst, 2, "%"),
                                  },
                                  {
                                    label: r.nextYearLabel,
                                    value: fmt(r.nextYearFcst, 2, "%"),
                                  },
                                  ...qCells.map((q) => ({
                                    label: `${q.period}${
                                      q.status === "backcast"
                                        ? " (Backcast)"
                                        : q.status === "nowcast"
                                          ? " (Nowcast)"
                                          : q.isForecast
                                            ? " (F)"
                                            : ""
                                    }`,
                                    value: fmt(q.value, 2, "%"),
                                  })),
                                ]}
                              />
                            )}
                          </Fragment>
                        );
                      })}
                    </Fragment>
                  );
                })}
              </tbody>
            </table>
          </CardBleed>
        </Card>
      )}

      {/* TABLE #12: NOWCAST & NEAR-TERM STUDIO */}
      {subTab === "nowcast" && (
        <Card className="space-y-3">
          <div className="space-y-2">
            <div className="grid min-w-0 grid-cols-1 gap-2 lg:flex lg:flex-wrap lg:items-center lg:justify-between">
              <Segmented
                options={[
                  { value: "GDP_REAL", shortLabel: "GDP YoY", label: "Real GDP (YoY %)" },
                  {
                    value: "GDP_REAL_QOQ_SAAR",
                    shortLabel: "GDP SAAR",
                    label: "Real GDP (QoQ SAAR %)",
                  },
                  { value: "CPI_HEADLINE", shortLabel: "CPI YoY", label: "Headline CPI (YoY %)" },
                ]}
                value={nowcastTarget}
                onChange={setNowcastTarget}
                ariaLabel="Nowcast target indicator"
                className="w-full lg:w-auto"
              />

              <Segmented
                options={
                  hasActiveBackcast
                    ? [
                        {
                          value: "-1",
                          shortLabel: `Back ${compactPeriod(prevPeriod)}`,
                          label: `Backcast (${compactPeriod(prevPeriod)})`,
                        },
                        {
                          value: "0",
                          shortLabel: `Now ${compactPeriod(originPeriod)}`,
                          label: `Nowcast (${compactPeriod(originPeriod)})`,
                        },
                        {
                          value: "1",
                          shortLabel: `+1Q ${compactPeriod(next1Period)}`,
                          label: `+1Q (${compactPeriod(next1Period)})`,
                        },
                      ]
                    : [
                        {
                          value: "0",
                          shortLabel: `Now ${compactPeriod(originPeriod)}`,
                          label: `Nowcast (${compactPeriod(originPeriod)})`,
                        },
                        {
                          value: "1",
                          shortLabel: `+1Q ${compactPeriod(next1Period)}`,
                          label: `+1Q (${compactPeriod(next1Period)})`,
                        },
                      ]
                }
                value={String(activeNowcastHorizon) as "-1" | "0" | "1"}
                onChange={(v) => setNowcastHorizon(Number(v) as -1 | 0 | 1)}
                accent="slate"
                ariaLabel="Nowcast horizon"
                className="w-full lg:w-auto"
              />
            </div>

            <LensSwitcherBar
              lenses={NOWCAST_LENSES}
              activeLens={nowcastLens}
              onChange={setNowcastLens}
              allLens={{ id: "all", label: "All Models", minScreen: "lg" }}
              label="Models:"
            />
          </div>

          <CardBleed className="border-t border-slate-800">
            <table className="w-full table-fixed text-left text-xs">
              <thead className="border-b border-slate-700 bg-slate-900 text-[11px] text-slate-300">
                {nowcastLens === "ensemble" && (
                  <tr>
                    <th className="w-[20%] px-2.5 py-2 md:px-4">Econ</th>
                    <th className="w-[24%] px-1 py-2 text-right">Last Act</th>
                    <th className="w-[23%] px-1 py-2 text-right text-cyan-300">
                      {activeNowcastHorizon === -1
                        ? compactPeriod(prevPeriod) || "Backcast"
                        : "Ensemble"}
                    </th>
                    <th className="w-[33%] px-1.5 pr-2.5 py-2 text-right md:pr-4">80% Fan</th>
                  </tr>
                )}
                {nowcastLens === "structural" && (
                  <tr>
                    <th className="w-[22%] px-3 py-2 md:px-4">Econ</th>
                    <th className="w-[26%] px-1.5 py-2 text-right text-pink-300">DFM-MQ</th>
                    <th className="w-[26%] px-1.5 py-2 text-right text-emerald-300">
                      {nowcastTarget === "CPI_HEADLINE" ? "LP-Regime" : "Bottom-Up"}
                    </th>
                    <th className="w-[26%] px-3 py-2 text-right text-indigo-300 md:px-4">
                      GLP-BVAR
                    </th>
                  </tr>
                )}
                {nowcastLens === "bench_driver" && (
                  <tr>
                    <th className="w-[20%] px-3 py-2 md:px-4">Econ</th>
                    <th className="w-[19%] px-1 py-2 text-right text-amber-300">LP-Reg</th>
                    <th className="w-[19%] px-1 py-2 text-right text-slate-300">AR(p)</th>
                    <th className="w-[42%] px-3 py-2 text-right md:px-4">45D Top Driver</th>
                  </tr>
                )}
                {nowcastLens === "all" && (
                  <tr>
                    <th className="w-[13%] px-3 py-2">Economy</th>
                    <th className="w-[10%] px-1.5 py-2 text-right">Last Act</th>
                    <th className="w-[9%] px-1.5 py-2 text-right text-cyan-300">
                      {activeNowcastHorizon === -1
                        ? compactPeriod(prevPeriod) || "Backcast"
                        : "Ensemble"}
                    </th>
                    <th className="w-[13%] px-1.5 py-2 text-right">80% Fan</th>
                    <th className="w-[8%] px-1.5 py-2 text-right text-pink-300">DFM-MQ</th>
                    {nowcastTarget !== "CPI_HEADLINE" && (
                      <th className="w-[9%] px-1.5 py-2 text-right text-emerald-300">Bottom-Up</th>
                    )}
                    <th className="w-[8%] px-1.5 py-2 text-right text-indigo-300">GLP-BVAR</th>
                    <th className="w-[8%] px-1.5 py-2 text-right text-amber-300">LP-Reg</th>
                    <th className="w-[7%] px-1.5 py-2 text-right text-slate-300">AR(p)</th>
                    <th className="w-[15%] px-3 py-2 text-right">45D Top Driver</th>
                  </tr>
                )}
              </thead>

              <tbody className="divide-y divide-slate-800/70 font-mono">
                {availableIsos.map((iso) => {
                  const cid = `${iso}.${nowcastTarget}`;
                  const hist = actualHistory[cid];
                  const lastAct =
                    hist && hist.values.length > 0 ? hist.values[hist.values.length - 1] : null;
                  const lastPer =
                    hist && hist.periods.length > 0 ? hist.periods[hist.periods.length - 1] : "";
                  const activeTargetPeriod = originPeriod
                    ? shiftQuarterPeriod(originPeriod, activeNowcastHorizon)
                    : "";
                  const reportedForTarget = activeTargetPeriod
                    ? getActualForPeriod(cid, activeTargetPeriod)
                    : null;
                  const ens = getForecastByOffset(
                    iso,
                    nowcastTarget,
                    "ENSEMBLE_STACKED",
                    activeNowcastHorizon,
                  );
                  const dfm = getForecastByOffset(
                    iso,
                    nowcastTarget,
                    "DFM_NOWCAST",
                    activeNowcastHorizon,
                  );
                  const dfmAnchor = dfmAnchorByIso.get(iso) ?? null;
                  const bu = getForecastByOffset(
                    iso,
                    nowcastTarget,
                    "BOTTOM_UP_GDP",
                    activeNowcastHorizon,
                  );
                  const bvar = getForecastByOffset(
                    iso,
                    nowcastTarget,
                    "BVAR_GLP_SV_GLOBAL",
                    activeNowcastHorizon,
                  );
                  const lp = getForecastByOffset(
                    iso,
                    nowcastTarget,
                    "LP_NONLINEAR",
                    activeNowcastHorizon,
                  );
                  const ar = getForecastByOffset(
                    iso,
                    nowcastTarget,
                    "AR_BENCHMARK",
                    activeNowcastHorizon,
                  );
                  const isReportedRow = !ens && reportedForTarget !== null;
                  const attrMap =
                    dfmAnchor?.drivers &&
                    typeof dfmAnchor.drivers.window_attribution === "object" &&
                    dfmAnchor.drivers.window_attribution !== null
                      ? (dfmAnchor.drivers.window_attribution as Record<
                          string,
                          WindowAttributionBucket
                        >)
                      : null;
                  const top45 = attrMap?.["45d"]?.drivers?.[0] ?? null;
                  const newsVal =
                    nowcastTarget !== "CPI_HEADLINE" &&
                    dfmAnchor?.drivers &&
                    typeof dfmAnchor.drivers.news_1m_revision_pp === "number"
                      ? dfmAnchor.drivers.news_1m_revision_pp
                      : null;

                  const isFocused = activeIso === iso && activeFanIndicator === nowcastTarget;
                  const isExpanded = expandedNowcastIso === iso;
                  const colCount =
                    nowcastLens === "all"
                      ? nowcastTarget === "CPI_HEADLINE"
                        ? 9
                        : 10
                      : 4;

                  const driverText =
                    top45 && nowcastTarget !== "CPI_HEADLINE"
                      ? `${top45.label} (${top45.impactSaarPp >= 0 ? "+" : ""}${nowcastTarget === "GDP_REAL_QOQ_SAAR" ? top45.impactSaarPp.toFixed(2) : top45.impactYoyPp.toFixed(2)}pp)`
                      : newsVal !== null
                        ? `${newsVal >= 0 ? "+" : ""}${newsVal.toFixed(2)}pp`
                        : "—";

                  return (
                    <Fragment key={iso}>
                      <tr
                        tabIndex={0}
                        onClick={() => {
                          focusFan(iso, nowcastTarget, "ENSEMBLE_STACKED", false);
                          setExpandedNowcastIso((prev) => (prev === iso ? null : iso));
                        }}
                        onKeyDown={(e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            focusFan(iso, nowcastTarget, "ENSEMBLE_STACKED", false);
                            setExpandedNowcastIso((prev) => (prev === iso ? null : iso));
                          }
                        }}
                        className={`cursor-pointer transition hover:bg-slate-800/65 focus:bg-slate-800/65 focus:outline-none ${
                          isFocused || isExpanded
                            ? "bg-cyan-500/12 ring-1 ring-inset ring-cyan-500/35"
                            : ""
                        }`}
                      >
                        <td className="truncate px-3 py-2 md:px-4">
                          <span className="font-semibold text-white">{iso}</span>
                          <span className="hidden font-sans text-slate-300 sm:inline">
                            {" "}
                            {countryNameMap.get(iso) ?? ""}
                          </span>
                        </td>

                        {nowcastLens === "ensemble" && (
                          <>
                            <td className="px-1.5 py-2 text-right text-slate-200">
                              <div>{fmt(lastAct, 2, "%")}</div>
                              <div className="text-[11px] text-slate-400">
                                {compactPeriod(lastPer)}
                              </div>
                            </td>
                            <td
                              className={`px-1.5 py-2 text-right font-bold ${
                                isReportedRow
                                  ? "text-white"
                                  : ens?.horizonBucket === "BACKCAST"
                                    ? "bg-cyan-500/10 text-cyan-200 shadow-[inset_3px_0_0_#38bdf8]"
                                    : "text-cyan-200"
                              }`}
                            >
                              {isReportedRow ? (
                                <>
                                  <div>{fmt(reportedForTarget, 2, "%")}</div>
                                  <div className="text-[11px] font-medium text-emerald-300/90">
                                    Act
                                  </div>
                                </>
                              ) : (
                                fmt(ens?.pointForecast, 2, "%")
                              )}
                            </td>
                            <td className="px-1.5 pr-2.5 py-2 text-right text-[11px] text-slate-300 md:pr-4">
                              {isReportedRow ? (
                                <span className="font-sans text-slate-400">reported</span>
                              ) : ens ? (
                                <>
                                  <span className="sm:hidden">
                                    {fmt(ens.q10, 1)}..{fmt(ens.q90, 1)}
                                  </span>
                                  <span className="hidden sm:inline">
                                    [{fmt(ens.q10, 2)}, {fmt(ens.q90, 2)}]
                                  </span>
                                </>
                              ) : (
                                "—"
                              )}
                            </td>
                          </>
                        )}

                        {nowcastLens === "structural" && (
                          <>
                            <td className="px-1.5 py-2 text-right text-pink-200">
                              {fmt(dfm?.pointForecast, 2, "%")}
                            </td>
                            <td className="px-1.5 py-2 text-right text-emerald-200">
                              {nowcastTarget === "CPI_HEADLINE"
                                ? fmt(lp?.pointForecast, 2, "%")
                                : fmt(bu?.pointForecast, 2, "%")}
                            </td>
                            <td className="px-3 py-2 text-right text-indigo-200 md:px-4">
                              {fmt(bvar?.pointForecast, 2, "%")}
                            </td>
                          </>
                        )}

                        {nowcastLens === "bench_driver" && (
                          <>
                            <td className="px-1 py-2 text-right text-amber-200">
                              {fmt(lp?.pointForecast, 2, "%")}
                            </td>
                            <td className="px-1 py-2 text-right text-slate-300">
                              {fmt(ar?.pointForecast, 2, "%")}
                            </td>
                            <td className="px-3 py-2 text-right text-[11px] md:px-4">
                              <span className="line-clamp-2 break-words font-sans text-slate-200">
                                {driverText}
                              </span>
                            </td>
                          </>
                        )}

                        {nowcastLens === "all" && (
                          <>
                            <td className="truncate px-1.5 py-2 text-right text-slate-200">
                              {fmt(lastAct, 2, "%")}{" "}
                              <span className="text-[11px] text-slate-400">
                                {compactPeriod(lastPer)}
                              </span>
                            </td>
                            <td
                              className={`px-1.5 py-2 text-right font-bold ${
                                isReportedRow
                                  ? "text-white"
                                  : ens?.horizonBucket === "BACKCAST"
                                    ? "bg-cyan-500/10 text-cyan-200 shadow-[inset_3px_0_0_#38bdf8]"
                                    : "text-cyan-200"
                              }`}
                            >
                              {isReportedRow ? (
                                <>
                                  <div>{fmt(reportedForTarget, 2, "%")}</div>
                                  <div className="text-[10px] font-medium text-emerald-300/90">
                                    Act
                                  </div>
                                </>
                              ) : (
                                fmt(ens?.pointForecast, 2, "%")
                              )}
                            </td>
                            <td className="truncate px-1.5 py-2 text-right text-[11px] text-slate-300">
                              {isReportedRow ? (
                                <span className="font-sans text-slate-400">reported</span>
                              ) : ens ? (
                                `[${fmt(ens.q10, 2)}, ${fmt(ens.q90, 2)}]`
                              ) : (
                                "—"
                              )}
                            </td>
                            <td className="px-1.5 py-2 text-right text-pink-200">
                              {fmt(dfm?.pointForecast, 2, "%")}
                            </td>
                            {nowcastTarget !== "CPI_HEADLINE" && (
                              <td className="px-1.5 py-2 text-right text-emerald-200">
                                {fmt(bu?.pointForecast, 2, "%")}
                              </td>
                            )}
                            <td className="px-1.5 py-2 text-right text-indigo-200">
                              {fmt(bvar?.pointForecast, 2, "%")}
                            </td>
                            <td className="px-1.5 py-2 text-right text-amber-200">
                              {fmt(lp?.pointForecast, 2, "%")}
                            </td>
                            <td className="px-1.5 py-2 text-right text-slate-300">
                              {fmt(ar?.pointForecast, 2, "%")}
                            </td>
                            <td className="truncate px-3 py-2 text-right font-sans text-[11px] text-slate-200">
                              {driverText}
                            </td>
                          </>
                        )}
                      </tr>

                      {isExpanded && (
                        <InlineDetailRow
                          colSpan={colCount}
                          title={`${iso} — ${countryNameMap.get(iso) ?? iso} (${INDICATOR_META[nowcastTarget]?.label})`}
                          subtitle={`Target: ${activeTargetPeriod || "—"} (${
                            isReportedRow
                              ? "Reported Actual"
                              : activeNowcastHorizon === -1
                                ? "Backcast"
                                : activeNowcastHorizon === 0
                                  ? "Nowcast (Q0)"
                                  : "+1Q"
                          })`}
                          actions={
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                focusFan(iso, nowcastTarget, "ENSEMBLE_STACKED", true);
                              }}
                              className="inline-flex min-h-7 items-center gap-1 rounded-md border border-cyan-500/50 bg-cyan-500/20 px-2.5 py-1 text-xs font-semibold text-cyan-100 hover:bg-cyan-500/30"
                            >
                              Focus Fan Chart Above <ArrowUpRight className="h-3.5 w-3.5" />
                            </button>
                          }
                          metrics={[
                            {
                              label: `Last Actual (${lastPer || "—"})`,
                              value: fmt(lastAct, 2, "%"),
                            },
                            {
                              label: isReportedRow
                                ? `Reported (${activeTargetPeriod})`
                                : "Stacked Ensemble",
                              value: isReportedRow
                                ? fmt(reportedForTarget, 2, "%")
                                : fmt(ens?.pointForecast, 2, "%"),
                            },
                            {
                              label: "80% Conformal Fan",
                              value: isReportedRow
                                ? "Reported"
                                : ens
                                  ? `[${fmt(ens.q10, 2)}%, ${fmt(ens.q90, 2)}%]`
                                  : "—",
                            },
                            { label: "DFM-MQ", value: fmt(dfm?.pointForecast, 2, "%") },
                            ...(nowcastTarget !== "CPI_HEADLINE"
                              ? [{ label: "Bottom-Up GDP", value: fmt(bu?.pointForecast, 2, "%") }]
                              : []),
                            { label: "GLP-BVAR", value: fmt(bvar?.pointForecast, 2, "%") },
                            { label: "LP-Regime", value: fmt(lp?.pointForecast, 2, "%") },
                            { label: "AR(p) Benchmark", value: fmt(ar?.pointForecast, 2, "%") },
                            { label: "45D Top Driver", value: driverText },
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
      )}

      {/* TABLE #13: MULTI-QUARTER MACRO HORIZON MATRIX (Q0..Q+8) */}
      {subTab === "macro_matrix" && (
        <Card className="space-y-3">
          <div className="space-y-2">
            <div className="grid min-w-0 grid-cols-1 gap-2 lg:flex lg:flex-wrap lg:items-center lg:justify-between">
              <Segmented
                options={[
                  {
                    value: "cross_country",
                    shortLabel: "Cross-Country",
                    label: "Cross-Country Grid",
                  },
                  {
                    value: "model_compare",
                    shortLabel: "1 Econ Models",
                    label: "Compare All Models (1 Economy)",
                  },
                ]}
                value={macroMode}
                onChange={setMacroMode}
                ariaLabel="Macro matrix mode"
                className="w-full lg:w-auto"
              />

              <div className="grid min-w-0 grid-cols-1 gap-2 sm:grid-cols-2 lg:flex lg:items-center">
                <select
                  aria-label="Macro matrix indicator"
                  value={macroIndicator}
                  onChange={(e) => setMacroIndicator(e.target.value)}
                  className="min-h-8 w-full min-w-0 truncate rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-cyan-200 lg:w-auto"
                >
                  {MACRO_INDICATORS.map((ind) => (
                    <option key={ind} value={ind}>
                      {INDICATOR_META[ind]?.label ?? ind}
                    </option>
                  ))}
                </select>

                {macroMode === "cross_country" ? (
                  <select
                    aria-label="Macro matrix model"
                    value={macroModel}
                    onChange={(e) => setMacroModel(e.target.value)}
                    className="min-h-8 w-full min-w-0 truncate rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-indigo-200 lg:w-auto"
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
                    aria-label="Macro matrix economy"
                    value={macroSingleIso}
                    onChange={(e) => setMacroSingleIso(e.target.value)}
                    className="min-h-8 w-full min-w-0 truncate rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white lg:w-auto"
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

            <LensSwitcherBar
              lenses={MACRO_LENSES}
              activeLens={macroLens}
              onChange={setMacroLens}
              allLens={{ id: "all", label: "All Horizons", minScreen: "lg" }}
              label="Horizons:"
            />
          </div>

          <CardBleed className="border-t border-slate-800">
            <table className="w-full table-fixed text-left text-xs">
              <thead className="border-b border-slate-700 bg-slate-900 text-[11px] text-slate-300">
                {macroLens === "near" && (
                  <tr>
                    <th className="w-[26%] px-3 py-2 md:px-4">
                      {macroMode === "cross_country" ? "Econ" : "Model"}
                    </th>
                    {([-1, 0, 1, 2] as const).map((h) => {
                      const calP = originPeriod ? compactPeriod(shiftQuarterPeriod(originPeriod, h)) : "";
                      return (
                        <th
                          key={h}
                          className={`w-[18.5%] px-1 py-1.5 text-right leading-tight ${
                            h === 2 ? "pr-3 md:pr-4" : ""
                          }`}
                        >
                          <div>{h === -1 ? "Q-1" : h === 0 ? "Q0" : `+${h}Q`}</div>
                          {calP && (
                            <div className="font-mono text-[10px] font-normal text-slate-400">
                              {calP}
                            </div>
                          )}
                        </th>
                      );
                    })}
                  </tr>
                )}
                {macroLens === "outer" && (
                  <tr>
                    <th className="w-[26%] px-3 py-2 md:px-4">
                      {macroMode === "cross_country" ? "Econ" : "Model"}
                    </th>
                    {([3, 4, 6, 8] as const).map((h) => {
                      const calP = originPeriod ? compactPeriod(shiftQuarterPeriod(originPeriod, h)) : "";
                      return (
                        <th
                          key={h}
                          className={`w-[18.5%] px-1 py-1.5 text-right leading-tight ${
                            h === 4 ? "text-cyan-200" : ""
                          } ${h === 8 ? "pr-3 md:pr-4" : ""}`}
                        >
                          <div>+{h}Q</div>
                          {calP && (
                            <div className="font-mono text-[10px] font-normal text-slate-400">
                              {calP}
                            </div>
                          )}
                        </th>
                      );
                    })}
                  </tr>
                )}
                {macroLens === "fan_acc" && (
                  <tr>
                    <th className="w-[26%] px-3 py-2 md:px-4">
                      {macroMode === "cross_country" ? "Econ" : "Model"}
                    </th>
                    <th className="w-[20%] px-1 py-2 text-right text-cyan-200">+4Q Pt</th>
                    <th className="w-[32%] px-1 py-2 text-right">+4Q 80% Fan</th>
                    <th className="w-[22%] px-3 py-2 text-right md:px-4">RMSE/B</th>
                  </tr>
                )}
                {macroLens === "all" && (
                  <tr>
                    <th className="w-[15%] px-3 py-2">
                      {macroMode === "cross_country" ? "Economy" : "Model Class"}
                    </th>
                    <th className="w-[8%] px-1.5 py-1.5 text-right leading-tight">
                      <div>Q-1</div>
                      {prevPeriod && (
                        <div className="font-mono text-[10px] font-normal text-slate-400">
                          {compactPeriod(prevPeriod)}
                        </div>
                      )}
                    </th>
                    {MACRO_HORIZONS.map((h) => {
                      const calP = originPeriod ? compactPeriod(shiftQuarterPeriod(originPeriod, h)) : "";
                      return (
                        <th key={h} className="w-[8%] px-1.5 py-1.5 text-right leading-tight">
                          <div>{h === 0 ? "Q0" : `+${h}Q`}</div>
                          {calP && (
                            <div className="font-mono text-[10px] font-normal text-slate-400">
                              {calP}
                            </div>
                          )}
                        </th>
                      );
                    })}
                    <th className="w-[12%] px-1.5 py-2 text-right">+4Q 80% Fan</th>
                    <th className="w-[9%] px-3 py-2 text-right">RMSE/B</th>
                  </tr>
                )}
              </thead>

              <tbody className="divide-y divide-slate-800/70 font-mono">
                {(macroMode === "cross_country"
                  ? availableIsos
                      .filter((iso) =>
                        [-1, ...MACRO_HORIZONS].some((h) =>
                          Boolean(getForecastByOffset(iso, macroIndicator, macroModel, h)),
                        ),
                      )
                      .map((iso) => ({ iso, modelId: macroModel }))
                  : [
                      "ENSEMBLE_STACKED",
                      "BVAR_GLP_SV_GLOBAL",
                      "LP_NONLINEAR",
                      "BOTTOM_UP_GDP",
                      "DFM_NOWCAST",
                      "AR_BENCHMARK",
                    ]
                      .filter((m) =>
                        [-1, ...MACRO_HORIZONS].some((h) =>
                          Boolean(getForecastByOffset(macroSingleIso, macroIndicator, m, h)),
                        ),
                      )
                      .map((modelId) => ({ iso: macroSingleIso, modelId }))
                ).map(({ iso, modelId }) => {
                  const rowKey = `${iso}-${modelId}`;
                  const isExpanded = expandedMacroKey === rowKey;
                  const cid = `${iso}.${macroIndicator}`;
                  const hist = actualHistory[cid];
                  const lastAct =
                    hist && hist.values.length > 0 ? hist.values[hist.values.length - 1] : null;
                  const lastPer =
                    hist && hist.periods.length > 0 ? hist.periods[hist.periods.length - 1] : "";
                  const qPrevAct = prevPeriod ? getActualForPeriod(cid, prevPeriod) : null;
                  const qPrevFcst = getForecastByOffset(iso, macroIndicator, modelId, -1);
                  const qPrevIsBackcast = qPrevAct === null && Boolean(qPrevFcst);
                  const qPrevVal = qPrevAct !== null ? qPrevAct : (qPrevFcst?.pointForecast ?? null);
                  const f4 = getForecastByOffset(iso, macroIndicator, modelId, 4);
                  const mMeta = MODEL_META[modelId];
                  const colCount =
                    macroLens === "all" ? 11 : macroLens === "fan_acc" ? 4 : 5;

                  return (
                    <Fragment key={rowKey}>
                      <tr
                        tabIndex={0}
                        onClick={() => {
                          focusFan(iso, macroIndicator, modelId, false);
                          setExpandedMacroKey((prev) => (prev === rowKey ? null : rowKey));
                        }}
                        onKeyDown={(e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            focusFan(iso, macroIndicator, modelId, false);
                            setExpandedMacroKey((prev) => (prev === rowKey ? null : rowKey));
                          }
                        }}
                        className={`cursor-pointer transition hover:bg-slate-800/65 focus:bg-slate-800/65 focus:outline-none ${
                          isExpanded ? "bg-cyan-500/12 ring-1 ring-inset ring-cyan-500/35" : ""
                        }`}
                      >
                        <td className="truncate px-3 py-2 md:px-4">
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
                              className={`inline-block max-w-full truncate rounded border px-1.5 py-0.5 text-[11px] ${
                                mMeta?.badge ?? ""
                              }`}
                            >
                              {mMeta?.short ?? modelId}
                            </span>
                          )}
                        </td>

                        {macroLens === "near" && (
                          <>
                            <td
                              className={`px-1 py-2 text-right ${
                                qPrevIsBackcast
                                  ? "bg-cyan-500/10 font-medium text-cyan-200 shadow-[inset_3px_0_0_#38bdf8]"
                                  : "text-slate-300"
                              }`}
                            >
                              {fmt(qPrevVal, 2, "%")}
                            </td>
                            {[0, 1, 2].map((h) => {
                              const rec = getForecastByOffset(iso, macroIndicator, modelId, h);
                              return (
                                <td
                                  key={h}
                                  className={`px-1 py-2 text-right text-slate-100 ${
                                    h === 2 ? "pr-3 md:pr-4" : ""
                                  }`}
                                >
                                  {fmt(rec?.pointForecast, 2, "%")}
                                </td>
                              );
                            })}
                          </>
                        )}

                        {macroLens === "outer" &&
                          [3, 4, 6, 8].map((h) => {
                            const rec = getForecastByOffset(iso, macroIndicator, modelId, h);
                            return (
                              <td
                                key={h}
                                className={`px-1 py-2 text-right ${
                                  h === 4 ? "font-bold text-cyan-200" : "text-slate-100"
                                } ${h === 8 ? "pr-3 md:pr-4" : ""}`}
                              >
                                {fmt(rec?.pointForecast, 2, "%")}
                              </td>
                            );
                          })}

                        {macroLens === "fan_acc" && (
                          <>
                            <td className="px-1 py-2 text-right font-bold text-cyan-200">
                              {fmt(f4?.pointForecast, 2, "%")}
                            </td>
                            <td className="px-1 py-2 text-right text-[11px] text-slate-300">
                              {f4 ? (
                                <>
                                  <span className="sm:hidden">
                                    {fmt(f4.q10, 1)}..{fmt(f4.q90, 1)}
                                  </span>
                                  <span className="hidden sm:inline">
                                    [{fmt(f4.q10, 2)}, {fmt(f4.q90, 2)}]
                                  </span>
                                </>
                              ) : (
                                "—"
                              )}
                            </td>
                            <td
                              className={`px-3 py-2 text-right md:px-4 ${ratioClass(f4?.rmseRatioVsAr)}`}
                            >
                              {f4?.rmseRatioVsAr !== null && f4?.rmseRatioVsAr !== undefined
                                ? `${f4.rmseRatioVsAr.toFixed(2)}x`
                                : "—"}
                            </td>
                          </>
                        )}

                        {macroLens === "all" && (
                          <>
                            <td
                              className={`px-1.5 py-2 text-right ${
                                qPrevIsBackcast
                                  ? "bg-cyan-500/10 font-medium text-cyan-200 shadow-[inset_3px_0_0_#38bdf8]"
                                  : "text-slate-300"
                              }`}
                            >
                              {fmt(qPrevVal, 2, "%")}
                            </td>
                            {MACRO_HORIZONS.map((h) => {
                              const rec = getForecastByOffset(iso, macroIndicator, modelId, h);
                              return (
                                <td
                                  key={h}
                                  className={`px-1.5 py-2 text-right ${
                                    h === 4 ? "font-bold text-cyan-200" : "text-slate-100"
                                  }`}
                                >
                                  {fmt(rec?.pointForecast, 2, "%")}
                                </td>
                              );
                            })}
                            <td className="truncate px-1.5 py-2 text-right text-[11px] text-slate-300">
                              {f4 ? `[${fmt(f4.q10, 2)}, ${fmt(f4.q90, 2)}]` : "—"}
                            </td>
                            <td
                              className={`px-3 py-2 text-right ${ratioClass(f4?.rmseRatioVsAr)}`}
                            >
                              {f4?.rmseRatioVsAr !== null && f4?.rmseRatioVsAr !== undefined
                                ? `${f4.rmseRatioVsAr.toFixed(3)}x`
                                : "—"}
                            </td>
                          </>
                        )}
                      </tr>

                      {isExpanded && (
                        <InlineDetailRow
                          colSpan={colCount}
                          title={`${iso} (${countryNameMap.get(iso) ?? iso}) — ${INDICATOR_META[macroIndicator]?.label}`}
                          subtitle={`Model: ${mMeta?.label ?? modelId} · Last Actual: ${lastPer || "—"} (${fmt(lastAct, 2, "%")})`}
                          actions={
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                focusFan(iso, macroIndicator, modelId, true);
                              }}
                              className="inline-flex min-h-7 items-center gap-1 rounded-md border border-cyan-500/50 bg-cyan-500/20 px-2.5 py-1 text-xs font-semibold text-cyan-100 hover:bg-cyan-500/30"
                            >
                              Focus Fan Chart Above <ArrowUpRight className="h-3.5 w-3.5" />
                            </button>
                          }
                          metrics={[
                            {
                              label: `Q-1 (${prevPeriod || "—"}${qPrevIsBackcast ? " Backcast" : ""})`,
                              value: fmt(qPrevVal, 2, "%"),
                            },
                            ...MACRO_HORIZONS.map((h) => {
                              const rec = getForecastByOffset(iso, macroIndicator, modelId, h);
                              return {
                                label: `${h === 0 ? "Q0" : `+${h}Q`}${rec?.targetPeriod ? ` (${rec.targetPeriod})` : ""}`,
                                value: fmt(rec?.pointForecast, 2, "%"),
                              };
                            }),
                            {
                              label: "+4Q 80% Fan",
                              value: f4 ? `[${fmt(f4.q10, 2)}%, ${fmt(f4.q90, 2)}%]` : "—",
                            },
                            {
                              label: "+4Q RMSE / Bench",
                              value:
                                f4?.rmseRatioVsAr != null
                                  ? `${f4.rmseRatioVsAr.toFixed(3)}x`
                                  : "—",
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
      )}

      {/* TABLE #14: SOVEREIGN YIELD CURVE & POLICY RATE PATH MATRIX */}
      {subTab === "yield_matrix" && (
        <Card className="space-y-3">
          <div className="space-y-2">
            <div className="grid min-w-0 grid-cols-1 gap-2 lg:flex lg:flex-wrap lg:items-center lg:justify-between">
              <Segmented
                options={[
                  {
                    value: "cross_country",
                    shortLabel: "Cross-Country",
                    label: "Cross-Country Tenor Grid",
                  },
                  {
                    value: "curve_term",
                    shortLabel: "1 Econ Curve",
                    label: "Full Curve Term Structure (1 Economy)",
                  },
                ]}
                value={yieldMode}
                onChange={setYieldMode}
                ariaLabel="Yield path matrix mode"
                className="w-full lg:w-auto"
              />

              <div className="grid min-w-0 grid-cols-1 gap-2 sm:grid-cols-2 lg:flex lg:items-center">
                {yieldMode === "cross_country" ? (
                  <>
                    <select
                      aria-label="Yield tenor indicator"
                      value={yieldIndicator}
                      onChange={(e) => setYieldIndicator(e.target.value)}
                      className="min-h-8 w-full min-w-0 truncate rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-orange-200 lg:w-auto"
                    >
                      {YIELD_INDICATORS.map((ind) => (
                        <option key={ind} value={ind}>
                          {INDICATOR_META[ind]?.label ?? ind}
                        </option>
                      ))}
                    </select>
                    <select
                      aria-label="Yield forecast model"
                      value={yieldModel}
                      onChange={(e) => setYieldModel(e.target.value)}
                      className="min-h-8 w-full min-w-0 truncate rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-indigo-200 lg:w-auto"
                    >
                      {[
                        "ENSEMBLE_STACKED",
                        "DRA_MACRO_DNS",
                        "BVAR_GLP_SV_GLOBAL",
                        "RW_YIELD",
                      ].map((mid) => (
                        <option key={mid} value={mid}>
                          {MODEL_META[mid]?.label ?? mid}
                        </option>
                      ))}
                    </select>
                  </>
                ) : (
                  <select
                    aria-label="Yield curve economy"
                    value={yieldSingleIso}
                    onChange={(e) => setYieldSingleIso(e.target.value)}
                    className="min-h-8 w-full min-w-0 truncate rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white sm:col-span-2 lg:w-auto"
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

            <LensSwitcherBar
              lenses={YIELD_PATH_LENSES}
              activeLens={yieldLens}
              onChange={setYieldLens}
              allLens={{ id: "all", label: "All Horizons", minScreen: "lg" }}
              label="Horizons:"
            />
          </div>

          <CardBleed className="border-t border-slate-800">
            <table className="w-full table-fixed text-left text-xs">
              <thead className="border-b border-slate-700 bg-slate-900 text-[11px] text-slate-300">
                {yieldLens === "near" && (
                  <tr>
                    <th className="w-[26%] px-3 py-2 md:px-4">
                      {yieldMode === "cross_country" ? "Econ" : "Tenor"}
                    </th>
                    <th className="w-[18.5%] px-1 py-1.5 text-right leading-tight">
                      <div>Spot</div>
                      <div className="font-mono text-[10px] font-normal text-slate-400">QTD</div>
                    </th>
                    {([1, 2, 4] as const).map((h) => {
                      const calP = originPeriod ? compactPeriod(shiftQuarterPeriod(originPeriod, h)) : "";
                      return (
                        <th
                          key={h}
                          className={`w-[18.5%] px-1 py-1.5 text-right leading-tight ${
                            h === 4 ? "pr-3 text-orange-200 md:pr-4" : ""
                          }`}
                        >
                          <div>+{h}Q</div>
                          {calP && (
                            <div className="font-mono text-[10px] font-normal text-slate-400">
                              {calP}
                            </div>
                          )}
                        </th>
                      );
                    })}
                  </tr>
                )}
                {yieldLens === "outer" && (
                  <tr>
                    <th className="w-[21%] px-2.5 py-2 md:px-4">
                      {yieldMode === "cross_country" ? "Econ" : "Tenor"}
                    </th>
                    {([6, 8] as const).map((h) => {
                      const calP = originPeriod ? compactPeriod(shiftQuarterPeriod(originPeriod, h)) : "";
                      return (
                        <th key={h} className="w-[17%] px-1 py-1.5 text-right leading-tight">
                          <div>+{h}Q</div>
                          {calP && (
                            <div className="font-mono text-[10px] font-normal text-slate-400">
                              {calP}
                            </div>
                          )}
                        </th>
                      );
                    })}
                    <th className="w-[17%] px-1 py-2 text-right">+4Q Δ</th>
                    <th className="w-[28%] px-1.5 pr-2.5 py-2 text-right md:pr-4">+4Q Fan</th>
                  </tr>
                )}
                {yieldLens === "all" && (
                  <tr>
                    <th className="w-[16%] px-3 py-2">
                      {yieldMode === "cross_country" ? "Economy" : "Curve Tenor"}
                    </th>
                    <th className="w-[9%] px-1.5 py-1.5 text-right leading-tight">
                      <div>Spot</div>
                      <div className="font-mono text-[10px] font-normal text-slate-400">QTD</div>
                    </th>
                    {YIELD_HORIZONS.map((h) => {
                      const calP = originPeriod ? compactPeriod(shiftQuarterPeriod(originPeriod, h)) : "";
                      return (
                        <th key={h} className="w-[9.5%] px-1.5 py-1.5 text-right leading-tight">
                          <div>+{h}Q</div>
                          {calP && (
                            <div className="font-mono text-[10px] font-normal text-slate-400">
                              {calP}
                            </div>
                          )}
                        </th>
                      );
                    })}
                    <th className="w-[11%] px-1.5 py-2 text-right">+4Q Δ</th>
                    <th className="w-[16.5%] px-3 py-2 text-right">+4Q 80% Fan</th>
                  </tr>
                )}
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
                    YIELD_HORIZONS.some((h) => Boolean(getForecastByOffset(iso, ind, modelId, h))),
                  )
                  .map(({ iso, ind, modelId }) => {
                    const rowKey = `${iso}-${ind}-${modelId}`;
                    const isExpanded = expandedYieldKey === rowKey;
                    const meta = INDICATOR_META[ind] ?? {
                      label: ind,
                      shortLabel: ind,
                      unit: "%",
                      digits: 2,
                    };
                    const isBps = meta.unit === "bps";
                    const suffix = isBps ? "bp" : "%";
                    const hist = actualHistory[`${iso}.${ind}`];
                    const lastAct =
                      hist && hist.values.length > 0 ? hist.values[hist.values.length - 1] : null;
                    const f4 = getForecastByOffset(iso, ind, modelId, 4);
                    const chg4Bps =
                      f4 && lastAct !== null
                        ? isBps
                          ? f4.pointForecast - lastAct
                          : (f4.pointForecast - lastAct) * 100
                        : null;
                    const colCount = yieldLens === "all" ? 9 : 5;

                    return (
                      <Fragment key={rowKey}>
                        <tr
                          tabIndex={0}
                          onClick={() => {
                            focusFan(iso, ind, modelId, false);
                            setExpandedYieldKey((prev) => (prev === rowKey ? null : rowKey));
                          }}
                          onKeyDown={(e) => {
                            if (e.key === "Enter" || e.key === " ") {
                              e.preventDefault();
                              focusFan(iso, ind, modelId, false);
                              setExpandedYieldKey((prev) => (prev === rowKey ? null : rowKey));
                            }
                          }}
                          className={`cursor-pointer transition hover:bg-slate-800/65 focus:bg-slate-800/65 focus:outline-none ${
                            isExpanded ? "bg-cyan-500/12 ring-1 ring-inset ring-cyan-500/35" : ""
                          }`}
                        >
                          <td className="truncate px-3 py-2 md:px-4">
                            {yieldMode === "cross_country" ? (
                              <>
                                <span className="font-semibold text-white">{iso}</span>
                                <span className="hidden font-sans text-slate-300 sm:inline">
                                  {" "}
                                  {countryNameMap.get(iso) ?? ""}
                                </span>
                              </>
                            ) : (
                              <span className="font-sans font-medium text-white">
                                <span className="sm:hidden">{meta.shortLabel}</span>
                                <span className="hidden sm:inline">{meta.label}</span>
                              </span>
                            )}
                          </td>

                          {yieldLens === "near" && (
                            <>
                              <td className="px-1 py-2 text-right text-slate-300">
                                {fmt(lastAct, meta.digits, suffix)}
                              </td>
                              {[1, 2, 4].map((h) => {
                                const rec = getForecastByOffset(iso, ind, modelId, h);
                                return (
                                  <td
                                    key={h}
                                    className={`px-1 py-2 text-right ${
                                      h === 4
                                        ? "pr-3 font-bold text-orange-200 md:pr-4"
                                        : "text-slate-100"
                                    }`}
                                  >
                                    {fmt(rec?.pointForecast, meta.digits, suffix)}
                                  </td>
                                );
                              })}
                            </>
                          )}

                          {yieldLens === "outer" && (
                            <>
                              {[6, 8].map((h) => {
                                const rec = getForecastByOffset(iso, ind, modelId, h);
                                return (
                                  <td key={h} className="px-1 py-2 text-right text-slate-100">
                                    {fmt(rec?.pointForecast, meta.digits, suffix)}
                                  </td>
                                );
                              })}
                              <td className="px-1 py-2 text-right">
                                {chg4Bps !== null ? (
                                  <span
                                    className={chg4Bps >= 0 ? "text-rose-300" : "text-emerald-300"}
                                  >
                                    {chg4Bps >= 0 ? "+" : ""}
                                    {chg4Bps.toFixed(0)}bp
                                  </span>
                                ) : (
                                  "—"
                                )}
                              </td>
                              <td className="px-1.5 pr-2.5 py-2 text-right text-[11px] text-slate-300 md:pr-4">
                                {f4 ? (
                                  <>
                                    <span className="sm:hidden">
                                      {fmt(f4.q10, isBps ? 0 : 1)}..{fmt(f4.q90, isBps ? 0 : 1)}
                                    </span>
                                    <span className="hidden sm:inline">
                                      [{fmt(f4.q10, meta.digits)}, {fmt(f4.q90, meta.digits)}]
                                    </span>
                                  </>
                                ) : (
                                  "—"
                                )}
                              </td>
                            </>
                          )}

                          {yieldLens === "all" && (
                            <>
                              <td className="px-1.5 py-2 text-right text-slate-300">
                                {fmt(lastAct, meta.digits, suffix)}
                              </td>
                              {YIELD_HORIZONS.map((h) => {
                                const rec = getForecastByOffset(iso, ind, modelId, h);
                                return (
                                  <td
                                    key={h}
                                    className={`px-1.5 py-2 text-right ${
                                      h === 4 ? "font-bold text-orange-200" : "text-slate-100"
                                    }`}
                                  >
                                    {fmt(rec?.pointForecast, meta.digits, suffix)}
                                  </td>
                                );
                              })}
                              <td className="px-1.5 py-2 text-right">
                                {chg4Bps !== null ? (
                                  <span
                                    className={chg4Bps >= 0 ? "text-rose-300" : "text-emerald-300"}
                                  >
                                    {chg4Bps >= 0 ? "+" : ""}
                                    {chg4Bps.toFixed(0)}bp
                                  </span>
                                ) : (
                                  "—"
                                )}
                              </td>
                              <td className="truncate px-3 py-2 text-right text-[11px] text-slate-300">
                                {f4
                                  ? `[${fmt(f4.q10, meta.digits)}, ${fmt(f4.q90, meta.digits)}]`
                                  : "—"}
                              </td>
                            </>
                          )}
                        </tr>

                        {isExpanded && (
                          <InlineDetailRow
                            colSpan={colCount}
                            title={`${iso} (${countryNameMap.get(iso) ?? iso}) — ${meta.label}`}
                            subtitle={`Model: ${MODEL_META[modelId]?.label ?? modelId}`}
                            actions={
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  focusFan(iso, ind, modelId, true);
                                }}
                                className="inline-flex min-h-7 items-center gap-1 rounded-md border border-cyan-500/50 bg-cyan-500/20 px-2.5 py-1 text-xs font-semibold text-cyan-100 hover:bg-cyan-500/30"
                              >
                                Focus Fan Chart Above <ArrowUpRight className="h-3.5 w-3.5" />
                              </button>
                            }
                            metrics={[
                              { label: "Spot (QTD)", value: fmt(lastAct, meta.digits, suffix) },
                              ...YIELD_HORIZONS.map((h) => {
                                const rec = getForecastByOffset(iso, ind, modelId, h);
                                return {
                                  label: `+${h}Q${rec?.targetPeriod ? ` (${rec.targetPeriod})` : ""}`,
                                  value: fmt(rec?.pointForecast, meta.digits, suffix),
                                };
                              }),
                              {
                                label: "+4Q Change",
                                value:
                                  chg4Bps !== null
                                    ? `${chg4Bps >= 0 ? "+" : ""}${chg4Bps.toFixed(0)} bps`
                                    : "—",
                              },
                              {
                                label: "+4Q 80% Band",
                                value: f4
                                  ? `[${fmt(f4.q10, meta.digits)}${suffix}, ${fmt(f4.q90, meta.digits)}${suffix}]`
                                  : "—",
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
      )}

      {/* TABLE #15: OUT-OF-SAMPLE BACKTEST ACCURACY LEADERBOARD */}
      {subTab === "backtest" && (
        <Card className="space-y-3">
          <div className="space-y-2">
            <div className="grid min-w-0 grid-cols-1 gap-2 sm:grid-cols-3 lg:flex lg:flex-wrap lg:items-center">
              <select
                aria-label="Backtest economy filter"
                value={btIsoFilter}
                onChange={(e) => setBtIsoFilter(e.target.value)}
                className="min-h-8 w-full min-w-0 truncate rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white lg:w-auto"
              >
                <option value="ALL">All Forecasted Economies ({availableIsos.length})</option>
                {availableIsos.map((iso) => (
                  <option key={iso} value={iso}>
                    {iso} — {countryNameMap.get(iso) ?? iso}
                  </option>
                ))}
              </select>

              <select
                aria-label="Backtest indicator filter"
                value={btIndFilter}
                onChange={(e) => setBtIndFilter(e.target.value)}
                className="min-h-8 w-full min-w-0 truncate rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-cyan-200 lg:w-auto"
              >
                <option value="ALL">All Forecasted Indicators</option>
                {Object.entries(INDICATOR_META).map(([k, v]) => (
                  <option key={k} value={k}>
                    {v.label}
                  </option>
                ))}
              </select>

              <select
                aria-label="Backtest horizon filter"
                value={btHorizonFilter}
                onChange={(e) => setBtHorizonFilter(e.target.value)}
                className="min-h-8 w-full min-w-0 truncate rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-indigo-200 lg:w-auto"
              >
                <option value="ALL">All Backtest Horizons</option>
                <option value="1">+1Q Horizon</option>
                <option value="2">+2Q Horizon</option>
                <option value="4">+4Q Horizon</option>
              </select>
            </div>

            <div className="flex min-w-0 flex-col gap-2 sm:flex-row sm:flex-wrap sm:items-center sm:justify-between">
              <LensSwitcherBar
                lenses={BT_LENSES}
                activeLens={btLens}
                onChange={setBtLens}
                allLens={{ id: "all", label: "All (11)", minScreen: "lg" }}
              />

              <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
                <MobileSortSelect
                  options={BT_SORT_OPTIONS}
                  sortId={btSortId}
                  desc={btSortDesc}
                  onChange={(id, desc) => {
                    setBtSortId(id as BtSortId);
                    setBtSortDesc(desc);
                  }}
                />
                <span className="text-[11px] text-slate-400">
                  {sortedBtMetrics.length} OOS cells
                </span>
              </div>
            </div>
          </div>

          <CardBleed className="border-t border-slate-800">
            <div className="max-h-[540px] overflow-x-hidden overflow-y-auto">
              <table className="w-full table-fixed text-left text-xs">
                <thead className="sticky top-0 z-10 border-b border-slate-700 bg-slate-900 text-[11px] text-slate-300">
                  {btLens === "summary" && (
                    <tr>
                      <th className="w-[34%] px-3 py-2 md:px-4">Econ / Indicator</th>
                      <th className="w-[26%] px-1.5 py-2">Model</th>
                      <th
                        onClick={() => toggleBtSort("rmseRatioVsBenchmark")}
                        className="w-[22%] cursor-pointer px-1.5 py-2 text-right select-none hover:text-cyan-300"
                      >
                        RMSE/B
                      </th>
                      <th
                        onClick={() => toggleBtSort("ensembleWeight")}
                        className="w-[18%] cursor-pointer px-3 py-2 text-right select-none hover:text-cyan-300 md:px-4"
                      >
                        Stack
                      </th>
                    </tr>
                  )}
                  {btLens === "errors" && (
                    <tr>
                      <th className="w-[34%] px-3 py-2 md:px-4">Econ / Model</th>
                      <th
                        onClick={() => toggleBtSort("rmse")}
                        className="w-[16.5%] cursor-pointer px-1 py-2 text-right select-none hover:text-cyan-300"
                      >
                        RMSE
                      </th>
                      <th
                        onClick={() => toggleBtSort("mae")}
                        className="w-[16.5%] cursor-pointer px-1 py-2 text-right select-none hover:text-cyan-300"
                      >
                        MAE
                      </th>
                      <th
                        onClick={() => toggleBtSort("crps")}
                        className="w-[16.5%] cursor-pointer px-1 py-2 text-right select-none hover:text-cyan-300"
                      >
                        CRPS
                      </th>
                      <th
                        onClick={() => toggleBtSort("directionalHitRate")}
                        className="w-[16.5%] cursor-pointer px-3 py-2 text-right select-none hover:text-cyan-300 md:px-4"
                      >
                        Hit%
                      </th>
                    </tr>
                  )}
                  {btLens === "all" && (
                    <tr>
                      <th
                        onClick={() => toggleBtSort("countryIso")}
                        className="w-[11%] cursor-pointer px-3 py-2 select-none hover:text-cyan-300"
                      >
                        Economy
                      </th>
                      <th className="w-[15%] px-1.5 py-2">Indicator</th>
                      <th className="w-[6%] px-1 py-2">H</th>
                      <th className="w-[11%] px-1.5 py-2">Model</th>
                      <th className="w-[7%] px-1 py-2 text-right">Orig</th>
                      <th
                        onClick={() => toggleBtSort("rmse")}
                        className="w-[8%] cursor-pointer px-1.5 py-2 text-right select-none hover:text-cyan-300"
                      >
                        RMSE
                      </th>
                      <th
                        onClick={() => toggleBtSort("mae")}
                        className="w-[8%] cursor-pointer px-1.5 py-2 text-right select-none hover:text-cyan-300"
                      >
                        MAE
                      </th>
                      <th
                        onClick={() => toggleBtSort("crps")}
                        className="w-[8%] cursor-pointer px-1.5 py-2 text-right select-none hover:text-cyan-300"
                      >
                        CRPS
                      </th>
                      <th
                        onClick={() => toggleBtSort("rmseRatioVsBenchmark")}
                        className="w-[9%] cursor-pointer px-1.5 py-2 text-right select-none hover:text-cyan-300"
                      >
                        RMSE/B
                      </th>
                      <th
                        onClick={() => toggleBtSort("directionalHitRate")}
                        className="w-[7%] cursor-pointer px-1.5 py-2 text-right select-none hover:text-cyan-300"
                      >
                        Hit%
                      </th>
                      <th
                        onClick={() => toggleBtSort("ensembleWeight")}
                        className="w-[10%] cursor-pointer px-3 py-2 text-right select-none hover:text-cyan-300"
                      >
                        Weight
                      </th>
                    </tr>
                  )}
                </thead>

                <tbody className="divide-y divide-slate-800/70">
                  {sortedBtMetrics.slice(0, 300).map((r: BacktestMetricRecord) => {
                    const rowKey = `${r.countryIso}-${r.indicatorCode}-${r.horizonSteps}-${r.modelId}`;
                    const isExpanded = expandedBtKey === rowKey;
                    const mMeta = MODEL_META[r.modelId];
                    const indInfo = INDICATOR_META[r.indicatorCode];
                    const colCount = btLens === "all" ? 11 : btLens === "errors" ? 5 : 4;

                    return (
                      <Fragment key={rowKey}>
                        <tr
                          tabIndex={0}
                          onClick={() => {
                            focusFan(r.countryIso, r.indicatorCode, r.modelId, false);
                            setExpandedBtKey((prev) => (prev === rowKey ? null : rowKey));
                          }}
                          onKeyDown={(e) => {
                            if (e.key === "Enter" || e.key === " ") {
                              e.preventDefault();
                              focusFan(r.countryIso, r.indicatorCode, r.modelId, false);
                              setExpandedBtKey((prev) => (prev === rowKey ? null : rowKey));
                            }
                          }}
                          className={`cursor-pointer transition hover:bg-slate-800/65 focus:bg-slate-800/65 focus:outline-none ${
                            isExpanded ? "bg-cyan-500/12 ring-1 ring-inset ring-cyan-500/35" : ""
                          }`}
                        >
                          {btLens === "summary" && (
                            <>
                              <td className="px-3 py-2 md:px-4">
                                <div className="truncate font-mono">
                                  <span className="font-semibold text-white">{r.countryIso}</span>{" "}
                                  <span className="text-cyan-300">+{r.horizonSteps}Q</span>
                                </div>
                                <div className="truncate text-[11px] text-slate-300">
                                  {indInfo?.shortLabel ?? r.indicatorCode}
                                </div>
                              </td>
                              <td className="px-1.5 py-2">
                                <span
                                  className={`inline-block max-w-full truncate rounded border px-1.5 py-0.5 font-mono text-[11px] ${
                                    mMeta?.badge ?? "border-slate-700 bg-slate-800 text-slate-200"
                                  }`}
                                >
                                  {mMeta?.short ?? r.modelId}
                                </span>
                                <div className="mt-0.5 font-mono text-[11px] text-slate-400">
                                  {r.nEvalOrigins} orig.
                                </div>
                              </td>
                              <td className="px-1.5 py-2 text-right font-mono">
                                <div className={ratioClass(r.rmseRatioVsBenchmark)}>
                                  {r.rmseRatioVsBenchmark != null
                                    ? `${r.rmseRatioVsBenchmark.toFixed(3)}x`
                                    : "—"}
                                </div>
                                <div className="text-[11px] text-slate-400">
                                  R {fmt(r.rmse, 2)}
                                </div>
                              </td>
                              <td className="px-3 py-2 text-right font-mono md:px-4">
                                {r.modelId === "ENSEMBLE_STACKED" ? (
                                  <span className="text-[11px] font-semibold text-cyan-300">
                                    STACK
                                  </span>
                                ) : r.ensembleWeight != null ? (
                                  <div>
                                    <div className="text-slate-100">
                                      {(r.ensembleWeight * 100).toFixed(0)}%
                                    </div>
                                    <div className="mt-0.5 ml-auto h-1.5 w-10 overflow-hidden rounded-full bg-slate-800">
                                      <div
                                        className="h-full rounded-full bg-cyan-400"
                                        style={{
                                          width: `${Math.round(r.ensembleWeight * 100)}%`,
                                        }}
                                      />
                                    </div>
                                  </div>
                                ) : (
                                  <span className="text-slate-500">—</span>
                                )}
                              </td>
                            </>
                          )}

                          {btLens === "errors" && (
                            <>
                              <td className="px-3 py-2 md:px-4">
                                <div className="truncate font-mono">
                                  <span className="font-semibold text-white">{r.countryIso}</span>{" "}
                                  <span className="text-cyan-300">+{r.horizonSteps}Q</span>
                                </div>
                                <div className="truncate text-[11px] text-slate-300">
                                  {mMeta?.short ?? r.modelId} ·{" "}
                                  {indInfo?.shortLabel ?? r.indicatorCode}
                                </div>
                              </td>
                              <td className="px-1 py-2 text-right font-mono text-slate-200">
                                {fmt(r.rmse, 2)}
                              </td>
                              <td className="px-1 py-2 text-right font-mono text-slate-300">
                                {fmt(r.mae, 2)}
                              </td>
                              <td className="px-1 py-2 text-right font-mono text-slate-300">
                                {fmt(r.crps, 2)}
                              </td>
                              <td className="px-3 py-2 text-right font-mono text-slate-200 md:px-4">
                                {r.directionalHitRate != null
                                  ? `${r.directionalHitRate.toFixed(0)}%`
                                  : "—"}
                              </td>
                            </>
                          )}

                          {btLens === "all" && (
                            <>
                              <td className="truncate px-3 py-2 font-mono font-semibold text-white">
                                {r.countryIso}{" "}
                                <span className="font-sans font-normal text-slate-300">
                                  {countryNameMap.get(r.countryIso) ?? ""}
                                </span>
                              </td>
                              <td className="truncate px-1.5 py-2 text-slate-200">
                                {indInfo?.label ?? r.indicatorCode}
                              </td>
                              <td className="px-1 py-2 font-mono text-cyan-300">
                                +{r.horizonSteps}Q
                              </td>
                              <td className="truncate px-1.5 py-2">
                                <span
                                  className={`rounded border px-1.5 py-0.5 font-mono text-[11px] ${
                                    mMeta?.badge ?? "border-slate-700 bg-slate-800 text-slate-200"
                                  }`}
                                >
                                  {mMeta?.short ?? r.modelId}
                                </span>
                              </td>
                              <td className="px-1 py-2 text-right font-mono text-slate-400">
                                {r.nEvalOrigins}
                              </td>
                              <td className="px-1.5 py-2 text-right font-mono text-slate-200">
                                {fmt(r.rmse, 3)}
                              </td>
                              <td className="px-1.5 py-2 text-right font-mono text-slate-300">
                                {fmt(r.mae, 3)}
                              </td>
                              <td className="px-1.5 py-2 text-right font-mono text-slate-300">
                                {fmt(r.crps, 3)}
                              </td>
                              <td
                                className={`px-1.5 py-2 text-right font-mono ${ratioClass(r.rmseRatioVsBenchmark)}`}
                              >
                                {r.rmseRatioVsBenchmark != null
                                  ? `${r.rmseRatioVsBenchmark.toFixed(3)}x`
                                  : "—"}
                              </td>
                              <td className="px-1.5 py-2 text-right font-mono text-slate-200">
                                {r.directionalHitRate != null
                                  ? `${r.directionalHitRate.toFixed(1)}%`
                                  : "—"}
                              </td>
                              <td className="px-3 py-2 text-right font-mono">
                                {r.modelId === "ENSEMBLE_STACKED"
                                  ? "STACKED"
                                  : r.ensembleWeight != null
                                    ? `${(r.ensembleWeight * 100).toFixed(0)}%`
                                    : "—"}
                              </td>
                            </>
                          )}
                        </tr>

                        {isExpanded && (
                          <InlineDetailRow
                            colSpan={colCount}
                            title={`${r.countryIso} — ${indInfo?.label ?? r.indicatorCode} (+${r.horizonSteps}Q)`}
                            subtitle={`Model: ${mMeta?.label ?? r.modelId} · ${r.nEvalOrigins} expanding-window OOS evaluation origins`}
                            actions={
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  focusFan(r.countryIso, r.indicatorCode, r.modelId, true);
                                }}
                                className="inline-flex min-h-7 items-center gap-1 rounded-md border border-cyan-500/50 bg-cyan-500/20 px-2.5 py-1 text-xs font-semibold text-cyan-100 hover:bg-cyan-500/30"
                              >
                                Load Model Fan Chart <ArrowUpRight className="h-3.5 w-3.5" />
                              </button>
                            }
                            metrics={[
                              {
                                label: "RMSE vs Bench",
                                value:
                                  r.rmseRatioVsBenchmark != null
                                    ? `${r.rmseRatioVsBenchmark.toFixed(3)}x`
                                    : "—",
                              },
                              { label: "OOS RMSE", value: fmt(r.rmse, 3) },
                              { label: "OOS MAE", value: fmt(r.mae, 3) },
                              { label: "OOS CRPS", value: fmt(r.crps, 3) },
                              {
                                label: "Directional Hit",
                                value:
                                  r.directionalHitRate != null
                                    ? `${r.directionalHitRate.toFixed(1)}%`
                                    : "—",
                              },
                              {
                                label: "Stack Weight",
                                value:
                                  r.modelId === "ENSEMBLE_STACKED"
                                    ? "STACKED"
                                    : r.ensembleWeight != null
                                      ? `${(r.ensembleWeight * 100).toFixed(1)}%`
                                      : "—",
                              },
                            ]}
                          />
                        )}
                      </Fragment>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </CardBleed>
        </Card>
      )}

      <footer className="border-t border-slate-800/80 pt-2.5 text-[11px] leading-relaxed text-slate-400">
        Model specifications, citations, and expanding-window out-of-sample backtest diagnostics are
        documented in the{" "}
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
  );
}
