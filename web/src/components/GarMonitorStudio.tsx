import { Fragment, useEffect, useMemo, useState } from "react";
import {
  Activity,
  ArrowUpRight,
  ChevronDown,
  ChevronUp,
  Info,
  ShieldAlert,
  Sparkles,
  TrendingDown,
} from "lucide-react";
import type * as echarts from "echarts";
import { api } from "../api";
import type {
  CountryMeta,
  GarDetailShard,
  GarEconomyRow,
  GarHorizonSnapshot,
  GarOverviewShard,
} from "../types";
import {
  buildBaseChartLayout,
  CHART_FONT_MONO,
  ChartShell,
  SHARED_AXIS_LABEL_STYLE,
  SHARED_AXIS_LINE_STYLE,
  SHARED_SPLIT_LINE_STYLE,
  SHARED_TOOLTIP_STYLE,
  SHARED_Y_AXIS_NAME_STYLE,
  type ChartLegendItem,
} from "./ChartShell";
import { Card, CardBleed, CardSection } from "./ui/Card";
import { useRevealDetail } from "./ui/DetailSheet";
import { SingleEconomyPicker } from "./ui/EconomyPicker";
import { Segmented } from "./ui/Segmented";
import {
  InlineDetailRow,
  LensSwitcherBar,
  MobileSortSelect,
  type TableLensOption,
  useResponsiveLens,
} from "./ui/TablePrimitives";
import { TierRegionFilter } from "./ui/TierRegionFilter";
import {
  filterCountries,
  type RegionFilter,
  type TierFilter,
} from "./ui/constants";

interface GarMonitorStudioProps {
  shard: GarOverviewShard | null;
  countries: CountryMeta[];
  selectedIso: string;
  horizon: 1 | 4;
  onSelectIso: (iso3: string) => void;
  onChangeHorizon: (h: 1 | 4) => void;
  onJumpToEconomy: (iso3: string, contextLabel?: string) => void;
  onOpenForecast: (iso3?: string, indicatorCode?: string, contextLabel?: string) => void;
}

type MatrixLens = "tail" | "fci" | "ews" | "backtest" | "all";
type SortId = "gar5" | "chg4wGar5" | "fci" | "ews" | "qsr" | "iso";
type WaterfallWindow = "1w" | "4w" | "13w";
type TimelineMode = "fan" | "fci" | "ews";

const MATRIX_LENSES: readonly TableLensOption<MatrixLens>[] = [
  { id: "tail", label: "Tail Risk", shortLabel: "Tail" },
  { id: "fci", label: "FCI Stress", shortLabel: "FCI" },
  { id: "ews", label: "EWS Vuln.", shortLabel: "EWS" },
  { id: "backtest", label: "OOS Backtest", shortLabel: "OOS" },
];

const SORT_OPTIONS: readonly { id: SortId; label: string }[] = [
  { id: "gar5", label: "GaR 5% (lowest first)" },
  { id: "chg4wGar5", label: "4W ΔGaR 5%" },
  { id: "fci", label: "FCI 13w Stress" },
  { id: "ews", label: "EWS Score" },
  { id: "qsr", label: "OOS QSR vs No-FCI" },
  { id: "iso", label: "Economy (ISO)" },
];

const HORIZON_OPTIONS = [
  { value: "1", label: "1Q Ahead (Near Tail)", shortLabel: "h = 1Q" },
  { value: "4", label: "4Q Ahead (1-Yr Tail)", shortLabel: "h = 4Q" },
] as const;

const WATERFALL_OPTIONS = [
  { value: "1w", label: "1W", shortLabel: "1W" },
  { value: "4w", label: "4W", shortLabel: "4W" },
  { value: "13w", label: "13W", shortLabel: "13W" },
] as const;

const TIMELINE_OPTIONS = [
  { value: "fan", label: "GaR Fan vs Actual", shortLabel: "GaR Fan" },
  { value: "fci", label: "FCI Block Stress", shortLabel: "FCI Blocks" },
  { value: "ews", label: "EWS Vulnerability", shortLabel: "EWS" },
] as const;

const WATERFALL_LABELS: Record<string, string> = {
  rates_short: "Short Policy Rates",
  term_curve: "Term Curve & Spreads",
  credit_stress: "Credit Stress",
  equity_price: "Real Equities",
  market_vol: "Market Volatility",
  external_fx: "External / FX / ToT",
  activity_news: "Activity Momentum",
  gdp_release: "GDP Release News",
  scale_composition_adj: "FCI Scale / Comp.",
  model_reestimation: "Model Re-estimation",
  target_roll: "Target Quarter Roll",
  rearrangement_adj: "CFG Rearrangement",
  residual_adj: "Residual Adj.",
};

function fmtNum(v: number | null | undefined, digits = 2, suffix = ""): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return `${v.toFixed(digits)}${suffix}`;
}

function fmtSigned(v: number | null | undefined, digits = 2, suffix = ""): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return `${v >= 0 ? "+" : ""}${v.toFixed(digits)}${suffix}`;
}

function fmtPctProb(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return `${(v * 100).toFixed(0)}%`;
}

function fciRegimeClass(regime: string | undefined): string {
  switch (regime) {
    case "Stressed":
      return "border-rose-500/50 bg-rose-500/20 text-rose-200";
    case "Tight":
      return "border-amber-500/45 bg-amber-500/15 text-amber-200";
    case "Loose":
      return "border-emerald-500/45 bg-emerald-500/15 text-emerald-200";
    default:
      return "border-slate-700 bg-slate-800/80 text-slate-200";
  }
}

function ewsRegimeClass(regime: string | undefined): string {
  switch (regime) {
    case "High":
      return "border-rose-500/50 bg-rose-500/20 text-rose-200";
    case "Elevated":
      return "border-amber-500/45 bg-amber-500/15 text-amber-200";
    case "Moderate":
      return "border-cyan-500/45 bg-cyan-500/15 text-cyan-200";
    default:
      return "border-emerald-500/40 bg-emerald-500/15 text-emerald-200";
  }
}

function garTextColor(gar5: number | null | undefined): string {
  if (gar5 === null || gar5 === undefined) return "text-slate-400";
  if (gar5 <= -2.0) return "text-rose-300";
  if (gar5 < 0.0) return "text-amber-300";
  return "text-emerald-300";
}

function deltaTextColor(delta: number | null | undefined, higherIsBetter = true): string {
  if (delta === null || delta === undefined || Math.abs(delta) < 0.01) return "text-slate-400";
  const good = higherIsBetter ? delta > 0 : delta < 0;
  return good ? "text-emerald-300" : "text-rose-300";
}

function buildTailShadedPoints(
  xs: number[],
  pdfs: number[],
  cutoffX: number | null | undefined,
): [number, number][] {
  if (
    cutoffX === null ||
    cutoffX === undefined ||
    !Number.isFinite(cutoffX) ||
    xs.length === 0 ||
    xs.length !== pdfs.length
  ) {
    return [];
  }
  const pts: [number, number][] = [];
  for (let i = 0; i < xs.length; i += 1) {
    const x = xs[i];
    const y = pdfs[i];
    if (x <= cutoffX) {
      pts.push([x, y]);
    } else {
      if (i > 0 && xs[i - 1] < cutoffX) {
        const x0 = xs[i - 1];
        const y0 = pdfs[i - 1];
        const frac = (cutoffX - x0) / Math.max(x - x0, 1e-9);
        const yCut = y0 + frac * (y - y0);
        pts.push([Number(cutoffX.toFixed(3)), Number(yCut.toFixed(5))]);
      }
      break;
    }
  }
  return pts;
}

export function GarMonitorStudio({
  shard,
  countries,
  selectedIso,
  horizon,
  onSelectIso,
  onChangeHorizon,
  onJumpToEconomy,
  onOpenForecast,
}: GarMonitorStudioProps) {
  const [lens, setLens] = useResponsiveLens<MatrixLens>("tail", "all", 1280);
  const [tierFilter, setTierFilter] = useState<TierFilter>("ALL");
  const [regionFilter, setRegionFilter] = useState<RegionFilter>("ALL");
  const [sortId, setSortId] = useState<SortId>("gar5");
  const [sortDesc, setSortDesc] = useState<boolean>(false);
  const [expandedIso, setExpandedIso] = useState<string | null>(null);
  const [waterfallWin, setWaterfallWin] = useState<WaterfallWindow>("4w");
  const [timelineMode, setTimelineMode] = useState<TimelineMode>("fan");
  const [detailShard, setDetailShard] = useState<GarDetailShard | null>(null);
  const [detailLoading, setDetailLoading] = useState<boolean>(false);
  const { detailRef, revealDetail } = useRevealDetail();

  const hKey = horizon === 1 ? "h1" : "h4";

  const economies = shard?.economies ?? [];
  const garIsoSet = useMemo(() => new Set(economies.map((e) => e.countryIso)), [economies]);

  const pickerCountries = useMemo(() => {
    const matched = countries.filter((c) => garIsoSet.has(c.iso3));
    if (matched.length > 0) return matched;
    return economies.map<CountryMeta>((e) => ({
      iso3: e.countryIso,
      iso2: e.countryIso.slice(0, 2),
      name: e.name,
      region: e.region,
      tier: e.tier,
      currency: "",
      centralBank: "",
      isG10: e.tier === "G10",
      isG20: true,
      isOecd: false,
      isEurozoneMember: false,
    }));
  }, [countries, garIsoSet, economies]);

  const activeRow = useMemo<GarEconomyRow | null>(() => {
    if (economies.length === 0) return null;
    return economies.find((e) => e.countryIso === selectedIso) ?? economies[0];
  }, [economies, selectedIso]);

  const activeIso = activeRow?.countryIso ?? selectedIso;

  useEffect(() => {
    if (!activeIso || economies.length === 0) return;
    let alive = true;
    setDetailLoading(true);
    api
      .getGarDetail(activeIso)
      .then((d) => {
        if (alive) setDetailShard(d);
      })
      .catch(() => {
        if (alive) setDetailShard(null);
      })
      .finally(() => {
        if (alive) setDetailLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [activeIso, economies.length]);

  const filteredRows = useMemo(() => {
    const metaByIso = new Map(pickerCountries.map((c) => [c.iso3, c]));
    const allowedIsos = new Set(
      filterCountries(pickerCountries, tierFilter, regionFilter, "").map((c) => c.iso3),
    );
    const list = economies.filter(
      (e) => allowedIsos.has(e.countryIso) || !metaByIso.has(e.countryIso),
    );

    const getVal = (row: GarEconomyRow): number | string => {
      const hz = row.horizons[hKey];
      switch (sortId) {
        case "gar5":
          return hz?.gar5 ?? 999;
        case "chg4wGar5":
          return hz?.chg4wGar5 ?? 999;
        case "fci":
          return row.fci?.fciEwma13w ?? -999;
        case "ews":
          return row.ews?.ewsScore ?? -999;
        case "qsr":
          return hz?.backtest?.EX_COVID?.qsrVsNoFci ?? 999;
        case "iso":
          return row.countryIso;
      }
    };

    return [...list].sort((a, b) => {
      const va = getVal(a);
      const vb = getVal(b);
      if (typeof va === "string" && typeof vb === "string") {
        return sortDesc ? vb.localeCompare(va) : va.localeCompare(vb);
      }
      const diff = Number(va) - Number(vb);
      return sortDesc ? -diff : diff;
    });
  }, [economies, pickerCountries, tierFilter, regionFilter, sortId, sortDesc, hKey]);

  // Global summary KPIs for active horizon
  const summaryStats = useMemo(() => {
    const garVals = economies
      .map((e) => e.horizons[hKey]?.gar5)
      .filter((v): v is number => v !== null && v !== undefined && Number.isFinite(v))
      .sort((a, b) => a - b);
    const medGar =
      garVals.length > 0 ? garVals[Math.floor(garVals.length / 2)] : null;
    const stressedCnt = economies.filter((e) => e.fci?.regime === "Stressed").length;
    const tightCnt = economies.filter((e) => e.fci?.regime === "Tight").length;

    let worstShift: { iso: string; chg: number } | null = null;
    for (const e of economies) {
      const c = e.horizons[hKey]?.chg4wGar5;
      if (c !== null && c !== undefined && Number.isFinite(c)) {
        if (!worstShift || c < worstShift.chg) {
          worstShift = { iso: e.countryIso, chg: c };
        }
      }
    }
    return { medGar, stressedCnt, tightCnt, worstShift };
  }, [economies, hKey]);

  const pooledExCovid = shard?.pooledBacktest?.[hKey]?.EX_COVID ?? null;
  const pooledFull = shard?.pooledBacktest?.[hKey]?.FULL ?? null;

  // Chart 1: Conditional Skew-t Density Option
  const activeHz: GarHorizonSnapshot | undefined = activeRow?.horizons[hKey];
  const activeDensity = activeRow?.densities?.[hKey];

  const densityChartOption = useMemo<
    ((ctx: { isNarrow: boolean; isCompact: boolean }) => echarts.EChartsOption) | null
  >(() => {
    if (!activeRow || !activeHz || !activeDensity?.current) return null;
    const cur = activeDensity.current;
    const w4 = activeDensity.w4Ago;
    const norm = activeDensity.normal;

    const curPts = cur.x.map((x, i) => [x, cur.pdf[i]] as [number, number]);
    const w4Pts = w4 ? w4.x.map((x, i) => [x, w4.pdf[i]] as [number, number]) : [];
    const normPts = norm ? norm.x.map((x, i) => [x, norm.pdf[i]] as [number, number]) : [];
    const tailPts = buildTailShadedPoints(cur.x, cur.pdf, activeHz.gar5);

    const markLines: Record<string, unknown>[] = [
      {
        xAxis: 0,
        lineStyle: { color: "rgba(148,163,184,0.45)", type: "dotted", width: 1 },
        label: { show: false },
      },
    ];
    if (activeHz.gar5 !== null) {
      markLines.push({
        xAxis: activeHz.gar5,
        lineStyle: { color: "#f43f5e", type: "dashed", width: 1.5 },
        label: {
          formatter: `GaR 5%: ${activeHz.gar5.toFixed(1)}%`,
          color: "#fda4af",
          fontFamily: CHART_FONT_MONO,
          fontSize: 10,
          position: "insideEndTop",
        },
      });
    }
    if (activeHz.q50 !== null) {
      markLines.push({
        xAxis: activeHz.q50,
        lineStyle: { color: "#22d3ee", type: "dashed", width: 1.2 },
        label: {
          formatter: `Med: ${activeHz.q50.toFixed(1)}%`,
          color: "#67e8f9",
          fontFamily: CHART_FONT_MONO,
          fontSize: 10,
          position: "insideEndTop",
        },
      });
    }

    return ({ isNarrow }) => ({
      ...buildBaseChartLayout({
        left: isNarrow ? 6 : 10,
        right: 12,
        top: 20,
        bottom: 26,
      }),
      tooltip: {
        ...SHARED_TOOLTIP_STYLE,
        trigger: "axis",
        formatter: (params: unknown) => {
          const arr = Array.isArray(params) ? params : [];
          if (arr.length === 0) return "";
          const xVal = Number((arr[0] as { value?: [number, number] }).value?.[0] ?? 0);
          const rows = arr
            .filter((p) => !String((p as { seriesName?: string }).seriesName ?? "").startsWith("_"))
            .map((p) => {
              const rec = p as { seriesName: string; color: string; value: [number, number] };
              return `<div style="display:flex;justify-content:space-between;gap:12px;">
                <span><span style="display:inline-block;width:8px;height:8px;border-radius:99px;background:${rec.color};margin-right:6px;"></span>${rec.seriesName}</span>
                <b>${Number(rec.value[1]).toFixed(3)}</b>
              </div>`;
            })
            .join("");
          return `<div style="font-weight:600;margin-bottom:4px;">Growth: ${xVal.toFixed(2)}%</div>${rows}`;
        },
      },
      xAxis: {
        type: "value",
        min: activeDensity.xMin,
        max: activeDensity.xMax,
        name: activeHz.targetTransform === "YOY_PCT" ? "% YoY" : "% QoQ SAAR",
        nameLocation: "middle",
        nameGap: 18,
        nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
        axisLabel: {
          ...SHARED_AXIS_LABEL_STYLE,
          formatter: (v: number) => `${v.toFixed(0)}%`,
        },
        axisLine: SHARED_AXIS_LINE_STYLE,
        splitLine: SHARED_SPLIT_LINE_STYLE,
      },
      yAxis: {
        type: "value",
        show: false,
      },
      series: [
        {
          name: "_tail_fill",
          type: "line",
          data: tailPts,
          smooth: 0.25,
          symbol: "none",
          silent: true,
          lineStyle: { width: 0 },
          areaStyle: { color: "rgba(244, 63, 94, 0.32)" },
          z: 2,
        },
        {
          name: "Current Density",
          type: "line",
          data: curPts,
          smooth: 0.25,
          symbol: "none",
          lineStyle: { color: "#22d3ee", width: 2.2 },
          itemStyle: { color: "#22d3ee" },
          markLine: {
            silent: true,
            symbol: "none",
            data: markLines,
          },
          z: 5,
        },
        ...(w4Pts.length > 0
          ? [
              {
                name: "4 Weeks Ago",
                type: "line" as const,
                data: w4Pts,
                smooth: 0.25,
                symbol: "none",
                lineStyle: { color: "#fbbf24", width: 1.6, type: "dashed" as const },
                itemStyle: { color: "#fbbf24" },
                z: 4,
              },
            ]
          : []),
        ...(normPts.length > 0
          ? [
              {
                name: "Normal FCI (=0)",
                type: "line" as const,
                data: normPts,
                smooth: 0.25,
                symbol: "none",
                lineStyle: { color: "#94a3b8", width: 1.4, type: "dotted" as const },
                itemStyle: { color: "#94a3b8" },
                z: 3,
              },
            ]
          : []),
      ],
    });
  }, [activeRow, activeHz, activeDensity]);

  const densityLegend = useMemo<ChartLegendItem[]>(
    () => [
      { name: "Current Density", color: "#22d3ee", kind: "line" },
      { name: "4 Weeks Ago", color: "#fbbf24", kind: "dashed" },
      { name: "Normal FCI (=0)", color: "#94a3b8", kind: "dotted" },
    ],
    [],
  );

  // Chart 2: Exact Weekly ΔGaR 5% Waterfall
  const activeWaterfall = detailShard?.waterfalls?.[hKey]?.[waterfallWin] ?? null;
  const waterfallTotal = useMemo(() => {
    if (!activeWaterfall) return null;
    return Object.values(activeWaterfall).reduce((acc, v) => acc + (Number.isFinite(v) ? v : 0), 0);
  }, [activeWaterfall]);

  const waterfallOption = useMemo<echarts.EChartsOption | null>(() => {
    if (!activeWaterfall) return null;
    const entries = Object.entries(activeWaterfall)
      .filter(([, val]) => Number.isFinite(val) && Math.abs(val) >= 0.005)
      .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));

    if (entries.length === 0) return null;
    const labels = entries.map(([k]) => WATERFALL_LABELS[k] ?? k);
    const values = entries.map(([, v]) => Number(v.toFixed(3)));

    return {
      ...buildBaseChartLayout({ left: 8, right: 20, top: 12, bottom: 22 }),
      tooltip: {
        ...SHARED_TOOLTIP_STYLE,
        trigger: "axis",
        axisPointer: { type: "shadow" },
        formatter: (params: unknown) => {
          const item = (Array.isArray(params) ? params[0] : params) as {
            name: string;
            value: number;
          };
          const v = Number(item.value ?? 0);
          const tone = v >= 0 ? "Tail risk eased" : "Tail risk tightened";
          return `<div style="font-weight:600;">${item.name}</div>
            <div>${v >= 0 ? "+" : ""}${v.toFixed(2)} pp (${tone})</div>`;
        },
      },
      xAxis: {
        type: "value",
        axisLabel: {
          ...SHARED_AXIS_LABEL_STYLE,
          formatter: (v: number) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}`,
        },
        axisLine: SHARED_AXIS_LINE_STYLE,
        splitLine: SHARED_SPLIT_LINE_STYLE,
      },
      yAxis: {
        type: "category",
        inverse: true,
        data: labels,
        axisLabel: {
          color: "#cbd5e1",
          fontSize: 11,
        },
        axisLine: SHARED_AXIS_LINE_STYLE,
      },
      series: [
        {
          name: "ΔGaR 5% (pp)",
          type: "bar",
          barMaxWidth: 18,
          data: values.map((v) => ({
            value: v,
            itemStyle: {
              color: v >= 0 ? "#34d399" : "#f43f5e",
              borderRadius: v >= 0 ? [0, 3, 3, 0] : [3, 0, 0, 3],
            },
          })),
          label: {
            show: true,
            position: "outside",
            formatter: (p: { value?: unknown }) => {
              const v = Number(p.value ?? 0);
              return `${v >= 0 ? "+" : ""}${v.toFixed(2)}`;
            },
            color: "#e2e8f0",
            fontFamily: CHART_FONT_MONO,
            fontSize: 10,
          },
        },
      ],
    };
  }, [activeWaterfall]);

  // Chart 3: Historical GaR Fan / FCI Blocks / EWS Timeline
  const timelineOption = useMemo<echarts.EChartsOption | null>(() => {
    if (!detailShard) return null;

    if (timelineMode === "fan") {
      const pts = detailShard.garFanHistory?.[hKey] ?? [];
      if (pts.length === 0) return null;
      const dates = pts.map((p) => p.period);
      const oosQ05 = pts.map((p) => (p.kind === "PSEUDO_OOS" ? p.q05 : null));
      const insQ05 = pts.map((p) => (p.kind === "INSAMPLE_REFIT" ? p.q05 : null));
      const oosQ50 = pts.map((p) => (p.kind === "PSEUDO_OOS" ? p.q50 : null));
      const insQ50 = pts.map((p) => (p.kind === "INSAMPLE_REFIT" ? p.q50 : null));
      const q90 = pts.map((p) => p.q90);
      const actual = pts.map((p) => p.actual);

      return {
        ...buildBaseChartLayout({ left: 8, right: 12, top: 18, bottom: 28 }),
        tooltip: { ...SHARED_TOOLTIP_STYLE, trigger: "axis" },
        xAxis: {
          type: "category",
          data: dates,
          axisLabel: SHARED_AXIS_LABEL_STYLE,
          axisLine: SHARED_AXIS_LINE_STYLE,
        },
        yAxis: {
          type: "value",
          name: activeHz?.targetTransform === "YOY_PCT" ? "% YoY" : "% QoQ SAAR",
          nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
          axisLabel: {
            ...SHARED_AXIS_LABEL_STYLE,
            formatter: (v: number) => `${v.toFixed(0)}%`,
          },
          splitLine: SHARED_SPLIT_LINE_STYLE,
        },
        series: [
          {
            name: "Realized GDP",
            type: "line",
            data: actual,
            symbol: "none",
            lineStyle: { color: "#f8fafc", width: 2 },
            itemStyle: { color: "#f8fafc" },
            z: 6,
          },
          {
            name: "GaR 5% (Pseudo-OOS)",
            type: "line",
            data: oosQ05,
            symbol: "none",
            lineStyle: { color: "#f43f5e", width: 2.2 },
            itemStyle: { color: "#f43f5e" },
            z: 5,
          },
          {
            name: "GaR 5% (In-Sample <07)",
            type: "line",
            data: insQ05,
            symbol: "none",
            lineStyle: { color: "#fb7185", width: 1.6, type: "dashed" },
            itemStyle: { color: "#fb7185" },
            z: 4,
          },
          {
            name: "Median q50 (OOS)",
            type: "line",
            data: oosQ50,
            symbol: "none",
            lineStyle: { color: "#22d3ee", width: 1.6 },
            itemStyle: { color: "#22d3ee" },
            z: 4,
          },
          {
            name: "Median q50 (<07)",
            type: "line",
            data: insQ50,
            symbol: "none",
            lineStyle: { color: "#67e8f9", width: 1.2, type: "dashed" },
            itemStyle: { color: "#67e8f9" },
            z: 3,
          },
          {
            name: "Upside q90",
            type: "line",
            data: q90,
            symbol: "none",
            lineStyle: { color: "#34d399", width: 1.2, type: "dotted" },
            itemStyle: { color: "#34d399" },
            z: 3,
          },
        ],
      };
    }

    if (timelineMode === "fci") {
      const pts = detailShard.fciHistory ?? [];
      if (pts.length === 0) return null;
      const dates = pts.map((p) => p.date);
      return {
        ...buildBaseChartLayout({ left: 8, right: 12, top: 18, bottom: 28 }),
        tooltip: { ...SHARED_TOOLTIP_STYLE, trigger: "axis" },
        xAxis: {
          type: "category",
          data: dates,
          axisLabel: SHARED_AXIS_LABEL_STYLE,
          axisLine: SHARED_AXIS_LINE_STYLE,
        },
        yAxis: {
          type: "value",
          name: "FCI (σ)",
          nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
          axisLabel: SHARED_AXIS_LABEL_STYLE,
          splitLine: SHARED_SPLIT_LINE_STYLE,
        },
        series: [
          {
            name: "FCI 13w EWMA",
            type: "line",
            data: pts.map((p) => p.fci),
            symbol: "none",
            lineStyle: { color: "#f8fafc", width: 2.2 },
            itemStyle: { color: "#f8fafc" },
            z: 6,
          },
          {
            name: "Rates",
            type: "bar",
            stack: "fci",
            data: pts.map((p) => p.rates),
            itemStyle: { color: "#38bdf8" },
          },
          {
            name: "Curve",
            type: "bar",
            stack: "fci",
            data: pts.map((p) => p.curve),
            itemStyle: { color: "#818cf8" },
          },
          {
            name: "Credit",
            type: "bar",
            stack: "fci",
            data: pts.map((p) => p.credit),
            itemStyle: { color: "#f43f5e" },
          },
          {
            name: "Equity",
            type: "bar",
            stack: "fci",
            data: pts.map((p) => p.equity),
            itemStyle: { color: "#fbbf24" },
          },
          {
            name: "Vol",
            type: "bar",
            stack: "fci",
            data: pts.map((p) => p.vol),
            itemStyle: { color: "#f472b6" },
          },
          {
            name: "External/FX",
            type: "bar",
            stack: "fci",
            data: pts.map((p) => p.fx),
            itemStyle: { color: "#34d399" },
          },
        ],
      };
    }

    // EWS timeline
    const pts = detailShard.ewsHistory ?? [];
    if (pts.length === 0) return null;
    return {
      ...buildBaseChartLayout({ left: 8, right: 12, top: 18, bottom: 28 }),
      tooltip: { ...SHARED_TOOLTIP_STYLE, trigger: "axis" },
      xAxis: {
        type: "category",
        data: pts.map((p) => p.period),
        axisLabel: SHARED_AXIS_LABEL_STYLE,
        axisLine: SHARED_AXIS_LINE_STYLE,
      },
      yAxis: [
        {
          type: "value",
          name: "Score (0–100)",
          min: 0,
          max: 100,
          nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
          axisLabel: SHARED_AXIS_LABEL_STYLE,
          splitLine: SHARED_SPLIT_LINE_STYLE,
        },
        {
          type: "value",
          name: "Pillar z",
          nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
          axisLabel: SHARED_AXIS_LABEL_STYLE,
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: "EWS Score (0–100)",
          type: "line",
          yAxisIndex: 0,
          data: pts.map((p) => p.score),
          symbol: "none",
          lineStyle: { color: "#fbbf24", width: 2.2 },
          itemStyle: { color: "#fbbf24" },
        },
        {
          name: "Credit Boom z",
          type: "line",
          yAxisIndex: 1,
          data: pts.map((p) => p.credit),
          symbol: "none",
          lineStyle: { color: "#f43f5e", width: 1.4 },
          itemStyle: { color: "#f43f5e" },
        },
        {
          name: "Housing Val. z",
          type: "line",
          yAxisIndex: 1,
          data: pts.map((p) => p.housing),
          symbol: "none",
          lineStyle: { color: "#a78bfa", width: 1.4 },
          itemStyle: { color: "#a78bfa" },
        },
        {
          name: "External CA z",
          type: "line",
          yAxisIndex: 1,
          data: pts.map((p) => p.external),
          symbol: "none",
          lineStyle: { color: "#22d3ee", width: 1.4 },
          itemStyle: { color: "#22d3ee" },
        },
        {
          name: "REER Overval. z",
          type: "line",
          yAxisIndex: 1,
          data: pts.map((p) => p.reer),
          symbol: "none",
          lineStyle: { color: "#34d399", width: 1.4 },
          itemStyle: { color: "#34d399" },
        },
      ],
    };
  }, [detailShard, timelineMode, hKey, activeHz]);

  if (!shard || economies.length === 0) {
    return (
      <Card className="text-xs text-slate-300">
        No Growth-at-Risk distributions published yet. Run{" "}
        <code className="text-cyan-300">uv run econwatch gar run --tier CORE --run-backtest</code>{" "}
        followed by <code className="text-cyan-300">uv run econwatch publish</code>.
      </Card>
    );
  }

  const colCount =
    lens === "all"
      ? 10
      : lens === "tail"
        ? 5
        : lens === "fci"
          ? 4
          : lens === "ews"
            ? 4
            : 4;

  const inspectEconomy = (iso: string) => {
    onSelectIso(iso);
    revealDetail();
  };

  return (
    <section className="space-y-4">
      {/* 1. Global Tail-Risk & FCI Breadth Header */}
      <Card className="space-y-3">
        <div className="flex min-w-0 flex-wrap items-start justify-between gap-3">
          <div className="min-w-0 space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 rounded-md border border-rose-500/40 bg-rose-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-rose-200">
                <ShieldAlert className="h-3.5 w-3.5 shrink-0" />
                As of {shard.asOfWeekDate}
              </span>
              <span className="rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono text-[11px] text-slate-300">
                {economies.length} CORE Economies · Hierarchical Panel QR
              </span>
            </div>
            <h2 className="text-base font-bold text-white">
              High-Frequency Growth-at-Risk (GaR) &amp; Structural Early Warning Monitor
            </h2>
            <p className="max-w-4xl text-xs leading-relaxed text-slate-300">
              Weekly strictly causal 6-block FCI paired with joint L1 hierarchical quantile
              regression from the 5th to the 90th percentile and a 4-pillar quarterly EWS
              vulnerability scorecard.
            </p>
          </div>

          <div className="w-full sm:w-auto">
            <Segmented
              ariaLabel="Forecast horizon"
              options={HORIZON_OPTIONS}
              value={String(horizon) as "1" | "4"}
              onChange={(v) => onChangeHorizon(v === "1" ? 1 : 4)}
            />
          </div>
        </div>

        {/* KPI Strip */}
        <CardSection>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="min-w-0">
              <div className="truncate text-[11px] font-medium text-slate-400">
                G10 / EM Median FCI
              </div>
              <div className="mt-0.5 flex items-baseline gap-1.5 font-mono text-base font-bold sm:text-lg">
                <span className="text-cyan-200">{fmtSigned(shard.pulse?.g10MedianFci, 2, "σ")}</span>
                <span className="text-xs text-slate-500">/</span>
                <span className="text-indigo-200">{fmtSigned(shard.pulse?.emMedianFci, 2, "σ")}</span>
              </div>
            </div>

            <div className="min-w-0">
              <div className="truncate text-[11px] font-medium text-slate-400">
                Median GaR 5% ({horizon}Q)
              </div>
              <div
                className={`mt-0.5 font-mono text-base font-bold sm:text-lg ${garTextColor(summaryStats.medGar)}`}
              >
                {fmtNum(summaryStats.medGar, 2, "%")}
              </div>
            </div>

            <div className="min-w-0">
              <div className="truncate text-[11px] font-medium text-slate-400">
                FCI Stressed / Tight
              </div>
              <div className="mt-0.5 flex items-baseline gap-1.5 font-mono text-base font-bold sm:text-lg">
                <span className="text-rose-300">{summaryStats.stressedCnt}</span>
                <span className="text-xs text-slate-500">/</span>
                <span className="text-amber-300">{summaryStats.tightCnt}</span>
                <span className="text-[11px] font-normal text-slate-400">of {economies.length}</span>
              </div>
            </div>

            <div className="min-w-0">
              <div className="truncate text-[11px] font-medium text-slate-400">
                Worst 4W Tail Shift ({horizon}Q)
              </div>
              {summaryStats.worstShift ? (
                <button
                  type="button"
                  onClick={() => inspectEconomy(summaryStats.worstShift!.iso)}
                  className="mt-0.5 flex items-baseline gap-1.5 font-mono text-base font-bold text-rose-300 hover:underline sm:text-lg"
                >
                  <span>{summaryStats.worstShift.iso}</span>
                  <span>{fmtSigned(summaryStats.worstShift.chg, 2, "pp")}</span>
                </button>
              ) : (
                <div className="mt-0.5 font-mono text-base font-bold text-slate-400">—</div>
              )}
            </div>
          </div>
        </CardSection>

        {/* Pooled Pseudo-OOS Backtest Honesty Strip */}
        {(pooledExCovid || pooledFull) && (
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 text-[11px] text-slate-300">
            <span className="inline-flex items-center gap-1 font-semibold text-cyan-200">
              <Info className="h-3.5 w-3.5 shrink-0" />
              Pooled OOS Backtest (2007–2025, h={horizon}Q):
            </span>
            {pooledExCovid && (
              <span className="inline-flex flex-wrap items-center gap-x-2 gap-y-1 font-mono">
                {pooledExCovid.calibrationStatus === "UNCALIBRATED" && (
                  <span
                    title="Time-clustered 95% CI excludes nominal 5% tail hit rate."
                    className="rounded border border-amber-500/50 bg-amber-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-amber-200"
                  >
                    Uncalibrated
                  </span>
                )}
                {pooledExCovid.calibrationStatus === "UNCONDITIONAL_ONLY" && (
                  <span
                    title="Unconditional 5% coverage is inside the 95% CI, but pooled Dynamic Quantile test rejects conditional independence due to crisis-era clustering."
                    className="rounded border border-amber-500/45 bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-amber-200"
                  >
                    Uncond. Cov. Only
                  </span>
                )}
                {pooledExCovid.skillStatus === "BELOW_BENCHMARK" && (
                  <span
                    title="Tail pinball loss trails the Gaussian AR(1) benchmark at p < 0.10; FCI adds value within QR but the horizon trails AR(1)."
                    className="rounded border border-rose-500/45 bg-rose-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-rose-200"
                  >
                    Below AR(1) Bench
                  </span>
                )}
                <span>
                  Ex-COVID QSR/No-FCI:{" "}
                  <b
                    className={
                      pooledExCovid.calibrationStatus !== "CALIBRATED" ||
                      pooledExCovid.skillStatus === "BELOW_BENCHMARK"
                        ? "text-amber-300"
                        : (pooledExCovid.qsrVsNoFci ?? 1) < 1
                          ? "text-emerald-300"
                          : "text-amber-300"
                    }
                  >
                    {fmtNum(pooledExCovid.qsrVsNoFci, 3)}
                  </b>{" "}
                  · QSR/AR1:{" "}
                  <b
                    className={
                      pooledExCovid.skillStatus === "BELOW_BENCHMARK"
                        ? "text-rose-300"
                        : "text-slate-100"
                    }
                  >
                    {fmtNum(pooledExCovid.qsrVsAr1, 3)}
                  </b>{" "}
                  · 5% Cov: <b>{fmtPctProb(pooledExCovid.empCovQ05)}</b> [
                  {fmtPctProb(pooledExCovid.covCiLow)}–{fmtPctProb(pooledExCovid.covCiHigh)}] (n=
                  {pooledExCovid.nEval})
                </span>
              </span>
            )}
            {pooledFull && (
              <span className="font-mono text-slate-400">
                Full QSR/No-FCI: {fmtNum(pooledFull.qsrVsNoFci, 3)} · 5% Cov:{" "}
                {fmtPctProb(pooledFull.empCovQ05)}
              </span>
            )}
          </div>
        )}
      </Card>

      {/* 2. 23-Economy GaR & EWS Matrix */}
      <Card className="space-y-3">
        <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
          <div className="min-w-0">
            <h3 className="text-sm font-semibold text-white">
              23-Economy Tail-Risk &amp; Vulnerability Matrix ({horizon}Q Ahead)
            </h3>
            <p className="text-[11px] text-slate-400">
              Tap any row for full quantile scorecard &amp; navigation, or inspect deep-dive charts
              below.
            </p>
          </div>
          <LensSwitcherBar
            lenses={MATRIX_LENSES}
            activeLens={lens}
            onChange={setLens}
            allLens={{ id: "all", label: "All Columns", minScreen: "xl" }}
          />
        </div>

        <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
          <TierRegionFilter
            tier={tierFilter}
            region={regionFilter}
            onTierChange={setTierFilter}
            onRegionChange={setRegionFilter}
            totalCount={economies.length}
          />
          <MobileSortSelect
            options={SORT_OPTIONS}
            sortId={sortId}
            desc={sortDesc}
            onChange={(id, d) => {
              setSortId(id as SortId);
              setSortDesc(d);
            }}
          />
        </div>

        <CardBleed>
          <table className="w-full table-fixed border-collapse text-left text-xs">
            <thead>
              <tr className="border-y border-slate-800 bg-slate-950/80 text-[11px] font-semibold text-slate-400">
                <th className="w-[26%] px-2 py-2 sm:w-[22%] sm:px-3">Economy</th>
                {(lens === "tail" || lens === "all") && (
                  <>
                    <th className="px-1.5 py-2 text-right">GaR 5%</th>
                    <th className="px-1.5 py-2 text-right">4W Δ</th>
                    <th className="px-1.5 py-2 text-right">Med</th>
                    <th className="hidden px-1.5 py-2 text-right sm:table-cell">ES 5%</th>
                    {lens === "all" && (
                      <th className="px-1.5 py-2 text-right">P(&lt;0)</th>
                    )}
                  </>
                )}
                {(lens === "fci" || lens === "all") && (
                  <>
                    <th className="px-1.5 py-2 text-right">FCI 13w</th>
                    {lens === "fci" && <th className="px-1.5 py-2 text-right">4W Δ</th>}
                    <th className="px-1.5 py-2 text-center">FCI Reg.</th>
                  </>
                )}
                {(lens === "ews" || lens === "all") && (
                  <>
                    <th className="px-1.5 py-2 text-right">EWS</th>
                    {lens === "ews" && <th className="px-1.5 py-2 text-right">Cr.Gap</th>}
                    {lens === "ews" && <th className="px-1.5 py-2 text-center">Vuln.</th>}
                  </>
                )}
                {(lens === "backtest" || lens === "all") && (
                  <>
                    <th className="px-1.5 py-2 text-right">QSR</th>
                    {lens === "backtest" && (
                      <>
                        <th className="px-1.5 py-2 text-right">5% Cov</th>
                        <th className="px-1.5 py-2 text-right">n</th>
                      </>
                    )}
                  </>
                )}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80">
              {filteredRows.map((row) => {
                const hz = row.horizons[hKey];
                const bt = hz?.backtest?.EX_COVID;
                const isExpanded = expandedIso === row.countryIso;
                const isSelected = activeIso === row.countryIso;
                const isYoy = horizon === 1 && hz?.targetTransform === "YOY_PCT";
                const isPrior = hz?.dataSufficiency === "PRIOR_DOMINATED";

                return (
                  <Fragment key={row.countryIso}>
                    <tr
                      onClick={() =>
                        setExpandedIso((prev) =>
                          prev === row.countryIso ? null : row.countryIso,
                        )
                      }
                      className={`cursor-pointer transition hover:bg-slate-800/60 ${
                        isSelected ? "bg-cyan-950/25" : ""
                      }`}
                    >
                      <td className="px-2 py-2 sm:px-3">
                        <div className="flex min-w-0 items-center gap-1">
                          {isExpanded ? (
                            <ChevronUp className="h-3 w-3 shrink-0 text-cyan-300" />
                          ) : (
                            <ChevronDown className="h-3 w-3 shrink-0 text-slate-500" />
                          )}
                          <span className="font-mono font-bold text-cyan-300">
                            {row.countryIso}
                          </span>
                          <span className="hidden truncate text-slate-200 sm:inline">
                            {row.name}
                          </span>
                          {isYoy && (
                            <span
                              title="Native YoY growth basis (non-seasonal level unavailable)"
                              className="shrink-0 rounded border border-indigo-500/40 bg-indigo-500/15 px-1 font-mono text-[9px] text-indigo-200 sm:text-[10px]"
                            >
                              YoY
                            </span>
                          )}
                          {isPrior && (
                            <span
                              title="Short sample or partial FCI history – regularized toward pooled panel slope"
                              className="shrink-0 rounded border border-amber-500/40 bg-amber-500/15 px-1 font-mono text-[9px] text-amber-200 sm:text-[10px]"
                            >
                              Prior
                            </span>
                          )}
                        </div>
                      </td>

                      {(lens === "tail" || lens === "all") && (
                        <>
                          <td
                            className={`px-1.5 py-2 text-right font-mono font-semibold ${
                              isPrior ? "italic text-slate-400" : garTextColor(hz?.gar5)
                            }`}
                          >
                            {fmtNum(hz?.gar5, 1, "%")}
                          </td>
                          <td
                            className={`px-1.5 py-2 text-right font-mono ${deltaTextColor(hz?.chg4wGar5, true)}`}
                          >
                            {fmtSigned(hz?.chg4wGar5, 2)}
                          </td>
                          <td className="px-1.5 py-2 text-right font-mono text-slate-200">
                            {fmtNum(hz?.q50, 1, "%")}
                          </td>
                          <td className="hidden px-1.5 py-2 text-right font-mono text-rose-200/90 sm:table-cell">
                            {fmtNum(hz?.es5, 1, "%")}
                          </td>
                          {lens === "all" && (
                            <td className="px-1.5 py-2 text-right font-mono text-slate-300">
                              {fmtPctProb(hz?.probBelowZero)}
                            </td>
                          )}
                        </>
                      )}

                      {(lens === "fci" || lens === "all") && (
                        <>
                          <td
                            className={`px-1.5 py-2 text-right font-mono font-semibold ${deltaTextColor(row.fci?.fciEwma13w, false)}`}
                          >
                            {fmtSigned(row.fci?.fciEwma13w, 2)}
                          </td>
                          {lens === "fci" && (
                            <td
                              className={`px-1.5 py-2 text-right font-mono ${deltaTextColor(row.fci?.chg4w, false)}`}
                            >
                              {fmtSigned(row.fci?.chg4w, 2)}
                            </td>
                          )}
                          <td className="px-1.5 py-2 text-center">
                            <span
                              className={`inline-block rounded border px-1.5 py-0.5 text-[10px] font-semibold ${fciRegimeClass(row.fci?.regime)}`}
                            >
                              {row.fci?.regime ?? "—"}
                            </span>
                          </td>
                        </>
                      )}

                      {(lens === "ews" || lens === "all") && (
                        <>
                          <td className="px-1.5 py-2 text-right font-mono text-slate-100">
                            {fmtNum(row.ews?.ewsScore, 0)}
                          </td>
                          {lens === "ews" && (
                            <td className="px-1.5 py-2 text-right font-mono text-slate-300">
                              {fmtSigned(row.ews?.creditGapPp, 1)}
                            </td>
                          )}
                          {lens === "ews" && (
                            <td className="px-1.5 py-2 text-center">
                              <span
                                className={`inline-block rounded border px-1.5 py-0.5 text-[10px] font-semibold ${ewsRegimeClass(row.ews?.regime)}`}
                              >
                                {row.ews?.regime ?? "—"}
                              </span>
                            </td>
                          )}
                        </>
                      )}

                      {(lens === "backtest" || lens === "all") && (
                        <>
                          <td
                            className={`px-1.5 py-2 text-right font-mono ${
                              bt?.calibrationStatus !== "CALIBRATED" ||
                              bt?.skillStatus === "BELOW_BENCHMARK" ||
                              pooledExCovid?.skillStatus === "BELOW_BENCHMARK"
                                ? "text-amber-300"
                                : bt?.qsrVsNoFci !== null && bt?.qsrVsNoFci !== undefined
                                  ? bt.qsrVsNoFci < 1.0
                                    ? "text-emerald-300"
                                    : "text-amber-300"
                                  : "text-slate-400"
                            }`}
                          >
                            {fmtNum(bt?.qsrVsNoFci, 2)}
                          </td>
                          {lens === "backtest" && (
                            <>
                              <td className="px-1.5 py-2 text-right font-mono text-slate-200">
                                {bt?.empCovQ05 !== null && bt?.empCovQ05 !== undefined
                                  ? `${(bt.empCovQ05 * 100).toFixed(0)}%`
                                  : "—"}
                              </td>
                              <td className="px-1.5 py-2 text-right font-mono text-slate-400">
                                {bt?.nEval ?? "—"}
                              </td>
                            </>
                          )}
                        </>
                      )}
                    </tr>

                    {isExpanded && (
                      <InlineDetailRow
                        colSpan={colCount}
                        title={`${row.countryIso} — ${row.name}`}
                        subtitle={`Target: ${hz?.targetPeriod ?? "—"} (${hz?.targetTransform ?? ""}) · FCI Tier: ${row.fci?.fciTier ?? "—"} · Sufficiency: ${hz?.dataSufficiency ?? "—"}`}
                        metrics={[
                          { label: "GaR 5% (QR)", value: fmtNum(hz?.gar5, 2, "%") },
                          { label: "Skew-t ES 5%", value: fmtNum(hz?.es5, 2, "%") },
                          { label: "Median (q50)", value: fmtNum(hz?.q50, 2, "%") },
                          { label: "Upside (q90)", value: fmtNum(hz?.q90, 2, "%") },
                          { label: "P(Growth < 0%)", value: fmtPctProb(hz?.probBelowZero) },
                          {
                            label: "P(Growth Recession)",
                            value: fmtPctProb(hz?.probGrowthRecession),
                          },
                          {
                            label: "FCI 13w / Spot",
                            value: `${fmtSigned(row.fci?.fciEwma13w, 2)}σ / ${fmtSigned(row.fci?.fciSpot1w, 2)}σ`,
                          },
                          {
                            label: "EWS Vulnerability",
                            value: `${fmtNum(row.ews?.ewsScore, 1)} (${row.ews?.regime ?? "—"})`,
                          },
                          {
                            label: "1W / 4W / 13W ΔGaR",
                            value: `${fmtSigned(hz?.chg1wGar5, 2)} / ${fmtSigned(hz?.chg4wGar5, 2)} / ${fmtSigned(hz?.chg13wGar5, 2)} pp`,
                          },
                          {
                            label: "Ex-COVID OOS 5% Cov",
                            value: bt
                              ? `${fmtPctProb(bt.empCovQ05)} [${fmtPctProb(bt.covCiLow)}–${fmtPctProb(bt.covCiHigh)}]`
                              : "—",
                          },
                          {
                            label: "QSR vs No-FCI / AR1",
                            value: bt
                              ? `${fmtNum(bt.qsrVsNoFci, 3)} / ${fmtNum(bt.qsrVsAr1, 3)}`
                              : "—",
                          },
                          {
                            label: "Skew-t Fit (ν)",
                            value: `${hz?.fitStatus ?? "—"} (ν=${fmtNum(hz?.skewtNu, 1)})`,
                          },
                        ]}
                        actions={
                          <>
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                inspectEconomy(row.countryIso);
                              }}
                              className="inline-flex min-h-7 items-center gap-1 rounded-md border border-cyan-500/45 bg-cyan-500/20 px-2 py-1 text-[11px] font-semibold text-cyan-100 hover:bg-cyan-500/30"
                            >
                              <Activity className="h-3 w-3" />
                              Inspect Charts
                            </button>
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                onJumpToEconomy(
                                  row.countryIso,
                                  `${row.countryIso} · Growth-at-Risk`,
                                );
                              }}
                              className="inline-flex min-h-7 items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] font-medium text-slate-200 hover:border-cyan-500/50 hover:text-white"
                            >
                              Explore Economy
                              <ArrowUpRight className="h-3 w-3" />
                            </button>
                            {row.hasForecastStudio && (
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  onOpenForecast(
                                    row.countryIso,
                                    "GDP_REAL",
                                    `${row.countryIso} · GaR → Forecast`,
                                  );
                                }}
                                className="inline-flex min-h-7 items-center gap-1 rounded-md border border-indigo-500/45 bg-indigo-500/15 px-2 py-1 text-[11px] font-medium text-indigo-200 hover:bg-indigo-500/25"
                              >
                                <Sparkles className="h-3 w-3" />
                                Forecast Studio
                              </button>
                            )}
                          </>
                        }
                      />
                    )}
                  </Fragment>
                );
              })}
            </tbody>
          </table>
        </CardBleed>
      </Card>

      {/* 3. Interactive Economy Deep-Dive */}
      <div ref={detailRef} className="space-y-4 scroll-mt-[calc(var(--header-h)+12px)]">
        <Card className="space-y-3">
          <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
            <SingleEconomyPicker
              countries={pickerCountries}
              selectedIso={activeIso}
              onSelect={onSelectIso}
              quickIsos={["USA", "EA20", "CHN", "JPN", "GBR", "DEU", "CAN", "IND"]}
            />
            {activeRow && (
              <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                <span className="rounded border border-slate-700 bg-slate-950 px-2 py-0.5 font-mono text-slate-300">
                  Target: {activeHz?.targetPeriod ?? "—"}
                </span>
                <span
                  className={`rounded border px-2 py-0.5 font-mono font-semibold ${fciRegimeClass(activeRow.fci?.regime)}`}
                >
                  FCI {fmtSigned(activeRow.fci?.fciEwma13w, 2, "σ")} ({activeRow.fci?.regime ?? "—"})
                </span>
                <span
                  className={`rounded border px-2 py-0.5 font-mono font-semibold ${ewsRegimeClass(activeRow.ews?.regime)}`}
                >
                  EWS {fmtNum(activeRow.ews?.ewsScore, 0)} ({activeRow.ews?.regime ?? "—"})
                </span>
              </div>
            )}
          </div>

          {activeRow && activeHz && (
            <CardSection>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
                <div className="min-w-0">
                  <div className="truncate text-[11px] text-slate-400">GaR 5% (QR)</div>
                  <div className={`font-mono text-base font-bold ${garTextColor(activeHz.gar5)}`}>
                    {fmtNum(activeHz.gar5, 2, "%")}
                  </div>
                </div>
                <div className="min-w-0">
                  <div className="truncate text-[11px] text-slate-400">Skew-t Implied ES 5%</div>
                  <div className="font-mono text-base font-bold text-rose-200">
                    {fmtNum(activeHz.es5, 2, "%")}
                  </div>
                </div>
                <div className="min-w-0">
                  <div className="truncate text-[11px] text-slate-400">Median Growth (q50)</div>
                  <div className="font-mono text-base font-bold text-cyan-200">
                    {fmtNum(activeHz.q50, 2, "%")}
                  </div>
                </div>
                <div className="min-w-0">
                  <div className="truncate text-[11px] text-slate-400">P(Growth &lt; 0%)</div>
                  <div className="font-mono text-base font-bold text-amber-200">
                    {fmtPctProb(activeHz.probBelowZero)}
                  </div>
                </div>
                <div className="min-w-0">
                  <div className="truncate text-[11px] text-slate-400">4W ΔGaR 5%</div>
                  <div
                    className={`font-mono text-base font-bold ${deltaTextColor(activeHz.chg4wGar5, true)}`}
                  >
                    {fmtSigned(activeHz.chg4wGar5, 2, " pp")}
                  </div>
                </div>
              </div>
            </CardSection>
          )}
        </Card>

        {/* Density + Waterfall Side-by-Side on Desktop */}
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <Card>
            {densityChartOption ? (
              <ChartShell
                title={`${activeIso} Conditional Growth Density (${horizon}Q Ahead)`}
                subtitle={`Shaded crimson tail ≤ QR GaR 5% (${fmtNum(activeHz?.gar5, 2, "%")}) · Skew-t implied ES 5%: ${fmtNum(activeHz?.es5, 2, "%")} (ν=${fmtNum(activeHz?.skewtNu, 1)})`}
                height={320}
                legendItems={densityLegend}
                option={densityChartOption}
              />
            ) : (
              <div className="flex min-h-[240px] flex-col items-center justify-center gap-2 text-center text-xs text-slate-400">
                <TrendingDown className="h-5 w-5 text-slate-500" />
                <div>
                  Skew-t density unavailable (status: {activeHz?.fitStatus ?? "N/A"}). Raw
                  quantiles: q05={fmtNum(activeHz?.q05, 2, "%")}, q50=
                  {fmtNum(activeHz?.q50, 2, "%")}, q90={fmtNum(activeHz?.q90, 2, "%")}.
                </div>
              </div>
            )}
          </Card>

          <Card className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="min-w-0">
                <h3 className="text-sm font-semibold text-white">
                  {activeIso} ΔGaR 5% Attribution ({waterfallWin.toUpperCase()})
                </h3>
                <p className="text-[11px] text-slate-400">
                  Exact telescoping decomposition: total{" "}
                  <span className={`font-mono font-semibold ${deltaTextColor(waterfallTotal, true)}`}>
                    {fmtSigned(waterfallTotal, 2, " pp")}
                  </span>{" "}
                  (green = tail eased, red = tail tightened)
                </p>
              </div>
              <Segmented
                ariaLabel="Waterfall window"
                options={WATERFALL_OPTIONS}
                value={waterfallWin}
                onChange={(v) => setWaterfallWin(v as WaterfallWindow)}
              />
            </div>

            {detailLoading ? (
              <div className="flex h-[260px] items-center justify-center text-xs text-slate-400">
                Loading {activeIso} attribution detail…
              </div>
            ) : waterfallOption ? (
              <ChartShell
                title=""
                height={270}
                hideLegend
                option={waterfallOption}
              />
            ) : (
              <div className="flex h-[240px] items-center justify-center text-xs text-slate-400">
                No material ΔGaR 5% shift (&ge;0.01 pp) over the {waterfallWin.toUpperCase()} window.
              </div>
            )}
          </Card>
        </div>

        {/* Historical Timeline: GaR Fan / FCI Blocks / EWS */}
        <Card className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="min-w-0">
              <h3 className="text-sm font-semibold text-white">
                {activeIso} Historical Trajectory
              </h3>
              <p className="text-[11px] text-slate-400">
                {timelineMode === "fan"
                  ? "Solid lines show strict expanding-window pseudo-OOS estimates from 2007 onward; dashed lines show pre-2007 in-sample refits."
                  : timelineMode === "fci"
                    ? "Additive 6-block FCI contributions summing identically to 13-week EWMA stress."
                    : "Quarterly 4-pillar structural vulnerability scorecard, showing the 0–100 composite score and pillar z-scores."}
              </p>
            </div>
            <Segmented
              ariaLabel="Historical timeline mode"
              options={TIMELINE_OPTIONS}
              value={timelineMode}
              onChange={(v) => setTimelineMode(v as TimelineMode)}
            />
          </div>

          {detailLoading ? (
            <div className="flex h-[300px] items-center justify-center text-xs text-slate-400">
              Loading {activeIso} historical timeline…
            </div>
          ) : timelineOption ? (
            <ChartShell title="" height={330} option={timelineOption} />
          ) : (
            <div className="flex h-[240px] items-center justify-center text-xs text-slate-400">
              No historical timeline records available for {activeIso}.
            </div>
          )}
        </Card>

        {/* 4-Pillar Structural EWS Scorecard */}
        {activeRow?.ews && (
          <Card className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-white">
                  {activeIso} 4-Pillar Structural EWS Scorecard
                </h3>
                <p className="text-[11px] text-slate-400">
                  Slow-moving macro-financial imbalances as of {activeRow.ews.periodLabel}, with
                  latest observation dates for each pillar.
                </p>
              </div>
              <span
                className={`rounded border px-2 py-0.5 font-mono text-xs font-semibold ${ewsRegimeClass(activeRow.ews.regime)}`}
              >
                Composite {fmtNum(activeRow.ews.ewsScore, 1)} / 100 · {activeRow.ews.regime}
              </span>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
              {[
                {
                  key: "credit_boom",
                  title: "Credit & Leverage (35%)",
                  primary: `${fmtSigned(activeRow.ews.creditGapPp, 1, " pp")} gap`,
                  secondary: `3Y Δ: ${fmtSigned(activeRow.ews.credit3yChgPp, 1, " pp")} · DSR: ${fmtNum(activeRow.ews.privateDsrPct, 1, "%")}`,
                },
                {
                  key: "housing_val",
                  title: "Housing Valuation (25%)",
                  primary: `${fmtSigned(activeRow.ews.realHouse3yPct, 1, "%")} real 3Y`,
                  secondary: "CPI-deflated BIS residential property prices",
                },
                {
                  key: "external_deficit",
                  title: "External Balance (20%)",
                  primary: `${fmtSigned(activeRow.ews.caGdpPct, 1, "%")} CA/GDP`,
                  secondary: "Asymmetric deficit vulnerability hinge",
                },
                {
                  key: "reer_overval",
                  title: "FX Overvaluation (20%)",
                  primary: `${fmtSigned(activeRow.ews.reerMisalignPct, 1, "%")} vs 5Y`,
                  secondary: "BIS real effective exchange rate deviation",
                },
              ].map((p) => {
                const det = activeRow.ews?.pillarsDetail?.pillars?.[p.key];
                const zVal = det?.z;
                const tone =
                  zVal === null || zVal === undefined
                    ? "text-slate-400"
                    : zVal >= 1.5
                      ? "text-rose-300"
                      : zVal >= 0.75
                        ? "text-amber-300"
                        : "text-emerald-300";
                return (
                  <div
                    key={p.key}
                    className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 space-y-1.5"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11px] font-semibold text-slate-300">{p.title}</span>
                      <span className="rounded border border-slate-800 bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                        {det?.asOf ?? "N/A"}
                      </span>
                    </div>
                    <div className="flex items-baseline justify-between gap-2">
                      <span className="font-mono text-sm font-bold text-white">{p.primary}</span>
                      <span className={`font-mono text-xs font-semibold ${tone}`}>
                        {fmtSigned(zVal, 2, "σ")}
                      </span>
                    </div>
                    <div className="text-[11px] text-slate-400">{p.secondary}</div>
                  </div>
                );
              })}
            </div>
          </Card>
        )}
      </div>
    </section>
  );
}
