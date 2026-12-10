import { Fragment, useCallback, useMemo, useState } from "react";
import * as echarts from "echarts";
import { Activity, ChevronDown, ChevronRight, Flame } from "lucide-react";
import type {
  CommodityScoreboardRow,
  GlobalMarketsShard,
  GlobalSeriesStats,
} from "../types";
import {
  buildBaseChartLayout,
  CHART_PALETTE,
  type ChartLegendItem,
  type ChartResponsiveCtx,
  ChartShell,
  SHARED_AXIS_LABEL_STYLE,
  SHARED_AXIS_LINE_STYLE,
  SHARED_SPLIT_LINE_STYLE,
  SHARED_TOOLTIP_STYLE,
  SHARED_Y_AXIS_NAME_STYLE,
} from "./ChartShell";
import { Card, CardBleed } from "./ui/Card";
import { Segmented } from "./ui/Segmented";
import {
  LensSwitcherBar,
  type TableLensOption,
  useResponsiveLens,
} from "./ui/TablePrimitives";

export type GlobalMarketsSubTab = "financial" | "commodities";
type FcHeroMode = "ofr_factors" | "ofr_regions" | "fcig" | "ciss";
type FcRange = "3Y" | "5Y" | "10Y" | "MAX";
type FcGroupFilter = "ALL" | "GLOBAL_US_CONDITIONS" | "CREDIT_VOL" | "ECB_CISS" | "ECB_SOVCISS";
type FcLens = "level" | "deltas" | "all";

type CommHeroTransform = "rebased" | "yoy" | "level";
type CommSectorFilter = "ALL" | "ENERGY" | "INDUSTRIAL_METALS" | "PRECIOUS_METALS" | "AGRI_FERTILIZERS";
type CommLens = "recent" | "yoy_pct" | "all";

const FC_LENSES: readonly TableLensOption<FcLens>[] = [
  { id: "level", label: "Level & Regime", shortLabel: "Regime" },
  { id: "deltas", label: "1W / 1M Changes", shortLabel: "1W / 1M Δ" },
];

const COMM_LENSES: readonly TableLensOption<CommLens>[] = [
  { id: "recent", label: "Price & 1M / YTD", shortLabel: "1M / YTD" },
  { id: "yoy_pct", label: "YoY & 2000+ Pct", shortLabel: "YoY / Pct" },
];

const RANGE_OPTIONS = [
  { value: "3Y", label: "3Y" },
  { value: "5Y", label: "5Y" },
  { value: "10Y", label: "10Y" },
  { value: "MAX", label: "MAX" },
] as const;

const SECTOR_LABELS: Record<string, string> = {
  ENERGY: "Energy",
  INDUSTRIAL_METALS: "Industrial Metals",
  PRECIOUS_METALS: "Precious Metals",
  AGRI_FERTILIZERS: "Agriculture & Fertilizers",
};

const FC_GROUP_LABELS: Record<string, string> = {
  GLOBAL_US_CONDITIONS: "Global & US Conditions",
  CREDIT_VOL: "Credit Spreads & Volatility",
  ECB_CISS: "ECB Systemic Stress (CISS)",
  ECB_SOVCISS: "Eurozone Sovereign Stress (SovCISS)",
};

const WB_FEATURED_KEYS = [
  "WB_IDX_TOTAL",
  "WB_IDX_ENERGY",
  "WB_IDX_METALS",
  "WB_IDX_FOOD",
  "WB_IDX_PRECIOUS",
  "WB_IDX_FERTILIZERS",
];

function fmtVal(v: number | null | undefined, units = "", digits = 2): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  if (units === "bps") return `${Math.round(v)}`;
  if (Math.abs(v) >= 1000) return v.toLocaleString("en-US", { maximumFractionDigits: 0 });
  if (Math.abs(v) >= 100) return v.toFixed(1);
  return v.toFixed(digits);
}

function fmtSigned(v: number | null | undefined, digits = 2, suffix = ""): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return `${v >= 0 ? "+" : ""}${v.toFixed(digits)}${suffix}`;
}

function regimePillClass(regime: string | null | undefined): string {
  switch (regime) {
    case "Calm":
    case "Loose":
      return "border-emerald-500/45 bg-emerald-500/15 text-emerald-200";
    case "Elevated":
    case "Tight":
      return "border-amber-500/45 bg-amber-500/15 text-amber-200";
    case "Stressed":
    case "Restrictive":
      return "border-rose-500/50 bg-rose-500/18 text-rose-200";
    default:
      return "border-slate-600/70 bg-slate-800/80 text-slate-200";
  }
}

function deltaToneClass(v: number | null | undefined, higherIsBad = false): string {
  if (v === null || v === undefined || !Number.isFinite(v) || Math.abs(v) < 1e-6) {
    return "text-slate-400";
  }
  const good = higherIsBad ? v < 0 : v > 0;
  return good ? "text-emerald-300" : "text-rose-300";
}

function sliceStartIdx(dates: string[], range: FcRange): number {
  if (range === "MAX" || dates.length === 0) return 0;
  const years = range === "3Y" ? 3 : range === "5Y" ? 5 : 10;
  const last = new Date(dates[dates.length - 1]);
  const cutoff = new Date(last.getFullYear() - years, last.getMonth(), last.getDate())
    .toISOString()
    .slice(0, 10);
  const idx = dates.findIndex((d) => d >= cutoff);
  return idx > 0 ? idx : 0;
}

function SeriesInlineMiniChart({
  row,
  history,
}: {
  row: GlobalSeriesStats;
  history: { dates: string[]; values: (number | null)[] } | undefined;
}) {
  const buildOption = useCallback(
    (ctx: ChartResponsiveCtx): echarts.EChartsOption => {
      const dates = history?.dates ?? [];
      const values = history?.values ?? [];
      const isBounded = row.scaleKind === "bounded_01";
      const isZero = row.scaleKind === "zero_centered" || row.scaleKind === "gdp_pp";

      return {
        ...buildBaseChartLayout({
          left: ctx.isNarrow ? 4 : 8,
          right: ctx.isNarrow ? 8 : 12,
          top: 14,
          bottom: 24,
        }),
        tooltip: { ...SHARED_TOOLTIP_STYLE, trigger: "axis" },
        xAxis: {
          type: "category",
          data: dates,
          axisLabel: { ...SHARED_AXIS_LABEL_STYLE, fontSize: 10 },
          axisLine: SHARED_AXIS_LINE_STYLE,
        },
        yAxis: {
          type: "value",
          min: isBounded ? 0 : undefined,
          max: isBounded ? 1 : undefined,
          scale: !isBounded,
          name: row.units,
          nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
          axisLabel: { ...SHARED_AXIS_LABEL_STYLE, fontSize: 10 },
          splitLine: SHARED_SPLIT_LINE_STYLE,
        },
        series: [
          {
            name: row.shortName,
            type: "line",
            data: values,
            showSymbol: false,
            connectNulls: true,
            lineStyle: { width: 2.0, color: CHART_PALETTE[0] },
            itemStyle: { color: CHART_PALETTE[0] },
            markLine: isZero
              ? {
                  silent: true,
                  symbol: "none",
                  lineStyle: { color: "#94a3b8", type: "dashed", width: 1 },
                  data: [{ yAxis: 0 }],
                  label: { show: false },
                }
              : undefined,
          },
        ],
      };
    },
    [row, history],
  );

  if (!history || history.dates.length === 0) {
    return <div className="text-[11px] text-slate-400">No historical observations available.</div>;
  }

  return (
    <div className="space-y-1.5">
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-300">
        <span>
          <span className="font-semibold text-white">{row.name}</span> · Latest{" "}
          <span className="font-mono text-cyan-200">
            {fmtVal(row.latestValue, row.units)} {row.units}
          </span>{" "}
          ({row.latestDate})
        </span>
        {row.historyCapped && (
          <span className="font-mono text-slate-400">
            FRED 3Y window: {fmtVal(row.range3yMin, row.units)}–{fmtVal(row.range3yMax, row.units)}{" "}
            {row.units}
          </span>
        )}
      </div>
      <ChartShell
        title={row.name}
        height={195}
        fixedHeight
        hideLegend
        option={buildOption}
      />
    </div>
  );
}

interface GlobalMarketsStudioProps {
  shard: GlobalMarketsShard | null;
  activeSubTab: GlobalMarketsSubTab;
  onSubTabChange: (tab: GlobalMarketsSubTab) => void;
}

export function GlobalMarketsStudio({
  shard,
  activeSubTab,
  onSubTabChange,
}: GlobalMarketsStudioProps) {
  // Financial Conditions state
  const [fcHeroMode, setFcHeroMode] = useState<FcHeroMode>("ofr_factors");
  const [fcRange, setFcRange] = useState<FcRange>("5Y");
  const [fcGroup, setFcGroup] = useState<FcGroupFilter>("ALL");
  const [fcLens, setFcLens] = useResponsiveLens<FcLens>("level", "all", 1024);
  const [expandedFcKey, setExpandedFcKey] = useState<string | null>(null);

  // Commodities state
  const [commTransform, setCommTransform] = useState<CommHeroTransform>("rebased");
  const [commRange, setCommRange] = useState<FcRange>("5Y");
  const [commSector, setCommSector] = useState<CommSectorFilter>("ALL");
  const [commLens, setCommLens] = useResponsiveLens<CommLens>("recent", "all", 1024);
  const [focusedCommKey, setFocusedCommKey] = useState<string | null>(null);

  const fc = shard?.financialConditions;
  const comm = shard?.commodities;

  const filteredFcRows = useMemo(() => {
    const rows = fc?.matrixRows ?? [];
    if (fcGroup === "ALL") return rows;
    return rows.filter((r) => r.matrixGroup === fcGroup);
  }, [fc, fcGroup]);

  const filteredCommRows = useMemo(() => {
    const rows = comm?.scoreboard ?? [];
    if (commSector === "ALL") return rows;
    return rows.filter((r) => r.sector === commSector);
  }, [comm, commSector]);

  const focusedCommodity: CommodityScoreboardRow | null = useMemo(() => {
    if (!focusedCommKey || !comm) return null;
    return comm.scoreboard.find((r) => r.seriesKey === focusedCommKey) ?? null;
  }, [focusedCommKey, comm]);

  // Financial Conditions hero legend
  const fcLegend = useMemo<ChartLegendItem[]>(() => {
    if (!fc) return [];
    if (fcHeroMode === "ofr_factors") {
      return [
        { name: "OFR FSI", color: "#ffffff", kind: "line" },
        ...Object.keys(fc.ofrChart.factors).map((k, i) => ({
          name: k,
          color: CHART_PALETTE[i % CHART_PALETTE.length],
          kind: "bar" as const,
        })),
      ];
    }
    if (fcHeroMode === "ofr_regions") {
      return [
        { name: "OFR FSI", color: "#ffffff", kind: "line" },
        ...Object.keys(fc.ofrChart.regions).map((k, i) => ({
          name: k,
          color: CHART_PALETTE[i % CHART_PALETTE.length],
          kind: "bar" as const,
        })),
      ];
    }
    if (fcHeroMode === "fcig") {
      return [
        { name: "FCI-G (3Y Baseline)", shortLabel: "3Y Baseline", color: "#ffffff", kind: "line" },
        ...Object.keys(fc.fcigChart.channels).map((k, i) => ({
          name: k,
          color: CHART_PALETTE[i % CHART_PALETTE.length],
          kind: "bar" as const,
        })),
      ];
    }
    return Object.keys(fc.cissChart.series).map((k, i) => ({
      name: k,
      color: CHART_PALETTE[i % CHART_PALETTE.length],
      kind: "line" as const,
    }));
  }, [fc, fcHeroMode]);

  const buildFcHeroOption = useCallback(
    (ctx: ChartResponsiveCtx): echarts.EChartsOption => {
      if (!fc) return {};

      if (fcHeroMode === "ofr_factors" || fcHeroMode === "ofr_regions") {
        const oc = fc.ofrChart;
        const sIdx = sliceStartIdx(oc.dates, fcRange);
        const dates = oc.dates.slice(sIdx);
        const bucket = fcHeroMode === "ofr_factors" ? oc.factors : oc.regions;
        const barSeries: echarts.SeriesOption[] = Object.entries(bucket).map(([k, arr], idx) => ({
          name: k,
          type: "bar",
          stack: "ofr",
          data: arr.slice(sIdx),
          itemStyle: { color: CHART_PALETTE[idx % CHART_PALETTE.length], opacity: 0.78 },
          large: true,
        }));
        return {
          ...buildBaseChartLayout({
            left: ctx.isNarrow ? 4 : 10,
            right: ctx.isNarrow ? 8 : 14,
            top: ctx.isNarrow ? 12 : 22,
            bottom: ctx.isNarrow ? 42 : 48,
          }),
          tooltip: { ...SHARED_TOOLTIP_STYLE, trigger: "axis" },
          xAxis: {
            type: "category",
            data: dates,
            axisLabel: SHARED_AXIS_LABEL_STYLE,
            axisLine: SHARED_AXIS_LINE_STYLE,
          },
          yAxis: {
            type: "value",
            name: "FSI (0=avg)",
            nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
            axisLabel: SHARED_AXIS_LABEL_STYLE,
            splitLine: SHARED_SPLIT_LINE_STYLE,
          },
          dataZoom: [
            {
              type: "slider",
              height: 18,
              bottom: 6,
              left: ctx.isNarrow ? 16 : 32,
              right: ctx.isNarrow ? 16 : 32,
              showDetail: !ctx.isNarrow,
              borderColor: "#475569",
              backgroundColor: "#0f172a",
              fillerColor: "rgba(34, 211, 238, 0.16)",
              textStyle: { color: "#cbd5e1", fontSize: 10 },
            },
          ],
          series: [
            ...barSeries,
            {
              name: "OFR FSI",
              type: "line",
              data: oc.headline.slice(sIdx),
              showSymbol: false,
              z: 10,
              lineStyle: { width: 2.2, color: "#ffffff" },
              itemStyle: { color: "#ffffff" },
              markLine: {
                silent: true,
                symbol: "none",
                lineStyle: { color: "#94a3b8", type: "dashed", width: 1.1 },
                data: [{ yAxis: 0 }],
                label: { show: false },
              },
            },
          ],
        };
      }

      if (fcHeroMode === "fcig") {
        const fg = fc.fcigChart;
        const sIdx = sliceStartIdx(fg.dates, fcRange);
        const dates = fg.dates.slice(sIdx).map((d) => d.slice(0, 7));
        const barSeries: echarts.SeriesOption[] = Object.entries(fg.channels).map(
          ([k, arr], idx) => ({
            name: k,
            type: "bar",
            stack: "fcig",
            data: arr.slice(sIdx),
            itemStyle: { color: CHART_PALETTE[idx % CHART_PALETTE.length], opacity: 0.82 },
          }),
        );
        return {
          ...buildBaseChartLayout({
            left: ctx.isNarrow ? 4 : 10,
            right: ctx.isNarrow ? 8 : 14,
            top: ctx.isNarrow ? 12 : 22,
            bottom: ctx.isNarrow ? 42 : 48,
          }),
          tooltip: { ...SHARED_TOOLTIP_STYLE, trigger: "axis" },
          xAxis: {
            type: "category",
            data: dates,
            axisLabel: SHARED_AXIS_LABEL_STYLE,
            axisLine: SHARED_AXIS_LINE_STYLE,
          },
          yAxis: {
            type: "value",
            name: "pp GDP (+ = drag)",
            nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
            axisLabel: SHARED_AXIS_LABEL_STYLE,
            splitLine: SHARED_SPLIT_LINE_STYLE,
          },
          dataZoom: [
            {
              type: "slider",
              height: 18,
              bottom: 6,
              left: ctx.isNarrow ? 16 : 32,
              right: ctx.isNarrow ? 16 : 32,
              showDetail: !ctx.isNarrow,
              borderColor: "#475569",
              backgroundColor: "#0f172a",
              fillerColor: "rgba(34, 211, 238, 0.16)",
              textStyle: { color: "#cbd5e1", fontSize: 10 },
            },
          ],
          series: [
            ...barSeries,
            {
              name: "FCI-G (3Y Baseline)",
              type: "line",
              data: fg.headline3y.slice(sIdx),
              showSymbol: false,
              z: 10,
              lineStyle: { width: 2.3, color: "#ffffff" },
              itemStyle: { color: "#ffffff" },
              markLine: {
                silent: true,
                symbol: "none",
                lineStyle: { color: "#94a3b8", type: "dashed", width: 1.1 },
                data: [{ yAxis: 0 }],
                label: { show: false },
              },
            },
          ],
        };
      }

      // Cross-Country Daily CISS (fixed [0, 1] axis)
      const cc = fc.cissChart;
      const sIdx = sliceStartIdx(cc.dates, fcRange);
      const dates = cc.dates.slice(sIdx);
      const lines: echarts.SeriesOption[] = Object.entries(cc.series).map(([k, arr], idx) => ({
        name: k,
        type: "line",
        data: arr.slice(sIdx),
        showSymbol: false,
        connectNulls: true,
        lineStyle: { width: k === "EA20" || k === "USA" ? 2.3 : 1.6, color: CHART_PALETTE[idx % CHART_PALETTE.length] },
        itemStyle: { color: CHART_PALETTE[idx % CHART_PALETTE.length] },
      }));

      return {
        ...buildBaseChartLayout({
          left: ctx.isNarrow ? 4 : 10,
          right: ctx.isNarrow ? 8 : 14,
          top: ctx.isNarrow ? 12 : 22,
          bottom: ctx.isNarrow ? 42 : 48,
        }),
        tooltip: { ...SHARED_TOOLTIP_STYLE, trigger: "axis" },
        xAxis: {
          type: "category",
          data: dates,
          axisLabel: SHARED_AXIS_LABEL_STYLE,
          axisLine: SHARED_AXIS_LINE_STYLE,
        },
        yAxis: {
          type: "value",
          min: 0,
          max: 1,
          name: "CISS [0–1]",
          nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
          axisLabel: SHARED_AXIS_LABEL_STYLE,
          splitLine: SHARED_SPLIT_LINE_STYLE,
        },
        dataZoom: [
          {
            type: "slider",
            height: 18,
            bottom: 6,
            left: ctx.isNarrow ? 16 : 32,
            right: ctx.isNarrow ? 16 : 32,
            showDetail: !ctx.isNarrow,
            borderColor: "#475569",
            backgroundColor: "#0f172a",
            fillerColor: "rgba(34, 211, 238, 0.16)",
            textStyle: { color: "#cbd5e1", fontSize: 10 },
          },
        ],
        series: lines,
      };
    },
    [fc, fcHeroMode, fcRange],
  );

  // Commodities hero legend & option
  const commLegend = useMemo<ChartLegendItem[]>(() => {
    if (!comm) return [];
    if (focusedCommodity) {
      return [
        {
          name: `${focusedCommodity.shortName} (${focusedCommodity.units})`,
          color: CHART_PALETTE[0],
          kind: "line",
        },
      ];
    }
    const metaByKey = new Map(comm.wbIndices.meta.map((m) => [m.seriesKey, m]));
    return WB_FEATURED_KEYS.filter((k) => metaByKey.has(k)).map((k, idx) => ({
      name: metaByKey.get(k)!.shortName,
      color: CHART_PALETTE[idx % CHART_PALETTE.length],
      kind: "line" as const,
    }));
  }, [comm, focusedCommodity]);

  const buildCommHeroOption = useCallback(
    (ctx: ChartResponsiveCtx): echarts.EChartsOption => {
      if (!comm) return {};

      if (focusedCommodity) {
        const sIdx = sliceStartIdx(focusedCommodity.dates, commRange);
        const dates = focusedCommodity.dates.slice(sIdx);
        const vals = focusedCommodity.values.slice(sIdx);
        return {
          ...buildBaseChartLayout({
            left: ctx.isNarrow ? 4 : 10,
            right: ctx.isNarrow ? 8 : 14,
            top: ctx.isNarrow ? 12 : 22,
            bottom: ctx.isNarrow ? 42 : 48,
          }),
          tooltip: { ...SHARED_TOOLTIP_STYLE, trigger: "axis" },
          xAxis: {
            type: "category",
            data: dates,
            axisLabel: SHARED_AXIS_LABEL_STYLE,
            axisLine: SHARED_AXIS_LINE_STYLE,
          },
          yAxis: {
            type: "value",
            scale: true,
            name: focusedCommodity.units,
            nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
            axisLabel: SHARED_AXIS_LABEL_STYLE,
            splitLine: SHARED_SPLIT_LINE_STYLE,
          },
          dataZoom: [
            {
              type: "slider",
              height: 18,
              bottom: 6,
              left: ctx.isNarrow ? 16 : 32,
              right: ctx.isNarrow ? 16 : 32,
              showDetail: !ctx.isNarrow,
              borderColor: "#475569",
              backgroundColor: "#0f172a",
              fillerColor: "rgba(34, 211, 238, 0.16)",
              textStyle: { color: "#cbd5e1", fontSize: 10 },
            },
          ],
          series: [
            {
              name: `${focusedCommodity.shortName} (${focusedCommodity.units})`,
              type: "line",
              data: vals,
              showSymbol: false,
              connectNulls: true,
              lineStyle: { width: 2.3, color: CHART_PALETTE[0] },
              itemStyle: { color: CHART_PALETTE[0] },
              areaStyle: {
                color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
                  { offset: 0, color: "rgba(34, 211, 238, 0.22)" },
                  { offset: 1, color: "rgba(34, 211, 238, 0.0)" },
                ]),
              },
            },
          ],
        };
      }

      // World Bank Pink Sheet Composite Indices
      const wb = comm.wbIndices;
      const metaByKey = new Map(wb.meta.map((m) => [m.seriesKey, m]));
      const sIdx = sliceStartIdx(wb.dates, commRange);
      const dates = wb.dates.slice(sIdx).map((d) => d.slice(0, 7));

      const series: echarts.SeriesOption[] = WB_FEATURED_KEYS.filter((k) => metaByKey.has(k)).map(
        (k, idx) => {
          const rawArr = (commTransform === "yoy" ? wb.yoy[k] : wb.level[k]) ?? [];
          const sliced = rawArr.slice(sIdx);
          let plotted = sliced;
          if (commTransform === "rebased") {
            const firstValid = sliced.find((v) => v !== null && v !== undefined && v > 0);
            plotted =
              firstValid && firstValid > 0
                ? sliced.map((v) =>
                    v !== null && v !== undefined ? Number(((v / firstValid) * 100).toFixed(1)) : null,
                  )
                : sliced;
          }
          return {
            name: metaByKey.get(k)!.shortName,
            type: "line",
            data: plotted,
            showSymbol: false,
            connectNulls: true,
            lineStyle: { width: k === "WB_IDX_TOTAL" ? 2.4 : 1.9, color: CHART_PALETTE[idx % CHART_PALETTE.length] },
            itemStyle: { color: CHART_PALETTE[idx % CHART_PALETTE.length] },
            markLine:
              idx === 0 && commTransform !== "level"
                ? {
                    silent: true,
                    symbol: "none",
                    lineStyle: { color: "#94a3b8", type: "dashed", width: 1 },
                    data: [{ yAxis: commTransform === "yoy" ? 0 : 100 }],
                    label: { show: false },
                  }
                : undefined,
          };
        },
      );

      return {
        ...buildBaseChartLayout({
          left: ctx.isNarrow ? 4 : 10,
          right: ctx.isNarrow ? 8 : 14,
          top: ctx.isNarrow ? 12 : 22,
          bottom: ctx.isNarrow ? 42 : 48,
        }),
        tooltip: { ...SHARED_TOOLTIP_STYLE, trigger: "axis" },
        xAxis: {
          type: "category",
          data: dates,
          axisLabel: SHARED_AXIS_LABEL_STYLE,
          axisLine: SHARED_AXIS_LINE_STYLE,
        },
        yAxis: {
          type: "value",
          scale: true,
          name:
            commTransform === "yoy"
              ? "% YoY"
              : commTransform === "rebased"
                ? "Start=100"
                : "2010=100",
          nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
          axisLabel: SHARED_AXIS_LABEL_STYLE,
          splitLine: SHARED_SPLIT_LINE_STYLE,
        },
        dataZoom: [
          {
            type: "slider",
            height: 18,
            bottom: 6,
            left: ctx.isNarrow ? 16 : 32,
            right: ctx.isNarrow ? 16 : 32,
            showDetail: !ctx.isNarrow,
            borderColor: "#475569",
            backgroundColor: "#0f172a",
            fillerColor: "rgba(34, 211, 238, 0.16)",
            textStyle: { color: "#cbd5e1", fontSize: 10 },
          },
        ],
        series,
      };
    },
    [comm, focusedCommodity, commTransform, commRange],
  );

  if (!shard || !fc || !comm) {
    return (
      <Card className="text-xs text-slate-300">
        Loading Global Markets shard (Financial Conditions &amp; Commodities)...
      </Card>
    );
  }

  const failedSources = shard.sourceStatuses.filter((s) => s.status !== "OK");
  const fcColSpan = fcLens === "all" ? 5 : 3;

  return (
    <section className="space-y-4">
      {/* Studio Sub-Tab Bar */}
      <Card className="space-y-2.5">
        <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-2">
            <Segmented
              options={[
                { value: "financial", label: "Financial Conditions", shortLabel: "Conditions" },
                { value: "commodities", label: "Commodities", shortLabel: "Commodities" },
              ]}
              value={activeSubTab}
              onChange={onSubTabChange}
              ariaLabel="Global Markets section"
            />
            {activeSubTab === "financial" && fc.headlineRegime && (
              <span
                className={`rounded-md border px-2 py-0.5 font-mono text-[11px] font-semibold ${regimePillClass(fc.headlineRegime)}`}
              >
                {fc.headlineRegime}
              </span>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-400">
            <span>Percentiles vs. 2000–present</span>
            {failedSources.length > 0 && (
              <span className="rounded border border-amber-500/40 bg-amber-500/15 px-1.5 py-0.5 font-mono text-amber-200">
                {failedSources.length} feed stale
              </span>
            )}
          </div>
        </div>
      </Card>

      {/* ==================================================================== */}
      {/* TAB 1: FINANCIAL CONDITIONS & STRESS                                 */}
      {/* ==================================================================== */}
      {activeSubTab === "financial" && (
        <>
          {/* Headline KPI Strip */}
          <Card>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
              {/* OFR FSI */}
              <div className="min-w-0">
                <div className="truncate text-[11px] text-slate-400">OFR Global FSI (D)</div>
                <div className="mt-0.5 flex items-baseline gap-1.5">
                  <span className="font-mono text-base font-bold text-white">
                    {fmtSigned(fc.kpis.ofrFsi?.latestValue, 2)}
                  </span>
                  {fc.kpis.ofrFsi?.regimeLabel && (
                    <span
                      className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${regimePillClass(fc.kpis.ofrFsi.regimeLabel)}`}
                    >
                      {fc.kpis.ofrFsi.regimeLabel}
                    </span>
                  )}
                </div>
                <div className="font-mono text-[11px] text-slate-400">
                  {fc.kpis.ofrFsi?.latestDate ?? "—"} · P{fc.kpis.ofrFsi?.percentile2000 ?? "—"}
                </div>
              </div>

              {/* ECB EA20 CISS */}
              <div className="min-w-0">
                <div className="truncate text-[11px] text-slate-400">ECB EA20 CISS (D)</div>
                <div className="mt-0.5 flex items-baseline gap-1.5">
                  <span className="font-mono text-base font-bold text-white">
                    {fmtVal(fc.kpis.ea20Ciss?.latestValue, "0–1", 3)}
                  </span>
                  {fc.kpis.ea20Ciss?.regimeLabel && (
                    <span
                      className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${regimePillClass(fc.kpis.ea20Ciss.regimeLabel)}`}
                    >
                      {fc.kpis.ea20Ciss.regimeLabel}
                    </span>
                  )}
                </div>
                <div className="font-mono text-[11px] text-slate-400">
                  {fc.kpis.ea20Ciss?.latestDate ?? "—"} · [0–1]
                </div>
              </div>

              {/* US NFCI */}
              <div className="min-w-0">
                <div className="truncate text-[11px] text-slate-400">Chicago Fed NFCI (W)</div>
                <div className="mt-0.5 flex items-baseline gap-1.5">
                  <span className="font-mono text-base font-bold text-white">
                    {fmtSigned(fc.kpis.usNfci?.latestValue, 2)}
                  </span>
                  {fc.kpis.usNfci?.regimeLabel && (
                    <span
                      className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${regimePillClass(fc.kpis.usNfci.regimeLabel)}`}
                    >
                      {fc.kpis.usNfci.regimeLabel}
                    </span>
                  )}
                </div>
                <div className="font-mono text-[11px] text-slate-400">
                  {fc.kpis.usNfci?.latestDate ?? "—"} · P{fc.kpis.usNfci?.percentile2000 ?? "—"}
                </div>
              </div>

              {/* Fed FCI-G Growth Impulse */}
              <div className="min-w-0">
                <div className="truncate text-[11px] text-slate-400">
                  Fed FCI-G 3Y Impulse (M)
                </div>
                <div className="mt-0.5 flex items-baseline gap-1.5">
                  <span className="font-mono text-base font-bold text-white">
                    {fmtSigned(fc.kpis.fedFciG3y?.latestValue, 2, "pp")}
                  </span>
                </div>
                <div className="font-mono text-[11px] text-slate-400">
                  1Y: {fmtSigned(fc.kpis.fedFciG1y?.latestValue, 2, "pp")} ·{" "}
                  {fc.kpis.fedFciG3y?.latestPeriod ?? "—"}
                </div>
              </div>

              {/* Moody's Baa-10Y */}
              <div className="min-w-0">
                <div className="truncate text-[11px] text-slate-400">US Baa–10Y Spread (D)</div>
                <div className="mt-0.5 flex items-baseline gap-1.5">
                  <span className="font-mono text-base font-bold text-white">
                    {fmtVal(fc.kpis.baa10y?.latestValue, "bps")} bp
                  </span>
                  {fc.kpis.baa10y?.regimeLabel && (
                    <span
                      className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${regimePillClass(fc.kpis.baa10y.regimeLabel)}`}
                    >
                      {fc.kpis.baa10y.regimeLabel}
                    </span>
                  )}
                </div>
                <div className="font-mono text-[11px] text-slate-400">
                  35Y hist · P{fc.kpis.baa10y?.percentile2000 ?? "—"}
                </div>
              </div>
            </div>
          </Card>

          {/* Hero Financial Conditions Chart */}
          <Card className="space-y-3">
            <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
              <Segmented
                options={[
                  { value: "ofr_factors", label: "OFR Channels", shortLabel: "OFR Risk" },
                  { value: "ofr_regions", label: "OFR Regions", shortLabel: "Regions" },
                  { value: "fcig", label: "Fed FCI-G", shortLabel: "FCI-G" },
                  { value: "ciss", label: "ECB CISS", shortLabel: "CISS" },
                ]}
                value={fcHeroMode}
                onChange={setFcHeroMode}
                ariaLabel="Financial conditions chart mode"
              />
              <Segmented
                options={RANGE_OPTIONS}
                value={fcRange}
                onChange={setFcRange}
                accent="slate"
                ariaLabel="Chart date range"
              />
            </div>

            <ChartShell
              title={
                fcHeroMode === "ofr_factors"
                  ? "OFR Financial Stress Index — 5 Additive Risk Channels"
                  : fcHeroMode === "ofr_regions"
                    ? "OFR Financial Stress Index — 3 Regional Contributions"
                    : fcHeroMode === "fcig"
                      ? "Federal Reserve FCI-G — 1Y US GDP Growth Impulse (3Y Lookback)"
                      : "ECB Composite Indicator of Systemic Stress (CISS) — Cross-Economy"
              }
              subtitle={
                fcHeroMode === "fcig"
                  ? "Positive values = tighter financial conditions (drag on 1Y US GDP growth in percentage points)"
                  : fcHeroMode === "ciss"
                    ? "Bounded [0, 1] systemic stress scale across 8 major economies (daily trailing 3Y, weekly prior)"
                    : "Stacked contributions sum directly to the white OFR FSI headline (0 = historical average; > 0 = stress)"
              }
              height={340}
              legendItems={fcLegend}
              option={buildFcHeroOption}
            />
          </Card>

          {/* Stress & Conditions Matrix */}
          <Card className="space-y-2.5">
            <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
              <h3 className="flex items-center gap-1.5 text-sm font-semibold text-white">
                <Activity className="h-4 w-4 shrink-0 text-cyan-400" />
                <span>Financial Stress &amp; Conditions Matrix</span>
              </h3>
              <div className="flex flex-wrap items-center gap-1">
                {(
                  [
                    { id: "ALL", label: "All" },
                    { id: "GLOBAL_US_CONDITIONS", label: "Global & US" },
                    { id: "CREDIT_VOL", label: "Credit & Vol" },
                    { id: "ECB_CISS", label: "ECB CISS" },
                    { id: "ECB_SOVCISS", label: "SovCISS" },
                  ] as const
                ).map((g) => (
                  <button
                    key={g.id}
                    type="button"
                    onClick={() => setFcGroup(g.id)}
                    className={`min-h-7 rounded-md px-2 py-0.5 text-[11px] font-medium transition ${
                      fcGroup === g.id
                        ? "bg-cyan-500/20 text-cyan-100 ring-1 ring-cyan-500/40"
                        : "bg-slate-950 text-slate-300 hover:bg-slate-800"
                    }`}
                  >
                    {g.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
              <LensSwitcherBar
                lenses={FC_LENSES}
                activeLens={fcLens}
                onChange={setFcLens}
                allLens={{ id: "all", label: "All (4)", minScreen: "lg" }}
                label="View:"
              />
              <span className="text-[11px] text-slate-400">
                Tap any row for history · ICE BofA OAS capped at 3Y on FRED (no long-run regime badge)
              </span>
            </div>

            <CardBleed className="border-t border-slate-800">
              <table className="w-full table-fixed border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-700 bg-slate-900 text-[11px] text-slate-300">
                    <th className="w-[44%] px-2.5 py-2 font-semibold text-slate-100 sm:w-[38%] lg:w-[34%]">
                      Indicator
                    </th>
                    {(fcLens === "level" || fcLens === "all") && (
                      <>
                        <th className="px-2 py-2 text-right font-medium">Latest</th>
                        <th className="px-2 py-2 text-right font-medium">2000+ Regime / Range</th>
                      </>
                    )}
                    {(fcLens === "deltas" || fcLens === "all") && (
                      <>
                        <th className="px-2 py-2 text-right font-medium">1W Δ</th>
                        <th className="px-2 py-2 text-right font-medium">1M Δ</th>
                      </>
                    )}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80">
                  {filteredFcRows.map((row, idx) => {
                    const prevGroup = idx > 0 ? filteredFcRows[idx - 1].matrixGroup : null;
                    const showGroupHeader = fcGroup === "ALL" && row.matrixGroup !== prevGroup;
                    const isExpanded = expandedFcKey === row.seriesKey;
                    const isHigherBad =
                      row.polarity === "higher_is_stress" || row.polarity === "higher_is_tighter";
                    const deltaDigits = row.units === "bps" ? 0 : row.scaleKind === "bounded_01" ? 3 : 2;

                    return (
                      <Fragment key={row.seriesKey}>
                        {showGroupHeader && row.matrixGroup && (
                          <tr className="bg-slate-950/80">
                            <td
                              colSpan={fcColSpan}
                              className="px-2.5 py-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-cyan-300/90"
                            >
                              {FC_GROUP_LABELS[row.matrixGroup] ?? row.matrixGroup}
                            </td>
                          </tr>
                        )}
                        <tr
                          onClick={() => setExpandedFcKey(isExpanded ? null : row.seriesKey)}
                          className="cursor-pointer transition hover:bg-slate-800/60"
                        >
                          <td className="px-2.5 py-2">
                            <div className="flex min-w-0 items-center gap-1.5">
                              {isExpanded ? (
                                <ChevronDown className="h-3.5 w-3.5 shrink-0 text-cyan-400" />
                              ) : (
                                <ChevronRight className="h-3.5 w-3.5 shrink-0 text-slate-500" />
                              )}
                              <div className="min-w-0">
                                <div className="truncate font-medium text-slate-100">
                                  <span className="sm:hidden">{row.shortName}</span>
                                  <span className="hidden sm:inline">{row.name}</span>
                                </div>
                                <div className="truncate font-mono text-[10px] text-slate-400">
                                  {row.frequency} · {row.latestPeriod} · {row.units}
                                  {row.aboveAvg !== null && (
                                    <span className="ml-1 text-slate-500">
                                      ({row.aboveAvg ? ">0" : "≤0"})
                                    </span>
                                  )}
                                </div>
                              </div>
                            </div>
                          </td>
                          {(fcLens === "level" || fcLens === "all") && (
                            <>
                              <td className="px-2 py-2 text-right font-mono font-semibold tabular-nums text-white">
                                {fmtVal(
                                  row.latestValue,
                                  row.units,
                                  row.scaleKind === "bounded_01" ? 3 : 2,
                                )}
                              </td>
                              <td className="px-2 py-2 text-right">
                                {row.historyCapped ? (
                                  <div className="inline-flex flex-col items-end gap-0.5">
                                    <span className="font-mono text-[10px] text-slate-300">
                                      3Y rng {row.range3yPct !== null ? `${Math.round(row.range3yPct)}%` : "—"}
                                    </span>
                                    <div className="h-1.5 w-14 overflow-hidden rounded-full bg-slate-800">
                                      <div
                                        className="h-full rounded-full bg-cyan-400/80"
                                        style={{ width: `${Math.min(100, Math.max(4, row.range3yPct ?? 0))}%` }}
                                      />
                                    </div>
                                  </div>
                                ) : (
                                  <div className="inline-flex flex-wrap items-center justify-end gap-1">
                                    {row.regimeLabel && (
                                      <span
                                        className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${regimePillClass(row.regimeLabel)}`}
                                      >
                                        {row.regimeLabel}
                                      </span>
                                    )}
                                    {row.percentile2000 !== null && (
                                      <span className="font-mono text-[10px] text-slate-400">
                                        P{Math.round(row.percentile2000)}
                                      </span>
                                    )}
                                  </div>
                                )}
                              </td>
                            </>
                          )}
                          {(fcLens === "deltas" || fcLens === "all") && (
                            <>
                              <td
                                className={`px-2 py-2 text-right font-mono tabular-nums ${deltaToneClass(row.chg1w, isHigherBad)}`}
                              >
                                {fmtSigned(row.chg1w, deltaDigits)}
                              </td>
                              <td
                                className={`px-2 py-2 text-right font-mono tabular-nums ${deltaToneClass(row.chg1m, isHigherBad)}`}
                              >
                                {fmtSigned(row.chg1m, deltaDigits)}
                              </td>
                            </>
                          )}
                        </tr>
                        {isExpanded && (
                          <tr className="bg-slate-950/80">
                            <td colSpan={fcColSpan} className="p-3">
                              <SeriesInlineMiniChart
                                row={row}
                                history={fc.focusHistories[row.seriesKey]}
                              />
                            </td>
                          </tr>
                        )}
                      </Fragment>
                    );
                  })}
                </tbody>
              </table>
            </CardBleed>
          </Card>
        </>
      )}

      {/* ==================================================================== */}
      {/* TAB 2: COMMODITY PRICES                                              */}
      {/* ==================================================================== */}
      {activeSubTab === "commodities" && (
        <>
          {/* Headline Commodity KPI Strip */}
          <Card>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
              {[
                { label: "WB All Index", st: comm.kpis.wbTotal, isIdx: true },
                { label: "WB Energy", st: comm.kpis.wbEnergy, isIdx: true },
                { label: "WB Metals", st: comm.kpis.wbMetals, isIdx: true },
                { label: "WB Food", st: comm.kpis.wbFood, isIdx: true },
                { label: "Brent (ICE)", st: comm.kpis.brent, isIdx: false },
                { label: "Copper (COMEX)", st: comm.kpis.copper, isIdx: false },
              ].map((item) => (
                <div key={item.label} className="min-w-0">
                  <div className="truncate text-[11px] text-slate-400">{item.label}</div>
                  <div className="mt-0.5 font-mono text-base font-bold text-white">
                    {item.isIdx
                      ? fmtVal(item.st?.latestValue, "", 1)
                      : `$${fmtVal(item.st?.latestValue, "", 2)}`}
                  </div>
                  <div className="truncate font-mono text-[11px] text-slate-400">
                    <span className={deltaToneClass(item.isIdx ? item.st?.pctChgYoy : item.st?.pctChg1m)}>
                      {item.isIdx
                        ? fmtSigned(item.st?.pctChgYoy, 1, "% YoY")
                        : fmtSigned(item.st?.pctChg1m, 1, "% 1M")}
                    </span>{" "}
                    · {item.st?.latestPeriod ?? "—"}
                  </div>
                </div>
              ))}
            </div>
          </Card>

          {/* Hero Commodity Chart: WB Composites OR Clicked Benchmark */}
          <Card className="space-y-3">
            <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
              <div className="flex min-w-0 flex-wrap items-center gap-2">
                {focusedCommodity ? (
                  <button
                    type="button"
                    onClick={() => setFocusedCommKey(null)}
                    className="min-h-8 rounded-lg border border-cyan-500/45 bg-cyan-500/15 px-2.5 py-1 text-xs font-medium text-cyan-200 hover:bg-cyan-500/25"
                  >
                    ← Back to WB Composite Indices
                  </button>
                ) : (
                  <Segmented
                    options={[
                      { value: "rebased", label: "Rebased 100", shortLabel: "Rebased" },
                      { value: "yoy", label: "YoY %", shortLabel: "YoY" },
                      { value: "level", label: "2010=100", shortLabel: "Index" },
                    ]}
                    value={commTransform}
                    onChange={setCommTransform}
                    ariaLabel="Commodity composite transform"
                  />
                )}
              </div>
              <Segmented
                options={RANGE_OPTIONS}
                value={commRange}
                onChange={setCommRange}
                accent="slate"
                ariaLabel="Commodity date range"
              />
            </div>

            <ChartShell
              title={
                focusedCommodity
                  ? `${focusedCommodity.name} (${focusedCommodity.units})`
                  : "World Bank Pink Sheet Commodity Composite Indices"
              }
              subtitle={
                focusedCommodity
                  ? `Latest: ${fmtVal(focusedCommodity.latestValue)} ${focusedCommodity.units} (${focusedCommodity.latestDate}) · 1M ${fmtSigned(focusedCommodity.pctChg1m, 1, "%")} · YoY ${fmtSigned(focusedCommodity.pctChgYoy, 1, "%")}`
                  : `Monthly World Bank CMO indices through ${comm.kpis.wbTotal?.latestPeriod ?? "—"} · Tap any benchmark below to plot its price history`
              }
              height={330}
              legendItems={commLegend}
              option={buildCommHeroOption}
            />
          </Card>

          {/* Sector-Grouped Commodity Benchmark Scoreboard */}
          <Card className="space-y-2.5">
            <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
              <h3 className="flex items-center gap-1.5 text-sm font-semibold text-white">
                <Flame className="h-4 w-4 shrink-0 text-amber-400" />
                <span>Commodity Benchmark Scoreboard</span>
              </h3>
              <div className="flex flex-wrap items-center gap-1">
                {(
                  [
                    { id: "ALL", label: "All" },
                    { id: "ENERGY", label: "Energy" },
                    { id: "INDUSTRIAL_METALS", label: "Metals" },
                    { id: "PRECIOUS_METALS", label: "Precious" },
                    { id: "AGRI_FERTILIZERS", label: "Agri & Fert" },
                  ] as const
                ).map((s) => (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => setCommSector(s.id)}
                    className={`min-h-7 rounded-md px-2 py-0.5 text-[11px] font-medium transition ${
                      commSector === s.id
                        ? "bg-amber-500/20 text-amber-100 ring-1 ring-amber-500/45"
                        : "bg-slate-950 text-slate-300 hover:bg-slate-800"
                    }`}
                  >
                    {s.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
              <LensSwitcherBar
                lenses={COMM_LENSES}
                activeLens={commLens}
                onChange={setCommLens}
                allLens={{ id: "all", label: "All (5)", minScreen: "lg" }}
                label="Metrics:"
              />
              <span className="text-[11px] text-slate-400">
                Tap any benchmark to plot history above
              </span>
            </div>

            <CardBleed className="border-t border-slate-800">
              <table className="w-full table-fixed border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-700 bg-slate-900 text-[11px] text-slate-300">
                    <th className="w-[42%] px-2.5 py-2 font-semibold text-slate-100 sm:w-[34%] lg:w-[30%]">
                      Benchmark
                    </th>
                    <th className="px-2 py-2 text-right font-medium">Price</th>
                    {(commLens === "recent" || commLens === "all") && (
                      <>
                        <th className="px-2 py-2 text-right font-medium">1M %</th>
                        <th className="px-2 py-2 text-right font-medium">YTD %</th>
                      </>
                    )}
                    {(commLens === "yoy_pct" || commLens === "all") && (
                      <>
                        <th className="px-2 py-2 text-right font-medium">YoY %</th>
                        <th className="px-2 py-2 text-right font-medium">2000+ Pct</th>
                      </>
                    )}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80">
                  {filteredCommRows.map((row, idx) => {
                    const prevSector = idx > 0 ? filteredCommRows[idx - 1].sector : null;
                    const showSecHdr = commSector === "ALL" && row.sector !== prevSector;
                    const isSelected = focusedCommKey === row.seriesKey;
                    const colSpan = commLens === "all" ? 6 : 4;

                    return (
                      <Fragment key={row.seriesKey}>
                        {showSecHdr && (
                          <tr className="bg-slate-950/80">
                            <td
                              colSpan={colSpan}
                              className="px-2.5 py-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-amber-300/90"
                            >
                              {SECTOR_LABELS[row.sector] ?? row.sector}
                            </td>
                          </tr>
                        )}
                        <tr
                          onClick={() =>
                            setFocusedCommKey(isSelected ? null : row.seriesKey)
                          }
                          className={`cursor-pointer transition ${
                            isSelected ? "bg-cyan-500/15" : "hover:bg-slate-800/60"
                          }`}
                        >
                          <td className="px-2.5 py-2">
                            <div className="truncate font-medium text-slate-100">
                              <span className="sm:hidden">{row.shortName}</span>
                              <span className="hidden sm:inline">{row.name}</span>
                            </div>
                            <div className="truncate font-mono text-[10px] text-slate-400">
                              {row.frequency} · {row.latestPeriod} · {row.units}
                            </div>
                          </td>
                          <td className="px-2 py-2 text-right font-mono font-semibold tabular-nums text-white">
                            {fmtVal(row.latestValue)}
                          </td>
                          {(commLens === "recent" || commLens === "all") && (
                            <>
                              <td
                                className={`px-2 py-2 text-right font-mono tabular-nums ${deltaToneClass(row.pctChg1m)}`}
                              >
                                {fmtSigned(row.pctChg1m, 1, "%")}
                              </td>
                              <td
                                className={`px-2 py-2 text-right font-mono tabular-nums ${deltaToneClass(row.pctChgYtd)}`}
                              >
                                {fmtSigned(row.pctChgYtd, 1, "%")}
                              </td>
                            </>
                          )}
                          {(commLens === "yoy_pct" || commLens === "all") && (
                            <>
                              <td
                                className={`px-2 py-2 text-right font-mono tabular-nums ${deltaToneClass(row.pctChgYoy)}`}
                              >
                                {fmtSigned(row.pctChgYoy, 1, "%")}
                              </td>
                              <td className="px-2 py-2 text-right font-mono tabular-nums text-slate-300">
                                {row.percentile2000 !== null
                                  ? `P${Math.round(row.percentile2000)}`
                                  : "—"}
                              </td>
                            </>
                          )}
                        </tr>
                      </Fragment>
                    );
                  })}
                </tbody>
              </table>
            </CardBleed>
          </Card>
        </>
      )}
    </section>
  );
}
