import { Fragment, useCallback, useEffect, useMemo, useState, type RefObject } from "react";
import * as echarts from "echarts";
import { ChevronDown, ChevronRight, Globe2, Ship } from "lucide-react";
import type { GlobalTradeRegionRow, GlobalTradeShard } from "../types";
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
import { Card, CardBleed, CardSection } from "./ui/Card";
import { Segmented } from "./ui/Segmented";
import {
  LensSwitcherBar,
  type TableLensOption,
  useResponsiveLens,
} from "./ui/TablePrimitives";

type TradeChartMode = "world_trade" | "supply_chain";
type TradeTransform = "yoy" | "mom3m3m" | "level";
type SupplySubMode = "gscpi" | "kilian" | "bdry";
type TradeRange = "5Y" | "10Y" | "MAX";
type RegionScope = "ALL" | "ADVANCED" | "EMERGING";
type TradeTableLens = "volume" | "flows" | "prices" | "all";

const TRADE_LENSES: readonly TableLensOption<TradeTableLens>[] = [
  { id: "volume", label: "Volume & Momentum", shortLabel: "Volume" },
  { id: "flows", label: "Exports vs Imports", shortLabel: "Exp / Imp" },
  { id: "prices", label: "Prices & Terms of Trade", shortLabel: "Px / ToT" },
];

const RANGE_OPTIONS = [
  { value: "5Y", label: "5Y" },
  { value: "10Y", label: "10Y" },
  { value: "MAX", label: "MAX" },
] as const;

function fmtSigned(v: number | null | undefined, digits = 1, suffix = "%"): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return `${v >= 0 ? "+" : ""}${v.toFixed(digits)}${suffix}`;
}

function fmtNum(v: number | null | undefined, digits = 2, suffix = ""): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return `${v.toFixed(digits)}${suffix}`;
}

function pctToneClass(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "text-slate-400";
  if (v > 0.25) return "text-emerald-300";
  if (v < -0.25) return "text-rose-300";
  return "text-slate-200";
}

function sliceDates(dates: string[], range: TradeRange): number {
  if (range === "MAX" || dates.length === 0) return 0;
  const years = range === "5Y" ? 5 : 10;
  const last = new Date(dates[dates.length - 1]);
  const cutoff = new Date(last.getFullYear() - years, last.getMonth(), last.getDate())
    .toISOString()
    .slice(0, 10);
  const idx = dates.findIndex((d) => d >= cutoff);
  return idx > 0 ? idx : 0;
}

function RegionInlineChart({ region }: { region: GlobalTradeRegionRow }) {
  const [mode, setMode] = useState<"flows" | "tot">("flows");

  const legendItems = useMemo<ChartLegendItem[]>(() => {
    if (mode === "tot") {
      return [{ name: "Terms of Trade (2021=100)", color: CHART_PALETTE[1], kind: "line" }];
    }
    return [
      { name: "Exports Vol YoY %", shortLabel: "Exports", color: CHART_PALETTE[0], kind: "line" },
      { name: "Imports Vol YoY %", shortLabel: "Imports", color: CHART_PALETTE[2], kind: "line" },
    ];
  }, [mode]);

  const buildOption = useCallback(
    (ctx: ChartResponsiveCtx): echarts.EChartsOption => {
      const dates = region.history.dates;
      const series: echarts.SeriesOption[] =
        mode === "tot"
          ? [
              {
                name: "Terms of Trade (2021=100)",
                type: "line",
                data: region.history.totIndex,
                showSymbol: false,
                connectNulls: true,
                lineStyle: { width: 2.2, color: CHART_PALETTE[1] },
                itemStyle: { color: CHART_PALETTE[1] },
                markLine: {
                  silent: true,
                  symbol: "none",
                  lineStyle: { color: "#64748b", type: "dashed", width: 1 },
                  data: [{ yAxis: 100 }],
                  label: { show: false },
                },
              },
            ]
          : [
              {
                name: "Exports Vol YoY %",
                type: "line",
                data: region.history.exportsYoy,
                showSymbol: false,
                connectNulls: true,
                lineStyle: { width: 2.0, color: CHART_PALETTE[0] },
                itemStyle: { color: CHART_PALETTE[0] },
                markLine: {
                  silent: true,
                  symbol: "none",
                  lineStyle: { color: "#64748b", type: "dashed", width: 1 },
                  data: [{ yAxis: 0 }],
                  label: { show: false },
                },
              },
              {
                name: "Imports Vol YoY %",
                type: "line",
                data: region.history.importsYoy,
                showSymbol: false,
                connectNulls: true,
                lineStyle: { width: 2.0, color: CHART_PALETTE[2] },
                itemStyle: { color: CHART_PALETTE[2] },
              },
            ];

      return {
        ...buildBaseChartLayout({
          left: ctx.isNarrow ? 4 : 8,
          right: ctx.isNarrow ? 8 : 12,
          top: 16,
          bottom: 24,
        }),
        tooltip: {
          ...SHARED_TOOLTIP_STYLE,
          trigger: "axis",
        },
        xAxis: {
          type: "category",
          data: dates.map((d) => d.slice(0, 7)),
          axisLabel: { ...SHARED_AXIS_LABEL_STYLE, fontSize: 10 },
          axisLine: SHARED_AXIS_LINE_STYLE,
        },
        yAxis: {
          type: "value",
          scale: true,
          name: mode === "tot" ? "2021=100" : "% YoY",
          nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
          axisLabel: { ...SHARED_AXIS_LABEL_STYLE, fontSize: 10 },
          splitLine: SHARED_SPLIT_LINE_STYLE,
        },
        series,
      };
    },
    [region, mode],
  );

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-[11px] text-slate-300">
          <span className="font-semibold text-white">{region.label}</span> · Exp 3m/3m{" "}
          <span className={`font-mono ${pctToneClass(region.exports3m3m)}`}>
            {fmtSigned(region.exports3m3m)}
          </span>{" "}
          · Imp 3m/3m{" "}
          <span className={`font-mono ${pctToneClass(region.imports3m3m)}`}>
            {fmtSigned(region.imports3m3m)}
          </span>{" "}
          · ToT{" "}
          <span className="font-mono text-slate-100">{fmtNum(region.totIndex, 1)}</span>
        </div>
        <Segmented
          options={[
            { value: "flows", label: "Exp vs Imp YoY", shortLabel: "Flows" },
            { value: "tot", label: "Terms of Trade", shortLabel: "ToT" },
          ]}
          value={mode}
          onChange={setMode}
          ariaLabel="Region detail chart mode"
        />
      </div>
      <ChartShell
        title={`${region.label} — ${mode === "tot" ? "Terms of Trade (Export P / Import P)" : "Real Exports vs. Imports"}`}
        height={210}
        fixedHeight
        legendItems={legendItems}
        option={buildOption}
      />
    </div>
  );
}

interface GlobalTradeSectionProps {
  shard: GlobalTradeShard | null;
  loading: boolean;
  onRequestLoad: () => void;
  sectionRef: RefObject<HTMLDivElement | null>;
}

export function GlobalTradeSection({
  shard,
  loading,
  onRequestLoad,
  sectionRef,
}: GlobalTradeSectionProps) {
  const [chartMode, setChartMode] = useState<TradeChartMode>("world_trade");
  const [transform, setTransform] = useState<TradeTransform>("yoy");
  const [supplySub, setSupplySub] = useState<SupplySubMode>("gscpi");
  const [range, setRange] = useState<TradeRange>("10Y");
  const [regionScope, setRegionScope] = useState<RegionScope>("ALL");
  const [lens, setLens] = useResponsiveLens<TradeTableLens>("volume", "all", 1024);
  const [expandedCode, setExpandedCode] = useState<string | null>(null);

  // Lazy-load `overview/global_trade.json` only when scrolled near the card
  useEffect(() => {
    if (shard || loading) return;
    const node = sectionRef.current;
    if (!node || typeof IntersectionObserver === "undefined") {
      onRequestLoad();
      return;
    }
    const io = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          onRequestLoad();
          io.disconnect();
        }
      },
      { rootMargin: "300px" },
    );
    io.observe(node);
    return () => io.disconnect();
  }, [shard, loading, onRequestLoad, sectionRef]);

  const filteredRegions = useMemo(() => {
    const all = shard?.regions ?? [];
    if (regionScope === "ALL") return all;
    return all.filter((r) => r.group === "WORLD" || r.group === regionScope);
  }, [shard, regionScope]);

  const heroLegend = useMemo<ChartLegendItem[]>(() => {
    if (chartMode === "world_trade") {
      return [
        { name: "World Trade Vol.", shortLabel: "Trade Vol", color: CHART_PALETTE[0], kind: "line" },
        { name: "World Industrial Prod.", shortLabel: "World IP", color: CHART_PALETTE[3], kind: "line" },
        { name: "Trade USD Prices", shortLabel: "USD Px", color: CHART_PALETTE[1], kind: "dashed" },
      ];
    }
    if (supplySub === "gscpi") {
      return [{ name: "NY Fed GSCPI (σ)", color: CHART_PALETTE[0], kind: "line" }];
    }
    if (supplySub === "kilian") {
      return [{ name: "Kilian Real Activity (% dev)", color: CHART_PALETTE[3], kind: "line" }];
    }
    return [{ name: "BDRY Freight ETF Proxy (USD)", color: CHART_PALETTE[1], kind: "line" }];
  }, [chartMode, supplySub]);

  const buildHeroOption = useCallback(
    (ctx: ChartResponsiveCtx): echarts.EChartsOption => {
      if (!shard) return {};
      if (chartMode === "world_trade") {
        const wc = shard.worldChart;
        const startIdx = sliceDates(wc.dates, range);
        const periods = wc.periods.slice(startIdx);
        const src =
          transform === "level" ? wc.level : transform === "mom3m3m" ? wc.mom3m3m : wc.yoy;
        const unitName =
          transform === "level"
            ? "2021=100"
            : transform === "mom3m3m"
              ? "% 3m/3m"
              : "% YoY";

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
            data: periods,
            axisLabel: SHARED_AXIS_LABEL_STYLE,
            axisLine: SHARED_AXIS_LINE_STYLE,
          },
          yAxis: {
            type: "value",
            scale: true,
            name: unitName,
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
              name: "World Trade Vol.",
              type: "line",
              data: (src.worldTradeVol ?? []).slice(startIdx),
              showSymbol: false,
              connectNulls: true,
              lineStyle: { width: 2.3, color: CHART_PALETTE[0] },
              itemStyle: { color: CHART_PALETTE[0] },
              markLine:
                transform !== "level"
                  ? {
                      silent: true,
                      symbol: "none",
                      lineStyle: { color: "#94a3b8", type: "dashed", width: 1 },
                      data: [{ yAxis: 0 }],
                      label: { show: false },
                    }
                  : undefined,
            },
            {
              name: "World Industrial Prod.",
              type: "line",
              data: (src.worldIp ?? []).slice(startIdx),
              showSymbol: false,
              connectNulls: true,
              lineStyle: { width: 2.0, color: CHART_PALETTE[3] },
              itemStyle: { color: CHART_PALETTE[3] },
            },
            {
              name: "Trade USD Prices",
              type: "line",
              data: (src.worldTradePrices ?? []).slice(startIdx),
              showSymbol: false,
              connectNulls: true,
              lineStyle: { width: 1.8, type: "dashed", color: CHART_PALETTE[1] },
              itemStyle: { color: CHART_PALETTE[1] },
            },
          ],
        };
      }

      // Supply Chain & Freight
      const sc = shard.supplyChainChart;
      let dates: string[] = [];
      let vals: (number | null)[] = [];
      let name = "";
      let unitName = "";
      let color = CHART_PALETTE[0];
      let markLines: { yAxis: number; lineStyle?: Record<string, unknown> }[] = [];

      if (supplySub === "gscpi") {
        const sIdx = sliceDates(sc.monthlyDates, range);
        dates = sc.monthlyDates.slice(sIdx).map((d) => d.slice(0, 7));
        vals = sc.gscpi.slice(sIdx);
        name = "NY Fed GSCPI (σ)";
        unitName = "Std Dev (σ)";
        color = CHART_PALETTE[0];
        markLines = [
          { yAxis: 0, lineStyle: { color: "#94a3b8", type: "dashed", width: 1 } },
          { yAxis: 1, lineStyle: { color: "#f59e0b", type: "dotted", width: 1 } },
          { yAxis: 2, lineStyle: { color: "#f43f5e", type: "dotted", width: 1 } },
          { yAxis: -1, lineStyle: { color: "#34d399", type: "dotted", width: 1 } },
        ];
      } else if (supplySub === "kilian") {
        const sIdx = sliceDates(sc.monthlyDates, range);
        dates = sc.monthlyDates.slice(sIdx).map((d) => d.slice(0, 7));
        vals = sc.kilian.slice(sIdx);
        name = "Kilian Real Activity (% dev)";
        unitName = "% dev";
        color = CHART_PALETTE[3];
        markLines = [{ yAxis: 0, lineStyle: { color: "#94a3b8", type: "dashed", width: 1 } }];
      } else {
        const sIdx = sliceDates(sc.bdryDates, range);
        dates = sc.bdryDates.slice(sIdx);
        vals = sc.bdryValues.slice(sIdx);
        name = "BDRY Freight ETF Proxy (USD)";
        unitName = "USD";
        color = CHART_PALETTE[1];
      }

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
          scale: supplySub === "bdry",
          name: unitName,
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
            name,
            type: "line",
            data: vals,
            showSymbol: false,
            connectNulls: true,
            lineStyle: { width: 2.2, color },
            itemStyle: { color },
            areaStyle: {
              color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
                { offset: 0, color: "rgba(34, 211, 238, 0.2)" },
                { offset: 1, color: "rgba(34, 211, 238, 0.0)" },
              ]),
            },
            markLine: markLines.length
              ? { silent: true, symbol: "none", data: markLines, label: { show: false } }
              : undefined,
          },
        ],
      };
    },
    [shard, chartMode, transform, supplySub, range],
  );

  const failedSources = (shard?.sourceStatuses ?? []).filter((s) => s.status !== "OK");
  const k = shard?.headlineKpis;

  const colCount =
    lens === "all" ? 7 : 3;

  return (
    <div
      id="global-trade-section"
      ref={sectionRef}
      className="scroll-mt-[calc(var(--header-h)+12px)]"
    >
      <Card className="space-y-3">
        {/* Card Header — explicitly visually & textually independent of country filters */}
        <div className="flex min-w-0 flex-wrap items-start justify-between gap-2">
          <div className="min-w-0 space-y-0.5">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="flex items-center gap-1.5 text-sm font-semibold text-white">
                <Globe2 className="h-4 w-4 shrink-0 text-cyan-400" />
                <span>Global Trade &amp; Supply Chains</span>
              </h2>
              {shard?.cpbPeriod && (
                <span
                  title={shard.cpbVintage ? `CPB Release: ${shard.cpbVintage}` : undefined}
                  className="rounded border border-cyan-500/35 bg-cyan-500/12 px-1.5 py-0.5 font-mono text-[11px] font-medium text-cyan-200"
                >
                  CPB {shard.cpbPeriod}
                </span>
              )}
              {failedSources.length > 0 && (
                <span className="rounded border border-amber-500/40 bg-amber-500/15 px-1.5 py-0.5 font-mono text-[11px] text-amber-200">
                  {failedSources.length} feed stale
                </span>
              )}
            </div>
            <p className="text-[11px] text-slate-400">
              Regional aggregates from the CPB World Trade Monitor, covering seasonally adjusted
              volumes, USD unit-value prices and native non-annualized 3m/3m growth, alongside
              supply-chain gauges. These figures are independent of the economy filters above.
            </p>
          </div>
        </div>

        {!shard ? (
          <div className="py-8 text-center text-xs text-slate-400">
            {loading ? "Loading Global Trade & Supply Chain shard..." : "Scroll or tap to load Global Trade data."}
          </div>
        ) : (
          <>
            {/* Headline Chart FIRST (above the 14-row region table per UX review) */}
            <CardSection className="space-y-2.5">
              <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
                <Segmented
                  options={[
                    { value: "world_trade", label: "World Trade vs IP", shortLabel: "Trade vs IP" },
                    { value: "supply_chain", label: "Supply Chain & Freight", shortLabel: "Supply Chain" },
                  ]}
                  value={chartMode}
                  onChange={setChartMode}
                  ariaLabel="Global trade chart view"
                />

                <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                  {chartMode === "world_trade" ? (
                    <Segmented
                      options={[
                        { value: "yoy", label: "YoY %", shortLabel: "YoY" },
                        { value: "mom3m3m", label: "3m/3m %", shortLabel: "3m/3m" },
                        { value: "level", label: "Index", shortLabel: "Idx" },
                      ]}
                      value={transform}
                      onChange={setTransform}
                      accent="slate"
                      ariaLabel="Trade transform"
                    />
                  ) : (
                    <Segmented
                      options={[
                        { value: "gscpi", label: "GSCPI", shortLabel: "GSCPI" },
                        { value: "kilian", label: "Kilian", shortLabel: "Kilian" },
                        { value: "bdry", label: "BDRY Proxy", shortLabel: "BDRY" },
                      ]}
                      value={supplySub}
                      onChange={setSupplySub}
                      accent="slate"
                      ariaLabel="Supply chain series"
                    />
                  )}
                  <Segmented
                    options={RANGE_OPTIONS}
                    value={range}
                    onChange={setRange}
                    accent="slate"
                    ariaLabel="Chart date range"
                  />
                </div>
              </div>

              <ChartShell
                title={
                  chartMode === "world_trade"
                    ? "World Merchandise Trade Volume, Industrial Production & USD Prices"
                    : supplySub === "gscpi"
                      ? "NY Fed Global Supply Chain Pressure Index (Standard Deviations)"
                      : supplySub === "kilian"
                        ? "Kilian Global Real Economic Activity (Dry Bulk Shipping)"
                        : "Breakwave Dry Bulk Shipping ETF (BDRY — Daily Freight Proxy)"
                }
                subtitle={
                  chartMode === "world_trade"
                    ? `CPB World Trade Monitor through ${shard.cpbPeriod ?? "—"} (typical ~2.5m publication lag)`
                    : supplySub === "bdry"
                      ? "Liquid daily ETF proxy for dry bulk freight (subject to futures roll/fee drag vs. spot BDI)"
                      : "Leading monthly shipping & supply-chain pressure gauges bridging CPB publication lag"
                }
                height={300}
                legendItems={heroLegend}
                option={buildHeroOption}
              />
            </CardSection>

            {/* Compact Leading Supply-Chain & Headline KPI Strip */}
            <CardSection>
              <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-6">
                <div className="min-w-0">
                  <div className="truncate text-[11px] text-slate-400">
                    World Trade 3m/3m
                  </div>
                  <div className={`font-mono text-sm font-bold ${pctToneClass(k?.worldTrade3m3m)}`}>
                    {fmtSigned(k?.worldTrade3m3m)}
                  </div>
                  <div className="font-mono text-[11px] text-slate-400">
                    {shard.cpbPeriod ?? "—"}
                  </div>
                </div>
                <div className="min-w-0">
                  <div className="truncate text-[11px] text-slate-400">World Trade YoY</div>
                  <div className={`font-mono text-sm font-bold ${pctToneClass(k?.worldTradeYoy)}`}>
                    {fmtSigned(k?.worldTradeYoy)}
                  </div>
                  <div className="font-mono text-[11px] text-slate-400">
                    IP {fmtSigned(k?.worldIpYoy)}
                  </div>
                </div>
                <div className="min-w-0">
                  <div className="truncate text-[11px] text-slate-400">Trade USD Prices</div>
                  <div className={`font-mono text-sm font-bold ${pctToneClass(k?.worldTradePricesYoy)}`}>
                    {fmtSigned(k?.worldTradePricesYoy)}
                  </div>
                  <div className="font-mono text-[11px] text-slate-400">YoY unit value</div>
                </div>
                <div className="min-w-0">
                  <div className="flex items-center gap-1 truncate text-[11px] text-slate-400">
                    <Ship className="h-3 w-3 shrink-0 text-cyan-400" />
                    <span>NY Fed GSCPI</span>
                  </div>
                  <div className="font-mono text-sm font-bold text-white">
                    {fmtSigned(k?.gscpi, 2, "σ")}
                  </div>
                  <div className="font-mono text-[11px] text-slate-400">
                    {k?.gscpiPeriod ?? "—"} {k?.gscpiRegime ? `· ${k.gscpiRegime}` : ""}
                  </div>
                </div>
                <div className="min-w-0">
                  <div className="truncate text-[11px] text-slate-400">Kilian Activity</div>
                  <div className={`font-mono text-sm font-bold ${pctToneClass(k?.kilian)}`}>
                    {fmtSigned(k?.kilian, 1, "%")}
                  </div>
                  <div className="font-mono text-[11px] text-slate-400">
                    {k?.kilianPeriod ?? "—"}
                  </div>
                </div>
                <div className="min-w-0">
                  <div className="truncate text-[11px] text-slate-400">BDRY Freight Proxy</div>
                  <div className="font-mono text-sm font-bold text-white">
                    ${fmtNum(k?.bdry, 2)}
                  </div>
                  <div className={`font-mono text-[11px] ${pctToneClass(k?.bdryChg1mPct)}`}>
                    {fmtSigned(k?.bdryChg1mPct, 1, "% 1M")}
                  </div>
                </div>
              </div>
            </CardSection>

            {/* 14-Row CPB Regional Trade Matrix */}
            <CardSection className="space-y-2.5">
              <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
                <LensSwitcherBar
                  lenses={TRADE_LENSES}
                  activeLens={lens}
                  onChange={setLens}
                  allLens={{ id: "all", label: "All (6)", minScreen: "lg" }}
                  label="Metrics:"
                />
                <div className="flex items-center gap-1">
                  {(
                    [
                      { id: "ALL", label: "All Regions" },
                      { id: "ADVANCED", label: "Advanced" },
                      { id: "EMERGING", label: "Emerging" },
                    ] as const
                  ).map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => setRegionScope(opt.id)}
                      className={`min-h-7 rounded-md px-2 py-0.5 text-[11px] font-medium transition ${
                        regionScope === opt.id
                          ? "bg-indigo-500/25 text-indigo-100 ring-1 ring-indigo-500/50"
                          : "bg-slate-950 text-slate-300 hover:bg-slate-800"
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              <CardBleed className="border-t border-slate-800">
                <table className="w-full table-fixed border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-700 bg-slate-900 text-[11px] text-slate-300">
                      <th className="w-[44%] px-2.5 py-2 font-semibold text-slate-100 sm:w-[32%] lg:w-[24%]">
                        CPB Region
                      </th>
                      {(lens === "volume" || lens === "all") && (
                        <>
                          <th className="px-2 py-2 text-right font-medium">3m/3m Vol</th>
                          <th className="px-2 py-2 text-right font-medium">YoY Vol</th>
                        </>
                      )}
                      {(lens === "flows" || lens === "all") && (
                        <>
                          <th className="px-2 py-2 text-right font-medium">Exports YoY</th>
                          <th className="px-2 py-2 text-right font-medium">Imports YoY</th>
                        </>
                      )}
                      {(lens === "prices" || lens === "all") && (
                        <>
                          <th className="px-2 py-2 text-right font-medium">USD Px YoY</th>
                          <th className="px-2 py-2 text-right font-medium">ToT YoY</th>
                        </>
                      )}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/80">
                    {filteredRegions.map((row) => {
                      const isExpanded = expandedCode === row.code;
                      const isAggregate =
                        row.code === "WLD" || row.code === "ADV" || row.code === "EM";
                      return (
                        <Fragment key={row.code}>
                          <tr
                            onClick={() => setExpandedCode(isExpanded ? null : row.code)}
                            className={`cursor-pointer transition hover:bg-slate-800/60 ${
                              isAggregate ? "bg-slate-900/50 font-semibold" : ""
                            }`}
                          >
                            <td className="truncate px-2.5 py-2">
                              <div className="flex min-w-0 items-center gap-1.5">
                                {isExpanded ? (
                                  <ChevronDown className="h-3.5 w-3.5 shrink-0 text-cyan-400" />
                                ) : (
                                  <ChevronRight className="h-3.5 w-3.5 shrink-0 text-slate-500" />
                                )}
                                <span className="truncate text-slate-100 sm:hidden">
                                  {row.shortLabel}
                                </span>
                                <span className="hidden truncate text-slate-100 sm:inline">
                                  {row.label}
                                </span>
                              </div>
                            </td>
                            {(lens === "volume" || lens === "all") && (
                              <>
                                <td
                                  className={`px-2 py-2 text-right font-mono tabular-nums ${pctToneClass(row.tradeVol3m3m)}`}
                                >
                                  {fmtSigned(row.tradeVol3m3m)}
                                </td>
                                <td
                                  className={`px-2 py-2 text-right font-mono tabular-nums ${pctToneClass(row.tradeVolYoy)}`}
                                >
                                  {fmtSigned(row.tradeVolYoy)}
                                </td>
                              </>
                            )}
                            {(lens === "flows" || lens === "all") && (
                              <>
                                <td
                                  className={`px-2 py-2 text-right font-mono tabular-nums ${pctToneClass(row.exportsYoy)}`}
                                >
                                  {fmtSigned(row.exportsYoy)}
                                </td>
                                <td
                                  className={`px-2 py-2 text-right font-mono tabular-nums ${pctToneClass(row.importsYoy)}`}
                                >
                                  {fmtSigned(row.importsYoy)}
                                </td>
                              </>
                            )}
                            {(lens === "prices" || lens === "all") && (
                              <>
                                <td
                                  className={`px-2 py-2 text-right font-mono tabular-nums ${pctToneClass(row.tradePriceYoy)}`}
                                >
                                  {fmtSigned(row.tradePriceYoy)}
                                </td>
                                <td
                                  className={`px-2 py-2 text-right font-mono tabular-nums ${pctToneClass(row.totYoy)}`}
                                >
                                  {fmtSigned(row.totYoy)}
                                </td>
                              </>
                            )}
                          </tr>
                          {isExpanded && (
                            <tr className="bg-slate-950/80">
                              <td colSpan={colCount} className="p-3">
                                <RegionInlineChart region={row} />
                              </td>
                            </tr>
                          )}
                        </Fragment>
                      );
                    })}
                  </tbody>
                </table>
              </CardBleed>
              <div className="text-[11px] text-slate-400">
                Tap any region row to inspect 10-year real exports vs. imports and Terms of Trade
                (Export USD Price / Import USD Price).
              </div>
            </CardSection>
          </>
        )}
      </Card>
    </div>
  );
}
