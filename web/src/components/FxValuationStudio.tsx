import { Fragment, useCallback, useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import {
  Activity,
  ArrowDownRight,
  ArrowUpRight,
  Coins,
  Download,
  Scale,
  Sparkles,
} from "lucide-react";
import type { FxValuationEntry, FxValuationShard } from "../types";
import {
  CHART_FONT_MONO,
  CHART_FONT_SANS,
  type ChartLegendItem,
  type ChartResponsiveCtx,
  ChartShell,
  SHARED_AXIS_LABEL_STYLE,
  SHARED_AXIS_LINE_STYLE,
  SHARED_SPLIT_LINE_STYLE,
  SHARED_TOOLTIP_STYLE,
  SHARED_Y_AXIS_NAME_STYLE,
  buildBaseChartLayout,
} from "./ChartShell";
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

interface FxValuationStudioProps {
  shard: FxValuationShard | null;
}

type RegimeFilter = "ALL" | "G10_FLOAT" | "EM_FLOAT" | "MANAGED_OR_PEG";
type ValuationLens = "beer" | "static_beer" | "stfv" | "bs_ppp" | "reer_beer";
type FxSortCol = "order" | "beer" | "static_beer" | "stfv" | "bs_ppp" | "reer";
type FxTableLens = "beer_core" | "models" | "tactical" | "drivers" | "all";

const BEER_DRIVER_LABELS: Record<string, string> = {
  realRateDiff: "Real Yield Differential (6M EWMA)",
  commodityTot: "Commodity Terms of Trade",
  externalBalance: "External Balance (CA % GDP)",
  productivity: "Balassa–Samuelson Productivity",
  regimeDrift: "Structural Regime Drift (α)",
};

const STFV_DRIVER_LABELS: Record<string, string> = {
  rateDiff2y: "2Y / Short Rate Spread",
  equityRel: "Relative Equity Flow",
  commoditySpot: "Commodity Spot Basket",
  riskHyOas: "Global Risk (HY OAS)",
};

const LENS_OPTIONS = [
  { value: "beer", shortLabel: "TVP", label: "TVP-BEER (Kalman)" },
  { value: "static_beer", shortLabel: "Static", label: "Static BEER" },
  { value: "stfv", shortLabel: "STFV", label: "STFV (Tactical)" },
  { value: "bs_ppp", shortLabel: "PPP", label: "BS-PPP (Long-Run)" },
  { value: "reer_beer", shortLabel: "REER", label: "BIS REER (TVP)" },
] as const;

const HISTORY_MODE_OPTIONS = [
  { value: "levels", shortLabel: "Spot/FV", label: "Spot vs. Fair Value" },
  { value: "misalignment", shortLabel: "% Misalign", label: "% Misalignment" },
  { value: "betas", shortLabel: "TVP Betas", label: "TVP Betas" },
] as const;

const FX_TABLE_LENSES: readonly TableLensOption<FxTableLens>[] = [
  { id: "beer_core", label: "BEER Core", shortLabel: "BEER" },
  { id: "models", label: "Model % Compare", shortLabel: "Models" },
  { id: "tactical", label: "STFV & REER", shortLabel: "Tactical" },
  { id: "drivers", label: "Drivers & Signal", shortLabel: "Drivers" },
];

const FX_SORT_OPTIONS: readonly { id: FxSortCol; label: string }[] = [
  { id: "order", label: "Default Universe Order" },
  { id: "beer", label: "TVP-BEER %" },
  { id: "static_beer", label: "Static BEER %" },
  { id: "stfv", label: "STFV %" },
  { id: "bs_ppp", label: "BS-PPP %" },
  { id: "reer", label: "BIS REER %" },
];

function fmtPct(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return `${v >= 0 ? "+" : ""}${v.toFixed(digits)}%`;
}

function fmtSpot(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  if (v >= 1000) return v.toFixed(1);
  if (v >= 100) return v.toFixed(2);
  if (v >= 10) return v.toFixed(3);
  return v.toFixed(4);
}

function misColorClass(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "text-slate-400";
  if (v <= -8) return "text-emerald-300 font-semibold";
  if (v <= -3) return "text-emerald-300";
  if (v >= 8) return "text-rose-300 font-semibold";
  if (v >= 3) return "text-rose-300";
  return "text-slate-200";
}

function signalBadgeClass(signal: string): string {
  if (signal === "STALE DATA") return "border-amber-500/55 bg-amber-500/20 text-amber-200";
  if (signal === "LOW CONFIDENCE") return "border-slate-600/80 bg-slate-800/80 text-slate-300";
  if (signal === "DEEP VALUE") return "border-emerald-500/50 bg-emerald-500/20 text-emerald-200";
  if (signal === "UNDERVALUED" || signal === "INDICATIVE CHEAP")
    return "border-emerald-500/35 bg-emerald-500/12 text-emerald-200";
  if (signal === "STRETCHED RICH") return "border-rose-500/50 bg-rose-500/20 text-rose-200";
  if (signal === "OVERVALUED" || signal === "INDICATIVE RICH")
    return "border-amber-500/45 bg-amber-500/15 text-amber-200";
  if (signal === "PEGGED / MANAGED")
    return "border-indigo-500/40 bg-indigo-500/15 text-indigo-200";
  return "border-slate-700 bg-slate-800 text-slate-200";
}

function shortSignalText(signal: string): string {
  if (signal === "PEGGED / MANAGED") return "PEG";
  if (signal === "LOW CONFIDENCE") return "LOW CONF";
  if (signal === "INDICATIVE CHEAP") return "IND CHEAP";
  if (signal === "INDICATIVE RICH") return "IND RICH";
  if (signal === "STRETCHED RICH") return "RICH+";
  if (signal === "DEEP VALUE") return "CHEAP+";
  if (signal === "UNDERVALUED") return "CHEAP";
  if (signal === "OVERVALUED") return "RICH";
  if (signal === "STALE DATA") return "STALE";
  return signal;
}

function toMonthTime(ym: string): string {
  return ym.length === 7 ? `${ym}-01` : ym;
}

function pairTimeSeries(
  dates: string[],
  vals: (number | null)[] | undefined,
): [string, number | null][] {
  if (!vals) return [];
  return dates.map((d, i) => [toMonthTime(d), vals[i] ?? null]);
}

function stabilityBadgeClass(status: string | undefined): string {
  if (status === "STRUCTURAL BREAK") return "border-amber-500/45 bg-amber-500/15 text-amber-200";
  if (status === "MODERATE DRIFT") return "border-indigo-500/45 bg-indigo-500/15 text-indigo-200";
  return "border-emerald-500/40 bg-emerald-500/15 text-emerald-200";
}

function getLensValue(c: FxValuationEntry, lens: ValuationLens): number | null {
  if (lens === "beer") return c.beerMisalignmentPct;
  if (lens === "static_beer") return c.staticBeerMisalignmentPct ?? null;
  if (lens === "stfv") return c.stfvMisalignmentPct;
  if (lens === "bs_ppp") return c.bsPppMisalignmentPct;
  return c.reerBeerMisalignmentPct;
}

function exportFxCsv(rows: FxValuationEntry[]) {
  const header =
    "country_iso,currency,pair,regime,spot,tvp_beer_fv,tvp_beer_pct,static_beer_fv,static_beer_pct,stfv_fv,stfv_misalignment_pct,stfv_zscore,bs_ppp_pct,ppp_pct,reer_latest,reer_beer_pct,real_rate_diff_pct,ca_pct_gdp,commodity_tot_1y_pct,half_life_q,break_date,regime_status,signal\n";
  const body = rows
    .map(
      (r) =>
        `${r.countryIso},${r.currency},"${r.pair}",${r.regime},${r.spot ?? ""},${r.beerFairValue ?? ""},${r.beerMisalignmentPct},${r.staticBeerFairValue ?? ""},${r.staticBeerMisalignmentPct ?? ""},${r.stfvFairValue ?? ""},${r.stfvMisalignmentPct ?? ""},${r.stfvZscore ?? ""},${r.bsPppMisalignmentPct},${r.pppMisalignmentPct},${r.reerLatest ?? ""},${r.reerBeerMisalignmentPct ?? ""},${r.realRateDiffPct ?? ""},${r.currentAccountPctGdp ?? ""},${r.commodityTot1yPct ?? ""},${r.beerDiagnostics.halfLifeQuarters ?? ""},${r.stability?.breakDate ?? ""},"${r.stability?.regimeStatus ?? ""}","${r.signal}"`,
    )
    .join("\n");
  const blob = new Blob([header + body], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "econwatch_fx_fair_value.csv";
  a.click();
  URL.revokeObjectURL(url);
}

export function FxValuationStudio({ shard }: FxValuationStudioProps) {
  const currencies = shard?.currencies ?? [];
  const commodities = shard?.commodities ?? [];

  const { detailRef, revealDetail } = useRevealDetail();
  const [regimeFilter, setRegimeFilter] = useState<RegimeFilter>("ALL");
  const [lens, setLens] = useState<ValuationLens>("beer");
  const [selectedIso, setSelectedIso] = useState<string>("JPN");
  const [historyMode, setHistoryMode] = useState<"levels" | "misalignment" | "betas">("levels");
  const [sortCol, setSortCol] = useState<FxSortCol>("order");
  const [sortAsc, setSortAsc] = useState<boolean>(true);
  const [tableLens, setTableLens] = useResponsiveLens<FxTableLens>("beer_core", "all", 1280);
  const [expandedFxIso, setExpandedFxIso] = useState<string | null>(null);

  const filteredCurrencies = useMemo(() => {
    const base =
      regimeFilter === "ALL"
        ? currencies
        : currencies.filter((c) => c.regime === regimeFilter);
    if (sortCol === "order") return base;
    return [...base].sort((a, b) => {
      const av =
        sortCol === "beer"
          ? a.beerMisalignmentPct
          : sortCol === "static_beer"
            ? (a.staticBeerMisalignmentPct ?? 0)
            : sortCol === "stfv"
              ? (a.stfvMisalignmentPct ?? 0)
              : sortCol === "bs_ppp"
                ? (a.bsPppMisalignmentPct ?? 0)
                : (a.reerBeerMisalignmentPct ?? 0);
      const bv =
        sortCol === "beer"
          ? b.beerMisalignmentPct
          : sortCol === "static_beer"
            ? (b.staticBeerMisalignmentPct ?? 0)
            : sortCol === "stfv"
              ? (b.stfvMisalignmentPct ?? 0)
              : sortCol === "bs_ppp"
                ? (b.bsPppMisalignmentPct ?? 0)
                : (b.reerBeerMisalignmentPct ?? 0);
      return sortAsc ? av - bv : bv - av;
    });
  }, [currencies, regimeFilter, sortCol, sortAsc]);

  const activeCurrency = useMemo(() => {
    return (
      currencies.find((c) => c.countryIso === selectedIso) ??
      currencies.find((c) => c.countryIso === "EA20") ??
      currencies[0] ??
      null
    );
  }, [currencies, selectedIso]);

  // Sorted spectrum rows for horizontal diverging bar chart (cheapest at top -> richest at bottom)
  const spectrumRows = useMemo(() => {
    return filteredCurrencies
      .map((c) => ({ entry: c, val: getLensValue(c, lens) }))
      .filter((x): x is { entry: FxValuationEntry; val: number } => x.val !== null)
      .sort((a, b) => a.val - b.val);
  }, [filteredCurrencies, lens]);

  const spectrumHeight = Math.max(240, spectrumRows.length * 22 + 54);

  const buildSpectrumOption = useCallback(
    (ctx: ChartResponsiveCtx): EChartsOption => {
      const vals = spectrumRows.map((r) => r.val);
      const minRaw = vals.length ? Math.min(0, ...vals) : -20;
      const maxRaw = vals.length ? Math.max(0, ...vals) : 20;
      const span = Math.max(10, maxRaw - minRaw);
      const xMin = Math.floor(minRaw - span * (ctx.isNarrow ? 0.28 : 0.18));
      const xMax = Math.ceil(maxRaw + span * (ctx.isNarrow ? 0.28 : 0.18));

      return {
        ...buildBaseChartLayout({
          left: ctx.isNarrow ? 4 : 10,
          right: ctx.isNarrow ? 8 : 16,
          top: 10,
          bottom: 24,
        }),
        tooltip: {
          ...SHARED_TOOLTIP_STYLE,
          trigger: "axis",
          axisPointer: { type: "shadow" },
          formatter: (params: unknown) => {
            const arr = Array.isArray(params) ? params : [params];
            const p0 = arr[0] as { dataIndex?: number };
            const item = p0?.dataIndex !== undefined ? spectrumRows[p0.dataIndex] : null;
            if (!item) return "";
            const c = item.entry;
            const v = item.val;
            return `
              <div style="font-family:${CHART_FONT_SANS};font-size:12px;">
                <div style="font-weight:600;color:#f8fafc;margin-bottom:3px;">${c.pair} · ${c.countryName}</div>
                <div style="font-family:${CHART_FONT_MONO};color:${v < 0 ? "#6ee7b7" : "#fda4af"};">
                  ${v >= 0 ? "+" : ""}${v.toFixed(1)}% (${v < 0 ? "Undervalued / Cheap" : "Overvalued / Rich"})
                </div>
                <div style="font-family:${CHART_FONT_MONO};font-size:11px;color:#cbd5e1;margin-top:2px;">
                  Spot: ${fmtSpot(c.spot)} · TVP-BEER: ${fmtSpot(c.beerFairValue)}${
                    c.staticBeerFairValue != null
                      ? ` · Static: ${fmtSpot(c.staticBeerFairValue)}`
                      : ""
                  }
                </div>
              </div>`;
          },
        },
        xAxis: {
          type: "value",
          min: xMin,
          max: xMax,
          splitNumber: ctx.isNarrow ? 4 : 6,
          axisLine: SHARED_AXIS_LINE_STYLE,
          splitLine: SHARED_SPLIT_LINE_STYLE,
          axisLabel: {
            ...SHARED_AXIS_LABEL_STYLE,
            hideOverlap: true,
            formatter: (v: number) => `${v > 0 ? "+" : ""}${v}%`,
          },
        },
        yAxis: {
          type: "category",
          inverse: true,
          data: spectrumRows.map((r) =>
            ctx.isNarrow ? r.entry.currency : `${r.entry.currency} (${r.entry.countryIso})`,
          ),
          axisLine: SHARED_AXIS_LINE_STYLE,
          axisLabel: {
            ...SHARED_AXIS_LABEL_STYLE,
            interval: 0,
          },
        },
        series: [
          {
            type: "bar",
            barMaxWidth: 15,
            data: spectrumRows.map((r) => ({
              value: r.val,
              label: {
                show: true,
                position: r.val < 0 ? "left" : "right",
                formatter: `${r.val >= 0 ? "+" : ""}${r.val.toFixed(1)}%`,
                fontSize: 10,
                fontFamily: CHART_FONT_MONO,
                color:
                  r.entry.countryIso === activeCurrency?.countryIso ? "#67e8f9" : "#cbd5e1",
              },
              itemStyle: {
                color:
                  r.entry.countryIso === activeCurrency?.countryIso
                    ? "#22d3ee"
                    : r.val < 0
                      ? "rgba(52, 211, 153, 0.85)"
                      : "rgba(251, 113, 133, 0.85)",
                borderRadius: r.val >= 0 ? [0, 3, 3, 0] : [3, 0, 0, 3],
              },
            })),
            markLine: {
              silent: true,
              symbol: "none",
              lineStyle: { color: "#94a3b8", type: "dashed", width: 1.1 },
              label: { show: false },
              data: [{ xAxis: 0 }],
            },
          },
        ],
      };
    },
    [spectrumRows, activeCurrency?.countryIso],
  );

  // Explicit HTML legend items for the selected currency historical chart
  const historyLegendItems = useMemo<ChartLegendItem[]>(() => {
    if (!activeCurrency) return [];
    const h = activeCurrency.history;
    if (historyMode === "betas") {
      return [
        {
          name: "Real Yield β (% FX/+1pp)",
          shortLabel: "Real Yield β",
          color: "#22d3ee",
          kind: "line",
        },
        {
          name: "External Bal β (% FX/+1pp)",
          shortLabel: "Ext Bal β",
          color: "#fbbf24",
          kind: "line",
        },
        { name: "Commodity ToT β", shortLabel: "ToT β", color: "#34d399", kind: "line" },
        { name: "Productivity β", shortLabel: "Prod β", color: "#c084fc", kind: "dashed" },
      ];
    }
    if (historyMode === "misalignment") {
      const hasStaticMis = Boolean(
        h.staticBeerMisalignmentPct && h.staticBeerMisalignmentPct.length > 0,
      );
      return [
        {
          name: "TVP-BEER % Misalignment",
          shortLabel: "TVP-BEER %",
          color: "#22d3ee",
          kind: "line",
        },
        ...(hasStaticMis
          ? [
              {
                name: "Static BEER % (Fixed)",
                shortLabel: "Static %",
                color: "#c084fc",
                kind: "dashed" as const,
              },
            ]
          : []),
      ];
    }
    const hasStaticFv = Boolean(h.staticBeerFv && h.staticBeerFv.length > 0);
    return [
      { name: "Actual Spot", shortLabel: "Spot", color: "#f8fafc", kind: "line" },
      { name: "TVP-BEER Fair Value", shortLabel: "TVP-BEER", color: "#22d3ee", kind: "line" },
      ...(hasStaticFv
        ? [
            {
              name: "Static BEER (Fixed)",
              shortLabel: "Static BEER",
              color: "#c084fc",
              kind: "dashed" as const,
            },
          ]
        : []),
      { name: "Relative PPP", shortLabel: "Rel PPP", color: "#fbbf24", kind: "dotted" },
      {
        name: "±1σ TVP Band",
        shortLabel: "±1σ Band",
        color: "rgba(34, 211, 238, 0.35)",
        kind: "band",
      },
    ];
  }, [activeCurrency, historyMode]);

  const buildHistoryOption = useCallback(
    (ctx: ChartResponsiveCtx): EChartsOption => {
      if (!activeCurrency) return {};
      const h = activeCurrency.history;

      if (historyMode === "betas") {
        const betas = h.betas;
        const breakDt = activeCurrency.stability?.breakDate;
        const breakIdx = breakDt ? h.dates.indexOf(breakDt) : -1;
        const hasBreak = breakIdx >= 0;
        const breakNearRight = hasBreak && breakIdx > h.dates.length * 0.72;

        return {
          ...buildBaseChartLayout({
            left: ctx.isNarrow ? 4 : 12,
            right: ctx.isNarrow ? 6 : 16,
            top: ctx.isNarrow ? 12 : 24,
            bottom: 26,
          }),
          tooltip: {
            ...SHARED_TOOLTIP_STYLE,
            trigger: "axis",
          },
          xAxis: {
            type: "time",
            splitNumber: ctx.isNarrow ? 4 : 6,
            axisLine: SHARED_AXIS_LINE_STYLE,
            axisLabel: { ...SHARED_AXIS_LABEL_STYLE, hideOverlap: true },
          },
          yAxis: [
            {
              type: "value",
              name: ctx.isNarrow ? undefined : "% FX / +1pp",
              nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
              splitNumber: ctx.isNarrow ? 4 : 5,
              splitLine: SHARED_SPLIT_LINE_STYLE,
              axisLabel: {
                ...SHARED_AXIS_LABEL_STYLE,
                formatter: (v: number) => `${v.toFixed(1)}%`,
              },
            },
            {
              type: "value",
              name: ctx.isNarrow ? undefined : "Elasticity",
              nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
              splitNumber: ctx.isNarrow ? 4 : 5,
              splitLine: { show: false },
              axisLabel: {
                ...SHARED_AXIS_LABEL_STYLE,
                formatter: (v: number) => v.toFixed(ctx.isNarrow ? 1 : 2),
              },
            },
          ],
          series: [
            {
              name: "Real Yield β (% FX/+1pp)",
              type: "line",
              yAxisIndex: 0,
              data: pairTimeSeries(
                h.dates,
                (betas?.realRateDiff ?? []).map((v) =>
                  v !== null ? Number((v * 100).toFixed(2)) : null,
                ),
              ),
              smooth: 0.15,
              showSymbol: false,
              lineStyle: { color: "#22d3ee", width: 2.2 },
              itemStyle: { color: "#22d3ee" },
              markLine: hasBreak
                ? {
                    silent: true,
                    symbol: "none",
                    lineStyle: { color: "#fb7185", type: "dashed", width: 1.4 },
                    label: {
                      formatter: `Break ${breakDt}`,
                      color: "#fda4af",
                      fontSize: 10,
                      fontFamily: CHART_FONT_MONO,
                      position: breakNearRight ? "insideStartTop" : "insideEndTop",
                    },
                    data: [{ xAxis: toMonthTime(breakDt as string) }],
                  }
                : undefined,
            },
            {
              name: "External Bal β (% FX/+1pp)",
              type: "line",
              yAxisIndex: 0,
              data: pairTimeSeries(
                h.dates,
                (betas?.externalBalance ?? []).map((v) =>
                  v !== null ? Number((v * 100).toFixed(2)) : null,
                ),
              ),
              smooth: 0.15,
              showSymbol: false,
              lineStyle: { color: "#fbbf24", width: 1.8 },
              itemStyle: { color: "#fbbf24" },
            },
            {
              name: "Commodity ToT β",
              type: "line",
              yAxisIndex: 1,
              data: pairTimeSeries(h.dates, betas?.commodityTot),
              smooth: 0.15,
              showSymbol: false,
              lineStyle: { color: "#34d399", width: 2.0 },
              itemStyle: { color: "#34d399" },
            },
            {
              name: "Productivity β",
              type: "line",
              yAxisIndex: 1,
              data: pairTimeSeries(h.dates, betas?.productivity),
              smooth: 0.15,
              showSymbol: false,
              lineStyle: { color: "#c084fc", width: 2.0, type: "dashed" },
              itemStyle: { color: "#c084fc" },
            },
          ],
        };
      }

      if (historyMode === "misalignment") {
        const hasStaticMis = Boolean(
          h.staticBeerMisalignmentPct && h.staticBeerMisalignmentPct.length > 0,
        );
        return {
          ...buildBaseChartLayout({
            left: ctx.isNarrow ? 4 : 12,
            right: ctx.isNarrow ? 8 : 14,
            top: ctx.isNarrow ? 12 : 24,
            bottom: 26,
          }),
          tooltip: {
            ...SHARED_TOOLTIP_STYLE,
            trigger: "axis",
          },
          xAxis: {
            type: "time",
            splitNumber: ctx.isNarrow ? 4 : 6,
            axisLine: SHARED_AXIS_LINE_STYLE,
            axisLabel: { ...SHARED_AXIS_LABEL_STYLE, hideOverlap: true },
          },
          yAxis: {
            type: "value",
            name: ctx.isNarrow ? undefined : "% (+ Rich / - Cheap)",
            nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
            splitLine: SHARED_SPLIT_LINE_STYLE,
            axisLabel: {
              ...SHARED_AXIS_LABEL_STYLE,
              formatter: (v: number) => `${v > 0 ? "+" : ""}${v}%`,
            },
          },
          series: [
            {
              name: "TVP-BEER % Misalignment",
              type: "line",
              data: pairTimeSeries(h.dates, h.beerMisalignmentPct),
              smooth: 0.15,
              showSymbol: false,
              lineStyle: { color: "#22d3ee", width: 2.2 },
              itemStyle: { color: "#22d3ee" },
              areaStyle: { color: "rgba(34, 211, 238, 0.14)" },
              markLine: {
                silent: true,
                symbol: "none",
                lineStyle: { color: "#94a3b8", type: "dashed", width: 1.1 },
                label: {
                  show: true,
                  position: "insideEndTop",
                  color: "#94a3b8",
                  fontSize: 10,
                  fontFamily: CHART_FONT_MONO,
                  formatter: (p: { value?: unknown }) => {
                    const num = Number(p.value ?? 0);
                    return num === 0 ? "" : `${num > 0 ? "+" : ""}${num}%`;
                  },
                },
                data: [{ yAxis: 0 }, { yAxis: 10 }, { yAxis: -10 }],
              },
            },
            ...(hasStaticMis
              ? [
                  {
                    name: "Static BEER % (Fixed)",
                    type: "line" as const,
                    data: pairTimeSeries(h.dates, h.staticBeerMisalignmentPct),
                    smooth: 0.15,
                    showSymbol: false,
                    lineStyle: { color: "#c084fc", width: 1.6, type: "dashed" as const },
                    itemStyle: { color: "#c084fc" },
                  },
                ]
              : []),
          ],
        };
      }

      const bandBase = pairTimeSeries(h.dates, h.beerLower);
      const bandHeight = h.dates.map<[string, number | null]>((d, i) => {
        const u = h.beerUpper[i];
        const l = h.beerLower[i];
        if (u === null || l === null) return [toMonthTime(d), null];
        return [toMonthTime(d), Math.max(0, Number((u - l).toFixed(5)))];
      });
      const hasStaticFv = Boolean(h.staticBeerFv && h.staticBeerFv.length > 0);

      return {
        ...buildBaseChartLayout({
          left: ctx.isNarrow ? 4 : 12,
          right: ctx.isNarrow ? 8 : 14,
          top: ctx.isNarrow ? 12 : 24,
          bottom: 26,
        }),
        tooltip: {
          ...SHARED_TOOLTIP_STYLE,
          trigger: "axis",
        },
        xAxis: {
          type: "time",
          splitNumber: ctx.isNarrow ? 4 : 6,
          axisLine: SHARED_AXIS_LINE_STYLE,
          axisLabel: { ...SHARED_AXIS_LABEL_STYLE, hideOverlap: true },
        },
        yAxis: {
          type: "value",
          scale: true,
          name: ctx.isNarrow ? undefined : activeCurrency.pair,
          nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
          splitLine: SHARED_SPLIT_LINE_STYLE,
          axisLabel: SHARED_AXIS_LABEL_STYLE,
        },
        series: [
          {
            name: "_bandBase",
            type: "line",
            stack: "beerBand",
            data: bandBase,
            showSymbol: false,
            lineStyle: { opacity: 0 },
            silent: true,
            tooltip: { show: false },
          },
          {
            name: "±1σ TVP Band",
            type: "line",
            stack: "beerBand",
            data: bandHeight,
            showSymbol: false,
            lineStyle: { opacity: 0 },
            areaStyle: { color: "rgba(34, 211, 238, 0.18)" },
            silent: true,
            tooltip: { show: false },
          },
          {
            name: "Actual Spot",
            type: "line",
            data: pairTimeSeries(h.dates, h.spot),
            showSymbol: false,
            lineStyle: { color: "#f8fafc", width: 2.4 },
            itemStyle: { color: "#f8fafc" },
            emphasis: { focus: "series" },
          },
          {
            name: "TVP-BEER Fair Value",
            type: "line",
            data: pairTimeSeries(h.dates, h.beerFv),
            showSymbol: false,
            lineStyle: { color: "#22d3ee", width: 2.3 },
            itemStyle: { color: "#22d3ee" },
            emphasis: { focus: "series" },
          },
          ...(hasStaticFv
            ? [
                {
                  name: "Static BEER (Fixed)",
                  type: "line" as const,
                  data: pairTimeSeries(h.dates, h.staticBeerFv),
                  showSymbol: false,
                  lineStyle: { color: "#c084fc", width: 1.7, type: "dashed" as const },
                  itemStyle: { color: "#c084fc" },
                  emphasis: { focus: "series" as const },
                },
              ]
            : []),
          {
            name: "Relative PPP",
            type: "line",
            data: pairTimeSeries(h.dates, h.pppFv),
            showSymbol: false,
            lineStyle: { color: "#fbbf24", width: 1.5, type: "dotted" },
            itemStyle: { color: "#fbbf24" },
            emphasis: { focus: "series" },
          },
        ],
      };
    },
    [activeCurrency, historyMode],
  );

  if (!shard || currencies.length === 0) {
    return (
      <Card className="text-xs text-slate-300">
        No FX valuation shard published yet. Run{" "}
        <code className="text-cyan-300">uv run econwatch fx run</code> followed by{" "}
        <code className="text-cyan-300">uv run econwatch publish --r2</code>.
      </Card>
    );
  }

  const toggleSort = (col: Exclude<FxSortCol, "order">) => {
    if (sortCol === col) {
      setSortAsc((prev) => !prev);
    } else {
      setSortCol(col);
      setSortAsc(true);
    }
  };

  const s = shard.summary;

  return (
    <section className="space-y-4">
      {/* Top KPI Summary Strip (unified Card so pair + % stack cleanly at 320px without line-break bleed) */}
      <Card>
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <div className="min-w-0">
            <div className="truncate text-[11px] font-medium text-slate-400">
              Cheapest G10 (BEER)
            </div>
            {s.mostUndervaluedG10 ? (
              <div className="mt-0.5 flex flex-col gap-0.5 sm:flex-row sm:items-baseline sm:justify-between sm:gap-2">
                <span className="truncate font-mono text-sm font-bold text-white sm:text-base">
                  {s.mostUndervaluedG10.pair}
                </span>
                <span className="inline-flex items-center font-mono text-sm font-bold text-emerald-300 sm:text-base">
                  <ArrowDownRight className="mr-0.5 h-3.5 w-3.5 shrink-0" />
                  {fmtPct(s.mostUndervaluedG10.beerPct)}
                </span>
              </div>
            ) : (
              <div className="mt-1 font-mono text-base text-slate-400">—</div>
            )}
          </div>

          <div className="min-w-0">
            <div className="truncate text-[11px] font-medium text-slate-400">
              Richest G10 (BEER)
            </div>
            {s.mostOvervaluedG10 ? (
              <div className="mt-0.5 flex flex-col gap-0.5 sm:flex-row sm:items-baseline sm:justify-between sm:gap-2">
                <span className="truncate font-mono text-sm font-bold text-white sm:text-base">
                  {s.mostOvervaluedG10.pair}
                </span>
                <span className="inline-flex items-center font-mono text-sm font-bold text-rose-300 sm:text-base">
                  <ArrowUpRight className="mr-0.5 h-3.5 w-3.5 shrink-0" />
                  {fmtPct(s.mostOvervaluedG10.beerPct)}
                </span>
              </div>
            ) : (
              <div className="mt-1 font-mono text-base text-slate-400">—</div>
            )}
          </div>

          <div className="min-w-0">
            <div className="truncate text-[11px] font-medium text-slate-400">
              Broad USD (REER/BEER)
            </div>
            <div className="mt-0.5 flex flex-col gap-0.5 sm:flex-row sm:items-baseline sm:justify-between sm:gap-2">
              <span className="truncate font-mono text-sm font-bold text-white sm:text-base">
                {s.broadUsdReer !== null ? `REER ${s.broadUsdReer.toFixed(1)}` : "—"}
              </span>
              <span
                className={`font-mono text-sm font-bold sm:text-base ${misColorClass(s.broadUsdBeerPct)}`}
              >
                {fmtPct(s.broadUsdBeerPct)}
              </span>
            </div>
          </div>

          <div className="min-w-0">
            <div className="flex items-center justify-between gap-1 text-[11px] font-medium text-slate-400">
              <span className="truncate">FX Universe</span>
              <button
                type="button"
                onClick={() => exportFxCsv(filteredCurrencies)}
                className="inline-flex shrink-0 items-center gap-1 rounded border border-slate-700 bg-slate-800 px-1.5 py-0.5 text-[11px] text-cyan-200 hover:bg-slate-700"
              >
                <Download className="h-3 w-3" /> CSV
              </button>
            </div>
            <div className="mt-0.5 font-mono text-sm font-bold text-white sm:text-base">
              {shard.currenciesCount}{" "}
              <span className="font-sans text-[11px] font-normal text-slate-300">
                ({s.g10FloatCount} G10 · {s.emFloatCount} EM · {s.managedCount} Peg)
              </span>
            </div>
          </div>
        </div>
      </Card>

      {/* Live Commodity Benchmarks Strip */}
      {commodities.length > 0 && (
        <Card className="space-y-2">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold tracking-wider text-slate-300 uppercase">
            <Coins className="h-3.5 w-3.5 shrink-0 text-amber-400" />
            <span>Commodity Terms-of-Trade Benchmarks (USD)</span>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {commodities.map((cm) => (
              <div
                key={cm.code}
                className="flex min-w-0 flex-wrap items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-950/75 px-2.5 py-1 text-[11px]"
              >
                <span className="font-medium text-slate-200">{cm.label}</span>
                <span className="font-mono font-semibold text-white">{fmtSpot(cm.latestValue)}</span>
                {cm.yoyPct !== null && (
                  <span
                    className={`font-mono ${
                      cm.yoyPct >= 0 ? "text-emerald-300" : "text-rose-300"
                    }`}
                  >
                    {fmtPct(cm.yoyPct, 1)}
                  </span>
                )}
              </div>
            ))}
          </div>
        </Card>
      )}

      {/* Ranked Horizontal Diverging Cross-Currency Valuation Spectrum */}
      <Card className="space-y-3">
        <div className="grid min-w-0 grid-cols-1 gap-2 lg:flex lg:flex-wrap lg:items-center lg:justify-between">
          <Segmented
            options={[
              {
                value: "ALL",
                shortLabel: `All (${currencies.length})`,
                label: `All (${currencies.length})`,
              },
              {
                value: "G10_FLOAT",
                shortLabel: `G10 (${s.g10FloatCount})`,
                label: `G10 Float (${s.g10FloatCount})`,
              },
              {
                value: "EM_FLOAT",
                shortLabel: `EM (${s.emFloatCount})`,
                label: `Liquid EM (${s.emFloatCount})`,
              },
              {
                value: "MANAGED_OR_PEG",
                shortLabel: `Peg (${s.managedCount})`,
                label: `Managed/Peg (${s.managedCount})`,
              },
            ]}
            value={regimeFilter}
            onChange={setRegimeFilter}
            ariaLabel="FX regime filter"
            className="w-full lg:w-auto"
          />

          <Segmented
            options={LENS_OPTIONS}
            value={lens}
            onChange={setLens}
            accent="indigo"
            ariaLabel="Valuation model lens"
            className="w-full lg:w-auto"
          />
        </div>

        <ChartShell
          title={`Cross-Currency Valuation Spectrum — ${
            lens === "beer"
              ? "Kalman TVP-BEER"
              : lens === "static_beer"
                ? "Fixed-Anchor Static DOLS BEER"
                : lens === "stfv"
                  ? "Short-Term Financial Fair Value (STFV)"
                  : lens === "bs_ppp"
                    ? "Balassa–Samuelson Productivity-Adjusted PPP"
                    : "BIS Broad Trade-Weighted REER vs. TVP-BEER"
          }`}
          subtitle="% vs Fair Value (Green/Left = Undervalued Cheap · Red/Right = Overvalued Rich · Tap any bar to inspect pair below)"
          option={buildSpectrumOption}
          height={spectrumHeight}
          fixedHeight
          hideLegend
          onDataClick={(params) => {
            const idx = (params as { dataIndex?: number })?.dataIndex;
            if (idx !== undefined && spectrumRows[idx]) {
              setSelectedIso(spectrumRows[idx].entry.countryIso);
              revealDetail();
            }
          }}
        />
      </Card>

      {/* Selected Currency Deep-Dive + Fundamental Driver Inspector */}
      {activeCurrency && (
        <div
          ref={detailRef}
          className="grid min-w-0 scroll-mt-[calc(var(--header-h)+12px)] grid-cols-1 gap-4 xl:grid-cols-12"
        >
          <Card className="space-y-3 xl:col-span-8">
            <div className="grid min-w-0 grid-cols-1 gap-2 lg:flex lg:flex-wrap lg:items-center lg:justify-between">
              <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                <select
                  aria-label="Select currency pair"
                  value={activeCurrency.countryIso}
                  onChange={(e) => setSelectedIso(e.target.value)}
                  className="min-h-8 w-full min-w-0 truncate rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs font-semibold text-white sm:w-auto sm:max-w-[20rem]"
                >
                  {currencies.map((c) => (
                    <option key={c.countryIso} value={c.countryIso}>
                      {c.pair} — {c.countryName} ({fmtPct(c.beerMisalignmentPct)} BEER)
                    </option>
                  ))}
                </select>
                <span
                  className={`rounded border px-2 py-0.5 font-mono text-[11px] font-semibold ${signalBadgeClass(activeCurrency.signal)}`}
                >
                  {activeCurrency.signal}
                </span>
                {activeCurrency.cpiAsOf && (
                  <span
                    className={`rounded border px-2 py-0.5 font-mono text-[11px] ${
                      activeCurrency.stale
                        ? "border-amber-500/50 bg-amber-500/15 text-amber-200"
                        : "border-slate-700 bg-slate-800/80 text-slate-300"
                    }`}
                  >
                    CPI {activeCurrency.cpiAsOf}
                  </span>
                )}
              </div>

              <Segmented
                options={HISTORY_MODE_OPTIONS}
                value={historyMode}
                onChange={setHistoryMode}
                ariaLabel="Historical chart mode"
                className="w-full lg:w-auto"
              />
            </div>

            <ChartShell
              title={`${activeCurrency.pair} (${activeCurrency.countryName}) — ${
                historyMode === "levels"
                  ? "Spot vs. Kalman TVP-BEER, Static BEER & PPP"
                  : historyMode === "misalignment"
                    ? "Historical TVP-BEER vs. Static BEER (%)"
                    : "Kalman Time-Varying Factor Elasticities"
              }`}
              subtitle={`As of ${activeCurrency.asOfDate} · Spot ${fmtSpot(activeCurrency.spot)} · TVP ${fmtSpot(activeCurrency.beerFairValue)} (${fmtPct(activeCurrency.beerMisalignmentPct)})${activeCurrency.staticBeerFairValue != null ? ` · Static ${fmtSpot(activeCurrency.staticBeerFairValue)} (${fmtPct(activeCurrency.staticBeerMisalignmentPct)})` : ""}`}
              legendItems={historyLegendItems}
              option={buildHistoryOption}
              height={370}
            />
          </Card>

          {/* Right Side Attribution & Diagnostics (Flattened with CardSections, zero card-in-card chrome) */}
          <Card className="space-y-3 xl:col-span-4">
            <div className="flex items-center justify-between gap-2">
              <h3 className="flex items-center gap-1.5 text-xs font-semibold tracking-wider text-slate-100 uppercase">
                <Scale className="h-3.5 w-3.5 shrink-0 text-cyan-400" />
                <span>Fair Value Diagnostics</span>
              </h3>
              <span className="font-mono text-xs font-semibold text-cyan-300">
                {activeCurrency.pair}
              </span>
            </div>

            {/* 4-Model Scorecard (flattened inside CardSection) */}
            <CardSection>
              <div className="grid grid-cols-2 gap-x-3 gap-y-2.5 text-[11px]">
                <div className="min-w-0">
                  <div className="font-medium text-cyan-200">TVP-BEER (Kalman)</div>
                  <div className="mt-0.5 font-mono text-sm font-bold text-white">
                    {fmtSpot(activeCurrency.beerFairValue)}{" "}
                    <span
                      className={`text-xs ${misColorClass(activeCurrency.beerMisalignmentPct)}`}
                    >
                      ({fmtPct(activeCurrency.beerMisalignmentPct)})
                    </span>
                  </div>
                  {activeCurrency.staticBeerFairValue != null && (
                    <div className="mt-0.5 font-mono text-[11px] text-slate-300">
                      Static: {fmtSpot(activeCurrency.staticBeerFairValue)} (
                      {fmtPct(activeCurrency.staticBeerMisalignmentPct)})
                    </div>
                  )}
                </div>
                <div className="min-w-0">
                  <div className="text-slate-400">STFV (Tactical)</div>
                  <div className="mt-0.5 font-mono text-sm font-bold text-white">
                    {fmtSpot(activeCurrency.stfvFairValue)}{" "}
                    <span
                      className={`text-xs ${misColorClass(activeCurrency.stfvMisalignmentPct)}`}
                    >
                      ({fmtPct(activeCurrency.stfvMisalignmentPct)})
                    </span>
                  </div>
                </div>
                <div className="min-w-0">
                  <div className="text-slate-400">BS-PPP (Long-Run)</div>
                  <div className="mt-0.5 font-mono text-sm font-bold text-white">
                    {fmtSpot(activeCurrency.bsPppFairValue)}{" "}
                    <span
                      className={`text-xs ${misColorClass(activeCurrency.bsPppMisalignmentPct)}`}
                    >
                      ({fmtPct(activeCurrency.bsPppMisalignmentPct)})
                    </span>
                  </div>
                </div>
                <div className="min-w-0">
                  <div className="text-slate-400">BIS Broad REER</div>
                  <div className="mt-0.5 font-mono text-sm font-bold text-white">
                    {activeCurrency.reerLatest !== null ? activeCurrency.reerLatest.toFixed(1) : "—"}{" "}
                    <span
                      className={`text-xs ${misColorClass(activeCurrency.reerBeerMisalignmentPct)}`}
                    >
                      ({fmtPct(activeCurrency.reerBeerMisalignmentPct)})
                    </span>
                  </div>
                </div>
              </div>
            </CardSection>

            {/* BEER Fundamental Contributions */}
            <CardSection className="space-y-2">
              <div className="flex items-center justify-between gap-2 text-[11px]">
                <span className="flex items-center gap-1 font-semibold text-cyan-200">
                  <Sparkles className="h-3.5 w-3.5 shrink-0 text-cyan-400" />
                  <span>TVP-BEER Equilibrium Drivers</span>
                </span>
                <span className="font-mono text-slate-300">
                  R² {activeCurrency.beerDiagnostics.r2?.toFixed(2) ?? "—"}
                </span>
              </div>
              <div className="space-y-1.5">
                {Object.entries(activeCurrency.beerDriversPct)
                  .filter(
                    (entry): entry is [string, number] =>
                      entry[1] !== null && entry[1] !== undefined,
                  )
                  .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
                  .map(([k, val]) => {
                    const pos = val >= 0;
                    const barPct = Math.min(
                      100,
                      Math.max(5, Math.round((Math.abs(val) / 20) * 100)),
                    );
                    const isDrift = k === "regimeDrift";
                    return (
                      <div key={k} className="space-y-0.5 text-[11px]">
                        <div className="flex min-w-0 justify-between gap-2">
                          <span
                            className={`min-w-0 truncate ${
                              isDrift ? "text-amber-200" : "text-slate-200"
                            }`}
                          >
                            {BEER_DRIVER_LABELS[k] ?? k}
                          </span>
                          <span
                            className={`shrink-0 font-mono font-semibold ${
                              isDrift
                                ? "text-amber-200"
                                : pos
                                  ? "text-emerald-300"
                                  : "text-rose-300"
                            }`}
                          >
                            {fmtPct(val, 1)}
                          </span>
                        </div>
                        <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-950">
                          <div
                            className={`h-full rounded-full ${
                              isDrift ? "bg-amber-400" : pos ? "bg-emerald-400" : "bg-rose-400"
                            }`}
                            style={{ width: `${barPct}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
              </div>
              <div className="grid grid-cols-1 gap-x-3 gap-y-1 pt-1 font-mono text-[11px] text-slate-300 min-[380px]:grid-cols-2">
                <div>
                  Half-Life:{" "}
                  <span className="text-white">
                    {activeCurrency.beerDiagnostics.halfLifeQuarters !== null
                      ? `${activeCurrency.beerDiagnostics.halfLifeQuarters}Q`
                      : "Non-MR"}
                  </span>
                </div>
                <div>
                  BEER Z:{" "}
                  <span
                    className={activeCurrency.beerZscore !== null ? "text-white" : "text-slate-500"}
                  >
                    {activeCurrency.beerZscore !== null
                      ? `${activeCurrency.beerZscore >= 0 ? "+" : ""}${activeCurrency.beerZscore.toFixed(2)}σ`
                      : "— (Low Conf.)"}
                  </span>
                </div>
                <div>
                  Rate Basis: <span className="text-white">{activeCurrency.rateBasis}</span>
                </div>
                <div>
                  Real Diff:{" "}
                  <span className="text-white">
                    {activeCurrency.realRateDiffPct !== null
                      ? `${activeCurrency.realRateDiffPct >= 0 ? "+" : ""}${activeCurrency.realRateDiffPct.toFixed(2)}pp`
                      : "—"}
                  </span>
                </div>
                <div>
                  ADF t-stat:{" "}
                  <span className="text-cyan-200">
                    {activeCurrency.beerDiagnostics.adfTstat != null
                      ? `${activeCurrency.beerDiagnostics.adfTstat.toFixed(2)}`
                      : "—"}
                  </span>
                </div>
                <div>
                  Confidence:{" "}
                  <span className="text-white">{activeCurrency.modelConfidence ?? "—"}</span>
                </div>
              </div>
            </CardSection>

            {/* Parameter Stability & Structural Break Diagnostics */}
            {activeCurrency.stability && (
              <CardSection className="space-y-1.5 text-[11px]">
                <div className="flex flex-wrap items-center justify-between gap-1.5">
                  <span className="flex items-center gap-1 font-semibold text-slate-100">
                    <Activity className="h-3.5 w-3.5 shrink-0 text-amber-400" />
                    <span>Parameter Stability (Sup-F)</span>
                  </span>
                  <span
                    className={`rounded border px-1.5 py-0.5 font-mono text-[11px] font-semibold ${stabilityBadgeClass(activeCurrency.stability.regimeStatus)}`}
                  >
                    {activeCurrency.stability.regimeStatus}
                  </span>
                </div>
                <div className="grid grid-cols-1 gap-x-3 gap-y-1 font-mono text-[11px] text-slate-300 min-[380px]:grid-cols-2">
                  <div>
                    Break:{" "}
                    <span className="text-white">{activeCurrency.stability.breakDate ?? "—"}</span>
                  </div>
                  <div>
                    Level Shift:{" "}
                    <span className={misColorClass(activeCurrency.stability.interceptShiftPct)}>
                      {fmtPct(activeCurrency.stability.interceptShiftPct, 1)}
                    </span>
                  </div>
                  <div>
                    Sup-F (p):{" "}
                    <span className="text-white">
                      {activeCurrency.stability.supF !== null
                        ? `${activeCurrency.stability.supF.toFixed(1)}${
                            activeCurrency.stability.pValue != null
                              ? ` (${activeCurrency.stability.pValue.toFixed(2)})`
                              : ""
                          }`
                        : "—"}
                    </span>
                  </div>
                  <div>
                    Static R²:{" "}
                    <span className="text-slate-200">
                      {activeCurrency.beerDiagnostics.staticR2?.toFixed(2) ?? "—"}
                    </span>
                  </div>
                </div>
              </CardSection>
            )}

            {/* STFV 3M Tactical Drivers */}
            {activeCurrency.stfvDrivers3mPct && (
              <CardSection className="space-y-1.5 text-[11px]">
                <div className="flex flex-wrap items-center justify-between gap-1.5">
                  <span className="font-semibold text-indigo-200">STFV 3M Tactical Shift</span>
                  <span className="font-mono text-slate-300">
                    Z={activeCurrency.stfvZscore?.toFixed(2)}σ · R²=
                    {activeCurrency.stfvR2?.toFixed(2)}
                  </span>
                </div>
                <div className="grid grid-cols-1 gap-x-3 gap-y-1 min-[380px]:grid-cols-2">
                  {Object.entries(activeCurrency.stfvDrivers3mPct).map(([k, v]) => (
                    <div key={k} className="flex min-w-0 justify-between gap-1">
                      <span className="truncate text-slate-300">{STFV_DRIVER_LABELS[k] ?? k}</span>
                      <span
                        className={`shrink-0 font-mono font-medium ${
                          v >= 0 ? "text-emerald-300" : "text-rose-300"
                        }`}
                      >
                        {fmtPct(v, 1)}
                      </span>
                    </div>
                  ))}
                </div>
              </CardSection>
            )}

            {/* Country Commodity Terms-of-Trade Weights */}
            {activeCurrency.commodityBasket.length > 0 && (
              <CardSection className="space-y-1.5 text-[11px]">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-amber-200">Commodity ToT Basket</span>
                  <span className="font-mono text-slate-300">
                    1Y ToT: {fmtPct(activeCurrency.commodityTot1yPct, 1)}
                  </span>
                </div>
                <div className="flex flex-wrap gap-1">
                  {activeCurrency.commodityBasket.map((b) => (
                    <span
                      key={b.code}
                      className={`rounded px-1.5 py-0.5 font-mono text-[11px] ${
                        b.weight >= 0
                          ? "bg-emerald-500/15 text-emerald-200"
                          : "bg-rose-500/15 text-rose-200"
                      }`}
                    >
                      {b.label} {b.weight >= 0 ? "+" : ""}
                      {Math.round(b.weight * 100)}%
                    </span>
                  ))}
                </div>
              </CardSection>
            )}
          </Card>
        </div>
      )}

      {/* Table #10: Zero-Scroll Global FX Fair Value Matrix (4 Lenses + All @ 2xl + InlineDetailRow) */}
      <Card className="space-y-3">
        <div className="space-y-2">
          <div className="flex min-w-0 flex-wrap items-start justify-between gap-2">
            <div className="min-w-0">
              <h3 className="text-sm font-semibold text-white">
                Global FX Fair Value Matrix ({filteredCurrencies.length} Currencies)
              </h3>
              <p className="mt-0.5 text-[11px] text-slate-300">
                <span className="text-emerald-300">Negative % = Undervalued (Cheap)</span> ·{" "}
                <span className="text-rose-300">Positive % = Overvalued (Rich)</span>. Tap any row
                to expand all 13 metrics or jump to its chart.
              </p>
            </div>
          </div>

          <div className="flex min-w-0 flex-col gap-2 sm:flex-row sm:flex-wrap sm:items-center sm:justify-between">
            <LensSwitcherBar
              lenses={FX_TABLE_LENSES}
              activeLens={tableLens}
              onChange={setTableLens}
              allLens={{ id: "all", label: "All (13)", minScreen: "xl" }}
            />

            <MobileSortSelect
              options={FX_SORT_OPTIONS}
              sortId={sortCol}
              desc={!sortAsc}
              onChange={(id, desc) => {
                setSortCol(id as FxSortCol);
                setSortAsc(!desc);
              }}
            />
          </div>
        </div>

        <CardBleed className="border-t border-slate-800">
          <table className="w-full table-fixed text-left text-xs">
            <thead className="border-b border-slate-700 bg-slate-900 text-[11px] text-slate-300">
              {tableLens === "beer_core" && (
                <tr>
                  <th className="w-[34%] px-2.5 py-2 md:px-4">Pair / Signal</th>
                  <th className="w-[22%] px-1.5 py-2 text-right">Spot</th>
                  <th className="w-[22%] px-1.5 py-2 text-right text-cyan-200">TVP FV</th>
                  <th
                    onClick={() => toggleSort("beer")}
                    className="w-[22%] cursor-pointer px-2.5 py-2 text-right select-none hover:text-cyan-300 md:px-4"
                  >
                    TVP %{sortCol === "beer" ? (sortAsc ? " ▲" : " ▼") : ""}
                  </th>
                </tr>
              )}

              {tableLens === "models" && (
                <tr>
                  <th className="w-[22%] px-2 py-2 md:px-4">Pair</th>
                  <th
                    onClick={() => toggleSort("beer")}
                    className="w-[19.5%] cursor-pointer px-1 py-2 text-right select-none hover:text-cyan-300"
                  >
                    TVP %
                  </th>
                  <th
                    onClick={() => toggleSort("static_beer")}
                    className="w-[19.5%] cursor-pointer px-1 py-2 text-right select-none hover:text-cyan-300"
                  >
                    Stat %
                  </th>
                  <th
                    onClick={() => toggleSort("bs_ppp")}
                    className="w-[19.5%] cursor-pointer px-1 py-2 text-right select-none hover:text-cyan-300"
                  >
                    PPP %
                  </th>
                  <th
                    onClick={() => toggleSort("reer")}
                    className="w-[19.5%] cursor-pointer px-1 pr-2 py-2 text-right select-none hover:text-cyan-300 md:pr-4"
                  >
                    REER %
                  </th>
                </tr>
              )}

              {tableLens === "tactical" && (
                <tr>
                  <th className="w-[30%] px-2.5 py-2 md:px-4">Pair</th>
                  <th className="w-[22%] px-1.5 py-2 text-right">STFV FV</th>
                  <th
                    onClick={() => toggleSort("stfv")}
                    className="w-[26%] cursor-pointer px-1.5 py-2 text-right select-none hover:text-cyan-300"
                  >
                    STFV % (Z)
                  </th>
                  <th
                    onClick={() => toggleSort("reer")}
                    className="w-[22%] cursor-pointer px-2.5 py-2 text-right select-none hover:text-cyan-300 md:px-4"
                  >
                    REER %
                  </th>
                </tr>
              )}

              {tableLens === "drivers" && (
                <tr>
                  <th className="w-[30%] px-2.5 py-2 md:px-4">Pair</th>
                  <th className="w-[20%] px-1 py-2 text-right">Real Δ</th>
                  <th className="w-[20%] px-1 py-2 text-right">ToT 1Y</th>
                  <th className="w-[30%] px-2.5 py-2 text-right md:px-4">HL / Signal</th>
                </tr>
              )}

              {tableLens === "all" && (
                <tr>
                  <th className="w-[14%] px-3 py-2">Pair / Economy</th>
                  <th className="w-[6.5%] px-1.5 py-2 text-right">Spot</th>
                  <th className="w-[7%] px-1.5 py-2 text-right text-cyan-200">TVP FV</th>
                  <th
                    onClick={() => toggleSort("beer")}
                    className="w-[6.5%] cursor-pointer px-1.5 py-2 text-right select-none hover:text-cyan-300"
                  >
                    TVP %
                  </th>
                  <th
                    onClick={() => toggleSort("static_beer")}
                    className="w-[6.5%] cursor-pointer px-1.5 py-2 text-right select-none hover:text-cyan-300"
                  >
                    Static %
                  </th>
                  <th className="w-[6.5%] px-1.5 py-2 text-right">STFV FV</th>
                  <th
                    onClick={() => toggleSort("stfv")}
                    className="w-[9.5%] cursor-pointer px-1.5 py-2 text-right select-none hover:text-cyan-300"
                  >
                    STFV % (Z)
                  </th>
                  <th
                    onClick={() => toggleSort("bs_ppp")}
                    className="w-[7%] cursor-pointer px-1.5 py-2 text-right select-none hover:text-cyan-300"
                  >
                    BS-PPP %
                  </th>
                  <th
                    onClick={() => toggleSort("reer")}
                    className="w-[7.5%] cursor-pointer px-1.5 py-2 text-right select-none hover:text-cyan-300"
                  >
                    REER %
                  </th>
                  <th className="w-[6.5%] px-1.5 py-2 text-right">Real Δ</th>
                  <th className="w-[6.5%] px-1.5 py-2 text-right">ToT 1Y</th>
                  <th className="w-[5.5%] px-1.5 py-2 text-right">HL</th>
                  <th className="w-[10.5%] px-3 py-2 text-right">Signal</th>
                </tr>
              )}
            </thead>

            <tbody className="divide-y divide-slate-800/70 font-mono">
              {filteredCurrencies.map((c) => {
                const isSel = activeCurrency?.countryIso === c.countryIso;
                const isExpanded = expandedFxIso === c.countryIso;
                const colCount =
                  tableLens === "all" ? 13 : tableLens === "models" ? 5 : 4;

                return (
                  <Fragment key={c.countryIso}>
                    <tr
                      tabIndex={0}
                      onClick={() => {
                        setSelectedIso(c.countryIso);
                        setExpandedFxIso((prev) =>
                          prev === c.countryIso ? null : c.countryIso,
                        );
                      }}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          setSelectedIso(c.countryIso);
                          setExpandedFxIso((prev) =>
                            prev === c.countryIso ? null : c.countryIso,
                          );
                        }
                      }}
                      className={`cursor-pointer transition hover:bg-slate-800/65 focus:bg-slate-800/65 focus:outline-none ${
                        isSel || isExpanded
                          ? "bg-cyan-500/12 ring-1 ring-inset ring-cyan-500/35"
                          : ""
                      }`}
                    >
                      <td className="px-2 py-2 md:px-4">
                        <div className="truncate">
                          <span className="font-semibold text-white">
                            {tableLens === "models" ? (
                              <>
                                <span className="sm:hidden">{c.currency}</span>
                                <span className="hidden sm:inline">{c.pair}</span>
                              </>
                            ) : (
                              c.pair
                            )}
                          </span>
                          <span className="hidden font-sans text-slate-300 sm:inline">
                            {" "}
                            · {c.countryName}
                          </span>
                        </div>
                        {tableLens === "beer_core" && (
                          <span
                            className={`mt-0.5 inline-block rounded border px-1 py-0.5 text-[11px] font-medium ${signalBadgeClass(c.signal)}`}
                          >
                            {shortSignalText(c.signal)}
                          </span>
                        )}
                      </td>

                      {tableLens === "beer_core" && (
                        <>
                          <td className="truncate px-1.5 py-2 text-right text-slate-100">
                            {fmtSpot(c.spot)}
                          </td>
                          <td className="truncate px-1.5 py-2 text-right font-medium text-cyan-200">
                            {fmtSpot(c.beerFairValue)}
                          </td>
                          <td
                            className={`truncate px-2.5 py-2 text-right md:px-4 ${misColorClass(c.beerMisalignmentPct)}`}
                          >
                            {fmtPct(c.beerMisalignmentPct)}
                          </td>
                        </>
                      )}

                      {tableLens === "models" && (
                        <>
                          <td
                            className={`px-1 py-2 text-right ${misColorClass(c.beerMisalignmentPct)}`}
                          >
                            {fmtPct(c.beerMisalignmentPct)}
                          </td>
                          <td
                            className={`px-1 py-2 text-right ${misColorClass(c.staticBeerMisalignmentPct)}`}
                          >
                            {fmtPct(c.staticBeerMisalignmentPct)}
                          </td>
                          <td
                            className={`px-1 py-2 text-right ${misColorClass(c.bsPppMisalignmentPct)}`}
                          >
                            {fmtPct(c.bsPppMisalignmentPct)}
                          </td>
                          <td
                            className={`px-1 pr-2 py-2 text-right md:pr-4 ${misColorClass(c.reerBeerMisalignmentPct)}`}
                          >
                            {fmtPct(c.reerBeerMisalignmentPct)}
                          </td>
                        </>
                      )}

                      {tableLens === "tactical" && (
                        <>
                          <td className="truncate px-1.5 py-2 text-right text-slate-200">
                            {fmtSpot(c.stfvFairValue)}
                          </td>
                          <td className="px-1.5 py-2 text-right">
                            <div className={`truncate ${misColorClass(c.stfvMisalignmentPct)}`}>
                              {fmtPct(c.stfvMisalignmentPct)}
                            </div>
                            {c.stfvZscore !== null && (
                              <div className="text-[11px] text-slate-400">
                                {c.stfvZscore >= 0 ? "+" : ""}
                                {c.stfvZscore.toFixed(1)}σ
                              </div>
                            )}
                          </td>
                          <td
                            className={`truncate px-2.5 py-2 text-right md:px-4 ${misColorClass(c.reerBeerMisalignmentPct)}`}
                          >
                            {fmtPct(c.reerBeerMisalignmentPct)}
                          </td>
                        </>
                      )}

                      {tableLens === "drivers" && (
                        <>
                          <td className="truncate px-1 py-2 text-right text-slate-200">
                            {c.realRateDiffPct !== null
                              ? `${c.realRateDiffPct >= 0 ? "+" : ""}${c.realRateDiffPct.toFixed(1)}pp`
                              : "—"}
                          </td>
                          <td
                            className={`truncate px-1 py-2 text-right ${
                              (c.commodityTot1yPct ?? 0) >= 0
                                ? "text-emerald-300"
                                : "text-rose-300"
                            }`}
                          >
                            {fmtPct(c.commodityTot1yPct, 1)}
                          </td>
                          <td className="px-2.5 py-2 text-right md:px-4">
                            <div className="text-slate-200">
                              {c.beerDiagnostics.halfLifeQuarters !== null
                                ? `${c.beerDiagnostics.halfLifeQuarters}Q`
                                : "—"}
                            </div>
                            <span
                              className={`mt-0.5 inline-block rounded border px-1 py-0.5 text-[11px] font-medium ${signalBadgeClass(c.signal)}`}
                            >
                              {shortSignalText(c.signal)}
                            </span>
                          </td>
                        </>
                      )}

                      {tableLens === "all" && (
                        <>
                          <td className="truncate px-1.5 py-2 text-right text-slate-100">
                            {fmtSpot(c.spot)}
                          </td>
                          <td className="truncate px-1.5 py-2 text-right font-medium text-cyan-200">
                            {fmtSpot(c.beerFairValue)}
                          </td>
                          <td
                            className={`truncate px-1.5 py-2 text-right ${misColorClass(c.beerMisalignmentPct)}`}
                          >
                            {fmtPct(c.beerMisalignmentPct)}
                          </td>
                          <td
                            className={`truncate px-1.5 py-2 text-right ${misColorClass(c.staticBeerMisalignmentPct)}`}
                          >
                            {fmtPct(c.staticBeerMisalignmentPct)}
                          </td>
                          <td className="truncate px-1.5 py-2 text-right text-slate-200">
                            {fmtSpot(c.stfvFairValue)}
                          </td>
                          <td className="truncate px-1.5 py-2 text-right">
                            <span className={misColorClass(c.stfvMisalignmentPct)}>
                              {fmtPct(c.stfvMisalignmentPct)}
                            </span>
                            {c.stfvZscore !== null && (
                              <span className="ml-1 text-[11px] text-slate-400">
                                ({c.stfvZscore >= 0 ? "+" : ""}
                                {c.stfvZscore.toFixed(1)}σ)
                              </span>
                            )}
                          </td>
                          <td
                            className={`truncate px-1.5 py-2 text-right ${misColorClass(c.bsPppMisalignmentPct)}`}
                          >
                            {fmtPct(c.bsPppMisalignmentPct)}
                          </td>
                          <td
                            className={`truncate px-1.5 py-2 text-right ${misColorClass(c.reerBeerMisalignmentPct)}`}
                          >
                            {fmtPct(c.reerBeerMisalignmentPct)}
                          </td>
                          <td className="truncate px-1.5 py-2 text-right text-slate-200">
                            {c.realRateDiffPct !== null
                              ? `${c.realRateDiffPct >= 0 ? "+" : ""}${c.realRateDiffPct.toFixed(1)}pp`
                              : "—"}
                          </td>
                          <td
                            className={`truncate px-1.5 py-2 text-right ${
                              (c.commodityTot1yPct ?? 0) >= 0
                                ? "text-emerald-300"
                                : "text-rose-300"
                            }`}
                          >
                            {fmtPct(c.commodityTot1yPct, 1)}
                          </td>
                          <td className="truncate px-1.5 py-2 text-right text-slate-300">
                            {c.beerDiagnostics.halfLifeQuarters !== null
                              ? `${c.beerDiagnostics.halfLifeQuarters}Q`
                              : "—"}
                          </td>
                          <td className="truncate px-3 py-2 text-right">
                            <span
                              className={`rounded border px-1.5 py-0.5 text-[11px] font-medium ${signalBadgeClass(c.signal)}`}
                            >
                              {shortSignalText(c.signal)}
                            </span>
                          </td>
                        </>
                      )}
                    </tr>

                    {isExpanded && (
                      <InlineDetailRow
                        colSpan={colCount}
                        title={`${c.pair} — ${c.countryName} (${c.countryIso})`}
                        subtitle={`As of ${c.asOfDate} · Signal: ${c.signal} · Regime: ${c.regime}`}
                        actions={
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              setSelectedIso(c.countryIso);
                              revealDetail();
                            }}
                            className="inline-flex min-h-7 items-center gap-1 rounded-md border border-cyan-500/50 bg-cyan-500/20 px-2.5 py-1 text-xs font-semibold text-cyan-100 hover:bg-cyan-500/30"
                          >
                            Inspect Pair Chart Above <ArrowUpRight className="h-3.5 w-3.5" />
                          </button>
                        }
                        metrics={[
                          { label: "Spot", value: fmtSpot(c.spot) },
                          { label: "TVP-BEER FV", value: fmtSpot(c.beerFairValue) },
                          { label: "TVP-BEER %", value: fmtPct(c.beerMisalignmentPct) },
                          { label: "Static BEER %", value: fmtPct(c.staticBeerMisalignmentPct) },
                          { label: "STFV FV", value: fmtSpot(c.stfvFairValue) },
                          {
                            label: "STFV % (Z)",
                            value: `${fmtPct(c.stfvMisalignmentPct)}${c.stfvZscore !== null ? ` (${c.stfvZscore >= 0 ? "+" : ""}${c.stfvZscore.toFixed(1)}σ)` : ""}`,
                          },
                          { label: "BS-PPP %", value: fmtPct(c.bsPppMisalignmentPct) },
                          { label: "BIS REER %", value: fmtPct(c.reerBeerMisalignmentPct) },
                          {
                            label: "Real Yield Diff",
                            value:
                              c.realRateDiffPct !== null
                                ? `${c.realRateDiffPct >= 0 ? "+" : ""}${c.realRateDiffPct.toFixed(2)}pp`
                                : "—",
                          },
                          { label: "Commodity ToT 1Y", value: fmtPct(c.commodityTot1yPct, 1) },
                          {
                            label: "Half-Life",
                            value:
                              c.beerDiagnostics.halfLifeQuarters !== null
                                ? `${c.beerDiagnostics.halfLifeQuarters}Q`
                                : "Non-MR",
                          },
                          {
                            label: "Stability",
                            value: c.stability?.regimeStatus ?? "—",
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
  );
}
