import { useMemo, useRef, useState } from "react";
import type { EChartsOption } from "echarts";
import { Activity, ArrowDownRight, ArrowUpRight, Coins, Download, Scale, Sparkles } from "lucide-react";
import type { FxValuationEntry, FxValuationShard } from "../types";
import {
  CHART_FONT_MONO,
  CHART_FONT_SANS,
  ChartShell,
  SHARED_AXIS_LABEL_STYLE,
  SHARED_AXIS_LINE_STYLE,
  SHARED_SPLIT_LINE_STYLE,
  SHARED_TOOLTIP_STYLE,
  SHARED_Y_AXIS_NAME_STYLE,
  buildBaseChartLayout,
} from "./ChartShell";

interface FxValuationStudioProps {
  shard: FxValuationShard | null;
}

type RegimeFilter = "ALL" | "G10_FLOAT" | "EM_FLOAT" | "MANAGED_OR_PEG";
type ValuationLens = "beer" | "static_beer" | "stfv" | "bs_ppp" | "reer_beer";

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

function fmtPct(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return `${v >= 0 ? "+" : ""}${v.toFixed(digits)}%`;
}

function fmtSpot(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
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
  if (signal === "UNDERVALUED" || signal === "INDICATIVE CHEAP") return "border-emerald-500/35 bg-emerald-500/12 text-emerald-200";
  if (signal === "STRETCHED RICH") return "border-rose-500/50 bg-rose-500/20 text-rose-200";
  if (signal === "OVERVALUED" || signal === "INDICATIVE RICH") return "border-amber-500/45 bg-amber-500/15 text-amber-200";
  if (signal === "PEGGED / MANAGED") return "border-indigo-500/40 bg-indigo-500/15 text-indigo-200";
  return "border-slate-700 bg-slate-800 text-slate-200";
}

function toMonthTime(ym: string): string {
  return ym.length === 7 ? `${ym}-01` : ym;
}

function pairTimeSeries(dates: string[], vals: (number | null)[] | undefined): [string, number | null][] {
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

  const detailRef = useRef<HTMLDivElement | null>(null);
  const [regimeFilter, setRegimeFilter] = useState<RegimeFilter>("ALL");
  const [lens, setLens] = useState<ValuationLens>("beer");
  const [selectedIso, setSelectedIso] = useState<string>("JPN");
  const [historyMode, setHistoryMode] = useState<"levels" | "misalignment" | "betas">("levels");
  const [sortCol, setSortCol] = useState<"order" | "beer" | "static_beer" | "stfv" | "bs_ppp" | "reer">("order");
  const [sortAsc, setSortAsc] = useState<boolean>(true);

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

  const selectCurrency = (iso: string, scrollOnNarrow = false) => {
    setSelectedIso(iso);
    if (scrollOnNarrow && typeof window !== "undefined" && window.innerWidth < 1280) {
      detailRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  };

  // Cross-currency sorted bar chart option
  const barOption = useMemo<EChartsOption>(() => {
    const rows = filteredCurrencies
      .map((c) => ({ entry: c, val: getLensValue(c, lens) }))
      .filter((x): x is { entry: FxValuationEntry; val: number } => x.val !== null)
      .sort((a, b) => a.val - b.val);

    const layout = buildBaseChartLayout({ showLegend: false, left: 16, right: 16, bottom: 52 });
    return {
      ...layout,
      tooltip: {
        ...SHARED_TOOLTIP_STYLE,
        trigger: "axis",
        axisPointer: { type: "shadow" },
        formatter: (params: unknown) => {
          const arr = Array.isArray(params) ? params : [params];
          const p0 = arr[0] as { dataIndex?: number };
          const item = p0?.dataIndex !== undefined ? rows[p0.dataIndex] : null;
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
                Spot: ${fmtSpot(c.spot)} · TVP-BEER: ${fmtSpot(c.beerFairValue)}${c.staticBeerFairValue != null ? ` · Static: ${fmtSpot(c.staticBeerFairValue)}` : ""}
              </div>
            </div>`;
        },
      },
      xAxis: {
        type: "category",
        data: rows.map((r) => r.entry.currency),
        axisLine: SHARED_AXIS_LINE_STYLE,
        axisLabel: {
          ...SHARED_AXIS_LABEL_STYLE,
          rotate: rows.length > 16 ? 45 : 0,
          interval: 0,
        },
      },
      yAxis: {
        type: "value",
        name: "% vs Fair Value (+ Rich / - Cheap)",
        nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
        splitLine: SHARED_SPLIT_LINE_STYLE,
        axisLabel: {
          ...SHARED_AXIS_LABEL_STYLE,
          formatter: (v: number) => `${v > 0 ? "+" : ""}${v}%`,
        },
      },
      series: [
        {
          type: "bar",
          data: rows.map((r) => ({
            value: r.val,
            itemStyle: {
              color:
                r.entry.countryIso === activeCurrency?.countryIso
                  ? "#22d3ee"
                  : r.val < 0
                    ? "rgba(52, 211, 153, 0.82)"
                    : "rgba(251, 113, 133, 0.82)",
              borderRadius: r.val >= 0 ? [3, 3, 0, 0] : [0, 0, 3, 3],
            },
          })),
          markLine: {
            silent: true,
            symbol: "none",
            lineStyle: { color: "#94a3b8", type: "dashed", width: 1 },
            data: [{ yAxis: 0 }],
          },
        },
      ],
    };
  }, [filteredCurrencies, lens, activeCurrency?.countryIso]);

  // Historical Spot vs Fair Value chart option
  const historyOption = useMemo<EChartsOption>(() => {
    if (!activeCurrency) return {};
    const h = activeCurrency.history;
    const layout = buildBaseChartLayout({ showLegend: true, left: 16, right: 16, bottom: 32 });

    if (historyMode === "betas") {
      const betas = h.betas;
      const breakDt = activeCurrency.stability?.breakDate;
      const hasBreak = Boolean(breakDt && h.dates.includes(breakDt));
      return {
        ...buildBaseChartLayout({ showLegend: true, left: 16, right: 20, bottom: 32 }),
        tooltip: {
          ...SHARED_TOOLTIP_STYLE,
          trigger: "axis",
        },
        legend: {
          ...layout.legend,
          data: [
            "Real Yield β (% FX/+1pp)",
            "External Bal β (% FX/+1pp)",
            "Commodity ToT β",
            "Productivity β",
          ],
        },
        xAxis: {
          type: "time",
          axisLine: SHARED_AXIS_LINE_STYLE,
          axisLabel: { ...SHARED_AXIS_LABEL_STYLE, hideOverlap: true },
        },
        yAxis: [
          {
            type: "value",
            name: "% FX / +1pp",
            nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
            splitLine: SHARED_SPLIT_LINE_STYLE,
            axisLabel: {
              ...SHARED_AXIS_LABEL_STYLE,
              formatter: (v: number) => `${v.toFixed(1)}%`,
            },
          },
          {
            type: "value",
            name: "Elasticity",
            nameTextStyle: SHARED_Y_AXIS_NAME_STYLE,
            splitLine: { show: false },
            axisLabel: {
              ...SHARED_AXIS_LABEL_STYLE,
              formatter: (v: number) => v.toFixed(2),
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
              (betas?.realRateDiff ?? []).map((v) => (v !== null ? Number((v * 100).toFixed(2)) : null)),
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
              (betas?.externalBalance ?? []).map((v) => (v !== null ? Number((v * 100).toFixed(2)) : null)),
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
      const hasStaticMis = Boolean(h.staticBeerMisalignmentPct && h.staticBeerMisalignmentPct.length > 0);
      return {
        ...layout,
        tooltip: {
          ...SHARED_TOOLTIP_STYLE,
          trigger: "axis",
        },
        legend: {
          ...layout.legend,
          data: hasStaticMis
            ? ["TVP-BEER % Misalignment", "Static BEER % (Fixed)"]
            : ["TVP-BEER % Misalignment"],
        },
        xAxis: {
          type: "time",
          axisLine: SHARED_AXIS_LINE_STYLE,
          axisLabel: { ...SHARED_AXIS_LABEL_STYLE, hideOverlap: true },
        },
        yAxis: {
          type: "value",
          name: "% (+ Rich / - Cheap)",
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
              lineStyle: { color: "#94a3b8", type: "dashed", width: 1.2 },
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

    // Build +/- 1 sigma stacked band around TVP-BEER Fair Value on a true time axis
    const bandBase = pairTimeSeries(h.dates, h.beerLower);
    const bandHeight = h.dates.map<[string, number | null]>((d, i) => {
      const u = h.beerUpper[i];
      const l = h.beerLower[i];
      if (u === null || l === null) return [toMonthTime(d), null];
      return [toMonthTime(d), Math.max(0, Number((u - l).toFixed(5)))];
    });
    const hasStaticFv = Boolean(h.staticBeerFv && h.staticBeerFv.length > 0);

    return {
      ...layout,
      tooltip: {
        ...SHARED_TOOLTIP_STYLE,
        trigger: "axis",
      },
      legend: {
        ...layout.legend,
        data: [
          "Actual Spot",
          "TVP-BEER Fair Value",
          ...(hasStaticFv ? ["Static BEER (Fixed)"] : []),
          "Relative PPP",
          "±1σ TVP Band",
        ],
      },
      xAxis: {
        type: "time",
        axisLine: SHARED_AXIS_LINE_STYLE,
        axisLabel: { ...SHARED_AXIS_LABEL_STYLE, hideOverlap: true },
      },
      yAxis: {
        type: "value",
        scale: true,
        name: activeCurrency.pair,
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
          areaStyle: { color: "rgba(34, 211, 238, 0.16)" },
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
  }, [activeCurrency, historyMode]);

  if (!shard || currencies.length === 0) {
    return (
      <div className="rounded-xl border border-slate-700/80 bg-slate-900 p-6 text-xs text-slate-300">
        No FX valuation shard published yet. Run{" "}
        <code className="text-cyan-300">uv run econwatch fx run</code> followed by{" "}
        <code className="text-cyan-300">uv run econwatch publish --r2</code>.
      </div>
    );
  }

  const toggleSort = (col: "beer" | "static_beer" | "stfv" | "bs_ppp" | "reer") => {
    if (sortCol === col) {
      setSortAsc((prev) => !prev);
    } else {
      setSortCol(col);
      setSortAsc(true);
    }
  };

  const s = shard.summary;

  return (
    <section className="space-y-5">
      {/* Top KPI Summary Strip */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-700/80 bg-slate-900 p-3.5">
          <div className="text-[11px] font-medium text-slate-400">Most Undervalued G10 (BEER)</div>
          {s.mostUndervaluedG10 ? (
            <div className="mt-1 flex items-baseline justify-between gap-2">
              <span className="font-mono text-base font-bold text-white">
                {s.mostUndervaluedG10.pair}
              </span>
              <span className="inline-flex items-center font-mono text-base font-bold text-emerald-300">
                <ArrowDownRight className="mr-0.5 h-4 w-4" />
                {fmtPct(s.mostUndervaluedG10.beerPct)}
              </span>
            </div>
          ) : (
            <div className="mt-1 font-mono text-base text-slate-400">—</div>
          )}
        </div>

        <div className="rounded-xl border border-slate-700/80 bg-slate-900 p-3.5">
          <div className="text-[11px] font-medium text-slate-400">Most Overvalued G10 (BEER)</div>
          {s.mostOvervaluedG10 ? (
            <div className="mt-1 flex items-baseline justify-between gap-2">
              <span className="font-mono text-base font-bold text-white">
                {s.mostOvervaluedG10.pair}
              </span>
              <span className="inline-flex items-center font-mono text-base font-bold text-rose-300">
                <ArrowUpRight className="mr-0.5 h-4 w-4" />
                {fmtPct(s.mostOvervaluedG10.beerPct)}
              </span>
            </div>
          ) : (
            <div className="mt-1 font-mono text-base text-slate-400">—</div>
          )}
        </div>

        <div className="rounded-xl border border-slate-700/80 bg-slate-900 p-3.5">
          <div className="text-[11px] font-medium text-slate-400">Broad USD (BIS REER vs BEER)</div>
          <div className="mt-1 flex items-baseline justify-between gap-2">
            <span className="font-mono text-base font-bold text-white">
              {s.broadUsdReer !== null ? `REER ${s.broadUsdReer.toFixed(1)}` : "—"}
            </span>
            <span className={`font-mono text-base font-bold ${misColorClass(s.broadUsdBeerPct)}`}>
              {fmtPct(s.broadUsdBeerPct)}
            </span>
          </div>
        </div>

        <div className="rounded-xl border border-slate-700/80 bg-slate-900 p-3.5">
          <div className="flex items-center justify-between text-[11px] font-medium text-slate-400">
            <span>Modeled FX Universe</span>
            <button
              onClick={() => exportFxCsv(filteredCurrencies)}
              className="flex items-center gap-1 rounded border border-slate-700 bg-slate-800 px-1.5 py-0.5 text-[11px] text-cyan-200 hover:bg-slate-700"
            >
              <Download className="h-3 w-3" /> CSV
            </button>
          </div>
          <div className="mt-1 font-mono text-base font-bold text-white">
            {shard.currenciesCount}{" "}
            <span className="font-sans text-xs font-normal text-slate-300">
              ({s.g10FloatCount} G10 · {s.emFloatCount} EM · {s.managedCount} Peg)
            </span>
          </div>
        </div>
      </div>

      {/* Live Commodity Benchmarks Strip */}
      {commodities.length > 0 && (
        <div className="rounded-xl border border-slate-700/80 bg-slate-900 p-3">
          <div className="mb-2 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-300">
            <Coins className="h-3.5 w-3.5 text-amber-400" />
            Live Commodity Terms-of-Trade Benchmarks (USD)
          </div>
          <div className="flex flex-wrap gap-2">
            {commodities.map((cm) => (
              <div
                key={cm.code}
                className="flex items-center gap-2 rounded-lg border border-slate-700/80 bg-slate-800/65 px-2.5 py-1 text-[11px]"
              >
                <span className="font-medium text-slate-200">{cm.label}</span>
                <span className="font-mono font-semibold text-white">{fmtSpot(cm.latestValue)}</span>
                {cm.yoyPct !== null && (
                  <span
                    className={`font-mono ${
                      cm.yoyPct >= 0 ? "text-emerald-300" : "text-rose-300"
                    }`}
                  >
                    {fmtPct(cm.yoyPct, 1)} YoY
                  </span>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Cross-Currency Valuation Bar Chart */}
      <div className="rounded-xl border border-slate-700/80 bg-slate-900 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            {(
              [
                ["ALL", `All (${currencies.length})`],
                ["G10_FLOAT", `G10 Float (${s.g10FloatCount})`],
                ["EM_FLOAT", `Liquid EM (${s.emFloatCount})`],
                ["MANAGED_OR_PEG", `Managed/Peg (${s.managedCount})`],
              ] as const
            ).map(([key, lbl]) => (
              <button
                key={key}
                onClick={() => setRegimeFilter(key)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                  regimeFilter === key
                    ? "bg-cyan-500/20 text-cyan-100 ring-1 ring-cyan-500/40"
                    : "text-slate-300 hover:bg-slate-800"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 p-0.5 text-xs">
            {(
              [
                ["beer", "TVP-BEER (Kalman)"],
                ["static_beer", "Static BEER"],
                ["stfv", "STFV (Tactical)"],
                ["bs_ppp", "BS-PPP (Long-Run)"],
                ["reer_beer", "BIS REER (TVP)"],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                onClick={() => setLens(k)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                  lens === k ? "bg-indigo-500/25 text-indigo-100" : "text-slate-300 hover:text-white"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        <ChartShell
          title={`Cross-Currency Valuation Spectrum — ${
            lens === "beer"
              ? "Kalman TVP-BEER (AR(1) Misalignment State + 6M Smoothed Real Yields)"
              : lens === "static_beer"
                ? "Fixed-Anchor Static DOLS BEER (Single 2000–Present Equilibrium Intercept)"
                : lens === "stfv"
                  ? "Short-Term Financial Fair Value (13-Week Changes Ridge: 2Y Spread + Equities + Commodities + HY OAS)"
                  : lens === "bs_ppp"
                    ? "Balassa–Samuelson Productivity-Adjusted PPP"
                    : "BIS Broad Trade-Weighted REER vs. TVP-BEER Fair Value"
          }`}
          subtitle="Green = Undervalued (Cheap) · Red = Overvalued (Rich) · Cyan = Selected Currency below"
          option={barOption}
          height={290}
        />
      </div>

      {/* Selected Currency Deep-Dive + Fundamental Driver Inspector */}
      {activeCurrency && (
        <div ref={detailRef} className="grid grid-cols-1 gap-4 xl:grid-cols-12">
          <div className="rounded-xl border border-slate-700/80 bg-slate-900 p-4 xl:col-span-8">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex w-full flex-wrap items-center gap-2 sm:w-auto">
                <select
                  value={activeCurrency.countryIso}
                  onChange={(e) => selectCurrency(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs font-semibold text-white sm:w-auto"
                >
                  {currencies.map((c) => (
                    <option key={c.countryIso} value={c.countryIso}>
                      {c.pair} — {c.countryName} ({fmtPct(c.beerMisalignmentPct)} BEER)
                    </option>
                  ))}
                </select>
                <span
                  className={`rounded border px-2 py-1 font-mono text-[11px] font-semibold ${signalBadgeClass(activeCurrency.signal)}`}
                >
                  {activeCurrency.signal}
                </span>
                {activeCurrency.cpiAsOf && (
                  <span
                    className={`rounded border px-2 py-1 font-mono text-[10px] ${
                      activeCurrency.stale
                        ? "border-amber-500/50 bg-amber-500/15 text-amber-200"
                        : "border-slate-700 bg-slate-800/80 text-slate-300"
                    }`}
                  >
                    CPI {activeCurrency.cpiAsOf}
                  </span>
                )}
              </div>

              <div className="flex flex-wrap rounded-lg border border-slate-700 bg-slate-950 p-0.5 text-xs">
                <button
                  onClick={() => setHistoryMode("levels")}
                  className={`rounded-md px-2.5 py-1 ${
                    historyMode === "levels" ? "bg-cyan-500/20 text-cyan-100" : "text-slate-300"
                  }`}
                >
                  Spot vs. Fair Value
                </button>
                <button
                  onClick={() => setHistoryMode("misalignment")}
                  className={`rounded-md px-2.5 py-1 ${
                    historyMode === "misalignment"
                      ? "bg-cyan-500/20 text-cyan-100"
                      : "text-slate-300"
                  }`}
                >
                  % Misalignment
                </button>
                <button
                  onClick={() => setHistoryMode("betas")}
                  className={`rounded-md px-2.5 py-1 ${
                    historyMode === "betas"
                      ? "bg-cyan-500/20 text-cyan-100"
                      : "text-slate-300"
                  }`}
                >
                  TVP Betas
                </button>
              </div>
            </div>

            <ChartShell
              title={`${activeCurrency.pair} (${activeCurrency.countryName}) — ${
                historyMode === "levels"
                  ? "Spot vs. Kalman TVP-BEER (±1σ Band), Static BEER & Relative PPP"
                  : historyMode === "misalignment"
                    ? "Historical TVP-BEER vs. Fixed-Anchor Static BEER (% Over/Undervaluation)"
                    : "Kalman Time-Varying Factor Elasticities (2010–Present)"
              }`}
              subtitle={`As of ${activeCurrency.asOfDate} · Spot ${fmtSpot(activeCurrency.spot)} · TVP-BEER ${fmtSpot(activeCurrency.beerFairValue)} (${fmtPct(activeCurrency.beerMisalignmentPct)})${activeCurrency.staticBeerFairValue != null ? ` · Static ${fmtSpot(activeCurrency.staticBeerFairValue)} (${fmtPct(activeCurrency.staticBeerMisalignmentPct)})` : ""} · STFV ${fmtSpot(activeCurrency.stfvFairValue)} (${fmtPct(activeCurrency.stfvMisalignmentPct)})`}
              option={historyOption}
              height={375}
            />
          </div>

          {/* Right Side Attribution & Diagnostics */}
          <div className="flex flex-col gap-3 rounded-xl border border-slate-700/80 bg-slate-900 p-4 xl:col-span-4">
            <div className="flex items-center justify-between border-b border-slate-700/80 pb-2">
              <h3 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-100">
                <Scale className="h-3.5 w-3.5 text-cyan-400" />
                Fair Value Diagnostics
              </h3>
              <span className="font-mono text-[11px] text-cyan-300">{activeCurrency.pair}</span>
            </div>

            {/* 4-Model Scorecard */}
            <div className="grid grid-cols-2 gap-2 text-[11px]">
              <div className="rounded-lg border border-cyan-500/35 bg-slate-800/65 p-2.5">
                <div className="text-cyan-200">TVP-BEER (Kalman)</div>
                <div className="mt-0.5 font-mono text-sm font-bold text-white">
                  {fmtSpot(activeCurrency.beerFairValue)}{" "}
                  <span className={`text-xs ${misColorClass(activeCurrency.beerMisalignmentPct)}`}>
                    ({fmtPct(activeCurrency.beerMisalignmentPct)})
                  </span>
                </div>
                {activeCurrency.staticBeerFairValue != null && (
                  <div className="mt-0.5 font-mono text-[10px] text-slate-300">
                    Fixed Static: {fmtSpot(activeCurrency.staticBeerFairValue)} (
                    {fmtPct(activeCurrency.staticBeerMisalignmentPct)})
                  </div>
                )}
              </div>
              <div className="rounded-lg border border-slate-700/80 bg-slate-800/65 p-2.5">
                <div className="text-slate-400">STFV (Tactical)</div>
                <div className="mt-0.5 font-mono text-sm font-bold text-white">
                  {fmtSpot(activeCurrency.stfvFairValue)}{" "}
                  <span className={`text-xs ${misColorClass(activeCurrency.stfvMisalignmentPct)}`}>
                    ({fmtPct(activeCurrency.stfvMisalignmentPct)})
                  </span>
                </div>
              </div>
              <div className="rounded-lg border border-slate-700/80 bg-slate-800/65 p-2.5">
                <div className="text-slate-400">BS-PPP (Long-Run)</div>
                <div className="mt-0.5 font-mono text-sm font-bold text-white">
                  {fmtSpot(activeCurrency.bsPppFairValue)}{" "}
                  <span className={`text-xs ${misColorClass(activeCurrency.bsPppMisalignmentPct)}`}>
                    ({fmtPct(activeCurrency.bsPppMisalignmentPct)})
                  </span>
                </div>
              </div>
              <div className="rounded-lg border border-slate-700/80 bg-slate-800/65 p-2.5">
                <div className="text-slate-400">BIS Broad REER</div>
                <div className="mt-0.5 font-mono text-sm font-bold text-white">
                  {activeCurrency.reerLatest !== null ? activeCurrency.reerLatest.toFixed(1) : "—"}{" "}
                  <span className={`text-xs ${misColorClass(activeCurrency.reerBeerMisalignmentPct)}`}>
                    ({fmtPct(activeCurrency.reerBeerMisalignmentPct)})
                  </span>
                </div>
              </div>
            </div>

            {/* BEER Fundamental Contributions */}
            <div className="space-y-1.5 rounded-lg border border-cyan-500/35 bg-slate-800/65 p-3">
              <div className="flex items-center justify-between text-[11px]">
                <span className="flex items-center gap-1 font-semibold text-cyan-200">
                  <Sparkles className="h-3.5 w-3.5 text-cyan-400" />
                  TVP-BEER Equilibrium Drivers
                </span>
                <span className="font-mono text-slate-300">
                  R² {activeCurrency.beerDiagnostics.r2?.toFixed(2) ?? "—"}
                </span>
              </div>
              <div className="space-y-1.5 pt-1">
                {Object.entries(activeCurrency.beerDriversPct)
                  .filter((entry): entry is [string, number] => entry[1] !== null && entry[1] !== undefined)
                  .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
                  .map(([k, val]) => {
                    const pos = val >= 0;
                    const barPct = Math.min(100, Math.max(5, Math.round((Math.abs(val) / 20) * 100)));
                    const isDrift = k === "regimeDrift";
                    return (
                      <div key={k} className="space-y-0.5 text-[11px]">
                        <div className="flex justify-between gap-2">
                          <span className={isDrift ? "text-amber-200" : "text-slate-200"}>
                            {BEER_DRIVER_LABELS[k] ?? k}
                          </span>
                          <span
                            className={`font-mono font-semibold ${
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
                        <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-900">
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
              <div className="mt-1 grid grid-cols-2 gap-2 border-t border-slate-700/80 pt-2 font-mono text-[11px] text-slate-300">
                <div>
                  Half-Life:{" "}
                  <span className="text-white">
                    {activeCurrency.beerDiagnostics.halfLifeQuarters !== null
                      ? `${activeCurrency.beerDiagnostics.halfLifeQuarters}Q`
                      : "Not mean-reverting"}
                  </span>
                </div>
                <div>
                  BEER Z-Score:{" "}
                  <span className={activeCurrency.beerZscore !== null ? "text-white" : "text-slate-500"}>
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
            </div>

            {/* Parameter Stability & Structural Break Diagnostics */}
            {activeCurrency.stability && (
              <div className="space-y-1.5 rounded-lg border border-slate-700/80 bg-slate-800/65 p-3 text-[11px]">
                <div className="flex items-center justify-between gap-2">
                  <span className="flex items-center gap-1 font-semibold text-slate-100">
                    <Activity className="h-3.5 w-3.5 text-amber-400" />
                    Parameter Stability (Sup-F)
                  </span>
                  <span
                    className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${stabilityBadgeClass(activeCurrency.stability.regimeStatus)}`}
                  >
                    {activeCurrency.stability.regimeStatus}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-x-3 gap-y-1 pt-0.5 font-mono text-[11px] text-slate-300">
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
              </div>
            )}

            {/* STFV 3M Tactical Drivers */}
            {activeCurrency.stfvDrivers3mPct && (
              <div className="space-y-1.5 rounded-lg border border-slate-700/80 bg-slate-800/65 p-3 text-[11px]">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-indigo-200">
                    STFV 3-Month Tactical Shift
                  </span>
                  <span className="font-mono text-slate-300">
                    Z={activeCurrency.stfvZscore?.toFixed(2)}σ · R²=
                    {activeCurrency.stfvR2?.toFixed(2)}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-x-3 gap-y-1 pt-0.5">
                  {Object.entries(activeCurrency.stfvDrivers3mPct).map(([k, v]) => (
                    <div key={k} className="flex justify-between gap-1">
                      <span className="truncate text-slate-300">{STFV_DRIVER_LABELS[k] ?? k}</span>
                      <span
                        className={`font-mono font-medium ${
                          v >= 0 ? "text-emerald-300" : "text-rose-300"
                        }`}
                      >
                        {fmtPct(v, 1)}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Country Commodity Terms-of-Trade Weights */}
            {activeCurrency.commodityBasket.length > 0 && (
              <div className="rounded-lg border border-slate-700/80 bg-slate-800/65 p-3 text-[11px]">
                <div className="mb-1.5 flex items-center justify-between">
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
              </div>
            )}
          </div>
        </div>
      )}

      {/* Full Sortable FX Valuation Matrix */}
      <div className="space-y-2.5 rounded-xl border border-slate-700/80 bg-slate-900 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-white">
              Global FX Fair Value Matrix ({filteredCurrencies.length} Currencies)
            </h3>
            <p className="text-[11px] text-slate-300">
              Sign convention: <span className="text-emerald-300">Negative % = Undervalued (Cheap)</span> ·{" "}
              <span className="text-rose-300">Positive % = Overvalued (Rich)</span>. Click any row
              to inspect its historical valuation path and driver breakdown above.
            </p>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-700 text-[11px] text-slate-300">
              <tr>
                <th className="sticky left-0 z-10 border-r border-slate-700/80 bg-slate-900 px-2.5 py-2">
                  Pair / Economy
                </th>
                <th className="px-2 py-2 text-right">Spot</th>
                <th className="px-2 py-2 text-right text-cyan-200">TVP-BEER FV</th>
                <th
                  onClick={() => toggleSort("beer")}
                  className="cursor-pointer px-2 py-2 text-right select-none hover:text-cyan-300"
                >
                  TVP % {sortCol === "beer" ? (sortAsc ? "▲" : "▼") : ""}
                </th>
                <th
                  onClick={() => toggleSort("static_beer")}
                  className="cursor-pointer px-2 py-2 text-right select-none hover:text-cyan-300"
                >
                  Static % {sortCol === "static_beer" ? (sortAsc ? "▲" : "▼") : ""}
                </th>
                <th className="px-2 py-2 text-right">STFV FV</th>
                <th
                  onClick={() => toggleSort("stfv")}
                  className="cursor-pointer px-2 py-2 text-right select-none hover:text-cyan-300"
                >
                  STFV % (Z) {sortCol === "stfv" ? (sortAsc ? "▲" : "▼") : ""}
                </th>
                <th
                  onClick={() => toggleSort("bs_ppp")}
                  className="cursor-pointer px-2 py-2 text-right select-none hover:text-cyan-300"
                >
                  BS-PPP % {sortCol === "bs_ppp" ? (sortAsc ? "▲" : "▼") : ""}
                </th>
                <th
                  onClick={() => toggleSort("reer")}
                  className="cursor-pointer px-2 py-2 text-right select-none hover:text-cyan-300"
                >
                  BIS REER % {sortCol === "reer" ? (sortAsc ? "▲" : "▼") : ""}
                </th>
                <th className="px-2 py-2 text-right">Real Diff</th>
                <th className="px-2 py-2 text-right">ToT 1Y</th>
                <th className="px-2 py-2 text-right">Half-Life</th>
                <th className="px-2 py-2 text-right">Signal</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 font-mono">
              {filteredCurrencies.map((c) => {
                const isSel = activeCurrency?.countryIso === c.countryIso;
                return (
                  <tr
                    key={c.countryIso}
                    onClick={() => selectCurrency(c.countryIso, true)}
                    className={`cursor-pointer hover:bg-slate-800/70 ${
                      isSel ? "bg-cyan-500/15" : ""
                    }`}
                  >
                    <td className="sticky left-0 z-10 border-r border-slate-800 bg-slate-900 px-2.5 py-2 whitespace-nowrap">
                      <span className="font-semibold text-white">{c.pair}</span>
                      <span className="hidden font-sans text-slate-300 sm:inline">
                        {" "}
                        · {c.countryName}
                      </span>
                    </td>
                    <td className="px-2 py-2 text-right text-slate-100">{fmtSpot(c.spot)}</td>
                    <td className="px-2 py-2 text-right font-medium text-cyan-200">
                      {fmtSpot(c.beerFairValue)}
                    </td>
                    <td className={`px-2 py-2 text-right ${misColorClass(c.beerMisalignmentPct)}`}>
                      {fmtPct(c.beerMisalignmentPct)}
                    </td>
                    <td className={`px-2 py-2 text-right ${misColorClass(c.staticBeerMisalignmentPct)}`}>
                      {fmtPct(c.staticBeerMisalignmentPct)}
                    </td>
                    <td className="px-2 py-2 text-right text-slate-200">
                      {fmtSpot(c.stfvFairValue)}
                    </td>
                    <td className="px-2 py-2 text-right whitespace-nowrap">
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
                    <td className={`px-2 py-2 text-right ${misColorClass(c.bsPppMisalignmentPct)}`}>
                      {fmtPct(c.bsPppMisalignmentPct)}
                    </td>
                    <td className={`px-2 py-2 text-right ${misColorClass(c.reerBeerMisalignmentPct)}`}>
                      {fmtPct(c.reerBeerMisalignmentPct)}
                    </td>
                    <td className="px-2 py-2 text-right text-slate-200">
                      {c.realRateDiffPct !== null
                        ? `${c.realRateDiffPct >= 0 ? "+" : ""}${c.realRateDiffPct.toFixed(1)}pp`
                        : "—"}
                    </td>
                    <td
                      className={`px-2 py-2 text-right ${
                        (c.commodityTot1yPct ?? 0) >= 0 ? "text-emerald-300" : "text-rose-300"
                      }`}
                    >
                      {fmtPct(c.commodityTot1yPct, 1)}
                    </td>
                    <td className="px-2 py-2 text-right text-slate-300">
                      {c.beerDiagnostics.halfLifeQuarters !== null
                        ? `${c.beerDiagnostics.halfLifeQuarters}Q`
                        : "—"}
                    </td>
                    <td className="px-2 py-2 text-right whitespace-nowrap">
                      <span
                        className={`rounded border px-1.5 py-0.5 font-mono text-[11px] font-medium ${signalBadgeClass(c.signal)}`}
                      >
                        {c.signal}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
