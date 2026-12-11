import { useMemo, useState } from "react";
import {
  ArrowDownRight,
  ArrowUpRight,
  CalendarDays,
  ExternalLink,
  Newspaper,
  ShieldAlert,
  Sparkles,
  TrendingUp,
} from "lucide-react";
import type { WeeklyReportsIndexShard } from "../types";
import { Card, CardBleed, CardSection } from "./ui/Card";
import { Segmented } from "./ui/Segmented";
import { compactNumber, compactPeriod } from "./ui/constants";

interface WeeklyTrackingProps {
  shard: WeeklyReportsIndexShard | null;
  selectedWeekId?: string;
  onSelectWeekId?: (weekId: string) => void;
  releaseFilter?: "all" | "improving" | "declining";
  onChangeReleaseFilter?: (filter: "all" | "improving" | "declining") => void;
  onJumpToSeries: (iso3: string, indicatorCode: string, contextLabel?: string) => void;
  onOpenForecast: (iso3?: string, indicatorCode?: string, contextLabel?: string) => void;
  onOpenGlobalTrade?: (contextLabel?: string) => void;
  onOpenGlobalMarkets?: (subTab: "financial" | "commodities", contextLabel?: string) => void;
  onOpenGar?: (iso3?: string, horizon?: 1 | 4, contextLabel?: string) => void;
}

function fmtSigned(v: number | null | undefined, digits = 2, suffix = ""): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return `${v >= 0 ? "+" : ""}${v.toFixed(digits)}${suffix}`;
}

function fmtNum(v: number | null | undefined, digits = 2, suffix = ""): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return `${v.toFixed(digits)}${suffix}`;
}

const RELEASE_FILTER_OPTIONS = [
  { value: "all", label: "All", shortLabel: "All" },
  { value: "improving", label: "Improving", shortLabel: "Improv." },
  { value: "declining", label: "Declining", shortLabel: "Declin." },
] as const;

export function WeeklyTracking({
  shard,
  selectedWeekId: controlledWeekId,
  onSelectWeekId,
  releaseFilter: controlledReleaseFilter,
  onChangeReleaseFilter,
  onJumpToSeries,
  onOpenForecast,
  onOpenGlobalTrade,
  onOpenGlobalMarkets,
  onOpenGar,
}: WeeklyTrackingProps) {
  const reports = shard?.reports ?? [];
  const [internalWeekId, setInternalWeekId] = useState<string>(reports[0]?.weekId ?? "");
  const [internalReleaseFilter, setInternalReleaseFilter] = useState<
    "all" | "improving" | "declining"
  >("all");

  const selectedWeekId = controlledWeekId ?? internalWeekId;
  const setSelectedWeekId = onSelectWeekId ?? setInternalWeekId;
  const releaseFilter = controlledReleaseFilter ?? internalReleaseFilter;
  const setReleaseFilter = onChangeReleaseFilter ?? setInternalReleaseFilter;

  const activeReport = useMemo(() => {
    if (reports.length === 0) return null;
    return reports.find((r) => r.weekId === selectedWeekId) ?? reports[0];
  }, [reports, selectedWeekId]);

  const filteredReleases = useMemo(() => {
    if (!activeReport) return [];
    if (releaseFilter === "all") return activeReport.releaseHighlights;
    return activeReport.releaseHighlights.filter((r) => r.direction === releaseFilter);
  }, [activeReport, releaseFilter]);

  if (!activeReport) {
    return (
      <Card className="text-xs text-slate-300">
        No weekly tracking briefings published yet. Run{" "}
        <code className="text-cyan-300">uv run econwatch report weekly</code> followed by{" "}
        <code className="text-cyan-300">uv run econwatch publish</code>.
      </Card>
    );
  }

  return (
    <section className="space-y-4">
      {/* Executive Header & Week Selector */}
      <Card className="space-y-3">
        <div className="flex min-w-0 flex-wrap items-start justify-between gap-3">
          <div className="min-w-0 space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 rounded-md border border-cyan-500/40 bg-cyan-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-cyan-200">
                <CalendarDays className="h-3.5 w-3.5 shrink-0" />
                {activeReport.weekId}
              </span>
              {activeReport.weekId.toLowerCase().endsWith("-thu") && (
                <span className="rounded-md border border-indigo-500/40 bg-indigo-500/15 px-2 py-0.5 font-mono text-[11px] font-medium text-indigo-200">
                  Late-Week Update
                </span>
              )}
              <span className="font-mono text-[11px] text-slate-400">
                As of {activeReport.asOfDate} · {activeReport.windowDays}d window
              </span>
            </div>
            <h2 className="text-base font-bold text-white">
              Weekly Global Macro Refresh &amp; Forecast Tracker
            </h2>
            <p className="max-w-4xl text-xs leading-relaxed text-slate-300">
              {activeReport.headlineSummary}
            </p>
          </div>

          <div className="flex w-full min-w-0 flex-col gap-1 sm:w-auto sm:flex-row sm:items-center sm:gap-2">
            <label className="text-[11px] font-medium text-slate-400" htmlFor="weekly-edition">
              Edition:
            </label>
            <select
              id="weekly-edition"
              value={activeReport.weekId}
              onChange={(e) => setSelectedWeekId(e.target.value)}
              className="min-h-8 w-full min-w-0 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-white sm:w-auto"
            >
              {reports.map((r) => (
                <option key={r.weekId} value={r.weekId}>
                  {r.weekId} ({r.asOfDate})
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Summary KPI Strip (flattened inside CardSection to avoid double-card chrome squeeze at 320px) */}
        <CardSection>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="min-w-0">
              <div className="truncate text-[11px] font-medium text-slate-400">
                New Data Releases
              </div>
              <div className="mt-0.5 font-mono text-base font-bold text-white sm:text-lg">
                {activeReport.stats.releasesCaptured}{" "}
                <span className="text-[11px] font-normal text-slate-300">
                  ({activeReport.stats.economiesWithData} econ)
                </span>
              </div>
            </div>
            <div className="min-w-0">
              <div className="truncate text-[11px] font-medium text-slate-400">
                Pulse Breadth ({activeReport.windowDays}D)
              </div>
              <div className="mt-0.5 flex items-baseline gap-1.5 font-mono text-base font-bold sm:text-lg">
                <span className="text-emerald-300">+{activeReport.stats.improvingCount}</span>
                <span className="text-xs text-slate-400">/</span>
                <span className="text-rose-300">-{activeReport.stats.decliningCount}</span>
              </div>
            </div>
            <div className="min-w-0">
              <div className="truncate text-[11px] font-medium text-slate-400">
                45D Nowcast Revs
              </div>
              <div className="mt-0.5 flex items-baseline gap-1.5 font-mono text-base font-bold sm:text-lg">
                <span className="text-emerald-300">{activeReport.stats.g10UpgradedCount}↑</span>
                <span className="text-xs text-slate-400">/</span>
                <span className="text-rose-300">{activeReport.stats.g10DowngradedCount}↓</span>
              </div>
            </div>
            <div className="min-w-0">
              <div className="truncate text-[11px] font-medium text-slate-400">
                External News Scan
              </div>
              <div className="mt-0.5 font-mono text-base font-bold text-cyan-200 sm:text-lg">
                {activeReport.newsScan.length}{" "}
                <span className="text-[11px] font-normal text-slate-300">briefs</span>
              </div>
            </div>
          </div>
        </CardSection>
      </Card>

      {/* Optional Growth-at-Risk & FCI Tail Pulse Banner (when present on report JSON) */}
      {activeReport.garPulse && (
        <button
          type="button"
          onClick={() =>
            onOpenGar?.(
              activeReport.garPulse?.largest4wTailShift?.countryIso ?? "USA",
              4,
              "Weekly · Growth-at-Risk",
            )
          }
          className="flex w-full min-w-0 flex-wrap items-center justify-between gap-2 rounded-xl border border-rose-500/35 bg-slate-900/90 px-3.5 py-2.5 text-left transition hover:border-rose-400/60 hover:bg-slate-900"
        >
          <div className="flex min-w-0 items-center gap-2">
            <ShieldAlert className="h-4 w-4 shrink-0 text-rose-300" />
            <div className="min-w-0">
              <div className="text-xs font-semibold text-white">
                Growth-at-Risk &amp; Financial Stress Pulse{" "}
                <span className="font-mono text-[11px] font-normal text-slate-400">
                  ({activeReport.garPulse.asOfDate})
                </span>
              </div>
              <div className="mt-0.5 flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[11px] text-slate-300">
                <span>
                  G10/EM FCI: {fmtSigned(activeReport.garPulse.g10MedianFci, 2, "σ")} /{" "}
                  {fmtSigned(activeReport.garPulse.emMedianFci, 2, "σ")}
                </span>
                <span>Median 4Q GaR 5%: {fmtNum(activeReport.garPulse.medianGar5_4q, 2, "%")}</span>
                <span>Stressed: {activeReport.garPulse.stressedCount}</span>
                {activeReport.garPulse.largest4wTailShift && (
                  <span className="text-rose-300">
                    Largest 4W shift: {activeReport.garPulse.largest4wTailShift.countryIso}{" "}
                    {fmtSigned(activeReport.garPulse.largest4wTailShift.chg4wGar5Pp, 2, "pp")}
                  </span>
                )}
              </div>
            </div>
          </div>
          <span className="inline-flex shrink-0 items-center gap-1 text-[11px] font-semibold text-cyan-300">
            Open GaR Monitor
            <ArrowUpRight className="h-3.5 w-3.5" />
          </span>
        </button>
      )}

      {/* Optional 3-Card Global Backdrop Strip (only rendered when present on report JSON) */}
      {activeReport.globalPulse && (
        <Card className="space-y-2.5">
          <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              Global Macro &amp; Markets Backdrop
            </h3>
            <span className="font-mono text-[11px] text-slate-400">
              Snapshot as of {activeReport.globalPulse.asOfDate} (links open live views)
            </span>
          </div>
          <div className="grid grid-cols-1 gap-2.5 md:grid-cols-3">
            {/* Financial Stress */}
            <button
              type="button"
              onClick={() => onOpenGlobalMarkets?.("financial", "Global Pulse · Financial")}
              className="min-w-0 rounded-lg border border-slate-700/80 bg-slate-950/75 p-2.5 text-left transition hover:border-cyan-500/50"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-semibold text-slate-200">
                  Financial Conditions
                </span>
                {activeReport.globalPulse.financialConditions.regimeLabel && (
                  <span className="rounded border border-cyan-500/35 bg-cyan-500/12 px-1.5 py-0.5 font-mono text-[10px] text-cyan-200">
                    {activeReport.globalPulse.financialConditions.regimeLabel}
                  </span>
                )}
              </div>
              <div className="mt-1.5 font-mono text-xs text-white">
                OFR FSI {fmtSigned(activeReport.globalPulse.financialConditions.ofrFsi, 2)} · EA CISS{" "}
                {fmtNum(activeReport.globalPulse.financialConditions.ea20Ciss, 3)}
              </div>
              <div className="mt-0.5 font-mono text-[11px] text-slate-400">
                NFCI {fmtSigned(activeReport.globalPulse.financialConditions.usNfci, 2)} · Baa–10Y{" "}
                {activeReport.globalPulse.financialConditions.baa10yBps != null
                  ? `${Math.round(activeReport.globalPulse.financialConditions.baa10yBps)}bp`
                  : "—"}
              </div>
            </button>

            {/* Global Trade */}
            <button
              type="button"
              onClick={() => onOpenGlobalTrade?.("Global Pulse · Trade")}
              className="min-w-0 rounded-lg border border-slate-700/80 bg-slate-950/75 p-2.5 text-left transition hover:border-cyan-500/50"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-semibold text-slate-200">Global Trade</span>
                {activeReport.globalPulse.globalTrade.cpbPeriod && (
                  <span className="font-mono text-[10px] text-slate-400">
                    CPB {activeReport.globalPulse.globalTrade.cpbPeriod}
                  </span>
                )}
              </div>
              <div className="mt-1.5 font-mono text-xs text-white">
                Vol 3m/3m {fmtSigned(activeReport.globalPulse.globalTrade.worldTrade3m3m, 1, "%")} · YoY{" "}
                {fmtSigned(activeReport.globalPulse.globalTrade.worldTradeYoy, 1, "%")}
              </div>
              <div className="mt-0.5 font-mono text-[11px] text-slate-400">
                GSCPI {fmtSigned(activeReport.globalPulse.globalTrade.gscpi, 2, "σ")} (
                {activeReport.globalPulse.globalTrade.gscpiPeriod ?? "—"}) · IP{" "}
                {fmtSigned(activeReport.globalPulse.globalTrade.worldIpYoy, 1, "%")}
              </div>
            </button>

            {/* Commodities */}
            <button
              type="button"
              onClick={() => onOpenGlobalMarkets?.("commodities", "Global Pulse · Commodities")}
              className="min-w-0 rounded-lg border border-slate-700/80 bg-slate-950/75 p-2.5 text-left transition hover:border-cyan-500/50"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-semibold text-slate-200">Commodities</span>
                {activeReport.globalPulse.commodities.wbPeriod && (
                  <span className="font-mono text-[10px] text-slate-400">
                    WB {activeReport.globalPulse.commodities.wbPeriod}
                  </span>
                )}
              </div>
              <div className="mt-1.5 font-mono text-xs text-white">
                Brent ${fmtNum(activeReport.globalPulse.commodities.brent, 1)} (
                {fmtSigned(activeReport.globalPulse.commodities.brentChg1mPct, 1, "%")}) · Gold $
                {activeReport.globalPulse.commodities.gold != null
                  ? Math.round(activeReport.globalPulse.commodities.gold).toLocaleString()
                  : "—"}
              </div>
              <div className="mt-0.5 font-mono text-[11px] text-slate-400">
                WB Food {fmtSigned(activeReport.globalPulse.commodities.wbFoodYoy, 1, "% YoY")} · Metals{" "}
                {fmtSigned(activeReport.globalPulse.commodities.wbMetalsYoy, 1, "%")}
              </div>
            </button>
          </div>
        </Card>
      )}

      {/* Section 1: Zero-Scroll 2-Band Forecast Moves & Top Attribution Drivers */}
      <Card className="space-y-3">
        <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
          <div className="min-w-0">
            <h3 className="flex items-center gap-1.5 text-sm font-semibold text-white">
              <Sparkles className="h-4 w-4 shrink-0 text-cyan-400" />
              <span className="break-words">
                How Forecasts Moved &amp; Top Drivers ({activeReport.forecastMoves.length} Economies)
              </span>
            </h3>
            <p className="mt-0.5 text-[11px] text-slate-300">
              Stacked Ensemble GDP paths with 45-day Banbura–Modugno Kalman news attribution. Tap
              any economy to open its fan chart.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onOpenForecast(undefined, undefined, "Forecast Moves")}
            className="min-h-8 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-2.5 py-1 text-xs font-medium text-cyan-200 transition hover:bg-cyan-500/25"
          >
            Open Forecast Studio →
          </button>
        </div>

        <CardBleed className="border-t border-slate-800">
          {/* Aligned 4-Column Numeric Header */}
          <div className="grid grid-cols-[minmax(56px,1.15fr)_minmax(62px,1fr)_minmax(66px,1.05fr)_minmax(58px,0.95fr)] items-center gap-1.5 border-b border-slate-700/80 bg-slate-950/60 px-3 py-2 text-[11px] font-semibold text-slate-300 md:px-4">
            <div>Econ / Qtr</div>
            <div className="text-right text-cyan-200">SAAR / YoY</div>
            <div className="text-right">45D / 30D Δ</div>
            <div className="text-right">+4Q CPI / 10Y</div>
          </div>

          <div className="divide-y divide-slate-800/80">
            {activeReport.forecastMoves.map((row) => {
              const rev45 = row.revision45dSaarPp;
              const rev30 = row.revision30dSaarPp;
              const drvImp = row.topDriverImpactSaarPp;
              return (
                <div
                  key={row.countryIso}
                  role="button"
                  tabIndex={0}
                  onClick={() =>
                    onOpenForecast(row.countryIso, "GDP_REAL", `Forecast Moves · ${row.countryIso}`)
                  }
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      onOpenForecast(
                        row.countryIso,
                        "GDP_REAL",
                        `Forecast Moves · ${row.countryIso}`,
                      );
                    }
                  }}
                  className="block w-full cursor-pointer px-3 py-2.5 text-left transition hover:bg-slate-800/65 focus:bg-slate-800/65 focus:outline-none md:px-4"
                >
                  {/* Band 1: 4 Aligned Numeric Columns */}
                  <div className="grid grid-cols-[minmax(56px,1.15fr)_minmax(62px,1fr)_minmax(66px,1.05fr)_minmax(58px,0.95fr)] items-start gap-1.5 font-mono text-xs">
                    <div className="min-w-0">
                      <div className="truncate">
                        <span className="font-bold text-white">{row.countryIso}</span>
                        <span className="hidden font-sans font-normal text-slate-300 sm:inline">
                          {" "}
                          {row.countryName}
                        </span>
                      </div>
                      <div
                        className={`text-[11px] ${
                          row.targetKind === "backcast" ? "text-cyan-300/90" : "text-slate-400"
                        }`}
                      >
                        {compactPeriod(row.targetPeriod)}
                        {row.targetKind === "backcast" && (
                          <span className="hidden sm:inline"> · Backcast</span>
                        )}
                      </div>
                    </div>

                    <div className="min-w-0 text-right">
                      <div className="font-semibold text-cyan-200">
                        {fmtNum(row.ensembleGdpSaar, 2, "%")}
                      </div>
                      <div className="text-[11px] text-slate-300">
                        {fmtNum(row.ensembleGdpYoy, 2, "%")}{" "}
                        <span className="hidden sm:inline">YoY</span>
                      </div>
                    </div>

                    <div className="min-w-0 text-right">
                      <div>
                        {rev45 !== null ? (
                          <span
                            className={`inline-flex items-center justify-end gap-0.5 font-semibold ${
                              rev45 >= 0 ? "text-emerald-300" : "text-rose-300"
                            }`}
                          >
                            {rev45 >= 0 ? (
                              <ArrowUpRight className="h-3 w-3 shrink-0" />
                            ) : (
                              <ArrowDownRight className="h-3 w-3 shrink-0" />
                            )}
                            {fmtSigned(rev45, 2)}
                          </span>
                        ) : (
                          <span className="text-slate-500">—</span>
                        )}
                      </div>
                      <div className="text-[11px]">
                        {rev30 !== null ? (
                          <span className={rev30 >= 0 ? "text-emerald-300/85" : "text-rose-300/85"}>
                            30d {fmtSigned(rev30, 2)}
                          </span>
                        ) : (
                          <span className="text-slate-500">30d —</span>
                        )}
                      </div>
                    </div>

                    <div className="min-w-0 text-right">
                      <div className="text-slate-100">{fmtNum(row.cpiNext4qYoy, 1, "%")}</div>
                      <div className="text-[11px] text-slate-400">
                        10Y {fmtNum(row.yield10yNext4q, 1, "%")}
                      </div>
                    </div>
                  </div>

                  {/* Band 2: Full-width Top 45D Variable Attribution Strip */}
                  {row.topDriverLabel && (
                    <div className="mt-1.5 flex min-w-0 flex-wrap items-center justify-between gap-1.5 rounded-md bg-slate-950/75 px-2 py-1 text-[11px]">
                      <span className="min-w-0 flex-1 break-words text-slate-300">
                        <span className="text-slate-400">Top Driver:</span>{" "}
                        <span className="font-medium text-slate-100">{row.topDriverLabel}</span>
                        {row.topDriverPeriod && (
                          <span className="ml-1 font-mono text-slate-400">
                            ({row.topDriverPeriod})
                          </span>
                        )}
                      </span>
                      {drvImp !== null && (
                        <span
                          className={`shrink-0 rounded px-1.5 py-0.5 font-mono text-[11px] font-semibold ${
                            drvImp >= 0
                              ? "bg-emerald-500/15 text-emerald-300"
                              : "bg-rose-500/15 text-rose-300"
                          }`}
                        >
                          {fmtSigned(drvImp, 2, "pp")}
                        </span>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </CardBleed>
      </Card>

      {/* Section 2 & 3 Grid: What Changed + What Others Are Saying */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        {/* What Changed This Week (3-Column Zero-Scroll Composite Table) */}
        <Card className="space-y-3 xl:col-span-7">
          <div className="flex min-w-0 flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
            <div className="min-w-0">
              <h3 className="flex items-center gap-1.5 text-sm font-semibold text-white">
                <TrendingUp className="h-4 w-4 shrink-0 text-emerald-400" />
                <span>What Changed in Official Data ({filteredReleases.length})</span>
              </h3>
              <p className="mt-0.5 text-[11px] text-slate-300">
                Top macro prints ranked by directional momentum. Tap any row to open its chart.
              </p>
            </div>
            <Segmented
              options={RELEASE_FILTER_OPTIONS}
              value={releaseFilter}
              onChange={setReleaseFilter}
              ariaLabel="Filter release momentum"
              className="w-full sm:w-64"
            />
          </div>

          <CardBleed className="border-t border-slate-800">
            <div
              data-scroll-restore="weekly-what-changed"
              className="max-h-[540px] overflow-x-hidden overflow-y-auto"
            >
              <table className="w-full table-fixed text-left text-xs">
                <thead className="sticky top-0 z-10 border-b border-slate-700 bg-slate-900 text-[11px] text-slate-300">
                  <tr>
                    <th className="w-[48%] px-3 py-2 sm:w-[54%] md:px-4">Economy / Indicator</th>
                    <th className="w-[28%] px-2 py-2 text-right sm:w-[24%]">Actual / Prior</th>
                    <th className="w-[24%] px-3 py-2 text-right sm:w-[22%] md:px-4">Δ / Signal</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {filteredReleases.map((rel) => {
                    const shortSig =
                      rel.direction === "improving"
                        ? "IMPR"
                        : rel.direction === "declining"
                          ? "DECL"
                          : "NEUT";
                    return (
                      <tr
                        key={`${rel.canonicalId}-${rel.period}`}
                        tabIndex={0}
                        onClick={() =>
                          onJumpToSeries(
                            rel.countryIso,
                            rel.indicatorCode,
                            `What Changed · ${rel.countryIso}`,
                          )
                        }
                        onKeyDown={(e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            onJumpToSeries(
                              rel.countryIso,
                              rel.indicatorCode,
                              `What Changed · ${rel.countryIso}`,
                            );
                          }
                        }}
                        className="cursor-pointer transition hover:bg-slate-800/70 focus:bg-slate-800/70 focus:outline-none"
                      >
                        <td className="px-3 py-2 md:px-4">
                          <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                            <span className="font-mono font-bold text-cyan-300">
                              {rel.countryIso}
                            </span>
                            <span className="hidden truncate text-slate-300 sm:inline">
                              {rel.countryName}
                            </span>
                            <span className="font-mono text-[11px] text-slate-400">
                              · {compactPeriod(rel.period)}
                            </span>
                          </div>
                          <div className="mt-0.5 line-clamp-2 break-words text-slate-100">
                            {rel.indicatorName}
                          </div>
                        </td>
                        <td className="px-2 py-2 text-right font-mono">
                          <div className="truncate font-semibold text-white">
                            {compactNumber(rel.actualValue)}{" "}
                            <span className="text-[11px] font-normal text-slate-400">
                              {rel.displayUnit}
                            </span>
                          </div>
                          <div className="truncate text-[11px] text-slate-400">
                            P: {compactNumber(rel.priorValue)}
                          </div>
                        </td>
                        <td className="px-3 py-2 text-right font-mono md:px-4">
                          <div>
                            {rel.delta !== null ? (
                              <span
                                className={
                                  rel.direction === "improving"
                                    ? "font-semibold text-emerald-300"
                                    : rel.direction === "declining"
                                      ? "font-semibold text-rose-300"
                                      : "text-slate-300"
                                }
                              >
                                {fmtSigned(rel.delta, 2)}
                              </span>
                            ) : (
                              <span className="text-slate-500">—</span>
                            )}
                          </div>
                          <div className="mt-0.5">
                            <span
                              className={`inline-block rounded border px-1.5 py-0.5 text-[11px] font-medium ${
                                rel.direction === "improving"
                                  ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-200"
                                  : rel.direction === "declining"
                                    ? "border-rose-500/40 bg-rose-500/15 text-rose-200"
                                    : "border-slate-700 bg-slate-800 text-slate-300"
                              }`}
                            >
                              <span className="sm:hidden">{shortSig}</span>
                              <span className="hidden sm:inline">{rel.direction}</span>
                            </span>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </CardBleed>
        </Card>

        {/* What Others Are Saying (News Scan — flattened inside CardSections) */}
        <Card className="space-y-3 xl:col-span-5">
          <div>
            <h3 className="flex items-center gap-1.5 text-sm font-semibold text-white">
              <Newspaper className="h-4 w-4 shrink-0 text-amber-400" />
              <span>What Others Are Saying — Macro &amp; PMI Scan</span>
            </h3>
            <p className="mt-0.5 text-[11px] text-slate-300">
              Concise narrative scan covering central banks, flash PMIs, and consensus around this
              week&apos;s surprises.
            </p>
          </div>

          {activeReport.newsScan.length === 0 ? (
            <CardSection className="text-xs text-slate-300">
              No external commentary attached for this edition yet.
            </CardSection>
          ) : (
            <div className="divide-y divide-slate-800 border-t border-slate-800">
              {activeReport.newsScan.map((item, idx) => (
                <article key={`${item.source}-${idx}`} className="min-w-0 space-y-1.5 py-3">
                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <span className="rounded border border-indigo-500/35 bg-indigo-500/18 px-1.5 py-0.5 font-mono text-[11px] font-medium text-indigo-200">
                      {item.region}
                    </span>
                    <span className="font-mono text-[11px] text-slate-400">
                      {item.source} · {item.publishedDate}
                    </span>
                  </div>
                  <h4 className="text-xs font-semibold leading-snug break-words text-white">
                    {item.url ? (
                      <a
                        href={item.url}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-start gap-1 hover:text-cyan-300"
                      >
                        <span>{item.headline}</span>
                        <ExternalLink className="mt-0.5 h-3 w-3 shrink-0 text-cyan-400" />
                      </a>
                    ) : (
                      item.headline
                    )}
                  </h4>
                  <p className="text-xs leading-relaxed break-words text-slate-300">
                    {item.takeaway}
                  </p>
                  {item.tags.length > 0 && (
                    <div className="flex flex-wrap gap-1 pt-0.5">
                      {item.tags.map((t) => (
                        <span
                          key={t}
                          className="rounded border border-slate-800 bg-slate-950 px-1.5 py-0.5 font-mono text-[11px] text-slate-300"
                        >
                          #{t}
                        </span>
                      ))}
                    </div>
                  )}
                </article>
              ))}
            </div>
          )}
        </Card>
      </div>
    </section>
  );
}
