import { useMemo, useState } from "react";
import {
  ArrowDownRight,
  ArrowUpRight,
  CalendarDays,
  ExternalLink,
  Newspaper,
  Sparkles,
  TrendingUp,
} from "lucide-react";
import type { WeeklyReportsIndexShard } from "../types";

interface WeeklyTrackingProps {
  shard: WeeklyReportsIndexShard | null;
  onJumpToSeries: (iso3: string, indicatorCode: string) => void;
  onOpenForecasts: () => void;
}

function fmtSigned(v: number | null | undefined, digits = 2, suffix = ""): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return `${v >= 0 ? "+" : ""}${v.toFixed(digits)}${suffix}`;
}

function fmtNum(v: number | null | undefined, digits = 2, suffix = ""): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return `${v.toFixed(digits)}${suffix}`;
}

export function WeeklyTracking({
  shard,
  onJumpToSeries,
  onOpenForecasts,
}: WeeklyTrackingProps) {
  const reports = shard?.reports ?? [];
  const [selectedWeekId, setSelectedWeekId] = useState<string>(reports[0]?.weekId ?? "");
  const [releaseFilter, setReleaseFilter] = useState<"all" | "improving" | "declining">("all");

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
      <div className="rounded-xl border border-slate-700/80 bg-slate-900 p-6 text-xs text-slate-300">
        No weekly tracking briefings published yet. Run{" "}
        <code className="text-cyan-300">uv run econwatch report weekly</code> followed by{" "}
        <code className="text-cyan-300">uv run econwatch publish</code>.
      </div>
    );
  }

  return (
    <section className="space-y-5">
      {/* Executive Header & Week Selector */}
      <div className="rounded-xl border border-slate-700/80 bg-slate-900 p-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 rounded-md border border-cyan-500/40 bg-cyan-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-cyan-200">
                <CalendarDays className="h-3.5 w-3.5" />
                {activeReport.weekId}
              </span>
              <span className="font-mono text-[11px] text-slate-400">
                As of {activeReport.asOfDate} · Last {activeReport.windowDays}d data window
              </span>
            </div>
            <h2 className="text-base font-bold text-white">
              Weekly Global Macro Refresh &amp; Forecast Tracker
            </h2>
            <p className="max-w-4xl text-xs leading-relaxed text-slate-300">
              {activeReport.headlineSummary}
            </p>
          </div>

          <div className="flex w-full flex-wrap items-center gap-2 sm:w-auto">
            <label className="text-[11px] font-medium text-slate-400" htmlFor="weekly-edition">
              Edition:
            </label>
            <select
              id="weekly-edition"
              value={activeReport.weekId}
              onChange={(e) => setSelectedWeekId(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-white sm:w-auto"
            >
              {reports.map((r) => (
                <option key={r.weekId} value={r.weekId}>
                  {r.weekId} ({r.asOfDate})
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Summary KPI Strip */}
        <div className="mt-4 grid grid-cols-2 gap-3 border-t border-slate-800 pt-3 sm:grid-cols-4">
          <div className="rounded-lg border border-slate-700/70 bg-slate-800/60 p-3">
            <div className="text-[11px] font-medium text-slate-400">New Data Releases</div>
            <div className="mt-1 font-mono text-lg font-bold text-white">
              {activeReport.stats.releasesCaptured}{" "}
              <span className="text-xs font-normal text-slate-300">
                across {activeReport.stats.economiesWithData} economies
              </span>
            </div>
          </div>
          <div className="rounded-lg border border-slate-700/70 bg-slate-800/60 p-3">
            <div className="text-[11px] font-medium text-slate-400">Pulse Breadth (7D)</div>
            <div className="mt-1 flex items-baseline gap-2 font-mono text-lg font-bold">
              <span className="text-emerald-300">+{activeReport.stats.improvingCount}</span>
              <span className="text-xs text-slate-400">/</span>
              <span className="text-rose-300">-{activeReport.stats.decliningCount}</span>
            </div>
          </div>
          <div className="rounded-lg border border-slate-700/70 bg-slate-800/60 p-3">
            <div className="text-[11px] font-medium text-slate-400">
              45D Nowcast Revisions ({activeReport.forecastMoves.length} Econ)
            </div>
            <div className="mt-1 flex items-baseline gap-2 font-mono text-lg font-bold">
              <span className="text-emerald-300">{activeReport.stats.g10UpgradedCount} up</span>
              <span className="text-xs text-slate-400">/</span>
              <span className="text-rose-300">{activeReport.stats.g10DowngradedCount} down</span>
            </div>
          </div>
          <div className="rounded-lg border border-slate-700/70 bg-slate-800/60 p-3">
            <div className="text-[11px] font-medium text-slate-400">External News Scan</div>
            <div className="mt-1 font-mono text-lg font-bold text-cyan-200">
              {activeReport.newsScan.length}{" "}
              <span className="text-xs font-normal text-slate-300">curated briefs</span>
            </div>
          </div>
        </div>
      </div>

      {/* Section 1: How Forecasts Moved & Top Attribution Drivers */}
      <div className="space-y-3 rounded-xl border border-slate-700/80 bg-slate-900 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="flex items-center gap-1.5 text-sm font-semibold text-white">
              <Sparkles className="h-4 w-4 text-cyan-400" />
              How Forecasts Moved &amp; Top Variable Drivers ({activeReport.forecastMoves.length} Economies)
            </h3>
            <p className="text-[11px] text-slate-300">
              Stacked Ensemble GDP paths alongside exact 45-day Banbura-Modugno Kalman attribution
              showing which monthly release moved each economy&apos;s Q0 nowcast the most.
            </p>
          </div>
          <button
            onClick={onOpenForecasts}
            className="rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-2.5 py-1 text-xs font-medium text-cyan-200 hover:bg-cyan-500/25"
          >
            Open Full Forecast Studio →
          </button>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-700 text-[11px] text-slate-300">
              <tr>
                <th className="sticky left-0 z-10 border-r border-slate-700/80 bg-slate-900 px-2.5 py-2">
                  Economy
                </th>
                <th className="px-2 py-2 text-center">Q0 Target</th>
                <th className="px-2 py-2 text-right text-cyan-200">Ens GDP (SAAR)</th>
                <th className="px-2 py-2 text-right">Ens GDP (YoY)</th>
                <th className="px-2 py-2 text-right">45D Rev (SAAR)</th>
                <th className="px-2 py-2 text-right">30D Rev (SAAR)</th>
                <th className="px-2.5 py-2">Top 45D Variable Driver</th>
                <th className="px-2 py-2 text-right">+4Q CPI</th>
                <th className="px-2 py-2 text-right">+4Q 10Y</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 font-mono">
              {activeReport.forecastMoves.map((row) => {
                const rev45 = row.revision45dSaarPp;
                const rev30 = row.revision30dSaarPp;
                const drvImp = row.topDriverImpactSaarPp;
                return (
                  <tr
                    key={row.countryIso}
                    onClick={onOpenForecasts}
                    className="cursor-pointer hover:bg-slate-800/70"
                  >
                    <td className="sticky left-0 z-10 border-r border-slate-800 bg-slate-900 px-2.5 py-2 whitespace-nowrap">
                      <span className="font-semibold text-white">{row.countryIso}</span>
                      <span className="hidden font-sans text-slate-300 sm:inline">
                        {" "}
                        {row.countryName}
                      </span>
                    </td>
                    <td className="px-2 py-2 text-center text-slate-300">{row.targetPeriod}</td>
                    <td className="px-2 py-2 text-right font-semibold text-cyan-200">
                      {fmtNum(row.ensembleGdpSaar, 2, "%")}
                    </td>
                    <td className="px-2 py-2 text-right text-slate-200">
                      {fmtNum(row.ensembleGdpYoy, 2, "%")}
                    </td>
                    <td className="px-2 py-2 text-right">
                      {rev45 !== null ? (
                        <span
                          className={`inline-flex items-center gap-0.5 font-semibold ${
                            rev45 >= 0 ? "text-emerald-300" : "text-rose-300"
                          }`}
                        >
                          {rev45 >= 0 ? (
                            <ArrowUpRight className="h-3 w-3" />
                          ) : (
                            <ArrowDownRight className="h-3 w-3" />
                          )}
                          {fmtSigned(rev45, 2, "pp")}
                        </span>
                      ) : (
                        <span className="text-slate-500">—</span>
                      )}
                    </td>
                    <td className="px-2 py-2 text-right">
                      {rev30 !== null ? (
                        <span className={rev30 >= 0 ? "text-emerald-300" : "text-rose-300"}>
                          {fmtSigned(rev30, 2, "pp")}
                        </span>
                      ) : (
                        <span className="text-slate-500">—</span>
                      )}
                    </td>
                    <td className="px-2.5 py-2 font-sans whitespace-nowrap">
                      {row.topDriverLabel ? (
                        <span className="inline-flex items-center gap-1.5">
                          <span className="text-slate-100">{row.topDriverLabel}</span>
                          {row.topDriverPeriod && (
                            <span className="font-mono text-[11px] text-slate-400">
                              ({row.topDriverPeriod})
                            </span>
                          )}
                          {drvImp !== null && (
                            <span
                              className={`rounded px-1.5 py-0.5 font-mono text-[11px] font-semibold ${
                                drvImp >= 0
                                  ? "bg-emerald-500/15 text-emerald-300"
                                  : "bg-rose-500/15 text-rose-300"
                              }`}
                            >
                              {fmtSigned(drvImp, 2, "pp")}
                            </span>
                          )}
                        </span>
                      ) : (
                        <span className="text-slate-500">—</span>
                      )}
                    </td>
                    <td className="px-2 py-2 text-right text-slate-200">
                      {fmtNum(row.cpiNext4qYoy, 2, "%")}
                    </td>
                    <td className="px-2 py-2 text-right text-slate-200">
                      {fmtNum(row.yield10yNext4q, 2, "%")}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Section 2 & 3 Grid: What Changed + What Others Are Saying */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        {/* What Changed This Week (Data Releases) */}
        <div className="space-y-3 rounded-xl border border-slate-700/80 bg-slate-900 p-4 xl:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="flex items-center gap-1.5 text-sm font-semibold text-white">
                <TrendingUp className="h-4 w-4 text-emerald-400" />
                What Changed in Official Data ({filteredReleases.length})
              </h3>
              <p className="text-[11px] text-slate-300">
                Top macro prints across the global panel ranked by directional momentum and 5Y
                z-score. Click any row to inspect the full history.
              </p>
            </div>
            <div className="flex rounded-lg border border-slate-700 bg-slate-950 p-0.5 text-xs">
              {(
                [
                  ["all", "All"],
                  ["improving", "Improving"],
                  ["declining", "Declining"],
                ] as const
              ).map(([k, lbl]) => (
                <button
                  key={k}
                  onClick={() => setReleaseFilter(k)}
                  className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                    releaseFilter === k
                      ? "bg-cyan-500/20 text-cyan-100"
                      : "text-slate-300 hover:text-white"
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>

          <div className="max-h-[540px] overflow-auto">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 z-10 border-b border-slate-700 bg-slate-900 text-[11px] text-slate-300">
                <tr>
                  <th className="sticky left-0 z-20 border-r border-slate-700/80 bg-slate-900 px-2.5 py-2">
                    Economy
                  </th>
                  <th className="px-2 py-2">Indicator</th>
                  <th className="px-2 py-2">Period</th>
                  <th className="px-2 py-2 text-right">Actual</th>
                  <th className="px-2 py-2 text-right">Prior</th>
                  <th className="px-2 py-2 text-right">Change</th>
                  <th className="px-2 py-2 text-right">Signal</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {filteredReleases.map((rel) => (
                  <tr
                    key={`${rel.canonicalId}-${rel.period}`}
                    onClick={() => onJumpToSeries(rel.countryIso, rel.indicatorCode)}
                    className="cursor-pointer hover:bg-slate-800/70"
                  >
                    <td className="sticky left-0 z-10 border-r border-slate-800 bg-slate-900 px-2.5 py-2 whitespace-nowrap">
                      <span className="font-mono font-semibold text-cyan-300">
                        {rel.countryIso}
                      </span>
                      <span className="hidden text-slate-300 sm:inline"> {rel.countryName}</span>
                    </td>
                    <td className="px-2 py-2 text-slate-100">{rel.indicatorName}</td>
                    <td className="px-2 py-2 font-mono text-[11px] text-slate-300 whitespace-nowrap">
                      {rel.period}
                    </td>
                    <td className="px-2 py-2 text-right font-mono font-semibold text-white whitespace-nowrap">
                      {fmtNum(rel.actualValue, 2)}{" "}
                      <span className="text-[11px] font-normal text-slate-400">
                        {rel.displayUnit}
                      </span>
                    </td>
                    <td className="px-2 py-2 text-right font-mono text-slate-300">
                      {fmtNum(rel.priorValue, 2)}
                    </td>
                    <td className="px-2 py-2 text-right font-mono whitespace-nowrap">
                      {rel.delta !== null ? (
                        <span
                          className={
                            rel.direction === "improving"
                              ? "text-emerald-300"
                              : rel.direction === "declining"
                                ? "text-rose-300"
                                : "text-slate-300"
                          }
                        >
                          {fmtSigned(rel.delta, 2)}
                        </span>
                      ) : (
                        <span className="text-slate-500">—</span>
                      )}
                    </td>
                    <td className="px-2 py-2 text-right whitespace-nowrap">
                      <span
                        className={`rounded border px-1.5 py-0.5 font-mono text-[11px] font-medium ${
                          rel.direction === "improving"
                            ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-200"
                            : rel.direction === "declining"
                              ? "border-rose-500/40 bg-rose-500/15 text-rose-200"
                              : "border-slate-700 bg-slate-800 text-slate-300"
                        }`}
                      >
                        {rel.direction}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* What Others Are Saying (News Scan) */}
        <div className="space-y-3 rounded-xl border border-slate-700/80 bg-slate-900 p-4 xl:col-span-5">
          <div>
            <h3 className="flex items-center gap-1.5 text-sm font-semibold text-white">
              <Newspaper className="h-4 w-4 text-amber-400" />
              What Others Are Saying — Macro &amp; PMI Scan
            </h3>
            <p className="text-[11px] text-slate-300">
              Concise narrative scan covering central banks, flash PMIs, and market consensus around
              this week&apos;s data surprises.
            </p>
          </div>

          <div className="space-y-2.5">
            {activeReport.newsScan.length === 0 ? (
              <div className="rounded-lg border border-slate-700/70 bg-slate-800/50 p-4 text-xs text-slate-300">
                No external commentary attached for this edition yet.
              </div>
            ) : (
              activeReport.newsScan.map((item, idx) => (
                <article
                  key={`${item.source}-${idx}`}
                  className="space-y-1.5 rounded-lg border border-slate-700/80 bg-slate-800/60 p-3 transition hover:border-cyan-500/40"
                >
                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <span className="rounded bg-indigo-500/20 px-1.5 py-0.5 font-mono text-[11px] font-medium text-indigo-200">
                      {item.region}
                    </span>
                    <span className="font-mono text-[11px] text-slate-400">
                      {item.source} · {item.publishedDate}
                    </span>
                  </div>
                  <h4 className="text-xs font-semibold leading-snug text-white">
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
                  <p className="text-xs leading-relaxed text-slate-300">{item.takeaway}</p>
                  {item.tags.length > 0 && (
                    <div className="flex flex-wrap gap-1 pt-0.5">
                      {item.tags.map((t) => (
                        <span
                          key={t}
                          className="rounded bg-slate-900 px-1.5 py-0.5 font-mono text-[11px] text-slate-300"
                        >
                          #{t}
                        </span>
                      ))}
                    </div>
                  )}
                </article>
              ))
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
