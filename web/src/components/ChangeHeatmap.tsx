import { Fragment, useMemo, useState } from "react";
import { ArrowDownRight, ArrowUpRight, CalendarClock, ExternalLink, Minus } from "lucide-react";
import type { ChangeTrackerSeries, ChangeTrackerShard, CountryMeta } from "../types";

interface ChangeHeatmapProps {
  shard: ChangeTrackerShard | null;
  themes: { code: string; label: string }[];
  countries: CountryMeta[];
  onJumpToSeries: (iso3: string, indicatorCode: string) => void;
}

type Direction = "improving" | "declining" | "neutral" | "unchanged";

interface EvaluatedChange {
  series: ChangeTrackerSeries;
  baselineDate: string;
  baselineVal: number;
  latestDate: string;
  latestVal: number;
  delta: number;
  direction: Direction;
}

interface CellSummary {
  improving: number;
  declining: number;
  neutral: number;
  updated: number;
  net: number;
  items: EvaluatedChange[];
}

const REGION_ORDER = ["Americas", "Europe", "Asia-Pacific", "EMEA"];

const SHORT_THEME_LABELS: Record<string, string> = {
  NATIONAL_ACCOUNTS: "Natl Accts",
  CONSUMER_DEMAND: "Consumer",
  HOUSING_CONSTRUCTION: "Housing",
  EXTERNAL_SECTOR: "External",
  INFLATION_LABOR: "Infl & Labor",
  SURVEYS_LEADING: "Surveys/CLI",
  MONETARY_MARKETS: "Monetary/Mkts",
};

function offsetIsoDate(baseIso: string, daysBack: number): string {
  const dt = new Date(`${baseIso}T00:00:00Z`);
  dt.setUTCDate(dt.getUTCDate() - daysBack);
  return dt.toISOString().slice(0, 10);
}

function classifyDirection(
  delta: number,
  higherIsExpansionary: boolean | null,
): Direction {
  if (Math.abs(delta) < 1e-4) return "unchanged";
  if (higherIsExpansionary === null) return "neutral";
  const isUp = delta > 0;
  return isUp === higherIsExpansionary ? "improving" : "declining";
}

function cellHeatClass(cell: CellSummary | undefined): string {
  if (!cell || cell.updated === 0) {
    return "bg-slate-950/40 text-slate-600 border-slate-800/40";
  }
  if (cell.net >= 3) {
    return "bg-emerald-950/90 text-emerald-200 border-emerald-600/70";
  }
  if (cell.net >= 1) {
    return "bg-emerald-950/55 text-emerald-300 border-emerald-800/60";
  }
  if (cell.net <= -3) {
    return "bg-rose-950/90 text-rose-200 border-rose-600/70";
  }
  if (cell.net <= -1) {
    return "bg-rose-950/55 text-rose-300 border-rose-800/60";
  }
  return "bg-slate-800/70 text-slate-200 border-slate-700/70";
}

export function ChangeHeatmap({
  shard,
  themes,
  countries,
  onJumpToSeries,
}: ChangeHeatmapProps) {
  const asOfDate = shard?.asOfDate ?? new Date().toISOString().slice(0, 10);
  const curYear = asOfDate.slice(0, 4);

  const [sinceDate, setSinceDate] = useState<string>(`${curYear}-09-15`);
  const [dateBasis, setDateBasis] = useState<"release" | "obs">("release");
  const [tierFilter, setTierFilter] = useState<"ALL" | "G10" | "G20" | "OECD" | "EM">("ALL");
  const [regionFilter, setRegionFilter] = useState<string>("ALL");
  const [search, setSearch] = useState<string>("");
  const [selectedCell, setSelectedCell] = useState<{ iso: string; theme: string | "ALL" } | null>(
    null,
  );

  const countryByIso = useMemo(() => {
    const m = new Map<string, CountryMeta>();
    for (const c of countries) m.set(c.iso3, c);
    return m;
  }, [countries]);

  // Evaluate every indicator's change since `sinceDate`
  const evaluated = useMemo(() => {
    const seriesList = shard?.series ?? [];
    const cellMap = new Map<string, CellSummary>();
    const rowTotals = new Map<string, CellSummary>();
    const themeTotals = new Map<string, CellSummary>();
    const activeIsosSet = new Set<string>();

    let totalUpdated = 0;
    let totalImproving = 0;
    let totalDeclining = 0;
    let totalNeutral = 0;
    let totalRevisions = 0;

    const addSummary = (
      map: Map<string, CellSummary>,
      key: string,
      ev: EvaluatedChange,
    ) => {
      let cur = map.get(key);
      if (!cur) {
        cur = { improving: 0, declining: 0, neutral: 0, updated: 0, net: 0, items: [] };
        map.set(key, cur);
      }
      cur.updated += 1;
      if (ev.direction === "improving") {
        cur.improving += 1;
        cur.net += 1;
      } else if (ev.direction === "declining") {
        cur.declining += 1;
        cur.net -= 1;
      } else if (ev.direction === "neutral") {
        cur.neutral += 1;
      }
      cur.items.push(ev);
    };

    const q = search.trim().toLowerCase();

    for (const s of seriesList) {
      const cMeta = countryByIso.get(s.countryIso);
      if (tierFilter === "G10" && !cMeta?.isG10) continue;
      if (tierFilter === "G20" && !cMeta?.isG20) continue;
      if (tierFilter === "OECD" && !cMeta?.isOecd) continue;
      if (tierFilter === "EM" && (s.tier === "G10" || s.tier === "OECD_OTHER")) continue;
      if (regionFilter !== "ALL" && s.region !== regionFilter) continue;
      if (
        q &&
        !s.countryIso.toLowerCase().includes(q) &&
        !s.countryName.toLowerCase().includes(q)
      ) {
        continue;
      }

      activeIsosSet.add(s.countryIso);
      const pts = s.points;
      if (pts.length < 2) continue;

      const idxDate = dateBasis === "release" ? 1 : 0;
      const latestPt = pts[pts.length - 1];
      const latestDt = latestPt[idxDate];
      if (latestDt <= sinceDate) continue;

      // Baseline = last observation available ON OR BEFORE `sinceDate`
      let basePt: [string, string, number] | null = null;
      for (let i = pts.length - 2; i >= 0; i -= 1) {
        if (pts[i][idxDate] <= sinceDate) {
          basePt = pts[i];
          break;
        }
      }
      if (!basePt) continue;

      const delta = latestPt[2] - basePt[2];
      const direction = classifyDirection(delta, s.higherIsExpansionary);
      if (direction === "unchanged") continue;

      const ev: EvaluatedChange = {
        series: s,
        baselineDate: basePt[idxDate],
        baselineVal: basePt[2],
        latestDate: latestDt,
        latestVal: latestPt[2],
        delta,
        direction,
      };

      totalUpdated += 1;
      if (direction === "improving") totalImproving += 1;
      else if (direction === "declining") totalDeclining += 1;
      else if (direction === "neutral") totalNeutral += 1;
      if (s.revisionDelta !== null && Math.abs(s.revisionDelta) > 1e-4) totalRevisions += 1;

      addSummary(cellMap, `${s.countryIso}|${s.category}`, ev);
      addSummary(rowTotals, s.countryIso, ev);
      addSummary(themeTotals, s.category, ev);
    }

    // Group active economies by geographic region
    const groupedCountries: { region: string; isos: string[] }[] = [];
    for (const reg of REGION_ORDER) {
      const regIsos = Array.from(activeIsosSet)
        .filter((iso) => (countryByIso.get(iso)?.region ?? "Other") === reg)
        .sort((a, b) => {
          const ga = countryByIso.get(a)?.isG10 ? 0 : 1;
          const gb = countryByIso.get(b)?.isG10 ? 0 : 1;
          if (ga !== gb) return ga - gb;
          return (countryByIso.get(a)?.name ?? a).localeCompare(
            countryByIso.get(b)?.name ?? b,
          );
        });
      if (regIsos.length > 0) groupedCountries.push({ region: reg, isos: regIsos });
    }

    return {
      cellMap,
      rowTotals,
      themeTotals,
      groupedCountries,
      totalUpdated,
      totalImproving,
      totalDeclining,
      totalNeutral,
      totalRevisions,
    };
  }, [shard, sinceDate, dateBasis, tierFilter, regionFilter, search, countryByIso]);

  const drillItems = useMemo(() => {
    if (!selectedCell) return [];
    if (selectedCell.theme === "ALL") {
      return evaluated.rowTotals.get(selectedCell.iso)?.items ?? [];
    }
    return evaluated.cellMap.get(`${selectedCell.iso}|${selectedCell.theme}`)?.items ?? [];
  }, [selectedCell, evaluated]);

  if (!shard) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-6 text-xs text-slate-400">
        Loading Since-Date Theme Change Tracker shard (<code className="text-cyan-300">overview/change_tracker.json</code>)...
      </div>
    );
  }

  return (
    <section className="space-y-4">
      {/* Control Strip: Date Picker + Quick Presets + Comparison Basis */}
      <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/60 p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5">
            <div className="flex items-center gap-2">
              <CalendarClock className="h-4 w-4 text-cyan-400" />
              <span className="text-xs font-semibold text-white">Changes Since:</span>
              <input
                type="date"
                value={sinceDate}
                max={asOfDate}
                onChange={(e) => e.target.value && setSinceDate(e.target.value)}
                className="rounded-lg border border-cyan-500/40 bg-slate-950 px-2.5 py-1 font-mono text-xs text-cyan-200 focus:border-cyan-400 focus:outline-none"
              />
            </div>

            <div className="flex flex-wrap items-center gap-1">
              {[
                { label: "Sep 15", dt: `${curYear}-09-15` },
                { label: "-30D", dt: offsetIsoDate(asOfDate, 30) },
                { label: "-60D", dt: offsetIsoDate(asOfDate, 60) },
                { label: "-90D", dt: offsetIsoDate(asOfDate, 90) },
                { label: "YTD", dt: `${curYear}-01-01` },
                { label: "-6M", dt: offsetIsoDate(asOfDate, 180) },
              ].map((p) => (
                <button
                  key={p.label}
                  onClick={() => setSinceDate(p.dt)}
                  className={`rounded-md px-2 py-1 text-[11px] font-medium transition ${
                    sinceDate === p.dt
                      ? "bg-cyan-500/25 text-cyan-200 ring-1 ring-cyan-500/50"
                      : "bg-slate-950 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-col items-end gap-1 text-xs">
            <div className="flex items-center gap-2">
              <span className="text-slate-400">Basis:</span>
              <div className="flex rounded-lg border border-slate-800 bg-slate-950 p-0.5">
                <button
                  onClick={() => setDateBasis("release")}
                  title="Filter by when data was published (or estimated release date) — captures lagged Q2/Q3 macro prints released after the chosen date"
                  className={`rounded-md px-2.5 py-1 text-[11px] ${
                    dateBasis === "release"
                      ? "bg-indigo-500/25 text-indigo-200"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  Release / Vintage Date
                </button>
                <button
                  onClick={() => setDateBasis("obs")}
                  title="Filter by the calendar period the data covers (e.g. Q3 ends Sep 30) — excludes earlier periods even if released after the chosen date"
                  className={`rounded-md px-2.5 py-1 text-[11px] ${
                    dateBasis === "obs"
                      ? "bg-indigo-500/25 text-indigo-200"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  Reference Period
                </button>
              </div>
            </div>
            <p className="max-w-md text-right text-[10px] leading-snug text-slate-400">
              {dateBasis === "release"
                ? "Release / Vintage Date: tracks news published after the chosen date (includes lagged Q2/Q3 prints released later; markets use trade date)."
                : "Reference Period: tracks only observations whose calendar period ended after the chosen date (excludes earlier periods released later)."}
            </p>
          </div>
        </div>

        {/* Tier/Region/Search Row */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-2.5">
          <div className="flex flex-wrap items-center gap-1.5">
            {(["ALL", "G10", "G20", "OECD", "EM"] as const).map((tf) => (
              <button
                key={tf}
                onClick={() => setTierFilter(tf)}
                className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                  tierFilter === tf
                    ? "bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40"
                    : "text-slate-400 hover:bg-slate-800"
                }`}
              >
                {tf === "ALL" ? "All 49" : tf}
              </button>
            ))}
            <span className="mx-1 text-slate-700">|</span>
            {["ALL", ...REGION_ORDER].map((rf) => (
              <button
                key={rf}
                onClick={() => setRegionFilter(rf)}
                className={`rounded px-2 py-0.5 text-[11px] ${
                  regionFilter === rf
                    ? "bg-indigo-500/20 text-indigo-200"
                    : "text-slate-400 hover:bg-slate-800"
                }`}
              >
                {rf === "ALL" ? "All Regions" : rf}
              </button>
            ))}
          </div>

          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search economy (e.g. USA, Australia)..."
            className="w-56 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-500 focus:outline-none"
          />
        </div>
      </div>

      {/* Summary KPI Banner */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-3">
          <div className="text-[11px] text-slate-400">Indicators Updated Since {sinceDate}</div>
          <div className="mt-1 font-mono text-lg font-bold text-white">
            {evaluated.totalUpdated.toLocaleString()}
          </div>
        </div>
        <div className="rounded-xl border border-emerald-900/50 bg-emerald-950/20 p-3">
          <div className="text-[11px] text-emerald-300/80">Improving (Expansionary)</div>
          <div className="mt-1 flex items-baseline gap-2 font-mono text-lg font-bold text-emerald-300">
            <span>+{evaluated.totalImproving}</span>
            <span className="text-xs font-normal text-emerald-400/80">
              {evaluated.totalUpdated
                ? `${Math.round((evaluated.totalImproving / evaluated.totalUpdated) * 100)}%`
                : "0%"}
            </span>
          </div>
        </div>
        <div className="rounded-xl border border-rose-900/50 bg-rose-950/20 p-3">
          <div className="text-[11px] text-rose-300/80">Declining (Contractionary)</div>
          <div className="mt-1 flex items-baseline gap-2 font-mono text-lg font-bold text-rose-300">
            <span>-{evaluated.totalDeclining}</span>
            <span className="text-xs font-normal text-rose-400/80">
              {evaluated.totalUpdated
                ? `${Math.round((evaluated.totalDeclining / evaluated.totalUpdated) * 100)}%`
                : "0%"}
            </span>
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-3">
          <div className="text-[11px] text-slate-400">Neutral / Policy & Market Shifts</div>
          <div className="mt-1 font-mono text-lg font-bold text-cyan-300">
            {evaluated.totalNeutral}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-3">
          <div className="text-[11px] text-slate-400">Active Multi-Vintage Revisions</div>
          <div className="mt-1 font-mono text-lg font-bold text-indigo-300">
            {evaluated.totalRevisions}
          </div>
        </div>
      </div>

      {/* Main Split: Heatmap Matrix + Drill-Down Drawer */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <div
          className={`overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/40 ${
            selectedCell ? "xl:col-span-7" : "xl:col-span-12"
          }`}
        >
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-slate-900/95 text-[11px] text-slate-400">
              <tr>
                <th className="sticky left-0 z-10 bg-slate-900 px-3 py-2.5 font-semibold">
                  Economy
                </th>
                {themes.map((th) => (
                  <th key={th.code} className="px-2 py-2.5 text-center font-semibold">
                    {SHORT_THEME_LABELS[th.code] ?? th.label}
                  </th>
                ))}
                <th className="px-3 py-2.5 text-right font-semibold text-white">Total ↑ / ↓</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/50">
              {evaluated.groupedCountries.map((grp) => (
                <Fragment key={grp.region}>
                  <tr
                    className="bg-slate-900/90 text-[10px] font-bold uppercase tracking-wider text-cyan-300"
                  >
                    <td colSpan={themes.length + 2} className="px-3 py-1.5">
                      {grp.region} ({grp.isos.length})
                    </td>
                  </tr>
                  {grp.isos.map((iso) => {
                    const c = countryByIso.get(iso);
                    const rt = evaluated.rowTotals.get(iso);
                    const isRowSel = selectedCell?.iso === iso;
                    return (
                      <tr
                        key={iso}
                        className={`hover:bg-slate-800/40 ${isRowSel ? "bg-cyan-950/20" : ""}`}
                      >
                        <td
                          onClick={() => setSelectedCell({ iso, theme: "ALL" })}
                          className="sticky left-0 z-10 cursor-pointer bg-slate-950/90 px-3 py-1.5 whitespace-nowrap hover:text-cyan-300"
                        >
                          <span className="font-mono font-semibold text-white">{iso}</span>{" "}
                          <span className="text-slate-400">{c?.name ?? iso}</span>
                        </td>
                        {themes.map((th) => {
                          const cell = evaluated.cellMap.get(`${iso}|${th.code}`);
                          const active =
                            selectedCell?.iso === iso && selectedCell?.theme === th.code;
                          return (
                            <td key={th.code} className="p-1 text-center">
                              <button
                                onClick={() => setSelectedCell({ iso, theme: th.code })}
                                className={`w-full rounded border px-1.5 py-1 font-mono text-[11px] transition ${cellHeatClass(cell)} ${
                                  active ? "ring-2 ring-cyan-400" : "hover:brightness-125"
                                }`}
                                title={
                                  cell
                                    ? `${iso} ${th.label}: +${cell.improving} improving, -${cell.declining} declining, ${cell.neutral} neutral (${cell.updated} updated since ${sinceDate})`
                                    : `${iso} ${th.label}: No updates since ${sinceDate}`
                                }
                              >
                                {!cell || cell.updated === 0 ? (
                                  <span className="text-slate-700">—</span>
                                ) : (
                                  <div className="flex flex-col items-center leading-tight">
                                    <span className="font-semibold">
                                      <span className="text-emerald-300">+{cell.improving}</span>
                                      <span className="mx-0.5 text-slate-500">/</span>
                                      <span className="text-rose-300">-{cell.declining}</span>
                                    </span>
                                    {cell.neutral > 0 && (
                                      <span className="text-[9px] text-cyan-300/80">
                                        {cell.neutral} mkt
                                      </span>
                                    )}
                                  </div>
                                )}
                              </button>
                            </td>
                          );
                        })}
                        <td
                          onClick={() => setSelectedCell({ iso, theme: "ALL" })}
                          className="cursor-pointer px-3 py-1.5 text-right font-mono whitespace-nowrap"
                        >
                          {rt ? (
                            <span className="inline-flex items-center gap-1">
                              <span className="text-emerald-300">+{rt.improving}</span>
                              <span className="text-slate-600">/</span>
                              <span className="text-rose-300">-{rt.declining}</span>
                              <span
                                className={`ml-1 rounded px-1 py-0.5 text-[10px] ${
                                  rt.net > 0
                                    ? "bg-emerald-950 text-emerald-300"
                                    : rt.net < 0
                                      ? "bg-rose-950 text-rose-300"
                                      : "bg-slate-800 text-slate-300"
                                }`}
                              >
                                {rt.net > 0 ? `+${rt.net}` : rt.net}
                              </span>
                            </span>
                          ) : (
                            <span className="text-slate-600">0</span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </Fragment>
              ))}
            </tbody>
            <tfoot className="border-t-2 border-slate-700 bg-slate-900 font-mono text-[11px]">
              <tr>
                <td className="px-3 py-2 font-sans font-semibold text-white">Theme Totals</td>
                {themes.map((th) => {
                  const tt = evaluated.themeTotals.get(th.code);
                  return (
                    <td key={th.code} className="px-2 py-2 text-center">
                      {tt ? (
                        <span>
                          <span className="text-emerald-300">+{tt.improving}</span>
                          <span className="text-slate-500">/</span>
                          <span className="text-rose-300">-{tt.declining}</span>
                        </span>
                      ) : (
                        <span className="text-slate-600">—</span>
                      )}
                    </td>
                  );
                })}
                <td className="px-3 py-2 text-right font-bold">
                  <span className="text-emerald-300">+{evaluated.totalImproving}</span>
                  <span className="text-slate-500">/</span>
                  <span className="text-rose-300">-{evaluated.totalDeclining}</span>
                </td>
              </tr>
            </tfoot>
          </table>
        </div>

        {/* Interactive Cell Drill-Down Panel */}
        {selectedCell && (
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 xl:col-span-5">
            <div className="flex items-center justify-between border-b border-slate-800 pb-2">
              <div>
                <h3 className="text-sm font-semibold text-white">
                  {selectedCell.iso} — {countryByIso.get(selectedCell.iso)?.name ?? selectedCell.iso}
                </h3>
                <p className="text-[11px] text-slate-400">
                  {selectedCell.theme === "ALL"
                    ? "All 7 Themes"
                    : (themes.find((t) => t.code === selectedCell.theme)?.label ??
                      selectedCell.theme)}{" "}
                  · {drillItems.length} indicators changed since {sinceDate}
                </p>
              </div>
              <button
                onClick={() => setSelectedCell(null)}
                className="rounded border border-slate-700 px-2 py-1 text-[11px] text-slate-300 hover:bg-slate-800"
              >
                Close
              </button>
            </div>

            {drillItems.length === 0 ? (
              <div className="py-8 text-center text-xs text-slate-500">
                No indicator changes recorded in this cell since {sinceDate}.
              </div>
            ) : (
              <div className="mt-3 max-h-[620px] space-y-2 overflow-y-auto pr-1">
                {drillItems
                  .sort((a, b) => b.latestDate.localeCompare(a.latestDate))
                  .map((item) => {
                    const dirBadge =
                      item.direction === "improving"
                        ? "border-emerald-700/60 bg-emerald-950/70 text-emerald-300"
                        : item.direction === "declining"
                          ? "border-rose-700/60 bg-rose-950/70 text-rose-300"
                          : "border-cyan-800/60 bg-cyan-950/50 text-cyan-300";
                    return (
                      <div
                        key={item.series.canonicalId}
                        className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5 text-xs"
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div>
                            <div className="font-semibold text-white">{item.series.shortName}</div>
                            <div className="text-[10px] text-slate-400">
                              {item.series.categoryLabel} · {item.series.latestPeriod} · Rel{" "}
                              {item.latestDate}
                            </div>
                          </div>
                          <span
                            className={`inline-flex items-center gap-0.5 rounded border px-1.5 py-0.5 text-[10px] font-medium ${dirBadge}`}
                          >
                            {item.direction === "improving" && <ArrowUpRight className="h-3 w-3" />}
                            {item.direction === "declining" && (
                              <ArrowDownRight className="h-3 w-3" />
                            )}
                            {item.direction === "neutral" && <Minus className="h-3 w-3" />}
                            {item.direction}
                          </span>
                        </div>
                        <div className="mt-2 flex items-center justify-between font-mono text-[11px]">
                          <div className="text-slate-300">
                            <span className="text-slate-500">{item.baselineVal.toFixed(2)}</span>
                            <span className="mx-1.5 text-slate-600">→</span>
                            <span className="font-bold text-white">
                              {item.latestVal.toFixed(2)} {item.series.displayUnit}
                            </span>
                            <span
                              className={`ml-2 ${
                                item.delta > 0 ? "text-cyan-300" : "text-amber-300"
                              }`}
                            >
                              ({item.delta > 0 ? "+" : ""}
                              {item.delta.toFixed(2)})
                            </span>
                          </div>
                          <button
                            onClick={() =>
                              onJumpToSeries(item.series.countryIso, item.series.indicatorCode)
                            }
                            className="inline-flex items-center gap-1 text-[10px] text-cyan-400 hover:underline"
                          >
                            Chart <ExternalLink className="h-2.5 w-2.5" />
                          </button>
                        </div>
                        {item.series.revisionDelta !== null &&
                          Math.abs(item.series.revisionDelta) > 1e-4 && (
                            <div className="mt-1 font-mono text-[10px] text-indigo-300">
                              Prior vintage revision: {item.series.revisionDelta > 0 ? "+" : ""}
                              {item.series.revisionDelta.toFixed(3)}
                            </div>
                          )}
                      </div>
                    );
                  })}
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
