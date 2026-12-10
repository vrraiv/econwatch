import { Fragment, useEffect, useMemo, useState } from "react";
import {
  ArrowDownRight,
  ArrowLeft,
  ArrowUpRight,
  CalendarClock,
  CalendarDays,
  ExternalLink,
  Minus,
  X,
} from "lucide-react";
import type { ChangeTrackerSeries, ChangeTrackerShard, CountryMeta } from "../types";
import { Card, CardBleed, CardSection } from "./ui/Card";
import { ResponsiveInspector } from "./ui/DetailSheet";
import { Segmented } from "./ui/Segmented";
import { TierRegionFilter } from "./ui/TierRegionFilter";
import {
  compactNumber,
  compactPeriod,
  microThemeLabel,
  shortThemeLabel,
  type RegionFilter,
  type TierFilter,
} from "./ui/constants";

export type CalendarDirectionFilter = "all" | "improving" | "declining";

export interface ChangeHeatmapPersistedState {
  sinceDate: string;
  dateBasis: "release" | "obs";
  tierFilter: TierFilter;
  regionFilter: RegionFilter;
  search: string;
  selectedCell: { iso: string; theme: string | "ALL" } | null;
  calendarDirection?: CalendarDirectionFilter;
}

interface ChangeHeatmapProps {
  shard: ChangeTrackerShard | null;
  themes: { code: string; label: string }[];
  countries: CountryMeta[];
  persistedState?: ChangeHeatmapPersistedState | null;
  onPersistState?: (next: ChangeHeatmapPersistedState) => void;
  onJumpToSeries: (iso3: string, indicatorCode: string, contextLabel?: string) => void;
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

const BASIS_OPTIONS = [
  {
    value: "release",
    shortLabel: "Release Date",
    label: "Release / Vintage Date",
  },
  {
    value: "obs",
    shortLabel: "Ref Period",
    label: "Reference Period",
  },
] as const;

const CALENDAR_FILTER_OPTIONS = [
  { value: "all", label: "All", shortLabel: "All" },
  { value: "improving", label: "Improv.", shortLabel: "Up" },
  { value: "declining", label: "Declin.", shortLabel: "Down" },
] as const;

const DAY_HEADER_FORMATTER = new Intl.DateTimeFormat("en-US", {
  weekday: "short",
  month: "short",
  day: "numeric",
  year: "numeric",
  timeZone: "UTC",
});

function formatCalendarDay(isoDate: string): string {
  const dt = new Date(`${isoDate}T00:00:00Z`);
  if (Number.isNaN(dt.getTime())) return isoDate;
  return DAY_HEADER_FORMATTER.format(dt);
}

const DEFAULT_CALENDAR_LIMIT = 200;

const FALLBACK_MARKET_INDICATOR_CODES = new Set([
  "FX_SPOT_USD",
  "REER",
  "EQUITY_INDEX",
  "YIELD_02Y",
  "YIELD_10Y",
  "CREDIT_SPREAD_HY",
  "INFLATION_BREAKEVEN_10Y",
]);

function isPublishedCalendarSeries(series: ChangeTrackerSeries): boolean {
  if (series.dataKind) {
    return series.dataKind === "published";
  }
  if (
    FALLBACK_MARKET_INDICATOR_CODES.has(series.indicatorCode) ||
    series.indicatorCode.startsWith("COMM_")
  ) {
    return false;
  }
  return true;
}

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
    return "bg-slate-900/80 text-slate-500 border-slate-800";
  }
  if (cell.net >= 3) {
    return "bg-emerald-500/26 text-emerald-50 border-emerald-400/70 border-l-2 border-l-emerald-300";
  }
  if (cell.net >= 1) {
    return "bg-emerald-500/14 text-emerald-100 border-emerald-500/45";
  }
  if (cell.net <= -3) {
    return "bg-rose-500/26 text-rose-50 border-rose-400/70 border-l-2 border-l-rose-300";
  }
  if (cell.net <= -1) {
    return "bg-rose-500/16 text-rose-100 border-rose-500/45";
  }
  return "bg-slate-800/70 text-slate-100 border-slate-600";
}

export function ChangeHeatmap({
  shard,
  themes,
  countries,
  persistedState,
  onPersistState,
  onJumpToSeries,
}: ChangeHeatmapProps) {
  const asOfDate = shard?.asOfDate ?? new Date().toISOString().slice(0, 10);
  const curYear = asOfDate.slice(0, 4);

  const [sinceDate, setSinceDate] = useState<string>(
    persistedState?.sinceDate ?? `${curYear}-09-15`,
  );
  const [dateBasis, setDateBasis] = useState<"release" | "obs">(
    persistedState?.dateBasis ?? "release",
  );
  const [tierFilter, setTierFilter] = useState<TierFilter>(persistedState?.tierFilter ?? "ALL");
  const [regionFilter, setRegionFilter] = useState<RegionFilter>(
    persistedState?.regionFilter ?? "ALL",
  );
  const [search, setSearch] = useState<string>(persistedState?.search ?? "");
  const [selectedCell, setSelectedCell] = useState<{ iso: string; theme: string | "ALL" } | null>(
    persistedState?.selectedCell ?? null,
  );
  const [calendarDirection, setCalendarDirection] = useState<CalendarDirectionFilter>(
    persistedState?.calendarDirection ?? "all",
  );
  const [calendarLimit, setCalendarLimit] = useState<number>(DEFAULT_CALENDAR_LIMIT);

  useEffect(() => {
    setCalendarLimit(DEFAULT_CALENDAR_LIMIT);
  }, [sinceDate, dateBasis, tierFilter, regionFilter, search, calendarDirection]);

  useEffect(() => {
    onPersistState?.({
      sinceDate,
      dateBasis,
      tierFilter,
      regionFilter,
      search,
      selectedCell,
      calendarDirection,
    });
  }, [
    sinceDate,
    dateBasis,
    tierFilter,
    regionFilter,
    search,
    selectedCell,
    calendarDirection,
    onPersistState,
  ]);

  const countryByIso = useMemo(() => {
    const m = new Map<string, CountryMeta>();
    for (const c of countries) m.set(c.iso3, c);
    return m;
  }, [countries]);

  const activeCount = useMemo(
    () => countries.filter((c) => (c.activeSeriesCount ?? 0) > 0).length || countries.length,
    [countries],
  );

  const evaluated = useMemo(() => {
    const seriesList = shard?.series ?? [];
    const cellMap = new Map<string, CellSummary>();
    const rowTotals = new Map<string, CellSummary>();
    const themeTotals = new Map<string, CellSummary>();
    const activeIsosSet = new Set<string>();
    const allItems: EvaluatedChange[] = [];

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
      if (s.revisionDelta !== null && Math.abs(s.revisionDelta) > 1e-4) {
        totalRevisions += 1;
      }

      addSummary(cellMap, `${s.countryIso}|${s.category}`, ev);
      addSummary(rowTotals, s.countryIso, ev);
      addSummary(themeTotals, s.category, ev);
      allItems.push(ev);
    }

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
    const otherIsos = Array.from(activeIsosSet).filter(
      (iso) => !REGION_ORDER.includes(countryByIso.get(iso)?.region ?? ""),
    );
    if (otherIsos.length > 0) groupedCountries.push({ region: "Other", isos: otherIsos });

    return {
      cellMap,
      rowTotals,
      themeTotals,
      groupedCountries,
      allItems,
      totalUpdated,
      totalImproving,
      totalDeclining,
      totalNeutral,
      totalRevisions,
    };
  }, [shard, sinceDate, dateBasis, tierFilter, regionFilter, search, countryByIso]);

  const chronologicalFeed = useMemo(() => {
    const publishedOnly = evaluated.allItems.filter((ev) => isPublishedCalendarSeries(ev.series));
    const filtered =
      calendarDirection === "all"
        ? publishedOnly
        : publishedOnly.filter((ev) => ev.direction === calendarDirection);

    const sorted = [...filtered].sort((a, b) => {
      // 1. Chronological newest day first
      if (a.latestDate !== b.latestDate) {
        return b.latestDate.localeCompare(a.latestDate);
      }
      // 2. Within day: G10 first, then Economy A -> Z
      const ga = countryByIso.get(a.series.countryIso)?.isG10 ? 0 : 1;
      const gb = countryByIso.get(b.series.countryIso)?.isG10 ? 0 : 1;
      if (ga !== gb) return ga - gb;
      const nameA = countryByIso.get(a.series.countryIso)?.name ?? a.series.countryName;
      const nameB = countryByIso.get(b.series.countryIso)?.name ?? b.series.countryName;
      const cmpName = nameA.localeCompare(nameB);
      if (cmpName !== 0) return cmpName;
      const cmpIso = a.series.countryIso.localeCompare(b.series.countryIso);
      if (cmpIso !== 0) return cmpIso;
      // 3. Within same economy & day: Indicator A -> Z
      return a.series.shortName.localeCompare(b.series.shortName);
    });

    const visible = sorted.slice(0, calendarLimit);
    const days: {
      date: string;
      label: string;
      improving: number;
      declining: number;
      totalInDay: number;
      items: EvaluatedChange[];
    }[] = [];

    const totalByDay = new Map<string, { total: number; improving: number; declining: number }>();
    for (const ev of sorted) {
      let bucket = totalByDay.get(ev.latestDate);
      if (!bucket) {
        bucket = { total: 0, improving: 0, declining: 0 };
        totalByDay.set(ev.latestDate, bucket);
      }
      bucket.total += 1;
      if (ev.direction === "improving") bucket.improving += 1;
      else if (ev.direction === "declining") bucket.declining += 1;
    }

    for (const ev of visible) {
      let last = days[days.length - 1];
      if (!last || last.date !== ev.latestDate) {
        const totals = totalByDay.get(ev.latestDate);
        last = {
          date: ev.latestDate,
          label: formatCalendarDay(ev.latestDate),
          improving: totals?.improving ?? 0,
          declining: totals?.declining ?? 0,
          totalInDay: totals?.total ?? 0,
          items: [],
        };
        days.push(last);
      }
      last.items.push(ev);
    }

    return {
      totalCount: sorted.length,
      visibleCount: visible.length,
      days,
    };
  }, [evaluated.allItems, calendarDirection, calendarLimit, countryByIso]);

  const drillItems = useMemo<EvaluatedChange[]>(() => {
    if (!selectedCell) return [];
    if (selectedCell.theme === "ALL") {
      return evaluated.rowTotals.get(selectedCell.iso)?.items ?? [];
    }
    return evaluated.cellMap.get(`${selectedCell.iso}|${selectedCell.theme}`)?.items ?? [];
  }, [selectedCell, evaluated]);

  if (!shard) {
    return (
      <Card className="text-xs text-slate-300">
        Loading Since-Date Theme Change Tracker shard (
        <code className="text-cyan-300">overview/change_tracker.json</code>)...
      </Card>
    );
  }

  const inspectorTitle = selectedCell
    ? `${selectedCell.iso} — ${countryByIso.get(selectedCell.iso)?.name ?? selectedCell.iso}`
    : "Chronological Changes";

  const renderCalendarFeed = (variant: "desktop" | "mobile") => (
    <div className="min-w-0 space-y-2.5">
      <div className="flex min-w-0 flex-col gap-2 border-b border-slate-800 pb-2.5">
        <div className="flex min-w-0 items-start justify-between gap-2">
          <div className="min-w-0">
            <h3 className="flex items-center gap-1.5 text-sm font-semibold text-white">
              <CalendarDays className="h-4 w-4 shrink-0 text-cyan-400" />
              <span className="truncate">Chronological Changes</span>
            </h3>
            <p className="mt-0.5 text-[11px] text-slate-400">
              {chronologicalFeed.totalCount.toLocaleString()} published prints since {sinceDate} ·
              excl. market prices · G10 first, A–Z
            </p>
          </div>
          <span className="shrink-0 rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
            {dateBasis === "release" ? "Release" : "Ref Period"}
          </span>
        </div>

        <Segmented
          options={CALENDAR_FILTER_OPTIONS}
          value={calendarDirection}
          onChange={setCalendarDirection}
          ariaLabel="Filter chronological changes by direction"
          className="w-full"
        />
      </div>

      {chronologicalFeed.days.length === 0 ? (
        <div className="py-8 text-center text-xs text-slate-400">
          No indicator changes match the current filters since{" "}
          <span className="font-mono text-cyan-200">{sinceDate}</span>.
        </div>
      ) : (
        <div
          data-scroll-restore={variant === "mobile" ? "change-monitor-calendar-mobile" : undefined}
          className={
            variant === "mobile"
              ? "-mx-3 max-h-[600px] overflow-x-hidden overflow-y-auto md:-mx-4"
              : "-mx-4"
          }
        >
          {chronologicalFeed.days.map((day) => (
            <div key={day.date}>
              <div className="sticky top-0 z-10 flex items-center justify-between gap-2 border-y border-slate-700/80 bg-slate-950/95 px-3 py-1.5 backdrop-blur-xs">
                <span className="truncate font-mono text-[11px] font-semibold text-cyan-200">
                  {day.label}
                </span>
                <span className="shrink-0 font-mono text-[11px] text-slate-400">
                  {day.totalInDay}
                  {(day.improving > 0 || day.declining > 0) && (
                    <>
                      {" · "}
                      <span className="text-emerald-300">+{day.improving}</span>
                      <span className="text-slate-500">/</span>
                      <span className="text-rose-300">-{day.declining}</span>
                    </>
                  )}
                </span>
              </div>

              <div className="divide-y divide-slate-800/75">
                {day.items.map((item) => {
                  const deltaClass =
                    item.direction === "improving"
                      ? "bg-emerald-500/16 text-emerald-200 border-emerald-500/40"
                      : item.direction === "declining"
                        ? "bg-rose-500/16 text-rose-200 border-rose-500/40"
                        : "bg-sky-500/16 text-sky-200 border-sky-500/40";
                  const isG10 = countryByIso.get(item.series.countryIso)?.isG10;
                  const unitSuffix = item.series.displayUnit.startsWith("%")
                    ? "pp"
                    : "";

                  return (
                    <button
                      key={`${day.date}-${item.series.canonicalId}`}
                      type="button"
                      onClick={() =>
                        onJumpToSeries(
                          item.series.countryIso,
                          item.series.indicatorCode,
                          `Change Monitor · ${day.date}`,
                        )
                      }
                      title={`${item.series.countryName} (${item.series.countryIso}) — ${item.series.shortName}: ${item.baselineVal.toFixed(2)} → ${item.latestVal.toFixed(2)} ${item.series.displayUnit}`}
                      className="flex w-full min-w-0 items-start justify-between gap-2 px-3 py-2 text-left transition hover:bg-slate-800/70 focus:bg-slate-800/70 focus:outline-none"
                    >
                      <div className="min-w-0 flex-1">
                        <div className="flex min-w-0 items-center gap-1.5">
                          <span
                            className={`shrink-0 font-mono text-xs font-bold ${
                              isG10 ? "text-cyan-300" : "text-slate-200"
                            }`}
                          >
                            {item.series.countryIso}
                          </span>
                          <span className="truncate text-[11px] text-slate-400">
                            {item.series.countryName}
                          </span>
                          <span className="shrink-0 font-mono text-[10px] text-slate-500">
                            · {compactPeriod(item.series.latestPeriod)}
                          </span>
                        </div>
                        <div className="mt-0.5 truncate text-xs font-medium text-slate-100">
                          {item.series.shortName}
                        </div>
                      </div>

                      <div className="shrink-0 text-right font-mono">
                        <div className="flex items-center justify-end gap-1.5">
                          <span className="text-xs font-semibold text-white">
                            {compactNumber(item.latestVal)}
                            <span className="ml-0.5 text-[10px] font-normal text-slate-400">
                              {item.series.displayUnit}
                            </span>
                          </span>
                          <span
                            className={`rounded border px-1 py-0.5 text-[10px] font-semibold leading-none ${deltaClass}`}
                          >
                            {item.delta > 0 ? "+" : ""}
                            {compactNumber(item.delta)}
                            {unitSuffix}
                          </span>
                        </div>
                        <div className="mt-0.5 text-[10px] text-slate-400">
                          prev {compactNumber(item.baselineVal)}
                          {item.series.revisionDelta !== null &&
                            Math.abs(item.series.revisionDelta) > 1e-4 && (
                              <span className="ml-1 text-indigo-300">
                                · rev {item.series.revisionDelta > 0 ? "+" : ""}
                                {compactNumber(item.series.revisionDelta)}
                              </span>
                            )}
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          ))}

          {chronologicalFeed.visibleCount < chronologicalFeed.totalCount && (
            <div className="flex items-center justify-between gap-2 border-t border-slate-800 px-3 py-2.5">
              <span className="font-mono text-[11px] text-slate-400">
                Showing {chronologicalFeed.visibleCount} of {chronologicalFeed.totalCount}
              </span>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setCalendarLimit((n) => n + DEFAULT_CALENDAR_LIMIT)}
                  className="min-h-7 rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] font-medium text-slate-200 transition hover:bg-slate-800"
                >
                  +{Math.min(DEFAULT_CALENDAR_LIMIT, chronologicalFeed.totalCount - chronologicalFeed.visibleCount)} more
                </button>
                <button
                  type="button"
                  onClick={() => setCalendarLimit(chronologicalFeed.totalCount)}
                  className="min-h-7 rounded-md border border-cyan-500/40 bg-cyan-500/15 px-2 py-1 text-[11px] font-medium text-cyan-100 transition hover:bg-cyan-500/25"
                >
                  Show all
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );

  return (
    <section className="space-y-4">
      {/* Control Strip: Date Picker + Quick Presets + Basis + Tier/Region/Search */}
      <Card className="space-y-3">
        <div className="grid min-w-0 grid-cols-1 gap-3 lg:flex lg:flex-wrap lg:items-start lg:justify-between">
          <div className="min-w-0 space-y-2">
            <div className="flex min-w-0 flex-wrap items-center gap-2">
              <CalendarClock className="h-4 w-4 shrink-0 text-cyan-400" />
              <label htmlFor="changes-since-input" className="shrink-0 text-xs font-semibold text-white">
                <span className="sm:hidden">Since:</span>
                <span className="hidden sm:inline">Changes Since:</span>
              </label>
              <input
                id="changes-since-input"
                type="date"
                value={sinceDate}
                max={asOfDate}
                onChange={(e) => e.target.value && setSinceDate(e.target.value)}
                className="min-h-8 min-w-0 flex-1 rounded-lg border border-cyan-500/50 bg-slate-950 px-2.5 py-1 font-mono text-xs text-cyan-200 focus:border-cyan-400 focus:outline-none sm:flex-none"
              />
            </div>

            <div className="grid grid-cols-5 gap-1 sm:flex sm:flex-wrap sm:items-center sm:gap-1.5">
              {[
                { label: "-3D", dt: offsetIsoDate(asOfDate, 3) },
                { label: "-5D", dt: offsetIsoDate(asOfDate, 5) },
                { label: "-7D", dt: offsetIsoDate(asOfDate, 7) },
                { label: "-10D", dt: offsetIsoDate(asOfDate, 10) },
                { label: "-14D", dt: offsetIsoDate(asOfDate, 14) },
                { label: "-30D", dt: offsetIsoDate(asOfDate, 30) },
                { label: "-60D", dt: offsetIsoDate(asOfDate, 60) },
                { label: "-90D", dt: offsetIsoDate(asOfDate, 90) },
                { label: "-6M", dt: offsetIsoDate(asOfDate, 180) },
                { label: "YTD", dt: `${curYear}-01-01` },
              ].map((p) => (
                <button
                  key={p.label}
                  type="button"
                  onClick={() => setSinceDate(p.dt)}
                  className={`min-h-8 min-w-0 truncate rounded-md border px-1.5 py-1 text-xs font-medium transition sm:px-2 ${
                    sinceDate === p.dt
                      ? "border-cyan-400/70 bg-cyan-500/20 text-cyan-100"
                      : "border-slate-700 bg-slate-950 text-slate-300 hover:bg-slate-800 hover:text-white"
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          <div className="min-w-0 space-y-1.5 lg:max-w-md lg:text-right">
            <div className="flex min-w-0 flex-col gap-1 sm:flex-row sm:items-center sm:justify-end sm:gap-2">
              <span className="text-xs font-medium text-slate-300">Basis:</span>
              <Segmented
                options={BASIS_OPTIONS}
                value={dateBasis}
                onChange={setDateBasis}
                accent="indigo"
                ariaLabel="Change comparison basis"
                className="w-full sm:w-72"
              />
            </div>
            <p className="text-[11px] leading-snug text-slate-300">
              {dateBasis === "release"
                ? "Tracks prints released after the chosen date (includes lagged Q2/Q3 macro releases)."
                : "Tracks observations whose reference period ended after the chosen date."}
            </p>
          </div>
        </div>

        <CardSection className="flex min-w-0 flex-col gap-2 lg:flex-row lg:items-center lg:justify-between">
          <TierRegionFilter
            tier={tierFilter}
            onTierChange={setTierFilter}
            region={regionFilter}
            onRegionChange={setRegionFilter}
            totalCount={activeCount}
          />

          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search economy (e.g. USA, Brazil)..."
            className="min-h-8 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100 placeholder:text-slate-400 focus:border-cyan-400 focus:outline-none lg:w-56"
          />
        </CardSection>
      </Card>

      {/* Summary KPI + Hoisted 7-Theme Global Breadth Strip */}
      <Card className="space-y-3">
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
          <div className="min-w-0">
            <div className="truncate text-[11px] text-slate-400">Updated Since {sinceDate}</div>
            <div className="mt-0.5 font-mono text-base font-bold text-white sm:text-lg">
              {evaluated.totalUpdated.toLocaleString()}
            </div>
          </div>
          <div className="min-w-0">
            <div className="truncate text-[11px] text-emerald-300">Improving</div>
            <div className="mt-0.5 flex items-baseline gap-1.5 font-mono text-base font-bold text-emerald-300 sm:text-lg">
              <span>+{evaluated.totalImproving}</span>
              <span className="text-xs font-normal text-emerald-300/80">
                {evaluated.totalUpdated
                  ? `${Math.round((evaluated.totalImproving / evaluated.totalUpdated) * 100)}%`
                  : "0%"}
              </span>
            </div>
          </div>
          <div className="min-w-0">
            <div className="truncate text-[11px] text-rose-300">Declining</div>
            <div className="mt-0.5 flex items-baseline gap-1.5 font-mono text-base font-bold text-rose-300 sm:text-lg">
              <span>-{evaluated.totalDeclining}</span>
              <span className="text-xs font-normal text-rose-300/80">
                {evaluated.totalUpdated
                  ? `${Math.round((evaluated.totalDeclining / evaluated.totalUpdated) * 100)}%`
                  : "0%"}
              </span>
            </div>
          </div>
          <div className="min-w-0">
            <div className="truncate text-[11px] text-slate-400">Neutral / Market</div>
            <div className="mt-0.5 font-mono text-base font-bold text-cyan-300 sm:text-lg">
              {evaluated.totalNeutral}
            </div>
          </div>
          <div className="col-span-2 min-w-0 sm:col-span-1">
            <div className="truncate text-[11px] text-slate-400">Vintage Revisions</div>
            <div className="mt-0.5 font-mono text-base font-bold text-indigo-300 sm:text-lg">
              {evaluated.totalRevisions}
            </div>
          </div>
        </div>

        {/* Top 7-Theme Breadth Totals (visible immediately without scrolling past 49 rows) */}
        <CardSection>
          <div className="mb-1.5 text-[11px] font-semibold text-slate-400">
            Global Theme Breadth (Up / Down):
          </div>
          <div className="grid grid-cols-2 gap-1.5 min-[380px]:grid-cols-4 md:grid-cols-7">
            {themes.map((th) => {
              const tt = evaluated.themeTotals.get(th.code);
              return (
                <div
                  key={th.code}
                  className="min-w-0 rounded-lg border border-slate-800 bg-slate-950/75 px-2 py-1.5"
                >
                  <div className="truncate text-[11px] font-medium text-slate-300">
                    {shortThemeLabel(th.code, th.label)}
                  </div>
                  <div className="mt-0.5 font-mono text-xs font-semibold">
                    {tt ? (
                      <>
                        <span className="text-emerald-300">+{tt.improving}</span>
                        <span className="mx-0.5 text-slate-500">/</span>
                        <span className="text-rose-300">-{tt.declining}</span>
                      </>
                    ) : (
                      <span className="text-slate-500">—</span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </CardSection>
      </Card>

      {/* Main Split: Zero-Scroll Heatmap + ResponsiveInspector (Bottom-sheet <xl, Sticky side panel xl:+) */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <Card className="self-start xl:col-span-8">
          <CardBleed>
            {/* MOBILE VIEW (<md): Zero-scroll 2-Line Economy Heat Rows with 7 clickable theme tiles */}
            <div className="divide-y divide-slate-800 md:hidden">
              {evaluated.groupedCountries.map((grp) => (
                <div key={grp.region}>
                  <div className="bg-slate-800/85 px-3 py-1.5 text-[11px] font-bold tracking-wider text-cyan-200 uppercase">
                    {grp.region} ({grp.isos.length})
                  </div>
                  <div className="divide-y divide-slate-800/80">
                    {grp.isos.map((iso) => {
                      const c = countryByIso.get(iso);
                      const rt = evaluated.rowTotals.get(iso);
                      const isRowSel = selectedCell?.iso === iso;
                      return (
                        <div
                          key={iso}
                          className={`px-3 py-2.5 ${isRowSel ? "bg-cyan-500/10" : ""}`}
                        >
                          <button
                            type="button"
                            onClick={() => setSelectedCell({ iso, theme: "ALL" })}
                            className="flex w-full min-w-0 items-center justify-between gap-2 text-left"
                          >
                            <span className="min-w-0 truncate">
                              <span className="font-mono text-xs font-bold text-white">{iso}</span>{" "}
                              <span className="text-xs text-slate-300">{c?.name ?? iso}</span>
                            </span>
                            <span className="shrink-0 font-mono text-xs">
                              {rt ? (
                                <span className="inline-flex items-center gap-1">
                                  <span className="text-emerald-300">+{rt.improving}</span>
                                  <span className="text-slate-500">/</span>
                                  <span className="text-rose-300">-{rt.declining}</span>
                                  <span
                                    className={`rounded border px-1.5 py-0.5 text-[11px] font-semibold ${
                                      rt.net > 0
                                        ? "border-emerald-500/45 bg-emerald-500/18 text-emerald-200"
                                        : rt.net < 0
                                          ? "border-rose-500/45 bg-rose-500/18 text-rose-200"
                                          : "border-slate-600 bg-slate-800 text-slate-200"
                                    }`}
                                  >
                                    {rt.net > 0 ? `+${rt.net}` : rt.net}
                                  </span>
                                </span>
                              ) : (
                                <span className="text-slate-500">0</span>
                              )}
                            </span>
                          </button>

                          {/* 7 Theme Heat Tiles fitting 270px at 320px */}
                          <div className="mt-1.5 grid grid-cols-7 gap-1">
                            {themes.map((th) => {
                              const cell = evaluated.cellMap.get(`${iso}|${th.code}`);
                              const active =
                                selectedCell?.iso === iso && selectedCell?.theme === th.code;
                              const netText =
                                !cell || cell.updated === 0
                                  ? "—"
                                  : cell.net > 0
                                    ? `+${cell.net}`
                                    : cell.net < 0
                                      ? `${cell.net}`
                                      : "0";
                              return (
                                <button
                                  key={th.code}
                                  type="button"
                                  onClick={() => setSelectedCell({ iso, theme: th.code })}
                                  title={`${iso} — ${th.label}`}
                                  className={`flex min-h-11 min-w-0 flex-col items-center justify-center rounded border px-0.5 py-1 font-mono transition ${cellHeatClass(cell)} ${
                                    active ? "ring-2 ring-cyan-400" : ""
                                  }`}
                                >
                                  <span className="text-[11px] leading-none font-medium text-slate-300">
                                    {microThemeLabel(th.code)}
                                  </span>
                                  <span className="mt-1 text-[11px] leading-none font-bold">
                                    {netText}
                                  </span>
                                </button>
                              );
                            })}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>

            {/* TABLET & DESKTOP VIEW (md:+): Native zero-scroll 9-column table-fixed matrix */}
            <div className="hidden md:block">
              <table className="w-full table-fixed text-left text-xs">
                <thead className="border-b border-slate-700 bg-slate-900 text-[11px] text-slate-300">
                  <tr>
                    <th className="w-[18%] px-3 py-2.5 font-semibold text-white">Economy</th>
                    {themes.map((th) => (
                      <th key={th.code} className="w-[10%] px-1 py-2.5 text-center font-semibold">
                        <div className="truncate">{shortThemeLabel(th.code, th.label)}</div>
                      </th>
                    ))}
                    <th className="w-[12%] px-3 py-2.5 text-right font-semibold text-white">
                      Total ↑/↓
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {evaluated.groupedCountries.map((grp) => (
                    <Fragment key={grp.region}>
                      <tr className="bg-slate-800/80 text-[11px] font-bold tracking-wider text-cyan-200 uppercase">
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
                            className={`hover:bg-slate-800/50 ${
                              isRowSel ? "bg-cyan-500/10 ring-1 ring-cyan-500/35" : ""
                            }`}
                          >
                            <td
                              onClick={() => setSelectedCell({ iso, theme: "ALL" })}
                              className="cursor-pointer truncate px-3 py-1.5 hover:text-cyan-300"
                              title={`${iso} — ${c?.name ?? iso}`}
                            >
                              <span className="font-mono font-semibold text-white">{iso}</span>
                              <span className="ml-1.5 text-slate-300">{c?.name ?? iso}</span>
                            </td>
                            {themes.map((th) => {
                              const cell = evaluated.cellMap.get(`${iso}|${th.code}`);
                              const active =
                                selectedCell?.iso === iso && selectedCell?.theme === th.code;
                              return (
                                <td key={th.code} className="p-1 text-center">
                                  <button
                                    type="button"
                                    onClick={() => setSelectedCell({ iso, theme: th.code })}
                                    className={`w-full rounded border px-1 py-1.5 font-mono text-[11px] transition ${cellHeatClass(cell)} ${
                                      active ? "ring-2 ring-cyan-400" : "hover:brightness-125"
                                    }`}
                                    title={
                                      cell
                                        ? `${iso} ${th.label}: +${cell.improving} improving, -${cell.declining} declining, ${cell.neutral} neutral`
                                        : `${iso} ${th.label}: No updates since ${sinceDate}`
                                    }
                                  >
                                    {!cell || cell.updated === 0 ? (
                                      <span className="text-slate-500">—</span>
                                    ) : (
                                      <div className="flex flex-col items-center leading-tight">
                                        <span className="font-semibold">
                                          <span className="text-emerald-200">+{cell.improving}</span>
                                          <span className="mx-0.5 text-slate-400">/</span>
                                          <span className="text-rose-200">-{cell.declining}</span>
                                        </span>
                                        {cell.neutral > 0 && (
                                          <span className="mt-0.5 text-[11px] text-sky-200">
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
                              className="cursor-pointer px-2.5 py-1.5 text-right font-mono"
                            >
                              {rt ? (
                                <span className="inline-flex flex-wrap items-center justify-end gap-1">
                                  <span className="text-emerald-300">+{rt.improving}</span>
                                  <span className="text-slate-400">/</span>
                                  <span className="text-rose-300">-{rt.declining}</span>
                                  <span
                                    className={`rounded border px-1 py-0.5 text-[11px] font-medium ${
                                      rt.net > 0
                                        ? "border-emerald-500/45 bg-emerald-500/18 text-emerald-200"
                                        : rt.net < 0
                                          ? "border-rose-500/45 bg-rose-500/18 text-rose-200"
                                          : "border-slate-600 bg-slate-800 text-slate-200"
                                    }`}
                                  >
                                    {rt.net > 0 ? `+${rt.net}` : rt.net}
                                  </span>
                                </span>
                              ) : (
                                <span className="text-slate-500">0</span>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </Fragment>
                  ))}
                </tbody>
              </table>
            </div>
          </CardBleed>
        </Card>

        {/* Mobile/Tablet Chronological Changes Calendar (second table directly below heatmap on < xl) */}
        <Card className="xl:hidden">{renderCalendarFeed("mobile")}</Card>

        {/* Accessible Inspector (Bottom-sheet < xl; Sticky side panel xl:+ showing Chronological Calendar by default or Cell Inspector on click) */}
        <ResponsiveInspector
          open={Boolean(selectedCell)}
          onClose={() => setSelectedCell(null)}
          title={inspectorTitle}
          className="xl:col-span-4"
          scrollRestoreKey="change-monitor-calendar-desktop"
          emptyState={renderCalendarFeed("desktop")}
        >
          {selectedCell && (
            <div className="min-w-0 space-y-3">
              <div className="flex min-w-0 items-start justify-between gap-2 border-b border-slate-700 pb-2.5">
                <div className="min-w-0">
                  <button
                    type="button"
                    onClick={() => setSelectedCell(null)}
                    className="mb-1.5 hidden items-center gap-1 rounded-md border border-cyan-500/40 bg-cyan-500/15 px-2 py-0.5 text-[11px] font-medium text-cyan-100 transition hover:bg-cyan-500/25 xl:inline-flex"
                  >
                    <ArrowLeft className="h-3 w-3 shrink-0" />
                    <span>All Chronological Changes</span>
                  </button>
                  <h3 className="truncate text-sm font-semibold text-white">{inspectorTitle}</h3>
                  <p className="mt-0.5 text-xs text-slate-300">
                    {selectedCell.theme === "ALL"
                      ? "All 7 Themes"
                      : (themes.find((t) => t.code === selectedCell.theme)?.label ??
                        selectedCell.theme)}{" "}
                    · {drillItems.length} changed since {sinceDate}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setSelectedCell(null)}
                  aria-label="Close inspector"
                  className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700 hover:text-white"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>

              {drillItems.length === 0 ? (
                <div className="py-6 text-center text-xs text-slate-400">
                  No indicator changes recorded in this cell since {sinceDate}.
                </div>
              ) : (
                <div className="divide-y divide-slate-800">
                  {[...drillItems]
                    .sort((a, b) => b.latestDate.localeCompare(a.latestDate))
                    .map((item) => {
                      const dirBadge =
                        item.direction === "improving"
                          ? "border-emerald-500/50 bg-emerald-500/18 text-emerald-200"
                          : item.direction === "declining"
                            ? "border-rose-500/50 bg-rose-500/18 text-rose-200"
                            : "border-sky-500/50 bg-sky-500/18 text-sky-200";
                      const deltaClass =
                        item.direction === "improving"
                          ? "text-emerald-300"
                          : item.direction === "declining"
                            ? "text-rose-300"
                            : "text-cyan-300";
                      return (
                        <div key={item.series.canonicalId} className="min-w-0 py-2.5 text-xs">
                          <div className="flex min-w-0 items-start justify-between gap-2">
                            <div className="min-w-0">
                              <div className="break-words font-semibold text-white">
                                {item.series.shortName}
                              </div>
                              <div className="mt-0.5 text-[11px] text-slate-300">
                                {shortThemeLabel(item.series.category, item.series.categoryLabel)} ·{" "}
                                {item.series.latestPeriod} · Rel {item.latestDate}
                              </div>
                            </div>
                            <span
                              className={`inline-flex shrink-0 items-center gap-0.5 rounded border px-1.5 py-0.5 text-[11px] font-medium tracking-wide ${dirBadge}`}
                            >
                              {item.direction === "improving" && (
                                <ArrowUpRight className="h-3 w-3" />
                              )}
                              {item.direction === "declining" && (
                                <ArrowDownRight className="h-3 w-3" />
                              )}
                              {item.direction === "neutral" && <Minus className="h-3 w-3" />}
                              {item.direction}
                            </span>
                          </div>
                          <div className="mt-1.5 flex min-w-0 flex-wrap items-center justify-between gap-2 font-mono text-xs">
                            <div className="min-w-0 break-words text-slate-200">
                              <span className="text-slate-400">{item.baselineVal.toFixed(2)}</span>
                              <span className="mx-1 text-slate-500">→</span>
                              <span className="font-bold text-white">
                                {item.latestVal.toFixed(2)} {item.series.displayUnit}
                              </span>
                              <span className={`ml-1.5 font-semibold ${deltaClass}`}>
                                ({item.delta > 0 ? "+" : ""}
                                {item.delta.toFixed(2)})
                              </span>
                            </div>
                            <button
                              type="button"
                              onClick={() =>
                                onJumpToSeries(
                                  item.series.countryIso,
                                  item.series.indicatorCode,
                                  `${item.series.countryIso} · ${shortThemeLabel(item.series.category)}`,
                                )
                              }
                              className="inline-flex shrink-0 items-center gap-1 text-[11px] font-medium text-cyan-300 hover:underline"
                            >
                              Chart <ExternalLink className="h-3 w-3" />
                            </button>
                          </div>
                          {item.series.revisionDelta !== null &&
                            Math.abs(item.series.revisionDelta) > 1e-4 && (
                              <div className="mt-1 font-mono text-[11px] text-indigo-200">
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
        </ResponsiveInspector>
      </div>
    </section>
  );
}
