import { useMemo, useState } from "react";
import { Check, ChevronDown, Globe, Layers, Search, X } from "lucide-react";
import type { CountryMeta, SeriesDetail } from "../../types";
import { ModalSheet } from "./DetailSheet";
import { TierRegionFilter } from "./TierRegionFilter";
import {
  compactNumber,
  compactPeriod,
  filterCountries,
  shortThemeLabel,
  type RegionFilter,
  type TierFilter,
} from "./constants";

interface SingleEconomyPickerProps {
  countries: CountryMeta[];
  selectedIso: string;
  onSelect: (iso3: string) => void;
  quickIsos?: string[];
}

/**
 * Unified mobile + desktop single-economy picker (`By Economy`), replacing both the overflowing
 * mobile `<select>` and the 49-country desktop chip wall.
 */
export function SingleEconomyPicker({
  countries,
  selectedIso,
  onSelect,
  quickIsos = ["USA", "EA20", "CHN", "JPN", "GBR", "DEU", "IND", "CAN"],
}: SingleEconomyPickerProps) {
  const [open, setOpen] = useState(false);
  const [tier, setTier] = useState<TierFilter>("ALL");
  const [region, setRegion] = useState<RegionFilter>("ALL");
  const [search, setSearch] = useState("");

  const active = useMemo(
    () => countries.find((c) => c.iso3 === selectedIso) ?? countries[0] ?? null,
    [countries, selectedIso],
  );

  const filtered = useMemo(
    () => filterCountries(countries, tier, region, search),
    [countries, tier, region, search],
  );

  const quickList = useMemo(
    () => countries.filter((c) => quickIsos.includes(c.iso3)),
    [countries, quickIsos],
  );

  return (
    <div className="min-w-0 space-y-2">
      <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
        <button
          type="button"
          onClick={() => setOpen(true)}
          className="flex min-h-9 w-full min-w-0 items-center justify-between gap-2 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-left transition hover:border-cyan-500/60 sm:w-auto sm:min-w-[250px]"
        >
          <span className="flex min-w-0 items-center gap-2">
            <Globe className="h-4 w-4 shrink-0 text-cyan-300" />
            <span className="font-mono text-xs font-bold text-cyan-300">
              {active?.iso3 ?? selectedIso}
            </span>
            <span className="truncate text-xs font-semibold text-white">
              {active?.name ?? ""}
            </span>
            {active?.activeSeriesCount !== undefined && (
              <span className="shrink-0 font-mono text-[11px] text-slate-400">
                ({active.activeSeriesCount})
              </span>
            )}
          </span>
          <span className="inline-flex shrink-0 items-center gap-1 text-[11px] font-medium text-cyan-300">
            Switch
            <ChevronDown className="h-3.5 w-3.5" />
          </span>
        </button>

        {/* Quick 1-tap major economies on tablet/desktop (zero overflow; hidden on narrow mobile) */}
        <div className="hidden min-w-0 flex-wrap items-center gap-1 md:flex">
          {quickList.map((c) => {
            const isSel = c.iso3 === selectedIso;
            return (
              <button
                key={c.iso3}
                type="button"
                onClick={() => onSelect(c.iso3)}
                className={`rounded-md px-2 py-1 font-mono text-[11px] font-semibold transition ${
                  isSel
                    ? "bg-cyan-500/20 text-cyan-100 ring-1 ring-cyan-500/50"
                    : "bg-slate-950 text-slate-300 hover:bg-slate-800 hover:text-white"
                }`}
              >
                {c.iso3}
              </button>
            );
          })}
          <button
            type="button"
            onClick={() => setOpen(true)}
            className="rounded-md border border-slate-700 bg-slate-800/80 px-2 py-1 text-[11px] font-medium text-slate-200 hover:border-cyan-500/50 hover:text-white"
          >
            All {countries.length}…
          </button>
        </div>
      </div>

      <ModalSheet
        open={open}
        onClose={() => setOpen(false)}
        title={`Select Economy (${countries.length} Active)`}
        subtitle="Filter by tier, region, or ISO3 / country name"
      >
        <div className="space-y-3">
          <div className="relative">
            <Search className="pointer-events-none absolute top-2.5 left-2.5 h-3.5 w-3.5 text-slate-400" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search ISO or country (e.g. TWN, Brazil)..."
              className="w-full rounded-lg border border-slate-700 bg-slate-950 py-1.5 pr-3 pl-8 text-xs text-slate-100 placeholder:text-slate-400 focus:border-cyan-500 focus:outline-none"
            />
          </div>

          <TierRegionFilter
            tier={tier}
            onTierChange={setTier}
            region={region}
            onRegionChange={setRegion}
            totalCount={countries.length}
          />

          <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3">
            {filtered.map((c) => {
              const isSel = c.iso3 === selectedIso;
              return (
                <button
                  key={c.iso3}
                  type="button"
                  onClick={() => {
                    onSelect(c.iso3);
                    setOpen(false);
                  }}
                  className={`flex min-h-9 min-w-0 items-center justify-between gap-1.5 rounded-lg border px-2.5 py-1.5 text-left text-xs transition ${
                    isSel
                      ? "border-cyan-500/60 bg-cyan-500/18 text-cyan-100"
                      : "border-slate-800 bg-slate-950/90 text-slate-200 hover:border-slate-600 hover:bg-slate-800"
                  }`}
                >
                  <span className="min-w-0 truncate">
                    <span className="font-mono font-bold text-cyan-300">{c.iso3}</span>{" "}
                    <span className="text-slate-200">{c.name}</span>
                  </span>
                  <span className="shrink-0 font-mono text-[11px] text-slate-400">
                    {c.activeSeriesCount ?? ""}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </ModalSheet>
    </div>
  );
}

interface MultiEconomyPickerProps {
  countries: CountryMeta[];
  selectedIsos: string[];
  onChange: (nextIsos: string[]) => void;
  baskets: Record<string, { label: string; isos: string[] }>;
}

/**
 * Unified mobile + desktop multi-economy picker (`By Theme`), replacing the 9-row 49-chip wall
 * with preset baskets, removable active chips, and a searchable multi-select sheet/modal.
 */
export function MultiEconomyPicker({
  countries,
  selectedIsos,
  onChange,
  baskets,
}: MultiEconomyPickerProps) {
  const [open, setOpen] = useState(false);
  const [tier, setTier] = useState<TierFilter>("ALL");
  const [region, setRegion] = useState<RegionFilter>("ALL");
  const [search, setSearch] = useState("");

  const availableSet = useMemo(() => new Set(countries.map((c) => c.iso3)), [countries]);

  const filtered = useMemo(
    () => filterCountries(countries, tier, region, search),
    [countries, tier, region, search],
  );

  const toggleIso = (iso: string) => {
    if (selectedIsos.includes(iso)) {
      if (selectedIsos.length > 1) {
        onChange(selectedIsos.filter((x) => x !== iso));
      }
    } else {
      onChange([...selectedIsos, iso]);
    }
  };

  return (
    <div className="min-w-0 space-y-2">
      {/* Preset baskets */}
      <div className="flex min-w-0 flex-wrap items-center gap-1.5">
        <span className="text-[11px] font-semibold text-slate-400">Presets:</span>
        {Object.entries(baskets).map(([key, b]) => (
          <button
            key={key}
            type="button"
            onClick={() => {
              const valid = b.isos.filter((iso) => availableSet.has(iso));
              if (valid.length > 0) onChange(valid);
            }}
            className="min-h-7 rounded-md border border-slate-700/80 bg-slate-950 px-2 py-1 text-[11px] font-medium text-slate-200 transition hover:border-cyan-500/50 hover:text-cyan-200"
          >
            {b.label}
          </button>
        ))}
        <button
          type="button"
          onClick={() => onChange(countries.filter((c) => c.isG10).map((c) => c.iso3))}
          className="min-h-7 rounded-md border border-slate-700/80 bg-slate-950 px-2 py-1 text-[11px] font-medium text-slate-200 transition hover:border-cyan-500/50 hover:text-cyan-200"
        >
          G10
        </button>
      </div>

      {/* Selected chips + Edit trigger */}
      <div className="flex min-w-0 flex-wrap items-center gap-1.5">
        {selectedIsos.map((iso) => (
          <button
            key={iso}
            type="button"
            onClick={() => toggleIso(iso)}
            title={`Remove ${iso}`}
            className="inline-flex min-h-7 items-center gap-1 rounded-md border border-cyan-500/45 bg-cyan-500/18 px-2 py-0.5 font-mono text-[11px] font-semibold text-cyan-100 hover:bg-cyan-500/28"
          >
            {iso}
            {selectedIsos.length > 1 && <X className="h-3 w-3 text-cyan-300" />}
          </button>
        ))}
        <button
          type="button"
          onClick={() => setOpen(true)}
          className="inline-flex min-h-7 items-center gap-1 rounded-md border border-slate-600 bg-slate-800 px-2.5 py-1 text-[11px] font-semibold text-white transition hover:border-cyan-400 hover:text-cyan-200"
        >
          + Edit Economies ({selectedIsos.length}/{countries.length})
        </button>
      </div>

      <ModalSheet
        open={open}
        onClose={() => setOpen(false)}
        title={`Compare Economies (${selectedIsos.length} Selected)`}
        subtitle="Tap economies to add or remove from comparison chart"
      >
        <div className="space-y-3">
          <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
            <div className="relative min-w-0 flex-1">
              <Search className="pointer-events-none absolute top-2.5 left-2.5 h-3.5 w-3.5 text-slate-400" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search ISO or country..."
                className="w-full rounded-lg border border-slate-700 bg-slate-950 py-1.5 pr-3 pl-8 text-xs text-slate-100 placeholder:text-slate-400 focus:border-cyan-500 focus:outline-none"
              />
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => {
                  const union = Array.from(new Set([...selectedIsos, ...filtered.map((c) => c.iso3)]));
                  if (union.length > 0) onChange(union);
                }}
                className="min-h-8 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:text-white"
              >
                + Filtered ({filtered.length})
              </button>
              <button
                type="button"
                onClick={() => {
                  const fallback = selectedIsos[0] ?? countries[0]?.iso3;
                  if (fallback) onChange([fallback]);
                }}
                className="min-h-8 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-[11px] font-medium text-slate-300 hover:text-white"
              >
                Keep 1
              </button>
            </div>
          </div>

          <TierRegionFilter
            tier={tier}
            onTierChange={setTier}
            region={region}
            onRegionChange={setRegion}
            totalCount={countries.length}
          />

          <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3">
            {filtered.map((c) => {
              const isSel = selectedIsos.includes(c.iso3);
              return (
                <button
                  key={c.iso3}
                  type="button"
                  onClick={() => toggleIso(c.iso3)}
                  className={`flex min-h-9 min-w-0 items-center justify-between gap-1.5 rounded-lg border px-2.5 py-1.5 text-left text-xs transition ${
                    isSel
                      ? "border-cyan-500/60 bg-cyan-500/20 text-cyan-100"
                      : "border-slate-800 bg-slate-950/90 text-slate-200 hover:border-slate-600 hover:bg-slate-800"
                  }`}
                >
                  <span className="min-w-0 truncate">
                    <span className="font-mono font-bold text-cyan-300">{c.iso3}</span>{" "}
                    <span>{c.name}</span>
                  </span>
                  {isSel && <Check className="h-3.5 w-3.5 shrink-0 text-cyan-300" />}
                </button>
              );
            })}
          </div>
        </div>
      </ModalSheet>
    </div>
  );
}

interface MobileIndicatorPickerProps {
  allSeries: SeriesDetail[];
  themes: { code: string; label: string }[];
  selectedCode: string;
  selectedThemeFilter: string;
  onThemeFilterChange: (theme: string) => void;
  onSelectIndicator: (code: string) => void;
}

/**
 * Below `xl`, replaces the 620px stacked indicator sidebar above the chart with a compact trigger bar
 * + searchable bottom-sheet so selecting an indicator immediately reveals the updated chart.
 */
export function MobileIndicatorPicker({
  allSeries,
  themes,
  selectedCode,
  selectedThemeFilter,
  onThemeFilterChange,
  onSelectIndicator,
}: MobileIndicatorPickerProps) {
  const [open, setOpen] = useState(false);
  const [search, setSearch] = useState("");

  const activeSeries = useMemo(
    () => allSeries.find((s) => s.indicatorCode === selectedCode) ?? allSeries[0] ?? null,
    [allSeries, selectedCode],
  );

  const filteredSeries = useMemo(() => {
    const q = search.trim().toLowerCase();
    return allSeries.filter((s) => {
      if (selectedThemeFilter !== "ALL" && s.category !== selectedThemeFilter) return false;
      if (
        q &&
        !s.indicatorName.toLowerCase().includes(q) &&
        !s.indicatorCode.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [allSeries, selectedThemeFilter, search]);

  return (
    <div className="min-w-0 xl:hidden">
      <button
        type="button"
        onClick={() => setOpen(true)}
        className="flex min-h-10 w-full min-w-0 items-center justify-between gap-2 rounded-xl border border-slate-700/80 bg-slate-900 px-3 py-2 text-left transition hover:border-cyan-500/60"
      >
        <span className="flex min-w-0 items-center gap-2">
          <Layers className="h-4 w-4 shrink-0 text-cyan-300" />
          <span className="min-w-0">
            <span className="block truncate text-xs font-semibold text-white">
              {activeSeries?.indicatorName ?? "Select Indicator"}
            </span>
            {activeSeries && (
              <span className="block truncate font-mono text-[11px] text-slate-300">
                {compactNumber(activeSeries.latestValue)} {activeSeries.displayUnit} ·{" "}
                {compactPeriod(activeSeries.latestPeriod)} · {activeSeries.provider}
              </span>
            )}
          </span>
        </span>
        <span className="inline-flex shrink-0 items-center gap-1 rounded-md border border-cyan-500/40 bg-cyan-500/15 px-2 py-1 text-[11px] font-semibold text-cyan-200">
          Series ({allSeries.length})
          <ChevronDown className="h-3.5 w-3.5" />
        </span>
      </button>

      <ModalSheet
        open={open}
        onClose={() => setOpen(false)}
        title={`Select Indicator (${allSeries.length} Live Series)`}
        subtitle="Tap any series to load its full history & vintage stats"
      >
        <div className="space-y-3">
          <div className="relative">
            <Search className="pointer-events-none absolute top-2.5 left-2.5 h-3.5 w-3.5 text-slate-400" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search indicator name or code..."
              className="w-full rounded-lg border border-slate-700 bg-slate-950 py-1.5 pr-3 pl-8 text-xs text-slate-100 placeholder:text-slate-400 focus:border-cyan-500 focus:outline-none"
            />
          </div>

          <div className="grid grid-cols-2 gap-1 sm:grid-cols-4">
            <button
              type="button"
              onClick={() => onThemeFilterChange("ALL")}
              className={`min-h-7 truncate rounded px-2 py-1 text-[11px] font-medium ${
                selectedThemeFilter === "ALL"
                  ? "bg-slate-700 text-white"
                  : "bg-slate-950 text-slate-300 hover:bg-slate-800"
              }`}
            >
              All ({allSeries.length})
            </button>
            {themes.map((th) => (
              <button
                key={th.code}
                type="button"
                onClick={() => onThemeFilterChange(th.code)}
                className={`min-h-7 truncate rounded px-2 py-1 text-[11px] font-medium ${
                  selectedThemeFilter === th.code
                    ? "bg-cyan-500/20 text-cyan-100 ring-1 ring-cyan-500/45"
                    : "bg-slate-950 text-slate-300 hover:bg-slate-800"
                }`}
              >
                {shortThemeLabel(th.code, th.label)}
              </button>
            ))}
          </div>

          <div className="divide-y divide-slate-800/80 rounded-xl border border-slate-800 bg-slate-950/70">
            {filteredSeries.map((s) => {
              const active = s.indicatorCode === selectedCode;
              return (
                <button
                  key={s.seriesUid}
                  type="button"
                  onClick={() => {
                    onSelectIndicator(s.indicatorCode);
                    setOpen(false);
                  }}
                  className={`flex w-full min-w-0 items-center justify-between gap-2 px-3 py-2 text-left transition ${
                    active ? "bg-cyan-500/15" : "hover:bg-slate-800/70"
                  }`}
                >
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-xs font-medium text-slate-100">
                      {s.indicatorName}
                    </div>
                    <div className="truncate font-mono text-[11px] text-slate-400">
                      {s.provider} · {s.frequency} · {s.latestPeriod}
                    </div>
                  </div>
                  <div className="shrink-0 text-right font-mono">
                    <div className="text-xs font-semibold text-cyan-200">
                      {compactNumber(s.latestValue)}
                    </div>
                    <div className="text-[11px] text-slate-400">{s.displayUnit}</div>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      </ModalSheet>
    </div>
  );
}
