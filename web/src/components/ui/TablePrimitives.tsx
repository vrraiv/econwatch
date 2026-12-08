import { useEffect, useState, type ReactNode } from "react";
import { ArrowDown, ArrowUp } from "lucide-react";

export interface TableLensOption<L extends string> {
  id: L;
  label: string;
  shortLabel?: string;
}

/**
 * Manages a responsive table lens state: defaults to `allLens` on wide viewports (`>= wideMinPx`)
 * when provided, and automatically falls back to `defaultNarrowLens` whenever the viewport shrinks
 * below `wideMinPx` so narrow viewports never stay stuck on a wide `"All"` column mode.
 */
export function useResponsiveLens<L extends string>(
  defaultNarrowLens: L,
  allLens?: L,
  wideMinPx = 1280,
): [L, (next: L) => void] {
  const [lens, setLens] = useState<L>(() => {
    if (allLens && typeof window !== "undefined" && window.innerWidth >= wideMinPx) {
      return allLens;
    }
    return defaultNarrowLens;
  });

  useEffect(() => {
    if (!allLens || typeof window === "undefined") return;
    const onResize = () => {
      if (window.innerWidth < wideMinPx) {
        setLens((cur) => (cur === allLens ? defaultNarrowLens : cur));
      }
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [allLens, defaultNarrowLens, wideMinPx]);

  return [lens, setLens];
}

interface LensSwitcherBarProps<L extends string> {
  lenses: readonly TableLensOption<L>[];
  activeLens: L;
  onChange: (next: L) => void;
  allLens?: {
    id: L;
    label: string;
    minScreen?: "lg" | "xl" | "2xl";
  };
  label?: string;
  className?: string;
}

export function LensSwitcherBar<L extends string>({
  lenses,
  activeLens,
  onChange,
  allLens,
  label = "Columns:",
  className = "",
}: LensSwitcherBarProps<L>) {
  const allVisibility =
    allLens?.minScreen === "2xl"
      ? "hidden 2xl:inline-flex"
      : allLens?.minScreen === "lg"
        ? "hidden lg:inline-flex"
        : "hidden xl:inline-flex";

  return (
    <div className={`flex min-w-0 flex-wrap items-center gap-1.5 ${className}`}>
      {label && <span className="text-[11px] font-semibold text-slate-400">{label}</span>}
      <div className="flex min-w-0 flex-wrap items-center gap-1 rounded-lg border border-slate-700/90 bg-slate-950 p-0.5">
        {lenses.map((item) => {
          const active = activeLens === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onChange(item.id)}
              className={`min-h-7 min-w-0 rounded-md px-2 py-1 text-[11px] font-medium transition sm:px-2.5 ${
                active
                  ? "bg-cyan-500/20 text-cyan-100 ring-1 ring-cyan-500/45"
                  : "text-slate-300 hover:bg-slate-800 hover:text-white"
              }`}
            >
              <span className="sm:hidden">{item.shortLabel ?? item.label}</span>
              <span className="hidden sm:inline">{item.label}</span>
            </button>
          );
        })}
        {allLens && (
          <button
            type="button"
            onClick={() => onChange(allLens.id)}
            className={`${allVisibility} min-h-7 items-center rounded-md px-2.5 py-1 text-[11px] font-medium transition ${
              activeLens === allLens.id
                ? "bg-indigo-500/25 text-indigo-100 ring-1 ring-indigo-500/50"
                : "text-slate-300 hover:bg-slate-800 hover:text-white"
            }`}
          >
            {allLens.label}
          </button>
        )}
      </div>
    </div>
  );
}

export interface SortOption {
  id: string;
  label: string;
}

interface MobileSortSelectProps {
  options: readonly SortOption[];
  sortId: string;
  desc: boolean;
  onChange: (id: string, desc: boolean) => void;
  className?: string;
}

export function MobileSortSelect({
  options,
  sortId,
  desc,
  onChange,
  className = "",
}: MobileSortSelectProps) {
  return (
    <div className={`flex min-w-0 items-center gap-1.5 ${className}`}>
      <span className="shrink-0 text-[11px] font-semibold text-slate-400">Sort:</span>
      <select
        aria-label="Sort column"
        value={sortId}
        onChange={(e) => onChange(e.target.value, desc)}
        className="min-h-8 min-w-0 flex-1 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none sm:w-auto sm:flex-none"
      >
        {options.map((o) => (
          <option key={o.id} value={o.id}>
            {o.label}
          </option>
        ))}
      </select>
      <button
        type="button"
        onClick={() => onChange(sortId, !desc)}
        title={desc ? "Descending (click for ascending)" : "Ascending (click for descending)"}
        aria-label={desc ? "Sort descending" : "Sort ascending"}
        className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-slate-700 bg-slate-950 text-slate-200 transition hover:border-cyan-500/60 hover:text-cyan-200"
      >
        {desc ? <ArrowDown className="h-3.5 w-3.5" /> : <ArrowUp className="h-3.5 w-3.5" />}
      </button>
    </div>
  );
}

export interface DetailMetricItem {
  label: string;
  value: ReactNode;
}

interface InlineDetailRowProps {
  colSpan: number;
  title: ReactNode;
  subtitle?: ReactNode;
  metrics: DetailMetricItem[];
  actions?: ReactNode;
  footer?: ReactNode;
}

/**
 * Standardized inline expandable row showing all columns of a wide matrix in a zero-overflow
 * 2/3/4-column scorecard + explicit chart-reveal / navigation CTA.
 */
export function InlineDetailRow({
  colSpan,
  title,
  subtitle,
  metrics,
  actions,
  footer,
}: InlineDetailRowProps) {
  return (
    <tr className="bg-slate-950/90 font-sans">
      <td colSpan={colSpan} className="border-y border-cyan-500/35 px-3 py-2.5 md:px-4">
        <div className="min-w-0 space-y-2.5">
          <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
            <div className="min-w-0">
              <div className="text-xs font-semibold text-white">{title}</div>
              {subtitle && <div className="text-[11px] text-slate-300">{subtitle}</div>}
            </div>
            {actions && <div className="flex flex-wrap items-center gap-1.5">{actions}</div>}
          </div>

          <div className="grid min-w-0 grid-cols-2 gap-x-3 gap-y-1.5 sm:grid-cols-3 lg:grid-cols-4">
            {metrics.map((m, idx) => (
              <div
                key={`${m.label}-${idx}`}
                className="min-w-0 rounded-md border border-slate-800/90 bg-slate-900/75 px-2 py-1"
              >
                <div className="truncate text-[11px] text-slate-400">{m.label}</div>
                <div className="mt-0.5 break-words font-mono text-xs font-medium text-slate-100">
                  {m.value}
                </div>
              </div>
            ))}
          </div>

          {footer && <div className="text-[11px] text-slate-300">{footer}</div>}
        </div>
      </td>
    </tr>
  );
}
