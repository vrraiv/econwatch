export interface SegmentedOption<T extends string> {
  value: T;
  label: string;
  shortLabel?: string;
}

interface SegmentedProps<T extends string> {
  options: readonly SegmentedOption<T>[];
  value: T;
  onChange: (next: T) => void;
  /** When true for 5-item bars with longer full labels (e.g. Forecast sub-tabs), wraps 3+2 <380px and promotes full labels at lg:. */
  wrapFiveBelow380?: boolean;
  accent?: "cyan" | "indigo" | "slate";
  className?: string;
  ariaLabel?: string;
}

const GRID_CLASS_BY_COUNT: Record<number, string> = {
  1: "grid-cols-1",
  2: "grid-cols-2",
  3: "grid-cols-3",
  4: "grid-cols-4",
  5: "grid-cols-5",
  6: "grid-cols-3 sm:grid-cols-6",
};

export function Segmented<T extends string>({
  options,
  value,
  onChange,
  wrapFiveBelow380 = false,
  accent = "cyan",
  className = "",
  ariaLabel,
}: SegmentedProps<T>) {
  const n = options.length;
  const gridCols =
    n === 5 && wrapFiveBelow380
      ? "grid-cols-3 min-[380px]:grid-cols-5"
      : (GRID_CLASS_BY_COUNT[n] ?? "grid-cols-2 sm:grid-cols-4");

  const activeStyle =
    accent === "indigo"
      ? "bg-indigo-500/25 text-indigo-100 ring-1 ring-indigo-500/50"
      : accent === "slate"
        ? "bg-slate-700 text-white"
        : "bg-cyan-500/20 text-cyan-100 ring-1 ring-cyan-500/45";

  const showFullFromLg = n >= 5 && wrapFiveBelow380;

  return (
    <div
      role="group"
      aria-label={ariaLabel}
      className={`grid min-w-0 gap-1 rounded-lg border border-slate-700/90 bg-slate-950 p-1 ${gridCols} ${className}`}
    >
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            type="button"
            aria-pressed={active}
            onClick={() => onChange(opt.value)}
            title={opt.label}
            className={`min-h-8 min-w-0 truncate rounded-md px-1.5 py-1 text-center text-[11px] font-medium transition sm:px-2.5 sm:text-xs ${
              active ? activeStyle : "text-slate-300 hover:bg-slate-800/80 hover:text-white"
            }`}
          >
            {showFullFromLg ? (
              <>
                <span className="lg:hidden">{opt.shortLabel ?? opt.label}</span>
                <span className="hidden lg:inline">{opt.label}</span>
              </>
            ) : (
              <>
                <span className="md:hidden">{opt.shortLabel ?? opt.label}</span>
                <span className="hidden md:inline">{opt.label}</span>
              </>
            )}
          </button>
        );
      })}
    </div>
  );
}
