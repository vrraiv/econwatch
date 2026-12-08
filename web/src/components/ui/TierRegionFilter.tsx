import type { RegionFilter, TierFilter } from "./constants";

interface TierRegionFilterProps {
  tier: TierFilter;
  onTierChange: (t: TierFilter) => void;
  region: RegionFilter | string;
  onRegionChange: (r: RegionFilter) => void;
  totalCount: number;
  className?: string;
}

const REGIONS: readonly { value: RegionFilter; short: string; full: string }[] = [
  { value: "ALL", short: "All", full: "All Regions" },
  { value: "Americas", short: "Amer", full: "Americas" },
  { value: "Europe", short: "Europe", full: "Europe" },
  { value: "Asia-Pacific", short: "APAC", full: "Asia-Pacific" },
  { value: "EMEA", short: "EMEA", full: "EMEA" },
];

export function TierRegionFilter({
  tier,
  onTierChange,
  region,
  onRegionChange,
  totalCount,
  className = "",
}: TierRegionFilterProps) {
  const tiers: readonly { value: TierFilter; short: string; full: string }[] = [
    { value: "ALL", short: `All (${totalCount})`, full: `All (${totalCount})` },
    { value: "G10", short: "G10", full: "G10" },
    { value: "G20", short: "G20", full: "G20" },
    { value: "OECD", short: "OECD", full: "OECD" },
    { value: "EM", short: "EM", full: "Emerging" },
  ];

  return (
    <div className={`flex min-w-0 flex-col gap-1.5 lg:flex-row lg:flex-wrap lg:items-center lg:gap-2 ${className}`}>
      <div className="grid min-w-0 grid-cols-5 gap-1 lg:flex lg:items-center lg:gap-1">
        {tiers.map((t) => {
          const active = tier === t.value;
          return (
            <button
              key={t.value}
              type="button"
              onClick={() => onTierChange(t.value)}
              className={`min-h-7 min-w-0 truncate rounded px-1 py-1 text-center text-[11px] font-medium transition lg:px-2.5 ${
                active
                  ? "bg-slate-700 text-white ring-1 ring-slate-500/60"
                  : "bg-slate-950 text-slate-300 hover:bg-slate-800 hover:text-white"
              }`}
            >
              <span className="xl:hidden">{t.short}</span>
              <span className="hidden xl:inline">{t.full}</span>
            </button>
          );
        })}
      </div>

      <div className="grid min-w-0 grid-cols-5 gap-1 lg:flex lg:items-center lg:gap-1">
        {REGIONS.map((r) => {
          const active = region === r.value;
          return (
            <button
              key={r.value}
              type="button"
              onClick={() => onRegionChange(r.value)}
              className={`min-h-7 min-w-0 truncate rounded px-1 py-1 text-center text-[11px] font-medium transition lg:px-2.5 ${
                active
                  ? "bg-indigo-500/25 text-indigo-100 ring-1 ring-indigo-500/45"
                  : "bg-slate-950 text-slate-300 hover:bg-slate-800 hover:text-white"
              }`}
            >
              <span className="xl:hidden">{r.short}</span>
              <span className="hidden xl:inline">{r.full}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
