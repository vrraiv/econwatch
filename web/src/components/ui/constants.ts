import type { CountryMeta } from "../../types";

export type TierFilter = "ALL" | "G10" | "G20" | "OECD" | "EM";
export type RegionFilter = "ALL" | "Americas" | "Europe" | "Asia-Pacific" | "EMEA";

export const SHORT_THEME_LABELS: Record<string, string> = {
  HEADLINE: "Headline (12)",
  GDP_BREAKDOWN: "GDP Split (10)",
  NATIONAL_ACCOUNTS: "Natl Accts",
  CONSUMER_DEMAND: "Consumer",
  HOUSING_CONSTRUCTION: "Housing",
  EXTERNAL_SECTOR: "External",
  INFLATION_LABOR: "Infl & Labor",
  SURVEYS_LEADING: "Surveys/CLI",
  MONETARY_MARKETS: "Monetary/Mkts",
};

export const MICRO_THEME_LABELS: Record<string, string> = {
  NATIONAL_ACCOUNTS: "NAT",
  CONSUMER_DEMAND: "CON",
  HOUSING_CONSTRUCTION: "HSG",
  EXTERNAL_SECTOR: "EXT",
  INFLATION_LABOR: "INF",
  SURVEYS_LEADING: "SRV",
  MONETARY_MARKETS: "MKT",
};

export function shortThemeLabel(code: string, fallback?: string): string {
  return SHORT_THEME_LABELS[code] ?? fallback ?? code;
}

export function microThemeLabel(code: string): string {
  return MICRO_THEME_LABELS[code] ?? code.slice(0, 3).toUpperCase();
}

export function filterCountries(
  countries: CountryMeta[],
  tierFilter: TierFilter,
  regionFilter: RegionFilter | string,
  search: string,
): CountryMeta[] {
  const q = search.trim().toLowerCase();
  return countries.filter((c) => {
    if (tierFilter === "G10" && !c.isG10) return false;
    if (tierFilter === "G20" && !c.isG20) return false;
    if (tierFilter === "OECD" && !c.isOecd) return false;
    if (tierFilter === "EM" && (c.tier === "G10" || c.tier === "OECD_OTHER")) return false;
    if (regionFilter !== "ALL" && c.region !== regionFilter) return false;
    if (q && !c.iso3.toLowerCase().includes(q) && !c.name.toLowerCase().includes(q)) {
      return false;
    }
    return true;
  });
}

/** Shortens "2026-Q3" -> "'26Q3", "2026-11" -> "'26-11", "2026-12-08" -> "26-12-08" for narrow columns. */
export function compactPeriod(period: string | null | undefined): string {
  if (!period) return "—";
  if (/^\d{4}-Q[1-4]$/.test(period)) {
    return `'${period.slice(2, 4)}${period.slice(5)}`;
  }
  if (/^\d{4}-\d{2}-\d{2}$/.test(period)) {
    return period.slice(2);
  }
  if (/^\d{4}-\d{2}$/.test(period)) {
    return `'${period.slice(2)}`;
  }
  return period;
}

/** Compact numeric display for dense matrix cells so 5-6 digit index levels never blow out fixed columns. */
export function compactNumber(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  const abs = Math.abs(val);
  if (abs >= 1_000_000) return `${(val / 1_000_000).toFixed(1)}M`;
  if (abs >= 10_000) return `${(val / 1_000).toFixed(1)}k`;
  if (abs >= 1_000) return val.toFixed(Math.min(digits, 1));
  return val.toFixed(digits);
}
