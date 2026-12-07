export interface Manifest {
  schemaVersion: string;
  builtAt: string;
  activeEconomiesCount: number;
  activeEconomies: string[];
  totalCountriesRegistered: number;
  totalIndicatorsRegistered: number;
  activeCanonicalSeriesCount: number;
  openQualityFlagsCount: number;
  criticalQuarantinesCount: number;
  forecastsCount: number;
}

export interface CountryMeta {
  iso3: string;
  iso2: string;
  name: string;
  region: string;
  tier: string;
  currency: string;
  centralBank: string;
  isG10: boolean;
  isG20: boolean;
  isOecd: boolean;
  isEurozoneMember: boolean;
  activeSeriesCount?: number;
}

export interface IndicatorMeta {
  code: string;
  name: string;
  shortName: string;
  category: string;
  categoryLabel: string;
  defaultFrequency: string;
  defaultUnits: string;
  defaultTransform: string;
  higherIsExpansionary: boolean | null;
  description: string;
}

export interface Catalog {
  builtAt: string;
  themes: { code: string; label: string }[];
  countries: CountryMeta[];
  indicators: IndicatorMeta[];
}

export interface HeatmapCell {
  canonicalId: string;
  seriesUid: string;
  countryIso: string;
  countryName: string;
  countryTier: string;
  indicatorCode: string;
  indicatorName: string;
  shortName: string;
  category: string;
  categoryLabel: string;
  provider: string;
  providerDataset: string | null;
  seriesId: string;
  priorityRank: number;
  frequency: string;
  seasonalAdj: string;
  units: string;
  currency: string | null;
  transform: string;
  displayUnit: string;
  higherIsExpansionary: boolean | null;
  latestObsDate: string;
  latestPeriod: string;
  latestLevel: number;
  latestValue: number;
  priorValue: number | null;
  yoyValue: number | null;
  seqValue: number | null;
  zscore5y: number | null;
  percentile10y: number | null;
}

export interface VintagePoint {
  vintageDate: string;
  value: number;
}

export interface SeriesDetail extends HeatmapCell {
  dates: string[];
  periods: string[];
  levels: (number | null)[];
  displayValues: (number | null)[];
  yoyValues: (number | null)[];
  seqValues?: (number | null)[];
  revisions?: { period: string; vintages: VintagePoint[] }[];
}

export interface EconomyShard {
  builtAt: string;
  country: CountryMeta;
  series: SeriesDetail[];
}

export interface ThemeShard {
  builtAt: string;
  category: string;
  categoryLabel: string;
  series: SeriesDetail[];
}

export interface ReleaseEvent {
  eventId: string;
  canonicalId: string;
  countryIso: string;
  countryName: string;
  indicatorCode: string;
  indicatorName: string;
  shortName: string;
  category: string;
  categoryLabel: string;
  frequency: string;
  obsDate: string;
  period: string;
  releaseDate: string;
  releaseSource: string;
  actualValue: number | null;
  priorValue: number | null;
  revisionDelta: number | null;
  modelExpected: number | null;
  surpriseZscore: number | null;
  nextExpectedReleaseDate: string | null;
  displayUnit: string;
}

export interface ForecastRecord {
  canonicalId: string;
  modelFamily: string;
  modelId: string;
  modelVersion: string;
  originDate: string;
  targetDate: string;
  targetPeriod: string;
  horizonSteps: number;
  horizonUnit: string;
  horizonBucket: string;
  targetTransform: string;
  pointForecast: number;
  q10: number | null;
  q25: number | null;
  q50: number | null;
  q75: number | null;
  q90: number | null;
  rmseRatioVsAr: number | null;
  drivers: Record<string, number> | null;
}

export interface QualityHealthShard {
  builtAt: string;
  flags: {
    flagId: string;
    seriesUid: string;
    canonicalId: string;
    obsDate: string | null;
    checkType: string;
    severity: string;
    observedValue: number | null;
    referenceValue: number | null;
    metricScore: number | null;
    resolutionStatus: string;
    details: string;
    createdAt: string | null;
  }[];
  recentRuns: {
    runId: string;
    provider: string;
    status: string;
    seriesAttempted: number;
    seriesSucceeded: number;
    seriesFailed: number;
    rowsInserted: number;
    flagsRaised: number;
    httpRequestsCount: number;
    durationMs: number;
    startedAt: string | null;
  }[];
}
