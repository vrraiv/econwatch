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

export type IndicatorDataKind = "published" | "market";

export interface IndicatorMeta {
  code: string;
  name: string;
  shortName: string;
  category: string;
  categoryLabel: string;
  dataKind?: IndicatorDataKind;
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

export interface RevisionImpactRow {
  period: string;
  kind: "period" | "prior_year";
  growthUnit: string;
  priorGrowth: number | null;
  latestGrowth: number | null;
  growthDelta: number | null;
  priorLevel: number | null;
  latestLevel: number | null;
  levelDiff: number | null;
  levelPctDiff: number | null;
}

export interface RevisionSummary {
  latestVintageDate: string;
  priorVintageDate: string | null;
  historicalPeriodsRevised: number;
  hasHistoricalRevision: boolean;
  rows: RevisionImpactRow[];
}

export interface SeriesDetail extends HeatmapCell {
  dates: string[];
  periods: string[];
  levels: (number | null)[];
  displayValues: (number | null)[];
  yoyValues: (number | null)[];
  seqValues?: (number | null)[];
  revisions?: { period: string; vintages: VintagePoint[] }[];
  revisionSummary?: RevisionSummary;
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
  dataKind?: IndicatorDataKind;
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

export interface WindowAttributionDriver {
  variable: string;
  label: string;
  nReleases: number;
  latestPeriod: string;
  actual: number;
  expected: number | null;
  surprise: number | null;
  impactYoyPp: number;
  impactSaarPp: number;
}

export interface WindowAttributionBucket {
  windowDays: number;
  cutoffDate: string;
  baselineSaar: number;
  currentSaar: number;
  totalRevisionSaarPp: number;
  totalRevisionYoyPp: number;
  drivers: WindowAttributionDriver[];
}

export interface ForecastRecord {
  canonicalId: string;
  countryIso: string;
  indicatorCode: string;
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
  drivers: Record<string, unknown> | null;
}

export interface BacktestMetricRecord {
  countryIso: string;
  canonicalId: string;
  indicatorCode: string;
  modelFamily: string;
  modelId: string;
  horizonSteps: number;
  nEvalOrigins: number;
  rmse: number;
  mae: number;
  crps: number;
  rmseRatioVsBenchmark: number | null;
  directionalHitRate: number | null;
  ensembleWeight: number | null;
}

export interface ActualHistorySeries {
  periods: string[];
  dates: string[];
  values: number[];
}

export interface WeoQuarterCell {
  period: string;
  value: number | null;
  isForecast: boolean;
  status?: "actual" | "backcast" | "nowcast" | "forecast" | "missing";
}

export interface WeoGdpRow {
  countryIso: string;
  countryName: string;
  region: string;
  tier: string;
  isG10: boolean;
  frequency: string;
  provider: string;
  latestPeriod: string;
  priorYearLabel: string;
  priorYearAvg: number | null;
  priorYearIsEst?: boolean;
  currentYearLabel: string;
  currentYearEst: number | null;
  currentYearIsEst: boolean;
  nextYearLabel: string;
  nextYearFcst: number | null;
  quarters: WeoQuarterCell[];
  quartersSaar?: WeoQuarterCell[];
}

export interface WeoGdpTablePayload {
  originPeriod?: string;
  priorYear: number;
  currentYear: number;
  nextYear: number;
  quarterHeaders: string[];
  rows: WeoGdpRow[];
}

export interface ForecastsShard {
  builtAt: string;
  originPeriod?: string;
  forecasts: ForecastRecord[];
  backtestMetrics: BacktestMetricRecord[];
  actualHistory: Record<string, ActualHistorySeries>;
  weoGdpTable?: WeoGdpTablePayload;
}

export interface ChangeTrackerSeries {
  canonicalId: string;
  countryIso: string;
  countryName: string;
  region: string;
  tier: string;
  indicatorCode: string;
  shortName: string;
  category: string;
  categoryLabel: string;
  dataKind?: IndicatorDataKind;
  frequency: string;
  displayUnit: string;
  higherIsExpansionary: boolean | null;
  latestPeriod: string;
  latestObsDate: string;
  latestReleaseDate: string;
  revisionDelta: number | null;
  /** Compact tuples: [obsDate, releaseDate, displayValue] */
  points: [string, string, number][];
}

export interface ChangeTrackerShard {
  builtAt: string;
  asOfDate: string;
  series: ChangeTrackerSeries[];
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

export interface YieldCurveSnapshot {
  label: string;
  date: string;
  sourceMethod: string;
  tenors: number[];
  yields: number[];
}

export interface YieldCurveMetrics {
  date: string;
  paramSource: string;
  beta0: number | null;
  beta1: number | null;
  beta2: number | null;
  beta3: number | null;
  tau1: number | null;
  tau2: number | null;
  fitRmseBps: number | null;
  y02: number | null;
  y05: number | null;
  y10: number | null;
  y30: number | null;
  slope2s10sBps: number | null;
  slope5s30sBps: number | null;
  fly2s5s10sBps: number | null;
  carryRoll3m10yBps: number | null;
}

export interface YieldCurveTermPremium {
  supported: boolean;
  modelId: "ACM_5F" | "EZ_JOINT_5F" | "NS_3F";
  modelLabel: string;
  nFactors: number;
  asOfDate: string;
  termPremium10yPct: number;
  termPremium10yBps: number;
  coreTermPremium10yBps?: number | null;
  sovereignSpread10yBps?: number | null;
  rStarPct?: number | null;
  expectedRate10yPct: number;
  y10FittedPct: number;
  y10ObservedPct: number;
  change1mBps: number | null;
  change1yBps: number | null;
  zscore5y: number | null;
  fitRmseBps: number;
  sampleStartDate: string;
  sampleObsDays: number;
}

export interface YieldCurveEntry {
  countryIso: string;
  countryName: string;
  curveType: "NOMINAL_ZERO" | "REAL_ZERO";
  provider: string;
  latestDate: string;
  snapshots: YieldCurveSnapshot[];
  forwardCurve: { tenors: number[]; yields: number[] } | null;
  latestMetrics: YieldCurveMetrics | null;
  termPremium?: YieldCurveTermPremium | null;
  history: {
    dates: string[];
    y02: (number | null)[];
    y10: (number | null)[];
    slope2s10sBps: (number | null)[];
    termPremium10yBps?: (number | null)[];
    termPremium10yPct?: (number | null)[];
    expectedRate10yPct?: (number | null)[];
    coreTermPremium10yPct?: (number | null)[];
    sovereignSpread10yPct?: (number | null)[];
  };
}

export interface YieldCurvesShard {
  builtAt: string;
  curvesCount: number;
  curves: YieldCurveEntry[];
}

export interface WeeklyReleaseHighlight {
  canonicalId: string;
  countryIso: string;
  countryName: string;
  indicatorCode: string;
  indicatorName: string;
  category: string;
  categoryLabel: string;
  period: string;
  releaseDate: string;
  actualValue: number;
  priorValue: number | null;
  delta: number | null;
  displayUnit: string;
  direction: "improving" | "declining" | "neutral";
  zscore5y: number | null;
}

export interface WeeklyForecastMove {
  countryIso: string;
  countryName: string;
  targetPeriod: string;
  targetKind?: "backcast" | "nowcast";
  ensembleGdpYoy: number | null;
  ensembleGdpSaar: number | null;
  dfmNowcastSaar: number | null;
  revision45dSaarPp: number | null;
  revision45dYoyPp: number | null;
  revision30dSaarPp: number | null;
  topDriverLabel: string | null;
  topDriverVariable: string | null;
  topDriverImpactSaarPp: number | null;
  topDriverPeriod: string | null;
  cpiNext4qYoy: number | null;
  yield10yNext4q: number | null;
}

export interface WeeklyNewsScanItem {
  headline: string;
  region: string;
  source: string;
  publishedDate: string;
  url: string;
  takeaway: string;
  tags: string[];
}

export interface WeeklyReport {
  weekId: string;
  generatedAt: string;
  asOfDate: string;
  windowDays: number;
  headlineSummary: string;
  stats: {
    releasesCaptured: number;
    improvingCount: number;
    decliningCount: number;
    neutralCount: number;
    economiesWithData: number;
    g10UpgradedCount: number;
    g10DowngradedCount: number;
  };
  releaseHighlights: WeeklyReleaseHighlight[];
  forecastMoves: WeeklyForecastMove[];
  newsScan: WeeklyNewsScanItem[];
  globalPulse?: GlobalBackdropSnapshot;
  garPulse?: GarPulseSummary | null;
}

export interface WeeklyReportsIndexShard {
  builtAt: string;
  reportsCount: number;
  reports: WeeklyReport[];
}

export interface CommodityBenchmark {
  code: string;
  label: string;
  latestDate: string;
  latestValue: number | null;
  yoyPct: number | null;
}

export interface FxCommodityWeight {
  code: string;
  label: string;
  weight: number;
  effectiveWeight: number;
}

export interface FxValuationEntry {
  countryIso: string;
  countryName: string;
  currency: string;
  pair: string;
  quoteMode: "USD_PER_LCU" | "LCU_PER_USD" | "INDEX";
  region: string;
  tier: string;
  isG10: boolean;
  regime: "G10_FLOAT" | "EM_FLOAT" | "MANAGED_OR_PEG";
  signal: string;
  modelConfidence?: "HIGH" | "MODERATE" | "LOW";
  stale?: boolean;
  cpiAsOf?: string | null;
  cpiGapMonths?: number;
  valuationAsOf?: string;
  driverAsOf?: Record<string, string | null>;
  driverReferenceDate?: string | null;
  activeDrivers?: string[];
  asOfDate: string;
  spot: number | null;
  beerModel?: string;
  beerFairValue: number | null;
  beerMisalignmentPct: number;
  beerZscore: number | null;
  staticBeerFairValue?: number | null;
  staticBeerMisalignmentPct?: number | null;
  pppFairValue: number | null;
  pppMisalignmentPct: number;
  bsPppFairValue: number | null;
  bsPppMisalignmentPct: number | null;
  compositeMisalignmentPct: number;
  stfvFairValue: number | null;
  stfvMisalignmentPct: number | null;
  stfvZscore: number | null;
  stfvR2: number | null;
  stfvDrivers3mPct: Record<string, number> | null;
  reerLatest: number | null;
  reerPppMisalignmentPct: number | null;
  reerBeerMisalignmentPct: number | null;
  rateBasis: string;
  realRateDiffPct: number | null;
  fwdRealRateDiffPct: number | null;
  currentAccountPctGdp: number | null;
  commodityTot1yPct: number | null;
  beerDriversPct: {
    realRateDiff: number | null;
    commodityTot: number | null;
    externalBalance: number | null;
    productivity: number | null;
    regimeDrift?: number | null;
  };
  beerDiagnostics: {
    r2: number | null;
    ecmSpeed: number | null;
    halfLifeQuarters: number | null;
    adfTstat?: number | null;
    isCointegrated?: boolean;
    nObs: number;
    staticR2?: number | null;
    staticEcmSpeed?: number | null;
    staticHalfLifeQuarters?: number | null;
    staticAdfTstat?: number | null;
    staticIsCointegrated?: boolean;
    staticBoundHits?: number;
    betas: {
      realRateDiff: number | null;
      commodityTot: number | null;
      externalBalance: number | null;
      productivity: number | null;
    };
    staticBetas?: {
      realRateDiff: number | null;
      commodityTot: number | null;
      externalBalance: number | null;
      productivity: number | null;
    };
  };
  stability?: {
    supF: number | null;
    pValue?: number | null;
    breakDate: string | null;
    interceptShiftPct: number | null;
    regimeStatus: string;
  };
  commodityBasket: FxCommodityWeight[];
  history: {
    dates: string[];
    spot: (number | null)[];
    beerFv: (number | null)[];
    staticBeerFv?: (number | null)[];
    pppFv: (number | null)[];
    beerUpper: (number | null)[];
    beerLower: (number | null)[];
    beerMisalignmentPct: (number | null)[];
    staticBeerMisalignmentPct?: (number | null)[];
    betas?: {
      realRateDiff: (number | null)[];
      commodityTot: (number | null)[];
      externalBalance: (number | null)[];
      productivity: (number | null)[];
    };
  };
}

export interface FxValuationShard {
  builtAt: string;
  currenciesCount: number;
  summary: {
    g10FloatCount: number;
    emFloatCount: number;
    managedCount: number;
    mostUndervaluedG10: { currency: string; pair: string; beerPct: number } | null;
    mostOvervaluedG10: { currency: string; pair: string; beerPct: number } | null;
    broadUsdBeerPct: number | null;
    broadUsdReer: number | null;
  };
  commodities: CommodityBenchmark[];
  currencies: FxValuationEntry[];
}

export interface TradePulseScalars {
  worldTrade3m3m: number | null;
  worldTradeYoy: number | null;
  cpbPeriod: string | null;
  gscpi: number | null;
  gscpiPeriod: string | null;
}

export interface GlobalIngestStatus {
  connectorId: string;
  lastRunAt: string | null;
  lastSuccessAt: string | null;
  status: string;
  rowsWritten: number;
  sourceVintage: string | null;
  errorMessage: string | null;
}

export interface GlobalSeriesStats {
  seriesKey: string;
  name: string;
  shortName: string;
  region: string | null;
  subgroup: string;
  matrixGroup?: string;
  sector?: string;
  frequency: string;
  units: string;
  scaleKind: string;
  polarity: string | null;
  latestDate: string;
  latestPeriod: string;
  latestValue: number | null;
  chg1w: number | null;
  chg1m: number | null;
  chg3m: number | null;
  pctChg1m: number | null;
  pctChg3m: number | null;
  pctChgYtd: number | null;
  pctChgYoy: number | null;
  mom3m3m: number | null;
  percentile2000: number | null;
  regimeLabel: string | null;
  aboveAvg: boolean | null;
  historyCapped: boolean;
  range3yPct: number | null;
  range3yMin: number | null;
  range3yMax: number | null;
  isStale: boolean;
}

export interface GlobalBackdropSnapshot {
  asOfDate: string;
  financialConditions: {
    regimeLabel: string | null;
    ofrFsi: number | null;
    ofrFsiChg1w: number | null;
    ofrFsiChg1m: number | null;
    ofrFsiPct: number | null;
    ofrFsiDate: string | null;
    ea20Ciss: number | null;
    ea20CissChg1m: number | null;
    ea20CissRegime: string | null;
    ea20CissDate: string | null;
    usNfci: number | null;
    usNfciChg1m: number | null;
    usNfciRegime: string | null;
    fedFciG3y: number | null;
    fedFciG1y: number | null;
    fedFciGPeriod: string | null;
    baa10yBps: number | null;
    baa10yRegime: string | null;
  };
  globalTrade: {
    worldTrade3m3m: number | null;
    worldTradeYoy: number | null;
    worldTradePricesYoy: number | null;
    worldIpYoy: number | null;
    cpbPeriod: string | null;
    gscpi: number | null;
    gscpiRegime: string | null;
    gscpiPeriod: string | null;
    bdry: number | null;
    bdryChg1mPct: number | null;
  };
  commodities: {
    wbTotalYoy: number | null;
    wbEnergyYoy: number | null;
    wbMetalsYoy: number | null;
    wbFoodYoy: number | null;
    wbPeriod: string | null;
    brent: number | null;
    brentChg1mPct: number | null;
    brentDate: string | null;
    copper: number | null;
    copperChg1mPct: number | null;
    gold: number | null;
    goldChg1mPct: number | null;
  };
}

export interface GlobalTradeRegionRow {
  code: string;
  group: "WORLD" | "ADVANCED" | "EMERGING";
  label: string;
  shortLabel: string;
  latestPeriod: string;
  tradeVol3m3m: number | null;
  tradeVolYoy: number | null;
  exportsYoy: number | null;
  importsYoy: number | null;
  exports3m3m: number | null;
  imports3m3m: number | null;
  tradePriceYoy: number | null;
  totIndex: number | null;
  totYoy: number | null;
  history: {
    dates: string[];
    exportsYoy: (number | null)[];
    importsYoy: (number | null)[];
    totIndex: (number | null)[];
  };
}

export interface GlobalTradeShard {
  builtAt: string;
  asOfDate: string;
  cpbPeriod: string | null;
  cpbVintage: string | null;
  tradePulse: TradePulseScalars | null;
  headlineKpis: {
    worldTrade3m3m: number | null;
    worldTradeYoy: number | null;
    worldTradePricesYoy: number | null;
    worldIpYoy: number | null;
    gscpi: number | null;
    gscpiPeriod: string | null;
    gscpiRegime: string | null;
    kilian: number | null;
    kilianPeriod: string | null;
    bdry: number | null;
    bdryChg1mPct: number | null;
    bdryDate: string | null;
  };
  worldChart: {
    dates: string[];
    periods: string[];
    level: Record<string, (number | null)[]>;
    yoy: Record<string, (number | null)[]>;
    mom3m3m: Record<string, (number | null)[]>;
  };
  supplyChainChart: {
    monthlyDates: string[];
    gscpi: (number | null)[];
    kilian: (number | null)[];
    bdryDates: string[];
    bdryValues: (number | null)[];
  };
  regions: GlobalTradeRegionRow[];
  sourceStatuses: GlobalIngestStatus[];
}

export interface CommodityScoreboardRow extends GlobalSeriesStats {
  sector: "ENERGY" | "INDUSTRIAL_METALS" | "PRECIOUS_METALS" | "AGRI_FERTILIZERS";
  dates: string[];
  values: (number | null)[];
}

export interface GlobalMarketsShard {
  builtAt: string;
  asOfDate: string;
  percentileBaseline: string;
  backdrop: GlobalBackdropSnapshot;
  financialConditions: {
    headlineRegime: string | null;
    kpis: {
      ofrFsi: GlobalSeriesStats | null;
      ea20Ciss: GlobalSeriesStats | null;
      usNfci: GlobalSeriesStats | null;
      fedFciG3y: GlobalSeriesStats | null;
      fedFciG1y: GlobalSeriesStats | null;
      baa10y: GlobalSeriesStats | null;
    };
    ofrChart: {
      dates: string[];
      headline: (number | null)[];
      factors: Record<string, (number | null)[]>;
      regions: Record<string, (number | null)[]>;
    };
    fcigChart: {
      dates: string[];
      headline3y: (number | null)[];
      headline1y: (number | null)[];
      channels: Record<string, (number | null)[]>;
    };
    cissChart: {
      dates: string[];
      series: Record<string, (number | null)[]>;
    };
    matrixRows: GlobalSeriesStats[];
    focusHistories: Record<string, { dates: string[]; values: (number | null)[] }>;
  };
  commodities: {
    kpis: {
      wbTotal: GlobalSeriesStats | null;
      wbEnergy: GlobalSeriesStats | null;
      wbMetals: GlobalSeriesStats | null;
      wbFood: GlobalSeriesStats | null;
      brent: GlobalSeriesStats | null;
      copper: GlobalSeriesStats | null;
      gold: GlobalSeriesStats | null;
    };
    wbIndices: {
      dates: string[];
      meta: GlobalSeriesStats[];
      level: Record<string, (number | null)[]>;
      yoy: Record<string, (number | null)[]>;
    };
    scoreboard: CommodityScoreboardRow[];
  };
  sourceStatuses: GlobalIngestStatus[];
}

export interface GarPulseSummary {
  asOfDate: string;
  g10MedianFci: number | null;
  emMedianFci: number | null;
  medianGar5_4q: number | null;
  stressedCount: number;
  largest4wTailShift: {
    countryIso: string;
    chg4wGar5Pp: number;
  } | null;
}

export interface GarBacktestMetric {
  modelId: string;
  evalSample: "FULL" | "EX_COVID" | string;
  targetTransform: string;
  nEval: number;
  nHitsQ05: number;
  empCovQ05: number | null;
  covCiLow: number | null;
  covCiHigh: number | null;
  calibrationStatus?: "CALIBRATED" | "UNCONDITIONAL_ONLY" | "UNCALIBRATED" | "UNKNOWN" | string;
  skillStatus?: "COMPETITIVE" | "BELOW_BENCHMARK" | "UNKNOWN" | string;
  empCovQ10: number | null;
  empCov80: number | null;
  pinballQ05: number | null;
  pinballQ50: number | null;
  qsrVsNoFci: number | null;
  qsrVsLocShift: number | null;
  qsrVsAr1: number | null;
  qsrVsUncond: number | null;
  dmPvalVsNoFci: number | null;
  dmPvalVsAr1: number | null;
  dqPooledPval: number | null;
}

export interface GarDensityCurve {
  x: number[];
  pdf: number[];
}

export interface GarDensityPayload {
  xMin: number;
  xMax: number;
  normalGar5?: number;
  normalQ50?: number;
  current?: GarDensityCurve;
  w4Ago?: GarDensityCurve;
  normal?: GarDensityCurve;
}

export interface GarHorizonSnapshot {
  targetDate: string;
  targetPeriod: string;
  targetTransform: string;
  infoLagG: number;
  q05: number | null;
  q10: number | null;
  q25: number | null;
  q50: number | null;
  q75: number | null;
  q90: number | null;
  fitStatus: string | null;
  fitRmse: number | null;
  gar5: number | null;
  es5: number | null;
  probBelowZero: number | null;
  probGrowthRecession: number | null;
  downsideSkew: number | null;
  dataSufficiency: "FULL" | "PRIOR_DOMINATED" | string;
  chg1wGar5: number | null;
  chg4wGar5: number | null;
  chg13wGar5: number | null;
  skewtNu: number | null;
  backtest?: {
    EX_COVID?: GarBacktestMetric | null;
    FULL?: GarBacktestMetric | null;
  };
}

export interface GarFciSnapshot {
  obsDate: string;
  dataThroughDate: string;
  isPartial: boolean;
  fciEwma13w: number | null;
  fciSpot1w: number | null;
  fciPercentile: number | null;
  regime: "Loose" | "Normal" | "Tight" | "Stressed" | string;
  fciTier: string;
  coverageWeight: number | null;
  chg1w: number | null;
  chg4w: number | null;
  chg13w: number | null;
  components: {
    creditSource?: string;
    usdEtfProxy?: boolean;
    activeWeights?: Record<string, number>;
    blockZ?: Record<string, number | null>;
    blockContrib?: Record<string, number | null>;
    fciScaleS?: number;
  };
}

export interface GarEwsPillarDetail {
  z: number | null;
  score?: number | null;
  asOf: string | null;
}

export interface GarEwsSnapshot {
  obsDate: string;
  periodLabel: string;
  ewsZscore: number | null;
  ewsScore: number | null;
  regime: "Low" | "Moderate" | "Elevated" | "High" | string;
  coverageWeight: number | null;
  creditGapPp: number | null;
  credit3yChgPp: number | null;
  privateDsrPct: number | null;
  realHouse3yPct: number | null;
  caGdpPct: number | null;
  reerMisalignPct: number | null;
  pillarsDetail: {
    asOfPeriods?: Record<string, string | null>;
    pillars?: Record<string, GarEwsPillarDetail>;
  };
}

export interface GarEconomyRow {
  countryIso: string;
  name: string;
  tier: string;
  region: string;
  hasForecastStudio: boolean;
  fci: GarFciSnapshot | null;
  ews: GarEwsSnapshot | null;
  horizons: {
    h1?: GarHorizonSnapshot;
    h4?: GarHorizonSnapshot;
  };
  densities: {
    h1?: GarDensityPayload;
    h4?: GarDensityPayload;
  };
}

export interface GarOverviewShard {
  schemaVersion: string;
  builtAt: string;
  asOfWeekDate: string;
  pulse: GarPulseSummary | null;
  pooledBacktest: {
    h1?: { EX_COVID?: GarBacktestMetric; FULL?: GarBacktestMetric };
    h4?: { EX_COVID?: GarBacktestMetric; FULL?: GarBacktestMetric };
  };
  economies: GarEconomyRow[];
}

export interface GarDetailShard {
  schemaVersion: string;
  builtAt: string;
  countryIso: string;
  asOfWeekDate: string;
  waterfalls: {
    h1?: Record<string, Record<string, number>>;
    h4?: Record<string, Record<string, number>>;
  };
  fciHistory: {
    date: string;
    fci: number | null;
    spot: number | null;
    rates: number | null;
    curve: number | null;
    credit: number | null;
    equity: number | null;
    vol: number | null;
    fx: number | null;
  }[];
  ewsHistory: {
    date: string;
    period: string;
    score: number | null;
    z: number | null;
    credit: number | null;
    housing: number | null;
    external: number | null;
    reer: number | null;
  }[];
  garFanHistory: {
    h1?: {
      date: string;
      period: string;
      kind: "PSEUDO_OOS" | "INSAMPLE_REFIT" | string;
      q05: number | null;
      q10: number | null;
      q50: number | null;
      q90: number | null;
      actual: number | null;
    }[];
    h4?: {
      date: string;
      period: string;
      kind: "PSEUDO_OOS" | "INSAMPLE_REFIT" | string;
      q05: number | null;
      q10: number | null;
      q50: number | null;
      q90: number | null;
      actual: number | null;
    }[];
  };
}
