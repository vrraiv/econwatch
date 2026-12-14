"""Configuration and Canonical Registry models for EconWatch."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import AliasChoices, BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

FrequencyType = Literal["D", "W", "M", "Q", "A"]
CategoryType = Literal[
    "NATIONAL_ACCOUNTS",
    "CONSUMER_DEMAND",
    "HOUSING_CONSTRUCTION",
    "EXTERNAL_SECTOR",
    "INFLATION_LABOR",
    "SURVEYS_LEADING",
    "MONETARY_MARKETS",
]
SeasonalAdjType = Literal["SA", "SAAR", "NSA", "WDA", "NA"]
PeriodAlignmentType = Literal["END", "AVERAGE", "POINT_IN_TIME"]
TransformType = Literal[
    "YOY_PCT",
    "QOQ_SAAR",
    "QOQ_PCT",
    "MOM_PCT",
    "MOM_DIFF",
    "YOY_DIFF_PP",
    "DIFF_BPS",
    "LEVEL",
]
DataKindType = Literal["published", "market"]
AvailabilityRuleType = Literal["TRADING_DAY", "MONTH_AVG_LAGGED", "PUBLISHED_LAG", "REVISING_INDEX"]
PublicationStatusType = Literal[
    "ACTIVE",
    "DISCONTINUED_SPLICED",
    "NOT_PUBLISHED_IN_ECONOMY",
]


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Environment-backed runtime settings (supports uppercase or lowercase .env keys)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        populate_by_name=True,
        extra="ignore",
    )

    repo_root: Path = Field(default_factory=_default_repo_root)
    data_dir: Path = Field(
        default_factory=lambda: _default_repo_root() / "data",
        validation_alias=AliasChoices("ECONWATCH_DATA_DIR", "DATA_DIR"),
    )
    config_dir: Path = Field(
        default_factory=lambda: _default_repo_root() / "config",
        validation_alias=AliasChoices("ECONWATCH_CONFIG_DIR", "CONFIG_DIR"),
    )
    web_data_dir: Path = Field(
        default_factory=lambda: _default_repo_root() / "web" / "public" / "data" / "v1",
        validation_alias=AliasChoices("ECONWATCH_WEB_DATA_DIR", "WEB_DATA_DIR", "web_data_dir"),
    )

    fred_api_key: str | None = Field(
        default=None,
        repr=False,
        validation_alias=AliasChoices("FRED_API_KEY", "fred_api_key"),
    )
    census_api_key: str | None = Field(
        default=None,
        repr=False,
        validation_alias=AliasChoices(
            "CENSUS_API_KEY",
            "CENSUS_BUREAU_API_KEY",
            "census_bureau_api_key",
        ),
    )
    bea_api_key: str | None = Field(
        default=None,
        repr=False,
        validation_alias=AliasChoices("BEA_API_KEY", "bea_api_key"),
    )
    bok_api_key: str | None = Field(
        default=None,
        repr=False,
        validation_alias=AliasChoices("BOK_API_KEY", "bok_api_key"),
    )
    banxico_token: str | None = Field(
        default=None,
        repr=False,
        validation_alias=AliasChoices("BANXICO_TOKEN", "banxico_token"),
    )

    @property
    def bronze_dir(self) -> Path:
        return self.data_dir / "bronze"

    @property
    def warehouse_path(self) -> Path:
        return self.data_dir / "warehouse" / "econwatch.duckdb"

    @property
    def gold_parquet_dir(self) -> Path:
        return self.data_dir / "gold_parquet"


class CountryDef(BaseModel):
    """Metadata for a sovereign economy or currency-union aggregate."""

    iso3: str
    iso2: str
    name: str
    region: str
    tier: Literal["G10", "G20_NON_G10", "OECD_OTHER", "EM_CORE"]
    currency: str
    central_bank: str
    is_g10: bool = False
    is_g20: bool = False
    is_oecd: bool = False
    is_eurozone_member: bool = False
    oecd_code: str | None = None
    eurostat_code: str | None = None
    bis_code: str | None = None
    imf_code: str | None = None


class IndicatorDef(BaseModel):
    """Canonical indicator taxonomy definition."""

    code: str
    name: str
    short_name: str
    category: CategoryType
    default_frequency: FrequencyType
    default_units: str
    default_transform: TransformType
    expected_release_lag_days: int
    staleness_buffer_days: int
    anomaly_mad_threshold: float = 6.0
    higher_is_expansionary: bool | None = True
    data_kind: DataKindType = "published"
    availability_rule: AvailabilityRuleType = "PUBLISHED_LAG"
    gar_pub_lag_days: int | None = None
    description: str = ""


class SeriesSpec(BaseModel):
    """Concrete or templated series mapping specification."""

    country_iso: str
    indicator_code: str
    provider: str
    provider_dataset: str | None = None
    series_id: str
    priority_rank: int = 1
    splice_with_series_uid: str | None = None
    frequency: FrequencyType | None = None
    period_alignment: PeriodAlignmentType = "END"
    seasonal_adj: SeasonalAdjType = "SA"
    needs_pipeline_sa: bool = False
    units: str | None = None
    currency: str | None = None
    scale_multiplier: float = 1.0
    transform: TransformType | None = None
    expected_release_lag_days: int | None = None
    staleness_buffer_days: int | None = None
    anomaly_mad_threshold: float | None = None
    availability_rule: AvailabilityRuleType | None = None
    gar_pub_lag_days: int | None = None
    publication_status: PublicationStatusType = "ACTIVE"
    is_active: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class TemplateRule(BaseModel):
    """Cross-country template expanding one indicator across eligible economies."""

    indicator_code: str
    provider: str
    provider_dataset: str | None = None
    series_id_pattern: str
    eligible_countries: list[str] | None = None
    require_field: Literal["oecd_code", "eurostat_code", "bis_code", "imf_code", "iso2", "iso3"] = "iso3"
    exclude_countries: list[str] = Field(default_factory=list)
    priority_rank: int = 2
    frequency: FrequencyType | None = None
    period_alignment: PeriodAlignmentType = "END"
    seasonal_adj: SeasonalAdjType = "SA"
    needs_pipeline_sa: bool = False
    units: str | None = None
    use_local_currency: bool = False
    fixed_currency: str | None = None
    scale_multiplier: float = 1.0
    transform: TransformType | None = None
    expected_release_lag_days: int | None = None
    staleness_buffer_days: int | None = None
    anomaly_mad_threshold: float | None = None
    availability_rule: AvailabilityRuleType | None = None
    gar_pub_lag_days: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CompiledRegistryRow(BaseModel):
    """Fully resolved row ready for insertion into DuckDB `series_registry`."""

    series_uid: str
    canonical_id: str
    country_iso: str
    country_tier: str
    indicator_code: str
    category: CategoryType
    provider: str
    provider_dataset: str | None
    series_id: str
    priority_rank: int
    splice_with_series_uid: str | None
    frequency: FrequencyType
    period_alignment: PeriodAlignmentType
    seasonal_adj: SeasonalAdjType
    needs_pipeline_sa: bool
    units: str
    currency: str | None
    scale_multiplier: float
    transform: TransformType
    expected_release_lag_days: int
    staleness_buffer_days: int
    anomaly_mad_threshold: float
    availability_rule: AvailabilityRuleType = "PUBLISHED_LAG"
    gar_pub_lag_days: int = 0
    publication_status: PublicationStatusType
    is_active: bool
    metadata_json: dict[str, Any]


def load_yaml_file(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at {path}, got {type(data).__name__}")
    return data


def get_settings() -> Settings:
    return Settings()
