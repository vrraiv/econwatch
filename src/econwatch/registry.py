"""Compiler and DuckDB synchronizer for the Canonical Series Registry."""

from __future__ import annotations

import json

import duckdb

from econwatch.config import (
    CompiledRegistryRow,
    CountryDef,
    IndicatorDef,
    SeriesSpec,
    Settings,
    TemplateRule,
    get_settings,
    load_yaml_file,
)
from econwatch.db.connection import connect_warehouse


class RegistryBundle:
    """In-memory representation of countries, indicators, and compiled series mappings."""

    def __init__(
        self,
        countries: dict[str, CountryDef],
        indicators: dict[str, IndicatorDef],
        rows: list[CompiledRegistryRow],
    ) -> None:
        self.countries = countries
        self.indicators = indicators
        self.rows = rows


def _make_series_uid(country_iso: str, indicator_code: str, provider: str, series_id: str) -> str:
    safe_id = series_id.replace(" ", "_")
    return f"{country_iso}.{indicator_code}.{provider}.{safe_id}"


def compile_registry(settings: Settings | None = None) -> RegistryBundle:
    """Compile countries, indicators, templates, and overrides from `config/` YAML files."""
    cfg = settings or get_settings()
    config_dir = cfg.config_dir

    countries_raw = load_yaml_file(config_dir / "countries.yaml").get("countries", [])
    countries: dict[str, CountryDef] = {}
    for item in countries_raw:
        c = CountryDef.model_validate(item)
        countries[c.iso3] = c

    indicators_raw = load_yaml_file(config_dir / "indicators.yaml").get("indicators", [])
    indicators: dict[str, IndicatorDef] = {}
    for item in indicators_raw:
        ind = IndicatorDef.model_validate(item)
        indicators[ind.code] = ind

    specs: list[SeriesSpec] = []

    # 1. Load explicit overrides first (typically priority_rank=1)
    overrides_dir = config_dir / "overrides"
    if overrides_dir.exists():
        for yaml_path in sorted(overrides_dir.glob("*.yaml")):
            payload = load_yaml_file(yaml_path)
            for raw_spec in payload.get("series", []):
                specs.append(SeriesSpec.model_validate(raw_spec))

    # Track taken (canonical_id, priority_rank) slots so templates bump rank automatically if needed
    used_ranks: set[tuple[str, int]] = {
        (f"{s.country_iso}.{s.indicator_code}", s.priority_rank) for s in specs
    }
    used_provider_series: set[tuple[str, str, str, str]] = {
        (s.country_iso, s.indicator_code, s.provider, s.series_id) for s in specs
    }

    # 2. Expand cross-country templates
    templates_dir = config_dir / "templates"
    if templates_dir.exists():
        for yaml_path in sorted(templates_dir.glob("*.yaml")):
            payload = load_yaml_file(yaml_path)
            for raw_tpl in payload.get("templates", []):
                tpl = TemplateRule.model_validate(raw_tpl)
                if tpl.indicator_code not in indicators:
                    raise KeyError(
                        f"Template in {yaml_path.name} references unknown indicator '{tpl.indicator_code}'"
                    )
                for iso3, country in countries.items():
                    if tpl.eligible_countries is not None and iso3 not in tpl.eligible_countries:
                        continue
                    if iso3 in tpl.exclude_countries:
                        continue

                    code_val = getattr(country, tpl.require_field, None)
                    if not code_val:
                        continue

                    rendered_id = tpl.series_id_pattern.format(
                        iso3=country.iso3,
                        iso2=country.iso2,
                        oecd_code=country.oecd_code or "",
                        eurostat_code=country.eurostat_code or "",
                        bis_code=country.bis_code or "",
                        imf_code=country.imf_code or "",
                        currency=country.currency,
                    )
                    dedup_key = (iso3, tpl.indicator_code, tpl.provider, rendered_id)
                    if dedup_key in used_provider_series:
                        continue

                    canonical_id = f"{iso3}.{tpl.indicator_code}"
                    rank = tpl.priority_rank
                    while (canonical_id, rank) in used_ranks:
                        rank += 1

                    currency = (
                        tpl.fixed_currency
                        if tpl.fixed_currency
                        else (country.currency if tpl.use_local_currency else None)
                    )

                    spec = SeriesSpec(
                        country_iso=iso3,
                        indicator_code=tpl.indicator_code,
                        provider=tpl.provider,
                        provider_dataset=tpl.provider_dataset,
                        series_id=rendered_id,
                        priority_rank=rank,
                        frequency=tpl.frequency,
                        period_alignment=tpl.period_alignment,
                        seasonal_adj=tpl.seasonal_adj,
                        needs_pipeline_sa=tpl.needs_pipeline_sa,
                        units=tpl.units,
                        currency=currency,
                        scale_multiplier=tpl.scale_multiplier,
                        transform=tpl.transform,
                        expected_release_lag_days=tpl.expected_release_lag_days,
                        staleness_buffer_days=tpl.staleness_buffer_days,
                        anomaly_mad_threshold=tpl.anomaly_mad_threshold,
                        availability_rule=tpl.availability_rule,
                        gar_pub_lag_days=tpl.gar_pub_lag_days,
                        metadata=dict(tpl.metadata),
                    )
                    specs.append(spec)
                    used_ranks.add((canonical_id, rank))
                    used_provider_series.add(dedup_key)

    # 3. Compile and validate every spec against country + indicator catalogs
    compiled: list[CompiledRegistryRow] = []
    for s in specs:
        if s.country_iso not in countries:
            raise KeyError(f"Registry series references unknown country_iso '{s.country_iso}'")
        if s.indicator_code not in indicators:
            raise KeyError(
                f"Registry series references unknown indicator_code '{s.indicator_code}'"
            )
        country = countries[s.country_iso]
        ind = indicators[s.indicator_code]

        if ind.data_kind == "market" and bool(s.metadata.get("track_alfred_vintages")):
            raise ValueError(
                f"Market series '{s.country_iso}.{s.indicator_code}' ({s.provider}:{s.series_id}) "
                "cannot enable track_alfred_vintages"
            )

        canonical_id = f"{s.country_iso}.{s.indicator_code}"
        series_uid = _make_series_uid(s.country_iso, s.indicator_code, s.provider, s.series_id)

        resolved_expected_lag = (
            s.expected_release_lag_days
            if s.expected_release_lag_days is not None
            else ind.expected_release_lag_days
        )
        resolved_avail = s.availability_rule or ind.availability_rule
        resolved_gar_lag = (
            s.gar_pub_lag_days
            if s.gar_pub_lag_days is not None
            else (ind.gar_pub_lag_days if ind.gar_pub_lag_days is not None else resolved_expected_lag)
        )

        compiled.append(
            CompiledRegistryRow(
                series_uid=series_uid,
                canonical_id=canonical_id,
                country_iso=s.country_iso,
                country_tier=country.tier,
                indicator_code=s.indicator_code,
                category=ind.category,
                provider=s.provider,
                provider_dataset=s.provider_dataset,
                series_id=s.series_id,
                priority_rank=s.priority_rank,
                splice_with_series_uid=s.splice_with_series_uid,
                frequency=s.frequency or ind.default_frequency,
                period_alignment=s.period_alignment,
                seasonal_adj=s.seasonal_adj,
                needs_pipeline_sa=s.needs_pipeline_sa,
                units=s.units or ind.default_units,
                currency=s.currency,
                scale_multiplier=s.scale_multiplier,
                transform=s.transform or ind.default_transform,
                expected_release_lag_days=resolved_expected_lag,
                staleness_buffer_days=(
                    s.staleness_buffer_days
                    if s.staleness_buffer_days is not None
                    else ind.staleness_buffer_days
                ),
                anomaly_mad_threshold=(
                    s.anomaly_mad_threshold
                    if s.anomaly_mad_threshold is not None
                    else ind.anomaly_mad_threshold
                ),
                availability_rule=resolved_avail,
                gar_pub_lag_days=resolved_gar_lag,
                publication_status=s.publication_status,
                is_active=s.is_active,
                metadata_json=s.metadata,
            )
        )

    compiled.sort(key=lambda r: (r.country_iso, r.category, r.indicator_code, r.priority_rank))
    return RegistryBundle(countries=countries, indicators=indicators, rows=compiled)


def sync_registry_to_duckdb(
    settings: Settings | None = None,
    conn: duckdb.DuckDBPyConnection | None = None,
) -> RegistryBundle:
    """Compile YAML registry and upsert `dim_countries`, `dim_indicators`, and `series_registry`."""
    cfg = settings or get_settings()
    bundle = compile_registry(cfg)

    def _apply(db: duckdb.DuckDBPyConnection) -> None:
        db.execute("BEGIN TRANSACTION;")
        try:
            for c in bundle.countries.values():
                db.execute(
                    """
                    INSERT OR REPLACE INTO dim_countries (
                        country_iso, iso2, name, region, tier, currency, central_bank,
                        is_g10, is_g20, is_oecd, is_eurozone_member, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                    """,
                    [
                        c.iso3,
                        c.iso2,
                        c.name,
                        c.region,
                        c.tier,
                        c.currency,
                        c.central_bank,
                        c.is_g10,
                        c.is_g20,
                        c.is_oecd,
                        c.is_eurozone_member,
                    ],
                )

            for ind in bundle.indicators.values():
                db.execute(
                    """
                    INSERT OR REPLACE INTO dim_indicators (
                        indicator_code, name, short_name, category, default_frequency,
                        default_units, default_transform, expected_release_lag_days,
                        staleness_buffer_days, anomaly_mad_threshold, higher_is_expansionary,
                        data_kind, availability_rule, gar_pub_lag_days, description, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                    """,
                    [
                        ind.code,
                        ind.name,
                        ind.short_name,
                        ind.category,
                        ind.default_frequency,
                        ind.default_units,
                        ind.default_transform,
                        ind.expected_release_lag_days,
                        ind.staleness_buffer_days,
                        ind.anomaly_mad_threshold,
                        ind.higher_is_expansionary,
                        ind.data_kind,
                        ind.availability_rule,
                        ind.gar_pub_lag_days if ind.gar_pub_lag_days is not None else ind.expected_release_lag_days,
                        ind.description,
                    ],
                )

            # Clear obsolete rank slots for active canonical_ids before upserting current spec
            active_uids = {r.series_uid for r in bundle.rows}
            existing_uids = {
                row[0] for row in db.execute("SELECT series_uid FROM series_registry").fetchall()
            }
            removed_uids = existing_uids - active_uids
            for uid in removed_uids:
                db.execute("DELETE FROM series_registry WHERE series_uid = ?", [uid])

            for r in bundle.rows:
                db.execute(
                    """
                    INSERT OR REPLACE INTO series_registry (
                        series_uid, canonical_id, country_iso, country_tier, indicator_code,
                        category, provider, provider_dataset, series_id, priority_rank,
                        splice_with_series_uid, frequency, period_alignment, seasonal_adj,
                        needs_pipeline_sa, units, currency, scale_multiplier, transform,
                        expected_release_lag_days, staleness_buffer_days, anomaly_mad_threshold,
                        availability_rule, gar_pub_lag_days,
                        publication_status, is_active, metadata_json, updated_at
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        CURRENT_TIMESTAMP
                    )
                    """,
                    [
                        r.series_uid,
                        r.canonical_id,
                        r.country_iso,
                        r.country_tier,
                        r.indicator_code,
                        r.category,
                        r.provider,
                        r.provider_dataset,
                        r.series_id,
                        r.priority_rank,
                        r.splice_with_series_uid,
                        r.frequency,
                        r.period_alignment,
                        r.seasonal_adj,
                        r.needs_pipeline_sa,
                        r.units,
                        r.currency,
                        r.scale_multiplier,
                        r.transform,
                        r.expected_release_lag_days,
                        r.staleness_buffer_days,
                        r.anomaly_mad_threshold,
                        r.availability_rule,
                        r.gar_pub_lag_days,
                        r.publication_status,
                        r.is_active,
                        json.dumps(r.metadata_json),
                    ],
                )
            db.execute("COMMIT;")
        except Exception:
            db.execute("ROLLBACK;")
            raise

    if conn is not None:
        _apply(conn)
    else:
        with connect_warehouse(cfg, read_only=False) as db:
            _apply(db)

    return bundle
