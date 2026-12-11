"""Declarative config loader for `config/global_indicators.yaml`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from econwatch.config import Settings, get_settings


@dataclass(frozen=True)
class GlobalSeriesSpec:
    series_key: str
    domain: str
    subgroup: str
    region_or_iso: str | None
    name: str
    short_name: str
    provider: str
    provider_code: str | None
    frequency: str
    cadence_group: str
    units: str
    display_multiplier: float
    scale_kind: str
    polarity: str | None
    write_mode: str
    staleness_days: int
    is_component: bool = False
    parent_key: str | None = None
    alias_provider: str | None = None
    alias_series_id: str | None = None
    source_url: str | None = None
    availability_rule: str = "TRADING_DAY"
    gar_pub_lag_days: int = 0
    revises_history: bool = False

    @property
    def is_alias(self) -> bool:
        return self.provider == "ALIAS" and bool(self.alias_provider and self.alias_series_id)


def load_global_series_specs(
    settings: Settings | None = None,
    *,
    config_path: Path | None = None,
) -> list[GlobalSeriesSpec]:
    """Load and validate all global indicator specifications from YAML."""
    cfg = settings or get_settings()
    path = config_path or (cfg.config_dir / "global_indicators.yaml")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    items: list[dict[str, Any]] = raw.get("series", [])

    seen_keys: set[str] = set()
    seen_aliases: set[tuple[str, str]] = set()
    specs: list[GlobalSeriesSpec] = []

    for row in items:
        key = str(row["series_key"]).strip()
        if key in seen_keys:
            raise ValueError(f"Duplicate global series_key '{key}' in {path}")
        seen_keys.add(key)

        alias_provider = row.get("alias_provider")
        alias_series_id = row.get("alias_series_id")
        if alias_provider and alias_series_id:
            alias_pair = (str(alias_provider).strip(), str(alias_series_id).strip())
            if alias_pair in seen_aliases:
                raise ValueError(f"Duplicate alias {alias_pair} in {path}")
            seen_aliases.add(alias_pair)

        write_mode = str(row.get("write_mode", "upsert")).strip()
        if write_mode not in {"full_replace", "upsert", "append_only"}:
            raise ValueError(f"Invalid write_mode '{write_mode}' for '{key}'")

        cadence_group = str(row.get("cadence_group", "hf")).strip()
        if cadence_group not in {"hf", "monthly"}:
            raise ValueError(f"Invalid cadence_group '{cadence_group}' for '{key}'")

        specs.append(
            GlobalSeriesSpec(
                series_key=key,
                domain=str(row["domain"]).strip(),
                subgroup=str(row["subgroup"]).strip(),
                region_or_iso=str(row["region_or_iso"]).strip() if row.get("region_or_iso") else None,
                name=str(row["name"]).strip(),
                short_name=str(row["short_name"]).strip(),
                provider=str(row["provider"]).strip(),
                provider_code=str(row["provider_code"]).strip() if row.get("provider_code") else None,
                frequency=str(row["frequency"]).strip(),
                cadence_group=cadence_group,
                units=str(row["units"]).strip(),
                display_multiplier=float(row.get("display_multiplier", 1.0)),
                scale_kind=str(row["scale_kind"]).strip(),
                polarity=str(row["polarity"]).strip() if row.get("polarity") is not None else None,
                write_mode=write_mode,
                staleness_days=int(row.get("staleness_days", 14)),
                is_component=bool(row.get("is_component", False)),
                parent_key=str(row["parent_key"]).strip() if row.get("parent_key") else None,
                alias_provider=str(alias_provider).strip() if alias_provider else None,
                alias_series_id=str(alias_series_id).strip() if alias_series_id else None,
                source_url=str(row["source_url"]).strip() if row.get("source_url") else None,
                availability_rule=str(
                    row.get(
                        "availability_rule",
                        "REVISING_INDEX" if write_mode == "full_replace" else "TRADING_DAY",
                    )
                ).strip(),
                gar_pub_lag_days=int(row.get("gar_pub_lag_days", 0)),
                revises_history=bool(row.get("revises_history", write_mode == "full_replace")),
            )
        )

    return specs
