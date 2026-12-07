"""Connector registry and factory for EconWatch."""

from __future__ import annotations

from econwatch.config import Settings
from econwatch.connectors.base import BaseConnector
from econwatch.connectors.bis_sdmx import BISSDMXConnector
from econwatch.connectors.boc_valet import BoCValetConnector
from econwatch.connectors.dbnomics import DBnomicsConnector
from econwatch.connectors.fred_alfred import FREDConnector
from econwatch.connectors.markets import YFinanceConnector
from econwatch.connectors.us_census import USCensusConnector

CONNECTOR_CLASSES: dict[str, type[BaseConnector]] = {
    "FRED": FREDConnector,
    "US_CENSUS": USCensusConnector,
    "DBNOMICS": DBnomicsConnector,
    "BIS_SDMX": BISSDMXConnector,
    "BOC_VALET": BoCValetConnector,
    "YFINANCE": YFinanceConnector,
}


def get_connector(provider: str, settings: Settings) -> BaseConnector:
    cls = CONNECTOR_CLASSES.get(provider)
    if cls is None:
        raise KeyError(f"No connector registered for provider '{provider}'")
    return cls(settings)
