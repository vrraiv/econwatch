"""Connector registry and factory for EconWatch."""

from __future__ import annotations

from econwatch.config import Settings
from econwatch.connectors.abs_direct import ABSDirectConnector
from econwatch.connectors.base import BaseConnector
from econwatch.connectors.bcra_argentina import BCRAArgentinaConnector
from econwatch.connectors.bcrp_peru import BCRPPeruConnector
from econwatch.connectors.bis_sdmx import BISSDMXConnector
from econwatch.connectors.boc_valet import BoCValetConnector
from econwatch.connectors.cb_policy_rates import CBPolicyRatesConnector
from econwatch.connectors.dbnomics import DBnomicsConnector
from econwatch.connectors.dgbas_taiwan import DGBASTaiwanConnector
from econwatch.connectors.eurostat_direct import EurostatDirectConnector
from econwatch.connectors.fred_alfred import FREDConnector
from econwatch.connectors.hk_censtatd import HKCenstatdConnector
from econwatch.connectors.imf_datamapper import IMFDataMapperConnector
from econwatch.connectors.imf_sdmx import IMFSDMXConnector
from econwatch.connectors.markets import YFinanceConnector
from econwatch.connectors.oecd_direct import OECDDirectConnector
from econwatch.connectors.ons_direct import ONSDirectConnector
from econwatch.connectors.singstat_opendosm import OpenDOSMConnector, SingStatConnector
from econwatch.connectors.statcan_wds import StatCanWDSConnector
from econwatch.connectors.us_census import USCensusConnector
from econwatch.connectors.world_bank import WorldBankConnector

CONNECTOR_CLASSES: dict[str, type[BaseConnector]] = {
    "FRED": FREDConnector,
    "US_CENSUS": USCensusConnector,
    "DBNOMICS": DBnomicsConnector,
    "EUROSTAT_DIRECT": EurostatDirectConnector,
    "OECD_DIRECT": OECDDirectConnector,
    "ONS_DIRECT": ONSDirectConnector,
    "ABS_DIRECT": ABSDirectConnector,
    "STATCAN_WDS": StatCanWDSConnector,
    "IMF_SDMX": IMFSDMXConnector,
    "HK_CENSTATD": HKCenstatdConnector,
    "OPENDOSM": OpenDOSMConnector,
    "SINGSTAT": SingStatConnector,
    "BCRP_PERU": BCRPPeruConnector,
    "BCRA_ARG": BCRAArgentinaConnector,
    "DGBAS_TAIWAN": DGBASTaiwanConnector,
    "BIS_SDMX": BISSDMXConnector,
    "BOC_VALET": BoCValetConnector,
    "CB_POLICY_RATES": CBPolicyRatesConnector,
    "WORLD_BANK": WorldBankConnector,
    "IMF_DATAMAPPER": IMFDataMapperConnector,
    "YFINANCE": YFinanceConnector,
}


def get_connector(provider: str, settings: Settings) -> BaseConnector:
    cls = CONNECTOR_CLASSES.get(provider)
    if cls is None:
        raise KeyError(f"No connector registered for provider '{provider}'")
    return cls(settings)
