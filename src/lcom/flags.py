"""
Reviewed table of data flags: inputs whose source is unverified, differs from the source they
should come from, or rests on a simplification of this chain. Flags travel with the results: the
run logs a warning for each one, and the output file and assumptions register list them, so a
result cannot be separated from its caveats.

The cost-workbook flags come from the review of the BOA cost workbook. Each records the value the
workbook held when it was reviewed. ``check_cost_workbook_flags`` compares the workbook in use
against that value, so a flag does not go stale silently when the workbook changes.

Reference for the IRENA figures: IRENA, *Renewable Power Generation Costs in 2024*, July 2025,
Table 2.1 (onshore wind) and Table 3.1 (utility-scale solar PV), weighted-average total installed
cost in 2024 USD/kW. https://www.irena.org/Publications/2025/Jun/Renewable-Power-Generation-Costs-in-2024
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from lcom.paper_inputs import (
    FLAG_COOLING_WEATHER_FIXED,
    FLAG_DAC_PRODUCTIVITY_FIXED,
    FLAG_DAC_WEATHER_FIXED,
    FLAG_ELECTROLYSER_COST_IEA,
    FLAG_EUR_ANNUAL_RATE,
)

logger = logging.getLogger(__name__)

STATUS_DEVIATES = "deviates-from-cited-source"
STATUS_STAND_IN = "country-stand-in-for-region"
STATUS_NOT_IDENTIFIED = "source-not-identified"
STATUS_SIMPLIFIED = "simplification"
STATUS_UNCONSTRAINED = "constraint-not-applied"

IRENA_2024 = "IRENA, Renewable Power Generation Costs in 2024 (2025), Table 2.1 / Table 3.1"
_BATTERY_NOTE = (
    "IRENA (2025) reports a global 2024 utility-scale battery storage system price of about 192 USD/kWh; "
    "the workbook value is not from that report."
)


@dataclass(frozen=True)
class DataFlag:
    key: str
    status: str
    description: str
    # Where the value sits in the cost workbook, for flags that can be checked against it.
    region: str | None = None
    tech: str | None = None  # "Solar PV" | "Onshore wind" | "Battery"
    workbook_value: float | None = None  # 2024 value when the flag was reviewed
    reference_value: float | None = None  # the value in the cited source, if it has one
    reference: str = ""
    subregion: str | None = None  # "subregion code" of the workbook row; None: the region row


COST_WORKBOOK_FLAGS: tuple[DataFlag, ...] = (
    DataFlag(
        "capex.china.solar",
        STATUS_DEVIATES,
        "China solar PV CAPEX differs from IRENA (591 USD/kW); source of the workbook value not identified.",
        "China",
        "Solar PV",
        530.0,
        591.0,
        IRENA_2024,
    ),
    DataFlag(
        "capex.china.provinces",
        STATUS_NOT_IDENTIFIED,
        "Five Chinese provinces have their own solar PV and onshore wind CAPEX, a fixed share of the China "
        "value: 85 % in Gansu (CN-GS) and Qinghai (CN-QH), 80 % in Shandong (CN-SD), 75 % in Inner Mongolia "
        "(CN-NM) and Xinjiang (CN-XJ; 85 % in 2100 only). Source of the shares not identified.",
        "China",
        "Solar PV",
        397.5,
        None,
        subregion="CHN:CN-XJ",
    ),
    DataFlag(
        "capex.china.wind",
        STATUS_DEVIATES,
        "China onshore wind CAPEX differs from IRENA (856 USD/kW); source of the workbook value not identified.",
        "China",
        "Onshore wind",
        753.0,
        856.0,
        IRENA_2024,
    ),
    DataFlag(
        "capex.north_america.wind",
        STATUS_DEVIATES,
        "North America onshore wind CAPEX matches neither IRENA's United States (1568) nor Other North "
        "America (1238); it looks like a blend. Source not identified.",
        "North America",
        "Onshore wind",
        1486.4375,
        None,
        IRENA_2024,
    ),
    DataFlag(
        "capex.north_america.solar",
        STATUS_STAND_IN,
        "North America solar PV CAPEX is the IRENA United States value (1058); IRENA's Other North America is 1206.",
        "North America",
        "Solar PV",
        1058.0,
        1206.0,
        IRENA_2024,
    ),
    DataFlag(
        "capex.south_america.solar",
        STATUS_STAND_IN,
        "South America solar PV CAPEX is the IRENA Brazil value (724); IRENA's Other South America is 1048.",
        "South America",
        "Solar PV",
        724.0,
        1048.0,
        IRENA_2024,
    ),
    DataFlag(
        "capex.south_america.wind",
        STATUS_STAND_IN,
        "South America onshore wind CAPEX is the IRENA Brazil value (1307); IRENA's Other South America is 1492.",
        "South America",
        "Onshore wind",
        1307.0,
        1492.0,
        IRENA_2024,
    ),
    DataFlag(
        "capex.middle_east.solar",
        STATUS_NOT_IDENTIFIED,
        "Middle East solar PV CAPEX has no IRENA 2024 region of its own; source of 583.13 USD/kW not identified.",
        "Middle East",
        "Solar PV",
        583.126166,
        None,
        IRENA_2024,
    ),
    DataFlag(
        "capex.middle_east.wind",
        STATUS_STAND_IN,
        "Middle East onshore wind CAPEX equals IRENA's Eurasia value (1425).",
        "Middle East",
        "Onshore wind",
        1425.0,
        1425.0,
        IRENA_2024,
    ),
    DataFlag(
        "capex.battery.global",
        STATUS_DEVIATES,
        "Battery CAPEX (125 USD/kWh in every region except China) does not match IRENA. " + _BATTERY_NOTE,
        "India",
        "Battery",
        125.0,
        192.0,
        IRENA_2024,
    ),
    DataFlag(
        "capex.battery.china",
        STATUS_NOT_IDENTIFIED,
        "China battery CAPEX (84.36 USD/kWh) source not identified. " + _BATTERY_NOTE,
        "China",
        "Battery",
        84.36,
        192.0,
        IRENA_2024,
    ),
)

# BOA flags without a numeric check against the cost workbook. They always apply.
STANDING_FLAGS: tuple[DataFlag, ...] = (
    DataFlag(
        "opex.world",
        STATUS_NOT_IDENTIFIED,
        "RES OPEX fractions (solar 1 %, wind 2 %, battery 2 % of CAPEX per year) are not in the IRENA 2024 "
        "report text; source not identified.",
    ),
    DataFlag(
        "capex.trajectory",
        STATUS_NOT_IDENTIFIED,
        "The 2025-2050 CAPEX trajectories are the workbook's own projections; origin not identified.",
    ),
    DataFlag(
        "wacc.country",
        STATUS_NOT_IDENTIFIED,
        "Country cost of capital: the cost of equity is consistent with Damodaran's total equity risk premium "
        "by country (ctryprem, January 2026) plus a common risk-free rate and a beta of about 1.13, but the "
        "derivation, the cost of debt and the capital structure are not recorded. This chain uses the same "
        "WACC for every stage, so the flag applies to every cost it reports.",
    ),
)

# Flags of this chain's inputs and simplifications.
CHAIN_FLAGS: tuple[DataFlag, ...] = (
    DataFlag(
        FLAG_EUR_ANNUAL_RATE,
        STATUS_SIMPLIFIED,
        "Paper costs are January 2024 EUR (HICP adjusted); they are converted with one rate, the ECB 2024 "
        "annual average (1.08238 USD/EUR). BOA costs are 2024 USD.",
    ),
    DataFlag(
        FLAG_ELECTROLYSER_COST_IEA,
        STATUS_SIMPLIFIED,
        "Electrolyser CAPEX is not the paper's 553 EUR/kW (IEA 2019): it is 920 USD/kW for every pixel, the "
        "midpoint of the IEA World Energy Outlook 2025 values for 2050 (Stated Policies, 2024 USD, installed "
        "cost including EPC): 390 (China) and 1,450 USD/kW (rest of the world). The IEA value is a weighted "
        "average of electrolysis technologies, not PEM alone. FOM is 3 % of CAPEX (IEA Global Hydrogen Review "
        "2025) in place of the paper's 2 %. The efficiency stays at the paper's 70 % (LHV); the IEA gives "
        "63 to 64 % up to 2030. Stack replacement is not modelled: the IEA stack lifetime is 50,000 h, about "
        "6 years at full load, against a plant lifetime of 20 years.",
    ),
    DataFlag(
        FLAG_DAC_WEATHER_FIXED,
        STATUS_SIMPLIFIED,
        "DAC electricity and heat demand and the heat pump COP are one value for every pixel: the medians of "
        "the paper's 20,265 regions. They depend on temperature and humidity; in hot dry regions (mean above "
        "25 C, relative humidity below 35 %) the median DAC electricity is 0.53 instead of 0.45 MWh/tCO2.",
    ),
    DataFlag(
        FLAG_DAC_PRODUCTIVITY_FIXED,
        STATUS_SIMPLIFIED,
        "DAC relative productivity is 1 for every pixel (paper median 1.005). In hot dry regions the paper's "
        "median is 0.65, which raises the DAC capital and O&M per tonne by a factor of 1.55 there.",
    ),
    DataFlag(
        FLAG_COOLING_WEATHER_FIXED,
        STATUS_SIMPLIFIED,
        "Air cooling electricity, availability and CAPEX are one value for every pixel: the medians of the paper's "
        "20,265 regions (0.042 kWh_el/kWh_th, 0.984) and the paper's CAPEX at 20 C design air temperature. The "
        "cooler is sized for the annual mean availability; hours above 35 C, when air cooling cannot run, are not "
        "covered. Where the mean temperature is above 25 C the medians are 0.067 kWh_el/kWh_th and 0.957; in hot "
        "dry regions (relative humidity below 35 %) 0.151 and 0.759.",
    ),
    DataFlag(
        "heat-integration-not-modelled",
        STATUS_SIMPLIFIED,
        "All DAC heat comes from an air-source heat pump. Waste heat of electrolysis and synthesis (about "
        "2.9 MWh/t_MeOH at 40 C) goes to air cooling, and purge gas heat (0.49 MWh/t_MeOH) is not used. "
        "Estimated effect: about 0.5 MWh_el/t_MeOH, 3 to 4 % of LCOM, plus part of the air cooling cost, which "
        "this chain overstates.",
    ),
    DataFlag(
        "firm-power-design",
        STATUS_SIMPLIFIED,
        "BOA sizes solar, wind and battery for firm power, and the electrolyser, DAC and synthesis plant run on it "
        "at constant load. A flexible design (a larger electrolyser with a hydrogen buffer in place of part of the "
        "battery) is not modelled. With the same costs a flexible design cannot cost more, so the LCOM is an upper "
        "bound. lcoe_battery shows the part of the LCOE that a hydrogen buffer could replace.",
    ),
)

# Flags set by the operation of the plants; see ``operation_flags``.
OPERATION_FULL_LOAD = DataFlag(
    "operation.full-load-only",
    STATUS_SIMPLIFIED,
    "The plants run at full load only in the hours where BOA meets the whole load (coverage). The energy that BOA "
    "delivers in the partly met hours is paid for but not used, so the price is LCOE * served / coverage. "
    "lcom_part_load_usd_per_t is the bound with part-load operation in those hours.",
)
OPERATION_PART_LOAD = DataFlag(
    "operation.part-load-no-minimum",
    STATUS_SIMPLIFIED,
    "The plants also run at part load in the partly met hours, with no minimum load (methanol synthesis: about "
    "20 %) and no loss of efficiency at part load. lcom_full_load_usd_per_t is the bound with full-load operation.",
)
OPERATION_FIXED = DataFlag(
    "operation.fixed-load-factor",
    STATUS_SIMPLIFIED,
    "The plants run at full load for a fixed share of the hours (command-line load factor) and pay for all the "
    "energy that BOA delivers, so the price is LCOE * served / load factor.",
)
OPERATION_FLAGS: tuple[DataFlag, ...] = (OPERATION_FULL_LOAD, OPERATION_PART_LOAD, OPERATION_FIXED)

# Flags set by the attributes of the LCOE file; see ``lcoe_file_flags``.
LCOE_CEILING_NOT_APPLIED = DataFlag(
    "lcoe.capacity-ceiling-not-applied",
    STATUS_UNCONSTRAINED,
    "BOA did not apply its capacity ceiling to this LCOE file (capacity_ceiling_applied is 0, or not recorded "
    "in a BOA 1.8.0 file, which has no ceiling). Each LCOE is the unconstrained optimum. BOA states that the "
    "ceiling binds nearly everywhere once it is applied, so the LCOE and every cost of this chain are optimistic.",
)
LCOE_WEATHER_YEAR_MEAN = DataFlag(
    "lcoe.weather-year-mean",
    STATUS_SIMPLIFIED,
    "The LCOE is the pixel-wise mean of separate optima of several weather years, not the LCOE of one design "
    "that meets the coverage target in every year. The coverage and the served fraction are the means of the "
    "solution files of these years, so the electricity price uses the ratio of the means. The electricity is one "
    "cost item: the mean has no split into solar, wind and battery.",
)
LCOE_FILE_FLAGS: tuple[DataFlag, ...] = (LCOE_CEILING_NOT_APPLIED, LCOE_WEATHER_YEAR_MEAN)

ALL_FLAGS = COST_WORKBOOK_FLAGS + STANDING_FLAGS + CHAIN_FLAGS + LCOE_FILE_FLAGS + OPERATION_FLAGS


def operation_flags(operation: str, fixed_load_factor: bool) -> tuple[DataFlag, ...]:
    """The flag of the plant operation: ``full-load``, ``part-load`` or a fixed load factor."""
    if fixed_load_factor:
        return (OPERATION_FIXED,)
    return (OPERATION_FULL_LOAD,) if operation == "full-load" else (OPERATION_PART_LOAD,)


def lcoe_file_flags(attrs: dict) -> tuple[DataFlag, ...]:
    """The flags that the attributes of an LCOE file set."""
    flags = () if attrs.get("capacity_ceiling_applied") else (LCOE_CEILING_NOT_APPLIED,)
    if "," in str(attrs.get("era5_weather_year", "")):
        flags += (LCOE_WEATHER_YEAR_MEAN,)
    return flags


@dataclass(frozen=True)
class FlagResult:
    flag: DataFlag
    found: float | None
    unchanged: bool  # the workbook still holds the reviewed value


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {c: str(c).strip().lower().replace("_", " ") if not isinstance(c, int) else c for c in df.columns}
    df = df.rename(columns=renamed)
    return df.rename(columns={"technology": "tech"})


def check_cost_workbook_flags(path: Path, year: int = 2024) -> list[FlagResult]:
    """
    Compare each cost-workbook flag with the workbook at ``path``. A flag whose workbook value
    has changed is reported with ``unchanged=False``: its review no longer holds.
    """
    capex = _normalise_columns(pd.read_excel(path, sheet_name="RES CAPEX projections"))
    capex["irena region"] = capex["irena region"].astype(str).str.strip()
    if year not in capex.columns:
        raise ValueError(f"RES CAPEX projections in {path.name} has no {year} column.")
    # Workbooks from 2026 add subregion rows (e.g. CHN:CN-GS) under a region; older ones have no column or
    # an empty one. A subregion flag does not apply to a workbook without subregion rows.
    subregion = capex.get("subregion code", pd.Series(None, index=capex.index, dtype=object))
    has_subregions = bool(subregion.notna().any())
    results = []
    for flag in COST_WORKBOOK_FLAGS:
        if flag.subregion and not has_subregions:
            continue
        in_row = subregion == flag.subregion if flag.subregion else subregion.isna()
        rows = capex[(capex["irena region"] == flag.region) & (capex["tech"] == flag.tech) & in_row]
        found = float(rows[year].iloc[0]) if len(rows) == 1 else None
        unchanged = (
            found is not None
            and flag.workbook_value is not None
            and abs(found - flag.workbook_value) <= 1e-4 * abs(flag.workbook_value)
        )
        results.append(FlagResult(flag, found, unchanged))
    return results


def log_flags(results: list[FlagResult], file_flags: tuple[DataFlag, ...] = ()) -> None:
    """One warning per flag, so a run log states every caveat that applies."""
    for result in results:
        flag = result.flag
        if not result.unchanged:
            logger.warning(
                "[DATA FLAG STALE] %s: the cost workbook value is now %s, not the reviewed %s; review the flag.",
                flag.key,
                result.found,
                flag.workbook_value,
            )
        logger.warning("[DATA FLAG] %s (%s): %s", flag.key, flag.status, flag.description)
    for flag in (*STANDING_FLAGS, *CHAIN_FLAGS, *file_flags):
        logger.warning("[DATA FLAG] %s (%s): %s", flag.key, flag.status, flag.description)
