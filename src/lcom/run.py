"""
Run the Route B chain over one promoted BOA LCOE file.

Reads ``optimal_lcoe_*.nc``, prices hydrogen, DAC CO2 and methanol per pixel for the LCOE year
2050 (the year of the paper's process data) from each pixel's LCOE and regional WACC, and writes
three files to ``<out_dir>/<run>/<scenario>/`` (e.g. ``y2050_full-load``): the result NetCDF,
``<stem>_assumptions_register.csv`` and ``<stem>_provenance.json``. ``lcom.plot`` and ``lcom.compare`` add
``figures/`` and ``tables/`` to that folder.

The BOA solution file of 2050 (``optimal_sol_*_GLOBAL_2050.nc``, by default next to the LCOE file)
supplies the coverage, the served fraction and the solar, wind and battery cost of each pixel. They set
the plant operation (see ``lcom.electricity``) and split the electricity cost by technology. The result
holds the LCOM split into cost items (``lcom_item_*_usd_per_t``) and both operation bounds.

An LCOE file that is the mean over several weather years needs the solution file of each year. The run
uses the mean coverage and served fraction and does not split the electricity by technology: the result
has no ``lcoe_<tech>`` and ``lcom_item_electricity_<tech>_usd_per_t``. Its run folder is the
folder of the LCOE file, as the mean file has no ``run`` attribute.

The WACC is the one the LCOE was priced with. It comes from the BOA cost workbook of the run
(``boa_cost_data.xlsx``), by default the copy next to the LCOE file. The LCOE file records the hash
of the workbook it used (``input_data_sha256``); the run stops if the workbook has a different hash.
Each pixel's cost key is resolved with ``single_point_run.costs_for_key``, the lookup BOA's own
query uses, so national and global-average fallbacks match the LCOE exactly.

Accepted LCOE layouts: ``schema_version`` 1 (BOA 1.9 and later, ``lcoe_basis`` per MWh
delivered), and files without a schema version written by BOA 1.8.0, which have the same
variables and LCOE definition.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import boa
import numpy as np
import xarray as xr
from boa.config.physical_parameters import LIFETIMES
from boa.inputs.costs import process_global_baseload_simulation_costs
from boa.model.single_point_run import costs_for_key

from lcom import register
from lcom.chain import air_cooling_cost, co2_cost, cost_items, lcoh, lcom
from lcom.constants import KWH_PER_KG_METHANOL_LHV
from lcom.electricity import (
    FULL_LOAD,
    OPERATIONS,
    PART_LOAD,
    TECHS,
    SolutionFileError,
    find_solution_files,
    lcoe_split,
    operation_layers,
    read_mean_solution,
    read_solution,
    weather_years,
)
from lcom.flags import (
    CHAIN_FLAGS,
    STANDING_FLAGS,
    check_cost_workbook_flags,
    lcoe_file_flags,
    log_flags,
    operation_flags,
)
from lcom.paper_inputs import (
    ECB_ACCESSED,
    ECB_SERIES,
    PAPER,
    USD_PER_EUR,
    RouteBParams,
    chain_inputs,
    route_b_params,
)

logger = logging.getLogger(__name__)

PRICED_YEAR = 2050
SCHEMA_VERSIONS = (1,)
LCOE_BASIS = "per_mwh_delivered"
LEGACY_BOA_VERSIONS = ("1.8.0",)
STATUS_OK = 1
COST_WORKBOOK_NAME = "boa_cost_data.xlsx"
REQUIRED_VARIABLES = ("lcoe", "cost_key_id", "status")
REQUIRED_ATTRS = ("cost_key_legend", "coverage_fraction", "cost_set")
# Stages whose electricity is a cost item (lcom_item_electricity_<stage>_usd_per_t).
ELECTRICITY_STAGES = ("electrolysis", "dac", "synthesis", "cooling")
ELECTRICITY_SPLIT = "solar, wind and battery, from the BOA solution file"
NO_ELECTRICITY_SPLIT = "none: the mean over weather years has no split into solar, wind and battery"
ROUTE = (
    "B: PEM electrolysis, direct CO2 hydrogenation, solid sorbent DAC with air-source heat pump, "
    "air cooling of the waste heat"
)

# Attributes carried from the LCOE file; all describe the LCOE run, not this one.
CARRIED_ATTRS = (
    "schema_version",
    "lcoe_basis",
    "capacity_ceiling_applied",
    "investment_horizon_years",
    "load_density_mw_km2",
    "coverage_fraction",
    "search_params_hash",
    "era5_weather_year",
    "era5_resolution_deg",
    "run",
    "input_set",
    "cost_set",
    "input_data_sha256",
    "boa_version",
    "run_created_at",
    "run_git_sha",
    "cost_key_legend",
    "status_legend",
    # Mean over weather years
    "aggregation",
    "aggregation_note",
    "source_runs",
    "input_sets",
)

# name -> (unit, description). Every variable is float32 on (year, lat, lon).
OUTPUT_VARIABLES: dict[str, tuple[str, str]] = {
    "lcoe": ("USD/MWh", "Levelised cost of electricity from the BOA run (input, copied)"),
    "wacc": ("fraction", "Cost of capital used for every stage"),
    "lcoh_usd_per_mwh": ("USD/MWh_H2", "Levelised cost of hydrogen, lower heating value"),
    "lcoh_usd_per_kg": ("USD/kg_H2", "Levelised cost of hydrogen per kg (33.33 kWh/kg LHV)"),
    "lcoh_electricity_usd_per_mwh": ("USD/MWh_H2", "LCOH: electricity"),
    "lcoh_capital_usd_per_mwh": ("USD/MWh_H2", "LCOH: electrolyser capital charge"),
    "lcoh_fom_usd_per_mwh": ("USD/MWh_H2", "LCOH: electrolyser fixed O&M"),
    "co2_cost_usd_per_t": ("USD/tCO2", "Cost of CO2 from direct air capture"),
    "co2_electricity_usd_per_t": ("USD/tCO2", "CO2: electricity (DAC and heat pump)"),
    "co2_capital_usd_per_t": ("USD/tCO2", "CO2: DAC and heat-pump capital charge"),
    "co2_fom_usd_per_t": ("USD/tCO2", "CO2: DAC and heat-pump fixed O&M"),
    "lcom_usd_per_mwh": ("USD/MWh_MeOH", "Levelised cost of methanol, lower heating value"),
    "lcom_usd_per_t": ("USD/t_MeOH", "Levelised cost of methanol per tonne (5.528 kWh/kg LHV)"),
    "lcom_hydrogen_usd_per_mwh": ("USD/MWh_MeOH", "LCOM: hydrogen feed"),
    "lcom_electricity_usd_per_mwh": ("USD/MWh_MeOH", "LCOM: synthesis-plant electricity"),
    "lcom_co2_usd_per_mwh": ("USD/MWh_MeOH", "LCOM: CO2 feed"),
    "lcom_capital_usd_per_mwh": ("USD/MWh_MeOH", "LCOM: synthesis-plant capital charge"),
    "lcom_fom_usd_per_mwh": ("USD/MWh_MeOH", "LCOM: synthesis-plant fixed O&M"),
    "lcom_cooling_usd_per_mwh": ("USD/MWh_MeOH", "LCOM: air cooling of electrolysis and synthesis waste heat"),
    "lcom_cooling_electricity_usd_per_mwh": ("USD/MWh_MeOH", "LCOM: air cooling electricity (fans and pump)"),
    "coverage": ("fraction", "BOA: share of the hours with the whole load met"),
    "served_fraction": ("fraction", "BOA: share of the baseload energy delivered"),
    "load_factor": ("fraction", "Share of the hours every plant runs at full load"),
    "electricity_price": ("USD/MWh", "Price of the electricity the plants use: LCOE * served / load factor"),
    **{f"lcoe_{tech}": ("USD/MWh", f"LCOE: {tech} (per MWh delivered)") for tech in TECHS},
    "lcom_item_electrolyser_usd_per_t": ("USD/t_MeOH", "LCOM item: electrolyser capital charge and fixed O&M"),
    "lcom_item_dac_usd_per_t": ("USD/t_MeOH", "LCOM item: DAC plant capital charge and fixed O&M"),
    "lcom_item_heat_pump_usd_per_t": ("USD/t_MeOH", "LCOM item: heat pump capital charge and fixed O&M"),
    "lcom_item_synthesis_usd_per_t": ("USD/t_MeOH", "LCOM item: synthesis plant capital charge and fixed O&M"),
    "lcom_item_air_cooling_usd_per_t": ("USD/t_MeOH", "LCOM item: air cooling capital charge and fixed O&M"),
    "lcom_item_electricity_electrolysis_usd_per_t": ("USD/t_MeOH", "LCOM item: electricity of the electrolyser"),
    "lcom_item_electricity_dac_usd_per_t": ("USD/t_MeOH", "LCOM item: electricity of DAC and heat pump"),
    "lcom_item_electricity_synthesis_usd_per_t": ("USD/t_MeOH", "LCOM item: electricity of the synthesis plant"),
    "lcom_item_electricity_cooling_usd_per_t": ("USD/t_MeOH", "LCOM item: electricity of the air cooling"),
    **{
        f"lcom_item_electricity_{tech}_usd_per_t": (
            "USD/t_MeOH",
            f"LCOM electricity of all stages, {tech} part (a second split of the four electricity items)",
        )
        for tech in TECHS
    },
    "lcom_full_load_usd_per_t": ("USD/t_MeOH", "LCOM with full-load operation in the fully met hours (bound)"),
    "lcom_part_load_usd_per_t": ("USD/t_MeOH", "LCOM with part-load operation in the partly met hours (bound)"),
}


class LcoeFileError(ValueError):
    """The LCOE file cannot be priced: unknown layout, missing cost set or a mismatching workbook."""


@dataclass(frozen=True)
class RunResult:
    netcdf: Path
    register: Path
    provenance: Path


def lcoe_layout(attrs: dict[str, Any], name: str) -> str:
    """The layout of a promoted LCOE file, from its attributes; raises for a layout this code does not know."""
    if "schema_version" in attrs:
        schema = int(attrs["schema_version"])
        if schema not in SCHEMA_VERSIONS:
            raise LcoeFileError(f"{name} has schema_version {schema}; this code reads {list(SCHEMA_VERSIONS)}.")
        if attrs.get("lcoe_basis") != LCOE_BASIS:
            raise LcoeFileError(f"{name} has lcoe_basis {attrs.get('lcoe_basis')!r}, not {LCOE_BASIS!r}.")
        return f"schema {schema}"
    boa_version = str(attrs.get("boa_version", ""))
    if boa_version in LEGACY_BOA_VERSIONS:
        logger.info("%s has no schema_version: legacy layout of BOA %s.", name, boa_version)
        return f"legacy BOA {boa_version}"
    raise LcoeFileError(f"{name} has no schema_version and comes from BOA {boa_version or 'unknown'}; refused.")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key_costs(
    legend: list[str], cost_key_id: np.ndarray, costs: xr.Dataset
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """WACC and fixed O&M share per technology for each pixel from its cost key; NaN without a cost key."""
    wacc = np.full(len(legend), np.nan)
    opex = {tech: np.full(len(legend), np.nan) for tech in TECHS}
    for i, key in enumerate(legend):
        if key:  # costs_for_key("") would return the global average
            _, opex_pct, wacc[i] = costs_for_key(key, costs)
            for tech in TECHS:
                opex[tech][i] = float(opex_pct[tech])
    return wacc[cost_key_id], {tech: values[cost_key_id] for tech, values in opex.items()}


def price(
    lcoe: np.ndarray,
    wacc: np.ndarray,
    valid: np.ndarray,
    load_factor: float | np.ndarray,
    params: RouteBParams,
    price_factor: float | np.ndarray = 1.0,
    lcoe_parts: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """
    All output layers for one year; NaN where ``valid`` is False. The plants pay ``lcoe * price_factor`` for
    their electricity. ``lcoe_parts`` (LCOE per technology) splits the electricity items by technology.
    """
    e = np.where(valid, lcoe * price_factor, 1.0)  # placeholder values keep the arithmetic finite; masked below
    w = np.where(valid, wacc, 0.05)
    hydrogen = lcoh(e, w, load_factor, params.electrolysis)
    co2 = co2_cost(e, w, load_factor, params.dac, params.heat_pump)
    cooling = air_cooling_cost(e, w, load_factor, params.electrolysis, params.methanol, params.air_cooling)
    methanol = lcom(e, w, load_factor, hydrogen, co2, params.methanol, cooling)
    items = {
        name: value * KWH_PER_KG_METHANOL_LHV
        for name, value in cost_items(hydrogen, co2, methanol, params.methanol, cooling).items()
    }
    electricity = sum(items[f"electricity_{stage}"] for stage in ELECTRICITY_STAGES)
    if lcoe_parts is not None:
        safe_lcoe = np.where(valid, lcoe, 1.0)
        for tech in TECHS:
            items[f"electricity_{tech}"] = electricity * np.where(valid, lcoe_parts[tech], 0.0) / safe_lcoe
    layers = {
        "lcoe": lcoe,
        "wacc": wacc,
        "load_factor": np.broadcast_to(load_factor, np.shape(lcoe)),
        "electricity_price": e,
        **{f"lcom_item_{name}_usd_per_t": value for name, value in items.items()},
        "lcoh_usd_per_mwh": hydrogen.total,
        "lcoh_usd_per_kg": hydrogen.usd_per_kg(),
        "lcoh_electricity_usd_per_mwh": hydrogen.electricity,
        "lcoh_capital_usd_per_mwh": hydrogen.capital,
        "lcoh_fom_usd_per_mwh": hydrogen.fom,
        "co2_cost_usd_per_t": co2.total,
        "co2_electricity_usd_per_t": co2.electricity,
        "co2_capital_usd_per_t": co2.capital,
        "co2_fom_usd_per_t": co2.fom,
        "lcom_usd_per_mwh": methanol.total,
        "lcom_usd_per_t": methanol.usd_per_tonne(),
        "lcom_hydrogen_usd_per_mwh": methanol.hydrogen,
        "lcom_electricity_usd_per_mwh": methanol.electricity,
        "lcom_co2_usd_per_mwh": methanol.co2,
        "lcom_capital_usd_per_mwh": methanol.capital,
        "lcom_fom_usd_per_mwh": methanol.fom,
        "lcom_cooling_usd_per_mwh": methanol.cooling,
        "lcom_cooling_electricity_usd_per_mwh": cooling.electricity,
    }
    return {name: np.where(valid, layer, np.nan).astype(np.float32) for name, layer in layers.items()}


def operation_bounds(
    lcoe: np.ndarray,
    wacc: np.ndarray,
    valid: np.ndarray,
    coverage: np.ndarray,
    served: np.ndarray,
    params: RouteBParams,
) -> dict[str, np.ndarray]:
    """LCOM per tonne with full-load and with part-load operation (``lcom.electricity``)."""
    bounds = {}
    for operation in (FULL_LOAD, PART_LOAD):
        cf, factor = operation_layers(operation, coverage, served, valid)
        name = "lcom_full_load_usd_per_t" if operation == FULL_LOAD else "lcom_part_load_usd_per_t"
        bounds[name] = price(lcoe, wacc, valid, cf, params, factor)["lcom_usd_per_t"]
    return bounds


def _number_token(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def scenario_name(year: int, load_factor: float | None, wacc: float | None, operation: str = FULL_LOAD) -> str:
    """Folder of one result in its run folder, e.g. ``y2050_full-load`` or ``y2050_lf0p85_wacc0p08``."""
    name = f"y{year}_" + (f"lf{_number_token(load_factor)}" if load_factor is not None else operation)
    return name + (f"_wacc{_number_token(wacc)}" if wacc is not None else "")


def output_stem(
    lcoe_path: Path, year: int, load_factor: float | None, wacc: float | None, operation: str = FULL_LOAD
) -> str:
    stem = lcoe_path.stem.removeprefix("optimal_lcoe_")
    suffix = "_partload" if operation == PART_LOAD and load_factor is None else ""
    suffix += "".join(f"_{tag}{_number_token(v)}" for tag, v in (("lf", load_factor), ("wacc", wacc)) if v is not None)
    return f"lcom_{stem}_y{year}{suffix}"


def _median(layer: np.ndarray, valid: np.ndarray) -> float:
    return float(np.median(layer[valid])) if valid.any() else float("nan")


def _netcdf_attr(value: Any) -> Any:
    """NetCDF attributes take strings and numbers only."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (str, int, float, np.integer, np.floating)):
        return value
    return str(value)


def run(
    lcoe_path: Path,
    out_dir: Path,
    cost_workbook: Path | None = None,
    load_factor: float | None = None,
    wacc: float | None = None,
    solution_paths: Sequence[Path] | None = None,
    operation: str = FULL_LOAD,
) -> RunResult:
    """
    Price Route B methanol for every pixel of ``lcoe_path`` in the LCOE year 2050.

    Args:
        lcoe_path: A promoted BOA LCOE file.
        out_dir: Output folder; results go to ``<out_dir>/<run>/``.
        cost_workbook: The BOA cost workbook of the LCOE run; default: ``boa_cost_data.xlsx`` next to
            ``lcoe_path``. BOA's cost cache goes to ``cache_costs/`` next to the workbook.
        load_factor: A fixed plant load factor in (0, 1] in place of ``operation``; it must not be more than
            the served fraction of any pixel.
        wacc: One cost of capital for every pixel instead of the regional WACC (e.g. the paper's 0.08).
        solution_paths: The BOA solution file of 2050, one per weather year of the LCOE file; default: the
            ``optimal_sol_*_GLOBAL_2050.nc`` files next to ``lcoe_path``.
        operation: ``full-load`` (default) or ``part-load``; see ``lcom.electricity``.
    """
    with xr.open_dataset(lcoe_path) as opened:
        missing = [v for v in REQUIRED_VARIABLES if v not in opened.variables]
        missing += [a for a in REQUIRED_ATTRS if a not in opened.attrs]
        if missing:
            raise LcoeFileError(f"{lcoe_path.name} is not a promoted LCOE file (missing {', '.join(missing)}).")
        attrs = dict(opened.attrs)
        layout = lcoe_layout(attrs, lcoe_path.name)
        years = [int(y) for y in opened["year"].values]
        if PRICED_YEAR not in years:
            raise LcoeFileError(f"{lcoe_path.name} has no LCOE for {PRICED_YEAR} (years {years}).")
        lcoe = opened["lcoe"].sel(year=PRICED_YEAR).values.astype(float)
        cost_key_id = opened["cost_key_id"].values.astype(int)
        status = opened["status"].values
        lat, lon = opened["lat"].values, opened["lon"].values

    if operation not in OPERATIONS:
        raise ValueError(f"operation must be one of {', '.join(OPERATIONS)}, got {operation!r}.")
    if load_factor is not None and not 0 < load_factor <= 1:
        raise ValueError(f"load_factor must be in (0, 1], got {load_factor}.")
    if wacc is not None and not 0 <= wacc < 1:
        raise ValueError(f"wacc must be in [0, 1), got {wacc}.")

    cost_set = str(attrs["cost_set"])
    workbook = cost_workbook or lcoe_path.parent / COST_WORKBOOK_NAME
    if not workbook.exists():
        raise LcoeFileError(
            f"No cost workbook for {lcoe_path.name} at {workbook}: copy {COST_WORKBOOK_NAME} of BOA cost set "
            f"'{cost_set}' next to the LCOE file, or give its path."
        )
    expected_sha = str(attrs.get("input_data_sha256", ""))
    workbook_sha = file_sha256(workbook)
    if not expected_sha:
        logger.warning("%s records no input_data_sha256: the cost workbook is not checked.", lcoe_path.name)
    elif workbook_sha != expected_sha:
        raise LcoeFileError(
            f"The cost workbook of '{cost_set}' (sha256 {workbook_sha[:12]}) is not the one {lcoe_path.name} was "
            f"built with ({expected_sha[:12]}); the regional WACC could differ from the LCOE's."
        )

    years = weather_years(attrs)
    paths_in = list(solution_paths) if solution_paths else find_solution_files(
        lcoe_path.parent, PRICED_YEAR, max(len(years), 1)
    )
    if len(years) > 1:
        solution = read_mean_solution(paths_in, attrs, lcoe, lat, lon, PRICED_YEAR)
    elif len(paths_in) == 1:
        solution = read_solution(paths_in[0], attrs, lcoe, lat, lon, PRICED_YEAR)
    else:
        raise SolutionFileError(f"{lcoe_path.name} is for one weather year; give one solution file.")

    flag_results = check_cost_workbook_flags(workbook)
    file_flags = lcoe_file_flags(attrs) + operation_flags(operation, load_factor is not None)
    log_flags(flag_results, file_flags)

    legend = str(attrs["cost_key_legend"]).split(",")
    has_key = np.array([bool(key) for key in legend])[cost_key_id]
    costs, _ = process_global_baseload_simulation_costs(PRICED_YEAR, workbook, workbook.parent / "cache_costs")
    regional_wacc, opex_pct = key_costs(legend, cost_key_id, costs)
    if wacc is None:
        wacc_layer = regional_wacc
        wacc_basis = "regional Renewables WACC of the LCOE run (Cost of capital sheet)"
    else:
        wacc_layer = np.where(has_key, wacc, np.nan)
        wacc_basis = f"fixed override {wacc} for every pixel"
    served, coverage = solution.served_fraction, solution.coverage
    valid = (
        (status == STATUS_OK)
        & np.isfinite(lcoe)
        & (lcoe > 0)
        & np.isfinite(wacc_layer)
        & np.isfinite(served)
        & np.isfinite(coverage)
        & (coverage > 0)
    )
    lcoe_parts = lcoe_split(solution, opex_pct, LIFETIMES, valid) if solution.installation_cost is not None else None

    params = route_b_params()
    cf, price_factor = operation_layers(operation, coverage, served, valid, load_factor)
    layers = price(lcoe, wacc_layer, valid, cf, params, price_factor, lcoe_parts)
    layers.update(operation_bounds(lcoe, wacc_layer, valid, coverage, served, params))
    layers["coverage"] = np.where(valid, coverage, np.nan).astype(np.float32)
    layers["served_fraction"] = np.where(valid, served, np.nan).astype(np.float32)
    if lcoe_parts is not None:
        layers.update({f"lcoe_{tech}": part.astype(np.float32) for tech, part in lcoe_parts.items()})
    variables = {name: spec for name, spec in OUTPUT_VARIABLES.items() if name in layers}
    logger.info("Priced %d: %d pixels.", PRICED_YEAR, int(valid.sum()))

    stem = output_stem(lcoe_path, PRICED_YEAR, load_factor, wacc, operation)
    run_name = str(attrs.get("run") or lcoe_path.parent.name)
    run_dir = out_dir / run_name / scenario_name(PRICED_YEAR, load_factor, wacc, operation)
    run_dir.mkdir(parents=True, exist_ok=True)
    paths = RunResult(
        run_dir / f"{stem}.nc", run_dir / f"{stem}_assumptions_register.csv", run_dir / f"{stem}_provenance.json"
    )

    created_at = datetime.now(UTC).isoformat(timespec="seconds")
    if load_factor is not None:
        load_factor_basis = f"fixed override {load_factor}; price LCOE * served / {load_factor}"
    elif operation == FULL_LOAD:
        load_factor_basis = "full load in the fully met hours: coverage per pixel; price LCOE * served / coverage"
    else:
        load_factor_basis = "part load in the partly met hours: served fraction per pixel; price LCOE"
    if len(years) > 1:
        load_factor_basis += f"; coverage and served fraction: mean over weather years {', '.join(years)}"
    median_names = (
        "load_factor",
        "coverage",
        "served_fraction",
        "lcom_usd_per_t",
        "lcom_full_load_usd_per_t",
        "lcom_part_load_usd_per_t",
        *(f"lcoe_{tech}" for tech in TECHS),
    )
    medians = {name: _median(layers[name], valid) for name in median_names if name in layers}
    data_flags = ",".join(f.key for f in (*(r.flag for r in flag_results), *STANDING_FLAGS, *CHAIN_FLAGS, *file_flags))
    carried = {k: attrs[k] for k in CARRIED_ATTRS if k in attrs}
    out_attrs = {
        **carried,
        "run": run_name,
        "capacity_ceiling_applied": attrs.get("capacity_ceiling_applied", "not recorded"),
        "title": "Levelised cost of methanol (Route B) from the BOA LCOE",
        "lcoe_file": lcoe_path.name,
        "lcoe_layout": layout,
        "priced_year": PRICED_YEAR,
        "route": ROUTE,
        "process_data": PAPER,
        "usd_per_eur": USD_PER_EUR,
        "usd_per_eur_source": f"ECB {ECB_SERIES}, 2024 annual average, accessed {ECB_ACCESSED}",
        "operation": "fixed load factor" if load_factor is not None else operation,
        "load_factor_basis": load_factor_basis,
        "solution_file": solution.name,
        "electricity_split": ELECTRICITY_SPLIT if lcoe_parts is not None else NO_ELECTRICITY_SPLIT,
        "wacc_basis": wacc_basis,
        "dac_productivity": params.dac.productivity,
        "data_flags": data_flags,
        "lcom_version": version("economic-complexity"),
        "pricing_boa_version": boa.__version__,
        "created_at": created_at,
    }

    data_vars = {
        name: (("year", "lat", "lon"), layers[name][np.newaxis], {"units": unit, "description": description})
        for name, (unit, description) in variables.items()
    }
    data_vars["cost_key_id"] = (
        ("lat", "lon"),
        cost_key_id.astype("int16"),
        {"description": "Index into cost_key_legend"},
    )
    data_vars["status"] = (("lat", "lon"), status.astype("int8"), {"description": "Index into status_legend"})
    out = xr.Dataset(
        data_vars=data_vars,
        coords={"year": np.array([PRICED_YEAR], dtype="int32"), "lat": lat, "lon": lon},
        attrs={k: _netcdf_attr(v) for k, v in out_attrs.items()},
    )
    encoding = {name: {"zlib": True, "complevel": 4, "dtype": "float32"} for name in variables}
    out.to_netcdf(paths.netcdf, encoding=encoding)

    priced_wacc = wacc_layer[valid]
    wacc_summary = {
        "pixels_priced": int(valid.sum()),
        "min": float(priced_wacc.min()) if valid.any() else float("nan"),
        "median": float(np.median(priced_wacc)) if valid.any() else float("nan"),
        "max": float(priced_wacc.max()) if valid.any() else float("nan"),
    }
    rows = register.input_rows(chain_inputs(), PRICED_YEAR)
    rows += [
        {
            "stage": "currency",
            "parameter": "usd_per_eur",
            "year": 2024,
            "value": USD_PER_EUR,
            "unit": "USD/EUR",
            "source": f"ECB data portal, series {ECB_SERIES}, accessed {ECB_ACCESSED}",
            "status": "ecb",
            "basis": "2024 annual average reference rate",
            "data_flags": "eur-usd-annual-rate",
        },
        {
            "stage": "boa",
            "parameter": "load_factor",
            "year": "all",
            "value": medians["load_factor"],
            "unit": "fraction (median over priced pixels)",
            "source": f"{load_factor_basis}; {solution.name}; ERA5 weather year "
            f"{attrs.get('era5_weather_year', '')}",
            "status": "boa-run" if load_factor is None else "override",
            "basis": f"share of hours every plant runs at full load; median coverage {medians['coverage']:.4f}, "
            f"median served fraction {medians['served_fraction']:.4f}",
            "data_flags": ";".join(f.key for f in file_flags if f.key.startswith("operation.")),
        },
        {
            "stage": "boa",
            "parameter": "wacc",
            "year": PRICED_YEAR,
            "value": wacc_summary["median"],
            "unit": "fraction (median over priced pixels)",
            "source": f"{wacc_basis}; cost workbook sha256 {workbook_sha[:12]}",
            "status": "boa-run" if wacc is None else "override",
            "basis": f"min {wacc_summary['min']:.4f}, max {wacc_summary['max']:.4f}, "
            f"{wacc_summary['pixels_priced']} pixels",
            "data_flags": "wacc.country" if wacc is None else "",
        },
    ]
    register.write_register(rows, paths.register)
    register.write_provenance(
        {
            "title": out_attrs["title"],
            "created_at": created_at,
            "lcom_version": out_attrs["lcom_version"],
            "pricing_boa_version": boa.__version__,
            "lcoe_file": lcoe_path.name,
            "lcoe_layout": layout,
            "lcoe_run": {k: v for k, v in carried.items() if k != "cost_key_legend"},
            "cost_workbook_sha256": workbook_sha,
            "priced_year": PRICED_YEAR,
            "route": ROUTE,
            "process_data": PAPER,
            "usd_per_eur": {"value": USD_PER_EUR, "series": ECB_SERIES, "accessed": ECB_ACCESSED},
            "solution_file": solution.name,
            "electricity_split": out_attrs["electricity_split"],
            "operation": {
                "mode": out_attrs["operation"],
                "basis": load_factor_basis,
                "median": {k: medians[k] for k in ("load_factor", "coverage", "served_fraction")},
                "median_lcom_usd_per_t": {
                    "result": medians["lcom_usd_per_t"],
                    "full_load": medians["lcom_full_load_usd_per_t"],
                    "part_load": medians["lcom_part_load_usd_per_t"],
                },
            },
            "median_lcoe_usd_per_mwh": {tech: medians[f"lcoe_{tech}"] for tech in TECHS if f"lcoe_{tech}" in medians},
            "wacc": {"basis": wacc_basis, **wacc_summary},
            "data_flags": register.flag_records(flag_results, file_flags),
        },
        paths.provenance,
    )
    logger.info("Wrote %s, %s and %s.", paths.netcdf.name, paths.register.name, paths.provenance.name)
    return paths
