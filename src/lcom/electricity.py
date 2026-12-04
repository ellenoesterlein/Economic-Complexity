"""
Electricity of the chain: the BOA solution file of the priced year, the split of each pixel's LCOE into solar,
wind and battery, and the price and load factor of the plants.

The promoted LCOE file has the LCOE only. BOA writes the cost of each technology and the served fraction to its
per-year solution file ``optimal_sol_*_GLOBAL_<year>.nc``. With ``inst`` the year-0 installation cost of a
technology, ``opex`` its fixed O&M share of CAPEX per year, ``S = sum_{t=1..H} (1 + w)^-t`` over the investment
horizon ``H``, ``load`` the baseload in MW and ``served`` the share of the baseload energy that the system
delivers:

    LCOE = sum_tech inst_tech * (1 + opex_tech * S) / (load * 8760 * S * served)

This is BOA's closed form when no technology is installed again within ``H`` (every BOA lifetime is at least
``H``). ``lcoe_split`` makes sure that the three parts add up to the LCOE of the file.

BOA supplies firm power: in the ``coverage`` share of the hours it meets the whole load; in the other hours it
delivers part of the load. The plants operate in one of two ways:

- ``full-load`` (default): the plants run at full load only in the fully met hours. The energy of the other
  hours is paid for but not used. Load factor ``coverage``, price ``LCOE * served / coverage``.
- ``part-load``: the plants also use the energy of the partly met hours, with no minimum load and no loss of
  efficiency. Load factor ``served``, price ``LCOE``.

A fixed load factor ``CF`` (an override) has the price ``LCOE * served / CF`` and must not be more than
``served``.

An LCOE file that is the mean over several weather years (``era5_weather_year`` such as ``2015,2020,2025``) needs
one solution file per weather year. ``read_mean_solution`` uses the pixel-wise mean of their coverage and served
fraction and makes sure that the mean of their LCOE is the LCOE of the file. The mean has no split into solar,
wind and battery.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from lcom.constants import HOURS_IN_YEAR

TECHS = ("solar", "wind", "battery")
FULL_LOAD = "full-load"
PART_LOAD = "part-load"
OPERATIONS = (FULL_LOAD, PART_LOAD)
SOLUTION_GLOB = "optimal_sol_*_GLOBAL_{year}.nc"
SOLUTION_VARIABLES = (
    "lcoe",
    "coverage",
    "served_fraction",
    "load_mw",
    "cost_of_capital",
    *(f"installation_cost_{tech}" for tech in TECHS),
)
# Attributes the solution file and the promoted LCOE file must share.
SHARED_ATTRS = ("coverage_fraction", "search_params_hash", "era5_weather_year", "investment_horizon_years")
SPLIT_RTOL = 1e-4


class SolutionFileError(ValueError):
    """The BOA solution file is missing or does not belong to the LCOE file."""


@dataclass(frozen=True)
class Solution:
    """
    The layers of one BOA solution file, or the mean of one per weather year, on the grid of the LCOE file.
    ``installation_cost`` is None for a mean: the mean has no split into solar, wind and battery.
    """

    paths: tuple[Path, ...]
    lcoe: np.ndarray
    coverage: np.ndarray
    served_fraction: np.ndarray
    load_mw: np.ndarray
    cost_of_capital: np.ndarray
    installation_cost: dict[str, np.ndarray] | None
    horizon: int

    @property
    def name(self) -> str:
        """The file names, separated by ';'."""
        return ";".join(path.name for path in self.paths)


def weather_years(attrs: dict[str, Any]) -> list[str]:
    """The ERA5 weather years of an LCOE file: one, or several for a mean over weather years."""
    return [y.strip() for y in str(attrs.get("era5_weather_year", "")).split(",") if y.strip()]


def find_solution_files(folder: Path, year: int, count: int = 1) -> list[Path]:
    """The ``count`` solution files of ``year`` in ``folder`` (one per weather year of the LCOE file)."""
    found = sorted(folder.glob(SOLUTION_GLOB.format(year=year)))
    if len(found) != count:
        what = "No" if not found else f"{len(found)}"
        raise SolutionFileError(
            f"{what} BOA solution file {SOLUTION_GLOB.format(year=year)} in {folder}, expected {count} (one per "
            "weather year): copy the files from <BOA root>/runs/<run>/outputs/<weather>/<density>/<coverage>/nc/"
            "GLOBAL/, or give their paths."
        )
    return found


def _same(a: Any, b: Any) -> bool:
    try:
        return bool(np.isclose(float(a), float(b)))
    except (TypeError, ValueError):
        return str(a) == str(b)


def _read_layers(
    path: Path, lcoe_attrs: dict[str, Any], lat: np.ndarray, lon: np.ndarray, year: int, weather_year: str
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Attributes and layers of one solution file; raises if it does not belong to the LCOE run."""
    with xr.open_dataset(path) as ds:
        missing = [v for v in SOLUTION_VARIABLES if v not in ds.variables]
        if missing:
            raise SolutionFileError(f"{path.name} is not a BOA solution file (missing {', '.join(missing)}).")
        attrs = dict(ds.attrs)
        if int(attrs.get("investment_year", -1)) != year:
            raise SolutionFileError(f"{path.name} is for investment year {attrs.get('investment_year')}, not {year}.")
        expected = {**lcoe_attrs, "era5_weather_year": weather_year}
        for name in SHARED_ATTRS:
            if name in lcoe_attrs and not _same(attrs.get(name), expected[name]):
                raise SolutionFileError(
                    f"{path.name} has {name} {attrs.get(name)!r}; the LCOE file has {lcoe_attrs[name]!r}."
                )
        if ds["lat"].shape != lat.shape or ds["lon"].shape != lon.shape or not (
            np.allclose(ds["lat"].values, lat) and np.allclose(ds["lon"].values, lon)
        ):
            raise SolutionFileError(f"{path.name} is not on the grid of the LCOE file.")
        layer = {name: ds[name].values.astype(float) for name in SOLUTION_VARIABLES}
    return attrs, layer


def _check_lcoe(solution_lcoe: np.ndarray, lcoe: np.ndarray, what: str, year: int) -> None:
    both = np.isfinite(solution_lcoe) & np.isfinite(lcoe)
    if not np.array_equal(np.isfinite(solution_lcoe), np.isfinite(lcoe)) or not np.allclose(
        solution_lcoe[both], lcoe[both], rtol=1e-6
    ):
        raise SolutionFileError(f"The LCOE {what} is not the LCOE of the promoted file for {year}.")


def read_solution(
    path: Path, lcoe_attrs: dict[str, Any], lcoe: np.ndarray, lat: np.ndarray, lon: np.ndarray, year: int
) -> Solution:
    """
    Read the solution file and make sure it belongs to the LCOE file: same run attributes, investment year,
    grid and, where either has a value, the same LCOE.
    """
    attrs, layer = _read_layers(path, lcoe_attrs, lat, lon, year, str(lcoe_attrs.get("era5_weather_year", "")))
    _check_lcoe(layer["lcoe"], lcoe, f"in {path.name}", year)
    return Solution(
        paths=(path,),
        lcoe=layer["lcoe"],
        coverage=layer["coverage"],
        served_fraction=layer["served_fraction"],
        load_mw=layer["load_mw"],
        cost_of_capital=layer["cost_of_capital"],
        installation_cost={tech: layer[f"installation_cost_{tech}"] for tech in TECHS},
        horizon=int(attrs.get("investment_horizon_years", lcoe_attrs.get("investment_horizon_years"))),
    )


def read_mean_solution(
    paths: list[Path], lcoe_attrs: dict[str, Any], lcoe: np.ndarray, lat: np.ndarray, lon: np.ndarray, year: int
) -> Solution:
    """
    Read one solution file per weather year of a mean LCOE file and take the pixel-wise mean of the layers. Each
    file must belong to the run (as in ``read_solution``) and the mean of their LCOE must be the LCOE of the file.
    """
    years = weather_years(lcoe_attrs)
    by_year: dict[str, dict[str, np.ndarray]] = {}
    for path in paths:
        with xr.open_dataset(path) as ds:
            weather_year = str(ds.attrs.get("era5_weather_year", ""))
        if weather_year not in years or weather_year in by_year:
            raise SolutionFileError(
                f"{path.name} is for weather year {weather_year or 'unknown'}; the LCOE file needs one solution file "
                f"for each of {', '.join(years)}."
            )
        _, by_year[weather_year] = _read_layers(path, lcoe_attrs, lat, lon, year, weather_year)
    if sorted(by_year) != sorted(years):
        raise SolutionFileError(
            f"Solution files for weather years {', '.join(sorted(by_year))}; the LCOE file needs {', '.join(years)}."
        )
    # Plain mean: NaN unless every year has a value, as in the mean LCOE file.
    mean = {name: np.mean([by_year[y][name] for y in years], axis=0) for name in SOLUTION_VARIABLES}
    _check_lcoe(mean["lcoe"], lcoe, f"mean of {', '.join(p.name for p in paths)}", year)
    return Solution(
        paths=tuple(paths),
        lcoe=mean["lcoe"],
        coverage=mean["coverage"],
        served_fraction=mean["served_fraction"],
        load_mw=mean["load_mw"],
        cost_of_capital=mean["cost_of_capital"],
        installation_cost=None,
        horizon=int(lcoe_attrs.get("investment_horizon_years", 0)),
    )


def lcoe_split(
    solution: Solution, opex_pct: dict[str, np.ndarray], lifetimes: dict[str, int], valid: np.ndarray
) -> dict[str, np.ndarray]:
    """
    The LCOE per technology in USD per MWh delivered; the parts add up to the LCOE. ``opex_pct`` is the fixed
    O&M share of CAPEX per technology and pixel, from the cost workbook of the run.
    """
    if solution.installation_cost is None:
        raise SolutionFileError(f"{solution.name} has no solar, wind and battery cost to split the LCOE.")
    short = [tech for tech in TECHS if lifetimes[tech] < solution.horizon]
    if short:
        raise SolutionFileError(
            f"Lifetime of {', '.join(short)} is shorter than the {solution.horizon}-year horizon: BOA installs it "
            "again, which this split does not include."
        )
    w = np.where(valid, solution.cost_of_capital, 0.05)
    annuity_sum = sum((1.0 + w) ** -t for t in range(1, solution.horizon + 1))
    delivered = np.where(valid, solution.load_mw * HOURS_IN_YEAR * annuity_sum * solution.served_fraction, 1.0)
    with np.errstate(invalid="ignore"):
        split = {
            tech: np.where(valid, solution.installation_cost[tech] * (1.0 + opex_pct[tech] * annuity_sum) / delivered,
                           np.nan)
            for tech in TECHS
        }
    total = sum(split.values())
    if valid.any() and not np.allclose(total[valid], solution.lcoe[valid], rtol=SPLIT_RTOL):
        worst = float(np.nanmax(np.abs(total[valid] / solution.lcoe[valid] - 1)))
        raise SolutionFileError(
            f"Solar, wind and battery cost in {solution.name} do not add up to the LCOE (largest difference "
            f"{worst:.2%}); the cost workbook may not be the one of the run."
        )
    return split


def operation_layers(
    operation: str, coverage: np.ndarray, served: np.ndarray, valid: np.ndarray, load_factor: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load factor of the plants and the ratio of the electricity price to the LCOE, per pixel.

    The plants pay for all the energy the system delivers (``served``) and use the share ``CF`` of the hours
    at full load, so the price is ``LCOE * served / CF``.
    """
    if load_factor is not None:
        cf = np.full(served.shape, float(load_factor))
        over = valid & (cf > served)
        if over.any():
            raise ValueError(
                f"load_factor {load_factor} is more than the served fraction in {int(over.sum())} pixels "
                f"(lowest {float(np.nanmin(served[valid])):.4f}): the plants would use more energy than BOA delivers."
            )
    elif operation == FULL_LOAD:
        cf = coverage
    elif operation == PART_LOAD:
        cf = served
    else:
        raise ValueError(f"operation must be one of {', '.join(OPERATIONS)}, got {operation!r}.")
    cf = np.where(valid, cf, 1.0)
    return cf, np.where(valid, served, 1.0) / cf
