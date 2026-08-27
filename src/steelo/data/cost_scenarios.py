"""Feedstock cost sensitivity scenarios.

Applies percentage multipliers to input costs (e.g. coking coal, coal,
electricity) and iron ore costs at the point where they enter the simulation
(Environment.initiate_input_costs and the supplier cost assignment in
bootstrap_simulation), without ever modifying master_input or the JSON
fixtures generated from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from ..domain.constants import Year


@dataclass(frozen=True)
class CostScenario:
    """A named set of feedstock cost multipliers for sensitivity analysis."""

    name: str
    input_cost_multipliers: dict[str, float] = field(default_factory=dict)
    iron_ore_cost_multiplier: float = 1.0


def load_cost_scenario(path: Path, name: str | None = None) -> CostScenario:
    """Load and validate a cost scenario from a YAML file.

    Two file shapes are supported.

    A single scenario per file::

        name: coking_coal_and_coal_up10
        input_cost_multipliers:
          coking_coal: 1.10
          coal: 1.10
        iron_ore_cost_multiplier: 1.0

    Or multiple named scenarios in one file, selected via `name`::

        scenarios:
          coking_coal_and_coal_up10:
            input_cost_multipliers:
              coking_coal: 1.10
              coal: 1.10
          iron_ore_up5:
            iron_ore_cost_multiplier: 1.05

    In both shapes, `input_cost_multipliers` and `iron_ore_cost_multiplier` are optional;
    a commodity not listed is left unchanged, and `iron_ore_cost_multiplier` defaults to
    1.0 (no change).

    Args:
        path: Path to the YAML file.
        name: Which scenario to load when the file defines multiple (under `scenarios:`).
            Ignored for single-scenario files. If omitted and the file defines exactly one
            scenario, that one is used; if it defines more than one, a name is required.
    """
    path = Path(path)
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Cost scenario file {path} must contain a YAML mapping, got {type(data).__name__}")

    scenarios = data.get("scenarios")
    if scenarios is not None:
        if not isinstance(scenarios, dict) or not scenarios:
            raise ValueError(f"'scenarios' in {path} must be a non-empty mapping of scenario name to config")
        if name is None:
            if len(scenarios) != 1:
                raise ValueError(
                    f"{path} defines multiple scenarios {sorted(scenarios)}; specify which one with `name=`"
                )
            name = next(iter(scenarios))
        elif name not in scenarios:
            raise ValueError(f"Scenario '{name}' not found in {path}; available scenarios: {sorted(scenarios)}")
        return _parse_scenario_entry(scenarios[name], default_name=name, path=path)

    return _parse_scenario_entry(data, default_name=path.stem, path=path)


def _parse_scenario_entry(entry: object, default_name: str, path: Path) -> CostScenario:
    if not isinstance(entry, dict):
        raise ValueError(f"Scenario '{default_name}' in {path} must be a mapping, got {type(entry).__name__}")

    name = entry.get("name", default_name)
    input_cost_multipliers = entry.get("input_cost_multipliers", {}) or {}
    iron_ore_cost_multiplier = entry.get("iron_ore_cost_multiplier", 1.0)

    if not isinstance(input_cost_multipliers, dict):
        raise ValueError(
            f"'input_cost_multipliers' for '{name}' in {path} must be a mapping of commodity to multiplier"
        )
    for commodity, multiplier in input_cost_multipliers.items():
        _validate_multiplier(multiplier, f"input_cost_multipliers.{commodity}", path)
    _validate_multiplier(iron_ore_cost_multiplier, "iron_ore_cost_multiplier", path)

    return CostScenario(
        name=name,
        input_cost_multipliers={k: float(v) for k, v in input_cost_multipliers.items()},
        iron_ore_cost_multiplier=float(iron_ore_cost_multiplier),
    )


def _validate_multiplier(value: object, field_name: str, path: Path) -> None:
    # bool is a subclass of int, so isinstance(True, (int, float)) is True - exclude it explicitly.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"'{field_name}' in {path} must be a positive number, got {value!r}")


def apply_input_cost_multipliers(costs: dict[str, float], multipliers: dict[str, float]) -> dict[str, float]:
    """Scale the commodities in `costs` that are named in `multipliers`; leave the rest untouched."""
    if not multipliers:
        return costs
    return {
        commodity: value * multipliers[commodity] if commodity in multipliers else value
        for commodity, value in costs.items()
    }


def select_iron_ore_production_cost(
    mine_cost_by_year: dict["Year", float],
    mine_price_by_year: dict["Year", float],
    use_iron_ore_premiums: bool,
    multiplier: float = 1.0,
) -> dict["Year", float] | None:
    """Pick the mine cost or price series (per `use_iron_ore_premiums`) and scale it by `multiplier`.

    Mirrors the selection logic used to seed `Supplier.production_cost_by_year`.
    Returns None if the relevant source series is empty (e.g. scrap suppliers have
    no mine_cost/mine_price data), so callers know to leave the existing value untouched.
    """
    source = mine_price_by_year if use_iron_ore_premiums else mine_cost_by_year
    if not source:
        return None
    return {year: cost * multiplier for year, cost in source.items()}
