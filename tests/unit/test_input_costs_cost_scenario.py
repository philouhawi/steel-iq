import pytest

from steelo.domain import Year
from steelo.domain.models import Environment, InputCosts
from steelo.simulation import SimulationConfig
from steelo.simulation_types import get_default_technology_settings
from steelo.data.cost_scenarios import CostScenario


def _make_config(tmp_path, cost_scenario=None):
    return SimulationConfig(
        start_year=Year(2025),
        end_year=Year(2030),
        master_excel_path=tmp_path / "master.xlsx",
        output_dir=tmp_path / "output",
        technology_settings=get_default_technology_settings(),
        cost_scenario=cost_scenario,
    )


def _make_tech_switches_csv(tmp_path):
    path = tmp_path / "tech_switches_allowed.csv"
    path.write_text("Origin,BF,BOF,DRI,EAF\nBF,NO,NO,NO,NO\n")
    return path


def _make_env(tmp_path, cost_scenario=None):
    return Environment(
        config=_make_config(tmp_path, cost_scenario), tech_switches_csv=_make_tech_switches_csv(tmp_path)
    )


def test_initiate_input_costs_without_scenario_leaves_costs_unchanged(tmp_path):
    env = _make_env(tmp_path)
    input_costs = [InputCosts(year=Year(2025), iso3="USA", costs={"coking_coal": 100.0, "coal": 50.0})]

    env.initiate_input_costs(input_costs)

    assert env.input_costs["USA"][Year(2025)] == {"coking_coal": 100.0, "coal": 50.0}


def test_initiate_input_costs_applies_scenario_multipliers(tmp_path):
    scenario = CostScenario(
        name="coking_coal_and_coal_up10",
        input_cost_multipliers={"coking_coal": 1.10, "coal": 1.10},
    )
    env = _make_env(tmp_path, cost_scenario=scenario)
    input_costs = [
        InputCosts(year=Year(2025), iso3="USA", costs={"coking_coal": 100.0, "coal": 50.0, "electricity": 0.08}),
        InputCosts(year=Year(2025), iso3="DEU", costs={"coking_coal": 120.0, "coal": 60.0, "electricity": 0.10}),
    ]

    env.initiate_input_costs(input_costs)

    assert env.input_costs["USA"][Year(2025)] == pytest.approx(
        {"coking_coal": 110.0, "coal": 55.0, "electricity": 0.08}
    )
    assert env.input_costs["DEU"][Year(2025)] == pytest.approx(
        {"coking_coal": 132.0, "coal": 66.0, "electricity": 0.10}
    )


def test_initiate_input_costs_rejects_unknown_commodity_in_scenario(tmp_path):
    scenario = CostScenario(name="typo", input_cost_multipliers={"cokign_coal": 1.10})
    env = _make_env(tmp_path, cost_scenario=scenario)
    input_costs = [InputCosts(year=Year(2025), iso3="USA", costs={"coking_coal": 100.0})]

    with pytest.raises(ValueError, match="unknown commodities"):
        env.initiate_input_costs(input_costs)
