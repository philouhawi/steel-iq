from pathlib import Path

import pytest

from steelo.domain.constants import Year
from steelo.data.cost_scenarios import (
    CostScenario,
    apply_input_cost_multipliers,
    load_cost_scenario,
    select_iron_ore_production_cost,
)

REPO_SCENARIOS_FILE = Path(__file__).parents[2] / "scenarios" / "feedstock_cost_sensitivities.yaml"


def test_load_cost_scenario_parses_valid_file(tmp_path):
    path = tmp_path / "coking_coal_and_coal_up10.yaml"
    path.write_text(
        "name: coking_coal_and_coal_up10\n"
        "input_cost_multipliers:\n"
        "  coking_coal: 1.10\n"
        "  coal: 1.10\n"
        "iron_ore_cost_multiplier: 1.0\n"
    )

    scenario = load_cost_scenario(path)

    assert scenario == CostScenario(
        name="coking_coal_and_coal_up10",
        input_cost_multipliers={"coking_coal": 1.10, "coal": 1.10},
        iron_ore_cost_multiplier=1.0,
    )


def test_load_cost_scenario_defaults_name_to_filename(tmp_path):
    path = tmp_path / "iron_ore_up5.yaml"
    path.write_text("iron_ore_cost_multiplier: 1.05\n")

    scenario = load_cost_scenario(path)

    assert scenario.name == "iron_ore_up5"
    assert scenario.input_cost_multipliers == {}
    assert scenario.iron_ore_cost_multiplier == 1.05


def test_load_cost_scenario_rejects_non_positive_multiplier(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("input_cost_multipliers:\n  coal: -0.1\n")

    with pytest.raises(ValueError, match="positive number"):
        load_cost_scenario(path)


def test_load_cost_scenario_rejects_non_mapping_document(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("- just\n- a\n- list\n")

    with pytest.raises(ValueError, match="YAML mapping"):
        load_cost_scenario(path)


def test_load_cost_scenario_loads_named_scenario_from_multi_scenario_file(tmp_path):
    path = tmp_path / "feedstock_cost_sensitivities.yaml"
    path.write_text(
        "scenarios:\n"
        "  coking_coal_and_coal_up10:\n"
        "    input_cost_multipliers:\n"
        "      coking_coal: 1.10\n"
        "      coal: 1.10\n"
        "  iron_ore_up5:\n"
        "    iron_ore_cost_multiplier: 1.05\n"
    )

    coal_scenario = load_cost_scenario(path, name="coking_coal_and_coal_up10")
    iron_scenario = load_cost_scenario(path, name="iron_ore_up5")

    assert coal_scenario == CostScenario(
        name="coking_coal_and_coal_up10",
        input_cost_multipliers={"coking_coal": 1.10, "coal": 1.10},
    )
    assert iron_scenario == CostScenario(name="iron_ore_up5", iron_ore_cost_multiplier=1.05)


def test_load_cost_scenario_requires_name_when_multiple_scenarios_present(tmp_path):
    path = tmp_path / "multi.yaml"
    path.write_text("scenarios:\n  a:\n    iron_ore_cost_multiplier: 1.05\n  b:\n    iron_ore_cost_multiplier: 1.10\n")

    with pytest.raises(ValueError, match="specify which one"):
        load_cost_scenario(path)


def test_load_cost_scenario_infers_name_when_only_one_scenario_present(tmp_path):
    path = tmp_path / "single.yaml"
    path.write_text("scenarios:\n  only_one:\n    iron_ore_cost_multiplier: 1.05\n")

    scenario = load_cost_scenario(path)

    assert scenario.name == "only_one"


def test_load_cost_scenario_rejects_unknown_name(tmp_path):
    path = tmp_path / "multi.yaml"
    path.write_text("scenarios:\n  a:\n    iron_ore_cost_multiplier: 1.05\n")

    with pytest.raises(ValueError, match="not found"):
        load_cost_scenario(path, name="does_not_exist")


def test_repo_feedstock_cost_sensitivities_file_defines_all_six_scenarios():
    expected = {
        "coking_coal_and_coal_up10": {"coking_coal": 1.10, "coal": 1.10},
        "coking_coal_and_coal_up20": {"coking_coal": 1.20, "coal": 1.20},
        "coking_coal_and_coal_up30": {"coking_coal": 1.30, "coal": 1.30},
    }
    for name, multipliers in expected.items():
        scenario = load_cost_scenario(REPO_SCENARIOS_FILE, name=name)
        assert scenario.input_cost_multipliers == pytest.approx(multipliers)
        assert scenario.iron_ore_cost_multiplier == 1.0

    for name, multiplier in [("iron_ore_up5", 1.05), ("iron_ore_up10", 1.10), ("iron_ore_up15", 1.15)]:
        scenario = load_cost_scenario(REPO_SCENARIOS_FILE, name=name)
        assert scenario.input_cost_multipliers == {}
        assert scenario.iron_ore_cost_multiplier == pytest.approx(multiplier)


def test_apply_input_cost_multipliers_scales_only_named_commodities():
    costs = {"coking_coal": 100.0, "coal": 50.0, "electricity": 0.08}

    scaled = apply_input_cost_multipliers(costs, {"coking_coal": 1.10, "coal": 1.10})

    assert scaled == pytest.approx({"coking_coal": 110.0, "coal": 55.0, "electricity": 0.08})


def test_apply_input_cost_multipliers_no_multipliers_returns_costs_unchanged():
    costs = {"coking_coal": 100.0}

    assert apply_input_cost_multipliers(costs, {}) is costs


def test_select_iron_ore_production_cost_uses_price_when_premiums_enabled():
    mine_cost = {Year(2025): 50.0}
    mine_price = {Year(2025): 80.0}

    result = select_iron_ore_production_cost(mine_cost, mine_price, use_iron_ore_premiums=True, multiplier=1.05)

    assert result == pytest.approx({Year(2025): 84.0})


def test_select_iron_ore_production_cost_uses_cost_when_premiums_disabled():
    mine_cost = {Year(2025): 50.0}
    mine_price = {Year(2025): 80.0}

    result = select_iron_ore_production_cost(mine_cost, mine_price, use_iron_ore_premiums=False, multiplier=1.10)

    assert result == pytest.approx({Year(2025): 55.0})


def test_select_iron_ore_production_cost_returns_none_for_empty_source():
    result = select_iron_ore_production_cost({}, {}, use_iron_ore_premiums=True, multiplier=1.10)

    assert result is None
