from pathlib import Path

import pytest

from steelo.domain.constants import Year
from steelo.data.cost_scenarios import (
    CostScenario,
    apply_carbon_price_multiplier,
    apply_input_cost_multipliers,
    load_cost_scenario,
    select_iron_ore_production_cost,
)

REPO_SCENARIOS_FILE = Path(__file__).parents[2] / "scenarios" / "feedstock_cost_sensitivities.yaml"
REPO_CARBON_ZERO_FILE = Path(__file__).parents[2] / "scenarios" / "carbon_price_zero.yaml"


def test_carbon_price_multiplier_defaults_to_one(tmp_path):
    path = tmp_path / "iron_ore_up5.yaml"
    path.write_text("iron_ore_cost_multiplier: 1.05\n")

    assert load_cost_scenario(path).carbon_price_multiplier == 1.0


def test_carbon_price_multiplier_accepts_zero(tmp_path):
    path = tmp_path / "no_carbon.yaml"
    path.write_text("carbon_price_multiplier: 0\n")

    assert load_cost_scenario(path).carbon_price_multiplier == 0.0


def test_carbon_price_multiplier_rejects_negative(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("carbon_price_multiplier: -0.5\n")

    with pytest.raises(ValueError, match="non-negative number"):
        load_cost_scenario(path)


def test_zero_multiplier_still_rejected_for_input_costs(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("input_cost_multipliers:\n  coal: 0\n")

    with pytest.raises(ValueError, match="positive number"):
        load_cost_scenario(path)


def test_apply_carbon_price_multiplier_zeroes_all_series():
    costs = {"DEU": {Year(2026): 61.3, Year(2027): 30.0}, "CAN": {Year(2026): 58.95}}

    assert apply_carbon_price_multiplier(costs, 0.0) == {
        "DEU": {Year(2026): 0.0, Year(2027): 0.0},
        "CAN": {Year(2026): 0.0},
    }


def test_apply_carbon_price_multiplier_one_returns_input_unchanged():
    costs = {"DEU": {Year(2026): 61.3}}

    assert apply_carbon_price_multiplier(costs, 1.0) is costs


def test_repo_carbon_price_zero_file():
    scenario = load_cost_scenario(REPO_CARBON_ZERO_FILE)

    assert scenario.name == "carbon_price_zero"
    assert scenario.carbon_price_multiplier == 0.0
    assert scenario.input_cost_multipliers == {}
    assert scenario.iron_ore_cost_multiplier == 1.0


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


def test_repo_feedstock_cost_sensitivities_file_defines_coal_only_scenarios():
    expected = {
        "coking_coal_and_coal_up10": {"coking_coal": 1.10, "coal": 1.10},
        "coking_coal_and_coal_up20": {"coking_coal": 1.20, "coal": 1.20},
        "coking_coal_and_coal_up30": {"coking_coal": 1.30, "coal": 1.30},
        "coking_coal_and_coal_up50": {"coking_coal": 1.50, "coal": 1.50},
        "coking_coal_and_coal_up75": {"coking_coal": 1.75, "coal": 1.75},
        "coking_coal_and_coal_up100": {"coking_coal": 2.00, "coal": 2.00},
    }
    for name, multipliers in expected.items():
        scenario = load_cost_scenario(REPO_SCENARIOS_FILE, name=name)
        assert scenario.input_cost_multipliers == pytest.approx(multipliers)
        assert scenario.iron_ore_cost_multiplier == 1.0


def test_repo_feedstock_cost_sensitivities_file_defines_iron_ore_only_scenarios():
    expected = {
        "iron_ore_up5": 1.05,
        "iron_ore_up10": 1.10,
        "iron_ore_up15": 1.15,
        "iron_ore_up25": 1.25,
        "iron_ore_up37_5": 1.375,
        "iron_ore_up50": 1.50,
    }
    for name, multiplier in expected.items():
        scenario = load_cost_scenario(REPO_SCENARIOS_FILE, name=name)
        assert scenario.input_cost_multipliers == {}
        assert scenario.iron_ore_cost_multiplier == pytest.approx(multiplier)


def test_repo_feedstock_cost_sensitivities_file_defines_combined_scenarios():
    # (iron ore multiplier, coal/coking-coal multiplier) -- coal held at 2x the iron ore bump.
    expected = {
        "combined_iron5_coal10": (1.05, 1.10),
        "combined_iron10_coal20": (1.10, 1.20),
        "combined_iron15_coal30": (1.15, 1.30),
        "combined_iron25_coal50": (1.25, 1.50),
        "combined_iron37_5_coal75": (1.375, 1.75),
        "combined_iron50_coal100": (1.50, 2.00),
    }
    for name, (iron_multiplier, coal_multiplier) in expected.items():
        scenario = load_cost_scenario(REPO_SCENARIOS_FILE, name=name)
        assert scenario.iron_ore_cost_multiplier == pytest.approx(iron_multiplier)
        assert scenario.input_cost_multipliers == pytest.approx(
            {"coking_coal": coal_multiplier, "coal": coal_multiplier}
        )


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


def test_config_with_cost_scenario_writes_as_json_and_stays_out_of_viewer_settings():
    """simulation_config.json must hold the full scenario; the viewer's settings comparison leaves it out."""
    import json

    from steelo.adapters.repositories.in_memory_repository import InMemoryRepository
    from steelo.simulation import SimulationConfig, config_as_json_dict
    from steelo.viewer import catalogue

    config = SimulationConfig.for_testing(InMemoryRepository())
    config.cost_scenario = CostScenario(
        name="coal_up10", input_cost_multipliers={"coal": 1.1}, carbon_price_multiplier=0.0
    )

    written = json.loads(json.dumps(config_as_json_dict(config)))

    assert written["cost_scenario"] == {
        "name": "coal_up10",
        "input_cost_multipliers": {"coal": 1.1},
        "iron_ore_cost_multiplier": 1.0,
        "carbon_price_multiplier": 0.0,
    }
    assert not any(key.startswith("cost_scenario") for key in catalogue.flatten_settings(written))
