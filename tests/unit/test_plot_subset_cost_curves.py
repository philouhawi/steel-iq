import importlib.util
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from steelo.domain.models import PlotPaths
from steelo.utilities.steeliq_plotter import PlotConfig, SteelPlotter

_MODULE_PATH = Path(__file__).resolve().parents[2] / "examples" / "plot_subset_cost_curves.py"
_spec = importlib.util.spec_from_file_location("plot_subset_cost_curves", _MODULE_PATH)
assert _spec is not None and _spec.loader is not None
plot_subset_cost_curves = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plot_subset_cost_curves)

is_fossil_unabated = plot_subset_cost_curves.is_fossil_unabated
compute_scrap_share = plot_subset_cost_curves.compute_scrap_share
classify_scrap_dominant = plot_subset_cost_curves.classify_scrap_dominant
build_fossil_subset = plot_subset_cost_curves.build_fossil_subset
build_scrap_dominant_subset = plot_subset_cost_curves.build_scrap_dominant_subset
build_furnace_group_enrichment = plot_subset_cost_curves.build_furnace_group_enrichment
compute_source_co2_per_tonne = plot_subset_cost_curves.compute_source_co2_per_tonne
compute_feedstock_co2_per_tonne = plot_subset_cost_curves.compute_feedstock_co2_per_tonne
compute_upstream_fixed_costs_per_tonne = plot_subset_cost_curves.compute_upstream_fixed_costs_per_tonne
apply_upstream_fixed_costs = plot_subset_cost_curves.apply_upstream_fixed_costs
slugify = plot_subset_cost_curves.slugify
plot_per_geography = plot_subset_cost_curves.plot_per_geography
main = plot_subset_cost_curves.main


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"technology": "BF"}, True),
        ({"technology": "BOF"}, True),
        ({"technology": "EAF"}, True),
        ({"technology": "SR"}, True),
        ({"technology": "DRI", "chosen_reductant": "natural_gas"}, True),
        ({"technology": "DRI", "chosen_reductant": "coal"}, True),  # confirmed real value, not just theoretical
        ({"technology": "DRI", "chosen_reductant": "hydrogen"}, False),
        ({"technology": "DRI"}, False),  # no reductant info -> not confirmed fossil
        ({"technology": "BF+CCS"}, False),
        ({"technology": "BF+CCU"}, False),
        ({"technology": "BF_CHARCOAL"}, False),
        ({"technology": "DRI+ESF"}, False),
        ({"technology": "MOE"}, False),
        ({"technology": "E-WIN"}, False),
    ],
)
def test_is_fossil_unabated(row, expected):
    assert is_fossil_unabated(pd.Series(row)) == expected


def test_compute_scrap_share_computes_mass_ratio():
    df = pd.DataFrame(
        [
            {"furnace_group_id": "FG1", "year": 2050, "technology": "EAF", "feedstock": "scrap", "demand": 700.0},
            {"furnace_group_id": "FG1", "year": 2050, "technology": "EAF", "feedstock": "pig_iron", "demand": 300.0},
        ]
    )

    share = compute_scrap_share(df, 2050)

    assert share["FG1"] == pytest.approx(0.7)


def test_compute_scrap_share_zero_total_demand_defaults_to_zero_not_nan():
    df = pd.DataFrame(
        [
            {"furnace_group_id": "FG1", "year": 2050, "technology": "EAF", "feedstock": "scrap", "demand": 0.0},
            {"furnace_group_id": "FG1", "year": 2050, "technology": "EAF", "feedstock": "pig_iron", "demand": 0.0},
        ]
    )

    share = compute_scrap_share(df, 2050)

    assert not pd.isna(share["FG1"])
    assert share["FG1"] == 0.0


@pytest.mark.parametrize("missing_column", ["feedstock", "demand"])
def test_compute_scrap_share_returns_empty_series_when_columns_missing(missing_column):
    df = pd.DataFrame(
        [{"furnace_group_id": "FG1", "year": 2050, "technology": "EAF", "feedstock": "scrap", "demand": 700.0}]
    )
    df = df.drop(columns=[missing_column])

    share = compute_scrap_share(df, 2050)

    assert share.empty
    assert share.dtype == float


@pytest.mark.parametrize(
    ("scrap_demand", "other_demand", "expected"),
    [
        (501.0, 499.0, True),
        (500.0, 500.0, True),  # exactly at threshold -> counts as scrap-dominant (>=)
        (499.0, 501.0, False),
    ],
)
def test_classify_scrap_dominant_threshold_boundary(scrap_demand, other_demand, expected):
    df = pd.DataFrame(
        [
            {
                "furnace_group_id": "FG1",
                "year": 2050,
                "technology": "EAF",
                "feedstock": "scrap",
                "demand": scrap_demand,
            },
            {
                "furnace_group_id": "FG1",
                "year": 2050,
                "technology": "EAF",
                "feedstock": "pig_iron",
                "demand": other_demand,
            },
        ]
    )

    result = classify_scrap_dominant(df, 2050)

    assert bool(result["FG1"]) is expected


def test_classify_scrap_dominant_generalizes_to_non_eaf_technology():
    """Scope is technology-agnostic: a BOF furnace group crossing the threshold
    must be classified scrap-dominant too, not just EAF."""
    df = pd.DataFrame(
        [
            {"furnace_group_id": "FG_BOF", "year": 2050, "technology": "BOF", "feedstock": "scrap", "demand": 900.0},
            {
                "furnace_group_id": "FG_BOF",
                "year": 2050,
                "technology": "BOF",
                "feedstock": "hot_metal",
                "demand": 100.0,
            },
        ]
    )

    result = classify_scrap_dominant(df, 2050)
    assert bool(result["FG_BOF"]) is True

    assert set(build_scrap_dominant_subset(df, 2050)["furnace_group_id"]) == {"FG_BOF"}
    assert "FG_BOF" not in set(build_fossil_subset(df, 2050)["furnace_group_id"])


def test_classify_scrap_dominant_furnace_group_without_metallic_charge_feedstock():
    """A furnace group whose only feedstock is outside METALLIC_CHARGE_FEEDSTOCKS
    (e.g. iron ore) is absent from classify_scrap_dominant's index, and must not
    crash or get silently dropped from build_fossil_subset."""
    df = pd.DataFrame(
        [
            {"furnace_group_id": "FG_BF", "year": 2050, "technology": "BF", "feedstock": "io_high", "demand": 100.0},
        ]
    )

    result = classify_scrap_dominant(df, 2050)
    assert "FG_BF" not in result.index

    fossil = build_fossil_subset(df, 2050)
    assert set(fossil["furnace_group_id"]) == {"FG_BF"}


def test_build_fossil_subset_excludes_ccs_and_hydrogen_dri():
    df = pd.DataFrame(
        [
            {"furnace_group_id": "FG1", "year": 2050, "technology": "BF"},
            {"furnace_group_id": "FG2", "year": 2050, "technology": "BF+CCS"},
            {"furnace_group_id": "FG3", "year": 2050, "technology": "DRI", "chosen_reductant": "hydrogen"},
            {"furnace_group_id": "FG4", "year": 2049, "technology": "BF"},  # wrong year, excluded
        ]
    )

    subset = build_fossil_subset(df, 2050)

    assert set(subset["furnace_group_id"]) == {"FG1"}


def test_build_fossil_subset_excludes_scrap_dominant_but_keeps_partial_blends():
    """Regression test for the original bug: a furnace group blended 90%
    scrap/10% dri_mid used to stay in fossil_unabated (exact-match logic only
    excluded 100%-scrap furnace groups). It must now be excluded — scrap-share
    >=50% counts as scrap-dominant. A minor blend (~18% scrap, mirroring real
    furnace_group_id P100000120006_0) must still stay fossil, proving the
    threshold doesn't over-trigger on small blends."""
    df = pd.DataFrame(
        [
            # FG1: pure scrap -> scrap-dominant, excluded from fossil.
            {"furnace_group_id": "FG1", "year": 2050, "technology": "EAF", "feedstock": "scrap", "demand": 100.0},
            # FG2: 90% scrap / 10% dri_mid -> scrap-dominant (the bug this fixes).
            {"furnace_group_id": "FG2", "year": 2050, "technology": "EAF", "feedstock": "scrap", "demand": 900.0},
            {"furnace_group_id": "FG2", "year": 2050, "technology": "EAF", "feedstock": "dri_mid", "demand": 100.0},
            # FG3: pure hot_metal (0% scrap) -> stays fossil.
            {"furnace_group_id": "FG3", "year": 2050, "technology": "EAF", "feedstock": "hot_metal", "demand": 100.0},
            # FG4: ~18% scrap blend -> stays fossil, threshold doesn't over-trigger.
            {"furnace_group_id": "FG4", "year": 2050, "technology": "EAF", "feedstock": "pig_iron", "demand": 821.0},
            {"furnace_group_id": "FG4", "year": 2050, "technology": "EAF", "feedstock": "scrap", "demand": 179.0},
        ]
    )

    subset = build_fossil_subset(df, 2050)

    assert set(subset["furnace_group_id"]) == {"FG3", "FG4"}


def test_build_scrap_dominant_subset_keeps_only_scrap_dominant_rows():
    df = pd.DataFrame(
        [
            {"furnace_group_id": "FG1", "year": 2050, "technology": "EAF", "feedstock": "scrap", "demand": 100.0},
            {"furnace_group_id": "FG2", "year": 2050, "technology": "EAF", "feedstock": "hot_metal", "demand": 100.0},
        ]
    )

    subset = build_scrap_dominant_subset(df, 2050)

    assert set(subset["furnace_group_id"]) == {"FG1"}


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("United States", "united_states"),
        ("Germany", "germany"),
        ("Côte d'Ivoire", "c_te_d_ivoire"),
        ("Asia & Oceania", "asia_oceania"),
    ],
)
def test_slugify(name, expected):
    assert slugify(name) == expected


def test_plot_per_geography_writes_one_file_per_country_present():
    """One standalone supply-curve chart per unique country in the subset — not a
    single chart with all countries together."""
    df = pd.DataFrame(
        [
            {
                "furnace_group_id": "FG1",
                "year": 2050,
                "product": "steel",
                "technology": "BF",
                "country": "Germany",
                "unit_production_cost": 220.0,
                "capacity": 100.0,
            },
            {
                "furnace_group_id": "FG2",
                "year": 2050,
                "product": "steel",
                "technology": "EAF",
                "country": "United States",
                "unit_production_cost": 250.0,
                "capacity": 80.0,
            },
        ]
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        plot_paths = PlotPaths(plots_dir=Path(tmpdir))
        plotter = SteelPlotter(config=PlotConfig(), plot_paths=plot_paths)

        written = plot_per_geography(plotter, df, "steel", 2050, "country", "fossil_unabated")

        assert len(written) == 2
        names = {p.name for p in written}
        assert any("germany" in n for n in names)
        assert any("united_states" in n for n in names)
        assert all(p.exists() for p in written)


def test_plot_per_geography_returns_empty_list_when_geo_column_missing():
    df = pd.DataFrame(
        [
            {
                "furnace_group_id": "FG1",
                "year": 2050,
                "product": "steel",
                "technology": "BF",
                "unit_production_cost": 220.0,
                "capacity": 100.0,
            },
        ]
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        plot_paths = PlotPaths(plots_dir=Path(tmpdir))
        plotter = SteelPlotter(config=PlotConfig(), plot_paths=plot_paths)

        written = plot_per_geography(plotter, df, "steel", 2050, "region", "fossil_unabated")

        assert written == []


def _row(**kwargs):
    base = {"year": 2050, "product": "steel"}
    base.update(kwargs)
    return base


def _tm_row(**kwargs):
    base = {
        "commodity": "pig_iron",
        "source_type": "Plant-FurnaceGroup",
        "source_id": "SRC1",
        "source_location": "DEU",
        "capacity_at_source": 1000.0,
        "source_tech": "BF",
        "destination_type": "Plant-FurnaceGroup",
        "destination_id": "DST1",
        "destination_location": "DEU",
        "allocated_volume": 100.0,
        "allocation_cost": 0.0,
        "demand_at_destination": 100.0,
        "supply_at_source": 100.0,
    }
    base.update(kwargs)
    return base


def _source_row(furnace_group_id: str, direct: float, indirect: float, production: float):
    return _row(
        furnace_group_id=furnace_group_id,
        technology="BF",
        feedstock="io_high",
        demand=100.0,
        production=production,
        **{
            "emissions_rs-inspired_direct_ghg": direct,
            "emissions_rs-inspired_indirect_ghg": indirect,
        },
    )


def test_build_furnace_group_enrichment_identifiers_pass_through():
    df = pd.DataFrame(
        [
            _row(
                furnace_group_id="FG1",
                technology="BOF",
                feedstock="scrap",
                demand=600.0,
                iso3="DEU",
                plant_id="P1",
                plant_group_id="PG1",
            ),
            _row(
                furnace_group_id="FG1",
                technology="BOF",
                feedstock="hot_metal",
                demand=400.0,
                iso3="DEU",
                plant_id="P1",
                plant_group_id="PG1",
            ),
        ]
    )

    result = build_furnace_group_enrichment(df, 2050)

    assert result.loc["FG1", "iso3"] == "DEU"
    assert result.loc["FG1", "plant_id"] == "P1"
    assert result.loc["FG1", "plant_group_id"] == "PG1"


def test_build_furnace_group_enrichment_steel_shares_sum_to_one():
    df = pd.DataFrame(
        [
            _row(furnace_group_id="FG1", technology="BOF", feedstock="scrap", demand=600.0),
            _row(furnace_group_id="FG1", technology="BOF", feedstock="hot_metal", demand=400.0),
        ]
    )

    result = build_furnace_group_enrichment(df, 2050)

    assert result.loc["FG1", "share_scrap"] == pytest.approx(0.6)
    assert result.loc["FG1", "share_hot_metal"] == pytest.approx(0.4)
    share_cols = [c for c in result.columns if c.startswith("share_")]
    assert result.loc["FG1", share_cols].sum() == pytest.approx(1.0)


def test_build_furnace_group_enrichment_iron_shares_sum_to_one():
    df = pd.DataFrame(
        [
            _row(furnace_group_id="FG2", product="iron", technology="BF", feedstock="io_high", demand=700.0),
            _row(furnace_group_id="FG2", product="iron", technology="BF", feedstock="io_mid", demand=300.0),
        ]
    )

    result = build_furnace_group_enrichment(df, 2050)

    assert result.loc["FG2", "share_io_high"] == pytest.approx(0.7)
    assert result.loc["FG2", "share_io_mid"] == pytest.approx(0.3)


def test_build_furnace_group_enrichment_non_applicable_technology_gets_nan_shares():
    """SR is neither a steel- nor iron-share technology in this script's grouping
    (only BOF/EAF get metallic-charge shares, only BF/DRI get iron-ore shares) —
    its share_* columns must be NaN, not silently 0.0 (which would wrongly imply a
    share was actually computed)."""
    df = pd.DataFrame(
        [
            _row(furnace_group_id="FG1", technology="BOF", feedstock="scrap", demand=600.0),
            _row(furnace_group_id="FG1", technology="BOF", feedstock="hot_metal", demand=400.0),
            _row(furnace_group_id="FG3", technology="SR", feedstock="io_high", demand=100.0),
        ]
    )

    result = build_furnace_group_enrichment(df, 2050)

    assert pd.isna(result.loc["FG3", "share_scrap"])
    assert pd.isna(result.loc["FG3", "share_hot_metal"])


def test_build_furnace_group_enrichment_fine_grained_vopex_sums_to_vopex_plus_secout():
    """Verified against real 2025 data: sum(VOPEX_*) == VOPEX + SECOUT, not VOPEX
    alone — matches calculate_cost_breakdown_by_feedstock's own documented
    invariant (calculate_costs.py:234-236): by-product credits/revenue are baked
    into the per-material breakdown alongside material cost. This fixture has a
    nonzero unit_secondary_output_costs specifically to catch a regression to the
    (incorrect) "sums to VOPEX alone" assumption."""
    df = pd.DataFrame(
        [
            _row(
                furnace_group_id="FG1",
                technology="EAF",
                feedstock="scrap",
                demand=100.0,
                **{
                    "unit_vopex": 80.0,
                    "unit_secondary_output_costs": 5.0,
                    "cost_breakdown - coal": 50.0,
                    "cost_breakdown - electricity": 35.0,
                    "cost_breakdown - demand_share_pct": 100.0,
                },
            ),
        ]
    )

    result = build_furnace_group_enrichment(df, 2050)

    assert result.loc["FG1", "VOPEX"] == pytest.approx(80.0)
    assert result.loc["FG1", "SECOUT"] == pytest.approx(5.0)
    assert result.loc["FG1", "VOPEX_coal"] == pytest.approx(50.0)
    assert result.loc["FG1", "VOPEX_electricity"] == pytest.approx(35.0)
    vopex_cols = [c for c in result.columns if c.startswith("VOPEX_")]
    assert result.loc["FG1", vopex_cols].sum() == pytest.approx(85.0)  # VOPEX + SECOUT, not VOPEX alone
    assert "VOPEX_demand_share_pct" not in result.columns


def test_build_furnace_group_enrichment_emissions_per_tonne():
    df = pd.DataFrame(
        [
            _row(
                furnace_group_id="FG1",
                technology="BF",
                feedstock="io_high",
                demand=100.0,
                production=1000.0,
                **{
                    "emissions_rs-inspired_direct_ghg": 750.0,
                    "emissions_rs-inspired_indirect_ghg": 40.0,
                },
            ),
        ]
    )

    result = build_furnace_group_enrichment(df, 2050)

    assert result.loc["FG1", "CO2_direct_per_t"] == pytest.approx(0.75)
    assert result.loc["FG1", "CO2_indirect_per_t"] == pytest.approx(0.04)


def test_build_furnace_group_enrichment_emissions_per_tonne_zero_production_is_nan_not_inf():
    df = pd.DataFrame(
        [
            _row(
                furnace_group_id="FG1",
                technology="BF",
                feedstock="io_high",
                demand=100.0,
                production=0.0,  # idle furnace group
                **{"emissions_rs-inspired_direct_ghg": 750.0},
            ),
        ]
    )

    result = build_furnace_group_enrichment(df, 2050)

    assert pd.isna(result.loc["FG1", "CO2_direct_per_t"])


def test_build_furnace_group_enrichment_emissions_per_tonne_missing_columns_skipped():
    """No 'production' column at all -> the CO2_*_per_t columns are simply
    omitted, matching how TOP_LEVEL_COST_COLUMNS already degrades gracefully
    when a source column is absent, rather than crashing."""
    df = pd.DataFrame(
        [
            _row(furnace_group_id="FG1", technology="BF", feedstock="io_high", demand=100.0),
        ]
    )

    result = build_furnace_group_enrichment(df, 2050)

    assert not any(c.startswith("CO2_") for c in result.columns)


def test_compute_source_co2_per_tonne_basic():
    df = pd.DataFrame([_source_row("FG1", direct=750.0, indirect=40.0, production=1000.0)])

    result = compute_source_co2_per_tonne(df, 2050)

    assert result["FG1"] == pytest.approx(0.79)


def test_compute_source_co2_per_tonne_zero_production_is_nan():
    df = pd.DataFrame([_source_row("FG1", direct=750.0, indirect=40.0, production=0.0)])

    result = compute_source_co2_per_tonne(df, 2050)

    assert pd.isna(result["FG1"])


def test_compute_source_co2_per_tonne_missing_columns_returns_empty():
    df = pd.DataFrame([_row(furnace_group_id="FG1", technology="BF", feedstock="io_high", demand=100.0)])

    result = compute_source_co2_per_tonne(df, 2050)

    assert result.empty


def test_compute_feedstock_co2_per_tonne_worked_example():
    """Synthetic worked example (clean round numbers, not tied to any specific
    simulation run): a BOF (DST1) sources pig_iron from a BF (SRC_A, own
    footprint 0.79 tCO2/t) and dri_mid from a DRI plant (SRC_B, 1.2 tCO2/t)."""
    full_df = pd.DataFrame(
        [
            _source_row("SRC_A", direct=750.0, indirect=40.0, production=1000.0),  # 0.79 t/t
            _source_row("SRC_B", direct=600.0, indirect=0.0, production=500.0),  # 1.2 t/t
            _row(
                furnace_group_id="DST1",
                technology="BOF",
                feedstock="scrap",
                demand=100.0,
                production=1000.0,
                **{"emissions_rs-inspired_direct_ghg": 100.0, "emissions_rs-inspired_indirect_ghg": 50.0},
            ),
        ]
    )
    tm_df = pd.DataFrame(
        [
            _tm_row(commodity="pig_iron", source_id="SRC_A", destination_id="DST1", allocated_volume=300.0),
            _tm_row(commodity="dri_mid", source_id="SRC_B", destination_id="DST1", allocated_volume=200.0),
        ]
    )

    result = compute_feedstock_co2_per_tonne(full_df, tm_df, 2050)

    # (300 * 0.79 + 200 * 1.2) / 1000 own production = (237 + 240) / 1000
    assert result["DST1"] == pytest.approx(0.477)

    enriched = build_furnace_group_enrichment(full_df, 2050, feedstock_co2_per_t=result)
    assert enriched.loc["DST1", "CO2_total_per_t"] == pytest.approx(0.1 + 0.05 + 0.477)


def test_compute_feedstock_co2_per_tonne_pure_scrap_destination_is_zero_not_nan():
    full_df = pd.DataFrame(
        [
            _row(furnace_group_id="DST_SCRAP", technology="EAF", feedstock="scrap", demand=100.0, production=500.0),
        ]
    )
    tm_df = pd.DataFrame(
        columns=["commodity", "source_type", "source_id", "destination_type", "destination_id", "allocated_volume"]
    )

    result = compute_feedstock_co2_per_tonne(full_df, tm_df, 2050)

    assert result["DST_SCRAP"] == 0.0


def test_compute_feedstock_co2_per_tonne_all_suppliers_missing_is_nan():
    full_df = pd.DataFrame(
        [
            _row(
                furnace_group_id="DST_ALL_MISSING", technology="BOF", feedstock="scrap", demand=100.0, production=800.0
            ),
        ]
    )
    tm_df = pd.DataFrame(
        [
            _tm_row(
                commodity="pig_iron", source_id="SRC_MISSING", destination_id="DST_ALL_MISSING", allocated_volume=400.0
            ),
        ]
    )

    result = compute_feedstock_co2_per_tonne(full_df, tm_df, 2050)

    assert pd.isna(result["DST_ALL_MISSING"])


def test_compute_feedstock_co2_per_tonne_partial_missing_supplier_sums_valid_only():
    full_df = pd.DataFrame(
        [
            _source_row("SRC_A", direct=750.0, indirect=40.0, production=1000.0),  # 0.79 t/t
            _row(furnace_group_id="DST_PARTIAL", technology="BOF", feedstock="scrap", demand=100.0, production=900.0),
        ]
    )
    tm_df = pd.DataFrame(
        [
            _tm_row(commodity="pig_iron", source_id="SRC_A", destination_id="DST_PARTIAL", allocated_volume=100.0),
            _tm_row(commodity="hbi_mid", source_id="SRC_MISSING", destination_id="DST_PARTIAL", allocated_volume=50.0),
        ]
    )

    result = compute_feedstock_co2_per_tonne(full_df, tm_df, 2050)

    # SRC_MISSING contributes NaN and is excluded by skipna summation; only
    # SRC_A's 100 * 0.79 = 79 counts.
    assert result["DST_PARTIAL"] == pytest.approx(79.0 / 900.0)


def test_build_furnace_group_enrichment_without_feedstock_co2_omits_columns():
    df = pd.DataFrame(
        [
            _row(
                furnace_group_id="FG1",
                technology="BOF",
                feedstock="scrap",
                demand=100.0,
                production=1000.0,
                **{"emissions_rs-inspired_direct_ghg": 100.0, "emissions_rs-inspired_indirect_ghg": 50.0},
            ),
        ]
    )

    result = build_furnace_group_enrichment(df, 2050)

    assert "CO2_feedstock_per_t" not in result.columns
    assert "CO2_total_per_t" not in result.columns


def test_build_furnace_group_enrichment_feedstock_co2_nan_propagates_to_total():
    df = pd.DataFrame(
        [
            _row(
                furnace_group_id="FG1",
                technology="BOF",
                feedstock="scrap",
                demand=100.0,
                production=1000.0,
                **{"emissions_rs-inspired_direct_ghg": 100.0, "emissions_rs-inspired_indirect_ghg": 50.0},
            ),
        ]
    )
    feedstock_co2 = pd.Series({"FG1": float("nan")})

    result = build_furnace_group_enrichment(df, 2050, feedstock_co2_per_t=feedstock_co2)

    assert pd.isna(result.loc["FG1", "CO2_feedstock_per_t"])
    assert pd.isna(result.loc["FG1", "CO2_total_per_t"])


def test_build_furnace_group_enrichment_feedstock_co2_without_production_column():
    """No 'production' column -> CO2_direct_per_t/CO2_indirect_per_t are
    themselves omitted (see emissions_per_tonne_missing_columns_skipped above),
    so CO2_total_per_t must be guarded off too -- CO2_feedstock_per_t alone
    stays present since it doesn't depend on this FG's own production column."""
    df = pd.DataFrame([_row(furnace_group_id="FG1", technology="BOF", feedstock="scrap", demand=100.0)])
    feedstock_co2 = pd.Series({"FG1": 0.477})

    result = build_furnace_group_enrichment(df, 2050, feedstock_co2_per_t=feedstock_co2)

    assert result.loc["FG1", "CO2_feedstock_per_t"] == pytest.approx(0.477)
    assert "CO2_total_per_t" not in result.columns


def _write_post_processed_csv(path: Path) -> None:
    pd.DataFrame(
        [
            {
                "furnace_group_id": "FG1",
                "year": 2050,
                "product": "steel",
                "technology": "BF",
                "iso3": "DEU",
                "country": "Germany",
                "region": "Europe",
                "unit_production_cost": 220.0,
                "capacity": 100.0,
            },
        ]
    ).to_csv(path, index=False)


def test_main_adds_remind_atlas_region_folders_when_mapping_csv_given(tmp_path: Path):
    """geo_columns wiring: supplying a mapping CSV must produce REMIND_region and
    ATLAS_region output folders alongside the existing country/region ones."""
    output_csv = tmp_path / "post_processed.csv"
    _write_post_processed_csv(output_csv)

    mapping_csv = tmp_path / "mapping.csv"
    pd.DataFrame([{"iso3": "DEU", "RegionCode": "EUR", "ATLAS_CODE": "EUR"}]).to_csv(mapping_csv, index=False)

    output_dir = tmp_path / "out"
    main(str(output_csv), str(output_dir), str(mapping_csv))

    fossil_dir = output_dir / "cost_curves" / "fossil_unabated"
    assert (fossil_dir / "country").is_dir()
    assert (fossil_dir / "region").is_dir()
    assert (fossil_dir / "REMIND_region").is_dir()
    assert (fossil_dir / "ATLAS_region").is_dir()
    assert any((fossil_dir / "REMIND_region").glob("*eur*"))


def test_main_skips_region_mapping_when_path_missing(tmp_path: Path):
    """No mapping CSV resolvable -> falls back to country/region only, matching
    today's behavior, rather than erroring."""
    output_csv = tmp_path / "post_processed.csv"
    _write_post_processed_csv(output_csv)

    output_dir = tmp_path / "out"
    main(str(output_csv), str(output_dir), str(tmp_path / "does_not_exist.csv"))

    fossil_dir = output_dir / "cost_curves" / "fossil_unabated"
    assert (fossil_dir / "country").is_dir()
    assert not (fossil_dir / "REMIND_region").exists()


def test_main_defaults_output_dir_to_csv_parent(tmp_path: Path):
    """No output_dir argument -> cost_curves/ lands next to the CSV itself (e.g.
    inside that simulation run's own sim_<timestamp>/ folder), not some other
    fixed default location."""
    run_dir = tmp_path / "sim_20260101_000000"
    run_dir.mkdir()
    output_csv = run_dir / "post_processed_2026-01-01_00-00.csv"
    _write_post_processed_csv(output_csv)

    main(str(output_csv), None, str(tmp_path / "does_not_exist.csv"))

    fossil_dir = run_dir / "cost_curves" / "fossil_unabated"
    assert (fossil_dir / "country").is_dir()


def _write_trade_post_processed_csv(path: Path, year: int) -> None:
    pd.DataFrame(
        [
            {
                "furnace_group_id": "SRC1",
                "year": year,
                "product": "iron",
                "technology": "BF",
                "iso3": "DEU",
                "country": "Germany",
                "region": "Europe",
                "unit_production_cost": 150.0,
                "capacity": 1000.0,
                "production": 1000.0,
                "emissions_rs-inspired_direct_ghg": 750.0,
                "emissions_rs-inspired_indirect_ghg": 40.0,
            },
            {
                "furnace_group_id": "DST1",
                "year": year,
                "product": "steel",
                "technology": "BOF",
                "iso3": "DEU",
                "country": "Germany",
                "region": "Europe",
                "unit_production_cost": 220.0,
                "capacity": 100.0,
                "production": 1000.0,
                "emissions_rs-inspired_direct_ghg": 100.0,
                "emissions_rs-inspired_indirect_ghg": 50.0,
            },
        ]
    ).to_csv(path, index=False)


def test_main_computes_feedstock_co2_when_tm_allocations_present(tmp_path: Path):
    """sibling TM/steel_trade_allocations_<year>.csv present -> main() computes
    CO2_feedstock_per_t/CO2_total_per_t once against the full unfiltered frame
    and writes them into the exported enriched CSV."""
    run_dir = tmp_path / "sim_20260101_000002"
    run_dir.mkdir()
    year = 2050
    output_csv = run_dir / "post_processed_2026-01-01_00-02.csv"
    _write_trade_post_processed_csv(output_csv, year)

    tm_dir = run_dir / "TM"
    tm_dir.mkdir()
    pd.DataFrame(
        [_tm_row(commodity="pig_iron", source_id="SRC1", destination_id="DST1", allocated_volume=300.0)]
    ).to_csv(tm_dir / f"steel_trade_allocations_{year}.csv", index=False)

    main(str(output_csv), None, str(tmp_path / "does_not_exist.csv"))

    csv_path = (
        run_dir
        / "cost_curves"
        / "fossil_unabated"
        / "country"
        / f"supply_curve_steel_fossil_unabated_germany_{year}.csv"
    )
    assert csv_path.is_file()
    enriched = pd.read_csv(csv_path, index_col="furnace_group_id")
    # SRC1 own footprint: (750 + 40) / 1000 = 0.79 t/t; embodied = 300 * 0.79 = 237;
    # DST1's own production = 1000 -> CO2_feedstock_per_t = 0.237.
    assert enriched.loc["DST1", "CO2_feedstock_per_t"] == pytest.approx(0.237)
    # direct (100/1000=0.1) + indirect (50/1000=0.05) + feedstock (0.237)
    assert enriched.loc["DST1", "CO2_total_per_t"] == pytest.approx(0.387)


def test_main_no_tm_folder_omits_feedstock_co2_columns(tmp_path: Path):
    """No TM/ subfolder at all -> main() completes normally (no crash) and the
    exported CSV simply omits CO2_feedstock_per_t/CO2_total_per_t entirely."""
    run_dir = tmp_path / "sim_20260101_000003"
    run_dir.mkdir()
    year = 2050
    output_csv = run_dir / "post_processed_2026-01-01_00-03.csv"
    _write_trade_post_processed_csv(output_csv, year)

    main(str(output_csv), None, str(tmp_path / "does_not_exist.csv"))

    csv_path = (
        run_dir
        / "cost_curves"
        / "fossil_unabated"
        / "country"
        / f"supply_curve_steel_fossil_unabated_germany_{year}.csv"
    )
    assert csv_path.is_file()
    enriched = pd.read_csv(csv_path, index_col="furnace_group_id")
    assert "CO2_feedstock_per_t" not in enriched.columns
    assert "CO2_total_per_t" not in enriched.columns


# --- upstream ironmaking FOPEX / debt / secondary-output credits -------------------------


def _cost_row(fg, production, fopex, debt, secout, upc=500.0, technology="BF", **kw):
    return _row(
        furnace_group_id=fg,
        technology=technology,
        production=production,
        unit_fopex=fopex,
        unit_debt_repayment=debt,
        unit_secondary_output_costs=secout,
        unit_production_cost=upc,
        **kw,
    )


def test_compute_upstream_fixed_costs_worked_example():
    df = pd.DataFrame(
        [
            _cost_row("BF1", 1000.0, fopex=100.0, debt=40.0, secout=-50.0),
            _cost_row("BF2", 500.0, fopex=80.0, debt=20.0, secout=-40.0),
            _cost_row("BOF1", 1000.0, fopex=80.0, debt=20.0, secout=10.0, technology="BOF"),
        ]
    )
    tm = pd.DataFrame(
        [
            _tm_row(commodity="hot_metal", source_id="BF1", destination_id="BOF1", allocated_volume=600.0),
            _tm_row(commodity="pig_iron", source_id="BF2", destination_id="BOF1", allocated_volume=200.0),
        ]
    )
    up = compute_upstream_fixed_costs_per_tonne(df, tm, 2050)
    # (600*100 + 200*80)/1000 = 76; (600*40 + 200*20)/1000 = 28; (600*-50 + 200*-40)/1000 = -38
    assert up.loc["BOF1", "UPSTREAM_FOPEX"] == pytest.approx(76.0)
    assert up.loc["BOF1", "UPSTREAM_DEBT"] == pytest.approx(28.0)
    assert up.loc["BOF1", "UPSTREAM_SECOUT"] == pytest.approx(-38.0)
    assert up.loc["BOF1", "UPSTREAM_total"] == pytest.approx(66.0)
    # suppliers buy nothing from other furnace groups -> 0, not NaN
    assert up.loc["BF1", "UPSTREAM_total"] == pytest.approx(0.0)


def test_compute_upstream_fixed_costs_ignores_supplier_and_demand_center_rows():
    df = pd.DataFrame([_cost_row("EAF1", 1000.0, fopex=90.0, debt=10.0, secout=5.0, technology="EAF")])
    tm = pd.DataFrame(
        [
            _tm_row(commodity="scrap", source_type="Supplier", source_id="S1", destination_id="EAF1"),
            _tm_row(commodity="steel", source_id="EAF1", destination_type="DemandCenter", destination_id="DEU"),
        ]
    )
    up = compute_upstream_fixed_costs_per_tonne(df, tm, 2050)
    assert up.loc["EAF1", "UPSTREAM_total"] == pytest.approx(0.0)


def test_compute_upstream_fixed_costs_missing_supplier_contributes_nothing():
    df = pd.DataFrame(
        [
            _cost_row("BF1", 1000.0, fopex=100.0, debt=40.0, secout=-50.0),
            _cost_row("BOF1", 1000.0, fopex=80.0, debt=20.0, secout=10.0, technology="BOF"),
        ]
    )
    tm = pd.DataFrame(
        [
            _tm_row(commodity="hot_metal", source_id="BF1", destination_id="BOF1", allocated_volume=500.0),
            _tm_row(commodity="hot_metal", source_id="GHOST", destination_id="BOF1", allocated_volume=300.0),
        ]
    )
    up = compute_upstream_fixed_costs_per_tonne(df, tm, 2050)
    assert up.loc["BOF1", "UPSTREAM_total"] == pytest.approx(500.0 * (100 + 40 - 50) / 1000)


def test_compute_upstream_fixed_costs_zero_production_destination_is_nan():
    df = pd.DataFrame(
        [
            _cost_row("BF1", 1000.0, fopex=100.0, debt=40.0, secout=-50.0),
            _cost_row("BOF1", 0.0, fopex=80.0, debt=20.0, secout=10.0, technology="BOF"),
        ]
    )
    tm = pd.DataFrame([_tm_row(commodity="hot_metal", source_id="BF1", destination_id="BOF1")])
    up = compute_upstream_fixed_costs_per_tonne(df, tm, 2050)
    assert pd.isna(up.loc["BOF1", "UPSTREAM_total"])


def test_compute_upstream_fixed_costs_missing_columns_returns_empty():
    df = pd.DataFrame([_row(furnace_group_id="BOF1")])
    tm = pd.DataFrame([_tm_row()])
    assert compute_upstream_fixed_costs_per_tonne(df, tm, 2050).empty


def test_apply_upstream_fixed_costs_adds_to_cost_only_for_year_and_producing_rows():
    df = pd.DataFrame(
        [
            _cost_row("BOF1", 1000.0, 80.0, 20.0, 10.0, upc=450.0, technology="BOF", feedstock="hot_metal"),
            _cost_row("BOF1", 1000.0, 80.0, 20.0, 10.0, upc=450.0, technology="BOF", feedstock="scrap"),
            _cost_row("BOF2", 0.0, 80.0, 20.0, 10.0, upc=0.0, technology="BOF"),
            {**_cost_row("BOF1", 1000.0, 80.0, 20.0, 10.0, upc=450.0, technology="BOF"), "year": 2049},
        ]
    )
    upstream = pd.DataFrame(
        {
            "UPSTREAM_FOPEX": [70.0, 70.0],
            "UPSTREAM_DEBT": [30.0, 30.0],
            "UPSTREAM_SECOUT": [-40.0, -40.0],
            "UPSTREAM_total": [60.0, 60.0],
        },
        index=pd.Index(["BOF1", "BOF2"], name="furnace_group_id"),
    )
    out = apply_upstream_fixed_costs(df, upstream, 2050)
    # idle row (cost 0) and the other year's row are untouched
    assert list(out["unit_production_cost"]) == [510.0, 510.0, 0.0, 450.0]
    assert list(out["unit_production_cost_model"]) == [450.0, 450.0, 0.0, 450.0]
    assert df["unit_production_cost"].iloc[0] == 450.0  # input not mutated


def test_main_adds_upstream_costs_to_steel_curve_and_csv(tmp_path: Path):
    run_dir = tmp_path / "sim_20260101_000004"
    run_dir.mkdir()
    year = 2050
    output_csv = run_dir / "post_processed_2026-01-01_00-04.csv"
    base = {"year": year, "iso3": "DEU", "country": "Germany", "region": "Europe", "capacity": 1000.0}
    pd.DataFrame(
        [
            {
                **base,
                "furnace_group_id": "SRC1",
                "product": "iron",
                "technology": "BF",
                "production": 1000.0,
                "unit_production_cost": 380.0,
                "unit_fopex": 110.0,
                "unit_debt_repayment": 40.0,
                "unit_secondary_output_costs": -50.0,
            },
            {
                **base,
                "furnace_group_id": "DST1",
                "product": "steel",
                "technology": "BOF",
                "production": 1000.0,
                "unit_production_cost": 440.0,
                "unit_fopex": 85.0,
                "unit_debt_repayment": 25.0,
                "unit_secondary_output_costs": 10.0,
            },
        ]
    ).to_csv(output_csv, index=False)
    (run_dir / "TM").mkdir()
    pd.DataFrame(
        [_tm_row(commodity="hot_metal", source_id="SRC1", destination_id="DST1", allocated_volume=800.0)]
    ).to_csv(run_dir / "TM" / f"steel_trade_allocations_{year}.csv", index=False)

    main(str(output_csv), None, str(tmp_path / "does_not_exist.csv"))

    folder = run_dir / "cost_curves" / "fossil_unabated" / "country"
    steel = pd.read_csv(folder / f"supply_curve_steel_fossil_unabated_germany_{year}.csv", index_col="furnace_group_id")
    # 800 t hot metal x (110 + 40 - 50) / 1000 t steel = 80 USD/t
    assert steel.loc["DST1", "UPSTREAM_total"] == pytest.approx(80.0)
    assert steel.loc["DST1", "production_cost_model"] == pytest.approx(440.0)
    assert steel.loc["DST1", "production_cost"] == pytest.approx(520.0)
    iron = pd.read_csv(folder / f"supply_curve_iron_fossil_unabated_germany_{year}.csv", index_col="furnace_group_id")
    assert iron.loc["SRC1", "production_cost"] == pytest.approx(380.0)  # iron curve unchanged


def test_main_years_argument_plots_requested_years(tmp_path: Path):
    run_dir = tmp_path / "sim_20260101_000005"
    run_dir.mkdir()
    output_csv = run_dir / "post_processed_2026-01-01_00-05.csv"
    frames = []
    for y in (2049, 2050):
        _write_trade_post_processed_csv(output_csv, y)
        frames.append(pd.read_csv(output_csv))
    pd.concat(frames).to_csv(output_csv, index=False)

    main(str(output_csv), None, str(tmp_path / "does_not_exist.csv"), years=[2049, 2050])

    folder = run_dir / "cost_curves" / "fossil_unabated" / "country"
    assert (folder / "supply_curve_steel_fossil_unabated_germany_2049.csv").is_file()
    assert (folder / "supply_curve_steel_fossil_unabated_germany_2050.csv").is_file()
