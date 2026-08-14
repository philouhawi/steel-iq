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
        (851.0, 149.0, True),
        (850.0, 150.0, True),  # exactly at threshold -> counts as scrap-dominant (>=)
        (849.0, 151.0, False),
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
    >=85% counts as scrap-dominant. A minor blend (~18% scrap, mirroring real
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
