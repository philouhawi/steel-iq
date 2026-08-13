import logging
from pathlib import Path

import pandas as pd
import pytest

from steelo.utilities.region_mapping import apply_region_mappings, load_region_mapping_columns

MAPPING_CSV_ROWS = [
    {"iso3": "DEU", "RegionCode": "EUR", "ATLAS_CODE": "EUR"},
    {"iso3": "FRA", "RegionCode": "EUR", "ATLAS_CODE": "EUR"},
    {"iso3": "USA", "RegionCode": "USA", "ATLAS_CODE": "USA"},
    {"iso3": "CHN", "RegionCode": "CHA", "ATLAS_CODE": "CHA"},
    # OAS-style aggregate row with a blank ATLAS_CODE, mirroring the real mapping file.
    {"iso3": "XYZ", "RegionCode": "OAS", "ATLAS_CODE": ""},
]

COLUMN_MAP = {"RegionCode": "REMIND_region", "ATLAS_CODE": "ATLAS_region"}


@pytest.fixture
def mapping_csv_path(tmp_path: Path) -> Path:
    csv_path = tmp_path / "mapping.csv"
    pd.DataFrame(MAPPING_CSV_ROWS).to_csv(csv_path, index=False)
    return csv_path


def test_load_region_mapping_columns_builds_one_dict_per_taxonomy(mapping_csv_path: Path):
    result = load_region_mapping_columns(mapping_csv_path, COLUMN_MAP)

    assert result["REMIND_region"] == {"DEU": "EUR", "FRA": "EUR", "USA": "USA", "CHN": "CHA", "XYZ": "OAS"}
    assert result["ATLAS_region"] == {"DEU": "EUR", "FRA": "EUR", "USA": "USA", "CHN": "CHA"}


def test_load_region_mapping_columns_drops_blank_codes(mapping_csv_path: Path):
    result = load_region_mapping_columns(mapping_csv_path, COLUMN_MAP)

    # XYZ's blank ATLAS_CODE must be dropped, not mapped to the string "nan".
    assert "XYZ" not in result["ATLAS_region"]


def test_apply_region_mappings_adds_columns_and_maps_known_iso3(mapping_csv_path: Path):
    df = pd.DataFrame({"iso3": ["DEU", "USA", "CHN"], "capacity": [1.0, 2.0, 3.0]})

    added_columns = apply_region_mappings(df, mapping_csv_path, COLUMN_MAP)

    assert added_columns == ["REMIND_region", "ATLAS_region"]
    assert list(df["REMIND_region"]) == ["EUR", "USA", "CHA"]
    assert list(df["ATLAS_region"]) == ["EUR", "USA", "CHA"]


def test_apply_region_mappings_warns_and_leaves_nan_for_unmapped_iso3(mapping_csv_path: Path, caplog):
    df = pd.DataFrame({"iso3": ["DEU", "NOPE"], "capacity": [1.0, 2.0]})

    with caplog.at_level(logging.WARNING):
        apply_region_mappings(df, mapping_csv_path, COLUMN_MAP)

    assert pd.isna(df.loc[df["iso3"] == "NOPE", "REMIND_region"]).all()
    assert any("NOPE" in record.message for record in caplog.records)


def test_apply_region_mappings_missing_atlas_code_excluded_only_from_that_column(mapping_csv_path: Path):
    df = pd.DataFrame({"iso3": ["XYZ"], "capacity": [1.0]})

    apply_region_mappings(df, mapping_csv_path, COLUMN_MAP)

    assert df["REMIND_region"].iloc[0] == "OAS"
    assert pd.isna(df["ATLAS_region"].iloc[0])
