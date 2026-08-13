"""Load external iso3-to-region lookup tables (e.g. REMIND, ATLAS) and apply them
as extra columns on a post-processed simulation DataFrame, for grouping plots by
a region taxonomy other than the model's own `region_for_outputs`.
"""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def load_region_mapping_columns(
    csv_path: Path,
    column_map: dict[str, str],
    iso3_column: str = "iso3",
) -> dict[str, dict[str, str]]:
    """Read a CSV with one row per iso3 and one column per region taxonomy.

    Args:
        csv_path: Path to the mapping CSV. Must contain `iso3_column` plus every
            key of `column_map`.
        column_map: Maps a source column name in the CSV (e.g. "RegionCode") to
            the output column name it should populate on a target DataFrame
            (e.g. "REMIND_region").
        iso3_column: Name of the iso3 column in the CSV.

    Returns:
        `{output_column_name: {iso3: code}}` for each entry in `column_map`. Rows
        with a missing/blank code for a given source column are dropped from that
        taxonomy's dict (not mapped to the string "nan").
    """
    mapping_df = pd.read_csv(csv_path)

    result: dict[str, dict[str, str]] = {}
    for source_column, output_column in column_map.items():
        pairs = mapping_df[[iso3_column, source_column]].dropna(subset=[source_column])
        result[output_column] = dict(zip(pairs[iso3_column], pairs[source_column]))
    return result


def apply_region_mappings(
    df: pd.DataFrame,
    csv_path: Path,
    column_map: dict[str, str],
    iso3_column: str = "iso3",
) -> list[str]:
    """Add one new region column to `df` per entry in `column_map`, derived from
    `df[iso3_column]` via the mapping loaded from `csv_path`.

    Any iso3 present in `df` but absent from a given taxonomy's mapping is logged
    as a warning (once per taxonomy, listing every missing code) and left as NaN
    in that output column — it's excluded from charts grouped by that column but
    unaffected in every other column.

    Returns:
        The list of output column names added to `df` (the keys of `column_map`'s
        values, for a caller to fold into whatever set of columns it groups by).
    """
    region_columns = load_region_mapping_columns(csv_path, column_map, iso3_column=iso3_column)

    present_iso3 = set(df[iso3_column].dropna().unique())
    for output_column, iso3_to_code in region_columns.items():
        df[output_column] = df[iso3_column].map(iso3_to_code)

        missing = sorted(present_iso3 - iso3_to_code.keys())
        if missing:
            logger.warning(
                "%d iso3 code(s) have no %s mapping in %s, excluded from %s charts: %s",
                len(missing),
                output_column,
                csv_path,
                output_column,
                missing,
            )

    return list(column_map.values())
