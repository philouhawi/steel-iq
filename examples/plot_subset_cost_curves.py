"""Example: standalone national/regional cost curves for fossil and scrap plants.

Generates one supply curve (cumulative capacity vs. USD/tonne, no demand line) per
country AND per macro-region, for two subsets of the fleet:

1. "Fossil unabated" — BF, BOF, coal- or natural-gas-fed DRI, EAF, SR. Excludes
   any +CCS/+CCU variant, BF_CHARCOAL, DRI+ESF, MOE, E-WIN, hydrogen-fed DRI, and
   scrap-dominant furnace groups (scrap gets its own curve below, not counted
   within "fossil").
2. "Scrap EAF" (output label kept for continuity; classification is technology-
   agnostic — see below) — furnace groups of any technology whose metallic-charge
   feedstock is >=85% scrap by mass (SCRAP_SHARE_THRESHOLD), not an exact-match
   requirement. A furnace group blending e.g. 90% scrap with 10% DRI still counts
   as scrap-dominant; one at 18% scrap stays in fossil_unabated.

Each chart is built ONLY from that single country's (or region's) own qualifying
plants — e.g. "Germany's fossil steel plants" or "Europe's fossil steel plants" —
not a single chart with all countries side by side. There's no demand/clearing-price
line: a single country's fossil capacity is usually far below global demand, and
national/regional market clearing isn't a concept this model computes (the Trade
Module clears globally, not per-country). These are pure supply curves.

Produce the input CSV by running a simulation first, e.g.:

    run_simulation --start-year 2025 --end-year 2025 --output-dir ./cost_curve_run
    # -> post-processed CSV at ./cost_curve_run/post_processed_<timestamp>.csv

See docs/user_guide/running_simulations_locally.md for more on running simulations.
(On Windows, if data preparation fails with a UnicodeEncodeError from a `console.print`
call, set `PYTHONUTF8=1` before running — see plan notes; this is an unrelated
pre-existing environment issue, not part of this script.)

"Region" here means `region_for_outputs`, the model's existing 14 macro-regions
(Europe, China, India, MENA, ...) — already the source of the `region` column in the
postprocessed CSV, so no extra setup is needed.

In addition to country/region, this script also plots REMIND and ATLAS regions —
external taxonomies loaded from an iso3-to-region CSV via
`steelo.utilities.region_mapping` (see `MAPPING_COLUMN_MAP` below), independent of
the model's own `region_for_outputs`. Defaults to the mapping committed at
`examples/region_mappings/remind_atlas_iso3_region_mapping.csv`; pass a different
path as the third CLI argument to override it, or delete/rename the default file to
fall back to country/region only. Any iso3 in the simulation output missing from
that mapping is logged as a warning and simply excluded from the REMIND/ATLAS charts
(country/region charts are unaffected). Chart titles/folder names for REMIND/ATLAS
are the raw codes (e.g. "EUR", "LAM") since the mapping file has no full region names
for them.

Adding yet another region taxonomy needs no changes to the plotting code either way:
derive a new column on the loaded dataframe (by hand, or via
`region_mapping.apply_region_mappings` with a different `column_map`), then add its
name to the `geo_columns` tuple in `main()` below.
"""

import re
import sys
from pathlib import Path

import pandas as pd

from steelo.domain.models import PlotPaths
from steelo.utilities.region_mapping import apply_region_mappings
from steelo.utilities.steeliq_plotter import PlotConfig, SteelPlotter

# Source column (in the mapping CSV) -> output column (added to the loaded
# dataframe, and usable as a `geo_column` alongside "country"/"region").
MAPPING_COLUMN_MAP = {"RegionCode": "REMIND_region", "ATLAS_CODE": "ATLAS_region"}
DEFAULT_MAPPING_CSV = Path(__file__).parent / "region_mappings" / "remind_atlas_iso3_region_mapping.csv"

# Unabated fossil technology codes (exact match — do NOT use e.g. tech.startswith("BF"),
# which would wrongly catch "BF+CCS"/"BF_CHARCOAL" too).
FOSSIL_UNABATED_TECHNOLOGIES = {"BF", "BOF", "DRI", "EAF", "SR"}

# Feedstock values that represent metallic charge (as opposed to energy carriers like
# electricity/natural_gas/hydrogen, which also appear as separate `feedstock` rows for
# the same furnace_group_id).
METALLIC_CHARGE_FEEDSTOCKS = {
    "scrap",
    "hot_metal",
    "pig_iron",
    "dri_low",
    "dri_mid",
    "dri_high",
    "hbi_low",
    "hbi_mid",
    "hbi_high",
}

# Iron-ore-quality feedstock values, for BF/DRI's feedstock share breakdown.
IRON_ORE_FEEDSTOCKS = {"io_high", "io_mid", "io_low"}

# Which technologies get feedstock share_<type> columns from which feedstock set,
# in build_furnace_group_enrichment().
STEEL_TECHNOLOGIES_FOR_SHARES = {"BOF", "EAF"}
IRON_TECHNOLOGIES_FOR_SHARES = {"BF", "DRI"}

# Top-level unit-cost components, in the order they sum to unit_production_cost
# (calculate_unit_production_cost, src/steelo/domain/calculate_costs.py:834-872):
#   unit_production_cost = unit_total_opex (~= VOPEX + FOPEX, subsidy-adjusted)
#     + unit_carbon_cost + unit_debt_repayment + unit_secondary_output_costs.
# SUBSIDY_total is informational only (already netted into VOPEX/FOPEX upstream,
# not a separate additive term) — kept as the parent label for the fine-grained
# SUBSIDY_* columns below.
TOP_LEVEL_COST_COLUMNS = {
    "VOPEX": "unit_vopex",
    "FOPEX": "unit_fopex",
    "CARBON": "unit_carbon_cost",
    "DEBT": "unit_debt_repayment",
    "SECOUT": "unit_secondary_output_costs",
    "SUBSIDY_total": "unit_subsidy_total",
}

# Fine-grained cost columns, grouped by the top-level component they belong to.
# VOPEX_<material> columns are derived dynamically from `cost_breakdown - <material>`
# source columns (bill-of-materials cost detail — see
# FurnaceGroup.cost_breakdown_by_feedstock, src/steelo/domain/models.py:2165),
# excluding "demand_share_pct" (a percentage, not a cost). CARBON/SUBSIDY
# fine-grained columns are already their own columns in the source CSV.
#
# IMPORTANT: verified against real 2025 data that sum(VOPEX_*) == VOPEX + SECOUT,
# NOT just VOPEX — this matches calculate_cost_breakdown_by_feedstock's own
# documented invariant (calculate_costs.py:234-236): by-product credits/revenue
# are baked into the per-material breakdown alongside material cost, so the
# "VOPEX_" prefix is an approximation (materials/energy cost dominates; secondary-
# output adjustments are usually small but not always zero, e.g. BF/BOF slag or
# gas credits). Labelled VOPEX_ rather than a two-part VOPEX_SECOUT_ prefix for
# readability; don't assume VOPEX_* sums to VOPEX alone when reconciling.
COST_BREAKDOWN_COLUMN_PREFIX = "cost_breakdown - "
EXCLUDED_COST_BREAKDOWN_SUFFIXES = {"demand_share_pct"}
CARBON_FINE_GRAINED_COLUMNS = {"CARBON_co2_slip": "unit_carbon_cost_contribution - co2_slip"}
SUBSIDY_FINE_GRAINED_COLUMNS = {
    "SUBSIDY_capex": "unit_subsidy_capex",
    "SUBSIDY_opex": "unit_subsidy_opex",
    "SUBSIDY_debt": "unit_subsidy_debt",
    "SUBSIDY_electricity": "unit_subsidy_electricity",
    "SUBSIDY_hydrogen": "unit_subsidy_hydrogen",
}


# Fossil reductants for DRI. Confirmed against a real 2025 simulation run that
# `chosen_reductant` for DRI takes both "natural_gas" and "coal" (coal-based DRI
# is real capacity in the model, not just a theoretical case) — excluding it would
# have wrongly dropped real coal-DRI plants from the fossil subset. "hydrogen" is
# the only non-fossil DRI reductant seen in the model's technology settings.
DRI_FOSSIL_REDUCTANTS = {"natural_gas", "coal"}


def is_fossil_unabated(row: pd.Series) -> bool:
    """True if a furnace-group row belongs to the unabated-fossil subset."""
    tech = row["technology"]
    if tech not in FOSSIL_UNABATED_TECHNOLOGIES:
        return False
    if tech == "DRI" and row.get("chosen_reductant") not in DRI_FOSSIL_REDUCTANTS:
        return False
    return True


# A furnace group is "scrap-dominant" once its metallic-charge feedstock mass-share
# of scrap is at or above this threshold. Below it (even a large minority, e.g.
# ~82% in real 2025 data — furnace_group_id P100000120853_0), it stays in
# fossil_unabated if it otherwise qualifies. Applies to ANY technology, not just
# EAF — real data shows BOF also carries some scrap (up to ~30%), well under this
# threshold, but the check must not be EAF-only to stay correct if that changes.
SCRAP_SHARE_THRESHOLD = 0.85


def compute_scrap_share(df: pd.DataFrame, year: int) -> pd.Series:
    """Float Series indexed by furnace_group_id: fraction (0.0-1.0) of a furnace
    group's total metallic-charge feedstock demand (across ALL technologies) that
    is 'scrap', for the given year.

    Furnace groups with zero total metallic-charge demand get 0.0, not NaN.
    Furnace groups with NO metallic-charge feedstock row at all (BF/DRI/SR — their
    feedstock is iron ore/energy carriers, confirmed absent from
    METALLIC_CHARGE_FEEDSTOCKS in real data) are simply absent from the returned
    index; callers must treat "absent" as "0% scrap" via `.isin()`, not `.map()`
    (see classify_scrap_dominant).

    NaN `demand` values are excluded from both numerator and denominator (pandas'
    default `.sum()` behaviour, skipna=True) — a furnace group whose only charge
    rows all have `demand=NaN` gets `share=0.0` (defaults to fossil), a known
    limitation; moot for the current real dataset (0 NaNs found across all charge
    rows in the 2025 run).
    """
    if "feedstock" not in df.columns or "demand" not in df.columns:
        return pd.Series(dtype=float)
    year_df = df[df["year"] == year]
    charge_rows = year_df[year_df["feedstock"].isin(METALLIC_CHARGE_FEEDSTOCKS)]
    if charge_rows.empty:
        return pd.Series(dtype=float)

    totals = charge_rows.groupby("furnace_group_id")["demand"].sum()
    scrap_totals = (
        charge_rows[charge_rows["feedstock"] == "scrap"]
        .groupby("furnace_group_id")["demand"]
        .sum()
        .reindex(totals.index, fill_value=0.0)
    )
    return (scrap_totals / totals).fillna(0.0)  # 0/0 -> NaN -> treat as 0% scrap


def classify_scrap_dominant(df: pd.DataFrame, year: int) -> pd.Series:
    """Bool Series indexed by furnace_group_id: True iff compute_scrap_share is
    at or above SCRAP_SHARE_THRESHOLD. Applies across all technologies.
    Furnace groups absent from compute_scrap_share (no metallic-charge feedstock
    at all) are likewise absent here — downstream code must use `.isin(scrap_ids)`
    so "absent" naturally resolves to False.
    """
    return compute_scrap_share(df, year) >= SCRAP_SHARE_THRESHOLD


def build_fossil_subset(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Rows for the given year belonging to unabated-fossil furnace groups.

    Scrap-dominant furnace groups of ANY technology pass `is_fossil_unabated`
    (EAF/BOF are in FOSSIL_UNABATED_TECHNOLOGIES / not excluded there, since that
    check operates per-row without feedstock context) but must be excluded here:
    scrap gets its own curve (build_scrap_dominant_subset), not counted within
    "fossil".
    """
    year_df = df[df["year"] == year]
    if year_df.empty:
        return year_df

    scrap_flags = classify_scrap_dominant(df, year)
    scrap_ids = set(scrap_flags[scrap_flags].index)

    fossil_mask = year_df.apply(is_fossil_unabated, axis=1)
    # isin: a furnace_group_id absent from scrap_ids (no metallic-charge feedstock
    # at all, e.g. BF/DRI/SR) -> False -> stays eligible for fossil. Don't rewrite
    # this as `.map(scrap_flags)` -- that would need an explicit `.fillna(False)`
    # for the same absent-id case.
    not_scrap_dominant_mask = ~year_df["furnace_group_id"].isin(scrap_ids)
    return year_df[fossil_mask & not_scrap_dominant_mask]


def build_scrap_dominant_subset(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Rows for the given year belonging to scrap-dominant furnace groups (any technology)."""
    scrap_flags = classify_scrap_dominant(df, year)
    scrap_ids = set(scrap_flags[scrap_flags].index)
    return df[(df["year"] == year) & df["furnace_group_id"].isin(scrap_ids)]


def slugify(name: str) -> str:
    """Filesystem-safe label for filenames/column names, e.g. 'United States' -> 'united_states'."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()


def _compute_feedstock_shares(df: pd.DataFrame, feedstock_types: set, technologies: set) -> pd.DataFrame:
    """DataFrame indexed by furnace_group_id, one `share_<type>` column per
    `feedstock_types` value actually present (dynamic, not fixed) for furnace
    groups whose technology is in `technologies`, for whatever year/subset `df`
    already represents.

    Furnace groups outside `technologies`, or with no qualifying feedstock row at
    all, are absent from the returned index — callers must merge with `how="left"`
    so absent furnace groups get NaN (not applicable), not 0.0 (which would
    wrongly imply zero share was computed for a technology this doesn't apply to).
    """
    if "feedstock" not in df.columns or "demand" not in df.columns or "technology" not in df.columns:
        return pd.DataFrame()

    gated = df[df["technology"].isin(technologies)]
    charge_rows = gated[gated["feedstock"].isin(feedstock_types)]
    if charge_rows.empty:
        return pd.DataFrame()

    totals = charge_rows.groupby("furnace_group_id")["demand"].sum()
    shares = pd.DataFrame(index=totals.index)
    for feedstock_type in sorted(charge_rows["feedstock"].unique()):
        type_totals = (
            charge_rows[charge_rows["feedstock"] == feedstock_type]
            .groupby("furnace_group_id")["demand"]
            .sum()
            .reindex(totals.index, fill_value=0.0)
        )
        shares[f"share_{feedstock_type}"] = (type_totals / totals).fillna(0.0)
    return shares


def build_furnace_group_enrichment(raw_geo_df: pd.DataFrame, year: int) -> pd.DataFrame:
    """One row per furnace_group_id present in raw_geo_df for `year`: identifiers
    (iso3, plant_id, plant_group_id, technology), feedstock shares (share_<type>
    columns — metallic-charge shares for BOF/EAF, iron-ore shares for BF/DRI, NaN
    where not applicable), and a unit_production_cost component breakdown
    (top-level columns first, then fine-grained columns prefixed by their parent
    — see TOP_LEVEL_COST_COLUMNS / *_FINE_GRAINED_COLUMNS above).

    Meant to be merged onto the collapsed cost_df that plot_supply_curve exports,
    which discards furnace_group_id and all of this detail during its per-furnace-
    group weighted-cost collapse (_prepare_cost_curve_dataframe).
    """
    year_df = raw_geo_df[raw_geo_df["year"] == year]
    if year_df.empty or "furnace_group_id" not in year_df.columns:
        return pd.DataFrame()

    # Scalars: identical across every row of a furnace group (postprocessing does a
    # one-to-many merge of furnace-group-level fields onto per-feedstock rows), so
    # groupby().first() picks the (first non-null) constant value per furnace group.
    identifier_columns = [c for c in ["iso3", "plant_id", "plant_group_id", "technology"] if c in year_df.columns]
    top_level_source_columns = [c for c in TOP_LEVEL_COST_COLUMNS.values() if c in year_df.columns]
    scalar_columns = list(dict.fromkeys(identifier_columns + top_level_source_columns))
    scalars = year_df.groupby("furnace_group_id")[scalar_columns].first()

    result = scalars[identifier_columns].copy()
    for label, csv_col in TOP_LEVEL_COST_COLUMNS.items():
        if csv_col in scalars.columns:
            result[label] = scalars[csv_col]

    steel_shares = _compute_feedstock_shares(year_df, METALLIC_CHARGE_FEEDSTOCKS, STEEL_TECHNOLOGIES_FOR_SHARES)
    iron_shares = _compute_feedstock_shares(year_df, IRON_ORE_FEEDSTOCKS, IRON_TECHNOLOGIES_FOR_SHARES)
    result = result.join(steel_shares, how="left").join(iron_shares, how="left")

    # Fine-grained cost components are attached per-feedstock-row (not duplicated
    # like the scalars above), so they must be summed per furnace group.
    for csv_col in year_df.columns:
        if not csv_col.startswith(COST_BREAKDOWN_COLUMN_PREFIX):
            continue
        material = csv_col[len(COST_BREAKDOWN_COLUMN_PREFIX) :]
        if material in EXCLUDED_COST_BREAKDOWN_SUFFIXES:
            continue
        label = f"VOPEX_{slugify(material)}"
        result = result.join(year_df.groupby("furnace_group_id")[csv_col].sum().rename(label), how="left")

    for fine_grained_columns in (CARBON_FINE_GRAINED_COLUMNS, SUBSIDY_FINE_GRAINED_COLUMNS):
        for label, csv_col in fine_grained_columns.items():
            if csv_col in year_df.columns:
                result = result.join(year_df.groupby("furnace_group_id")[csv_col].sum().rename(label), how="left")

    return result


def _write_enriched_csv(
    plotter: SteelPlotter, geo_df: pd.DataFrame, product_type: str, year: int, filename: str
) -> None:
    """Write the identifiers/feedstock-share/cost-breakdown-enriched CSV alongside
    a supply-curve PNG, at the same path `plot_supply_curve` would otherwise have
    written its (much narrower) own CSV to — written by this script directly
    (rather than through `plot_supply_curve`'s `export_csv=True`) so the shared/
    production plotting code in steeliq_plotter.py stays untouched.
    """
    year_df = geo_df[(geo_df["year"] == year) & (geo_df["product"] == product_type)]
    if year_df.empty or "furnace_group_id" not in year_df.columns:
        return

    core = year_df.groupby("furnace_group_id").agg(
        production_cost=("unit_production_cost", "first"),
        capacity=("capacity", "first"),
    )
    # Mirror _prepare_cost_curve_dataframe's filtering so the CSV matches what's charted.
    core = core.dropna(subset=["production_cost", "capacity"])
    core = core[(core["production_cost"] > 0) & (core["capacity"] > 0)]
    if core.empty:
        return

    enrichment = build_furnace_group_enrichment(geo_df, year)
    enriched = core.join(enrichment, how="left")
    enriched = enriched.sort_values("production_cost")
    enriched["clearing_capacity"] = enriched["capacity"].cumsum()

    csv_path = plotter.plot_paths.plots_dir / filename.replace(".png", ".csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(csv_path, index=True)


def plot_per_geography(
    plotter: SteelPlotter,
    subset_df: pd.DataFrame,
    product_type: str,
    year: int,
    geo_column: str,
    label: str,
) -> list[Path]:
    """One standalone supply-curve chart per unique value of `geo_column`
    (e.g. 'country' or 'region') present in `subset_df` — colored by technology
    within that single geography. Skips geographies with no rows for `product_type`.

    Each chart's CSV export is enriched with plant identifiers, feedstock shares,
    and a unit-cost-component breakdown (see build_furnace_group_enrichment) —
    written by this function directly rather than via plot_supply_curve's own
    (much narrower) CSV export.
    """
    written: list[Path] = []
    if geo_column not in subset_df.columns:
        return written

    for geo_value in sorted(subset_df[geo_column].dropna().unique()):
        geo_df = subset_df[subset_df[geo_column] == geo_value]
        filename = (
            f"cost_curves/{label}/{geo_column}/supply_curve_{product_type}_{label}_{slugify(str(geo_value))}_{year}.png"
        )
        path = plotter.plot_supply_curve(
            data_file=geo_df,
            product_type=product_type,
            year=year,
            capacity_limit=1.0,
            units="t",
            aggregation="technology",
            title=str(geo_value),
            filename=filename,
            export_csv=False,
        )
        if path is not None:
            written.append(path)
            _write_enriched_csv(plotter, geo_df, product_type, year, filename)
    return written


def main(
    csv_path: str,
    output_dir: str = "./output/subset_cost_curves",
    mapping_csv_path: str | None = str(DEFAULT_MAPPING_CSV),
) -> None:
    output_df = pd.read_csv(csv_path)
    plot_paths = PlotPaths(plots_dir=Path(output_dir))
    plotter = SteelPlotter(config=PlotConfig(), plot_paths=plot_paths)

    year = int(output_df["year"].max())

    subsets = {
        "fossil_unabated": build_fossil_subset,
        # label kept as "scrap_eaf" for output-path continuity with charts already
        # reviewed; classification itself is technology-agnostic (see
        # classify_scrap_dominant) even though only EAF crosses the threshold today.
        "scrap_eaf": build_scrap_dominant_subset,
    }
    geo_columns = ("country", "region")  # region == region_for_outputs

    if mapping_csv_path and Path(mapping_csv_path).is_file() and "iso3" in output_df.columns:
        region_columns = apply_region_mappings(output_df, Path(mapping_csv_path), MAPPING_COLUMN_MAP)
        geo_columns = geo_columns + tuple(region_columns)

    for product_type in ("steel", "iron"):
        for label, build_subset in subsets.items():
            subset_df = build_subset(output_df, year)
            if subset_df.empty:
                print(f"No {label} data for {product_type} in {year}; skipping.")
                continue
            for geo_column in geo_columns:
                written = plot_per_geography(plotter, subset_df, product_type, year, geo_column, label)
                print(f"Wrote {len(written)} {label}/{geo_column} charts for {product_type} {year}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(
            "Usage: python plot_subset_cost_curves.py <post_processed_csv_path> [output_dir] [region_mapping_csv_path]"
        )
        sys.exit(1)
    main(
        sys.argv[1],
        sys.argv[2] if len(sys.argv) > 2 else "./output/subset_cost_curves",
        sys.argv[3] if len(sys.argv) > 3 else str(DEFAULT_MAPPING_CSV),
    )
