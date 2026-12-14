"""Example: standalone national/regional cost curves for fossil and scrap plants.

Generates one supply curve (cumulative capacity vs. USD/tonne, no demand line) per
country AND per macro-region, for two subsets of the fleet:

1. "Fossil unabated" — BF, BOF, coal- or natural-gas-fed DRI, EAF, SR. Excludes
   any +CCS/+CCU variant, BF_CHARCOAL, DRI+ESF, MOE, E-WIN, hydrogen-fed DRI, and
   scrap-dominant furnace groups (scrap gets its own curve below, not counted
   within "fossil").
2. "Scrap EAF" (output label kept for continuity; classification is technology-
   agnostic — see below) — furnace groups of any technology whose metallic-charge
   feedstock is >=50% scrap by mass (SCRAP_SHARE_THRESHOLD), not an exact-match
   requirement. A furnace group blending e.g. 60% scrap with 40% DRI still counts
   as scrap-dominant; one at 40% scrap stays in fossil_unabated.

Each chart is built ONLY from that single country's (or region's) own qualifying
plants — e.g. "Germany's fossil steel plants" or "Europe's fossil steel plants" —
not a single chart with all countries side by side. There's no demand/clearing-price
line: a single country's fossil capacity is usually far below global demand, and
national/regional market clearing isn't a concept this model computes (the Trade
Module clears globally, not per-country). These are pure supply curves.

Produce the input CSV by running a simulation first, e.g.:

    run_simulation --start-year 2025 --end-year 2025
    # -> post-processed CSV at <STEELO_HOME>/output/sim_<timestamp>/post_processed_<timestamp2>.csv
    # (--output-dir is NOT honored by run_simulation for where results land -- see
    # docs/user_guide/running_simulations_locally.md / set STEELO_HOME instead)

By default (no output_dir argument), this script writes cost_curves/ as a SIBLING
of that post_processed_<timestamp>.csv, inside the same simulation run's own
output folder (next to its TM/, plots/, data/ subfolders) -- pass an explicit
output_dir as the second CLI argument to redirect elsewhere instead.

Each exported supply_curve_*.csv is enriched (see build_furnace_group_enrichment)
with plant identifiers, feedstock shares, a production-cost component breakdown,
and per-tonne CO2e. `CO2_direct_per_t`/`CO2_indirect_per_t` are each furnace
group's OWN process emissions (plant-specific by its actual feedstock mix, but the
per-tonne FACTOR for each metallic-charge type is a flat global lookup -- NOT
traced to the specific upstream plant that supplied it; see
EMISSIONS_PER_TONNE_COLUMNS below). `CO2_feedstock_per_t` closes that gap
separately: the embodied carbon of a steel plant's PURCHASED pig_iron/DRI/HBI,
attributed to the SPECIFIC upstream furnace group(s) that actually supplied it
(via TM/steel_trade_allocations_<year>.csv, a sibling of the post-processed CSV) --
so a BOF sourcing pig_iron from a CCS-equipped BF now genuinely differs from one
sourcing from a conventional BF. `CO2_total_per_t` = direct + indirect +
feedstock. See compute_feedstock_co2_per_tonne below for the full explanation.

Upstream ironmaking costs: the model's own `unit_production_cost` for a steel furnace
group prices purchased hot metal / pig iron / DRI / HBI at the SUPPLIER's variable cost
(+ carbon + transport + tariffs) only -- the supplier's FOPEX, debt repayment and
secondary-output adjustments (BF gas / COG / slag credits) are never passed downstream
(TM_PAM_connector.propage_cost_forward_by_layers_and_normalize). So a BOF's model cost is
NOT an integrated BF-BOF cost. This script adds them back (see
compute_upstream_fixed_costs_per_tonne / apply_upstream_fixed_costs), attributed to the
specific upstream furnace group(s) per TM/steel_trade_allocations_<year>.csv, so steel
curves show integrated BF-BOF (and DRI-EAF) costs comparable to scrap-EAF. The unadjusted
model cost is kept in the CSV export as `production_cost_model`, the added amount as
`UPSTREAM_FOPEX` / `UPSTREAM_DEBT` / `UPSTREAM_SECOUT` / `UPSTREAM_total`. Carbon costs
are not touched. Iron curves are unaffected (BF/DRI buy no metallic charge from other
furnace groups).

By default only the run's last year is plotted; pass `--years 2026 2027` to choose.

Pass `--utilisation 0.75` to spread each furnace group's annual FOPEX and debt repayment
(own and upstream) over 0.75 x capacity instead of its simulated production, removing
utilisation differences as a cost driver. Output goes to `fixed_utilisation_0.75/`.
Pass `--min-utilisation 0.75` instead to move only furnace groups below 0.75 up to it (those
above keep their simulated utilisation) and to add idle furnace groups at 0.75, with their
non-fixed costs assumed from producing peers (see impute_idle_furnace_groups). Output goes to
`min_utilisation_0.75/`.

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

# Per-tonne CO2e columns added to the enrichment output. Source columns
# (emissions_rs-inspired_*) are furnace-group-level TOTALS (tCO2e for that FG's
# actual annual production), duplicated across feedstock rows like unit_vopex --
# divided by `production` in build_furnace_group_enrichment() to get intensity
# (tCO2e/t).
#
# IMPORTANT CAVEAT (confirmed via domain code trace): the total correctly reflects
# each plant's own ACTUAL feedstock mix (e.g. its real scrap/virgin-iron blend),
# but the per-tonne factor for each metallic-charge TYPE is a flat global lookup
# (TechnologyEmissionFactors, src/steelo/domain/models.py:498-509) keyed only by
# (technology, boundary, metallic_charge, reductant) -- NOT traced to the specific
# upstream plant that supplied it. A BOF sourcing pig_iron from a CCS-equipped BF
# is charged the same as one sourcing from a conventional BF. See
# calculate_emissions.py:118-176 for the actual factor lookup/application. Only
# the "rs-inspired" boundary is included here (not worldsteel_no_opt_credits /
# worldsteel_opt_credits), per the user's request.
#
# This per-plant-own-process limitation is specifically what CO2_feedstock_per_t
# (see compute_feedstock_co2_per_tonne below) addresses separately, by tracing the
# actual upstream supplier(s) for purchased metallic charge instead of a flat factor.
EMISSIONS_PER_TONNE_COLUMNS = {
    "CO2_direct_per_t": "emissions_rs-inspired_direct_ghg",
    "CO2_direct_with_biomass_per_t": "emissions_rs-inspired_direct_with_biomass_ghg",
    "CO2_indirect_per_t": "emissions_rs-inspired_indirect_ghg",
}

# source_type/destination_type values in steel_trade_allocations_<year>.csv marking
# a plant-to-plant furnace-group trade (as opposed to e.g. "Supplier" for scrap/ore,
# or "DemandCenter" for finished-steel deliveries to a demand region).
TM_FURNACE_GROUP_ENDPOINT_TYPE = "Plant-FurnaceGroup"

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

# Supplier cost components that the model does NOT pass downstream with purchased metallic
# charge (only vopex + carbon + transport/tariff are propagated), added back per destination
# by compute_upstream_fixed_costs_per_tonne. Output label -> post-processed source column
# (per tonne of the SUPPLIER's own production).
UPSTREAM_COST_COLUMNS = {
    "UPSTREAM_FOPEX": "unit_fopex",
    "UPSTREAM_DEBT": "unit_debt_repayment",
    "UPSTREAM_SECOUT": "unit_secondary_output_costs",
}
UPSTREAM_TOTAL_COLUMN = "UPSTREAM_total"
# Per-tonne columns that are an annual amount divided by production; rescaled by --utilisation.
FIXED_COST_COLUMNS = ("unit_fopex", "unit_debt_repayment")
IMPUTED_FROM_COLUMN = "cost_imputed_from"
MODEL_COST_COLUMN = "unit_production_cost_model"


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
# of scrap is at or above this threshold. Below it, it stays in fossil_unabated if
# it otherwise qualifies. Applies to ANY technology, not just EAF — real data shows
# BOF also carries some scrap (up to ~30%), well under this threshold, but the
# check must not be EAF-only to stay correct if that changes.
#
# Lowered from 0.85 to 0.50 (2026-09-02): at 0.85, real 2025/2035 baseline data
# showed a clean split (own-process-only CO2 intensity, no furnace group above
# ~1.0 tCO2e/t total). At 0.50, the widened bucket pulls in furnace groups whose
# footprint is increasingly dominated by embodied CO2 in their purchased non-scrap
# metallic charge (pig_iron/DRI) rather than their own process -- in the 2035
# baseline run, furnace groups newly captured between 50-66% scrap averaged
# ~1.5+ tCO2e/t total (vs. ~0.26 tCO2e/t mean for the >=85% bucket), up to a max of
# ~1.99 tCO2e/t. This is an intentional accepted tradeoff, not an oversight -- see
# chat history for the full sensitivity analysis before changing this again.
SCRAP_SHARE_THRESHOLD = 0.50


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


def compute_source_co2_per_tonne(full_post_processed_df: pd.DataFrame, year: int) -> pd.Series:
    """Float Series indexed by furnace_group_id: each furnace group's OWN
    direct+indirect CO2e per tonne of its OWN production (rs-inspired boundary,
    direct_ghg + indirect_ghg only -- NOT direct_with_biomass_ghg; these are
    alternative accountings of the same direct emissions and must never be added
    together, matching the existing convention in
    src/steelo/domain/datacollector.py:333-337), for `year`.

    MUST be called with the FULL (unfiltered) post-processed dataframe -- every
    furnace group in the world, not one geography's -- since this is the
    reusable "own-footprint" building block that compute_feedstock_co2_per_tonne
    attributes to a downstream buyer's purchased metallic charge, and that buyer
    can be anywhere.

    NaN for a furnace group whose production is <=0/missing (divide-by-zero
    guard, mirrors the EMISSIONS_PER_TONNE_COLUMNS handling in
    build_furnace_group_enrichment). Empty float Series if required columns are
    absent entirely, matching compute_scrap_share's convention.
    """
    required = {
        "furnace_group_id",
        "year",
        "production",
        "emissions_rs-inspired_direct_ghg",
        "emissions_rs-inspired_indirect_ghg",
    }
    if not required.issubset(full_post_processed_df.columns):
        return pd.Series(dtype=float)

    year_df = full_post_processed_df[full_post_processed_df["year"] == year]
    if year_df.empty:
        return pd.Series(dtype=float)

    scalars = year_df.groupby("furnace_group_id").agg(
        production=("production", "first"),
        direct=("emissions_rs-inspired_direct_ghg", "first"),
        indirect=("emissions_rs-inspired_indirect_ghg", "first"),
    )
    safe_production = scalars["production"].where(scalars["production"] > 0)
    return (scalars["direct"] + scalars["indirect"]) / safe_production


def compute_feedstock_co2_per_tonne(
    full_post_processed_df: pd.DataFrame,
    tm_allocations_df: pd.DataFrame,
    year: int,
) -> pd.Series:
    """Float Series indexed by furnace_group_id (the CONSUMING/destination
    furnace group), covering every furnace group present in
    `full_post_processed_df` for `year`: embodied CO2e per tonne of the
    destination's OWN production, attributed from the specific upstream furnace
    group(s) that supplied its purchased metallic charge, per
    steel_trade_allocations_<year>.csv. Single hop only -- a supplier's own
    direct+indirect (compute_source_co2_per_tonne) already captures its full
    footprint, no recursive multi-hop tracing needed.

    MUST be called with the FULL, unfiltered post-processed dataframe (not a
    geography-filtered subset) -- a supplier can be located in a different
    country/region than the consumer, so a filtered dataframe would silently
    miss suppliers outside that geography. `tm_allocations_df` has no `year`
    column of its own (the year is embedded in the source filename), so only
    `full_post_processed_df` is filtered by `year` here.

    Edge cases:
    - Scrap/iron-ore rows never enter the sum: filtering by
      `source_type == TM_FURNACE_GROUP_ENDPOINT_TYPE` and
      `commodity.isin(METALLIC_CHARGE_FEEDSTOCKS)` naturally excludes them
      (confirmed against real data: scrap rows have source_type == "Supplier").
    - A destination with ZERO qualifying metallic-charge-from-furnace-group rows
      (e.g. 100% scrap-fed) gets 0.0, not NaN -- "confirmed nothing to
      attribute" is a real computed answer, not missing data.
    - A destination with qualifying rows, but where SOME supplier's own
      production/emissions are unavailable: that supplier's embodied
      contribution is NaN and is excluded from the destination's sum (skipna
      summing). If EVERY qualifying supplier for a destination is like this,
      the destination's total is NaN (not 0.0, which would wrongly claim
      "confirmed zero") -- see the `sum(min_count=1)` + `reindex(fill_value=0.0)`
      combination below, which is the crux of this function.
    - Destination's own production <=0/missing -> NaN (divide-by-zero guard).
    """
    required = {"furnace_group_id", "year", "production"}
    tm_required = {"commodity", "source_type", "source_id", "destination_type", "destination_id", "allocated_volume"}
    if not required.issubset(full_post_processed_df.columns) or not tm_required.issubset(tm_allocations_df.columns):
        return pd.Series(dtype=float)

    year_df = full_post_processed_df[full_post_processed_df["year"] == year]
    if year_df.empty:
        return pd.Series(dtype=float)
    all_fg_ids = year_df["furnace_group_id"].unique()

    source_co2_per_t = compute_source_co2_per_tonne(full_post_processed_df, year)

    rows = tm_allocations_df[
        (tm_allocations_df["source_type"] == TM_FURNACE_GROUP_ENDPOINT_TYPE)
        & (tm_allocations_df["destination_type"] == TM_FURNACE_GROUP_ENDPOINT_TYPE)
        & (tm_allocations_df["commodity"].isin(METALLIC_CHARGE_FEEDSTOCKS))
    ].copy()
    rows["embodied_co2"] = rows["allocated_volume"] * rows["source_id"].map(source_co2_per_t)

    # min_count=1: a destination group that is present but 100% NaN contributions
    # -> NaN (not 0.0, pandas' default for an all-NaN/empty sum).
    embodied_by_destination = rows.groupby("destination_id")["embodied_co2"].sum(min_count=1)

    production = year_df.groupby("furnace_group_id")["production"].first()
    safe_production = production.where(production > 0)

    # reindex's fill_value only backfills labels ABSENT from embodied_by_destination
    # (e.g. pure-scrap destinations, or destinations with no metallic-charge trade
    # at all) -- it never overwrites an existing NaN for a label that IS present,
    # so the min_count=1 "all suppliers missing -> NaN" case survives this step.
    embodied_total = embodied_by_destination.reindex(all_fg_ids, fill_value=0.0)
    return embodied_total / safe_production.reindex(all_fg_ids)


def compute_upstream_fixed_costs_per_tonne(
    full_post_processed_df: pd.DataFrame,
    tm_allocations_df: pd.DataFrame,
    year: int,
) -> pd.DataFrame:
    """DataFrame indexed by furnace_group_id (the CONSUMING furnace group), one column per
    UPSTREAM_COST_COLUMNS label plus UPSTREAM_TOTAL_COLUMN: the supplier FOPEX, debt
    repayment and secondary-output adjustment (BF gas / COG / slag credits, negative =
    revenue) embodied in the metallic charge a furnace group bought from other furnace
    groups, in USD per tonne of the consumer's OWN production, for `year`.

    These are exactly the supplier cost components the model does not propagate downstream
    (it passes on supplier vopex + carbon + transport/tariff only), so adding UPSTREAM_total
    to a BOF's unit_production_cost gives an integrated BF-BOF cost.

    Attribution uses TM/steel_trade_allocations_<year>.csv: each Plant-FurnaceGroup ->
    Plant-FurnaceGroup metallic-charge row contributes allocated_volume x the supplier's
    per-tonne cost component. Single hop only (suppliers of hot metal / DRI buy no
    metallic charge from other furnace groups themselves).

    MUST be called with the FULL, unfiltered post-processed dataframe -- suppliers can be
    in a different country/region than the consumer (same reason as
    compute_feedstock_co2_per_tonne).

    Edge cases:
    - Consumer with no qualifying purchases (e.g. 100% scrap-fed): 0.0, not NaN.
    - A supplier whose own cost component is unavailable contributes nothing to that
      component (skipped, not NaN-propagated) -- these are additive adjustments, and a
      missing supplier value must not knock the consumer off the curve.
    - Consumer's own production <= 0 / missing: NaN (divide-by-zero guard); such idle
      furnace groups have unit_production_cost == 0 and are not plotted anyway.
    - Required columns missing: empty DataFrame.
    """
    tm_required = {"commodity", "source_type", "source_id", "destination_type", "destination_id", "allocated_volume"}
    required = {"furnace_group_id", "year", "production"}
    if not required.issubset(full_post_processed_df.columns) or not tm_required.issubset(tm_allocations_df.columns):
        return pd.DataFrame()

    year_df = full_post_processed_df[full_post_processed_df["year"] == year]
    if year_df.empty:
        return pd.DataFrame()
    all_fg_ids = year_df["furnace_group_id"].unique()

    present = {label: col for label, col in UPSTREAM_COST_COLUMNS.items() if col in year_df.columns}
    supplier_costs = year_df.groupby("furnace_group_id")[list(dict.fromkeys(present.values()))].first()

    rows = tm_allocations_df[
        (tm_allocations_df["source_type"] == TM_FURNACE_GROUP_ENDPOINT_TYPE)
        & (tm_allocations_df["destination_type"] == TM_FURNACE_GROUP_ENDPOINT_TYPE)
        & (tm_allocations_df["commodity"].isin(METALLIC_CHARGE_FEEDSTOCKS))
    ]

    production = year_df.groupby("furnace_group_id")["production"].first()
    safe_production = production.where(production > 0).reindex(all_fg_ids)

    result = pd.DataFrame(index=pd.Index(all_fg_ids, name="furnace_group_id"))
    for label, col in present.items():
        contribution = rows["allocated_volume"] * rows["source_id"].map(supplier_costs[col])
        by_destination = contribution.groupby(rows["destination_id"]).sum()  # skipna: missing supplier -> 0
        result[label] = by_destination.reindex(all_fg_ids, fill_value=0.0).values / safe_production.values
    result[UPSTREAM_TOTAL_COLUMN] = result[list(present)].sum(axis=1, min_count=1) if present else float("nan")
    return result


def rescale_fixed_costs_to_utilisation(
    df: pd.DataFrame, year: int, utilisation: float, floor_only: bool = False
) -> pd.DataFrame:
    """Copy of `df` where, for producing furnace groups in `year`, FIXED_COST_COLUMNS are
    re-expressed per tonne at a hypothetical fixed `utilisation` instead of the actual one.

    The model sets unit_fopex = tech_unit_fopex / utilisation and unit_debt_repayment =
    debt_repayment_for_current_year / (utilisation * capacity) (FurnaceGroup.unit_fopex /
    unit_current_debt_repayment), i.e. annual amount / production. So the value at a fixed
    utilisation u* is value * (production / capacity) / u*. The annual amounts are unchanged;
    only the tonnage they are spread over changes. unit_production_cost is shifted by the
    same delta. Everything else (VOPEX, by-product credits, carbon, the trade flows used for
    upstream attribution) stays as simulated -- this is not a re-run of the model.

    With `floor_only`, `utilisation` is a minimum: furnace groups below it are moved up to it,
    those at or above it keep their simulated utilisation (u* = max(actual, utilisation)).

    Call before compute_upstream_fixed_costs_per_tonne so suppliers' fixed costs are rescaled
    too. Idle furnace groups (production <= 0) are left unchanged here; see
    impute_idle_furnace_groups.
    """
    if not 0 < utilisation <= 1:
        raise ValueError(f"utilisation must be in (0, 1], got {utilisation}")
    out = df.copy()
    rows = (out["year"] == year) & (out["production"] > 0) & (out["capacity"] > 0)
    actual = out.loc[rows, "production"] / out.loc[rows, "capacity"]
    factor = actual / (actual.clip(lower=utilisation) if floor_only else utilisation)
    for col in FIXED_COST_COLUMNS:
        new_values = out.loc[rows, col] * factor
        out.loc[rows, "unit_production_cost"] += new_values - out.loc[rows, col]
        out.loc[rows, col] = new_values
    return out


def impute_idle_furnace_groups(df: pd.DataFrame, year: int, utilisation: float) -> pd.DataFrame:
    """Copy of `df` where idle furnace groups in `year` (production <= 0, capacity > 0) get a
    unit_production_cost as if they ran at `utilisation`, so they appear on the curves.

    Idle groups have no bill of materials in the output (no VOPEX, feedstock or upstream
    supplier), so their non-fixed cost is ASSUMED, not simulated: the capacity-weighted mean of
    (unit_production_cost - unit_fopex - unit_debt_repayment) over producing furnace groups of
    the same technology -- first at the same plant_id, else same iso3, else same region, else
    global. This includes the peers' upstream ironmaking costs, so call it after
    apply_upstream_fixed_costs. Their own fixed costs come from the output: for an idle group
    unit_fopex and unit_debt_repayment are per tonne of capacity, so they are divided by
    `utilisation`. The level the peers came from is written to IMPUTED_FROM_COLUMN
    ("simulated" for every other group).
    """
    out = df.copy()
    if IMPUTED_FROM_COLUMN not in out.columns:
        out[IMPUTED_FROM_COLUMN] = "simulated"
    in_year = out["year"] == year
    groups = out[in_year].groupby("furnace_group_id").first()
    idle = groups[(groups["capacity"] > 0) & ~(groups["production"] > 0)]
    if idle.empty:
        return out
    peers = groups[(groups["production"] > 0) & (groups["unit_production_cost"] > 0)].copy()
    peers["non_fixed"] = peers["unit_production_cost"] - peers[list(FIXED_COST_COLUMNS)].sum(axis=1)

    for fg_id, fg in idle.iterrows():
        same_tech = peers[peers["technology"] == fg["technology"]]
        for level in ("plant_id", "iso3", "region", None):
            match = same_tech if level is None else same_tech[same_tech[level] == fg[level]]
            if not match.empty:
                break
        if match.empty:
            continue  # no producing furnace group of this technology anywhere: stays off the curve
        non_fixed = (match["non_fixed"] * match["capacity"]).sum() / match["capacity"].sum()
        rows = in_year & (out["furnace_group_id"] == fg_id)
        for col in FIXED_COST_COLUMNS:
            out.loc[rows, col] = fg[col] / utilisation
        out.loc[rows, "unit_production_cost"] = non_fixed + out.loc[rows, list(FIXED_COST_COLUMNS)].sum(axis=1)
        out.loc[rows, IMPUTED_FROM_COLUMN] = f"{level or 'global'} mean of {len(match)} producing {fg['technology']}"
    return out


def apply_upstream_fixed_costs(df: pd.DataFrame, upstream: pd.DataFrame, year: int) -> pd.DataFrame:
    """Copy of `df` where, for rows of `year`, UPSTREAM_TOTAL_COLUMN is added to
    unit_production_cost (the original is kept as MODEL_COST_COLUMN) and the UPSTREAM_*
    columns are attached per furnace group for the CSV export.

    Only rows with unit_production_cost > 0 are adjusted -- idle furnace groups (cost 0)
    must stay off the curve. Furnace groups absent from `upstream` (or NaN) get +0.
    """
    out = df.copy()
    if MODEL_COST_COLUMN not in out.columns:
        out[MODEL_COST_COLUMN] = out["unit_production_cost"]
    if upstream.empty:
        return out

    in_year = out["year"] == year
    for col in upstream.columns:
        if col not in out.columns:
            out[col] = float("nan")
        out.loc[in_year, col] = out.loc[in_year, "furnace_group_id"].map(upstream[col]).values

    add = out.loc[in_year, UPSTREAM_TOTAL_COLUMN].fillna(0.0)
    producing = out.loc[in_year, "unit_production_cost"] > 0
    out.loc[in_year, "unit_production_cost"] = out.loc[in_year, "unit_production_cost"] + add.where(producing, 0.0)
    return out


def build_furnace_group_enrichment(
    raw_geo_df: pd.DataFrame, year: int, feedstock_co2_per_t: pd.Series | None = None
) -> pd.DataFrame:
    """One row per furnace_group_id present in raw_geo_df for `year`: identifiers
    (iso3, plant_id, plant_group_id, technology), feedstock shares (share_<type>
    columns — metallic-charge shares for BOF/EAF, iron-ore shares for BF/DRI, NaN
    where not applicable), a unit_production_cost component breakdown (top-level
    columns first, then fine-grained columns prefixed by their parent — see
    TOP_LEVEL_COST_COLUMNS / *_FINE_GRAINED_COLUMNS above), and per-tonne CO2e
    columns (CO2_*_per_t — see EMISSIONS_PER_TONNE_COLUMNS above for the important
    caveat: plant-specific by actual feedstock mix, but the per-tonne FACTOR for
    each metallic-charge type is a flat global lookup, not traced to the specific
    upstream plant that supplied it). If `feedstock_co2_per_t` is provided, adds
    CO2_feedstock_per_t (embodied CO2 of purchased metallic charge, traced to the
    actual upstream furnace group(s) via compute_feedstock_co2_per_tonne) and
    CO2_total_per_t (= CO2_direct_per_t + CO2_indirect_per_t + CO2_feedstock_per_t).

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
    identifier_columns = [
        c for c in ["iso3", "plant_id", "plant_group_id", "technology", IMPUTED_FROM_COLUMN] if c in year_df.columns
    ]
    top_level_source_columns = [c for c in TOP_LEVEL_COST_COLUMNS.values() if c in year_df.columns]
    emissions_source_columns = [c for c in EMISSIONS_PER_TONNE_COLUMNS.values() if c in year_df.columns]
    production_column = ["production"] if "production" in year_df.columns else []
    upstream_columns = [
        c for c in [MODEL_COST_COLUMN, *UPSTREAM_COST_COLUMNS, UPSTREAM_TOTAL_COLUMN] if c in year_df.columns
    ]
    scalar_columns = list(
        dict.fromkeys(
            identifier_columns
            + top_level_source_columns
            + emissions_source_columns
            + production_column
            + upstream_columns
        )
    )
    scalars = year_df.groupby("furnace_group_id")[scalar_columns].first()

    result = scalars[identifier_columns].copy()
    if MODEL_COST_COLUMN in scalars.columns:
        # production_cost (from the caller) includes UPSTREAM_total; this is the model's own value.
        result["production_cost_model"] = scalars[MODEL_COST_COLUMN]
    for label in [*UPSTREAM_COST_COLUMNS, UPSTREAM_TOTAL_COLUMN]:
        if label in scalars.columns:
            result[label] = scalars[label]
    for label, csv_col in TOP_LEVEL_COST_COLUMNS.items():
        if csv_col in scalars.columns:
            result[label] = scalars[csv_col]

    if "production" in scalars.columns:
        # production <= 0 (idle FGs) or missing -> NaN, not a divide-by-zero inf/crash.
        safe_production = scalars["production"].where(scalars["production"] > 0)
        for label, csv_col in EMISSIONS_PER_TONNE_COLUMNS.items():
            if csv_col in scalars.columns:
                result[label] = scalars[csv_col] / safe_production

    if feedstock_co2_per_t is not None:
        result["CO2_feedstock_per_t"] = feedstock_co2_per_t.reindex(result.index)
        if "CO2_direct_per_t" in result.columns and "CO2_indirect_per_t" in result.columns:
            # Plain addition: NaN propagates automatically wherever any input is
            # unavailable for that FG -- never a misleadingly-incomplete total.
            result["CO2_total_per_t"] = (
                result["CO2_direct_per_t"] + result["CO2_indirect_per_t"] + result["CO2_feedstock_per_t"]
            )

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
    plotter: SteelPlotter,
    geo_df: pd.DataFrame,
    product_type: str,
    year: int,
    filename: str,
    feedstock_co2_per_t: pd.Series | None = None,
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

    enrichment = build_furnace_group_enrichment(geo_df, year, feedstock_co2_per_t=feedstock_co2_per_t)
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
    feedstock_co2_per_t: pd.Series | None = None,
) -> list[Path]:
    """One standalone supply-curve chart per unique value of `geo_column`
    (e.g. 'country' or 'region') present in `subset_df` — colored by technology
    within that single geography. Skips geographies with no rows for `product_type`.

    Each chart's CSV export is enriched with plant identifiers, feedstock shares,
    a unit-cost-component breakdown, and CO2 intensity (see
    build_furnace_group_enrichment) — written by this function directly rather
    than via plot_supply_curve's own (much narrower) CSV export.

    `feedstock_co2_per_t` should be computed ONCE against the FULL unfiltered
    dataframe (see compute_feedstock_co2_per_tonne) and passed in here, since a
    furnace group's upstream supplier can be located in a different geography
    than this single-geography `subset_df` -- narrowing before that computation
    would silently drop valid cross-border suppliers.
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
            _write_enriched_csv(plotter, geo_df, product_type, year, filename, feedstock_co2_per_t=feedstock_co2_per_t)
    return written


def main(
    csv_path: str,
    output_dir: str | None = None,
    mapping_csv_path: str | None = str(DEFAULT_MAPPING_CSV),
    years: list[int] | None = None,
    utilisation: float | None = None,
    min_utilisation: float | None = None,
) -> None:
    """`output_dir` defaults to the post-processed CSV's own directory, so
    `cost_curves/` lands as a sibling of `post_processed_<timestamp>.csv` inside
    that simulation run's own output folder (e.g. next to its `TM/`/`plots/`/
    `data/` subfolders) rather than a separate fixed location. Pass an explicit
    `output_dir` to redirect elsewhere.

    `years` defaults to the run's last year only.

    `utilisation`: if given, fixed costs (FOPEX, debt repayment -- own and upstream) are
    spread over that fixed utilisation instead of the simulated one (see
    rescale_fixed_costs_to_utilisation), and the default output_dir becomes
    `fixed_utilisation_<u>/` next to the CSV so the as-simulated curves are not overwritten.

    `min_utilisation`: like `utilisation`, but only furnace groups below it are moved up to it;
    idle furnace groups are added at it with assumed non-fixed costs (impute_idle_furnace_groups).
    Default output_dir: `min_utilisation_<u>/`.
    """
    if utilisation is not None and min_utilisation is not None:
        raise ValueError("Pass either utilisation or min_utilisation, not both")
    output_df = pd.read_csv(csv_path)
    if output_dir is None:
        output_dir = str(Path(csv_path).resolve().parent)
        if utilisation is not None:
            output_dir = str(Path(output_dir) / f"fixed_utilisation_{utilisation:g}")
        elif min_utilisation is not None:
            output_dir = str(Path(output_dir) / f"min_utilisation_{min_utilisation:g}")
    plot_paths = PlotPaths(plots_dir=Path(output_dir))
    plotter = SteelPlotter(config=PlotConfig(), plot_paths=plot_paths)

    if not years:
        years = [int(output_df["year"].max())]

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

    for year in years:
        # TM/steel_trade_allocations_<year>.csv is a sibling of post_processed_*.csv
        # inside the same sim_<timestamp>/ folder. Both feedstock CO2 and upstream
        # costs are computed ONCE per year against the FULL unfiltered output_df
        # (never a geography-filtered subset -- suppliers can be cross-border).
        # Missing/unreadable file -> graceful degradation: CO2 columns omitted and
        # steel costs left at the model's own (non-integrated) values.
        feedstock_co2_per_t: pd.Series | None = None
        base_df = output_df
        if utilisation is not None:
            base_df = rescale_fixed_costs_to_utilisation(output_df, year, utilisation)
        elif min_utilisation is not None:
            base_df = rescale_fixed_costs_to_utilisation(output_df, year, min_utilisation, floor_only=True)
        year_df = base_df
        tm_path = Path(csv_path).resolve().parent / "TM" / f"steel_trade_allocations_{year}.csv"
        if tm_path.is_file():
            try:
                tm_df = pd.read_csv(tm_path)
                feedstock_co2_per_t = compute_feedstock_co2_per_tonne(output_df, tm_df, year)
                upstream = compute_upstream_fixed_costs_per_tonne(base_df, tm_df, year)
                year_df = apply_upstream_fixed_costs(base_df, upstream, year)
            except Exception as exc:
                print(f"Could not use TM allocations from {tm_path}: {exc}")
                feedstock_co2_per_t = None
                year_df = base_df
        else:
            print(
                f"No TM allocations file at {tm_path}; CO2_feedstock_per_t/CO2_total_per_t omitted and "
                "upstream ironmaking FOPEX/debt/credits NOT added to steel costs."
            )
        if min_utilisation is not None:
            year_df = impute_idle_furnace_groups(year_df, year, min_utilisation)

        for product_type in ("steel", "iron"):
            for label, build_subset in subsets.items():
                subset_df = build_subset(year_df, year)
                if subset_df.empty:
                    print(f"No {label} data for {product_type} in {year}; skipping.")
                    continue
                for geo_column in geo_columns:
                    written = plot_per_geography(
                        plotter,
                        subset_df,
                        product_type,
                        year,
                        geo_column,
                        label,
                        feedstock_co2_per_t=feedstock_co2_per_t,
                    )
                    print(f"Wrote {len(written)} {label}/{geo_column} charts for {product_type} {year}")


if __name__ == "__main__":
    cli_args = sys.argv[1:]
    cli_years: list[int] | None = None
    cli_utilisation: float | None = None
    cli_min_utilisation: float | None = None
    if "--min-utilisation" in cli_args:
        idx = cli_args.index("--min-utilisation")
        cli_min_utilisation = float(cli_args[idx + 1])
        cli_args = cli_args[:idx] + cli_args[idx + 2 :]
    if "--utilisation" in cli_args:
        idx = cli_args.index("--utilisation")
        cli_utilisation = float(cli_args[idx + 1])
        cli_args = cli_args[:idx] + cli_args[idx + 2 :]
    if "--years" in cli_args:
        idx = cli_args.index("--years")
        cli_years = [int(y) for y in cli_args[idx + 1 :]]
        cli_args = cli_args[:idx]
    if not cli_args:
        print(
            "Usage: python plot_subset_cost_curves.py <post_processed_csv_path> [output_dir] "
            "[region_mapping_csv_path] [--utilisation 0.75 | --min-utilisation 0.75] [--years 2026 2027 ...]\n"
            "  output_dir defaults to the CSV's own directory (cost_curves/ saved next to it).\n"
            "  --years defaults to the run's last year.\n"
            "  --utilisation spreads FOPEX/debt over a fixed utilisation (output in fixed_utilisation_<u>/).\n"
            "  --min-utilisation raises lower utilisation (and idle plants) to it (output in min_utilisation_<u>/)."
        )
        sys.exit(1)
    main(
        cli_args[0],
        cli_args[1] if len(cli_args) > 1 and cli_args[1] else None,
        cli_args[2] if len(cli_args) > 2 else str(DEFAULT_MAPPING_CSV),
        years=cli_years,
        utilisation=cli_utilisation,
        min_utilisation=cli_min_utilisation,
    )
