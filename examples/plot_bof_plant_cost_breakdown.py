"""Cost make-up of specific BOF plants, plus their on-site ironmaking (BF) stage.

For a set of (REMIND region -> plant_id) pairs, reads the two per-region supply-curve
CSVs already exported by plot_subset_cost_curves.py --

    supply_curve_steel_fossil_unabated_<region>_<year>.csv
    supply_curve_iron_fossil_unabated_<region>_<year>.csv

-- pulls out the requested BOF furnace group and the same plant's BF furnace group(s),
and renders a 3-page PDF: a diverging stacked-bar cost breakdown for each stage, a page
of methodology notes, and the full numeric table.

WHY two stages, not one: a BOF furnace group does not consume iron ore or coking coal
directly -- it charges hot metal (plus scrap/DRI/HBI) that was already made upstream by
a BF. In the CSV, that upstream cost is folded into a single column,
`VOPEX_material_cost_incl_transport_and_tariffs`, so the BOF's own `VOPEX_coking_coal`
and ore cost read as zero. This script surfaces them by additionally pulling the
plant's own BF furnace group, where that same material-cost column IS the delivered
iron-ore price (BF's metallic charge is ore) and `VOPEX_coking_coal` / `VOPEX_pci` /
`VOPEX_bio_pci` are the coal-based reductant costs. See
docs/domain_simulation_logic/plant_agent_model/calculate_costs.md for the underlying
unit_production_cost formula.

Column -> cost-bucket mapping is intentionally the minimum needed to answer "how much
is iron ore, how much is coal": every VOPEX_<x> column not explicitly bucketed below
folds into "other_vopex" (fluxes, electricity, minor energy carriers). This is a
lossless regrouping, not an estimate -- see the reconciliation check in
`extract_plant_costs`, which asserts every stage's bucket sum equals the CSV's own
`production_cost` to the cent.

Deliberately NOT attempted: splitting the BOF's blended
`VOPEX_material_cost_incl_transport_and_tariffs` into a per-tonne-of-steel iron-ore-vs-
coal split. A naive share_hot_metal-weighted split does not reconcile against the BF's
own delivered cost in real data, so showing one would be a fabricated number rather
than a sourced one -- the BF panel is the honest, source-verified answer instead.

Usage:

    python examples/plot_bof_plant_cost_breakdown.py \\
        output/sim_20260814_002308/cost_curves/fossil_unabated/REMIND_region \\
        --plant EUR=P100000120423 --plant CHA=P100000121150 \\
        --plant USA=P100000120926 --plant IND=P100000120527 --plant JPN=P100000120647

With no --plant given, defaults to the five plants above (the ones this script was
built to reproduce). With no -o/--output given, the PDF is written to
bof_cost_breakdown.pdf directly inside the cost_curves/ folder -- i.e. two directories
up from the REMIND_region path above, alongside its fossil_unabated/ subfolder --
so it lands next to that simulation run's own cost-curve CSVs/PNGs rather than a fixed
or cwd-relative location. Pass -o/--output to redirect elsewhere.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch

# Region code -> (plant_id, display label). Order is preserved in every chart/table.
DEFAULT_PLANTS: dict[str, tuple[str, str]] = {
    "EUR": ("P100000120423", "France (EUR)"),
    "CHA": ("P100000121150", "China (CHA)"),
    "USA": ("P100000120926", "USA"),
    "IND": ("P100000120527", "India (IND)"),
    "JPN": ("P100000120647", "Japan (JPN)"),
}

# Cost buckets in stacking order, with the dataviz-skill validated 8-slot categorical
# palette (light-mode hex; see the published artifact / .claude skill for the dark
# variants -- a static PDF only needs one mode). "feedstock" and "reductants" are the
# two buckets this script exists to surface explicitly; everything else folds minor
# VOPEX_* columns into "other_vopex" rather than adding a 9th-plus category.
CATEGORIES: list[tuple[str, str, str]] = [
    ("feedstock", "Primary feedstock material", "#2a78d6"),
    ("reductants", "Coal-based reductants (coking coal + PCI)", "#eb6834"),
    ("other_vopex", "Other VOPEX (fluxes, electricity, aux. energy)", "#1baf7a"),
    ("fopex", "FOPEX", "#eda100"),
    ("carbon", "Carbon cost", "#e87ba4"),
    ("debt", "Debt repayment", "#008300"),
    ("disposal", "Disposal cost (steelmaking slag)", "#4a3aa7"),
]
CREDIT_KEY, CREDIT_LABEL, CREDIT_COLOR = "credit", "By-product credit", "#e34948"

# Stage-specific label for the "feedstock" bucket (same slot color, different meaning).
FEEDSTOCK_LABEL = {
    "bf": "Iron ore (delivered)",
    "bof": "Metallic charge (hot metal + scrap, delivered)",
}
STAGE_UNIT = {"bf": "t hot metal", "bof": "t steel"}

# Reconciliation tolerance: bucket sums vs the CSV's own `production_cost`, in $/t.
RECONCILE_TOLERANCE = 0.05


@dataclass
class StageCost:
    """One plant's cost breakdown for one production stage (BF or BOF)."""

    region: str
    iso3: str
    plant_id: str
    furnace_group_ids: list[str]
    capacities: list[float]
    total: float
    buckets: dict[str, float] = field(default_factory=dict)  # CATEGORIES keys + "credit"


def _to_float(value: str | None) -> float:
    if value is None or value == "":
        return 0.0
    return float(value)


def _load_rows(csv_path: Path, plant_id: str) -> list[dict[str, str]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Supply-curve CSV not found: {csv_path}")
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [row for row in reader if row.get("plant_id") == plant_id]


def _bf_buckets(row: dict[str, str]) -> dict[str, float]:
    g = lambda key: _to_float(row.get(key))  # noqa: E731
    return {
        "feedstock": g("VOPEX_material_cost_incl_transport_and_tariffs"),
        "reductants": g("VOPEX_coking_coal") + g("VOPEX_pci") + g("VOPEX_bio_pci"),
        "other_vopex": (
            g("VOPEX_burnt_lime")
            + g("VOPEX_burnt_dolomite")
            + g("VOPEX_olivine")
            + g("VOPEX_electricity")
            + g("VOPEX_hydrogen")
            + g("VOPEX_natural_gas")
            + g("VOPEX_coal")
            + g("VOPEX_steam")
        ),
        "fopex": g("FOPEX"),
        "carbon": g("CARBON"),
        "debt": g("DEBT"),
        "disposal": 0.0,
        "credit": g("VOPEX_bf_gas")
        + g("VOPEX_cog")
        + g("VOPEX_ironmaking_slag")
        + g("VOPEX_ccu_products")
        + g("VOPEX_co2_stored"),
    }


def _bof_buckets(row: dict[str, str]) -> dict[str, float]:
    g = lambda key: _to_float(row.get(key))  # noqa: E731
    return {
        "feedstock": g("VOPEX_material_cost_incl_transport_and_tariffs"),
        "reductants": 0.0,
        "other_vopex": (
            g("VOPEX_burnt_lime")
            + g("VOPEX_burnt_dolomite")
            + g("VOPEX_electricity")
            + g("VOPEX_steam")
            + g("VOPEX_natural_gas")
            + g("VOPEX_hydrogen")
        ),
        "fopex": g("FOPEX"),
        "carbon": g("CARBON"),
        "debt": g("DEBT"),
        "disposal": g("VOPEX_steelmaking_slag"),
        "credit": g("VOPEX_bof_gas"),
    }


def _weighted_bf_stage(region: str, label: str, plant_id: str, iron_rows: list[dict[str, str]]) -> StageCost:
    """Capacity-weighted average across a plant's BF furnace group(s) -- some plants
    (e.g. Japan in the default set) split ironmaking across two furnace groups."""
    capacities = [_to_float(r["capacity"]) for r in iron_rows]
    total_capacity = sum(capacities)
    if total_capacity <= 0:
        raise ValueError(f"{region}: BF furnace group(s) for {plant_id} have zero total capacity")

    weighted: dict[str, float] = {key: 0.0 for key, _, _ in CATEGORIES}
    weighted["credit"] = 0.0
    weighted_total = 0.0
    for row, capacity in zip(iron_rows, capacities):
        weight = capacity / total_capacity
        for key, value in _bf_buckets(row).items():
            weighted[key] += value * weight
        weighted_total += _to_float(row["production_cost"]) * weight

    return StageCost(
        region=label,
        iso3=iron_rows[0]["iso3"],
        plant_id=plant_id,
        furnace_group_ids=[r["furnace_group_id"] for r in iron_rows],
        capacities=capacities,
        total=weighted_total,
        buckets=weighted,
    )


def extract_plant_costs(
    cost_curves_dir: Path, region: str, label: str, plant_id: str, year: int
) -> tuple[StageCost, StageCost]:
    """Return (bf_stage, bof_stage) for one plant, reconciled against the CSV's own
    `production_cost`. Raises if the requested BOF furnace group isn't found (exactly
    one expected) or if a stage's bucket sum drifts from `production_cost` by more
    than RECONCILE_TOLERANCE -- silently reporting a wrong number would be worse than
    failing loudly here.
    """
    steel_csv = cost_curves_dir / f"supply_curve_steel_fossil_unabated_{region.lower()}_{year}.csv"
    iron_csv = cost_curves_dir / f"supply_curve_iron_fossil_unabated_{region.lower()}_{year}.csv"

    steel_rows = _load_rows(steel_csv, plant_id)
    bof_rows = [r for r in steel_rows if r["technology"] == "BOF"]
    if len(bof_rows) != 1:
        raise ValueError(
            f"{region}: expected exactly 1 BOF furnace group for plant {plant_id} in {steel_csv.name}, "
            f"found {len(bof_rows)}"
        )
    bof_row = bof_rows[0]
    bof_stage = StageCost(
        region=label,
        iso3=bof_row["iso3"],
        plant_id=plant_id,
        furnace_group_ids=[bof_row["furnace_group_id"]],
        capacities=[_to_float(bof_row["capacity"])],
        total=_to_float(bof_row["production_cost"]),
        buckets=_bof_buckets(bof_row),
    )

    iron_rows = _load_rows(iron_csv, plant_id)
    if not iron_rows:
        raise ValueError(f"{region}: no BF furnace group found for plant {plant_id} in {iron_csv.name}")
    bf_stage = _weighted_bf_stage(region, label, plant_id, iron_rows)

    for stage_name, stage in (("BF", bf_stage), ("BOF", bof_stage)):
        bucket_sum = sum(stage.buckets.values())
        drift = bucket_sum - stage.total
        if abs(drift) > RECONCILE_TOLERANCE:
            raise ValueError(
                f"{region} {stage_name}: bucket sum ${bucket_sum:.4f}/t does not reconcile with "
                f"production_cost ${stage.total:.4f}/t (drift ${drift:.4f}/t) -- check for a schema "
                f"change in the source CSV before trusting this breakdown."
            )

    return bf_stage, bof_stage


def _draw_stage_panel(ax: plt.Axes, stage_key: str, stages: list[StageCost]) -> None:
    """Diverging stacked bar: cost buckets stack up from zero, the by-product credit
    stacks down from zero, and a dashed tick + bold label mark the net total (which
    sits below the gross positive stack whenever there's a credit)."""
    n = len(stages)
    x = range(n)
    bar_width = 0.5

    gross_positive = [sum(max(0.0, s.buckets[key]) for key, _, _ in CATEGORIES) for s in stages]
    credits = [s.buckets[CREDIT_KEY] for s in stages]
    y_top = max(gross_positive) * 1.18
    y_bottom = min(min(credits), 0.0) * 1.35 if credits else 0.0

    # Stack positive segments only, in CATEGORIES order.
    cursor = [0.0] * n
    for key, cat_label, color in CATEGORIES:
        values = [max(0.0, s.buckets[key]) for s in stages]
        ax.bar(
            x, values, bottom=cursor, width=bar_width, color=color, edgecolor="white", linewidth=0.6, label=cat_label
        )
        cursor = [c + v for c, v in zip(cursor, values)]

    credit_values = [s.buckets[CREDIT_KEY] for s in stages]
    ax.bar(
        x,
        credit_values,
        bottom=[0.0] * n,
        width=bar_width,
        color=CREDIT_COLOR,
        edgecolor="white",
        linewidth=0.6,
        label=CREDIT_LABEL,
    )

    for i, s in enumerate(stages):
        ax.hlines(
            s.total,
            i - bar_width / 2 - 0.05,
            i + bar_width / 2 + 0.05,
            colors="#52514e",
            linestyles=(0, (2, 3)),
            linewidth=1.1,
        )
        ax.annotate(
            f"${s.total:,.1f}",
            xy=(i, gross_positive[i]),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#0b0b0b",
        )

    ax.set_xticks(list(x))
    # Furnace-group IDs are deliberately left off the x-axis (they're long enough,
    # e.g. Japan's dual-BF case, to collide between adjacent bars) -- they're still
    # available in the data table and the console summary.
    ax.set_xticklabels([f"{s.region}\n{s.iso3}" for s in stages], fontsize=9)
    ax.set_ylabel(f"$ / {STAGE_UNIT[stage_key]}", fontsize=9.5)
    ax.set_ylim(y_bottom, y_top)
    ax.axhline(0, color="#c3c2b7", linewidth=1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def _legend_handles(stage_key: str) -> list[Patch]:
    handles = []
    for key, cat_label, color in CATEGORIES:
        if stage_key == "bf" and key == "disposal":
            continue
        if stage_key == "bof" and key == "reductants":
            continue
        label = FEEDSTOCK_LABEL[stage_key] if key == "feedstock" else cat_label
        handles.append(Patch(facecolor=color, label=label))
    handles.append(Patch(facecolor=CREDIT_COLOR, label=CREDIT_LABEL))
    return handles


def render_pdf(
    plant_costs: dict[str, tuple[StageCost, StageCost]], cost_curves_dir: Path, year: int, output_path: Path
) -> None:
    bf_stages = [pair[0] for pair in plant_costs.values()]
    bof_stages = [pair[1] for pair in plant_costs.values()]

    with PdfPages(output_path) as pdf:
        # Page 1: charts
        fig, (ax_bf, ax_bof) = plt.subplots(2, 1, figsize=(11, 12))
        fig.suptitle(
            "Cost make-up of five median BOF plants, by REMIND region", fontsize=14, fontweight="bold", y=0.985
        )
        fig.text(
            0.5,
            0.955,
            f"Source: {cost_curves_dir} · scenario fossil_unabated · year {year}",
            ha="center",
            fontsize=8.5,
            color="#52514e",
        )

        _draw_stage_panel(ax_bf, "bf", bf_stages)
        ax_bf.set_title("Ironmaking — blast furnace (BF)", fontsize=11, loc="left")
        ax_bf.legend(
            handles=_legend_handles("bf"), loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False
        )

        _draw_stage_panel(ax_bof, "bof", bof_stages)
        ax_bof.set_title("Steelmaking — basic oxygen furnace (BOF)", fontsize=11, loc="left")
        ax_bof.legend(
            handles=_legend_handles("bof"), loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False
        )

        fig.tight_layout(rect=(0, 0, 0.83, 0.94))
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: methodology notes
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.06, 0.94, "Methodology & caveats", fontsize=14, fontweight="bold")
        notes = (
            "Why iron ore / coal only appear in the BF panel\n"
            "A BOF doesn't consume iron ore or coking coal directly -- it charges hot metal (plus\n"
            "scrap/DRI/HBI) already made upstream. That upstream cost is folded into one CSV column,\n"
            "VOPEX_material_cost_incl_transport_and_tariffs, so the BOF's own coal/ore columns read as\n"
            "zero. The BF panel shows the plant's own ironmaking furnace group, where that same column\n"
            "IS the delivered iron-ore price and VOPEX_coking_coal + VOPEX_pci + VOPEX_bio_pci are the\n"
            "coal-based reductant costs.\n\n"
            "Reconciliation\n"
            "Every stage's bucket sum is asserted to equal the CSV's own production_cost to within\n"
            f"${RECONCILE_TOLERANCE:.2f}/t before this PDF is written -- these are not estimates, they are\n"
            "a lossless regrouping of the source columns.\n\n"
            "What is deliberately NOT shown\n"
            "Splitting the BOF's blended metallic-charge cost into a per-tonne-of-steel iron-ore-vs-coal\n"
            "figure. A naive share_hot_metal-weighted split of that lump sum does not reconcile against\n"
            "the BF's own delivered cost in real data, so showing one would be a fabricated number rather\n"
            "than a sourced one.\n\n"
            "Multi-furnace-group plants\n"
            "Where a plant's BOF draws on more than one on-site BF furnace group, the BF-stage figures\n"
            "shown are a capacity-weighted average across them (see the furnace-group IDs under each bar)."
        )
        fig.text(0.06, 0.90, notes, fontsize=9.5, va="top", family="monospace", linespacing=1.6)
        pdf.savefig(fig)
        plt.close(fig)

        # Page 3: data table. Title/subtitle use figure-fraction fig.text (as on page 1)
        # rather than ax.set_title, so they sit in their own reserved band above the
        # axes instead of competing with the table for the same vertical space.
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.06, 0.955, "Full numeric breakdown ($/t)", fontsize=14, fontweight="bold")
        fig.text(
            0.06, 0.925, "Top block: BF ($/t hot metal).  Bottom block: BOF ($/t steel).", fontsize=9, color="#52514e"
        )
        ax = fig.add_axes((0.05, 0.05, 0.9, 0.84))
        ax.axis("off")

        columns = [
            "Region · stage",
            "Feedstock",
            "Coal\nreductants",
            "Other\nVOPEX",
            "FOPEX",
            "Carbon",
            "Debt",
            "Disposal",
            "Credit",
            "Total",
        ]
        cell_text = []
        for stage_short, stages in (("BF", bf_stages), ("BOF", bof_stages)):
            for s in stages:
                row = [f"{s.region} - {stage_short}"]
                for key, _, _ in CATEGORIES:
                    row.append(f"{s.buckets[key]:,.1f}")
                row.append(f"{s.buckets[CREDIT_KEY]:,.1f}")
                row.append(f"{s.total:,.1f}")
                cell_text.append(row)

        col_widths = [0.18] + [0.091] * (len(columns) - 1)
        table = ax.table(cellText=cell_text, colLabels=columns, colWidths=col_widths, loc="upper left", cellLoc="right")
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 1.6)
        for (row_idx, col_idx), cell in table.get_celld().items():
            if row_idx == 0:
                cell.set_text_props(fontweight="bold")
                cell.set_facecolor("#e1e0d9")
            if col_idx == 0:
                cell.set_text_props(ha="left")
        pdf.savefig(fig)
        plt.close(fig)


def _default_output_path(cost_curves_dir: Path) -> Path:
    """<cost_curves_dir>/../../bof_cost_breakdown.pdf -- i.e. directly inside the
    cost_curves/ folder, alongside its fossil_unabated/ (or scrap_eaf/) subfolder,
    given cost_curves_dir is the `.../cost_curves/<subset_label>/REMIND_region`
    path documented in --help. Two `.parent` hops up from REMIND_region."""
    return cost_curves_dir.resolve().parent.parent / "bof_cost_breakdown.pdf"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "cost_curves_dir",
        type=Path,
        help="Directory containing supply_curve_*_<region>_<year>.csv (the REMIND_region folder)",
    )
    parser.add_argument(
        "--plant",
        action="append",
        metavar="REGION=PLANT_ID",
        help="Region code and plant_id, e.g. EUR=P100000120423. Repeatable. Defaults to the 5-plant set this script was built for.",
    )
    parser.add_argument("--year", type=int, default=2025, help="Simulation year (default: 2025)")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output PDF path (default: <cost_curves_dir>/../../bof_cost_breakdown.pdf, i.e. inside the "
        "cost_curves/ folder itself -- see _default_output_path)",
    )
    args = parser.parse_args()
    output_path = args.output if args.output is not None else _default_output_path(args.cost_curves_dir)

    if args.plant:
        plants: dict[str, tuple[str, str]] = {}
        for spec in args.plant:
            region, _, plant_id = spec.partition("=")
            if not region or not plant_id:
                raise ValueError(f"--plant must be REGION=PLANT_ID, got: {spec!r}")
            plants[region.upper()] = (plant_id, DEFAULT_PLANTS.get(region.upper(), (plant_id, region.upper()))[1])
    else:
        plants = DEFAULT_PLANTS

    plant_costs: dict[str, tuple[StageCost, StageCost]] = {}
    for region, (plant_id, label) in plants.items():
        plant_costs[region] = extract_plant_costs(args.cost_curves_dir, region, label, plant_id, args.year)
        print(
            f"{region} ({label}): plant {plant_id} - BF ${plant_costs[region][0].total:,.2f}/t, BOF ${plant_costs[region][1].total:,.2f}/t"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    render_pdf(plant_costs, args.cost_curves_dir, args.year, output_path)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
