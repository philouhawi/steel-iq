"""Compare the master input's BAU scrap availability with REMIND-MFA scrap flows.

Uses the historic years (2000-2023) as the link: for each REMIND-MFA scrap CSV, it reports the BAU/REMIND
ratio (median and 10-90% range over countries and years), the correlation of the log values after scaling by
the median ratio, and world totals. The CSV with the highest correlation is taken as REMIND's closest
equivalent of BAU's "Total available scrap", and a per-country table for it is written to ``--output``.

Usage:
    python examples/compare_scrap_with_remind_mfa.py \
        --master-excel data_cache/master-input-v3.0.0/master_input.xlsx \
        --remind-dir Q:/ATLAS_raw_data/REMIND_MFA/steel \
        --output output/demand_break_analysis/scrap_bau_vs_remind_mfa.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SHEET = "Demand and scrap availability"
SCRAP_METRIC = "Total available scrap"
REMIND_FILES = [
    "eol_management__scrap_market",
    "scrap_market__scrap_pool",
    "scrap_pool__excess_scrap",
    "scrap_pool__steel_production_scrap_based",
]
YEARS = list(range(2000, 2031))
HISTORIC_YEARS = list(range(2000, 2024))
MIN_SCRAP_MT = 0.5  # countries below this 2023 BAU scrap volume are left out of the fit
KT_TO_MT = 1 / 1000
T_TO_MT = 1 / 1e6
SHOW = ["CHN", "USA", "JPN", "DEU", "RUS", "KOR", "ITA", "IND", "TUR", "BRA", "FRA", "GBR", "ESP", "POL", "CZE", "VNM"]


def read_bau_scrap(master_excel: Path) -> pd.DataFrame:
    sheet = pd.read_excel(master_excel, sheet_name=SHEET)
    sheet.columns = [int(c) if str(c).isdigit() else c for c in sheet.columns]
    scrap = sheet[(sheet["Metric"].str.strip() == SCRAP_METRIC) & (sheet["Scenario"] == "BAU")]
    units = scrap["Unit"].unique()
    if list(units) != ["kt"]:
        raise ValueError(f"Expected BAU scrap in kt, found {units}")
    return scrap.set_index("ISO-3 code")[YEARS].apply(pd.to_numeric, errors="coerce") * KT_TO_MT


def read_remind(remind_dir: Path, name: str) -> pd.DataFrame:
    flows = pd.read_csv(remind_dir / f"{name}.csv")
    return flows.groupby(["Region", "Time"])["value"].sum().unstack()[YEARS] * T_TO_MT


def fit(bau: pd.DataFrame, remind: pd.DataFrame) -> dict[str, float]:
    countries = bau.index[bau[2023] >= MIN_SCRAP_MT]
    b, r = bau.loc[countries, HISTORIC_YEARS], remind.reindex(countries)[HISTORIC_YEARS]
    ratio = (b / r).replace([np.inf, -np.inf], np.nan).stack()
    median_ratio = ratio.median()
    log_bau = np.log(b.stack().clip(lower=1e-3))
    log_remind = np.log((r * median_ratio).stack().clip(lower=1e-3))
    common = log_bau.index.intersection(log_remind.index)
    return {
        "median_ratio": median_ratio,
        "ratio_p10": ratio.quantile(0.1),
        "ratio_p90": ratio.quantile(0.9),
        "log_corr": np.corrcoef(log_bau[common], log_remind[common])[0, 1],
        "median_abs_dev_after_scaling": (np.exp(np.abs(log_bau[common] - log_remind[common])) - 1).median(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--master-excel", type=Path, required=True)
    parser.add_argument("--remind-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="CSV for the best-matching file's country table")
    args = parser.parse_args()
    pd.set_option("display.width", 250)

    bau = read_bau_scrap(args.master_excel)
    remind = {name: read_remind(args.remind_dir, name) for name in REMIND_FILES}

    world = pd.DataFrame({"BAU": bau.sum()}).join(
        pd.DataFrame({name: flows.reindex(bau.index).sum() for name, flows in remind.items()})
    )
    print("World totals (Mt):")
    print(world.loc[[2000, 2010, 2020, 2023, 2024, 2026, 2030]].round(0).to_string())

    results = pd.DataFrame({name: fit(bau, flows) for name, flows in remind.items()}).T
    results["world_ratio_2010"] = world.loc[2010, "BAU"] / world.loc[2010, REMIND_FILES]
    results["world_ratio_2023"] = world.loc[2023, "BAU"] / world.loc[2023, REMIND_FILES]
    print(f"\nFit on {HISTORIC_YEARS[0]}-{HISTORIC_YEARS[-1]}, countries with BAU scrap >= {MIN_SCRAP_MT} Mt in 2023:")
    print(results.round(3).to_string())

    best = results["log_corr"].idxmax()
    flows = remind[best].reindex(bau.index)
    table = pd.DataFrame(
        {
            f"{source}_{year}": data[year]
            for year in (2020, 2023, 2024, 2026)
            for source, data in (("BAU", bau), ("REMIND", flows))
        }
    )
    for year in (2023, 2024, 2026):
        table[f"ratio_{year}"] = table[f"BAU_{year}"] / table[f"REMIND_{year}"]
    print(f"\nBest match: {best}")
    print(table.loc[[iso3 for iso3 in SHOW if iso3 in table.index]].round(2).to_string())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.round(3).to_csv(args.output)
    print(f"Written {args.output}")


if __name__ == "__main__":
    main()
