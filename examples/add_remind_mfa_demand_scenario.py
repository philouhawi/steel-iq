"""Add a REMIND-MFA steel demand scenario to a copy of the master input Excel.

Reads REMIND-MFA's ``steel_market__manufacturing.csv`` (annual, tonnes, finished steel), converts it to crude
steel demand in kt (``value * crude_factor / 1000``) and appends one row per country to the sheet
"Demand and scrap availability" with ``Scenario = <scenario name>``. Only countries that already have a BAU
demand row are added (matched on ISO3); Country, ISO3, Metric and Unit cells are copied from that BAU row.
Years ``first_year``-2100 are filled with REMIND's annual values; earlier year columns stay empty.

The source workbook is never modified. The new rows are written straight into the sheet's XML inside a copy of
the workbook, and every other part of the file is copied byte for byte: re-saving with openpyxl would drop the
cached values of the workbook's many formula cells, which pandas then reads as empty.

Scrap availability is not touched, so run with ``--demand-scenario <name> --scrap-scenario BAU``.

Usage:
    python examples/add_remind_mfa_demand_scenario.py \
        --remind-csv Q:/ATLAS_raw_data/REMIND_MFA/steel/steel_market__manufacturing.csv \
        --source data_cache/master-input-v3.0.0/master_input.xlsx \
        --output data_cache/custom/master_input_v3.0.0_remind_mfa.xlsx
"""

import argparse
import html
import re
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd
from openpyxl.utils import get_column_letter

DEMAND_SHEET = "Demand and scrap availability"
DEMAND_METRIC = "Crude steel consumption for forming [kt]"
FIRST_YEAR_COLUMN = 1950  # year held by sheet column G
FIRST_YEAR_COLUMN_INDEX = 7
LAST_YEAR = 2100
T_PER_KT = 1000  # tonnes -> kt


def sheet_xml_path(workbook: zipfile.ZipFile, sheet_name: str) -> str:
    """Return the zip member path of a worksheet, looked up by its name."""
    workbook_xml = workbook.read("xl/workbook.xml").decode("utf-8")
    rels_xml = workbook.read("xl/_rels/workbook.xml.rels").decode("utf-8")
    sheet_tag = re.search(rf'<sheet [^>]*name="{re.escape(sheet_name)}"[^>]*/>', workbook_xml)
    if sheet_tag is None:
        raise ValueError(f"Sheet {sheet_name!r} not found in workbook")
    rel_id = re.search(r'r:id="([^"]+)"', sheet_tag.group(0)).group(1)
    target = re.search(rf'<Relationship [^>]*Id="{rel_id}"[^>]*/>', rels_xml).group(0)
    return "xl/" + re.search(r'Target="([^"]+)"', target).group(1).lstrip("/").removeprefix("xl/")


def shared_strings(workbook: zipfile.ZipFile) -> list[str]:
    xml = workbook.read("xl/sharedStrings.xml").decode("utf-8")
    return [html.unescape(re.sub(r"<[^>]+>", "", si)) for si in re.findall(r"<si>(.*?)</si>", xml, flags=re.S)]


def find_cell(row_body: str, column: str) -> re.Match | None:
    return re.search(rf'<c r="{column}\d+"([^>]*?)(?:/>|>(.*?)</c>)', row_body, flags=re.S)


def cell_text(row_body: str, column: str, strings: list[str]) -> str | None:
    match = find_cell(row_body, column)
    if match is None or match.group(2) is None:
        return None
    value = re.search(r"<v>(.*?)</v>", match.group(2))
    if value is None:
        return None
    return strings[int(value.group(1))] if 't="s"' in match.group(1) else value.group(1)


def style_attribute(row_body: str, column: str) -> str:
    match = find_cell(row_body, column)
    style = re.search(r's="(\d+)"', match.group(1)) if match else None
    return f' s="{style.group(1)}"' if style else ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--remind-csv", type=Path, required=True, help="REMIND-MFA steel_market__manufacturing.csv")
    parser.add_argument("--source", type=Path, required=True, help="Master input Excel to copy (left unchanged)")
    parser.add_argument("--output", type=Path, required=True, help="Path of the new copy (must not exist)")
    parser.add_argument("--scenario", default="REMIND-MFA", help="Scenario name of the new rows")
    parser.add_argument(
        "--crude-factor",
        type=float,
        default=1.16,
        help="Finished-to-crude steel factor; 1.16 matches the historical BAU/REMIND ratio (default: %(default)s)",
    )
    parser.add_argument("--first-year", type=int, default=2000, help="First year filled (default: %(default)s)")
    args = parser.parse_args()

    if args.output.exists():
        raise SystemExit(f"{args.output} already exists; refusing to overwrite")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    source = zipfile.ZipFile(args.source)
    sheet_path = sheet_xml_path(source, DEMAND_SHEET)
    strings = shared_strings(source)
    sheet_xml = source.read(sheet_path).decode("utf-8")
    rows = re.findall(r'<row r="(\d+)"[^>]*>(.*?)</row>', sheet_xml, flags=re.S)
    last_row = int(rows[-1][0])
    if args.scenario in {cell_text(body, "D", strings) for _, body in rows}:
        raise SystemExit(f"Scenario {args.scenario!r} already exists in sheet {DEMAND_SHEET!r}")

    bau_rows = [
        (int(number), body)
        for number, body in rows
        if (cell_text(body, "C", strings) or "").strip() == DEMAND_METRIC and cell_text(body, "D", strings) == "BAU"
    ]

    remind = pd.read_csv(args.remind_csv).pivot(index="Region", columns="Time", values="value")
    years = range(args.first_year, LAST_YEAR + 1)
    missing_years = [year for year in years if year not in remind.columns]
    if missing_years:
        raise SystemExit(f"REMIND file lacks years {missing_years[:5]}...")
    year_column = {
        year: get_column_letter(FIRST_YEAR_COLUMN_INDEX + year - FIRST_YEAR_COLUMN)
        for year in range(FIRST_YEAR_COLUMN, LAST_YEAR + 1)
    }
    excel_today = (date.today() - date(1899, 12, 30)).days

    new_rows, added, missing = [], [], []
    row_number = last_row
    for bau_number, body in bau_rows:
        iso3 = cell_text(body, "B", strings)
        if iso3 not in remind.index:
            missing.append(iso3)
            continue
        row_number += 1
        demand_kt = remind.loc[iso3, list(years)].astype(float) * args.crude_factor / T_PER_KT
        copied = [
            re.sub(rf'r="([A-Z]+){bau_number}"', rf'r="\g<1>{row_number}"', find_cell(body, column).group(0))
            for column in "ABCE"
        ]
        year_style = style_attribute(body, year_column[2025])
        cells = copied[:3] + [
            f'<c r="D{row_number}" t="inlineStr"><is><t>{html.escape(args.scenario)}</t></is></c>',
            copied[3],
            f'<c r="F{row_number}"{style_attribute(body, "F")}><v>{excel_today}</v></c>',
        ]
        cells += [
            f'<c r="{year_column[year]}{row_number}"{year_style}><v>{float(value)!r}</v></c>'
            for year, value in demand_kt.items()
        ]
        new_rows.append(f'<row r="{row_number}" spans="1:157">{"".join(cells)}</row>')
        added.append({"row": row_number, "iso3": iso3, **demand_kt.to_dict()})

    last_column = year_column[LAST_YEAR]
    new_xml = sheet_xml.replace("</sheetData>", "".join(new_rows) + "</sheetData>", 1)
    for tag in ("dimension", "autoFilter"):
        new_xml = re.sub(
            rf'(<{tag} ref="A1:){last_column}{last_row}"', rf'\g<1>{last_column}{row_number}"', new_xml, count=1
        )

    with zipfile.ZipFile(args.output, "w") as target:
        for info in source.infolist():
            data = new_xml.encode("utf-8") if info.filename == sheet_path else source.read(info.filename)
            target.writestr(info, data, compress_type=info.compress_type)
    pd.DataFrame(added).to_csv(args.output.with_suffix(".added_rows.csv"), index=False)

    print(f"BAU demand rows: {len(bau_rows)}, added: {len(added)}, missing in REMIND: {missing}")
    print(f"Written {args.output}")


if __name__ == "__main__":
    main()
