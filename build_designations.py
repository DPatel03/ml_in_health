"""FDA orphan-drug designations as a regulatory-designation feature.

Downloads the OOPD public listing (when requested), caches a cleaned CSV, and exposes helpers that
flag a program only when the designation date is strictly before that program's phase entry.

Fast Track / Breakthrough Therapy are not published as a historical open table tied to drugs, so
orphan designation is the structured regulatory signal this project can use without leakage.

Usage:
    python3 build_designations.py --fetch
    python3 build_designations.py          # rebuild CSV from a previously fetched OOPD export
"""
from __future__ import annotations

import argparse
import re
from io import StringIO
from pathlib import Path

import pandas as pd

from label_pipeline.names import name_keys

HERE = Path(__file__).resolve().parent
DEFAULT_RAW = HERE / "external" / "fda_orphan" / "orphan_raw.xls"
DEFAULT_OUT = HERE / "external" / "fda_orphan" / "orphan_designations.csv"
OOPD_FORM = "https://www.accessdata.fda.gov/scripts/opdlisting/oopd/index.cfm"
OOPD_RESULTS = "https://www.accessdata.fda.gov/scripts/opdlisting/oopd/OOPD_Results.cfm"

_ACTIVE = re.compile(r"designated", re.I)
_WITHDRAWN = re.compile(r"withdrawn|revoked", re.I)


def fetch_oopd(raw_path: Path) -> Path:
    """POST the OOPD search form for the full designation list (HTML table served as Excel)."""
    import httpx

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=120.0, headers={"User-Agent": "ml-in-health/1.0"}) as client:
        client.get(OOPD_FORM)
        response = client.post(OOPD_RESULTS, data={
            "Product_name": "",
            "sponsor_name": "",
            "Designation": "",
            "Designation_Start_Date": "01/01/1983",
            "Designation_End_Date": "12/31/2099",
            "Search_param": "All designations",
            "Output_Format": "Excel",
            "Sort_order": "Generic name",
            "RecordsPerPage": "25",
            "newSearch": "true",
        })
        response.raise_for_status()
        raw_path.write_bytes(response.content)
    return raw_path


def parse_oopd_export(raw_path: Path) -> pd.DataFrame:
    html = raw_path.read_text(encoding="utf-8", errors="replace")
    table = pd.read_html(StringIO(html))[0]
    out = pd.DataFrame({
        "generic_name": table["Generic Name"],
        "trade_name": table.get("Trade Name"),
        "designation_date": pd.to_datetime(table["Date Designated"], errors="coerce"),
        "withdrawn_date": pd.to_datetime(table.get("Date Designation Withdrawn or Revoked"), errors="coerce"),
        "status": table["Orphan Designation Status"].astype(str),
        "indication": table.get("Orphan Designation"),
    })
    out = out[out.designation_date.notna() & out.status.str.contains(_ACTIVE)].copy()
    return out.reset_index(drop=True)


def designation_key_index(designations: pd.DataFrame) -> dict[str, pd.Timestamp]:
    """name_key -> earliest still-active designation date."""
    earliest: dict[str, pd.Timestamp] = {}
    for row in designations.itertuples(index=False):
        names = [row.generic_name]
        if isinstance(row.trade_name, str) and row.trade_name.strip():
            names.append(row.trade_name)
        for name in names:
            for key in name_keys(name):
                prev = earliest.get(key)
                if prev is None or row.designation_date < prev:
                    earliest[key] = row.designation_date
    return earliest


def orphan_at_entry(drug_names: pd.Series, entry_dates: pd.Series,
                    designations: pd.DataFrame) -> pd.Series:
    """1 if any name key for the drug has an orphan designation dated before entry."""
    # Each designation has its own validity interval. A withdrawn indication must not
    # cancel a different active designation for the same drug.
    intervals: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] = {}
    for row in designations.itertuples(index=False):
        if pd.isna(row.designation_date):
            continue
        for name in [row.generic_name, row.trade_name]:
            if isinstance(name, str) and name.strip():
                for key in name_keys(name):
                    intervals.setdefault(key, []).append((row.designation_date, row.withdrawn_date))
    flags = []
    for name, entry in zip(drug_names.fillna(""), entry_dates):
        hit = any(start < entry and (pd.isna(end) or entry < end)
                  for key in name_keys(str(name)) for start, end in intervals.get(key, []))
        flags.append(float(hit))
    return pd.Series(flags, index=drug_names.index, name="has_orphan_designation")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fetch", action="store_true", help="download the current OOPD listing")
    p.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = p.parse_args()
    if a.fetch or not a.raw.is_file():
        print(f"fetching OOPD designations -> {a.raw}")
        fetch_oopd(a.raw)
    designations = parse_oopd_export(a.raw)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    designations.to_csv(a.out, index=False)
    print(f"wrote {len(designations):,} designation rows -> {a.out}")
    print(designations.status.value_counts().to_string())


if __name__ == "__main__":
    main()
