"""Convert an AACT Parquet mirror into the pipe-delimited .txt layout the pipeline reads.

AACT's own dated pipe-file archives have moved behind an account wall; the scriptogre/biomedical-data
GitHub releases mirror each monthly export as zstd-compressed Parquet. This script rebuilds the
subset of tables the label and feature pipelines read, as aact_export.zip/<table>.txt.

The pipeline reads with sep='|', quoting=QUOTE_NONE, so every row must be one line with no literal
pipes or double quotes. Embedded newlines become '; ' (the biomarker parser splits clauses on
[\\n;.], so clause structure survives), pipes become '/', double quotes become apostrophes.

Usage:
    python3 convert_aact_parquet.py --src aact_parquet --dst aact_export.zip
Requires pyarrow (pyarrow==17.0.0 is the last series compatible with the pinned numpy 1.26).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TABLES = ["studies", "sponsors", "facilities", "designs", "interventions",
          "design_group_interventions", "design_groups", "intervention_other_names",
          "browse_conditions", "countries", "design_outcomes", "eligibilities"]


def sanitize(series: pd.Series) -> pd.Series:
    return (series.str.replace("\r\n", "; ", regex=False)
                  .str.replace("\n", "; ", regex=False)
                  .str.replace("\r", "; ", regex=False)
                  .str.replace("|", "/", regex=False)
                  .str.replace('"', "'", regex=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", type=Path, default=HERE / "aact_parquet", help="folder of <table>.parquet files")
    p.add_argument("--dst", type=Path, default=HERE / "aact_export.zip", help="output folder of <table>.txt files")
    p.add_argument("--force", action="store_true", help="rewrite tables that already exist")
    a = p.parse_args()
    a.dst.mkdir(exist_ok=True)
    for table in TABLES:
        out = a.dst / f"{table}.txt"
        if out.exists() and not a.force:
            print(f"skip {table} (exists)")
            continue
        df = pd.read_parquet(a.src / f"{table}.parquet")
        for col in df.columns:
            if df[col].dtype == object:
                mask = df[col].notna()
                df.loc[mask, col] = sanitize(df.loc[mask, col].astype(str))
        df.to_csv(out, sep="|", index=False)
        print(f"{table}: {len(df):,} rows -> {out.name}")


if __name__ == "__main__":
    main()
