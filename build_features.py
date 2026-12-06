"""Pulls one feature row per trial out of the raw AACT export: masking, allocation, enrollment,
sponsor, site counts, primary endpoint type and biomarker-selected eligibility. Scoped to the same
trials as the label pipeline (industry-sponsored, interventional, Phase 1-3, with a start date) so
everything joins cleanly later.

Usage:
    python3 build_features.py --aact aact_export.zip        # extracted folder, Deep's layout
    python3 build_features.py --aact aact_export.zip.zip     # or the zip itself, unextracted
"""
from __future__ import annotations

import argparse
import csv
import re
import zipfile
from pathlib import Path

import pandas as pd

from label_pipeline.aact import PHASE_LEVEL, started_trials

HERE = Path(__file__).resolve().parent
_READ = dict(sep="|", dtype=str, quoting=csv.QUOTE_NONE, on_bad_lines="skip")

# Primary-endpoint buckets from design_outcomes.measure text. First match wins.
_ENDPOINT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("survival", re.compile(
        r"\b(overall survival|\bos\b|progression[- ]free|pfs|disease[- ]free|\bdfs\b|"
        r"event[- ]free|\befs\b|relapse[- ]free|time to progression|\bttp\b)\b")),
    ("response", re.compile(
        r"\b(objective response|\borr\b|overall response|complete response|\bcr\b|"
        r"partial response|\bpr\b|response rate|remission rate|pathologic complete)\b")),
    ("safety", re.compile(
        r"\b(adverse|safety|tolerab|toxicity|dose[- ]limiting|\bmtd\b|maximum tolerated|"
        r"dose escalation|dose finding)\b")),
]
# Matched against the inclusion section only: exclusion lists ("positive for HIV", "known BRCA mutation")
# describe who is kept out, not a selected population.
_BIOMARKER_ELIGIBILITY = re.compile(
    r"(?<![\w-])(?:biomarkers?|mutat(?:ion|ions|ed|ant|ants)|pd-?l1|her-?2|braf|[kn]ras|alk|ros1|ntrk\d?|"
    r"msi(?:-h\w*)?|dmmr|mismatch repair|brca[12]?|hla-a|hormone receptor|(?:er|pr)\+|receptor[- ]positive|"
    r"overexpress\w*|companion diagnostic|ihc|ngs|molecular(?:ly)? (?:defined|selected|confirmed))(?!\w)",
    re.I,
)
# Case-sensitive: lowercase-e "eGFR" is the kidney-function lab cutoff found in most eligibility lists.
_EGFR_GENE = re.compile(r"(?<![\w-])EGFR(?!\w)(?!\s*(?:[<>=≤≥]|of\b|\())")
_EXCLUSION_HEADER = re.compile(r"\bexclusion(?:\s+criteria)?\s*:", re.I)
_EXCLUSION_WORDS = re.compile(r"\bexclusion\s+criteria\b", re.I)
_OPTIONAL_MARKER = re.compile(
    r"\b(?:not required|not mandatory|optional|regardless of|irrespective of|with or without)\b", re.I
)


def read_table(aact_path: Path, name: str, usecols: list[str]) -> pd.DataFrame:
    if aact_path.is_dir():
        return pd.read_csv(aact_path / f"{name}.txt", usecols=usecols, **_READ)
    with zipfile.ZipFile(aact_path) as z, z.open(f"{name}.txt") as f:
        return pd.read_csv(f, usecols=usecols, **_READ)


def classify_endpoint(measure: str) -> str:
    """Map one primary-outcome measure string to survival / response / safety / other."""
    text = str(measure or "").lower()
    if not text.strip():
        return "other"
    for label, pattern in _ENDPOINT_PATTERNS:
        if pattern.search(text):
            return label
    return "other"


def primary_endpoint_types(aact_path: Path, nct_ids: set[str]) -> pd.Series:
    """One endpoint type per trial from its primary design_outcomes rows (priority: survival > response > safety > other)."""
    priority = {"survival": 0, "response": 1, "safety": 2, "other": 3}
    best: dict[str, str] = {}
    for chunk in _iter_design_outcomes(aact_path):
        prim = chunk[chunk.nct_id.isin(nct_ids) & chunk.outcome_type.fillna("").str.upper().eq("PRIMARY")]
        for nct_id, measure in zip(prim.nct_id, prim.measure.fillna("")):
            label = classify_endpoint(measure)
            if nct_id not in best or priority[label] < priority[best[nct_id]]:
                best[nct_id] = label
    return pd.Series(best, name="primary_endpoint_type")


def _iter_design_outcomes(aact_path: Path):
    if aact_path.is_dir():
        yield from pd.read_csv(aact_path / "design_outcomes.txt", usecols=["nct_id", "outcome_type", "measure"],
                               chunksize=200_000, **_READ)
        return
    with zipfile.ZipFile(aact_path) as z, z.open("design_outcomes.txt") as f:
        yield from pd.read_csv(f, usecols=["nct_id", "outcome_type", "measure"], chunksize=200_000, **_READ)


def is_biomarker_selected(criteria: str) -> bool:
    """True if the inclusion criteria select patients on a molecular / biomarker characteristic."""
    inclusion = _EXCLUSION_WORDS.split(str(criteria or ""), maxsplit=1)[0]
    inclusion = _EXCLUSION_HEADER.split(inclusion, maxsplit=1)[0]
    # A mention is only a heuristic. Ignore clauses explicitly allowing unselected patients.
    # Keep negative biomarker requirements: HER2-negative is still a selected population.
    # AACT encodes line breaks as "~" in its text exports, so it separates clauses like a newline;
    # without it, an optional-marker bullet suppresses a genuine requirement in a merged neighbor.
    for clause in re.split(r"[\n;.~]|\bbut\b", inclusion):
        if _OPTIONAL_MARKER.search(clause):
            continue
        if _BIOMARKER_ELIGIBILITY.search(clause) or _EGFR_GENE.search(clause):
            return True
    return False


def biomarker_selected_flags(aact_path: Path, nct_ids: set[str]) -> pd.Series:
    """1 if inclusion criteria mention molecular / biomarker selection; else 0."""
    flags: dict[str, float] = {nct: 0.0 for nct in nct_ids}
    for chunk in _iter_eligibilities(aact_path):
        sub = chunk[chunk.nct_id.isin(nct_ids)]
        for nct_id, criteria in zip(sub.nct_id, sub.criteria.fillna("")):
            if is_biomarker_selected(criteria):
                flags[nct_id] = 1.0
    return pd.Series(flags, name="biomarker_selected")


def _iter_eligibilities(aact_path: Path):
    if aact_path.is_dir():
        yield from pd.read_csv(aact_path / "eligibilities.txt", usecols=["nct_id", "criteria"],
                               chunksize=100_000, **_READ)
        return
    with zipfile.ZipFile(aact_path) as z, z.open("eligibilities.txt") as f:
        yield from pd.read_csv(f, usecols=["nct_id", "criteria"], chunksize=100_000, **_READ)


def build(aact_path: Path) -> pd.DataFrame:
    studies = read_table(aact_path, "studies", ["nct_id", "study_type", "phase", "start_date", "enrollment",
                                                 "enrollment_type", "number_of_arms", "overall_status",
                                                 "study_first_submitted_date"])
    studies, _ = started_trials(studies)
    sponsors = read_table(aact_path, "sponsors", ["nct_id", "agency_class", "lead_or_collaborator", "name"])
    lead = sponsors[sponsors.lead_or_collaborator == "lead"]
    industry_ids = set(lead[lead.agency_class == "INDUSTRY"].nct_id)
    lead_name = lead.drop_duplicates("nct_id").set_index("nct_id").name.rename("lead_sponsor_name")

    trials = studies[(studies.study_type == "INTERVENTIONAL") & studies.phase.isin(PHASE_LEVEL)
                      & studies.nct_id.isin(industry_ids) & studies.start.notna()].copy()
    trials["level"] = trials.phase.map(PHASE_LEVEL)
    ids = set(trials.nct_id)
    print(f"trials in scope: {len(trials):,}")

    designs = read_table(aact_path, "designs", ["nct_id", "allocation", "intervention_model", "masking",
                                                 "primary_purpose"])
    designs = designs[designs.nct_id.isin(ids)].drop_duplicates("nct_id").set_index("nct_id")

    facilities = read_table(aact_path, "facilities", ["nct_id", "country"])
    facilities = facilities[facilities.nct_id.isin(ids)]
    num_facilities = facilities.groupby("nct_id").size().rename("num_facilities")
    has_us_site = (facilities[facilities.country == "United States"].groupby("nct_id").size() > 0)
    has_us_site = has_us_site.reindex(trials.nct_id.unique(), fill_value=False).rename("has_us_site")

    countries = read_table(aact_path, "countries", ["nct_id", "name", "removed"])
    countries = countries[countries.nct_id.isin(ids) & (countries.removed != "t")]
    num_countries = countries.groupby("nct_id").name.nunique().rename("num_countries")

    print("classifying primary endpoints...")
    endpoint = primary_endpoint_types(aact_path, ids)
    print("scanning eligibility for biomarker selection...")
    biomarker = biomarker_selected_flags(aact_path, ids)

    out = (trials.set_index("nct_id")[["phase", "level", "start", "study_first_submitted_date", "enrollment",
                                       "enrollment_type", "number_of_arms"]]
           .join(designs, how="left")
           .join(num_facilities, how="left")
           .join(num_countries, how="left")
           .join(has_us_site, how="left")
           .join(lead_name, how="left")
           .join(endpoint, how="left")
           .join(biomarker, how="left")
           .reset_index())
    out["enrollment"] = pd.to_numeric(out.enrollment, errors="coerce")
    # ACTUAL enrollment is only known once the trial is over, so it leaks the outcome -- keep ESTIMATED only
    out["enrollment"] = out.enrollment.where(out.enrollment_type == "ESTIMATED")
    out["number_of_arms"] = pd.to_numeric(out.number_of_arms, errors="coerce")
    out["num_facilities"] = out.num_facilities.fillna(0).astype(int)
    out["num_countries"] = out.num_countries.fillna(0).astype(int)
    out["has_us_site"] = out.has_us_site.fillna(False)
    out["primary_endpoint_type"] = out.primary_endpoint_type.fillna("other")
    out["biomarker_selected"] = out.biomarker_selected.fillna(0.0)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--aact", type=Path, default=HERE / "aact_export.zip")
    p.add_argument("--out", type=Path, default=HERE / "output" / "model" / "trial_design_features.csv")
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df = build(a.aact)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df):,} rows x {len(df.columns)} cols -> {a.out}")
    print(df.primary_endpoint_type.value_counts().to_string())
    print(f"biomarker_selected rate: {df.biomarker_selected.mean():.3f}")
    print(df.head(3).to_string())


if __name__ == "__main__":
    main()
