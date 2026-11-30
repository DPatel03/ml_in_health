"""Score pending programs against BIO's benchmark, chained across all three transitions: the
proposal's mispricing watchlist.

A pending program sits at exactly one stage (Phase 1->2, Phase 2->3, or Phase 3->approval -- it
can't be pending at an earlier stage it already cleared). For that stage we have real trial-design
features, so we use the actual fitted model for it. For stages further out that haven't started yet,
there's no concrete future trial to build features from, so we chain forward using our own model's
area rate for that stage (not a specific prediction, but still *our* data, not BIO's) -- replacing
every BIO number in the cumulative probability of success with the modeled or data-driven equivalent.
BIO's own cumulative is computed the same way, entirely from BIO's own numbers, so the two chains are
an apples-to-apples comparison of "our full pipeline" vs "BIO's full pipeline."

Refits each stage's model on every labeled program for that transition (train + test combined, since
there's no more held-out evaluation to protect), recalibrates on the most recent labeled years, then
scores pending programs and ranks them by how far our cumulative PoS diverges from BIO's.

Only scores pending programs with in_v1_label_set: a resolved drug identity and a US site, the same
bar used everywhere else in this project. Of the 9,537 pending Phase 2 -> 3 programs, only 1,901
clear that bar -- the rest have an unreliable drug identity and would mostly look like failures for
linking reasons, not real ones (LABEL_RULES.md #7). Phase 1->2 and Phase 3->approval have their own,
smaller pending pools.

Usage:
    python3 build_watchlist.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline

from build_model import (HERE, TRANSITIONS, NUMERIC, CATEGORICAL, RECENT_TRAIN_YEAR,
                          make_model, load_bio_area_rates, load_bio_flat_rate, load_genetic_evidence,
                          build_sponsor_pool)

LOGIT = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
# what still has to happen, in order, after a program clears a given stage
DOWNSTREAM = {"phase1_to_phase2": ["phase2_to_phase3", "phase3_to_approval"],
              "phase2_to_phase3": ["phase3_to_approval"],
              "phase3_to_approval": []}


def sponsor_rate_asof(history: pd.DataFrame, targets: pd.DataFrame) -> np.ndarray:
    """Same rule as build_model.sponsor_track_record, but scoped to score a separate target set:
    for each target row, that sponsor's label rate among history rows known before its entry_date."""
    known_date = history.next_date.where(
        history.label == 1, history.entry_date + pd.to_timedelta(history.window_years * 365.25, unit="D"))
    by_sponsor: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for sponsor, idx in history.groupby("lead_sponsor_name").indices.items():
        order = np.argsort(known_date.iloc[idx].to_numpy())
        by_sponsor[sponsor] = (known_date.iloc[idx].to_numpy()[order],
                                np.cumsum(history.label.iloc[idx].to_numpy()[order]))

    out = np.full(len(targets), np.nan)
    for i, (sponsor, entry) in enumerate(zip(targets.lead_sponsor_name, targets.entry_date)):
        if sponsor not in by_sponsor:
            continue
        known_sorted, cum_labels = by_sponsor[sponsor]
        n_known = np.searchsorted(known_sorted, np.datetime64(entry), side="left")
        if n_known > 0:
            out[i] = cum_labels[n_known - 1] / n_known
    return out


def build_pending_features(features: pd.DataFrame, transitions: pd.DataFrame, transition: str,
                            genetic_evidence: pd.Series | None = None) -> pd.DataFrame:
    t = transitions[(transitions.transition == transition) & (transitions.outcome == "pending")
                     & transitions.in_v1_label_set].copy()
    df = t.merge(features, left_on="entry_nct_id", right_on="nct_id", how="inner")
    df["has_us_site"] = df.has_us_site.astype(float)
    df["genetic_evidence_score"] = df.drug_id.map(genetic_evidence) if genetic_evidence is not None else np.nan
    return df


def fit_final_model(labeled: pd.DataFrame, transition: str, model_kind: str = "lightgbm") -> Pipeline:
    model = make_model(model_kind, transition)
    model.fit(labeled[NUMERIC + CATEGORICAL], labeled.label)
    return model


def fit_calibrator(model: Pipeline, labeled: pd.DataFrame) -> LogisticRegression:
    oof = cross_val_predict(clone(model), labeled[NUMERIC + CATEGORICAL], labeled.label,
                             cv=5, method="predict_proba")[:, 1]
    recent = (labeled.entry_date.dt.year >= RECENT_TRAIN_YEAR).to_numpy()
    return LogisticRegression().fit(LOGIT(oof[recent]).reshape(-1, 1), labeled.label.to_numpy()[recent])


def chain_forward(stage: str, disease_area: pd.Series, area_rates: dict[str, pd.Series],
                   flat_rates: dict[str, float]) -> np.ndarray:
    """Product of each downstream stage's area rate (own or BIO's, whichever `area_rates`/`flat_rates`
    hold), for every row's disease area -- the part of the cumulative PoS beyond the modeled stage."""
    out = np.ones(len(disease_area))
    for s in DOWNSTREAM[stage]:
        out *= disease_area.map(area_rates[s]).fillna(flat_rates[s]).to_numpy()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=Path, default=HERE / "output" / "model" / "trial_design_features.csv")
    p.add_argument("--transitions", type=Path, default=HERE / "output" / "labels" / "transitions.csv")
    p.add_argument("--bio", type=Path, default=HERE / "external" / "bio" / "bio2021_phase_transitions.csv")
    p.add_argument("--genetic-evidence", type=Path,
                    default=HERE / "external" / "opentargets" / "genetic_evidence.csv")
    p.add_argument("--out", type=Path, default=HERE / "output" / "model" / "watchlist_all_transitions.csv")
    p.add_argument("--top", type=int, default=20)
    a = p.parse_args()

    features = pd.read_csv(a.features, parse_dates=["start"])
    transitions = pd.read_csv(a.transitions, parse_dates=["entry_date", "next_date"])
    genetic_evidence = load_genetic_evidence(a.genetic_evidence) if a.genetic_evidence.is_file() else None

    # the same labeled population build_model.py trains and tests on, here combined: no more
    # held-out evaluation to protect once this is the production model for scoring pending programs
    sponsor_pool = build_sponsor_pool(features, transitions, genetic_evidence)

    # pass 1: every transition's own benchmark numbers, needed up front since chaining a program
    # pending at an early stage requires LATER stages' rates too (e.g. Phase 1->2's chain needs
    # Phase 2->3's and Phase 3->approval's)
    labeled_by_transition: dict[str, pd.DataFrame] = {}
    bio_area: dict[str, pd.Series] = {}
    bio_flat: dict[str, float] = {}
    our_area: dict[str, pd.Series] = {}
    label_gap: dict[str, pd.Series] = {}
    for transition in TRANSITIONS:
        labeled = sponsor_pool[sponsor_pool.transition == transition].reset_index(drop=True)
        labeled_by_transition[transition] = labeled
        bio_area[transition] = load_bio_area_rates(a.bio, transition)
        bio_flat[transition] = load_bio_flat_rate(a.bio, transition)
        our_area[transition] = labeled.groupby("disease_area").label.mean()
        # our own full-pool rate runs well below BIO's in exactly the areas Drugs@FDA misses
        # biologics approvals for (README: Phase 3 -> approval gap) -- flag those so a "mispricing"
        # isn't read as a market signal when it's really our own known label gap. Left as NaN (not
        # 0) wherever BIO has no rate to compare against (e.g. "Unknown") -- no comparison means we
        # can't vouch for it, which should default to unreliable, not to "no gap found."
        label_gap[transition] = our_area[transition] - bio_area[transition]
    our_flat = {t: labeled_by_transition[t].label.mean() for t in TRANSITIONS}

    # pass 2: fit each stage's model and score its pending programs, chaining forward with pass 1's
    # rates for whatever comes after
    stage_tables: list[pd.DataFrame] = []
    for transition in TRANSITIONS:
        labeled = labeled_by_transition[transition]
        print(f"{transition}: labeled programs (train+test combined): {len(labeled):,}")

        model = fit_final_model(labeled, transition)
        calibrator = fit_calibrator(model, labeled)

        pending = build_pending_features(features, transitions, transition, genetic_evidence)
        pending["sponsor_track_record"] = sponsor_rate_asof(sponsor_pool, pending)
        print(f"  pending programs scored: {len(pending):,}")

        raw_proba = model.predict_proba(pending[NUMERIC + CATEGORICAL])[:, 1]
        stage_proba = calibrator.predict_proba(LOGIT(raw_proba).reshape(-1, 1))[:, 1]
        stage_bio = pending.disease_area.map(bio_area[transition]).fillna(bio_flat[transition]).to_numpy()

        our_rest = chain_forward(transition, pending.disease_area, our_area, our_flat)
        bio_rest = chain_forward(transition, pending.disease_area, bio_area, bio_flat)

        gap = np.abs(pending.disease_area.map(label_gap[transition]).fillna(np.inf).to_numpy())
        for s in DOWNSTREAM[transition]:
            gap = np.maximum(gap, np.abs(pending.disease_area.map(label_gap[s]).fillna(np.inf).to_numpy()))

        stage_tables.append(pd.DataFrame({
            "pending_at": transition,
            "drug_name": pending.drug_name, "mesh_term": pending.mesh_term, "disease_area": pending.disease_area,
            "entry_date": pending.entry_date.dt.date, "entry_nct_id": pending.entry_nct_id,
            "stage_probability": stage_proba.round(3), "stage_bio_rate": stage_bio.round(3),
            "our_cumulative_pos": (stage_proba * our_rest).round(3),
            "bio_cumulative_pos": (stage_bio * bio_rest).round(3),
            "known_label_gap": gap.round(3),
        }))

    watchlist = pd.concat(stage_tables, ignore_index=True)
    watchlist["divergence"] = (watchlist.our_cumulative_pos - watchlist.bio_cumulative_pos).round(3)
    watchlist["reliable"] = watchlist.known_label_gap <= 0.05
    watchlist = watchlist.reindex(watchlist.divergence.abs().sort_values(ascending=False).index)
    watchlist.to_csv(a.out, index=False)

    print(f"\nwrote {len(watchlist):,} rows -> {a.out}")
    n_unreliable = (~watchlist.reliable).sum()
    print(f"{n_unreliable:,} of those touch a stage where our own labels run >5pp off BIO's rate "
          f"(the Drugs@FDA biologics gap) -- their divergence is likely that gap, not mispricing.\n")

    print(f"Top {a.top} by cumulative-PoS divergence, RELIABLE rows only:")
    reliable = watchlist[watchlist.reliable]
    print(reliable.head(a.top)[["drug_name", "pending_at", "disease_area", "our_cumulative_pos",
                                 "bio_cumulative_pos", "divergence"]].to_string(index=False))


if __name__ == "__main__":
    main()
