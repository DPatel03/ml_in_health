"""Score pending programs against BIO's benchmark: the proposal's mispricing watchlist.

Each step's model is refitted on every labeled program (train + test combined, since there's no more
held-out evaluation to protect) and scores the programs pending at that step. Two files are written:

- watchlist_phase2_to_phase3.csv: the Phase 2 -> 3 step alone, against BIO's disease-area rate.
- watchlist_all_transitions.csv: every pending program, chained to approval. The pending step uses the
  fitted model. Later steps have no trial to build features from yet, so they use our own disease-area
  rate. BIO's cumulative figure is built the same way from BIO's numbers. Both multiply step rates as
  if independent.

A drug can be pending at more than one step (for example in two disease areas), so rows are
drug-at-a-step, not unique drugs.

Only scores pending programs with in_v1_label_set and no recorded next step: a resolved drug identity, a
US site, and a therapeutic primary purpose -- the same bar used everywhere else (LABEL_RULES.md #7).

Usage:
    python3 build_watchlist.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from build_model import (HERE, FEATURE_SETS, DEFAULT_TRIAL_DRUGS, attach_proposal_features,
                         build_sponsor_pool, default_kind, drug_modality, drug_trial_history,
                         fit_block, join_trial_features, load_bio_rates, log_odds, sponsor_track_record)
from label_pipeline.labels import TRANSITIONS

TRANSITION = TRANSITIONS[1]
# what still has to happen, in order, after a program clears a given step
DOWNSTREAM = {t: TRANSITIONS[i + 1:] for i, t in enumerate(TRANSITIONS)}
MAX_LABEL_GAP = 0.05


def build_pending_features(features: pd.DataFrame, transitions: pd.DataFrame,
                           transition: str = TRANSITION) -> pd.DataFrame:
    eligible = ((transitions.transition == transition) & (transitions.outcome == "pending")
                & transitions.in_v1_label_set & transitions.next_date.isna())
    return join_trial_features(features, transitions[eligible])


def score_pending(labeled: pd.DataFrame, pending: pd.DataFrame, transition: str, numeric: list[str],
                  categorical: list[str]) -> np.ndarray:
    """Fit the same pooled model shape build_model.py evaluates and score one step's pending
    programs: all labeled transitions train together with a transition feature, and the step gets
    its own guarded recalibration (labeled spans train+test -- no held-out evaluation remains)."""
    if pending.empty:
        return np.array([])
    model, calibrator, columns = fit_block(labeled, transition, default_kind(transition),
                                           numeric, categorical + ["transition"], "pooled")
    raw = model.predict_proba(pending[columns])[:, 1]
    return calibrator.predict_proba(log_odds(raw))[:, 1]


def chain_forward(stage: str, disease_area: pd.Series, area_rates: dict[str, pd.Series],
                  flat_rates: dict[str, float]) -> np.ndarray:
    """Product of each later step's disease-area rate: the cumulative PoS beyond the modeled step."""
    out = np.ones(len(disease_area))
    for s in DOWNSTREAM[stage]:
        out *= disease_area.map(area_rates[s]).fillna(flat_rates[s]).to_numpy()
    return out


def max_label_gap(stage: str, disease_area: pd.Series, gaps: dict[str, pd.Series]) -> np.ndarray:
    """Largest |our rate - BIO rate| over the step and every later one. NaN if any lacks a BIO rate."""
    return np.max([disease_area.map(gaps[s]).abs().to_numpy(dtype=float) for s in (stage, *DOWNSTREAM[stage])], axis=0)


def stage_watchlist(pending: pd.DataFrame, proba: np.ndarray, bio_area: pd.Series, bio_flat: float,
                    gap: pd.Series) -> pd.DataFrame:
    """One step on its own, against BIO's rate for that step."""
    out = pd.DataFrame({
        "drug_id": pending.drug_id, "drug_name": pending.drug_name, "mesh_term": pending.mesh_term,
        "disease_area": pending.disease_area, "entry_date": pending.entry_date.dt.date,
        "entry_nct_id": pending.entry_nct_id, "our_probability": proba.round(3),
        "bio_area_rate": pending.disease_area.map(bio_area).fillna(bio_flat).round(3).to_numpy(),
        "bio_flat_rate": bio_flat,
    })
    out["divergence_vs_area"] = (out.our_probability - out.bio_area_rate).round(3)
    out["divergence_vs_flat"] = (out.our_probability - bio_flat).round(3)
    label_gap = out.disease_area.map(gap)
    out["known_label_gap"] = label_gap.round(3)
    out["reliable"] = label_gap.abs() <= MAX_LABEL_GAP
    return out.reindex(out.divergence_vs_area.abs().sort_values(ascending=False).index)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=Path, default=HERE / "output" / "model" / "trial_design_features.csv")
    p.add_argument("--transitions", type=Path, default=HERE / "output" / "labels" / "transitions.csv")
    p.add_argument("--bio", type=Path, default=HERE / "external" / "bio" / "bio2021_phase_transitions.csv")
    p.add_argument("--genetic-evidence", type=Path, help="optional retrospective genetic scores")
    p.add_argument("--orphan", type=Path, default=HERE / "external" / "fda_orphan" / "orphan_designations.csv")
    p.add_argument("--trial-drugs", type=Path, default=DEFAULT_TRIAL_DRUGS)
    p.add_argument("--out-dir", type=Path, default=HERE / "output" / "model")
    p.add_argument("--feature-set", choices=sorted(FEATURE_SETS), default="safe",
                   help="same meaning as in build_model.py; safe is the evaluated default")
    p.add_argument("--top", type=int, default=20)
    a = p.parse_args()

    features = pd.read_csv(a.features, parse_dates=["start"], low_memory=False)
    transitions = pd.read_csv(a.transitions, parse_dates=["entry_date", "next_date"], low_memory=False)
    trial_drugs = pd.read_csv(a.trial_drugs)
    history = drug_trial_history(features, trial_drugs)
    modality = drug_modality(trial_drugs)
    sponsor_pool = build_sponsor_pool(features, transitions, orphan_csv=a.orphan, history=history,
                                      modality=modality)
    base_numeric, categorical = FEATURE_SETS[a.feature_set]
    numeric, scores = list(base_numeric), None
    if a.genetic_evidence:
        scores = pd.read_csv(a.genetic_evidence).set_index("drug_id").genetic_evidence_score
        numeric.append("genetic_evidence_score")
        sponsor_pool["genetic_evidence_score"] = sponsor_pool.drug_id.map(scores)

    # every step's rates first: an early-stage program's chain needs the later steps' rates too
    labeled, bio_area, bio_flat, our_area, our_flat, gaps = {}, {}, {}, {}, {}, {}
    for t in TRANSITIONS:
        labeled[t] = sponsor_pool[sponsor_pool.transition == t].copy()
        bio_flat[t], bio_area[t] = load_bio_rates(a.bio, t)
        our_area[t] = labeled[t].groupby("disease_area").label.mean()
        our_flat[t] = labeled[t].label.mean()
        gaps[t] = our_area[t] - bio_area[t]

    a.out_dir.mkdir(parents=True, exist_ok=True)
    tables = []
    for t in TRANSITIONS:
        pending = build_pending_features(features, transitions, t)
        pending = attach_proposal_features(pending, history, orphan_csv=a.orphan)
        pending["sponsor_track_record"] = sponsor_track_record(sponsor_pool, targets=pending)
        pending["has_sponsor_history"] = pending.sponsor_track_record.notna().astype(float)
        pending["is_biological"] = pending.drug_id.map(modality).fillna(0.0)
        if scores is not None:
            pending["genetic_evidence_score"] = pending.drug_id.map(scores)
        proba = score_pending(sponsor_pool, pending, t, numeric, categorical)
        print(f"{t}: scored {len(pending)} unresolved programs using {len(labeled[t])} labeled programs.")
        if t == TRANSITION:
            stage_watchlist(pending, proba, bio_area[t], bio_flat[t], gaps[t]).to_csv(
                a.out_dir / "watchlist_phase2_to_phase3.csv", index=False)

        area = pending.disease_area
        stage_bio = area.map(bio_area[t]).fillna(bio_flat[t]).to_numpy()
        gap = max_label_gap(t, area, gaps)
        tables.append(pd.DataFrame({
            "pending_at": t, "drug_id": pending.drug_id, "drug_name": pending.drug_name,
            "mesh_term": pending.mesh_term, "disease_area": area,
            "entry_date": pending.entry_date.dt.date, "entry_nct_id": pending.entry_nct_id,
            "stage_probability": proba.round(3), "stage_bio_rate": stage_bio.round(3),
            "our_cumulative_pos": (proba * chain_forward(t, area, our_area, our_flat)).round(3),
            "bio_cumulative_pos": (stage_bio * chain_forward(t, area, bio_area, bio_flat)).round(3),
            "known_label_gap": gap.round(3), "reliable": gap <= MAX_LABEL_GAP,
        }))

    watchlist = pd.concat(tables, ignore_index=True)
    watchlist["divergence"] = (watchlist.our_cumulative_pos - watchlist.bio_cumulative_pos).round(3)
    watchlist = watchlist.reindex(watchlist.divergence.abs().sort_values(ascending=False).index)
    out = a.out_dir / "watchlist_all_transitions.csv"
    watchlist.to_csv(out, index=False)
    print(f"\nwrote {len(watchlist):,} rows -> {out}")
    print(f"{(~watchlist.reliable).sum():,} rows touch a step that lacks an area benchmark or exceeds the "
          f"{MAX_LABEL_GAP:.0%} label-gap threshold.")
    print(f"Top {a.top} by cumulative divergence, RELIABLE rows only:")
    print(watchlist[watchlist.reliable].head(a.top)[
        ["drug_name", "pending_at", "disease_area", "our_cumulative_pos", "bio_cumulative_pos",
         "divergence"]].to_string(index=False))


if __name__ == "__main__":
    main()
