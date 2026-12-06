"""Illustrative rNPV: swap BIO's Phase 2 -> 3 rate for our model's, on real pending programs.

rNPV = P(Phase 2 -> 3) x P(Phase 3 -> approval) x V, where V is a hypothetical discounted value if
approved -- the same number in both scenarios, so the comparison isolates exactly what swapping the
Phase 2 -> 3 estimate does. P(Phase 3 -> approval) also stays BIO's own disease-area rate in both
scenarios to isolate the effect of changing the Phase 2 estimate.

The "chained" columns instead replace every BIO step with our own (model for Phase 2 -> 3, our
disease-area rate for Phase 3 -> approval), from watchlist_all_transitions.csv. "chain reliable" is
False where our rate for either step is more than five points from BIO's.

V is not a real valuation of these companies -- we have no revenue or pipeline data to ground one --
it is a single illustrative number so the output reads as a dollar swing, not just a ratio.

Usage:
    python3 build_rnpv.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ILLUSTRATIVE_VALUE_IF_APPROVED = 1_000  # $M, hypothetical, same for every program and both scenarios

# real pending programs from our own reliable watchlist -- one model>BIO, one model<BIO
EXAMPLES = ["palbociclib", "envafolimab"]


def phase3_to_approval_rates(bio_path: Path) -> pd.Series:
    bio = pd.read_csv(bio_path)
    p3 = bio[bio.transition == "phase3_to_nda"].set_index("disease_area").success_rate
    nda = bio[bio.transition == "nda_to_approval"].set_index("disease_area").success_rate
    return p3 * nda


def main() -> None:
    watchlist = pd.read_csv(HERE / "output" / "model" / "watchlist_phase2_to_phase3.csv")
    chained = pd.read_csv(HERE / "output" / "model" / "watchlist_all_transitions.csv")
    chained = chained[chained.pending_at == "phase2_to_phase3"]
    features = pd.read_csv(HERE / "output" / "model" / "trial_design_features.csv")
    watchlist = watchlist.merge(features[["nct_id", "lead_sponsor_name"]],
                                 left_on="entry_nct_id", right_on="nct_id", how="left")
    p3_rates = phase3_to_approval_rates(HERE / "external" / "bio" / "bio2021_phase_transitions.csv")

    reliable = watchlist[watchlist.reliable]
    rows = []
    for drug in EXAMPLES:
        matches = reliable[reliable.drug_name == drug]
        if matches.empty:
            raise SystemExit(f"example drug {drug!r} not in reliable watchlist -- pick a new EXAMPLES entry")
        r = matches.loc[matches.divergence_vs_area.abs().idxmax()]
        p3 = p3_rates[r.disease_area]
        bio_cumulative = r.bio_area_rate * p3
        our_cumulative = r.our_probability * p3
        c = chained[(chained.drug_id == r.drug_id) & (chained.disease_area == r.disease_area)
                    & (chained.entry_nct_id == r.entry_nct_id)].iloc[0]
        rows.append({
            "drug": r.drug_name, "sponsor": r.lead_sponsor_name, "disease_area": r.disease_area,
            "BIO P(Phase2->3)": r.bio_area_rate, "Our P(Phase2->3)": r.our_probability,
            "P(Phase3->approval), BIO (held constant)": round(p3, 6),
            "BIO cumulative PoS": round(bio_cumulative, 3), "Our cumulative PoS": round(our_cumulative, 3),
            "BIO rNPV ($M)": round(bio_cumulative * ILLUSTRATIVE_VALUE_IF_APPROVED, 1),
            "Our rNPV ($M)": round(our_cumulative * ILLUSTRATIVE_VALUE_IF_APPROVED, 1),
            "rNPV change": f"{(our_cumulative / bio_cumulative - 1):+.1%}",
            "Our chained PoS": c.our_cumulative_pos,
            "Our chained rNPV ($M)": round(c.our_cumulative_pos * ILLUSTRATIVE_VALUE_IF_APPROVED, 1),
            "chained rNPV change": f"{(c.our_cumulative_pos / bio_cumulative - 1):+.1%}",
            "chain reliable": bool(c.reliable),
        })

    out = pd.DataFrame(rows)
    out.to_csv(HERE / "output" / "model" / "rnpv_illustration.csv", index=False)
    print(f"Illustrative value if approved: ${ILLUSTRATIVE_VALUE_IF_APPROVED}M (hypothetical, same both scenarios)\n")
    for row in rows:
        print(f"{row['drug']} ({row['sponsor']}, {row['disease_area']}):")
        print(f"  BIO:  P2->3 {row['BIO P(Phase2->3)']:.1%} x P3->approval {row['P(Phase3->approval), BIO (held constant)']:.1%} "
              f"= {row['BIO cumulative PoS']:.1%} cumulative -> rNPV ${row['BIO rNPV ($M)']}M")
        print(f"  Ours: P2->3 {row['Our P(Phase2->3)']:.1%} x P3->approval {row['P(Phase3->approval), BIO (held constant)']:.1%} "
              f"= {row['Our cumulative PoS']:.1%} cumulative -> rNPV ${row['Our rNPV ($M)']}M")
        print(f"  Change: {row['rNPV change']}")
        print(f"  Chained (all our own rates): {row['Our chained PoS']:.1%} -> rNPV ${row['Our chained rNPV ($M)']}M, "
              f"{row['chained rNPV change']} (reliable: {row['chain reliable']})\n")
    print(f"wrote {HERE / 'output' / 'model' / 'rnpv_illustration.csv'}")


if __name__ == "__main__":
    main()
