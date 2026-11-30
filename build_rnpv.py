"""Illustrative rNPV: swap BIO's cumulative probability of reaching approval for our own, on real
pending programs, now chained across whichever transitions actually stand between a program and
approval (build_watchlist.py already computed that cumulative PoS for every pending program).

rNPV = P(reach approval from here) x V, where V is a hypothetical discounted value if approved --
the same number in both scenarios, so the comparison isolates exactly what swapping the PoS does.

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

# real pending programs from our own watchlist -- picked for large, unambiguous public sponsors so
# there's no risk of mismatching a drug to the wrong company
EXAMPLES = ["spartalizumab", "etentamig"]


def main() -> None:
    watchlist = pd.read_csv(HERE / "output" / "model" / "watchlist_all_transitions.csv")
    features = pd.read_csv(HERE / "output" / "model" / "trial_design_features.csv")
    watchlist = watchlist.merge(features[["nct_id", "lead_sponsor_name"]],
                                 left_on="entry_nct_id", right_on="nct_id", how="left")

    reliable = watchlist[watchlist.reliable]
    rows = []
    for drug in EXAMPLES:
        matches = reliable[reliable.drug_name == drug]
        r = matches.loc[matches.divergence.abs().idxmax()]
        rows.append({
            "drug": r.drug_name, "sponsor": r.lead_sponsor_name, "pending_at": r.pending_at,
            "disease_area": r.disease_area,
            "BIO cumulative PoS": r.bio_cumulative_pos, "Our cumulative PoS": r.our_cumulative_pos,
            "BIO rNPV ($M)": round(r.bio_cumulative_pos * ILLUSTRATIVE_VALUE_IF_APPROVED, 1),
            "Our rNPV ($M)": round(r.our_cumulative_pos * ILLUSTRATIVE_VALUE_IF_APPROVED, 1),
            "rNPV change": f"{(r.our_cumulative_pos / r.bio_cumulative_pos - 1):+.1%}",
        })

    out = pd.DataFrame(rows)
    out.to_csv(HERE / "output" / "model" / "rnpv_illustration.csv", index=False)
    print(f"Illustrative value if approved: ${ILLUSTRATIVE_VALUE_IF_APPROVED}M (hypothetical, same both scenarios)\n")
    for row in rows:
        print(f"{row['drug']} ({row['sponsor']}, pending at {row['pending_at']}, {row['disease_area']}):")
        print(f"  BIO's full path to approval:  {row['BIO cumulative PoS']:.1%} -> rNPV ${row['BIO rNPV ($M)']}M")
        print(f"  Our full path to approval:    {row['Our cumulative PoS']:.1%} -> rNPV ${row['Our rNPV ($M)']}M")
        print(f"  Change: {row['rNPV change']}\n")
    print(f"wrote {HERE / 'output' / 'model' / 'rnpv_illustration.csv'}")


if __name__ == "__main__":
    main()
