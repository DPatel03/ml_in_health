# Clinical Trial Success Prediction — Project Summary

## Goal

Test whether trial-specific probability estimates improve on fixed BIO industry rates for Phase 1 → 2, Phase 2 → 3, and Phase 3 → FDA approval. Use the estimates to rank pending programs and illustrate how changing probabilities changes hypothetical valuation.

## Implementation

AACT trial records are joined with ChEMBL drug identities and Drugs@FDA approval records. Eligible programs receive five-year transition labels, or seven years for approval. Separate LightGBM models use trial design, disease area, sponsor history, endpoint and biomarker heuristics, dated orphan designations, and recorded prior-phase history. Logistic regression provides an interpretable comparison.

Training outcomes must have fully closed before 2016. Within each transition, a drug cannot occur in both training and testing. Calibration uses grouped out-of-fold training predictions; uncertainty uses bootstrap samples of whole drugs.

## Reproduced results

Lower Brier scores are better. Confidence intervals describe model minus BIO error; an interval crossing zero does not establish an improvement.

| Transition | LightGBM | Logistic | BIO by area | Difference, 95% interval |
|---|---:|---:|---:|---|
| phase1_to_phase2 | 0.2552 | 0.2930 | 0.2456 | +0.0096 [+0.0011, +0.0182] |
| phase2_to_phase3 | 0.1742 | 0.1811 | 0.1892 | -0.0150 [-0.0209, -0.0092] |
| phase3_to_approval | 0.2439 | 0.2468 | 0.2552 | -0.0112 [-0.0323, +0.0096] |

Phase 2 provides the clearest improvement over BIO. Its advantage over our own training-period disease-area rates is less certain. Phase 1 does not outperform BIO; Phase 3 improves the point estimate but its uncertainty interval crosses zero. The hypothesis is therefore supported only partially, not across every phase.

## Application outputs

The snapshot watchlist contains 995 unresolved programs: 50 Phase 1, 554 Phase 2, and 391 Phase 3. These are program rows, not necessarily unique drugs. Later steps use disease-area averages when future trial features do not yet exist. The chained probability is an approximation rather than a separately validated end-to-end predictor. The `reliable` flag measures agreement of aggregate label rates with BIO; it does not certify prediction accuracy.

Valuation examples are in `output/model/rnpv_illustration.csv`. They apply probabilities to the same hypothetical $1 billion discounted value at approval. They omit a full revenue/cost cash-flow model and do not establish that either asset is mispriced.

## Verification

100 automated tests pass. Rebuilt the feature table, all LightGBM and logistic models, calibration plots, stage and chained watchlists, and valuation examples. Regression tests cover optional biomarker mentions, alternate exclusion headers, multiple orphan designations, and withdrawal dates. Result CSVs include both Brier score and log loss.

## Limitations and next steps

Registry text and design fields come from a current snapshot, so their availability at historical phase entry cannot be guaranteed. Biomarker rules remain approximate. Orphan designation matches are drug-level, not indication-specific. Approval data have incomplete biologic coverage and measure approval for any indication. Sparse early registration changes prior-phase-history coverage over time. The watchlist is as of October 8, 2026, and does not adjust for time already spent waiting in a phase.

Mechanism and true prior-phase effect-size features from the proposal remain outside the implemented historical dataset; optional enrichments were not required for the core workflow. Repeated development against the test period limits the strength of prospective claims. A future validation should freeze the full pipeline, use historical registry versions, and evaluate an untouched later cohort.

## Reproduction

Follow the setup and command sequence in `README.md`. Raw source datasets are not packaged in Git; local paths and acquisition commands are documented there. Saved outputs can be inspected without rerunning training.
