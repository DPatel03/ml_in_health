# Clinical Trial Success Prediction — Project Summary

## Goal

Test whether trial-specific probability estimates improve on fixed BIO industry rates for Phase 1 → 2, Phase 2 → 3, and Phase 3 → FDA approval. Use the estimates to rank pending programs and illustrate how changing probabilities changes hypothetical valuation.

## Implementation

AACT trial records are joined with ChEMBL drug identities and Drugs@FDA approval records. Eligible programs receive five-year transition labels, or seven years for approval. Separate LightGBM models use only entry-time-verifiable features: disease area, sponsor history, dated orphan designations, and recorded prior-phase history. Snapshot-based trial-design, endpoint, and biomarker fields are excluded from the default models (they add no measurable skill and sponsors can amend them after a trial starts); a full-feature comparison is kept alongside. Logistic regression provides an interpretable comparison with identical recalibration.

Training outcomes must have fully closed before 2016. Within each transition, a drug cannot occur in both training and testing. Calibration uses grouped out-of-fold training predictions; uncertainty uses bootstrap samples of whole drugs.

## Reproduced results

Lower Brier scores are better. Confidence intervals describe model minus BIO error; an interval crossing zero does not establish an improvement. Models use the entry-time-safe feature set; both families receive the same recalibration. Labels were rebuilt December 6, 2026 from the October 1 AACT export with full MeSH-tree ancestry and the dose-slash combination fix.

| Transition | LightGBM | Logistic | BIO by area | LightGBM difference, 95% interval |
|---|---:|---:|---:|---|
| phase1_to_phase2 | 0.2639 | 0.2494 | 0.2461 | +0.0178 [+0.0100, +0.0262] |
| phase2_to_phase3 | 0.1740 | 0.1738 | 0.1888 | -0.0148 [-0.0204, -0.0091] |
| phase3_to_approval | 0.2411 | 0.2284 | 0.2555 | -0.0144 [-0.0343, +0.0064] |

Phase 2 provides the clearest improvement over BIO. Phase 1 does not outperform BIO; Phase 3 improves the point estimate (significantly so for the logistic variant), but the small sample and the family's post-hoc selection argue against claiming it. The hypothesis is therefore supported only partially, not across every phase.

## Audit: what the Phase 2 edge actually is

`build_audit.py` decomposes the headline comparison. The five-year registered-trial label has a lower base rate (22.6%) than BIO's definition measures (28.9%), so a constant prediction at the training base rate already beats BIO by area by -0.0140 of the headline -0.0148 — most of the "beats BIO" margin is definitional, not predictive. The residual per-drug margin over our own-label disease-area rates is small and borderline: negative in all four family × feature-set specifications (-0.0022 to -0.0035) but individually significant only for the full-feature logistic. It was slightly larger and significant before the label fixes — cleaning drug-name and ancestry noise removed part of the apparent skill, consistent with the model having partly predicted label artifacts rather than biology. A seven-year-window rerun, where the label's base rate matches BIO's, still beats BIO by area significantly (-0.0082 safe, -0.0097 full). The honest conclusion: the models beat BIO mostly by construction and carry a real but weak drug-level signal, concentrated in sponsor track record and prior-phase history; establishing it firmly needs a larger or prospective sample.

## Application outputs

The snapshot watchlist contains 992 unresolved programs: 52 Phase 1, 544 Phase 2, and 396 Phase 3. These are program rows, not necessarily unique drugs. Later steps use disease-area averages when future trial features do not yet exist. The chained probability is an approximation rather than a separately validated end-to-end predictor. The `reliable` flag measures agreement of aggregate label rates with BIO; it does not certify prediction accuracy.

Valuation examples are in `output/model/rnpv_illustration.csv`. They apply probabilities to the same hypothetical $1 billion discounted value at approval. They omit a full revenue/cost cash-flow model and do not establish that either asset is mispriced.

## Verification

101 automated tests pass. Rebuilt all LightGBM and logistic models, calibration plots, audit tables, stage and chained watchlists, and valuation examples. Regression tests cover optional biomarker mentions, alternate exclusion headers, multiple orphan designations, withdrawal dates (including withdrawn-status OOPD rows), the safe feature set's exclusion of snapshot fields, and clipped benchmark log loss. Result CSVs include both Brier score and log loss; benchmark log loss is clipped the same way the model's is, so a 0%-rate training area can no longer make that column infinite.

## Limitations and next steps

Registry text and design fields come from a current snapshot, so their availability at historical phase entry cannot be guaranteed. Biomarker rules remain approximate. Orphan designation matches are drug-level, not indication-specific. Approval data have incomplete biologic coverage and measure approval for any indication. Sparse early registration changes prior-phase-history coverage over time. The watchlist is as of the September 25, 2026 observation cutoff (October 1 AACT export), and does not adjust for time already spent waiting in a phase.

Mechanism and true prior-phase effect-size features from the proposal remain outside the implemented historical dataset; optional enrichments were not required for the core workflow. Repeated development against the test period limits the strength of prospective claims. A future validation should freeze the full pipeline, use historical registry versions, and evaluate an untouched later cohort.

## Reproduction

Follow the setup and command sequence in `README.md`. Raw source datasets are not packaged in Git; local paths and acquisition commands are documented there. Saved outputs can be inspected without rerunning training.
