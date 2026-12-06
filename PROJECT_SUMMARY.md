# Clinical Trial Success Prediction — Project Summary

## Goal

Test whether trial-specific probability estimates improve on fixed BIO industry rates for Phase 1 → 2, Phase 2 → 3, and Phase 3 → FDA approval. Use the estimates to rank pending programs and illustrate how changing probabilities changes hypothetical valuation.

## Implementation

AACT trial records are joined with ChEMBL drug identities and Drugs@FDA approval records. Eligible programs receive five-year transition labels, or seven years for approval. The default model is one pooled logistic regression across the three transitions, using only entry-time-verifiable features: disease area, sponsor history, dated orphan designations, recorded prior-phase history, and drug modality (biologic vs small molecule). Snapshot-based trial-design, endpoint, and biomarker fields are excluded from the default models (no measurable skill, significantly worse at Phase 1, and sponsors can amend them after a trial starts); LightGBM, full-feature, and frozen-protocol comparisons are kept alongside.

Evaluation is rolling-origin: for each test year (2016+), models refit on every outcome whose observation window had closed before that year; test drugs never enter any training fit. Calibration uses grouped out-of-fold training predictions with an inversion guard (Platt scaling fitted to a signal-free model flips its ordering — this was the entire cause of the earlier reported Phase 1 loss to BIO). Uncertainty uses bootstrap samples of whole drugs.

## Reproduced results

Lower Brier scores are better. Confidence intervals describe model minus BIO-by-area error; an interval crossing zero does not establish an improvement. Default: pooled logistic, safe features, rolling protocol; labels rebuilt December 6, 2026 with full MeSH-tree ancestry (depth-floored matching) and the dose-slash combination fix.

| Transition | Logistic (default) | LightGBM | BIO by area | Default difference, 95% interval |
|---|---:|---:|---:|---|
| phase1_to_phase2 | 0.2481 | 0.2489 | 0.2461 | +0.0020 [-0.0055, +0.0091] |
| phase2_to_phase3 | 0.1735 | 0.1725 | 0.1880 | -0.0146 [-0.0217, -0.0074] |
| phase3_to_approval | 0.2430 | 0.2382 | 0.2555 | -0.0125 [-0.0388, +0.0150] |

Phase 2 beats BIO with an interval excluding zero. Phase 1, previously a significant loss, is now a statistical tie: the loss was traced to Platt recalibration inverting a signal-free model (fixed with a slope guard), compounded by a missing modality feature and the frozen protocol discarding the years where sponsor history exists. Phase 3 wins on point estimate with a wide interval.

## Audit: what the edge actually is

`build_audit.py` decomposes the comparison. The five-year registered-trial label has a lower base rate (22.2%) than BIO's definition measures (28.9%), so a constant prediction at the training base rate already beats BIO by area by about -0.014 — most of the "beats BIO" margin is definitional, not predictive. Against the sharpest honest benchmark — our own-label disease-area rates recomputed from outcomes closed before each test year — the model is a statistical tie at every step (Phase 2 → 3: -0.0005 [-0.0039, +0.0030]). The seven-year window check, where the label's base rate matches BIO's definition, still beats BIO significantly (-0.0098 safe LightGBM). The honest conclusion: most of the value over BIO comes from fresh, label-consistent base rates rather than a fixed 2021 table; the drug-level features add calibration robustness and a small residual that is not individually significant. Cleaning earlier label noise reduced the apparent per-drug skill — part of what looked like signal was the model predicting our own pipeline's artifacts.

## Application outputs

The snapshot watchlist contains 997 unresolved programs: 52 Phase 1, 549 Phase 2, and 396 Phase 3. These are program rows, not necessarily unique drugs. Later steps use disease-area averages when future trial features do not yet exist. The chained probability is an approximation rather than a separately validated end-to-end predictor. The `reliable` flag measures agreement of aggregate label rates with BIO; it does not certify prediction accuracy.

Valuation examples are in `output/model/rnpv_illustration.csv`. They apply probabilities to the same hypothetical $1 billion discounted value at approval. They omit a full revenue/cost cash-flow model and do not establish that either asset is mispriced.

## Verification

110 automated tests pass. Rebuilt all LightGBM and logistic models, calibration plots, audit tables, stage and chained watchlists, and valuation examples. Regression tests cover optional biomarker mentions, alternate exclusion headers, multiple orphan designations, withdrawal dates (including withdrawn-status OOPD rows), the safe feature set's exclusion of snapshot fields, and clipped benchmark log loss. Result CSVs include both Brier score and log loss; benchmark log loss is clipped the same way the model's is, so a 0%-rate training area can no longer make that column infinite.

## Limitations and next steps

Registry text and design fields come from a current snapshot, so their availability at historical phase entry cannot be guaranteed. Biomarker rules remain approximate. Orphan designation matches are drug-level, not indication-specific. Approval data have incomplete biologic coverage and measure approval for any indication. Sparse early registration changes prior-phase-history coverage over time. The watchlist is as of the September 25, 2026 observation cutoff (October 1 AACT export), and does not adjust for time already spent waiting in a phase.

Mechanism and true prior-phase effect-size features from the proposal remain outside the implemented historical dataset; optional enrichments were not required for the core workflow. Repeated development against the test period limits the strength of prospective claims. A future validation should freeze the full pipeline, use historical registry versions, and evaluate an untouched later cohort.

## Reproduction

Follow the setup and command sequence in `README.md`. Raw source datasets are not packaged in Git; local paths and acquisition commands are documented there. Saved outputs can be inspected without rerunning training.
