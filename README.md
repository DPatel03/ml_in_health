# Clinical Trial Success Prediction (Team 4, ML in Health)

Investors value biotech drugs using fixed success rates from one industry table (the BIO 2021 report). This project predicts each drug's own chance of passing **Phase 1 → Phase 2 → Phase 3 → FDA approval**, and tests whether that beats the table.

## What the October 8, 2026 snapshot shows

Each model predicts a specific recorded event. A drug can reach Phase 2 or 3 and still never reach approval. The observed rates below use eligible programs with a complete follow-up window. The BIO rates come from a separate industry dataset.

| Step | What counts as success | Labeled programs | Observed rate | BIO 2021 |
|---|---|---:|---:|---:|
| Phase 1 → 2 | A later Phase 2 or higher trial for the same drug starts within 5 years | 1,248 | 51.3% | 52.0% |
| Phase 2 → 3 | A qualifying Phase 3 trial for the drug and disease area starts within 5 years | 3,087 | 22.4% | 28.9% |
| Phase 3 → FDA approval | First recorded Drugs@FDA approval for the drug within 7 years | 830 | 41.0% | 52.4% |

**Phase 1 → 2.** The overall rate is close to BIO's. Predicting which individual drugs advance is harder. The model still performs worse than BIO's disease-area rates on later trials.

**Phase 2 → 3.** Each drug contributes at most one program per BIO disease area. Direct condition names take priority over broad MeSH ancestors. The generic “Others” category requires a matching or related condition. FDA approval alone cannot establish that a trial advanced for the same disease. With a seven-year window the observed rate is 28.6%.

**Phase 3 → approval.** FDA brand and ingredient names share a drug ID when the mapping is unambiguous. This endpoint measures approval of the drug for any indication. In oncology, the recorded rate is 41.6% versus BIO's 43.9%. Approval coverage for biologics and the absence of indication-level matching limit the comparison.

Full eligibility and matching rules are in [LABEL_RULES.md](LABEL_RULES.md).

## Model evaluation

The models use retrospective features intended to describe phase entry: disease area, sponsor history, FDA orphan designation (dated before entry), and prior-phase history (whether the drug had an earlier-phase trial started and registered before entry, and years since the first one). Trial design, primary endpoint type, and biomarker-selected eligibility come from the current registry snapshot — their historical values at entry are not verified — so they are kept out of the default models and evaluated separately in the `full` feature set. Testing begins in 2016. Every training program must have completed its full observation window before January 1, 2016. That makes 2010 the last eligible training entry year for the five-year steps and 2008 for approval. Within each model, a drug appears on only one side of the split. Eligibility uses the available registry snapshot, so these are retrospective evaluations.

The shipped models use only the **entry-time-safe feature set**: sponsor track record, prior-phase history, orphan designation, phase, and disease area — nothing a sponsor can amend after the trial starts. The snapshot-text and design fields are available via `--feature-set full`; the audit below finds they carry no measurable signal, so dropping them costs nothing and removes the registry-amendment leakage risk.

| Step | Model | Train / test programs | Model Brier | BIO by area Brier | Relative change in error |
|---|---|---:|---:|---:|---|
| Phase 1 → 2 | Recalibrated LightGBM, safe features | 426 / 440 | 0.2596 | 0.2456 | 5.7% higher |
| Phase 2 → 3 | Recalibrated LightGBM, safe features | 1,011 / 1,100 | 0.1738 | 0.1892 | 8.1% lower |
| Phase 3 → approval | Recalibrated LightGBM, safe features | 207 / 261 | 0.2436 | 0.2552 | 4.5% lower |

Lower Brier scores mean that the predicted probabilities were closer to the observed outcomes. The Phase 2 model's error difference against BIO by area was -0.0153 (95% interval -0.0213 to -0.0093, resampling whole drugs). Phase 3 also beats BIO by area on point estimate, but its interval still spans zero. Phase 1 remains worse than BIO by area. See [all benchmark results](output/model/baseline_results.csv), the [full-feature comparison](output/model/full_features/baseline_results.csv), and the [logistic comparison](output/model/logistic_baseline/baseline_results.csv). Both families now receive the same out-of-fold recalibration; with that fairness fix the logistic model matches LightGBM at Phase 2 → 3 and is better on the two small-sample steps, so the family choice — originally made by comparing held-out results — should be treated as unresolved rather than a LightGBM win.

**What the edge over BIO actually is.** `build_audit.py` decomposes the headline Phase 2 → 3 comparison. A constant prediction at the training base rate already beats BIO by area by -0.0141, because the five-year registered-trial label has a lower base rate (22.4%) than what BIO measures (28.9%) — most of the headline gap is that definitional mismatch, not prediction. The defensible claim is the margin over our **own-label disease-area rates**: -0.0030 (95% interval -0.0057 to -0.0003) for the safe LightGBM, consistent in direction across both families and both feature sets, and robust to excluding the artifact-prone "Others" area (-0.0039, interval -0.0070 to -0.0006). A seven-year-window rerun, where the label's base rate (28.6-30.3%) matches BIO's definition, still beats BIO by area significantly (-0.0083 safe, -0.0102 full). The snapshot-only feature set scores exactly at the constant, which is why those fields are excluded by default. See [the decomposition figure](output/model/audit_phase2_to_phase3.png) and tables (`audit_phase2_to_phase3*.csv`).

**Proposal feature coverage.** Endpoint type and biomarker selection are built and evaluated in the `full` feature set but excluded from the shipped models (see the audit above: no measurable signal, and their historical values at entry cannot be verified). Endpoint type comes from AACT `design_outcomes`. Biomarker selection is approximated with keyword rules in the inclusion text, excluding recognized exclusion sections and explicitly optional marker requirements. This heuristic can still misclassify complex eligibility language (exclusion lists such as "positive for HIV" don't count, and the kidney lab "eGFR" is not read as the EGFR gene). Both come from the snapshot's current registry text, which sponsors can amend after a trial starts. Orphan designation comes from FDA's OOPD listing (`build_designations.py`), matched by drug name and required to predate entry. Prior-phase history comes from trial-level records (`trial_drugs.csv`), so the 2005 entry cutoff in the label table doesn't hide earlier phases. Phase 1 trials weren't required to be registered before 2007, so Phase 2 entries in the training years have recorded Phase 1 history less often (26% vs 49% in test). True prior-phase effect sizes are too sparsely / late-posted in AACT to use without leakage. The prior step's success rate isn't usable either: an outcome known before entry is almost always a failure, because a success would have to precede the entry being scored. Fast Track / Breakthrough Therapy lack a public historical drug-level table, so they are not included. Open Targets genetic evidence remains optional and off by default because today's snapshot was not available at historical entry.

Sponsor history includes all three transitions. Both successes and failures enter the history after the full window closes. Calibrators use out-of-fold training predictions with each drug kept in one fold. Final enrollment and site counts are excluded as model inputs. Genetic scores can be added for a separate retrospective comparison, for example:

```bash
python3 build_model.py --transition phase2_to_phase3 --genetic-evidence external/opentargets/genetic_evidence.csv --out-dir /tmp/phase2-genetic
```

## Watchlist and illustrative valuation

Of 639 eligible Phase 2 programs with an open window, 85 had a recorded Phase 3 start by the snapshot date. The watchlist scores the remaining **554** using a model refitted on all 3,087 mature programs. The probabilities are estimates from phase entry. They do not account for how long an individual program has already waited. The `reliable` column marks an area whose observed success rate is within five percentage points of BIO. It cannot validate an individual forecast or establish market mispricing.

The valuation example holds the BIO Phase 3 → approval rate and a hypothetical $1 billion value at approval fixed. Changing just the Phase 2 probability changes the illustrative value as follows.

| Program | BIO Phase 2 → 3 | Model Phase 2 → 3 | BIO value | Model value |
|---|---:|---:|---:|---:|
| Givastomig, oncology | 24.6% | 27.5% | $108.0M | $120.7M |
| Lutikizumab, autoimmune | 31.4% | 24.4% | $192.9M | $149.9M |

**Chained watchlist.** [watchlist_all_transitions.csv](output/model/watchlist_all_transitions.csv) scores all 995 unresolved programs (50 at Phase 1 → 2, 554 at Phase 2 → 3, 391 at Phase 3 → approval) and carries each through to approval. The pending step uses the model evaluated above for that step. Later steps use our own disease-area rates, against a BIO chain built from BIO's rates. A row is `reliable` only if our rate is within five points of BIO's at the pending step and every later step, which leaves 263 rows. A drug can appear at more than one step. Phase 1 performs worse than BIO by area; Phase 3 has a better point estimate but its confidence interval includes no improvement. Divergences at those steps are exploratory and should not be read as mispricing.

Using our Phase 3 → approval area rate as well, the chained values are $114.0M for givastomig (reliable) and $127.0M for lutikizumab (not reliable: our autoimmune Phase 3 → approval or Phase 2 → 3 rate is more than five points from BIO).

The program-level records are in the [watchlist](output/model/watchlist_phase2_to_phase3.csv) and [valuation examples](output/model/rnpv_illustration.csv).

## Repo layout

| Path | What it is |
|---|---|
| `build_labels.py` | Builds the label and compares it with BIO |
| `label_pipeline/` | Label code: trials, drug names, FDA approvals, disease areas, success/failure, BIO tables |
| `LABEL_RULES.md` | Label rules and open decisions |
| `output/labels/` | Label table (`transitions.csv`), drug IDs per trial (`trial_drugs.csv`), comparison tables and `summary.json` |
| `build_features.py` | Trial-design, endpoint and biomarker features from AACT |
| `build_model.py` | Trains and evaluates one model per transition (`--feature-set safe` default) |
| `build_audit.py` | Decomposes the Phase 2 → 3 edge: base-rate artifact vs per-drug skill, feature-set ablations, 7-year window check |
| `build_watchlist.py` | Scores pending programs at all three steps and chains them to approval |
| `build_rnpv.py` | Illustrative rNPV swap on two real pending programs |
| `build_designations.py` | FDA orphan designations (OOPD), cached in `external/fda_orphan/` |
| `build_genetic_evidence.py` | Open Targets genetic-evidence feature, cached in `external/opentargets/` |
| `output/model/` | Feature table, test results, calibration plots and watchlist |
| `external/bio/bio2021_phase_transitions.csv` | BIO 2021 success rates |
| `tests/` | Regression tests for labels and models |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data (not in git)

| Data | Where to get it | Put it in |
|---|---|---|
| AACT (ClinicalTrials.gov) | aact.ctti-clinicaltrials.org → Downloads → pipe-delimited flat files | `aact_export.zip/` (folder of `.txt` files) |
| Drugs@FDA | https://www.fda.gov/media/89850/download (unzip) | `external/drugsatfda/` |
| ChEMBL drug names | `python3 build_labels.py --fetch-chembl` | `external/chembl/` |
| FDA orphan designations | `python3 build_designations.py --fetch` | `external/fda_orphan/` |

## Run

```bash
python3 build_labels.py        # builds output/labels/ (~30 s)
python3 build_features.py      # builds output/model/trial_design_features.csv
python3 build_designations.py  # FDA orphan designations (skip if CSV already present)
python3 build_model.py         # trains all three models (safe feature set) and writes results and calibration plots
python3 build_model.py --model logistic --out-dir output/model/logistic_baseline
python3 build_model.py --feature-set full --out-dir output/model/full_features
python3 build_audit.py         # decomposition of the Phase 2 -> 3 result: audit tables and figure
python3 build_watchlist.py     # scores pending programs, writes watchlist_phase2_to_phase3.csv and watchlist_all_transitions.csv
python3 build_rnpv.py          # rNPV illustration, writes output/model/rnpv_illustration.csv
python3 -m pytest              # tests (no data needed)
```

The label table is `output/labels/transitions.csv`. Use rows where `in_v1_label_set` is True and `label` is 0 or 1. To add trial features, join on `entry_nct_id`: the trial that started that program's phase (for Phase 2 → 3, the first Phase 2 trial in that disease).

The standalone Phase 1 workflow already merged into `main` remains available:

```bash
python3 build_phase1_labels.py
python3 build_phase1_model.py
```

It uses `output/labels/phase1_to_phase2.csv` and the frozen sponsor-history snapshot. The shared workflow above regenerates all three transitions.

## Scope and remaining limitations

1. All three transitions are included. Sparse early Phase 1 registration limits historical coverage.
2. The endpoint uses five-year windows (seven for approval); sensitivity tables show how rates change with the window.
3. Drugs@FDA coverage is incomplete for some biologics; Purple Book integration remains future work.

## Data sources

AACT (CTTI / ClinicalTrials.gov); Drugs@FDA (U.S. FDA); ChEMBL (EMBL-EBI, CC BY-SA 3.0); BIO, Informa Pharma Intelligence and QLS Advisors (2021), *Clinical Development Success Rates and Contributing Factors 2011–2020*.

## Completed deliverables

- Three LightGBM models, logistic-regression comparisons, Brier scores, log loss, and calibration plots. Logistic results are in `output/model/logistic_baseline/`.
- Ranked pending-program watchlists at the October 8, 2026 snapshot, not a live market feed.
- Two hypothetical valuation comparisons, not investment recommendations or validated market mispricing.
- A project summary and interpretation in [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md).

The original proposal's mechanism and prior-phase effect-size features are not implemented as historical validated inputs. Orphan designation is a drug-level proxy, not proof of a designation for the trial's specific indication. Current registry text and drug aliases are retrospective. Repeated development against this test period means the reported scores should be confirmed on a new untouched cohort before claiming prospective performance. A lower Brier score alone does not establish better calibration in every probability range.
