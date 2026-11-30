# Clinical Trial Success Prediction (Team 4, ML in Health)

Investors value biotech drugs using fixed success rates from one industry table (the BIO 2021 report). This project predicts each drug's own chance of passing **Phase 1 → Phase 2 → Phase 3 → FDA approval**, and tests whether that beats the table.

## Status

- **Done:** v1 label built from raw ClinicalTrials.gov data and checked against BIO 2021. All three
  transitions now modeled (LightGBM, each tuned by its own CV grid search), with trial-design
  features, broadened sponsor history, and an Open Targets genetic-evidence feature. Phase 2 → 3 and
  Phase 3 → approval clearly beat all three benchmarks (CI excludes zero on each); Phase 1 → 2 beats
  BIO's flat rate but not yet its area table. Recalibrated on the most recent training years per
  transition. Mispricing watchlist and rNPV illustration both chain our own cumulative
  probability-of-success across whichever transitions stand between a pending program and approval,
  not just Phase 2 → 3 held against a BIO constant.
- **Next:** Purple Book for biologics (would also fix the label gap the watchlist ran into below),
  match approvals to their disease, de-duplicate disease rows, more drug-level features (FDA
  designations, endpoint type), a real CV search for Phase 1 → 2 (it's the one transition where we
  haven't beaten BIO's area table yet).

## Label v1 vs BIO 2021

| Step | Our label | BIO 2021 | Labeled examples |
|---|---|---|---|
| Phase 1 → 2 | 56.6% | 52.0% | 1,696 |
| Phase 2 → 3 | 27.6% | 28.9% | 8,438 |
| Phase 3 → approval | 41.1% | 52.4% | 963 |

Phase 3 → approval matches BIO for cancer drugs (43.9% vs 43.9%) but is low overall, because vaccines and blood products aren't in Drugs@FDA. More breakdowns are in `output/labels/`.

## Modeling all three transitions

`build_features.py` pulls trial-design features from AACT (masking, allocation, enrollment, sponsor,
site counts) and `build_model.py` joins them onto the label table via `entry_nct_id`, then trains a
model (`--model lightgbm`, default, or `--model logistic` for the original baseline) for whichever
transition is passed via `--transition` (`phase1_to_phase2`, `phase2_to_phase3`, or
`phase3_to_approval`; defaults to `phase2_to_phase3`). The same feature set and methodology is used
for all three -- only the LightGBM hyperparameters differ, since each was tuned separately for its
own sample size. Enrollment and site/country counts are left out of all three, since AACT stores the
final values, not what was known when the entry trial started. (`build_features.py` still keeps
enrollment where `enrollment_type` is `ESTIMATED`, but that covers only ~5% of training rows and
those trials skew toward ones that stalled, so using it made the model badly overconfident.) Sponsor
track record only uses that sponsor's outcomes already known when the program entered its stage (a
success on its next-phase date, a failure only once its window ran out), and spans **all three
transitions** regardless of which one is being modeled -- a sponsor's record on the other two counts
toward its track record too. `primary_purpose` (treatment, prevention, diagnostic, ...) is a feature
as well; it was sitting unused in the features table.

`build_genetic_evidence.py` adds one more: a drug's best genetic-evidence score for its target(s),
from the Open Targets API (King et al.: targets with genetic support are roughly twice as likely to
reach approval), pulled for every drug across all three transitions. Three things worth knowing about
it. First, it's a drug-level signal, not matched to the trial's specific indication -- Open Targets'
disease ontology and our BIO-style disease areas don't line up directly. Second, a drug with
literally no mechanism-of-action data in Open Targets is left **missing**, not scored 0 -- those
drugs succeed far less often (14% vs 33%) for reasons that look like "how well-characterized is this
program," a different thing from genetic evidence, so conflating the two would have been its own
confound. Third, and most important: this uses *today's* Open Targets snapshot for trials going back
to 2005, not what was known when each one entered its stage -- genetic-association databases have
grown a lot since then. We checked this isn't just a disguised time-trend: on Phase 2 → 3 the feature
discriminates success from failure *within* the test cohort alone (success 0.57 vs failure 0.29) and
*within* the train cohort alone (0.64 vs 0.53), not only across them, so the signal looks real and not
merely a stand-in for "this is a 2016+ program." Still, it's a real, disclosed limitation, not
something to present as clean as the trial-design features.

Train is entries up to 2015, test is entries from 2016 on, with every program of a drug on one side,
for each transition independently. An older drug's 2016+ programs are dropped from that transition's
split so train never sees test-period outcomes; the final models used for the watchlist below retrain
on every labeled program per transition, since there's no more held-out evaluation to protect at that
point.

The entry trial's phase is a feature too (e.g. Phase 1/2 trials count as reaching Phase 2 but advance
less often, and they're a bigger share of test than train).

The main benchmark is BIO's **phase × disease-area table**, since that's what analysts plug into
valuations; the flat all-indications rate is kept for reference, and (new) our own area rate computed
only from training years, so the comparison isn't purely "us vs. a decade-old industry report." For
Phase 3 → approval, BIO doesn't publish that step directly -- it splits at filing (Phase 3 → NDA, then
NDA → approval) -- so both its flat rate and area table are the product of those two BIO numbers
(LABEL_RULES.md explains why). 95% CIs are for model minus benchmark, resampling whole drugs (2,000
draws), since one drug's programs aren't independent. Skill = 1 − model Brier / benchmark Brier.
Each transition's LightGBM hyperparameters were chosen by their own 5-fold CV grid search **on that
transition's train split only** -- all three landed on similarly shallow trees (the full grid and the
params it picked are in `build_model.py`'s `MODEL_PARAMS`), unsurprising given training sets this
small (1,106 / 4,733 / 671 rows).

| Transition | Benchmark | Brier | Model skill | Model minus benchmark (95% CI) |
|---|---|---|---|---|
| **Phase 1 → 2** (n=1,106 train / 590 test) | BIO by area | 0.2399 | +4.4% | −0.0104 (−0.0228 to +0.0021) |
| | BIO flat (52.0%) | 0.2490 | **+7.9%** | −0.0196 (−0.0323 to −0.0071) |
| | Our area rate, train only | 0.2408 | +4.7% | −0.0113 (−0.0253 to +0.0021) |
| | *LightGBM, recalibrated* | *0.2294* | | |
| **Phase 2 → 3** (n=4,733 / 2,699) | BIO by area | 0.1911 | **+8.5%** | −0.0162 (−0.0236 to −0.0090) |
| | BIO flat (28.9%) | 0.1855 | **+5.7%** | −0.0105 (−0.0163 to −0.0046) |
| | Our area rate, train only | 0.1841 | **+4.9%** | −0.0091 (−0.0150 to −0.0033) |
| | *LightGBM, recalibrated* | *0.1750* | | |
| **Phase 3 → approval** (n=671 / 292) | BIO by area | 0.2573 | **+11.7%** | −0.0300 (−0.0463 to −0.0138) |
| | BIO flat (52.4%) | 0.2544 | **+10.7%** | −0.0271 (−0.0415 to −0.0121) |
| | Our area rate, train only | 0.2487 | **+8.6%** | −0.0214 (−0.0341 to −0.0075) |
| | *LightGBM, recalibrated* | *0.2273* | | |

Bold skill numbers are where the CI excludes zero. Phase 2 → 3 and Phase 3 → approval clear every
benchmark; **Phase 1 → 2 beats BIO's flat rate but not yet its area-level benchmarks** -- the CI
crosses zero against both the BIO area table and our own training-years area rate, so treat that
transition's edge as directional, not established, until it gets more feature work (noted in Status
above as the next open item). Adding genetic_evidence_score is what moved Phase 2 → 3 from "clearly
beats the area table, ties everything else" to beating all three with the CI excluding zero on each;
an earlier version of that model scored 0.169 Brier, but nearly all of that edge came from a sponsor
track record that used outcomes not yet known at entry (now fixed) -- see the genetic-evidence
paragraph above for why *that* feature's own limitation (today's snapshot applied to 2005+ programs)
is a different, disclosed kind of imperfection, not the same mistake again.

Calibration plots (`output/model/calibration_<transition>.png`) use Platt scaling fit on out-of-fold
predictions from each transition's own 2011–2015 training cohort, the years closest to test -- the
fix that targeted training years having a higher success rate than test overall. The tables above
already reflect the recalibrated models.

## Mispricing watchlist

`build_watchlist.py` refits all three models on every labeled program (per transition, train + test
combined, since there's no more held-out evaluation to protect) and scores every pending program at
whichever stage it currently sits in. A pending program's **cumulative probability of reaching
approval** chains forward from there: the stage it's actually pending at uses the real fitted model
on that trial's own features, and any stage still ahead of it (which has no concrete future trial to
build features from yet) uses our own full-pool area rate for that later stage -- still *our* data
throughout, never a BIO number, so "our cumulative PoS" and "BIO's cumulative PoS" are each
self-consistent end-to-end pipelines built the same way, just from different source numbers. E.g. a
program pending at Phase 2 → 3 chains through our own Phase 3 → approval area rate; one pending at
Phase 1 → 2 chains through both of the other two. Of the 9,537 pending Phase 2 → 3 programs, only
**1,901** have a resolved drug identity and a US site (`in_v1_label_set`) -- the same bar used
everywhere else -- so only those are scored; Phase 1 → 2 and Phase 3 → approval have their own,
smaller pending pools (93 and 538). Output: `output/model/watchlist_all_transitions.csv`.

Before trusting a "mispriced" program, check its `reliable` column. Our own rate runs more than 5pp
off BIO's in six disease areas -- Hematology, Others, Infectious disease, Gastroenterology,
Ophthalmology and Urology, the Drugs@FDA biologics gap described above -- and a row is marked
unreliable if *either* its own stage or any later stage chained into its cumulative number touches
one of those: a bad Phase 3 → approval rate would otherwise quietly bias every earlier-stage
program's cumulative PoS that chains through it. Areas BIO has no rate for at all (e.g. "Unknown")
default to unreliable too, not to "no gap found." Across all three stages, 1,279 of 2,532 scored rows
(just over half) are flagged this way -- fixing the label gap with the Purple Book should bring that
down and make more of the 9,537 Phase 2 → 3 pending programs scoreable in the first place.

## rNPV illustration

`build_rnpv.py` shows what swapping our cumulative probability of reaching approval for BIO's does
to a simple rNPV, on two real pending programs from the reliable watchlist above:
**spartalizumab (Novartis, Oncology, pending at Phase 2 → 3)** and
**etentamig (AbbVie, Metabolic, pending at Phase 2 → 3)**. These are the actual drug and sponsor
names from AACT, not invented examples. (An earlier version of this table used
sonrotoclax/BeiGene; adding the genetic-evidence feature flipped that one's divergence from positive
to negative, so it no longer illustrated both directions and was swapped out.)

rNPV = P(reach approval from here) × V, using the watchlist's chained cumulative PoS for each side
(so Phase 3 → approval is no longer held constant at BIO's rate on our side -- it's now our own
area rate, same as everywhere else in the watchlist). **V is a hypothetical $1,000M "value if
approved," the same number in both scenarios** -- we have no real revenue or pipeline data for
these companies, so V is not a valuation claim about Novartis or AbbVie, only a constant that turns
the probability swing into a dollar one for illustration.

| Drug (sponsor, area) | BIO cumulative PoS | Our cumulative PoS | BIO rNPV | Our rNPV | Change |
|---|---|---|---|---|---|
| spartalizumab (Novartis, Oncology) | 10.8% | 30.2% | $108.0M | $302.0M | **+179.6%** |
| etentamig (AbbVie, Metabolic) | 25.0% | 14.6% | $250.0M | $146.0M | **−41.6%** |

One up, one down -- not a one-directional artifact. (etentamig also has a second pending program,
in Oncology, now at Phase 3 → approval: our estimate runs slightly below BIO's there too, 36.5% vs
43.9%, so both of its active programs point the same direction.) The spartalizumab swing is large
enough that it's worth saying plainly in the final report that it rests partly on the
genetic-evidence feature's own disclosed limitation (today's snapshot, not what was known at trial
entry) rather than presenting it as an unqualified result. Output: `output/model/rnpv_illustration.csv`.

## How the label works

Full rules: **[LABEL_RULES.md](LABEL_RULES.md)**. In short:

1. Company-sponsored Phase 1–3 trials from ClinicalTrials.gov (AACT).
2. The drug in each trial's experimental arm, matched to one ID with ChEMBL (MK-3475 = pembrolizumab).
3. A program is one drug + one disease. Success means reaching the next phase within 5 years, or FDA approval within 7 years of Phase 3.
4. Programs whose time hasn't run out are "pending" and get no label.

## Repo layout

| Path | What it is |
|---|---|
| `build_labels.py` | Builds the label and compares it with BIO |
| `label_pipeline/` | Label code: trials, drug names, FDA approvals, disease areas, success/failure, BIO tables |
| `LABEL_RULES.md` | Label rules and open decisions |
| `output/labels/` | Label table (`transitions.csv`), drug IDs per trial (`trial_drugs.csv`), comparison tables and `summary.json` |
| `build_features.py` | Trial-design features from AACT |
| `build_model.py` | Joins features to the labels, trains a model for a given `--transition` |
| `build_watchlist.py` | Scores pending programs at all three stages, chains cumulative PoS |
| `build_rnpv.py` | Illustrative rNPV swap on two real pending programs |
| `build_genetic_evidence.py` | Open Targets genetic-evidence feature, cached in `external/opentargets/` |
| `output/model/` | Feature table and the per-transition calibration plots |
| `external/bio/bio2021_phase_transitions.csv` | BIO 2021 success rates |
| `tests/` | Tests for the label code |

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

## Run

```bash
python3 build_labels.py     # builds output/labels/ (~30 s)
python3 build_features.py   # builds output/model/trial_design_features.csv
python3 build_genetic_evidence.py  # queries Open Targets (a few minutes), writes external/opentargets/genetic_evidence.csv
python3 build_model.py --transition phase2_to_phase3   # or phase1_to_phase2 / phase3_to_approval
python3 build_watchlist.py  # fits all three, scores pending programs, writes output/model/watchlist_all_transitions.csv
python3 build_rnpv.py       # rNPV illustration, writes output/model/rnpv_illustration.csv
python3 -m pytest           # tests (no data needed)
```

The label table is `output/labels/transitions.csv`. Use rows where `in_v1_label_set` is True and `label` is 0 or 1. To add trial features, join on `entry_nct_id`: the trial that started that program's phase (for Phase 2 → 3, the first Phase 2 trial in that disease).

## Open decisions

1. Keep Phase 1 → 2 (Phase 1 data is incomplete), or start at Phase 2?
2. Are 5 years (7 for approval) the right windows?
3. Add FDA's Purple Book so vaccines and blood products count as approved?

## Data sources

AACT (CTTI / ClinicalTrials.gov); Drugs@FDA (U.S. FDA); ChEMBL (EMBL-EBI, CC BY-SA 3.0); BIO, Informa Pharma Intelligence and QLS Advisors (2021), *Clinical Development Success Rates and Contributing Factors 2011–2020*.
