# Final Presentation Script — 8 minutes, 4 speakers

**Title: "The Table Is Wrong: Honest Probabilities for Drug Development"** (Team 4)

Nine slides, two minutes per speaker, target finish 7:40. One idea per slide; the slide shows the
number, the speaker says the meaning. Each speaker ends on the scripted handoff line — it is the
next speaker's cue. Sentences marked *[cut if needed]* are the buffer. Deck assets needed:
`output/model/audit_phase2_to_phase3.png` (slide 5) and a simple pipeline diagram (slide 3).

---

## Speaker 1 — The problem and what we built (0:00–2:00)

### Slide 1 · Title (0:00–0:15)
On slide: title, team names, dimmed image of the BIO 2021 table.

> "Hi, we're Team 4. Our project is about one number the pharmaceutical industry uses billions of
> dollars at a time — and what happened when we tried to do better than it, and then tried even
> harder to prove ourselves wrong."

### Slide 2 · One table prices every drug (0:15–1:05)
On slide: **24.6%** · BIO 2021 is the standard phase-success table (2011–2020 data) · every
Phase 2 oncology drug gets the same number · these probabilities drive valuations (rNPV).

> "When an investor values a drug in Phase 2, they multiply what it would be worth if approved by
> the probability it gets there. That probability almost always comes from one static table,
> published in 2021. In it, every Phase 2 oncology drug has exactly a 24.6 percent chance —
> whether it's a novel gene therapy from a company that's never shipped a drug, or a proven
> mechanism from a sponsor with ten approvals. *[cut if needed: A few points of probability on a
> billion-dollar asset is tens of millions of dollars of valuation.]*
> So the exact problem we set out to solve: **can trial-specific, drug-specific probabilities beat
> that one-size-fits-all table?**"

### Slide 3 · What we built (1:05–2:00)
On slide: pipeline diagram — ClinicalTrials.gov (79,393 industry trials) + ChEMBL + FDA approvals
→ 5,147 labeled programs → three models (P1→2, P2→3, P3→approval). Bullets: precise success
definition (next-phase trial starts within 5 years, 7 for approval); features only from facts
knowable at phase entry; strict time split, test drugs never in training.

> "We rebuilt the industry's number from the ground up. Every industry-sponsored trial on
> ClinicalTrials.gov, linked to drug identities through ChEMBL and to FDA approvals — about 5,100
> drug programs where we can say definitively: this one advanced, this one didn't, under one
> precise definition. On top, three models — one per development stage — and we were strict about
> two things: every input is a fact that existed on the day the drug entered the phase, nothing a
> sponsor could edit afterwards; and evaluation is honest — we predict 2016-and-later programs
> using only information available at that time."

**Handoff:** *"And when we first evaluated it... it looked like we'd won."*

---

## Speaker 2 — The headline, and the audit that broke it (2:00–4:00)

### Slide 4 · The result we almost presented (2:00–2:45)
On slide: **8% better than the industry table** · Phase 2→3, CI excludes zero · proper temporal
splits, drug grouping, bootstrap uncertainty.

> "At midterm, we had the slide every ML project wants: at Phase 2 to 3, our model's prediction
> error was eight percent lower than the industry table's, statistically significant, with all the
> proper evaluation hygiene. We could have stopped there. Most projects would have. Instead, we
> spent the rest of the semester trying to destroy this result. Because a number this important
> deserves an adversary — and nobody attacks your result better than you can."

### Slide 5 · The audit: most of our win wasn't prediction (2:45–4:00)
On slide: the two-panel decomposition figure, full width.

> "This is the most important figure of our project. On the left: everything beats the BIO table —
> including a 'model' that predicts the same constant number for every single drug. Why? Our
> success definition is stricter than BIO's, so our base rate is 22 percent where theirs is 29.
> Any model calibrated to our data beats their table *by construction*. Roughly ninety percent of
> our famous eight percent was that — an accounting artifact, not intelligence.
> On the right is the honest comparison — against fresh success rates computed on our own data.
> There, the drug-level model's edge is small and borderline. And when we then fixed bugs we found
> in our data pipeline — drug names misparsed, disease matching too loose — the edge got
> *smaller*. The model had been partly learning our bugs."

**Handoff:** *"And the audit wasn't done with us yet — it found something worse."*

---

## Speaker 3 — The second twist and the repaired result (4:00–6:00)

### Slide 6 · Our calibrator was sabotaging us (4:00–5:00)
On slide: **Phase 1 vs BIO: +0.0178 loss → +0.0020 tie** · Platt recalibration fit a negative
slope — it was *flipping* the predictions · fixes: slope guard; biologic-vs-small-molecule feature
(15–19 pt higher Phase 1 success, unused in our data); rolling refits per test year.

> "One stage — Phase 1 — lost to the table, significantly. We audited again and found the
> embarrassing truth: our own calibration step was the saboteur. With almost no signal in the tiny
> Phase 1 training set, the standard recalibration fit a negative slope — it was literally
> inverting the model. Our 'significant loss' was self-inflicted.
> Three fixes, each justified without ever peeking at test data: guard the calibrator so it can
> never flip a model; add the strongest feature we'd overlooked — whether the drug is a biologic,
> which clears Phase 1 at a fifteen-to-nineteen point higher rate; and refit the models each test
> year as outcomes resolve, instead of freezing them in 2010."

### Slide 7 · Where we landed (5:00–6:00)
On slide:

| Stage | Our model | BIO table | Verdict |
|---|---:|---:|---|
| Phase 1 → 2 | 0.2481 | 0.2461 | statistical tie |
| Phase 2 → 3 | **0.1735** | 0.1880 | **win** (CI excludes 0) |
| Phase 3 → approval | 0.2430 | 0.2555 | point win, wide CI |

> "After every fix: no stage loses to the industry table anymore. Phase 2 to 3 beats it outright;
> the other two stages tie or edge it. And crucially, this final model is also our most
> conservative one — only features that provably existed at phase entry.
> One more honest finding: against our own continuously-updated base rates — the toughest fair
> opponent — the model ties. So we know precisely where the value lives: **mostly in keeping the
> probabilities fresh and consistently defined, with a small drug-level adjustment on top.**
> *[cut if needed: That precision about where the value comes from is rarer than the win itself.]*"

**Handoff:** *"So what does that actually buy anyone with money on the line?"*

---

## Speaker 4 — What it means, and how far we got (6:00–7:40)

### Slide 8 · What the end user gets (6:00–6:55)
On slide: live watchlist, **997 pending programs**, calibrated probability + reliability flag ·
the model is asymmetric: max +3 pts above the table, flags up to **10 pts below** — a bear-case
screen · dollar example (hypothetical $1B-if-approved): eribulin endocrine — $152M at BIO's rate,
**$97M at ours**.

> "For the end user — an analyst pricing a biotech — this becomes a watchlist: 997 programs
> awaiting their next phase, each with a calibrated probability and a reliability flag. The
> interesting behavior: our model is asymmetric. It almost never claims a drug is better than the
> table says — but it regularly flags programs the table is too optimistic about, by up to ten
> points. That's a bear-case screen: a ranked list of where consensus pricing is most likely
> inflated. In one illustrative valuation, the same program is worth 152 million dollars under the
> table's probability and 97 million under ours — a 36 percent gap from the probability alone."

### Slide 9 · To what extent did we solve it? (6:55–7:40)
On slide: **Solved:** probabilities that tie or beat the industry standard at every stage, fully
audited, leak-proof — we can say where every basis point comes from · **Partially:** drug-level
prediction beyond fresh base rates is real in direction but small · **Not yet:** prospective proof
(frozen pipeline, untouched future cohort).

> "So, to what extent did we solve the problem? The industry prices drugs with a stale table. We
> showed most of the fix is keeping that table fresh and honestly defined — that alone beats it at
> Phase 2 to 3 and matches it everywhere else. The drug-specific layer adds a real but small
> residual that a bigger or future dataset would need to confirm.
> But our actual result is this: we made a strong claim, attacked it twice as hard as we built it,
> and every fix made the system both more honest and better. We don't just have a number — we know
> exactly what's inside it. Thank you."

---

## Anticipated Q&A (owner in parentheses)

- **"Isn't comparing to a 2021 table unfair — of course fresher data wins?"** (Speaker 2)
  Partly — that's exactly our decomposition's point, and we say so instead of hiding it. But BIO's
  2011–2020 window actually *overlaps* our 2016–2021 test period, so the table isn't stale relative
  to our test; it's the definition mismatch and area granularity we beat. And practitioners really
  do use this table today — beating the thing in actual use is the relevant bar.
- **"Why logistic regression and not something deeper?"** (Speaker 3)
  Drug-grouped CV inside the training data prefers it; with 300–1,700 training programs per stage,
  five features carry all the recoverable signal. LightGBM is within a few ten-thousandths — we
  report both. The constraint is data, not model capacity.
- **"How do you know there's no leakage?"** (Speaker 1)
  Every feature is dated before phase entry; test drugs never appear in any training fit; and we
  dropped every field a sponsor can edit after a trial starts — at zero accuracy cost, which is
  itself evidence the remaining signal isn't leakage.
- **"What would you do with six more months?"** (Speaker 4)
  Freeze the pipeline, register the predictions, score them on 2027–2028 outcomes nobody has seen —
  the only test that fully escapes repeated use of this test period. Plus indication-level approval
  matching and biologics license data.
- **"Your residual is tiny — why does it matter?"** (Speaker 4)
  Three points of probability on a Phase 2 asset moves an rNPV by tens of millions; and the
  asymmetric bear-case flags are actionable even when average skill is small. It's a screen, not a
  crystal ball — that's the honest claim.

---

All numbers from the December 6, 2026 build: `output/model/baseline_results.csv`,
`audit_phase2_to_phase3*.csv`, `watchlist_all_transitions.csv`, `rnpv_illustration.csv`.
