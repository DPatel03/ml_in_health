"""Train and evaluate separate models for the three clinical development transitions."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from lightgbm import LGBMClassifier
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from label_pipeline import bio
from label_pipeline.labels import PHASE2_ENTRY, TRANSITIONS, window_end

HERE = Path(__file__).resolve().parent
TITLES = {"phase1_to_phase2": "Phase 1 → 2", "phase2_to_phase3": "Phase 2 → 3",
          "phase3_to_approval": "Phase 3 → approval"}

# Registry site counts and final enrollment can incorporate post-entry updates, so they're left out.
# Orphan designation and prior-phase history are dated before entry. Endpoint type and biomarker selection
# come from the snapshot's current registry text, which sponsors can amend after the trial starts.
NUMERIC = ["number_of_arms", "sponsor_track_record", "has_sponsor_history",
           "biomarker_selected", "has_orphan_designation",
           "years_since_prior_phase", "has_prior_phase_history"]
CATEGORICAL = ["phase", "allocation", "intervention_model", "masking", "disease_area",
               "primary_purpose", "primary_endpoint_type"]
# The safe set keeps only features verifiable at phase entry: dated orphan designations, trials
# registered before entry, window-gated sponsor history, drug modality (a biologic cannot become a
# small molecule after entry), and the entry trial's phase/disease area. The snapshot-text and
# design fields above add no measurable skill (build_audit.py), so the safe set is the default and
# the full set remains available for comparison via --feature-set full.
SAFE_NUMERIC = ["sponsor_track_record", "has_sponsor_history", "has_orphan_designation",
                "years_since_prior_phase", "has_prior_phase_history", "is_biological"]
SAFE_CATEGORICAL = ["phase", "disease_area"]
NUMERIC = NUMERIC + ["is_biological"]
FEATURE_SETS = {"safe": (SAFE_NUMERIC, SAFE_CATEGORICAL), "full": (NUMERIC, CATEGORICAL)}
N_BOOT = 2000
# AACT phases whose trials count as the step before each entry (Phase 1/2 is a Phase 2 entry, as in labels).
PRIOR_PHASES = {
    "phase2_to_phase3": ("PHASE1",),
    "phase3_to_approval": PHASE2_ENTRY,
}
DEFAULT_TRIAL_DRUGS = HERE / "output" / "labels" / "trial_drugs.csv"
DEFAULT_ORPHAN = HERE / "external" / "fda_orphan" / "orphan_designations.csv"
# LightGBM hyperparameters per transition, re-tuned 2026-12 on the cleaned labels with
# StratifiedGroupKFold (drug-grouped) CV inside the training split only: stumps with large leaves
# beat the earlier deeper settings on every step, consistent with the small samples.
MODEL_PARAMS = {
    "phase1_to_phase2": dict(n_estimators=100, num_leaves=2, min_child_samples=60, learning_rate=0.10),
    "phase2_to_phase3": dict(n_estimators=300, num_leaves=2, min_child_samples=60, learning_rate=0.10),
    "phase3_to_approval": dict(n_estimators=150, num_leaves=2, min_child_samples=60, learning_rate=0.05),
    "pooled": dict(n_estimators=300, num_leaves=2, min_child_samples=60, learning_rate=0.05),
}
# Pseudo-programs pulling a sponsor's track record toward the market-wide rate, so a sponsor with one or two
# closed programs doesn't score 0% or 100%. Validation Brier (train <= 2012, validate 2013-15) is flat for
# k = 0-20, so this is a guard against extremes, not a tuned value.
SHRINK_K = 5

# Ownership clauses ("X, a wholly owned subsidiary of Pfizer", "Wyeth is now ...") reflect who owns the
# company today, not when the trial ran, so they're cut rather than mapped to the parent: mapping would hand
# a 2015 Seagen trial Pfizer's track record because of a 2023 acquisition.
_OWNERSHIP_CUT = re.compile(r",|\(| [-–] | is now | now a | has merged | a wholly | a subsidiary | a member of ", re.I)
_TRAILING_NOISE = {"inc", "incorporated", "llc", "ltd", "limited", "corp", "corporation", "co", "company", "and",
                   "gmbh", "ag", "sa", "sas", "nv", "bv", "kk", "plc", "ab", "as", "spa", "srl", "pty", "lp",
                   "pharmaceuticals", "pharmaceutical", "pharma"}


def normalize_sponsor(name: str) -> str:
    """One key per company: 'Novartis Pharmaceuticals' = 'Novartis', 'Genentech, Inc.' = 'Genentech'.
    Legal-entity suffixes and 'Pharma(ceuticals)' are dropped; different companies stay apart."""
    def words(s: str) -> list[str]:
        return re.sub(r"[^a-z0-9]+", " ", re.sub(r"[./]", "", s.lower().replace("&", " and "))).split()

    # a name that starts with the cut pattern would come out empty and lump unrelated sponsors together
    tokens = words(_OWNERSHIP_CUT.split(name, maxsplit=1)[0]) or words(name)
    stripped = list(tokens)
    while stripped and stripped[-1] in _TRAILING_NOISE:
        stripped.pop()
    return " ".join(stripped or tokens)


def join_trial_features(features: pd.DataFrame, programs: pd.DataFrame) -> pd.DataFrame:
    df = programs.merge(features, left_on="entry_nct_id", right_on="nct_id", how="left",
                        validate="many_to_one", indicator=True)
    if df._merge.ne("both").any():
        raise ValueError("Missing entry trial features. Rebuild features from the same AACT snapshot.")
    df = df.drop(columns="_merge")
    df["sponsor"] = df.lead_sponsor_name.map(normalize_sponsor, na_action="ignore")
    if "primary_endpoint_type" not in df.columns or "biomarker_selected" not in df.columns:
        raise ValueError("Features CSV is missing proposal columns. Re-run build_features.py.")
    df["primary_endpoint_type"] = df.primary_endpoint_type.fillna("other")
    df["biomarker_selected"] = pd.to_numeric(df.biomarker_selected, errors="coerce").fillna(0.0)
    return df.sort_values("entry_date").reset_index(drop=True)


def drug_modality(trial_drugs: pd.DataFrame) -> pd.Series:
    """1.0 for drugs whose trial records are mostly BIOLOGICAL/GENETIC, else 0.0. Modality is an
    intrinsic drug property fixed at entry; the per-drug majority vote across all trial rows makes
    it robust to a single record's typing. Biologics clear Phase 1 at a stably higher rate."""
    if "intervention_type" not in trial_drugs.columns:
        return pd.Series(dtype=float)
    biological = trial_drugs.intervention_type.isin(["BIOLOGICAL", "GENETIC"])
    return (biological.groupby(trial_drugs.drug_id).mean() > 0.5).astype(float)


def drug_trial_history(features: pd.DataFrame, trial_drugs: pd.DataFrame) -> pd.DataFrame:
    """Every in-scope trial per drug with its phase, start and registration date. Unlike transitions.csv it
    has no 2005 entry cutoff, so an early program's earlier phases aren't hidden."""
    pairs = trial_drugs[["nct_id", "drug_id"]].drop_duplicates()
    history = pairs.merge(features[["nct_id", "phase", "start", "study_first_submitted_date"]], on="nct_id")
    history["registered"] = pd.to_datetime(history.study_first_submitted_date, errors="coerce")
    return history.dropna(subset=["start", "registered"])[["drug_id", "phase", "start", "registered"]]


def attach_prior_phase_features(targets: pd.DataFrame, history: pd.DataFrame | None) -> pd.DataFrame:
    """Whether the drug had an earlier-phase trial before this entry, and years since the first one started.

    A prior trial counts only if it had started and was registered on ClinicalTrials.gov before entry:
    retrospective registration is more common for drugs that kept progressing. The prior step's success
    rate isn't used: an outcome known before this entry is almost always a failure (a success would have
    to precede the very entry being scored), so it mostly re-encodes the gap between phases.
    """
    out = targets.reset_index(drop=True).copy()
    out["years_since_prior_phase"] = np.nan
    out["has_prior_phase_history"] = 0.0
    if history is None:
        return out
    for transition, phases in PRIOR_PHASES.items():
        rows = out.loc[out.transition == transition, ["drug_id", "entry_date"]]
        if rows.empty:
            continue
        prior = history[history.phase.isin(phases)]
        pairs = rows.reset_index().merge(prior, on="drug_id")
        pairs = pairs[(pairs.start < pairs.entry_date) & (pairs.registered < pairs.entry_date)]
        first = pairs.groupby("index").start.min()
        out.loc[first.index, "years_since_prior_phase"] = (out.entry_date[first.index] - first).dt.days / 365.25
        out.loc[first.index, "has_prior_phase_history"] = 1.0
    return out


def attach_orphan_designation(targets: pd.DataFrame, orphan_csv: Path | None = DEFAULT_ORPHAN) -> pd.DataFrame:
    """orphan_csv=None turns the feature off explicitly; a missing file or drug_name column is an error."""
    out = targets.copy()
    if orphan_csv is None:
        out["has_orphan_designation"] = 0.0
        return out
    if not Path(orphan_csv).is_file():
        raise FileNotFoundError(f"{orphan_csv} not found -- run build_designations.py --fetch first")
    if "drug_name" not in out.columns:
        raise ValueError("programs need a drug_name column to match orphan designations")
    from build_designations import orphan_at_entry, parse_oopd_export

    path = Path(orphan_csv)
    raw = path.with_name("orphan_raw.xls")
    designations = parse_oopd_export(raw) if raw.is_file() else pd.read_csv(
        path, parse_dates=["designation_date", "withdrawn_date"])
    if "generic_name" not in designations.columns:
        # CSV still has the OOPD export headers
        designations = designations.rename(columns={
            "Generic Name": "generic_name", "Trade Name": "trade_name",
            "Date Designated": "designation_date",
            "Date Designation Withdrawn or Revoked": "withdrawn_date",
            "Orphan Designation Status": "status",
        })
        designations["designation_date"] = pd.to_datetime(designations.designation_date, errors="coerce")
        designations["withdrawn_date"] = pd.to_datetime(designations.withdrawn_date, errors="coerce")
    out["has_orphan_designation"] = orphan_at_entry(out.drug_name, out.entry_date, designations).to_numpy()
    return out


def attach_proposal_features(df: pd.DataFrame, history: pd.DataFrame | None,
                             orphan_csv: Path | None = DEFAULT_ORPHAN) -> pd.DataFrame:
    return attach_orphan_designation(attach_prior_phase_features(df, history), orphan_csv)


def build_sponsor_pool(features: pd.DataFrame, transitions: pd.DataFrame,
                       orphan_csv: Path | None = DEFAULT_ORPHAN,
                       history: pd.DataFrame | None = None,
                       modality: pd.Series | None = None) -> pd.DataFrame:
    pool = join_trial_features(features, transitions[transitions.in_v1_label_set & transitions.label.notna()])
    pool = attach_proposal_features(pool, history, orphan_csv)
    pool["sponsor_track_record"] = sponsor_track_record(pool)
    pool["has_sponsor_history"] = pool.sponsor_track_record.notna().astype(float)
    pool["is_biological"] = (pool.drug_id.map(modality).fillna(0.0) if modality is not None else 0.0)
    return pool


def build_program_features(features: pd.DataFrame, transitions: pd.DataFrame, transition: str,
                           train_end: int = 2015, test_start: int = 2016, test_end: int | None = None,
                           orphan_csv: Path | None = DEFAULT_ORPHAN,
                           history: pd.DataFrame | None = None) -> pd.DataFrame:
    pool = build_sponsor_pool(features, transitions, orphan_csv, history)
    return split_programs(pool[pool.transition == transition].copy(), train_end, test_start, test_end)


def split_programs(df: pd.DataFrame, train_end: int, test_start: int, test_end: int | None) -> pd.DataFrame:
    # time split: train on entries up to train_end, test on test_start+, and keep every program of the
    # same drug on one side (LABEL_RULES.md #8). A drug that started before test_start has its later
    # programs dropped rather than split across sides. With train_end < test_start - window, every
    # training outcome was known before the test period began (embargo).
    year = df.entry_date.dt.year
    drug_min_year = df.drug_id.map(df.groupby("drug_id").entry_date.min().dt.year)
    in_test = (drug_min_year >= test_start) & (year <= (test_end if test_end is not None else year.max()))
    mature = window_end(df.entry_date, df.window_years) < pd.Timestamp(test_start, 1, 1)
    df["split"] = np.select([(year <= train_end) & mature, in_test], ["train", "test"], "dropped")
    return df[df.split != "dropped"].reset_index(drop=True)


def _known_before(known: np.ndarray, labels: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Count and number of successes among outcomes known strictly before each date in `at`."""
    order = np.argsort(known)
    cum = np.concatenate([[0.0], np.cumsum(labels[order])])
    n = np.searchsorted(known[order], at, side="left")
    return n, cum[n]


def sponsor_track_record(df: pd.DataFrame, k: float = SHRINK_K, targets: pd.DataFrame | None = None) -> np.ndarray:
    """Pool all transitions, counting successes and failures only after their entire windows close."""
    if targets is None:
        targets = df
    known = window_end(df.entry_date, df.window_years).to_numpy()
    y = df.label.to_numpy()
    entry = targets.entry_date.to_numpy()
    n_all, s_all = _known_before(known, y, entry)
    market = np.divide(s_all, n_all, out=np.full(len(targets), np.nan), where=n_all > 0)
    track_record = np.full(len(targets), np.nan)
    histories = df.groupby("sponsor").indices
    for sponsor, idx in targets.groupby("sponsor").indices.items():
        if sponsor not in histories:
            continue
        history = histories[sponsor]
        n, successes = _known_before(known[history], y[history], entry[idx])
        track_record[idx] = np.divide(successes + k * market[idx], n + k,
                                      out=np.full(len(idx), np.nan), where=n > 0)
    return track_record


def load_bio_rates(path: Path, transition: str) -> tuple[float, pd.Series]:
    """BIO 2021's all-indications rate and its phase x area table (what analysts plug into valuations).
    Phase 3 -> approval is BIO's Phase 3 -> NDA/BLA x NDA/BLA -> approval, the same step our label covers."""
    raw = pd.read_csv(path)
    bio.validate(raw)
    rates = bio.benchmark(raw)
    rates = rates[rates.transition == transition].set_index("disease_area").bio_rate
    return float(rates["All indications"]), rates


def clustered_bootstrap_ci(diff: np.ndarray, groups: np.ndarray, n_boot: int = N_BOOT,
                           seed: int = 0) -> tuple[float, float]:
    """95% CI for the mean of a per-row score difference, resampling whole drugs: one drug's
    programs share most of their information, so resampling rows would make the CI too narrow."""
    rng = np.random.default_rng(seed)
    uniq, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=diff)
    counts = np.bincount(inverse)
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        means[b] = (pick * sums).sum() / (pick * counts).sum()
    return tuple(np.percentile(means, [2.5, 97.5]))


def default_kind(transition: str) -> str:
    # Logistic is the default: drug-grouped CV inside the training split alone prefers it on every
    # step (no test peeking), and the held-out results agree. The LightGBM comparison is kept
    # alongside (output/model/lightgbm_baseline/) with identical recalibration.
    return "logistic"


def make_model(kind: str, numeric: list[str] = NUMERIC, transition: str = "phase2_to_phase3",
               categorical: list[str] = CATEGORICAL) -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    clf = (LogisticRegression(max_iter=1000) if kind == "logistic" else
           LGBMClassifier(**MODEL_PARAMS[transition], reg_lambda=1.0, verbosity=-1, n_jobs=1, random_state=0))
    return Pipeline([("pre", pre), ("clf", clf)])


def log_odds(probabilities: np.ndarray) -> np.ndarray:
    p = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def clipped_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    """Log loss with the same clip the model's probabilities get. A small training area with a
    0% or 100% observed rate would otherwise hand the area benchmark an infinite log loss on the
    first opposing test outcome, making that column a tail artifact rather than a comparison."""
    return log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])


def guarded_platt(z: np.ndarray, y: pd.Series) -> LogisticRegression:
    """Platt scaling with an inversion guard. When the out-of-fold predictions carry no ranking
    signal (AUC at or below chance), the fitted slope turns non-positive and Platt would FLIP the
    model's ordering — recalibrating noise into confident wrongness. In that case keep the
    ordering (slope 1) and recenter the level to the observed rate only."""
    cal = LogisticRegression().fit(z, y)
    if cal.coef_[0, 0] <= 0:
        rate = np.clip(np.asarray(y, dtype=float).mean(), 1e-6, 1 - 1e-6)
        cal.coef_[:] = 1.0
        cal.intercept_[:] = np.log(rate / (1 - rate)) - z.mean()
    return cal


def fit_calibrator(model: Pipeline, train: pd.DataFrame, columns: list[str]) -> LogisticRegression:
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    oof = cross_val_predict(model, train[columns], train.label, groups=train.drug_id,
                            cv=folds, method="predict_proba")[:, 1]
    recent = train.entry_date.dt.year >= train.entry_date.dt.year.max() - 4
    return guarded_platt(log_odds(oof[recent]), train.label[recent])


def _resolve_columns(pool: pd.DataFrame, feature_set: str, pooled: bool) -> tuple[list[str], list[str]]:
    base_numeric, categorical = FEATURE_SETS[feature_set]
    numeric = base_numeric + (["genetic_evidence_score"] if "genetic_evidence_score" in pool else [])
    return numeric, categorical + (["transition"] if pooled else [])


def fit_block(train: pd.DataFrame, transition: str, kind: str, numeric: list[str],
               categorical: list[str], model_key: str) -> tuple[Pipeline, LogisticRegression, list[str]]:
    """One model fit plus the transition's calibrator from grouped out-of-fold predictions."""
    columns = numeric + categorical
    if train.label.nunique() < 2:
        raise ValueError(f"not enough training data: {len(train)} rows")
    model = make_model(kind, numeric, model_key, categorical).fit(train[columns], train.label)
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    oof = cross_val_predict(model, train[columns], train.label, groups=train.drug_id,
                            cv=folds, method="predict_proba")[:, 1]
    # calibrate on this transition's own rows (a pooled fit still needs per-step levels),
    # restricted to the most recent five entry years so the level tracks the era
    slice_t = (train.transition == transition).to_numpy()
    caltrain = train[slice_t]
    recent = (caltrain.entry_date.dt.year >= caltrain.entry_date.dt.year.max() - 4).to_numpy()
    calibrator = guarded_platt(log_odds(oof[slice_t][recent]), caltrain.label[recent])
    return model, calibrator, columns


def transition_predictions(pool: pd.DataFrame, transition: str, kind: str, feature_set: str,
                           protocol: str, pooled: bool, train_end: int, test_start: int,
                           test_end: int | None, test_drugs: set[str],
                           ) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Calibrated test predictions for one transition.

    frozen: one fit on entries <= train_end whose windows closed before the test period (the
    original protocol). rolling: refit per test entry year on every outcome whose window closed
    before that year -- deployment-realistic (those outcomes are knowable at prediction time) and
    it reaches the 2011-2015 entries the frozen embargo discards, where sponsor history exists.
    Test drugs (first labeled entry >= test_start in any transition) never enter any training fit.
    """
    df_t = split_programs(pool[pool.transition == transition].copy(), train_end, test_start, test_end)
    test = df_t[df_t.split == "test"].copy()
    if test.empty:
        raise ValueError("no test rows")
    candidates = (pool if pooled else pool[pool.transition == transition])
    candidates = candidates[~candidates.drug_id.isin(test_drugs)].copy()
    closes = window_end(candidates.entry_date, candidates.window_years)
    numeric, categorical = _resolve_columns(pool, feature_set, pooled)
    model_key = "pooled" if pooled else transition

    proba = np.full(len(test), np.nan)
    if protocol == "frozen":
        train = candidates[(closes < pd.Timestamp(test_start, 1, 1))
                           & (candidates.entry_date.dt.year <= train_end)]
        model, calibrator, columns = fit_block(train, transition, kind, numeric, categorical, model_key)
        proba = calibrator.predict_proba(log_odds(model.predict_proba(test[columns])[:, 1]))[:, 1]
    else:
        for year in sorted(test.entry_date.dt.year.unique()):
            train = candidates[closes < pd.Timestamp(year, 1, 1)]
            model, calibrator, columns = fit_block(train, transition, kind, numeric, categorical, model_key)
            rows = (test.entry_date.dt.year == year).to_numpy()
            raw = model.predict_proba(test[rows][columns])[:, 1]
            proba[rows] = calibrator.predict_proba(log_odds(raw))[:, 1]
    train_report = train[train.transition == transition]
    return train_report, test, proba


def own_area_benchmark(pool: pd.DataFrame, transition: str, test: pd.DataFrame, protocol: str,
                       train_end: int, test_start: int, test_drugs: set[str]) -> np.ndarray:
    """Disease-area rates on our own label, using exactly the information set the model gets:
    the frozen training years, or (rolling) outcomes closed before each test row's entry year."""
    rows = pool[(pool.transition == transition) & ~pool.drug_id.isin(test_drugs)]
    closes = window_end(rows.entry_date, rows.window_years)
    if protocol == "frozen":
        closed = rows[(closes < pd.Timestamp(test_start, 1, 1)) & (rows.entry_date.dt.year <= train_end)]
        rates = closed.groupby("disease_area").label.mean()
        return test.disease_area.map(rates).fillna(closed.label.mean()).to_numpy()
    out = np.full(len(test), np.nan)
    for year in sorted(test.entry_date.dt.year.unique()):
        closed = rows[closes < pd.Timestamp(year, 1, 1)]
        rates = closed.groupby("disease_area").label.mean()
        mask = (test.entry_date.dt.year == year).to_numpy()
        out[mask] = test[mask].disease_area.map(rates).fillna(closed.label.mean()).to_numpy()
    return out


def evaluate_predictions(train_report: pd.DataFrame, test: pd.DataFrame, proba: np.ndarray,
                         own_area: np.ndarray, bio_flat: float, bio_area: pd.Series, kind: str,
                         feature_set: str, protocol: str, pooled: bool) -> dict:
    frac_pos, mean_pred = calibration_curve(test.label, proba, n_bins=5, strategy="quantile")
    area_name = "train-years area rate" if protocol == "frozen" else "rolling area rate"
    benchmarks = {
        "BIO by area": test.disease_area.map(bio_area).fillna(bio_flat).to_numpy(),  # Unknown -> flat rate
        "BIO flat rate": np.full(len(test), bio_flat),
        area_name: own_area,
    }
    y = test.label.to_numpy()
    model_sq_err = (proba - y) ** 2
    brier_model = model_sq_err.mean()
    vs = {}
    for name, bench in benchmarks.items():
        brier_bench = brier_score_loss(y, bench)
        lo, hi = clustered_bootstrap_ci(model_sq_err - (bench - y) ** 2, test.drug_id.to_numpy())
        vs[name] = {"brier": brier_bench, "skill": 1 - brier_model / brier_bench, "diff": brier_model - brier_bench,
                    "diff_ci": (lo, hi), "log_loss": clipped_log_loss(y, bench)}

    return {
        "model": kind, "features": feature_set, "protocol": protocol, "pooled": pooled,
        "n_train": len(train_report), "n_test": len(test),
        "train_years": (int(train_report.entry_date.dt.year.min()), int(train_report.entry_date.dt.year.max())),
        "test_years": (int(test.entry_date.dt.year.min()), int(test.entry_date.dt.year.max())),
        "train_positive_rate": train_report.label.mean(), "test_positive_rate": test.label.mean(),
        "brier_model": brier_model,
        "vs_benchmarks": vs,
        "log_loss_model": clipped_log_loss(y, proba),
        "log_loss_area": clipped_log_loss(y, own_area),
        "calibration_curve": list(zip(mean_pred.round(3), frac_pos.round(3))),
        "bio_flat": bio_flat,
    }


def plot_calibration(results: dict, transition: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="perfectly calibrated")
    xs, ys = zip(*results["calibration_curve"])
    ax.plot(xs, ys, "o-", label=results["model"])
    ax.plot(results["bio_flat"], results["test_positive_rate"], "s", color="tab:orange", markersize=9,
            label=f"BIO 2021 flat rate ({results['bio_flat']:.3f})")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed advance rate")
    lo, hi = results["test_years"]
    ax.set_title(f"{TITLES[transition]}: calibration, test entries {lo}–{hi}")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved calibration plot -> {out}")


def results_rows(transition: str, r: dict) -> list[dict]:
    base = {"transition": transition, "model": r["model"], "features": r["features"],
            "protocol": r["protocol"], "pooled": r["pooled"],
            "n_train": r["n_train"], "n_test": r["n_test"],
            "train_years": "-".join(map(str, r["train_years"])), "test_years": "-".join(map(str, r["test_years"])),
            "train_rate": round(r["train_positive_rate"], 4), "test_rate": round(r["test_positive_rate"], 4),
            "model_brier": round(r["brier_model"], 4), "model_log_loss": round(r["log_loss_model"], 4)}
    return [{**base, "benchmark": name, "benchmark_brier": round(v["brier"], 4), "benchmark_log_loss": round(v["log_loss"], 4), "skill": round(v["skill"], 4),
             "model_minus_benchmark": round(v["diff"], 4), "ci_low": round(v["diff_ci"][0], 4),
             "ci_high": round(v["diff_ci"][1], 4)} for name, v in r["vs_benchmarks"].items()]


def print_results(transition: str, r: dict) -> None:
    shape = ("pooled" if r["pooled"] else "per-transition") + f", {r['protocol']}"
    print(f"\n=== {TITLES[transition]} ({r['model']}, {r['features']} features, {shape}) ===")
    final = " (final refit)" if r["protocol"] == "rolling" else ""
    print(f"n_train={r['n_train']}{final} ({r['train_years'][0]}-{r['train_years'][1]}, rate {r['train_positive_rate']:.3f})  "
          f"n_test={r['n_test']} ({r['test_years'][0]}-{r['test_years'][1]}, rate {r['test_positive_rate']:.3f})")
    print(f"Brier -- model: {r['brier_model']:.4f}")
    for name, v in r["vs_benchmarks"].items():
        lo, hi = v["diff_ci"]
        print(f"  vs {name:22s} {v['brier']:.4f}  skill {v['skill']:+.1%}  "
              f"model minus benchmark {v['diff']:+.4f} (95% CI {lo:+.4f} to {hi:+.4f}, drug bootstrap)")
    print(f"Log loss -- model: {r['log_loss_model']:.4f}  area baseline: {r['log_loss_area']:.4f}")
    print("Calibration curve (mean predicted, observed fraction):", r["calibration_curve"])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--features", type=Path, default=HERE / "output" / "model" / "trial_design_features.csv")
    p.add_argument("--transitions", type=Path, default=HERE / "output" / "labels" / "transitions.csv")
    p.add_argument("--bio", type=Path, default=HERE / "external" / "bio" / "bio2021_phase_transitions.csv")
    p.add_argument("--model", choices=["logistic", "lightgbm"], help="override the default for the selected steps")
    p.add_argument("--feature-set", choices=sorted(FEATURE_SETS), default="safe",
                   help="safe: only features verifiable at phase entry (default); full: adds the "
                        "snapshot-text and design fields for comparison")
    p.add_argument("--protocol", choices=["rolling", "frozen"], default="rolling",
                   help="rolling (default): refit per test year on outcomes whose windows closed "
                        "by then; frozen: single fit on pre-2016-closed outcomes (original protocol)")
    p.add_argument("--per-transition", action="store_true",
                   help="fit each transition separately instead of one pooled model with a "
                        "transition feature (pooled wins drug-grouped CV inside train)")
    p.add_argument("--genetic-evidence", type=Path, help="optional retrospective genetic scores")
    p.add_argument("--orphan", type=Path, default=DEFAULT_ORPHAN,
                   help="FDA orphan designation CSV from build_designations.py")
    p.add_argument("--trial-drugs", type=Path, default=DEFAULT_TRIAL_DRUGS,
                   help="trial -> drug map from build_labels.py, for prior-phase history")
    p.add_argument("--out-dir", type=Path, default=HERE / "output" / "model")
    p.add_argument("--transition", choices=TRANSITIONS, action="append",
                   help="step to model (repeatable); default: all three")
    p.add_argument("--train-end", type=int, default=2015, help="last entry year in training")
    p.add_argument("--test-start", type=int, default=2016, help="first entry year in test")
    p.add_argument("--test-end", type=int, help="last entry year in test (default: latest labeled)")
    a = p.parse_args(argv)
    if a.train_end >= a.test_start:
        p.error("--train-end must be before --test-start")
    if a.test_end is not None and a.test_end < a.test_start:
        p.error("--test-end must not be before --test-start")
    return a


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    for path, maker in [(a.features, "build_features.py"), (a.transitions, "build_labels.py"), (a.bio, "build_labels.py"),
                        (a.trial_drugs, "build_labels.py"), (a.orphan, "build_designations.py --fetch")]:
        if not path.is_file():
            print(f"error: {path} not found -- run {maker} first", file=sys.stderr)
            return 1
    features = pd.read_csv(a.features, parse_dates=["start"], low_memory=False)
    transitions = pd.read_csv(a.transitions, parse_dates=["entry_date", "next_date"], low_memory=False)
    trial_drugs = pd.read_csv(a.trial_drugs)
    history = drug_trial_history(features, trial_drugs)
    a.out_dir.mkdir(parents=True, exist_ok=True)

    pool = build_sponsor_pool(features, transitions, orphan_csv=a.orphan, history=history,
                              modality=drug_modality(trial_drugs))
    if a.genetic_evidence:
        scores = pd.read_csv(a.genetic_evidence).set_index("drug_id").genetic_evidence_score
        pool["genetic_evidence_score"] = pool.drug_id.map(scores)
    test_drugs: set[str] = set()
    for t in TRANSITIONS:
        df_t = split_programs(pool[pool.transition == t].copy(), a.train_end, a.test_start, a.test_end)
        test_drugs |= set(df_t[df_t.split == "test"].drug_id)

    rows = []
    for transition in dict.fromkeys(a.transition or TRANSITIONS):
        kind = a.model or default_kind(transition)
        try:
            train_report, test, proba = transition_predictions(
                pool, transition, kind, a.feature_set, a.protocol, not a.per_transition,
                a.train_end, a.test_start, a.test_end, test_drugs)
            own_area = own_area_benchmark(pool, transition, test, a.protocol,
                                          a.train_end, a.test_start, test_drugs)
            results = evaluate_predictions(train_report, test, proba, own_area,
                                           *load_bio_rates(a.bio, transition), kind=kind,
                                           feature_set=a.feature_set, protocol=a.protocol,
                                           pooled=not a.per_transition)
        except ValueError as exc:
            print(f"error: {TITLES[transition]}: {exc}", file=sys.stderr)
            return 1
        print_results(transition, results)
        plot_calibration(results, transition, a.out_dir / f"calibration_{transition}.png")
        rows += results_rows(transition, results)

    filename = "baseline_results.csv" if not a.transition else "results_" + "_".join(dict.fromkeys(a.transition)) + ".csv"
    out = a.out_dir / filename
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
