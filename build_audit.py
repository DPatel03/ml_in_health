"""Decompose the Phase 2 -> 3 result: how much of the edge over BIO is real per-drug skill?

The headline comparison (model vs BIO 2021 area rates) mixes three things the label audit
flagged: (a) our five-year registered-trial label has a lower base rate than what BIO
measures, so any predictor calibrated to our label beats BIO's rates on our label;
(b) the "Others" disease area cannot area-match and concentrates false failures; and
(c) several features come from the current registry snapshot, which sponsors can amend
after a trial starts.

This script scores, on the identical test split used by build_model.py:
  - a constant prediction at the training base rate (quantifies the base-rate artifact);
  - the committed full feature set;
  - an entry-time-safe set (sponsor track record, prior-phase history, orphan
    designation, phase, disease area) with every snapshot-text field removed;
  - the snapshot-only complement (design fields, endpoint type, biomarker keywords);
each as LightGBM and logistic, against the BIO benchmarks and our own-label area rates,
with and without the "Others" area. Writes a results table and a two-panel summary figure.

A final seven-year-window check relabels the transition where the label's base rate matches
BIO's, so the BIO comparison is apples-to-apples on success definition.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import build_model as bm

HERE = Path(__file__).resolve().parent
TRANSITION = "phase2_to_phase3"

SNAPSHOT_NUMERIC = ["number_of_arms", "biomarker_selected"]
SNAPSHOT_CATEGORICAL = ["allocation", "intervention_model", "masking", "primary_purpose",
                        "primary_endpoint_type"]
CONFIGS = {
    "full feature set": bm.FEATURE_SETS["full"],
    "entry-time-safe features": bm.FEATURE_SETS["safe"],
    "snapshot-only features": (SNAPSHOT_NUMERIC, SNAPSHOT_CATEGORICAL),
}

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE_AXIS, SURFACE, BLUE = "#e1e0d9", "#c3c2b7", "#fcfcfb", "#2a78d6"


def fit_config(train: pd.DataFrame, test: pd.DataFrame, numeric: list[str],
               categorical: list[str], kind: str) -> np.ndarray:
    columns = numeric + categorical
    model = bm.make_model(kind, numeric, TRANSITION, categorical)
    model.fit(train[columns], train.label)
    proba = model.predict_proba(test[columns])[:, 1]
    # both families recalibrated, matching build_model.fit_and_evaluate
    calibrator = bm.fit_calibrator(model, train, columns)
    return calibrator.predict_proba(bm.log_odds(proba))[:, 1]


def score(predictions: dict[str, np.ndarray], benchmarks: dict[str, np.ndarray],
          y: np.ndarray, drugs: np.ndarray, keep: np.ndarray) -> pd.DataFrame:
    rows = []
    for name, proba in predictions.items():
        sq = (proba - y) ** 2
        row = {"predictor": name, "brier": sq[keep].mean()}
        for bench_name, bench in benchmarks.items():
            diff = (sq - (bench - y) ** 2)[keep]
            lo, hi = bm.clustered_bootstrap_ci(diff, drugs[keep])
            row[f"diff_vs_{bench_name}"] = diff.mean()
            row[f"ci_low_vs_{bench_name}"] = lo
            row[f"ci_high_vs_{bench_name}"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def window_check(features: pd.DataFrame, transitions: pd.DataFrame, history: pd.DataFrame,
                 snapshot: pd.Timestamp, out_dir: Path, window_years: int = 7,
                 modality: pd.Series | None = None) -> None:
    """Rescore Phase 2 -> 3 with a seven-year success window, where the label's base rate
    (~28.6%) matches BIO's 28.9% -- removing the base-rate artifact from the comparison.
    Training windows must still close before 2016, so training entries stop at 2008."""
    t = transitions.copy()
    sel = (t.transition == TRANSITION).to_numpy()
    end = bm.window_end(t.entry_date, pd.Series(window_years, index=t.index))
    relabelable = ((end <= snapshot) & (t.outcome != "already_past")).to_numpy()
    label = (t.next_date.notna() & (t.next_date <= end)).astype(float).to_numpy()
    t.loc[sel, "label"] = np.where(relabelable[sel], label[sel], np.nan)
    t.loc[sel, "window_years"] = window_years

    pool = bm.build_sponsor_pool(features, t, orphan_csv=bm.DEFAULT_ORPHAN, history=history,
                                 modality=modality)
    df = bm.split_programs(pool[pool.transition == TRANSITION].copy(), 2015, 2016, None)
    train, test = df[df.split == "train"], df[df.split == "test"]
    y, drugs = test.label.to_numpy(), test.drug_id.to_numpy()
    print(f"\n=== {window_years}-year window check (label base rate aligned with BIO) ===")
    print(f"n_train={len(train)} (rate {train.label.mean():.4f})  "
          f"n_test={len(test)} (rate {test.label.mean():.4f})")

    bio_flat, bio_area = bm.load_bio_rates(HERE / "external/bio/bio2021_phase_transitions.csv",
                                           TRANSITION)
    train_rate = train.label.mean()
    area_rate = train.groupby("disease_area").label.mean()
    benchmarks = {
        "BIO by area": test.disease_area.map(bio_area).fillna(bio_flat).to_numpy(),
        "train-years area rate": test.disease_area.map(area_rate).fillna(train_rate).to_numpy(),
    }
    predictions = {"constant at train base rate": np.full(len(test), train_rate)}
    for config in ("entry-time-safe features", "full feature set"):
        numeric, categorical = CONFIGS[config]
        predictions[f"{config} / lightgbm"] = fit_config(train, test, numeric, categorical, "lightgbm")

    table = score(predictions, benchmarks, y, drugs, np.ones(len(test), dtype=bool))
    out_csv = out_dir / f"audit_{TRANSITION}_window{window_years}.csv"
    table.round(4).to_csv(out_csv, index=False)
    print(f"wrote {out_csv}")
    for bench in benchmarks:
        print(f"\nBrier difference vs {bench}:")
        for _, r in table.iterrows():
            print(f"  {r.predictor:42s} {r[f'diff_vs_{bench}']:+.4f} "
                  f"[{r[f'ci_low_vs_{bench}']:+.4f}, {r[f'ci_high_vs_{bench}']:+.4f}]")


def plot_decomposition(table: pd.DataFrame, train_rate: float, n_test: int, out: Path) -> None:
    """Point-range chart: the same four predictors against the headline and honest baselines."""
    rows = ["constant at train base rate", "snapshot-only features / lightgbm",
            "full feature set / lightgbm", "entry-time-safe features / lightgbm"]
    labels = [f"Constant at train base rate ({train_rate:.1%})",
              "Snapshot-only features\n(design, endpoint, biomarker)",
              "Full feature set (safe + snapshot)",
              "Entry-time-safe features\n(sponsor, prior phase, orphan,\nmodality, area)"]
    panels = [("BIO by area", "vs BIO 2021 area rates (headline)"),
              ("train-years area rate", "vs own-label area rates (honest baseline)")]
    sub = table.set_index("predictor").loc[rows]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    ypos = np.arange(len(rows))[::-1]
    for ax, (bench, title) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        diff = sub[f"diff_vs_{bench}"].to_numpy()
        lo = sub[f"ci_low_vs_{bench}"].to_numpy()
        hi = sub[f"ci_high_vs_{bench}"].to_numpy()
        ax.axvline(0, color=BASELINE_AXIS, linewidth=1, zorder=1)
        for y0, d, l, h, name in zip(ypos, diff, lo, hi, rows):
            color = BLUE if name.startswith("entry-time-safe") else MUTED
            ax.plot([l, h], [y0, y0], color=color, linewidth=2, zorder=2,
                    solid_capstyle="round")
            ax.plot(d, y0, "o", color=color, markersize=8, zorder=3)
            ax.annotate(f"{d:+.4f}", (d, y0), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=8, color=INK2)
        ax.set_title(title, fontsize=10, color=INK, loc="left", pad=14)
        ax.set_xlim(-0.025, 0.012)
        ax.set_ylim(-0.6, len(rows) - 0.25)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(axis="x", color=GRID, linewidth=0.75)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_yticks(ypos, labels, fontsize=9, color=INK)
    axes[0].set_xlabel("Brier difference, 95% CI (negative = better than benchmark)",
                       fontsize=8.5, color=INK2, loc="left")
    fig.suptitle("Phase 2 → 3: the edge over BIO is mostly base rate — "
                 "the residual per-drug skill is small and borderline",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.0, f"Test entries 2016–2021, {n_test} programs; drug-clustered "
             "bootstrap; LightGBM with out-of-fold Platt calibration.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(out, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"saved figure -> {out}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", type=Path, default=HERE / "output" / "model")
    a = p.parse_args(argv)

    features = pd.read_csv(HERE / "output/model/trial_design_features.csv",
                           parse_dates=["start"], low_memory=False)
    transitions = pd.read_csv(HERE / "output/labels/transitions.csv",
                              parse_dates=["entry_date", "next_date"], low_memory=False)
    trial_drugs = pd.read_csv(HERE / "output/labels/trial_drugs.csv")
    history = bm.drug_trial_history(features, trial_drugs)
    modality = bm.drug_modality(trial_drugs)
    pool = bm.build_sponsor_pool(features, transitions, orphan_csv=bm.DEFAULT_ORPHAN, modality=modality,
                                 history=history)
    df = bm.split_programs(pool[pool.transition == TRANSITION].copy(), 2015, 2016, None)
    train, test = df[df.split == "train"], df[df.split == "test"]
    y, drugs = test.label.to_numpy(), test.drug_id.to_numpy()
    print(f"n_train={len(train)} (rate {train.label.mean():.4f})  "
          f"n_test={len(test)} (rate {test.label.mean():.4f})")

    bio_flat, bio_area = bm.load_bio_rates(HERE / "external/bio/bio2021_phase_transitions.csv",
                                           TRANSITION)
    train_rate = train.label.mean()
    area_rate = train.groupby("disease_area").label.mean()
    benchmarks = {
        "BIO by area": test.disease_area.map(bio_area).fillna(bio_flat).to_numpy(),
        "train-years area rate": test.disease_area.map(area_rate).fillna(train_rate).to_numpy(),
    }
    predictions = {"constant at train base rate": np.full(len(test), train_rate),
                   "BIO by area": benchmarks["BIO by area"]}
    for config, (numeric, categorical) in CONFIGS.items():
        for kind in ("lightgbm", "logistic"):
            predictions[f"{config} / {kind}"] = fit_config(train, test, numeric, categorical, kind)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    everything = np.ones(len(test), dtype=bool)
    full = score(predictions, benchmarks, y, drugs, everything)
    ex_others = score(predictions, benchmarks, y, drugs,
                      (test.disease_area != "Others").to_numpy())
    table = full.merge(ex_others, on="predictor", suffixes=("", "_ex_others"))
    out_csv = a.out_dir / f"audit_{TRANSITION}.csv"
    table.round(4).to_csv(out_csv, index=False)
    print(f"wrote {out_csv}")

    for bench in benchmarks:
        print(f"\nBrier difference vs {bench} (full test set / excluding Others):")
        for _, r in table.iterrows():
            print(f"  {r.predictor:42s} {r[f'diff_vs_{bench}']:+.4f} "
                  f"[{r[f'ci_low_vs_{bench}']:+.4f}, {r[f'ci_high_vs_{bench}']:+.4f}]  /  "
                  f"{r[f'diff_vs_{bench}_ex_others']:+.4f} "
                  f"[{r[f'ci_low_vs_{bench}_ex_others']:+.4f}, {r[f'ci_high_vs_{bench}_ex_others']:+.4f}]")

    plot_decomposition(table, train_rate, len(test), a.out_dir / f"audit_{TRANSITION}.png")

    snapshot = pd.Timestamp(json.loads(
        (HERE / "output/labels/summary.json").read_text())["snapshot"])
    window_check(features, transitions, history, snapshot, a.out_dir, modality=modality)
    return 0


if __name__ == "__main__":
    sys.exit(main())
