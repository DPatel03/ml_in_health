import numpy as np
import pandas as pd
import pytest

import build_model as bm

D = pd.Timestamp


@pytest.mark.parametrize("raw,key", [
    ("Novartis Pharmaceuticals", "novartis"),
    ("Genentech, Inc.", "genentech"),
    ("Eli Lilly and Company", "eli lilly"),
    ("Novo Nordisk A/S", "novo nordisk"),
    ("Jiangsu HengRui Medicine Co., Ltd.", "jiangsu hengrui medicine"),
    ("Janssen Research & Development, LLC", "janssen research and development"),
    # ownership clauses are cut, not mapped to the parent (they reflect today's owner, not the trial's)
    ("Seagen, a wholly owned subsidiary of Pfizer", "seagen"),
    ("Wyeth is now a wholly owned subsidiary of Pfizer", "wyeth"),
    ("Sierra Oncology LLC - a GSK company", "sierra oncology"),
    ("AbbVie (prior sponsor, Abbott)", "abbvie"),
])
def test_normalize_sponsor(raw, key):
    assert bm.normalize_sponsor(raw) == key


def test_normalize_sponsor_keeps_different_companies_apart():
    assert bm.normalize_sponsor("Merck & Co., Inc.") != bm.normalize_sponsor("Merck KGaA, Darmstadt, Germany")
    assert bm.normalize_sponsor("(Hypothetical) Bio Inc.") != ""


def _programs() -> pd.DataFrame:
    # sponsor S: A succeeds fast (2006) but only counts once its window closes (2010)
    return pd.DataFrame({
        "name": ["A", "B", "F", "C", "E", "T1"],
        "sponsor": ["s", "s", "s", "s", "s", "t"],
        "entry_date": [D("2005-01-01"), D("2006-01-01"), D("2007-01-01"), D("2010-06-01"), D("2011-06-01"),
                       D("2005-01-01")],
        "next_date": [D("2006-01-01"), pd.NaT, pd.NaT, pd.NaT, pd.NaT, pd.NaT],
        "label": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "window_years": [5] * 6,
    }).set_index("name", drop=False)


def test_track_record_counts_programs_only_once_their_window_closes():
    df = _programs()
    tr = pd.Series(bm.sponsor_track_record(df, k=0), index=df.index)
    assert np.isnan(tr["A"]) and np.isnan(tr["T1"])
    assert np.isnan(tr["F"])  # A's 2006 success is not counted yet in 2007
    assert tr["C"] == 1.0     # A closed 2010-01; B closes 2011-01
    assert tr["E"] == 0.5     # A and B closed


def test_track_record_shrinks_toward_market_rate_known_at_entry():
    df = _programs()
    tr = pd.Series(bm.sponsor_track_record(df, k=5), index=df.index)
    # C: sponsor 1/1, market (A, T1) 1/2 -> (1 + 2.5) / 6
    assert tr["C"] == pytest.approx(3.5 / 6)
    # E: sponsor 1/2, market (A, B, T1) 1/3 -> (1 + 5/3) / 7
    assert tr["E"] == pytest.approx((1 + 5 / 3) / 7)


def _split_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = [  # drug, entry year, in label set, label
        ("X", 2010, True, 1.0), ("X", 2017, True, 0.0),   # older drug: 2017 program must not land in test
        ("Y", 2017, True, 1.0), ("Y", 2020, True, 0.0),
        ("Z", 2009, True, 0.0),
        ("LATE", 2015, True, 0.0), ("Q", 2013, False, 1.0), ("R", 2013, True, np.nan),  # out of the label set / pending
    ]
    transitions = pd.DataFrame({
        "transition": "phase2_to_phase3",
        "drug_id": [r[0] for r in rows],
        "drug_name": [f"drug-{r[0].lower()}" for r in rows],
        "entry_date": [D(f"{r[1]}-03-01") for r in rows],
        "entry_nct_id": [f"NCT{i}" for i in range(len(rows))],
        "next_date": pd.NaT,
        "in_v1_label_set": [r[2] for r in rows],
        "label": [r[3] for r in rows],
        "window_years": 5,
    })
    features = pd.DataFrame({
        "nct_id": transitions.entry_nct_id,
        "lead_sponsor_name": "Acme Pharmaceuticals, Inc.",
        "primary_endpoint_type": "response",
        "biomarker_selected": 0.0,
    })
    return features, transitions


def test_split_keeps_each_drug_on_one_side():
    features, transitions = _split_inputs()
    df = bm.build_program_features(features, transitions, "phase2_to_phase3", orphan_csv=None)
    got = {(d, y): s for d, y, s in zip(df.drug_id, df.entry_date.dt.year, df.split)}
    assert got == {("X", 2010): "train", ("Z", 2009): "train", ("Y", 2017): "test", ("Y", 2020): "test"}
    assert (df.sponsor == "acme").all()


def test_split_embargo_and_test_end():
    features, transitions = _split_inputs()
    df = bm.build_program_features(features, transitions, "phase2_to_phase3", train_end=2009, test_start=2016,
                                   test_end=2018, orphan_csv=None)
    got = {(d, y): s for d, y, s in zip(df.drug_id, df.entry_date.dt.year, df.split)}
    assert got == {("Z", 2009): "train", ("Y", 2017): "test"}


def test_bio_phase3_rate_is_phase3_to_filing_times_filing_to_approval():
    flat, by_area = bm.load_bio_rates(bm.HERE / "external" / "bio" / "bio2021_phase_transitions.csv",
                                      "phase3_to_approval")
    assert flat == pytest.approx(0.578 * 0.906)
    assert by_area["Oncology"] == pytest.approx(0.477 * 0.92)


def test_approval_training_window_must_close_before_test_start():
    df = pd.DataFrame({"drug_id": list("abcd"), "window_years": [7] * 4,
                       "entry_date": pd.to_datetime(["2008-12-31", "2009-01-01", "2015-01-01", "2016-01-01"])})
    split = bm.split_programs(df, 2015, 2016, None)
    assert dict(zip(split.drug_id, split.split)) == {"a": "train", "d": "test"}


def test_watchlist_excludes_already_observed_phase3():
    from build_watchlist import build_pending_features

    features, transitions = _split_inputs()
    transitions["outcome"] = "pending"
    transitions["next_date"] = D("2024-01-01")
    transitions.loc[0, "next_date"] = pd.NaT
    pending = build_pending_features(features, transitions)
    assert pending.entry_nct_id.tolist() == [features.nct_id.iat[0]]


def test_chain_forward_multiplies_only_later_steps():
    from build_watchlist import chain_forward

    rates = {"phase1_to_phase2": pd.Series({"A": 0.9}), "phase2_to_phase3": pd.Series({"A": 0.5}),
             "phase3_to_approval": pd.Series({"A": 0.4})}
    flat = {"phase1_to_phase2": 0.9, "phase2_to_phase3": 0.3, "phase3_to_approval": 0.2}
    area = pd.Series(["A", "missing"])
    assert chain_forward("phase1_to_phase2", area, rates, flat) == pytest.approx([0.2, 0.06])
    assert chain_forward("phase2_to_phase3", area, rates, flat) == pytest.approx([0.4, 0.2])
    assert chain_forward("phase3_to_approval", area, rates, flat) == pytest.approx([1.0, 1.0])


def test_label_gap_covers_later_steps_and_missing_benchmarks_are_unreliable():
    from build_watchlist import max_label_gap

    gaps = {"phase1_to_phase2": pd.Series({"A": 0.01}), "phase2_to_phase3": pd.Series({"A": -0.02}),
            "phase3_to_approval": pd.Series({"A": -0.2})}
    got = max_label_gap("phase1_to_phase2", pd.Series(["A", "missing"]), gaps)
    assert got[0] == pytest.approx(0.2)
    assert not got[1] <= 0.05


def test_classify_endpoint_priority():
    from build_features import classify_endpoint

    assert classify_endpoint("Overall Survival") == "survival"
    assert classify_endpoint("Objective Response Rate (ORR)") == "response"
    assert classify_endpoint("Dose-limiting toxicities") == "safety"
    assert classify_endpoint("Change in blood pressure") == "other"


def test_prior_phase_history_needs_trials_started_and_registered_before_entry():
    features = pd.DataFrame({
        "nct_id": ["N1", "N2", "N3", "N4", "N5"],
        "phase": ["PHASE1", "PHASE1", "PHASE1", "PHASE2", "PHASE1/PHASE2"],
        # N1 predates the 2005 label cutoff; N3 started early but was registered after E's entry
        "start": [D("2003-01-01"), D("2009-01-01"), D("2008-01-01"), D("2006-01-01"), D("2013-01-01")],
        "study_first_submitted_date": ["2003-02-01", "2009-02-01", "2013-01-01", "2006-02-01", "2013-02-01"],
    })
    trial_drugs = pd.DataFrame({"nct_id": ["N1", "N2", "N3", "N4", "N5"], "drug_id": ["D", "D", "E", "F", "F"]})
    history = bm.drug_trial_history(features, trial_drugs)
    targets = pd.DataFrame({
        "transition": ["phase2_to_phase3", "phase2_to_phase3", "phase3_to_approval", "phase1_to_phase2"],
        "drug_id": ["D", "E", "F", "D"],
        "entry_date": [D("2007-01-01"), D("2012-01-01"), D("2012-01-01"), D("2003-01-01")],
    })
    got = bm.attach_prior_phase_features(targets, history).set_index(["transition", "drug_id"])
    d = got.loc[("phase2_to_phase3", "D")]
    assert d.has_prior_phase_history == 1.0 and d.years_since_prior_phase == pytest.approx(4.0, abs=0.01)
    assert got.loc[("phase2_to_phase3", "E")].has_prior_phase_history == 0.0
    # Phase 3 entry looks back at Phase 2 (incl. 1/2) only, and only trials started before entry
    assert got.loc[("phase3_to_approval", "F")].years_since_prior_phase == pytest.approx(6.0, abs=0.01)
    assert got.loc[("phase1_to_phase2", "D")].has_prior_phase_history == 0.0
    assert "prior_phase_success" not in got.columns


def test_missing_orphan_file_is_an_error_not_a_silent_zero(tmp_path):
    programs = pd.DataFrame({"drug_name": ["x"], "entry_date": [D("2010-01-01")]})
    with pytest.raises(FileNotFoundError):
        bm.attach_orphan_designation(programs, tmp_path / "missing.csv")
    assert bm.attach_orphan_designation(programs, None).has_orphan_designation.tolist() == [0.0]


@pytest.mark.parametrize("criteria,expected", [
    ("Inclusion Criteria:\n- Documented EGFR exon 19 deletion\nExclusion Criteria:\n- Pregnancy", True),
    ("Inclusion Criteria:\n- HER2-positive breast cancer", True),
    ("Inclusion Criteria: HER2-negative breast cancer", True),
    ("Inclusion Criteria: EGFR mutation not required", False),
    ("Inclusion Criteria: regardless of BRCA mutation status", False),
    ("Inclusion Criteria: biomarker testing optional", False),
    ("Inclusion Criteria: Age 18+\nExclusion: known BRCA mutation", False),
    ("Inclusion Criteria: Age 18+\nExclusion Criteria\nBRCA mutation", False),
    ("Inclusion Criteria: EGFR mutation not required; HER2-positive required", True),
    ("Inclusion Criteria:\n- KRAS G12C mutation\n", True),
    ("Inclusion Criteria:\n- eGFR >= 60 mL/min/1.73m2", False),
    ("Inclusion Criteria:\n- EGFR >= 45 mL/min", False),
    ("Inclusion Criteria:\n- Age 18+\nExclusion Criteria:\n- Positive for HIV\n- Known BRCA mutation", False),
    ("Inclusion Criteria:\n- Alkaline phosphatase < 2.5 x ULN", False),
    ("Inclusion Criteria:\n- Chronic HCV genotype 1 infection", False),
    # AACT text exports encode line breaks as "~": it must separate clauses like a newline, so an
    # optional-marker bullet can't suppress a genuine requirement in its neighbor
    ("Inclusion Criteria:~- BRAF V600E mutation~- with or without prior chemotherapy", True),
    ("Inclusion Criteria:~- Age 18+~Exclusion Criteria:~- Known BRCA mutation", False),
])
def test_biomarker_selection_reads_inclusion_criteria_only(criteria, expected):
    from build_features import is_biomarker_selected

    assert is_biomarker_selected(criteria) is expected


def test_guarded_platt_never_inverts_a_signal_free_model():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1, 400).reshape(-1, 1)
    y_anti = pd.Series((z[:, 0] + rng.normal(0, 0.5, 400) < 0).astype(float))  # anti-correlated
    cal = bm.guarded_platt(z, y_anti)
    assert cal.coef_[0, 0] == 1.0  # slope guard engaged: ordering kept, level recentred
    assert abs(cal.predict_proba(z)[:, 1].mean() - y_anti.mean()) < 0.05
    y_signal = pd.Series((z[:, 0] + rng.normal(0, 0.5, 400) > 0).astype(float))
    assert bm.guarded_platt(z, y_signal).coef_[0, 0] > 0  # normal Platt untouched


def test_drug_modality_majority_vote_and_missing_column():
    td = pd.DataFrame({"drug_id": ["A", "A", "A", "B", "C"],
                       "intervention_type": ["BIOLOGICAL", "GENETIC", "DRUG", "DRUG", "BIOLOGICAL"]})
    got = bm.drug_modality(td)
    assert got.to_dict() == {"A": 1.0, "B": 0.0, "C": 1.0}
    assert bm.drug_modality(pd.DataFrame({"drug_id": ["A"]})).empty


def test_rolling_area_benchmark_uses_only_window_closed_outcomes():
    pool = pd.DataFrame({
        "transition": "phase2_to_phase3",
        "drug_id": ["X", "Y"],
        "entry_date": [D("2006-06-01"), D("2012-06-01")],
        "window_years": [5, 5],                      # windows close 2011 and 2017
        "label": [1.0, 0.0],
        "disease_area": ["Oncology", "Oncology"],
    })
    test = pd.DataFrame({"entry_date": [D("2016-03-01"), D("2018-03-01")],
                         "disease_area": ["Oncology", "Oncology"]})
    got = bm.own_area_benchmark(pool, "phase2_to_phase3", test, "rolling",
                                train_end=2015, test_start=2016, test_drugs=set())
    assert got.tolist() == [1.0, 0.5]  # 2016 sees only X closed; 2018 sees X and Y
    frozen = bm.own_area_benchmark(pool, "phase2_to_phase3", test, "frozen",
                                   train_end=2015, test_start=2016, test_drugs=set())
    assert frozen.tolist() == [1.0, 1.0]  # frozen never learns Y


def test_safe_feature_set_contains_no_snapshot_text_or_design_fields():
    snapshot_fields = {"number_of_arms", "biomarker_selected", "allocation", "intervention_model",
                       "masking", "primary_purpose", "primary_endpoint_type"}
    safe_numeric, safe_categorical = bm.FEATURE_SETS["safe"]
    assert not snapshot_fields & set(safe_numeric + safe_categorical)
    full_numeric, full_categorical = bm.FEATURE_SETS["full"]
    assert snapshot_fields <= set(full_numeric + full_categorical)


def test_benchmark_log_loss_is_clipped_not_infinite():
    y = np.array([1.0, 0.0])
    assert np.isfinite(bm.clipped_log_loss(y, np.array([0.0, 1.0])))
    assert bm.clipped_log_loss(y, np.array([0.9, 0.1])) == pytest.approx(-np.log(0.9), rel=1e-6)


def test_parse_oopd_export_keeps_withdrawn_designations(tmp_path):
    from build_designations import parse_oopd_export

    raw = tmp_path / "orphan_raw.xls"
    raw.write_text("""<table>
        <tr><th>Generic Name</th><th>Trade Name</th><th>Date Designated</th>
            <th>Date Designation Withdrawn or Revoked</th><th>Orphan Designation Status</th>
            <th>Orphan Designation</th></tr>
        <tr><td>drugactive</td><td>Brand A</td><td>01/01/2010</td><td></td>
            <td>Designated</td><td>rare disease</td></tr>
        <tr><td>drugwithdrawn</td><td>Brand W</td><td>01/01/2008</td><td>06/01/2012</td>
            <td>Designated/Designation Withdrawn or Revoked</td><td>other disease</td></tr>
    </table>""", encoding="utf-8")
    got = parse_oopd_export(raw)
    assert sorted(got.generic_name) == ["drugactive", "drugwithdrawn"]
    withdrawn = got.set_index("generic_name").loc["drugwithdrawn"]
    assert withdrawn.withdrawn_date == D("2012-06-01")


def test_orphan_designation_requires_date_before_entry():
    from build_designations import orphan_at_entry

    designations = pd.DataFrame({
        "generic_name": ["pembrolizumab", "pembrolizumab"],
        "trade_name": ["Keytruda", None],
        "designation_date": [pd.Timestamp("2013-01-01"), pd.Timestamp("2020-01-01")],
        "withdrawn_date": [pd.NaT, pd.NaT],
        "status": ["Designated", "Designated"],
        "indication": ["melanoma", "later"],
    })
    names = pd.Series(["Keytruda", "Keytruda", "unknown-drug"])
    entries = pd.Series([pd.Timestamp("2012-01-01"), pd.Timestamp("2015-01-01"), pd.Timestamp("2015-01-01")])
    got = orphan_at_entry(names, entries, designations)
    assert got.tolist() == [0.0, 1.0, 0.0]


def test_orphan_withdrawal_does_not_cancel_other_active_designations():
    from build_designations import orphan_at_entry
    designations = pd.DataFrame({
        "generic_name": ["drugx", "drugx"], "trade_name": [None, None],
        "designation_date": [D("2000-01-01"), D("2004-01-01")],
        "withdrawn_date": [D("2005-01-01"), pd.NaT],
        "status": ["Designated/Designation Withdrawn or Revoked", "Designated"],
    })
    assert orphan_at_entry(pd.Series(["drugx"]), pd.Series([D("2010-01-01")]), designations).tolist() == [1.0]
    assert orphan_at_entry(pd.Series(["drugx"]), pd.Series([D("2005-01-01")]), designations.iloc[:1]).tolist() == [0.0]
