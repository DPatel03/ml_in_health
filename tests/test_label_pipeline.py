import pandas as pd
import pytest

from label_pipeline import areas, bio, chembl, drugs, labels, names
from label_pipeline.aact import AactTables

SNAPSHOT = pd.Timestamp("2026-10-01")
D = pd.Timestamp


# ---------- names ----------

def test_compact_and_salts():
    assert names.compact("MK-3475") == "mk3475"
    assert names.compact("[14C]-Abemaciclib") == "abemaciclib"
    assert names.strip_salt("Naltrexone Hydrochloride") == "Naltrexone"
    assert names.strip_salt("Sodium") == "Sodium"  # never strip a name down to nothing


def test_name_keys_cover_parentheses_doses_and_forms():
    keys = names.name_keys("Pembrolizumab (MK-3475) 200 mg IV infusion")
    assert {"pembrolizumab", "mk3475"} <= keys
    assert not any(k.isdigit() for k in keys)


@pytest.mark.parametrize("name,combo,not_drug", [
    ("Drug A + Drug B", True, False), ("FOLFOX regimen", True, False), ("Placebo", False, True),
    ("Matching placebo tablets", False, True), ("Pembrolizumab", False, False),
    # commas in single products must not look like combinations
    ("Zoster Vaccine, Live", False, False), ("AN2728 Cream, 2%", False, False),
    ("UK-390,957", False, False), ("Nexavar (Sorafenib, BAY43-9006)", False, False),
    # real comma-separated multi-drug lists still count
    ("belinostat, carboplatin, paclitaxel", True, False),
    # a slash in a dose or rate is not a second drug
    ("Drug X 10 mg/mL solution", False, False), ("DRUGY-100 100 mg/5 mL injection", False, False),
    ("Insulin glargine 100 units/mL", False, False), ("ABC123 5 mg/kg", False, False),
    ("XY-10 20 mg/day", False, False),
    # real slash-separated drug pairs still count, including L-/H- stereoprefixed second components
    ("paclitaxel/carboplatin", True, False), ("amlodipine/losartan", True, False),
    ("Carbidopa/L-Dopa", True, False), ("ND-12/H-6", True, False),
])
def test_name_flags(name, combo, not_drug):
    assert names.is_combination(name) is combo
    assert names.is_not_a_drug(name) is not_drug


def test_research_code():
    assert names.is_research_code("ly2189265")
    assert not names.is_research_code("cd20")


# ---------- chembl ----------

def test_synonym_index_maps_salts_to_parent_and_drops_ambiguous_names():
    mols = [
        {"molecule_chembl_id": "C1", "pref_name": "DRUGONE", "molecule_hierarchy": {"parent_chembl_id": "C1"},
         "molecule_synonyms": [{"molecule_synonym": "ABC-123", "synonyms": "ABC-123"},
                               {"molecule_synonym": "SHARED", "synonyms": "SHARED"}]},
        {"molecule_chembl_id": "C1S", "pref_name": "DRUGONE HYDROCHLORIDE", "molecule_hierarchy": {"parent_chembl_id": "C1"},
         "molecule_synonyms": []},
        {"molecule_chembl_id": "C2", "pref_name": "DRUGTWO", "molecule_hierarchy": None,
         "molecule_synonyms": [{"molecule_synonym": "SHARED", "synonyms": "SHARED"}]},
    ]
    index, display = chembl.build_synonym_index(mols)
    assert index["abc123"] == "C1"
    assert index["drugonehydrochloride"] == "C1"
    assert index["drugtwo"] == "C2"
    assert "shared" not in index
    assert display["C1"] == "drugone"


# ---------- bio ----------

BIO_TEXT = "\n".join([
    "All indications 4414 52.0% 4933 28.9% 1928 57.8% 1453 90.6%",
    "Oncology 1628 48.8% 1732 24.6% 495 47.7% 324 92.0%",
    "Oncology 4179 5.3% 2551 10.8% 819 43.9% 324 92.0%",  # later LOA table: must be ignored
    "Gastroenterology* 186 8.3% 141 17.8% 68 51.9% 33 90.9%",
])


def test_bio_rows_keep_first_occurrence_and_strip_footnote_marks():
    rows = pd.DataFrame(bio.parse_rows(BIO_TEXT))
    onc = rows[(rows.disease_area == "Oncology") & (rows.transition == "phase1_to_phase2")]
    assert onc.success_rate.tolist() == [0.488]
    assert "Gastroenterology" in set(rows.disease_area)


def test_bio_benchmark_combines_phase3_and_nda_steps():
    bench = bio.benchmark(pd.DataFrame(bio.parse_rows(BIO_TEXT)))
    row = bench[(bench.disease_area == "All indications") & (bench.transition == "phase3_to_approval")]
    assert row.bio_rate.iat[0] == pytest.approx(0.578 * 0.906)
    assert row.bio_n.iat[0] == 1928


def test_bio_validate_rejects_bad_extraction():
    bad = pd.DataFrame(bio.parse_rows(BIO_TEXT.replace("52.0%", "92.0%")))
    with pytest.raises(ValueError, match="looks wrong"):
        bio.validate(bad)


# ---------- drug resolution ----------

@pytest.fixture
def resolver() -> drugs.Resolver:
    return drugs.Resolver(chembl_index={"pembrolizumab": "CHEMBL_P", "mk3475": "CHEMBL_P", "drugx": "CHEMBL_X"},
                          chembl_names={"CHEMBL_P": "pembrolizumab", "CHEMBL_X": "drugx"},
                          fda_index={"oldgeneric": "FDA:oldgeneric"}, fda_names={"FDA:oldgeneric": "oldgeneric"})


@pytest.mark.parametrize("name,alts,expected", [
    ("MK-3475", [], ("CHEMBL_P", drugs.Source.CHEMBL)),
    ("Study antibody", ["Pembrolizumab"], ("CHEMBL_P", drugs.Source.CHEMBL_ALT)),
    ("Oldgeneric 10 mg tablets", [], ("FDA:oldgeneric", drugs.Source.FDA)),
    ("ZZ-99887", [], ("CODE:zz99887", drugs.Source.CODE)),
    ("Mysterycompound", [], ("NAME:mysterycompound", drugs.Source.NAME)),
])
def test_resolver_order(resolver, name, alts, expected):
    assert resolver.resolve(name, alts) == expected


def test_resolver_refuses_names_pointing_at_two_drugs(resolver):
    assert resolver.resolve("pembrolizumab (drugx)", []) is None


# ---------- labels ----------

def test_classify_outcomes():
    cfg_years = pd.Series([5, 5, 5, 5, 5])
    entry = pd.Series([D("2010-01-01"), D("2010-01-01"), D("2024-01-01"), D("2012-01-01"), D("2012-01-01")])
    nxt = pd.Series([D("2013-01-01"), pd.NaT, D("2025-01-01"), D("2011-06-01"), D("2012-01-01")])
    out = labels.classify(entry, nxt, cfg_years, SNAPSHOT).tolist()
    # same-day next step: known the moment the program enters, so it's not a prediction
    assert out == ["advanced", "not_advanced", "pending", "already_past", "already_past"]


def test_approval_step_gets_extra_years():
    cfg = labels.LabelConfig(snapshot=SNAPSHOT, window_years=5, approval_extra_years=2)
    assert cfg.years_for("phase3_to_approval") == 7
    assert cfg.years_for("phase2_to_phase3") == 5


def _tables() -> AactTables:
    trials = pd.DataFrame({
        "nct_id": ["T1", "T2", "T3", "T4", "T5", "T6"],
        "phase": ["PHASE1", "PHASE2", "PHASE3", "PHASE2", "PHASE2", "PHASE3"],
        "level": [1, 2, 3, 2, 2, 3],
        "start": [D("2008-01-01"), D("2010-01-01"), D("2012-06-01"), D("2009-01-01"), D("2006-01-01"), D("2007-01-01")],
        "has_us_site": [True] * 6,
        "primary_purpose": ["TREATMENT"] * 6,
    })
    conditions = pd.DataFrame({"nct_id": ["T2", "T3", "T4", "T5", "T6"],
                               "mesh_term": ["Breast Neoplasms", "Triple Negative Breast Neoplasms", "Asthma",
                                             "Gout", "Gout"]})
    ancestors = pd.DataFrame({"nct_id": ["T2", "T3", "T3", "T4"],
                              "mesh_term": ["Neoplasms", "Breast Neoplasms", "Neoplasms", "Lung Diseases"]})
    return AactTables(trials=trials, interventions=pd.DataFrame(), other_names=pd.Series(dtype=object),
                      conditions=conditions, ancestors=ancestors, snapshot=SNAPSHOT)


def test_build_transitions_end_to_end():
    trial_drugs = pd.DataFrame({
        "nct_id": ["T1", "T2", "T3", "T4", "T5", "T6"],
        "drug_id": ["CHEMBL_A", "CHEMBL_A", "CHEMBL_A", "CHEMBL_B", "CHEMBL_OLD", "CHEMBL_OLD"],
        "drug_name": ["a", "a", "a", "b", "old", "old"],
    })
    approvals = pd.Series({"CHEMBL_A": D("2016-03-01"), "CHEMBL_OLD": D("1999-01-01")})
    transitions, stats = labels.build_transitions(trial_drugs, _tables(), approvals, first_entry_year=2005)
    labeled = labels.apply_window(transitions, labels.LabelConfig(snapshot=SNAPSHOT))
    got = {(r.transition, r.drug_id): r.label for r in labeled.itertuples()}

    assert stats["drugs_excluded_already_approved"] == 1  # CHEMBL_OLD was approved before its first trial
    assert got[("phase1_to_phase2", "CHEMBL_A")] == 1.0
    # Phase 3 in a narrower term (triple-negative breast cancer) still counts for the breast-cancer program
    assert got[("phase2_to_phase3", "CHEMBL_A")] == 1.0
    assert got[("phase3_to_approval", "CHEMBL_A")] == 1.0
    assert got[("phase2_to_phase3", "CHEMBL_B")] == 0.0
    assert not any(d == "CHEMBL_OLD" for _, d in got)
    assert labeled.in_v1_label_set.all()
    entry = {(r.transition, r.drug_id): r.entry_nct_id for r in labeled.itertuples()}
    assert entry == {("phase1_to_phase2", "CHEMBL_A"): "T1", ("phase2_to_phase3", "CHEMBL_A"): "T2",
                     ("phase3_to_approval", "CHEMBL_A"): "T3", ("phase2_to_phase3", "CHEMBL_B"): "T4"}


def test_mesh_tree_ancestors_from_dot_prefixes(tmp_path):
    from label_pipeline import mesh

    tree = tmp_path / "mtrees.bin"
    tree.write_text("Neoplasms;C04\nBreast Neoplasms;C04.588.180\n"
                    "Triple Negative Breast Neoplasms;C04.588.180.390\n"
                    "Gout;C05.550.354.500\n", encoding="utf-8")
    got = mesh.load_ancestors(tree)
    assert got["Triple Negative Breast Neoplasms"] == {"Breast Neoplasms", "Neoplasms"}
    assert got["Breast Neoplasms"] == {"Neoplasms"}
    assert got["Neoplasms"] == set()
    assert got["Gout"] == set()  # intermediate numbers absent from the file are skipped


def test_mesh_shallow_terms_use_the_shallowest_position(tmp_path):
    from label_pipeline import mesh

    tree = tmp_path / "mtrees.bin"
    tree.write_text("Liver Diseases;C06.552\nImmune System Diseases;C20\n"
                    "Carcinoma, Hepatocellular;C04.557.470.200.025.255\n"
                    # a deep term that ALSO sits near the top keeps its shallow classification
                    "Pain;C23.888.592.612\nPain;C23.888\n", encoding="utf-8")
    got = mesh.shallow_terms(tree, max_depth=2)
    assert got == {"Liver Diseases", "Immune System Diseases", "Pain"}


def test_shallow_ancestors_cannot_link_unrelated_indications():
    # A hepatitis-style Phase 3 listing only "Liver Diseases" must not advance a liver-cancer
    # Phase 2 program; a genuinely narrower shared ancestor still matches.
    trials = pd.DataFrame({
        "nct_id": ["H2", "H3"],
        "phase": ["PHASE2", "PHASE3"],
        "level": [2, 3],
        "start": [D("2010-01-01"), D("2012-01-01")],
        "has_us_site": [True, True],
        "primary_purpose": ["TREATMENT"] * 2,
    })
    conditions = pd.DataFrame({"nct_id": ["H2", "H3"],
                               "mesh_term": ["Carcinoma, Hepatocellular", "Liver Diseases"]})
    tables = AactTables(trials=trials, interventions=pd.DataFrame(), other_names=pd.Series(dtype=object),
                        conditions=conditions, ancestors=pd.DataFrame(columns=["nct_id", "mesh_term"]),
                        snapshot=SNAPSHOT)
    trial_drugs = pd.DataFrame({"nct_id": ["H2", "H3"], "drug_id": ["CHEMBL_H"] * 2, "drug_name": ["h"] * 2})
    mesh_ancestors = {"Carcinoma, Hepatocellular": {"Liver Diseases", "Liver Neoplasms", "Neoplasms"}}
    kwargs = dict(first_entry_year=2005, mesh_ancestors=mesh_ancestors)
    no_approvals = pd.Series(dtype="datetime64[ns]")

    unfiltered, _ = labels.build_transitions(trial_drugs, tables, no_approvals, **kwargs)
    p2 = unfiltered[unfiltered.transition == "phase2_to_phase3"]
    assert p2.next_date.iat[0] == D("2012-01-01")  # without the floor, the broad term links them

    filtered, _ = labels.build_transitions(trial_drugs, tables, no_approvals, **kwargs,
                                           shallow_ancestors={"Liver Diseases", "Neoplasms"})
    p2 = filtered[filtered.transition == "phase2_to_phase3"]
    assert pd.isna(p2.next_date.iat[0])


def test_mesh_ancestors_rescue_others_area_and_enable_area_match():
    # Without the MeSH tree, 'Fabry Disease' has no trial-derived ancestors: the program lands in
    # 'Others' (which cannot area-match) and the metabolic Phase 3 is invisible. With the tree, the
    # program classifies as Metabolic and the Phase 3 counts.
    trials = pd.DataFrame({
        "nct_id": ["N2", "N3"],
        "phase": ["PHASE2", "PHASE3"],
        "level": [2, 3],
        "start": [D("2010-01-01"), D("2012-01-01")],
        "has_us_site": [True, True],
        "primary_purpose": ["TREATMENT"] * 2,
    })
    conditions = pd.DataFrame({"nct_id": ["N2", "N3"], "mesh_term": ["Fabry Disease", "Obesity"]})
    tables = AactTables(trials=trials, interventions=pd.DataFrame(), other_names=pd.Series(dtype=object),
                        conditions=conditions, ancestors=pd.DataFrame(columns=["nct_id", "mesh_term"]),
                        snapshot=SNAPSHOT)
    trial_drugs = pd.DataFrame({"nct_id": ["N2", "N3"], "drug_id": ["CHEMBL_M"] * 2, "drug_name": ["m"] * 2})
    no_approvals = pd.Series(dtype="datetime64[ns]")

    without, _ = labels.build_transitions(trial_drugs, tables, no_approvals, first_entry_year=2005)
    p2 = without[without.transition == "phase2_to_phase3"]
    assert p2.disease_area.iat[0] == "Others" and pd.isna(p2.next_date.iat[0])

    mesh_ancestors = {"Fabry Disease": {"Metabolic Diseases", "Lipid Metabolism, Inborn Errors"}}
    fixed, _ = labels.build_transitions(trial_drugs, tables, no_approvals, first_entry_year=2005,
                                        mesh_ancestors=mesh_ancestors)
    p2 = fixed[fixed.transition == "phase2_to_phase3"]
    assert p2.disease_area.iat[0] == "Metabolic"
    assert p2.next_date.iat[0] == D("2012-01-01")


def test_entry_trial_is_per_area_and_ties_break_to_lowest_nct_id():
    # Two areas (Autoimmune vs Respiratory); same-day Psoriasis trials tie-break to lowest NCT.
    trials = pd.DataFrame({
        "nct_id": ["T12", "T10", "T11"],
        "phase": ["PHASE2", "PHASE2", "PHASE1/PHASE2"],
        "level": [2, 2, 2],
        "start": [D("2010-01-01"), D("2010-01-01"), D("2011-01-01")],
        "has_us_site": [True, True, True],
        "primary_purpose": ["TREATMENT"] * 3,
    })
    conditions = pd.DataFrame({"nct_id": ["T12", "T10", "T11"], "mesh_term": ["Psoriasis", "Psoriasis", "Asthma"]})
    tables = AactTables(trials=trials, interventions=pd.DataFrame(), other_names=pd.Series(dtype=object),
                        conditions=conditions, ancestors=pd.DataFrame(columns=["nct_id", "mesh_term"]), snapshot=SNAPSHOT)
    trial_drugs = pd.DataFrame({"nct_id": ["T12", "T10", "T11"], "drug_id": ["CHEMBL_C"] * 3, "drug_name": ["c"] * 3})

    transitions, _ = labels.build_transitions(trial_drugs, tables, pd.Series(dtype="datetime64[ns]"), first_entry_year=2005)
    p2 = transitions[transitions.transition == "phase2_to_phase3"].set_index("disease_area")

    assert set(p2.index) == {"Autoimmune", "Respiratory"}
    assert p2.at["Autoimmune", "entry_nct_id"] == "T10"
    assert p2.at["Respiratory", "entry_nct_id"] == "T11"
    assert p2.at["Respiratory", "entry_date"] == D("2011-01-01")


def test_basket_trial_collapses_to_one_area_program():
    # One oncology basket listing two tumor MeSH terms must not create two Phase 2 -> 3 rows.
    trials = pd.DataFrame({
        "nct_id": ["B1"],
        "phase": ["PHASE2"],
        "level": [2],
        "start": [D("2014-01-01")],
        "has_us_site": [True],
        "primary_purpose": ["TREATMENT"],
    })
    conditions = pd.DataFrame({"nct_id": ["B1", "B1"], "mesh_term": ["Breast Neoplasms", "Lung Neoplasms"]})
    tables = AactTables(trials=trials, interventions=pd.DataFrame(), other_names=pd.Series(dtype=object),
                        conditions=conditions, ancestors=pd.DataFrame(columns=["nct_id", "mesh_term"]), snapshot=SNAPSHOT)
    trial_drugs = pd.DataFrame({"nct_id": ["B1"], "drug_id": ["CHEMBL_BASKET"], "drug_name": ["basket"]})

    transitions, stats = labels.build_transitions(trial_drugs, tables, pd.Series(dtype="datetime64[ns]"),
                                                  first_entry_year=2005)
    p2 = transitions[transitions.transition == "phase2_to_phase3"]
    assert stats["phase2_mesh_programs_before_collapse"] == 2
    assert stats["phase2_area_programs_after_collapse"] == 1
    assert len(p2) == 1 and p2.disease_area.iat[0] == "Oncology"


def test_phase2_success_requires_phase3_not_indication_blind_approval():
    # Approval without a disease-matched Phase 3 must not count as Phase 2 -> 3 success.
    trials = pd.DataFrame({
        "nct_id": ["P2"],
        "phase": ["PHASE2"],
        "level": [2],
        "start": [D("2010-01-01")],
        "has_us_site": [True],
        "primary_purpose": ["TREATMENT"],
    })
    conditions = pd.DataFrame({"nct_id": ["P2"], "mesh_term": ["Asthma"]})
    tables = AactTables(trials=trials, interventions=pd.DataFrame(), other_names=pd.Series(dtype=object),
                        conditions=conditions, ancestors=pd.DataFrame(columns=["nct_id", "mesh_term"]), snapshot=SNAPSHOT)
    trial_drugs = pd.DataFrame({"nct_id": ["P2"], "drug_id": ["CHEMBL_APPR"], "drug_name": ["appr"]})
    approvals = pd.Series({"CHEMBL_APPR": D("2012-06-01")})

    transitions, _ = labels.build_transitions(trial_drugs, tables, approvals, first_entry_year=2005)
    labeled = labels.apply_window(transitions, labels.LabelConfig(snapshot=SNAPSHOT))
    p2 = labeled[labeled.transition == "phase2_to_phase3"].iloc[0]
    assert pd.isna(p2.next_date)
    assert p2.label == 0.0


def test_phase2_matches_phase3_by_disease_area_not_exact_mesh():
    # Breast Phase 2 + lung Phase 3 (both Oncology) must count even without shared MeSH/ancestors.
    trials = pd.DataFrame({
        "nct_id": ["P2", "P3"],
        "phase": ["PHASE2", "PHASE3"],
        "level": [2, 3],
        "start": [D("2010-01-01"), D("2013-01-01")],
        "has_us_site": [True, True],
        "primary_purpose": ["TREATMENT", "TREATMENT"],
    })
    conditions = pd.DataFrame({"nct_id": ["P2", "P3"], "mesh_term": ["Breast Neoplasms", "Lung Neoplasms"]})
    tables = AactTables(trials=trials, interventions=pd.DataFrame(), other_names=pd.Series(dtype=object),
                        conditions=conditions, ancestors=pd.DataFrame(columns=["nct_id", "mesh_term"]), snapshot=SNAPSHOT)
    trial_drugs = pd.DataFrame({"nct_id": ["P2", "P3"], "drug_id": ["CHEMBL_ONC"] * 2, "drug_name": ["onc"] * 2})

    transitions, _ = labels.build_transitions(trial_drugs, tables, pd.Series(dtype="datetime64[ns]"),
                                              first_entry_year=2005)
    labeled = labels.apply_window(transitions, labels.LabelConfig(snapshot=SNAPSHOT))
    p2 = labeled[labeled.transition == "phase2_to_phase3"].iloc[0]
    assert p2.disease_area == "Oncology"
    assert p2.label == 1.0


def test_non_therapeutic_purpose_excluded_from_v1():
    trials = pd.DataFrame({
        "nct_id": ["S1"],
        "phase": ["PHASE1"],
        "level": [1],
        "start": [D("2010-01-01")],
        "has_us_site": [True],
        "primary_purpose": ["BASIC_SCIENCE"],
    })
    tables = AactTables(trials=trials, interventions=pd.DataFrame(), other_names=pd.Series(dtype=object),
                        conditions=pd.DataFrame(columns=["nct_id", "mesh_term"]),
                        ancestors=pd.DataFrame(columns=["nct_id", "mesh_term"]), snapshot=SNAPSHOT)
    trial_drugs = pd.DataFrame({"nct_id": ["S1"], "drug_id": ["CHEMBL_SCI"], "drug_name": ["sci"]})
    transitions, _ = labels.build_transitions(trial_drugs, tables, pd.Series(dtype="datetime64[ns]"),
                                              first_entry_year=2005)
    assert not transitions.in_v1_label_set.any()


def test_program_attributes_come_from_entry_date_trials_only():
    # Drug D: first Phase 1 and first Phase 2 are ex-US; a US trial only shows up years later.
    trials = pd.DataFrame({
        "nct_id": ["P1A", "P1B", "P2A", "P2B"],
        "phase": ["PHASE1", "PHASE1", "PHASE2", "PHASE2"],
        "level": [1, 1, 2, 2],
        "start": [D("2008-01-01"), D("2011-01-01"), D("2012-01-01"), D("2014-01-01")],
        "has_us_site": [False, True, False, True],
        "primary_purpose": ["TREATMENT"] * 4,
    })
    conditions = pd.DataFrame({"nct_id": ["P1A", "P1B", "P2A", "P2B"],
                               "mesh_term": ["Asthma", "Gout", "Gout", "Gout"]})
    tables = AactTables(trials=trials, interventions=pd.DataFrame(), other_names=pd.Series(dtype=object),
                        conditions=conditions, ancestors=pd.DataFrame(columns=["nct_id", "mesh_term"]), snapshot=SNAPSHOT)
    trial_drugs = pd.DataFrame({"nct_id": trials.nct_id, "drug_id": ["CHEMBL_D"] * 4, "drug_name": ["d"] * 4})

    transitions, _ = labels.build_transitions(trial_drugs, tables, pd.Series(dtype="datetime64[ns]"), first_entry_year=2005)
    row = transitions.set_index("transition")

    assert not row.at["phase1_to_phase2", "entry_has_us_site"]
    assert not row.at["phase2_to_phase3", "entry_has_us_site"]
    assert not row.in_v1_label_set.any()
    # area is the entry trial's (Asthma -> Respiratory), not the later Gout trial's
    assert row.at["phase1_to_phase2", "disease_area"] == areas.area_for({"Asthma"})


# ---------- disease areas ----------

@pytest.mark.parametrize("terms,area", [
    ({"Leukemia, Myeloid", "Hematologic Diseases"}, "Oncology"),
    ({"Anemia, Sickle Cell", "Hematologic Diseases"}, "Hematology"),
    ({"Renal Insufficiency, Chronic", "Kidney Diseases", "Urologic Diseases"}, "Others"),
    ({"Prostatic Hyperplasia", "Urologic Diseases"}, "Urology"),
    # bare "pain" must not dump non-CNS pain into Neurology
    ({"Chest Pain"}, "Others"),
    ({"Abdominal Pain"}, "Others"),
    ({"Neuralgia"}, "Neurology"),
    ({"Migraine Disorders"}, "Neurology"),
    (set(), "Unknown"),
])
def test_area_for(terms, area):
    assert areas.area_for(terms) == area


def test_snapshot_excludes_future_and_never_started_trials():
    from label_pipeline.aact import started_trials

    studies = pd.DataFrame({
        "start_date": ["2026-09-01", "2026-10-09", "2025-01-01", "2025-01-01"],
        "study_first_submitted_date": ["2026-10-08"] * 4,
        "overall_status": ["RECRUITING", "RECRUITING", "WITHDRAWN", "NOT_YET_RECRUITING"],
    })
    observed, snapshot = started_trials(studies)
    assert snapshot == D("2026-10-08")
    assert observed.index.tolist() == [0]


def test_fda_only_brand_inherits_unique_ingredient_id_and_earliest_approval():
    fda = pd.DataFrame({
        "key": ["drugone", "oldbrand"], "fda_id": ["FDA:drugone"] * 2,
        "ingredient": ["DrugOne"] * 2, "first_approval": [D("2010-01-01"), D("2006-01-01")],
    })
    resolver = drugs.build_resolver({"drugone": "CHEMBL1"}, {"CHEMBL1": "drugone"}, fda)
    assert resolver.resolve("oldbrand", [])[0] == "CHEMBL1"
    assert drugs.approval_dates(resolver, fda).to_dict() == {"CHEMBL1": D("2006-01-01")}


def test_specific_listed_condition_precedes_broad_ancestor():
    assert areas.area_for({"Myasthenia Gravis"}, {"Neoplasms", "Autoimmune Diseases"}) == "Autoimmune"


def test_area_collapse_preserves_tied_us_site_and_missing_entry_purpose():
    rows = pd.DataFrame({
        "drug_id": ["C1"] * 3, "area": ["Oncology"] * 3, "mesh_term": ["a", "b", "c"],
        "entry_date": pd.to_datetime(["2010-01-01", "2010-01-01", "2012-01-01"]),
        "entry_nct_id": ["T1", "T2", "T3"], "entry_primary_purpose": [None, "TREATMENT", "DIAGNOSTIC"],
        "entry_has_us_site": [False, True, False], "next_mesh": pd.NaT,
    })
    row = labels._collapse_phase2_to_area(rows).iloc[0]
    assert row.entry_nct_id == "T1" and row.entry_has_us_site
    assert pd.isna(row.entry_primary_purpose)


def test_approval_deadline_is_inclusive_and_uses_calendar_years():
    entry = pd.Series([D("2012-02-29")] * 3)
    nxt = pd.Series([D("2019-02-28"), D("2019-03-01"), pd.NaT])
    assert labels.classify(entry, nxt, pd.Series([7] * 3), SNAPSHOT).tolist() == [
        "advanced", "not_advanced", "not_advanced"]


def test_no_qualifying_programs_returns_empty_label_table():
    tables = _tables()
    # This Phase 2 trial has no listed condition and cannot define a disease-area program.
    trial_drugs = pd.DataFrame({"nct_id": ["T2"], "drug_id": ["CHEMBL_A"], "drug_name": ["a"]})
    from dataclasses import replace
    tables = replace(tables, conditions=tables.conditions.iloc[:0])
    transitions, _ = labels.build_transitions(trial_drugs, tables, pd.Series(dtype="datetime64[ns]"), 2005)
    labeled = labels.apply_window(transitions, labels.LabelConfig(snapshot=SNAPSHOT))
    assert labeled.empty and "outcome" in labeled
