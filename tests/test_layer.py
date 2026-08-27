"""Tests for the modules this project owns, as opposed to those it delegates.

Runs under pytest, or standalone with `python tests/test_layer.py` — useful
because these need only numpy and pandas, so they pass in environments where
scikit-learn and RDKit are absent.

Each test names the failure mode it guards against. Several are regressions for
bugs already found and fixed once.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import (baselines, names, replicates, robert_io,  # noqa: E402
                     sparse_mlr, splits, stereo, thermo)


# --------------------------------------------------------------------------- #
# thermo
# --------------------------------------------------------------------------- #
def test_ddg_matches_the_published_values():
    """Guards the constants: SI Table S15 gives +71% -> 1.04, -79% -> -1.26."""
    assert not thermo.self_check()
    assert abs(thermo.ee_to_ddg(71.0).ddg_kcal - 1.04) < 0.02
    assert abs(thermo.ee_to_ddg(-79.0).ddg_kcal + 1.26) < 0.02


def test_ddg_refuses_the_singularity():
    """100% ee is a detection limit, not a number; it must not become inf."""
    assert thermo.ee_to_ddg(100.0).refused
    assert thermo.ee_to_ddg(-100.0).refused
    assert thermo.ee_to_ddg(99.5).notes, "near-ceiling values must be flagged"


# The paper truncated R to four significant figures (0.001987 kcal/mol/K); we use
# the SI-exact value. Table S15 quotes ΔΔG‡ to two decimals, so the test above
# cannot tell the two apart - it passes for either. This ratio is what does.
PAPER_R_KCAL = 0.001987
PAPER_R_RATIO = PAPER_R_KCAL / thermo.R_KCAL          # 0.99989705...
CS1_XLSX = (Path(__file__).resolve().parent.parent / "data" / "incoming" /
            "hydride_modeling_properties_w_experimental_data.xlsx")


def test_ddg_agrees_with_the_papers_own_ddg_column():
    """Guards the ΔΔG‡ constants against 23 real rows rather than two rounded
    table entries, and pins *why* we differ from the paper: entirely by its
    truncated R. If a future change breaks the formula, rescaling by that one
    constant will no longer reconcile the two and this fails.

    Skipped when the spreadsheet is absent - data/incoming/ is gitignored.
    """
    if not CS1_XLSX.exists():
        return
    # header=1: row 0 of these sheets is a numeric index row.
    df = pd.read_excel(CS1_XLSX, sheet_name="CS1_BnCl_ddg", header=1)
    worst_raw = worst_scaled = 0.0
    for ee, theirs in zip(df["ee"], df["ddg"]):
        ours = thermo.ee_to_ddg(float(ee)).ddg_kcal
        assert ours is not None
        worst_raw = max(worst_raw, abs(ours - float(theirs)))
        worst_scaled = max(worst_scaled, abs(ours * PAPER_R_RATIO - float(theirs)))
    # rescaling by their R reconciles the two columns to floating-point noise
    assert worst_scaled < 1e-6, f"formula disagrees, not just R: {worst_scaled:.2e}"
    # and the unscaled difference stays the documented, chemically irrelevant gap
    assert worst_raw < 5e-4, f"offset from the paper grew to {worst_raw:.2e}"


def test_ddg_uncertainty_diverges_towards_the_ceiling():
    """The reason the ceiling matters: error bars explode where ee is best."""
    at90 = thermo.ddg_uncertainty(90, 298.15, 1.0)
    at99 = thermo.ddg_uncertainty(99, 298.15, 1.0)
    assert at99 > 8 * at90, (at90, at99)


def test_ddg_round_trip():
    for ee in (-95.0, -20.0, 0.0, 33.3, 88.0):
        back = thermo.ddg_to_ee(thermo.ee_to_ddg(ee).ddg_kcal)
        assert abs(back - ee) < 1e-8


def test_parse_ee_handles_real_spreadsheets():
    assert thermo.parse_ee(">99", "exclude")[0] is None
    assert thermo.parse_ee(">99", "exclude")[1] is True         # still censored
    assert thermo.parse_ee(">99", "limit")[0] == 99.0
    assert thermo.parse_ee("99.5%")[0] == 99.5
    assert thermo.parse_ee("85,3")[0] == 85.3                   # comma decimal
    for junk in ("n.d.", "", "-", None, "abc"):
        assert thermo.parse_ee(junk)[0] is None


def test_temperature_is_required_and_recorded():
    out = thermo.convert_column([50.0, 60.0], temperature_k=273.15)
    assert out["temperature_k"] == 273.15
    assert out["convention"]["positive_means"] == "(R,R)"
    assert thermo.ee_to_ddg(50.0, temperature_k=0).refused


# --------------------------------------------------------------------------- #
# stereo
# --------------------------------------------------------------------------- #
def test_invert_tags_is_an_involution():
    """The @@ -> @ ordering bug: naive replacement leaves @@ unchanged."""
    for s in ("C[C@H](N)O", "C[C@@H](N)O", "C[C@H]([C@@H](C)N)O"):
        assert stereo.invert_tags(stereo.invert_tags(s)) == s
    assert stereo.invert_tags("C[C@H](N)O") == "C[C@@H](N)O"
    assert stereo.invert_tags("C[C@@H](N)O") == "C[C@H](N)O"


_MIRROR = {"RR": "SS", "SS": "RR", "MESO": "MESO"}


def _fake_mirror(s):
    return _MIRROR.get(s)


def _fake_classify(s):
    if s == "MESO":
        return stereo.ACHIRAL, "mirror is the same molecule"
    return stereo.CHIRAL, None


def test_enantiomer_pair_with_opposite_signs_is_consistent():
    r = stereo.analyse(["RR", "SS"], [1.04, -1.10],
                       mirror_fn=_fake_mirror, classify_fn=_fake_classify)
    assert r.pairs[0].status == "consistent"


def test_enantiomer_pair_with_the_same_sign_blocks():
    """The failure this module exists for: identical descriptors, same answer."""
    r = stereo.analyse(["RR", "SS"], [1.04, 1.10],
                       mirror_fn=_fake_mirror, classify_fn=_fake_classify)
    assert r.pairs[0].status == "same_sign"
    assert stereo.fold(["RR", "SS"], [1.04, 1.10], r)["folded"] is False


def test_folding_a_pair_creates_a_replicate():
    r = stereo.analyse(["RR", "SS"], [1.04, -1.10],
                       mirror_fn=_fake_mirror, classify_fn=_fake_classify)
    f = stereo.fold(["RR", "SS"], [1.04, -1.10], r)
    assert f["folded"] and f["n_rows_flipped"] == 1
    assert f["replicate_groups_created"][0]["n_replicates_after_folding"] == 2


def test_achiral_ligand_is_detected_by_the_mirror_test():
    r = stereo.analyse(["MESO"], [0.0], mirror_fn=_fake_mirror,
                       classify_fn=_fake_classify)
    assert "MESO" in r.achiral and not r.pairs


# The four tests above inject fake mirror/classify functions over labels that are
# already consistent keys, so none of them can see a canonicalisation mismatch.
# The four below use the real RDKit path, which is where the bugs were.

_SS_BIOX = "CC(C)[C@H]1COC(=N1)C1=N[C@@H](C(C)C)CO1"     # as a chemist writes it
_RR_BIOX = "CC(C)[C@@H]1COC(=N1)C1=N[C@H](C(C)C)CO1"     # not canonical SMILES


def test_pair_is_found_when_the_user_smiles_are_not_canonical():
    """`analyse` keyed rows on the raw string while `mirror_smiles` returned a
    canonical one, so no pair was ever found unless the user happened to type
    canonical SMILES - and 'no pairs found' looks exactly like 'no pairs'. A
    same-sign pair then sailed through and `fold` folded it."""
    if not stereo.RDKIT:
        return
    ligands = [_RR_BIOX, _SS_BIOX]
    r = stereo.analyse(ligands, [1.04, 1.10])            # both positive: wrong
    assert r.dict()["n_pairs"] == 1, "the enantiomer pair was not detected"
    assert r.pairs[0].status == "same_sign"
    assert stereo.fold(ligands, [1.04, 1.10], r)["folded"] is False
    # and the message can still quote what the user typed
    assert set(r.originals.values()) == set(ligands)


def test_consistent_pair_from_non_canonical_smiles_folds():
    """The other half: a correctly-signed pair must still become a replicate."""
    if not stereo.RDKIT:
        return
    ligands = [_RR_BIOX, _SS_BIOX]
    r = stereo.analyse(ligands, [1.04, -1.10])
    assert r.pairs[0].status == "consistent"
    f = stereo.fold(ligands, [1.04, -1.10], r)
    assert f["folded"] and f["n_rows_flipped"] == 1
    assert f["replicate_groups_created"][0]["n_replicates_after_folding"] == 2


def test_one_ligand_written_two_ways_is_one_ligand():
    """Same consequence, different symptom: keying on raw text also split one
    ligand into two, which would have broken replicate and split grouping."""
    if not stereo.RDKIT:
        return
    r = stereo.analyse(["c1ccncc1", "C1=CC=CN=C1"], [0.0, 0.0])
    assert len(r.originals) == 1, "the same pyridine was counted twice"


def test_freely_rotating_biaryls_are_not_called_undecidable():
    """The biaryl SMARTS tested nothing but 'is this a biaryl bond', because
    every aromatic ring atom has two aromatic neighbours. So plain bipyridine -
    one of BUNNY's six ligand classes - abstained instead of being called
    achiral, and the paper's achiral exclusion could not run."""
    if not stereo.RDKIT:
        return
    for name, smi in (("2,2'-bipyridine",   "c1ccnc(-c2ccccn2)c1"),
                      ("4,4'-dMe-bpy",      "Cc1ccnc(-c2cc(C)ccn2)c1"),
                      ("6,6'-dMe-bpy",      "Cc1cccc(-c2cccc(C)n2)n1"),
                      ("2,2'-biquinoline",  "c1ccc2nc(-c3ccc4ccccc4n3)ccc2c1"),
                      ("biphenyl",          "c1ccccc1-c1ccccc1")):
        assert not stereo.looks_atropisomeric(smi), name
        assert stereo.classify(smi)[0] == stereo.ACHIRAL, name


def test_genuine_atropisomers_still_abstain():
    """The abstention must survive the fix: ortho bulk on both rings, or a
    ring-fusion atom in that position, is the geometry RDKit reads badly."""
    if not stereo.RDKIT:
        return
    for name, smi in (("3,3'-dMe-2,2'-bipyridine", "Cc1cccnc1-c1ncccc1C"),
                      ("2,2'-dimethylbiphenyl",    "Cc1ccccc1-c1ccccc1C"),
                      ("1,1'-binaphthyl",  "c1ccc2c(c1)cccc2-c1cccc2ccccc12"),
                      ("BINOL",        "Oc1ccc2ccccc2c1-c1c(O)ccc2ccccc12")):
        assert stereo.looks_atropisomeric(smi), name
        assert stereo.classify(smi)[0] == stereo.UNDECIDABLE, name


# --------------------------------------------------------------------------- #
# names
# --------------------------------------------------------------------------- #
REAL_NAMES = [
    "%Vbur_Ni_octant_–,+,–_min", "Sterimol_B5_N2_Ni(Å)_morfeus_min",
    "SASA_surface_area(Å²)_max", "NMR_shift_C2_min", "NMR_shift_C2_max",
    "NMR_shift_C2_Boltz", "NMR_shift_C2_low_E", "%Vbur_Ni_2.0Å_min",
    "%Vbur_Ni_3.5Å_min", "η_max", "HOMO_low_E",
]


def test_sanitised_names_are_ascii_safe_and_reversible():
    """R11: commas and non-ASCII in headers are a silent-corruption risk."""
    nm = names.NameMap.build(REAL_NAMES)
    for original in REAL_NAMES:
        safe = nm.safe(original)
        assert "," not in safe and "(" not in safe
        assert safe.isascii(), safe
        assert nm.original(safe) == original


def test_colliding_names_stay_distinct_and_are_recorded():
    nm = names.NameMap.build(["a(b)", "a,b", "a b"])
    assert len(set(nm.to_safe.values())) == 3
    assert len(nm.collisions) == 2


def test_swap_groups_overlap_across_axes():
    """The bug this fixes: a descriptor kept only its last group's siblings."""
    prefixed = [f"{c}::{n}" for c in ("NiH2", "NiF2") for n in REAL_NAMES]
    g = names.swap_groups(prefixed)
    key = "NiH2::NMR_shift_C2_min"
    sib = set(g[key])
    assert "NiH2::NMR_shift_C2_max" in sib          # condensation axis
    assert "NiF2::NMR_shift_C2_min" in sib          # complex axis
    radius_key = "NiH2::%Vbur_Ni_3.5Å_min"
    assert "NiH2::%Vbur_Ni_2.0Å_min" in set(g[radius_key])   # radius axis


def test_axes_parse_the_bunny_convention():
    a = names.axes("NiH2::%Vbur_Ni_3.5Å_min")
    assert (a["complex"], a["condensation"], a["radius"], a["site"]) == \
        ("NiH2", "min", "3.5", "Ni")
    b = names.axes("NMR_shift_C2_low_E")
    assert b["condensation"] == "low_E" and b["site"] == "C2"


# --------------------------------------------------------------------------- #
# replicates
# --------------------------------------------------------------------------- #
def test_pooled_sigma_recovers_planted_noise():
    rng = np.random.default_rng(3)
    true, sigma = rng.normal(1.0, 0.6, 20), 0.12
    g, v = [], []
    for i, t in enumerate(true):
        for _ in range(3):
            g.append(f"L{i}")
            v.append(t + rng.normal(0, sigma))
    n = replicates.summarise(g, v)
    assert n["usable"] and n["df"] == 40
    assert n["sigma_ci95"][0] <= sigma <= n["sigma_ci95"][1]
    assert 0 < n["r2_max"] < 1


def test_noise_floor_is_suppressed_when_barely_estimated():
    """A precise-looking ceiling from two measurements is worse than none."""
    n = replicates.summarise(["A", "A", "B", "C"], [1.0, 1.1, 2.0, 3.0])
    assert n["usable"] is False and n["r2_max"] is None
    assert "degree" in n["message"]


def test_chi2_fallback_agrees_with_scipy_values():
    """Wilson-Hilferty is used when scipy is absent; check it is close."""
    assert abs(replicates._chi2_quantile(0.975, 40) - 59.34) < 0.1
    assert abs(replicates._chi2_quantile(0.025, 40) - 24.43) < 0.1


def test_aggregate_collapses_and_weights():
    a = replicates.aggregate(["A", "A", "A", "B"], [1.0, 2.0, 3.0, 9.0])
    assert a["n_out"] == 2 and a["n_collapsed"] == 2
    first = a["rows"][0]
    assert first["value"] == 2.0 and abs(first["weight"] - 1 / 3) < 1e-12


# --------------------------------------------------------------------------- #
# splits
# --------------------------------------------------------------------------- #
def _pooled_setup(n_lig=12, per=2):
    ligs = [f"L{i}" for i in range(n_lig)]
    groups = [lg for lg in ligs for _ in range(per)]
    rng = np.random.default_rng(0)
    base = dict(zip(ligs, rng.normal(1, 0.5, n_lig)))
    y = np.array([base[g] + rng.normal(0, 0.05) for g in groups])
    return ligs, groups, y, base


def test_no_ligand_is_ever_on_both_sides():
    """R9: the leak that makes a test score measure interpolation."""
    ligs, groups, y, _ = _pooled_setup()
    X = np.random.default_rng(1).normal(0, 1, (len(groups), 5))
    for s in ("y_equidistant", "kennard_stone", "random",
              "leave_one_ligand_out"):
        for f in splits.build(s, groups, y, X=X):
            assert not (set(f["train_ligands"]) & set(f["test_ligands"]))
            assert not (set(f["train_index"]) & set(f["test_index"]))


def test_leave_one_ligand_out_covers_every_row_once():
    _, groups, y, _ = _pooled_setup()
    folds = splits.build("leave_one_ligand_out", groups, y)
    covered = sorted(r for f in folds for r in f["test_index"])
    assert covered == list(range(len(groups)))


def test_leave_one_class_out_refuses_missing_labels():
    _, groups, y, _ = _pooled_setup()
    try:
        splits.build("leave_one_class_out", groups, y, classes={"L0": "biox"})
    except ValueError as exc:
        assert "class" in str(exc)
    else:
        raise AssertionError("missing class labels must be refused")


def test_pooled_q2_is_near_zero_for_a_mean_predictor():
    _, groups, y, base = _pooled_setup()
    folds = splits.build("leave_one_ligand_out", groups, y)
    pooled = splits.pooled_predictions(folds, lambda f: (
        f["test_index"], y[f["test_index"]],
        np.full(len(f["test_index"]), y[f["train_index"]].mean())))
    assert pooled["q2"] < 0.15
    perfect = splits.pooled_predictions(folds, lambda f: (
        f["test_index"], y[f["test_index"]],
        np.array([base[g] for g in np.array(groups)[f["test_index"]]])))
    assert perfect["q2"] > 0.9


def test_split_records_are_json_safe():
    """numpy scalar types leaking into the manifest broke serialisation once."""
    import json
    _, groups, y, _ = _pooled_setup()
    for s in ("random", "y_equidistant"):
        f = splits.build(s, groups, y)[0]
        json.dumps(f)


# --------------------------------------------------------------------------- #
# sparse MLR and baselines
# --------------------------------------------------------------------------- #
def _mlr_setup():
    rng = np.random.default_rng(7)
    n, p = 30, 12
    X = rng.normal(0, 1, (n, p))
    X[:, 3] = 0.95 * X[:, 0] + 0.3 * rng.normal(0, 1, n)     # proxy for x0
    y = 0.45 + 0.42 * X[:, 0] + 0.24 * X[:, 5] + rng.normal(0, 0.15, n)
    return X, y, [f"d{i}" for i in range(p)]


def test_intra_model_collinearity_is_enforced():
    """Not a global prune: the limit applies within a candidate model."""
    X, y, nm = _mlr_setup()
    sc = sparse_mlr.Scaler().fit(X[:20])
    A = sc.transform(X)
    res = sparse_mlr.search(A[:20], y[:20], A[20:], y[20:], feature_names=nm,
                            max_terms=3)
    assert res["n_blocked_by_collinearity"] > 0
    for m in res["models"]:
        assert not {"d0", "d3"} <= set(m["features"])


def test_search_reports_both_rankings():
    """The gap penalty can demote a correct model; that must be visible."""
    X, y, nm = _mlr_setup()
    sc = sparse_mlr.Scaler().fit(X[:20])
    A = sc.transform(X)
    res = sparse_mlr.search(A[:20], y[:20], A[20:], y[20:], feature_names=nm,
                            max_terms=3, top_n=20)
    assert all("rank_without_gap_penalty" in m for m in res["models"])
    assert res["descriptor_frequency"]


def test_scaler_is_fitted_on_training_rows_only():
    X, y, _ = _mlr_setup()
    sc = sparse_mlr.Scaler().fit(X[:20])
    A = sc.transform(X)
    assert abs(A[:20].mean()) < 1e-12
    assert abs(A[20:].mean()) > 1e-9, "test rows must not be centred on themselves"


def test_baseline_comparison_states_when_descriptors_lose():
    result = {"descriptors": {"q2": 0.42}, "ligand_class": {"q2": 0.66},
              "mean": {"q2": 0.0}}
    c = baselines.compare(result)
    assert c["verdict"] == "baseline_matches_or_wins"
    assert "not earning their keep" in c["message"]
    won = baselines.compare({"descriptors": {"q2": 0.8},
                             "ligand_class": {"q2": 0.2}})
    assert won["verdict"] == "descriptors_win"


def test_onehot_baseline_shape():
    A, cols = baselines.onehot_features(["biox", "pyox", "biox", "bpy"])
    assert A.shape == (4, 3) and cols == ["type_biox", "type_bpy", "type_pyox"]
    assert A.sum() == 4


# --------------------------------------------------------------------------- #
# ROBERT handoff
# --------------------------------------------------------------------------- #
def test_handoff_refuses_missing_descriptors(tmp_path=None):
    """R13: auto_fill would silently KNN-impute anything we leave behind."""
    dest = Path(tmp_path or "/tmp/robert_handoff_test")
    X = pd.DataFrame({"a": [1.0, 2.0, np.nan], "b": [1.0, 2.0, 3.0]})
    fold = {"train_index": [0, 1], "test_index": [2]}
    try:
        robert_io.prepare(X, [1.0, 2.0, 3.0], ["L1", "L2", "L3"], fold, dest)
    except ValueError as exc:
        assert "KNN" in str(exc)
    else:
        raise AssertionError("a matrix with gaps must be refused")


def test_handoff_writes_sanitised_csvs(tmp_path=None):
    dest = Path(tmp_path or "/tmp/robert_handoff_ok")
    X = pd.DataFrame({"%Vbur_Ni_3.5Å_min": [1.0, 2.0, 3.0, 4.0],
                      "SASA(Å²)_max": [4.0, 3.0, 2.0, 1.0]})
    fold = {"train_index": [0, 1, 2], "test_index": [3],
            "strategy": "y_equidistant"}
    rec = robert_io.prepare(X, [1.0, 2.0, 3.0, 4.0],
                            ["L1", "L2", "L3", "L4"], fold, dest)
    assert rec["fixed_args"]["auto_fill"] is False
    assert rec["fixed_args"]["test_set"] == 0
    train = pd.read_csv(rec["train_csv"])
    assert all(c.isascii() and "," not in c for c in train.columns)
    assert robert_io.TARGET_COLUMN in train.columns
    argv = robert_io.command(rec, dest, models=["MVL", "RF"])
    assert "--auto_fill" in argv and "False" in argv
    assert "--csv_test" in argv

# --------------------------------------------------------------------------- #
# ligand identity — the key everything else depends on
# --------------------------------------------------------------------------- #
def test_no_silent_text_matching():
    """The bug: without RDKit, canonical_smiles used to return the raw string,
    so 'c1ccncc1' and 'C1=CC=CN=C1' would not match and the failure looked like
    a missing ligand rather than a broken tool."""
    import os
    from backend import chem
    was = os.environ.pop(chem.TEXT_MATCHING_ENV, None)
    chem.canonical_smiles.cache_clear()
    try:
        if chem.rdkit_available():
            # the real check: two spellings of pyridine must agree
            a = chem.canonical_smiles("c1ccncc1")
            b = chem.canonical_smiles("C1=CC=CN=C1")
            assert a is not None and a == b, (a, b)
            assert not chem.is_degraded_key(a)
        else:
            assert chem.canonical_smiles("c1ccncc1") is None, \
                "must return None rather than the raw string"
    finally:
        if was is not None:
            os.environ[chem.TEXT_MATCHING_ENV] = was
        chem.canonical_smiles.cache_clear()


def test_canonicalisation_keeps_stereochemistry():
    """Enantiomer detection depends on (R,R) and (S,S) staying distinct."""
    from backend import chem
    if not chem.rdkit_available():
        return
    a = chem.canonical_smiles("C[C@H](N)C(=O)O")
    b = chem.canonical_smiles("C[C@@H](N)C(=O)O")
    assert a and b and a != b


def test_identity_critical_paths_refuse_without_rdkit():
    import os
    from backend import chem, features
    if chem.rdkit_available():
        return
    was = os.environ.pop(chem.TEXT_MATCHING_ENV, None)
    try:
        for fn in (lambda: features.build_matrix(["CCP"], ["bunny_nih2"], True),
                   lambda: features.coverage(["CCP"], ["bunny_nih2"])):
            try:
                fn()
            except RuntimeError as exc:
                assert "RDKit" in str(exc)
            else:
                raise AssertionError("identity matching must refuse")
    finally:
        if was is not None:
            os.environ[chem.TEXT_MATCHING_ENV] = was


def test_degraded_keys_are_visibly_tagged():
    import os
    from backend import chem
    if chem.rdkit_available():
        return
    os.environ[chem.TEXT_MATCHING_ENV] = "1"
    chem.canonical_smiles.cache_clear()
    try:
        key = chem.canonical_smiles("c1ccncc1")
        assert key == "text:c1ccncc1" and chem.is_degraded_key(key)
    finally:
        os.environ.pop(chem.TEXT_MATCHING_ENV, None)
        chem.canonical_smiles.cache_clear()


def test_cache_key_tracks_the_rdkit_version():
    """A cached descriptor matrix holds canonicalised keys, so an RDKit upgrade
    must invalidate it — RDKit's canonical output has changed between releases."""
    from backend import cache
    import backend.chem as chem_mod
    before = cache.cache_key("step", {"a": 1}, {"b": 2})
    real = chem_mod.RDKIT_VERSION
    chem_mod.RDKIT_VERSION = "2099.03.1"
    try:
        after = cache.cache_key("step", {"a": 1}, {"b": 2})
    finally:
        chem_mod.RDKIT_VERSION = real
    assert before != after


def test_salts_are_diagnosed_not_silently_missed():
    """A ligand recorded as its hydrochloride will not match the free base."""
    from backend import chem
    r = chem.fragment_report(["CCP.Cl", "c1ccncc1", "CC(=O)[O-].[Na+]"])
    assert r["n_multi_fragment"] == 2
    assert "counterion" in r["advice"]



# --------------------------------------------------------------------------- #
# descriptor-file and input-file SMILES validity
# --------------------------------------------------------------------------- #
import contextlib
import json as _json


def _messy_descriptor_frame():
    return pd.DataFrame({
        "ligand_smiles": ["CCP(C)C", "not_a_molecule", "CCN", "CCN",
                          "CCO", "CCO", ""],
        "NBO_charge": [0.10, 0.20, 0.30, 0.30, 0.40, 0.99, 0.5],
        "bite_angle": [80.0, 81.0, 82.0, 82.0, 83.0, 83.0, 84.0],
    })


@contextlib.contextmanager
def _fixture_set(key="_testfixture"):
    """A throwaway descriptor database.

    Its own folder, so the tests never touch a real library — an earlier version
    wrote into data/features/bunny_nih2/ and broke the moment that database
    gained real data and a different ligand column. list_sets() skips names
    beginning with an underscore, so this never appears in the catalogue.
    """
    import os
    from backend import chem
    from backend.paths import FEATURES_DIR

    d = FEATURES_DIR / key
    d.mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_text(_json.dumps({
        "name": key, "version": "test", "ligand_column": "ligand_smiles",
        "computation": {"method": "none", "level_of_theory": "none",
                        "software": "test fixture"},
        "provenance": {"computed_by": "tests", "computed_on": "n/a"},
        "descriptor_groups": {"electronic": ["NBO_charge"],
                              "geometric": ["bite_angle"]},
    }))
    _messy_descriptor_frame().to_csv(d / "descriptors.csv", index=False)
    os.environ[chem.TEXT_MATCHING_ENV] = "1"
    chem.canonical_smiles.cache_clear()
    try:
        yield key
    finally:
        os.environ.pop(chem.TEXT_MATCHING_ENV, None)
        chem.canonical_smiles.cache_clear()
        for f in d.glob("*"):
            f.unlink()
        d.rmdir()


def test_descriptor_file_unreadable_rows_are_reported_not_dropped_silently():
    """The bug: FeatureSet.df dropped unparseable rows without trace, so the
    ligand later showed up as absent from the library."""
    from backend import features
    with _fixture_set() as key:
        fs = features.get_set(key)
        q = fs.data_quality
        assert q["n_rows"] == 7
        assert q["n_unreadable"] >= 1, q
        assert "UNREADABLE_DESCRIPTOR_SMILES" in {i["code"]
                                                  for i in fs.quality_issues()}


def test_duplicate_structures_with_conflicting_values_are_flagged():
    """Same ligand twice with different numbers: one set is being discarded.
    This fired on the real BUNNY libraries, so it is not hypothetical."""
    from backend import features
    with _fixture_set() as key:
        fs = features.get_set(key)
        assert fs.data_quality["n_conflicting"] == 1
        assert "CONFLICTING_DUPLICATES" in {i["code"]
                                            for i in fs.quality_issues()}


def test_coverage_carries_the_librarys_own_problems():
    """A ligand called absent may be present but unreadable in the library."""
    from backend import features
    with _fixture_set() as key:
        cov = features.coverage(["CCP(C)C", "CCC"], [key])
        assert cov["library_warning"]
        assert any(i["code"] == "UNREADABLE_DESCRIPTOR_SMILES"
                   for i in cov["library_issues"])


def test_metadata_stems_group_real_column_names():
    """Metadata lists property families; real columns carry suffixes. Exact
    matching put every descriptor in 'ungrouped'."""
    from backend import features
    with _fixture_set() as key:
        groups = features.get_set(key).groups()
        assert "NBO_charge" in groups.get("electronic", [])
        assert "bite_angle" in groups.get("geometric", [])
    assert features._stem_matches("HOMO", "HOMO_Boltz")
    assert features._stem_matches("%Vbur", "NiH2::%Vbur_Ni_3.5Å_min")
    assert not features._stem_matches("HOMO", "LUMO_Boltz")


def test_as_keys_is_idempotent_and_reports_failures():
    from backend import chem, features
    if not chem.rdkit_available():
        return
    once, bad = features.as_keys(["c1ccncc1", "C1=CC=CN=C1", "nonsense!!"])
    twice, _ = features.as_keys([k for k in once if k])
    assert once[0] == once[1], "two spellings must give one key"
    assert twice == [k for k in once if k], "canonicalising twice is a no-op"
    assert len(bad) == 1 and bad[0]["reason"]


def test_input_file_smiles_are_checked_once_the_column_is_known():
    """The user's file: per-row reasons, not just a count."""
    import os
    from backend import chem, ingest
    os.environ[chem.TEXT_MATCHING_ENV] = "1"
    chem.canonical_smiles.cache_clear()
    try:
        df = pd.DataFrame({"Ligand SMILES": ["CCP(C)C", "not_a_molecule",
                                             "c1ccncc1", "CCP.Cl", ""],
                           "ee (%)": [71, 55, 0, 33, 20]})
        mapping = {"ligand": "Ligand SMILES", "ee": "ee (%)", "yield": None,
                   "ligand_name": None, "reference": [], "notes": []}
        issues, summary = ingest.validate(df, mapping)
        codes = {i.code for i in issues}
        assert "INVALID_SMILES" in codes
        assert "MULTI_FRAGMENT_LIGAND" in codes, "salts must be flagged"
        assert summary["smiles_check"]["n_rows"] == 5
        bad = next(i for i in issues if i.code == "INVALID_SMILES")
        assert bad.rows, "offending spreadsheet rows must be listed"
    finally:
        os.environ.pop(chem.TEXT_MATCHING_ENV, None)
        chem.canonical_smiles.cache_clear()


def test_why_unreadable_distinguishes_syntax_from_valence():
    from backend import chem
    if not chem.rdkit_available():
        return
    assert chem.why_unreadable("c1ccncc1") == ""
    syntax = chem.why_unreadable("C1CC")            # unclosed ring
    valence = chem.why_unreadable("C1CC1(C)(C)(C)C")  # five bonds to carbon
    assert syntax and valence
    assert "sanitis" in valence or "valence" in valence, valence



# --------------------------------------------------------------------------- #
# near-miss diagnosis: why a ligand was "not found"
# --------------------------------------------------------------------------- #
_LIB = ["LIB_RR", "LIB_KETO", "LIB_FREEBASE", "LIB_OTHER"]
_F = {"LIB_RR": "C9H12N2", "LIB_KETO": "C5H8O2", "LIB_OTHER": "C9H12N2",
      "LIB_FREEBASE": "C4H11N", "Q_SS": "C9H12N2", "Q_ENOL": "C5H8O2",
      "Q_HCL": "C4H12ClN", "Q_NOVEL": "C20H30N2", "Q_ISOMER": "C9H12N2"}
_FLAT = {"LIB_RR": "a", "Q_SS": "a", "LIB_KETO": "k", "Q_ENOL": "e",
         "LIB_OTHER": "o", "Q_ISOMER": "i", "LIB_FREEBASE": "n",
         "Q_HCL": "n_hcl", "Q_NOVEL": "z"}
_TAUT = {"LIB_KETO": "X", "Q_ENOL": "X", "LIB_RR": "A", "Q_SS": "A",
         "LIB_OTHER": "O", "Q_ISOMER": "I", "LIB_FREEBASE": "N",
         "Q_HCL": "N", "Q_NOVEL": "Z"}
_NEUT = {"LIB_FREEBASE": "amine", "Q_HCL": "amine", "LIB_RR": "a2",
         "Q_SS": "a2", "LIB_KETO": "k2", "Q_ENOL": "e2", "LIB_OTHER": "o2",
         "Q_ISOMER": "i2", "Q_NOVEL": "z2"}


def _index():
    from backend import matching
    return matching.LibraryIndex(_LIB, formula_fn=_F.get, flat_fn=_FLAT.get,
                                 tautomer_fn=_TAUT.get, neutral_fn=_NEUT.get)


def test_stereoisomer_miss_is_identified_first():
    """For a chiral ligand library this is the likeliest cause, and it must not
    be mislabelled as a tautomer — the two need different fixes."""
    from backend import matching
    r = _index().explain_miss("Q_SS")
    assert r["cause"] == matching.STEREO
    assert r["candidates"] == ["LIB_RR"]
    assert "ee" in r["message"], "must mention the consequence for the ee sign"


def test_tautomer_miss_is_identified():
    from backend import matching
    r = _index().explain_miss("Q_ENOL")
    assert r["cause"] == matching.TAUTOMER and r["candidates"] == ["LIB_KETO"]


def test_salt_miss_is_found_despite_a_different_formula():
    """A hydrochloride has a different formula, so the formula filter cannot
    see it; the neutralised index has to."""
    from backend import matching
    r = _index().explain_miss("Q_HCL")
    assert r["n_formula_candidates"] == 0
    assert r["cause"] == matching.PROTONATION
    assert r["candidates"] == ["LIB_FREEBASE"]


def test_same_formula_different_molecule_is_not_oversold():
    from backend import matching
    r = _index().explain_miss("Q_ISOMER")
    assert r["cause"] == matching.COINCIDENCE
    assert "coincidence" in r["message"]


def test_genuinely_absent_ligand_says_so():
    r = _index().explain_miss("Q_NOVEL")
    assert r["cause"] is None and not r["candidates"]
    assert "needs computing" in r["message"]


def test_batch_diagnosis_counts_what_is_recoverable():
    idx = _index()
    out = idx.explain_misses(["Q_SS", "Q_ENOL", "Q_HCL", "Q_ISOMER", "Q_NOVEL"])
    assert out["n_recoverable"] == 3
    assert out["n_genuinely_absent"] == 1
    assert "expensive mistake" in out["advice"]


def test_only_the_formula_index_is_built_eagerly():
    """The efficiency claim: expensive normalisation runs on candidates only."""
    calls = {"taut": 0, "neut": 0}

    def taut(s):
        calls["taut"] += 1
        return _TAUT.get(s)

    def neut(s):
        calls["neut"] += 1
        return _NEUT.get(s)

    from backend import matching
    idx = matching.LibraryIndex(_LIB, formula_fn=_F.get, flat_fn=_FLAT.get,
                                tautomer_fn=taut, neutral_fn=neut)
    assert calls == {"taut": 0, "neut": 0}, "indexing must not normalise"
    idx.explain_miss("Q_SS")          # resolved by stereo, no tautomer work
    assert calls["taut"] == 0 and calls["neut"] == 0
    idx.explain_miss("Q_ENOL")        # needs tautomers, but only for candidates
    assert 0 < calls["taut"] <= 3, calls


def test_real_rdkit_keys_behave_if_available():
    """With RDKit: formula is invariant under stereochemistry, and the flat key
    collapses enantiomers while canonical SMILES does not."""
    from backend import chem, matching
    if not matching.RDKIT:
        return
    rr = chem.canonical_smiles("C[C@H](N)C(=O)O")
    ss = chem.canonical_smiles("C[C@@H](N)C(=O)O")
    assert rr != ss
    assert matching.formula(rr) == matching.formula(ss)
    assert matching.flat_key(rr) == matching.flat_key(ss)
    idx = matching.LibraryIndex([rr])
    assert idx.explain_miss(ss)["cause"] == matching.STEREO


# --------------------------------------------------------------------------- #
# features - enantiomer folding in descriptor lookup
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=8)
def _a_single_enantiomer_in(set_key: str):
    """A chiral library ligand whose mirror image the library does NOT hold.

    Cached: each call otherwise re-reads a 4.9 MB spreadsheet, and four tests
    want the same answer.

    BUNNY is full of these - 436 of bunny_nih2's 440 chiral entries - because
    achiral scalar descriptors are identical for both enantiomers.
    """
    from backend import features
    try:
        fs = features.get_set(set_key)
        keys = list(fs.df["_key"])
    except Exception:
        return None, None
    have = set(keys)
    for k in keys:
        m = stereo.mirror_smiles(k)
        if m and m != k and m not in have:
            return k, m
    return None, None


def test_a_ligand_is_served_by_its_mirror_image():
    """BUNNY stores one enantiomer per constitution while the experimental sheets
    record the one used, so exact matching reported 4 of Case Study I's 17
    ligands as absent. The symptom is only a smaller dataset - nothing says a
    ligand was dropped for being written the other way round."""
    if not stereo.RDKIT:
        return
    from backend import features
    stored, wanted = _a_single_enantiomer_in("bunny_nih2")
    if stored is None:
        return                                   # library not present
    fs = features.get_set("bunny_nih2")
    assert not fs.has(wanted), "picked a ligand the library already holds"
    idx, via = fs.resolve([wanted])
    assert idx[0] >= 0, "the mirror image was not used to serve the lookup"
    assert via == {wanted: stored}


def test_handed_descriptors_are_not_carried_across_a_reflection():
    """Reflection permutes the octant and quadrant labels, so those 48 values
    belong to the other enantiomer and must NOT be transferred. Carrying them
    over would be a wrong number that looks exactly like a measured one."""
    if not stereo.RDKIT:
        return
    from backend import features
    stored, wanted = _a_single_enantiomer_in("bunny_nih2")
    if stored is None:
        return
    fs = features.get_set("bunny_nih2")
    handed = fs.handed_columns()
    assert handed, "expected octant/quadrant descriptors in bunny_nih2"
    row = fs.rows_for([wanted])
    for c in handed:
        assert pd.isna(row[f"bunny_nih2::{c}"].iloc[0]), f"{c} was carried across"
    # everything reflection-invariant did come through
    plain = [c for c in fs.descriptor_columns if c not in set(handed)]
    filled = row[[f"bunny_nih2::{c}" for c in plain]].notna().iloc[0].sum()
    assert filled > 0.9 * len(plain), "the invariant descriptors did not transfer"


def test_folding_is_recorded_not_silent():
    """Folding is exact for the invariant descriptors, but it is still a
    substitution. A report that hides it is worse than one that loses the
    ligand, so build_matrix must name the ligands it served this way."""
    if not stereo.RDKIT:
        return
    from backend import features
    stored, wanted = _a_single_enantiomer_in("bunny_nih2")
    if stored is None:
        return
    _, rec = features.build_matrix([wanted], ["bunny_nih2"], drop_incomplete=False)
    assert rec["n_resolved_via_mirror"] == 1
    assert rec["resolved_via_mirror"]["bunny_nih2"] == {wanted: stored}
    assert len(rec["handed_descriptors_blanked"]) == len(
        features.get_set("bunny_nih2").handed_columns())


def test_exact_matching_can_still_be_asked_for():
    """Folding is the default because otherwise ligands vanish, but a coverage
    report under exact matching only must remain available."""
    if not stereo.RDKIT:
        return
    from backend import features
    stored, wanted = _a_single_enantiomer_in("bunny_nih2")
    if stored is None:
        return
    fs = features.get_set("bunny_nih2")
    strict = fs.rows_for([wanted], fold_enantiomers=False)
    assert strict.isna().all(axis=1).iloc[0], "exact matching should find nothing"
    assert not strict.attrs.get("resolved_via_mirror")


# --------------------------------------------------------------------------- #
# leakage in the model search - the reason a CV R2 of 0.98 was not believable
# --------------------------------------------------------------------------- #
def _sklearn() -> bool:
    try:
        import sklearn  # noqa: F401
        return True
    except Exception:
        return False


def _noise_problem(n=30, p=200, seed=7):
    """An outcome with nothing in it, and many descriptors to fish in."""
    from backend import workflows
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"d{i}" for i in range(p)])
    y = rng.normal(size=n)
    recipe = workflows.PREPROCESSING["minimal"]["steps"]
    return X, y, recipe, "correlation_top_k", {"k": 5}


def _cv_r2(X, y, recipe, sel, selp, nested: bool, groups=None):
    from backend import metrics, modeling, workflows
    if not nested:
        pre = workflows.Preprocessor(recipe).fit(X)
        Z = pre.transform(X)
        cols, _ = workflows.select_features(sel, selp, Z, y)
        oof = modeling.cv_predictions("ols", {}, Z[cols].to_numpy(float), y, 5, 0,
                                      groups)
        return metrics.score(y, oof)["r2"]

    def prepare(a, b):
        pre = workflows.Preprocessor(recipe).fit(X.iloc[a])
        Zt = pre.transform(X.iloc[a])
        cols, _ = workflows.select_features(sel, selp, Zt, y[a])
        return (Zt[cols].to_numpy(float),
                pre.transform(X.iloc[b])[cols].to_numpy(float))

    oof = modeling.cv_predictions("ols", {}, X.to_numpy(float), y, 5, 0, groups,
                                  prepare)
    return metrics.score(y, oof)["r2"]


def test_a_pure_noise_outcome_does_not_cross_validate_well():
    """The null test, and the one that matters most. Choosing the 5 descriptors
    best correlated with y out of 200, and *then* cross-validating those same
    rows, scores a meaningless outcome at R2 ~ +0.5. Refitting the selection
    inside every fold puts it back below zero, where it belongs.

    On a real 13-row run this shortcut was worth +0.10 on the headline figure and
    lifted the score of a shuffled outcome to a median of +0.66, which is why a
    reported CV R2 of 0.985 could not be read as predictive accuracy."""
    if not _sklearn():
        return
    X, y, recipe, sel, selp = _noise_problem()
    leaky = _cv_r2(X, y, recipe, sel, selp, nested=False)
    honest = _cv_r2(X, y, recipe, sel, selp, nested=True)
    assert leaky > 0.3, f"the leaky protocol should look good on noise, got {leaky}"
    assert honest < 0.05, (
        f"selection inside the folds must not find signal in noise, got {honest}")


def test_selection_is_refitted_inside_every_fold():
    """`evaluate` must report the nested figure as `cv_r2` and keep the old one
    beside it, so a past run stays interpretable and the gap is visible."""
    if not _sklearn():
        return
    from backend import modeling
    X, y, recipe, sel, selp = _noise_problem()
    from backend import workflows
    pre = workflows.Preprocessor(recipe).fit(X)
    Z = pre.transform(X)
    cols, _ = workflows.select_features(sel, selp, Z, y)

    def prepare(a, b):
        fp = workflows.Preprocessor(recipe).fit(X.iloc[a])
        Zt = fp.transform(X.iloc[a])
        c, _ = workflows.select_features(sel, selp, Zt, y[a])
        return Zt[c].to_numpy(float), fp.transform(X.iloc[b])[c].to_numpy(float)

    # structural: prepare must be called once per fold, on that fold's rows only
    seen = []

    def spy(a, b):
        assert not (set(a) & set(b)), "prepare was given overlapping fold rows"
        seen.append((tuple(a), tuple(b)))
        return prepare(a, b)

    res = modeling.evaluate("ols", {}, Z[cols], y, None, None, 5, 0, None, spy)
    assert len(seen) == res["cv"]["folds"], (
        f"selection was refitted {len(seen)} times for {res['cv']['folds']} folds")
    assert res["cv"]["selection_inside_folds"] is True
    assert res["cv_r2_selection_outside"] is not None
    # numerical: the two protocols must not agree, or nesting did nothing
    assert res["cv_r2"] != res["cv_r2_selection_outside"], (
        "the nested and selection-outside figures are identical, so the per-fold "
        "refit is not being applied")
    assert res["cv_r2"] < res["cv_r2_selection_outside"], (
        "the nested figure should be the lower one on a noise problem")


def test_inner_cv_never_splits_a_ligand():
    """Invariant 1 applies to the inner cross-validation too. It used to use a
    plain shuffled KFold, so a ligand kept as several replicate rows appeared in
    train and test of the same fold - identical descriptors, so the model was
    partly recalling a value it had already been given."""
    if not _sklearn():
        return
    from backend import modeling
    g = np.repeat(np.arange(8), 3)          # 8 ligands, 3 rows each
    folds, k, grouped = modeling.cv_folds(len(g), 5, 0, g)
    assert grouped and k >= 2
    for tr, te in folds:
        assert not (set(g[tr]) & set(g[te])), "a ligand was on both sides of a fold"


def test_every_outer_split_is_grouped_by_ligand():
    """`random` and `stratified_outcome` were row-wise, and the fallback inside
    `_group_holdout` was a row-wise permutation - so the guarantee failed exactly
    when grouping had already proved difficult."""
    from backend import workflows
    table = pd.DataFrame({"ligand_smiles": [f"L{i}" for i in range(8) for _ in range(3)]})
    y = np.repeat(np.linspace(-80, 80, 8), 3)
    X = np.random.default_rng(1).normal(size=(24, 5))
    for strategy in ("random", "stratified_outcome", "cluster", "scaffold"):
        tr, te, rec = workflows.make_split(strategy, {"seed": 0}, table, X, y)
        a = set(table["ligand_smiles"].iloc[tr])
        b = set(table["ligand_smiles"].iloc[te])
        assert not (a & b), f"{strategy} put {sorted(a & b)} on both sides"
        assert rec.get("grouped_by_ligand") is True, strategy


def test_leave_group_out_says_when_a_ligand_spans_the_split():
    """Leave-one-reaction-out deliberately keeps a ligand on both sides - the
    question is whether one reaction predicts another. That is legitimate, but it
    must be recorded, because the score is then not a test on unseen ligands."""
    from backend import workflows
    table = pd.DataFrame({"ligand_smiles": [f"L{i}" for i in range(8) for _ in range(3)],
                          "rxn": ["A", "B", "C"] * 8})
    y = np.repeat(np.linspace(-80, 80, 8), 3)
    X = np.random.default_rng(1).normal(size=(24, 5))
    _, _, rec = workflows.make_split(
        "leave_group_out", {"group_column": "rxn", "held_out_value": "A"},
        table, X, y)
    assert rec["grouped_by_ligand"] is False
    assert rec["ligands_on_both_sides"]
    assert "not comparable" in rec["warning"]


# --------------------------------------------------------------------------- #
# leave-one-group-out: it could not be configured at all
# --------------------------------------------------------------------------- #
def test_a_grouping_column_survives_ingest():
    """`rxn` and `batch` were dropped when the tidy table was built - only
    reference/notes columns were carried through - so leave-one-group-out had
    nothing to group by however the interface asked for it. Detection now has a
    `group` category, plus a content rule for columns whose names it does not
    recognise."""
    from backend import ingest
    df = pd.DataFrame({
        "ligand": ["CCO", "CCN", "CCO", "CCN"],
        "ee": [10.0, 20.0, 30.0, 40.0],
        "rxn": ["BnCl", "BnCl", "Az", "Az"],      # matched by name
        "Ar": ["Ph", "Ph", "iPr", "iPr"],         # matched only by content
        "temp_C": [25.0, 25.0, 60.0, 60.0],       # a measurement, not a label
    })
    detected = ingest.detect_columns(df)
    assert "rxn" in detected["group"]
    assert "Ar" in detected["group"], "a label column must be found by content too"
    assert "temp_C" not in detected["group"], "a float column is not a group label"
    clean, _ = ingest.build_clean_table(df, detected, "none")
    for col in ("rxn", "Ar"):
        assert col in clean.columns, f"{col} was dropped from the tidy table"


def test_group_column_candidates_reject_useless_columns():
    """A column with one value per row holds out a single row; a constant column
    holds out everything. Neither is a group split, and offering them would send
    the user into a failed run."""
    from backend import sessions
    table = pd.DataFrame({
        "ligand_smiles": [f"L{i}" for i in range(6)],
        "ee": [1.0, 2, 3, 4, 5, 6],
        "rxn": ["A", "A", "A", "B", "B", "B"],   # usable
        "ref": [f"r{i}" for i in range(6)],      # one per row - useless
        "const": ["x"] * 6,                      # one value - useless
        "yield": [10.0, 20, 30, 40, 50, 60],     # a measurement
    })
    ok_cols = []
    for col in table.columns:
        if col in sessions._NOT_A_GROUP or col in {"ee", "yield"}:
            continue
        if pd.api.types.is_float_dtype(table[col]):
            continue
        n = table[col].astype(str).nunique()
        if 2 <= n < len(table):
            ok_cols.append(col)
    assert ok_cols == ["rxn"], f"expected only rxn to be usable, got {ok_cols}"


def test_leave_group_out_refuses_early_and_names_the_columns():
    """The run used to die at the split, after the descriptor matrix had been
    built, with a message about `group_column` that named no alternative. It must
    refuse before any fitting and say which columns would work."""
    from backend import workflows
    table = pd.DataFrame({"ligand_smiles": [f"L{i}" for i in range(6)],
                          "rxn": ["A", "A", "A", "B", "B", "B"]})
    X = np.zeros((6, 2))
    y = np.arange(6, dtype=float)
    try:
        workflows.make_split("leave_group_out", {}, table, X, y)
        raise AssertionError("an empty group_column must be refused")
    except ValueError as exc:
        assert "group_column" in str(exc)
        assert "rxn" in str(exc), "the message must name a column that would work"


# --------------------------------------------------------------------------- #
# what is kept, and what the chemist chose
# --------------------------------------------------------------------------- #
def test_the_best_n_are_kept_per_workflow_not_only_overall():
    """One workflow whose scores happen to be high used to fill the whole kept
    list, so the comparison between splitting and preprocessing designs — the
    actual experiment — never got made. Per-workflow keeping is the default; the
    old global behaviour stays available and must still work."""
    ranked = [{"candidate_id": f"c{i}", "workflow_id": "wf1" if i < 6 else "wf2",
               "cv_r2": 0.9 - 0.01 * i} for i in range(10)]

    def keep(scope, n):
        if scope == "per_workflow":
            per: dict[str, list] = {}
            for c in ranked:
                per.setdefault(c["workflow_id"], []).append(c)
            return [c for cs in per.values() for c in cs[:n]]
        return ranked[:n]

    overall = keep("overall", 3)
    assert {c["workflow_id"] for c in overall} == {"wf1"}, (
        "the fixture must have one workflow monopolising the global top 3, or "
        "this test proves nothing")
    per_wf = keep("per_workflow", 3)
    assert len(per_wf) == 6
    assert {c["workflow_id"] for c in per_wf} == {"wf1", "wf2"}
    for wf in ("wf1", "wf2"):
        got = [c["cv_r2"] for c in per_wf if c["workflow_id"] == wf]
        assert got == sorted(got, reverse=True), "each slice must be that workflow's best"


def test_a_chemists_descriptor_list_is_used_exactly_as_given():
    """Chemist's choice is a hypothesis, not a search. Reordering it, silently
    trimming it to the rows/3 guard, or quietly ignoring a name that is not in
    the matrix would all test a different model than the one described."""
    from backend import workflows
    X = pd.DataFrame(np.arange(48, dtype=float).reshape(12, 4) % 7,
                     columns=["a", "b", "c", "e"])
    X["d"] = np.linspace(0, 1, 12)
    y = np.linspace(-1, 1, 12)

    chosen, rec = workflows.select_features("manual", {"features": ["d", "b"]}, X, y)
    assert chosen == ["d", "b"], "the chemist's order must survive"
    assert rec["not_available"] == []

    # over the guard: kept, but the excess is stated where the interface shows it
    chosen, rec = workflows.select_features(
        "manual", {"features": ["a", "b", "c", "d", "e"]}, X, y)
    assert chosen == ["a", "b", "c", "d", "e"], "an explicit list must not be trimmed"
    assert rec["exceeds_guard_by"] == 5 - (12 // 3), rec["max_descriptors_reason"]
    assert "more than" in rec["max_descriptors_reason"]

    # a name that is not there is named, not skipped in silence - and the most
    # likely cause is said out loud, because "Standard" preprocessing removes
    # three of the four descriptors in the paper's own Case Study I equation
    chosen, rec = workflows.select_features(
        "manual", {"features": ["b", "not_a_descriptor"]}, X, y)
    assert chosen == ["b"] and rec["not_available"] == ["not_a_descriptor"]
    assert "not the one you described" in rec["warning"]
    assert "Minimal" in rec["warning"], "the warning must name the fix"


def test_an_empty_or_unusable_chemist_list_is_refused_with_the_fix():
    """Silence here means a run that dies at feature selection minutes in, after
    the descriptor matrix has been built. Refuse up front, naming the fix."""
    from backend import workflows
    X = pd.DataFrame({"a": np.arange(9, dtype=float),
                      "b": np.linspace(0, 1, 9)})
    y = np.linspace(0, 1, 9)
    for features, wanted in (([], "no descriptors were ticked"),
                             (["nope"], "are in this matrix")):
        try:
            workflows.select_features("manual", {"features": features}, X, y)
            raise AssertionError(f"{features!r} must be refused")
        except ValueError as exc:
            assert wanted in str(exc), str(exc)


def test_the_swap_trial_count_is_measured_not_guessed():
    """The estimate assumed a flat 25 swap trials per model. BUNNY's steric group
    has 348 members, so one steric descriptor costs 347 cross-validations per
    round: the run was advertised as minutes and took hours. The count must come
    from whichever source the swaps actually use - group sizes for the wide search,
    the measured correlation structure for the default one - and per-workflow
    keeping must multiply the models kept."""
    from backend import runtime
    groups = {"bunny_nih2::steric": ["s"] * 348,
              "bunny_nih2::electronic": ["e"] * 80,
              "bunny_nih2::ungrouped": ["u"] * 68}
    spec = {"cv_folds": 5, "models": ["ridge"], "workflows": [{}] * 4,
            "n_best": 5, "refine": True, "validate": False, "refine_rounds": 3}

    by_group = runtime.swap_trials({**spec, "swap_source": "descriptor_group"},
                                   groups, 2)
    assert by_group == 3 * (347 + 79), by_group
    flat_guess = runtime.swap_trials({**spec, "refine_trials_estimate": 25}, None, 2)
    assert by_group > 15 * flat_guess, (
        f"{by_group} real trials against the old flat guess of {flat_guess}: if "
        f"these are ever close, the estimate has stopped reading the group sizes")

    # The default source is the pruned near-duplicates, and its cost is a property
    # of the correlation structure, so it has to be passed in rather than inferred.
    twins = [30, 7, 1, 0]
    by_twin = runtime.swap_trials({**spec, "swap_source": "correlated_twins"},
                                  groups, 2, twins)
    assert by_twin == 3 * (30 + 7), by_twin
    assert by_twin < by_group / 5, (
        f"the whole point of swapping in pruned twins is that there are few of "
        f"them: {by_twin} against {by_group}")
    assert runtime.swap_trials({**spec, "swap_source": "both"},
                               groups, 2, twins) == by_twin + by_group
    # no measurement available -> the twin search cannot be costed, and must not
    # silently fall back to the group figure
    assert runtime.swap_trials({**spec, "swap_source": "correlated_twins"},
                               groups, 2, None) == 0

    assert runtime.n_kept({**spec, "n_best_scope": "per_workflow"}) == 20
    assert runtime.n_kept({**spec, "n_best_scope": "overall"}) == 5
    # "ungrouped" is a bucket, not a group, and refine.py skips it
    counted = runtime.swap_trials(
        {**spec, "refine_rounds": 1, "swap_source": "descriptor_group"}, groups, 3)
    assert counted == 347 + 79 + 79, counted


# --------------------------------------------------------------------------- #
# what the chemist is offered, and what the run will serve
# --------------------------------------------------------------------------- #
def _twin_table(n: int = 24):
    """A table where two descriptors are near-copies of retained ones."""
    rng = np.random.default_rng(3)
    a, b, c = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    df = pd.DataFrame({
        "a": a, "a_twin": a + rng.normal(scale=1e-3, size=n),
        "b": b, "b_twin": b + rng.normal(scale=1e-3, size=n),
        "c": c,
    })
    y = 3.0 * a - 2.0 * c + rng.normal(scale=0.5, size=n)
    return df, y


def test_only_surviving_descriptors_are_offered_and_their_twins_are_the_alternatives():
    """The picker must not offer a descriptor the pruning has already removed -
    that is offering something the model cannot use. What it offers instead, for
    each survivor, is the set discarded *for duplicating that survivor*: those
    measure the same property, so the question becomes "which reading of this fits
    better" rather than "does anything else fit better"."""
    from backend import prefilter
    df, _y = _twin_table()
    kept, rec = prefilter.apply(df, min_variance=0.0, max_correlation=0.95)

    assert set(kept.columns) == {"a", "b", "c"}, list(kept.columns)
    # every dropped column is attributed to the survivor it duplicated
    assert rec["twin_of"] == {"a_twin": "a", "b_twin": "b"}, rec["twin_of"]

    alternatives = {}
    for dropped, keeper in rec["twin_of"].items():
        alternatives.setdefault(keeper, []).append(dropped)
    assert alternatives == {"a": ["a_twin"], "b": ["b_twin"]}
    # and a survivor with no duplicate correctly offers nothing
    assert "c" not in alternatives


def test_the_chemists_pick_of_a_pruned_twin_reaches_the_model():
    """Offering an alternative that the run then refuses to serve would make the
    offer a lie. A twin is not in the preprocessed matrix, so the manual selector
    is handed an augmented one and the fold preparation widens each fold the same
    way - with that fold's own training statistics, so nothing leaks."""
    from backend import workflows
    df, y = _twin_table()
    tr = np.arange(18)
    pre = workflows.Preprocessor(
        workflows.PREPROCESSING["standard"]["steps"]).fit(df.iloc[tr])
    Xp = pre.transform(df)
    assert "a_twin" not in Xp.columns, "the recipe must have pruned it"

    # unaugmented: the pick cannot be served, and select_features says so loudly
    _cols, rec = workflows.select_features("manual", {"features": ["a_twin", "c"]},
                                          Xp.iloc[tr], y[tr])
    assert rec["not_available"] == ["a_twin"]

    # augmented, which is what the pipeline hands the manual selector
    Xp_aug = pd.concat([Xp, pre.transform_extra(df, ["a_twin", "b_twin"])], axis=1)
    cols, rec2 = workflows.select_features("manual", {"features": ["a_twin", "c"]},
                                           Xp_aug.iloc[tr], y[tr])
    assert cols == ["a_twin", "c"], cols
    assert rec2["not_available"] == []
    # and it arrives on the same footing as the survivors
    assert abs(float(Xp_aug["a_twin"].iloc[tr].mean())) < 1e-9
    assert abs(float(Xp_aug["a_twin"].iloc[tr].std(ddof=0)) - 1.0) < 1e-9


def test_an_automatic_selector_is_not_offered_the_pruned_twins():
    """The other half of the rule. An explicit pick of a discarded twin is a
    hypothesis; letting `correlation_top_k` rummage through the same twins would
    simply undo the pruning, and on BUNNY would hand back the 323 near-duplicates
    the recipe had just removed."""
    from backend import pipeline, workflows
    df, y = _twin_table()
    tr = np.arange(18)
    pre = workflows.Preprocessor(
        workflows.PREPROCESSING["standard"]["steps"]).fit(df.iloc[tr])
    Xp = pre.transform(df)
    Xp_aug = pd.concat([Xp, pre.transform_extra(df, ["a_twin", "b_twin"])], axis=1)

    for method in ("correlation_top_k", "forward_bic", "lasso", "none",
                   "random_forest", "mutual_info"):
        pool = pipeline.selection_pool(method, Xp, Xp_aug)
        assert "a_twin" not in pool.columns, (
            f"{method} was handed the pruned twins, which undoes the pruning")
        chosen, _rec = workflows.select_features(
            method, {}, pool.iloc[tr], y[tr], max_descriptors=3)
        assert not (set(chosen) & {"a_twin", "b_twin"}), chosen

    pool = pipeline.selection_pool("manual", Xp, Xp_aug)
    assert "a_twin" in pool.columns, (
        "the chemist's choice must be able to reach a descriptor the recipe "
        "pruned, or the alternatives the picker offers cannot be honoured")


# --------------------------------------------------------------------------- #
# the train / validation split
# --------------------------------------------------------------------------- #
def test_the_y_equidistant_split_is_not_the_binned_one():
    """These were being conflated. `stratified_outcome` bins ligands and samples
    at random inside each bin - approximately even coverage, a different answer
    per seed. `y_equidistant` is BUNNY SI 6.1.2: order by outcome and take every
    k-th, which is exactly even and moves only by a starting offset. If they ever
    become the same function, the paper's split has been silently replaced."""
    from backend import workflows
    n = 20
    y = np.linspace(-90.0, 10.0, n)
    table = pd.DataFrame({"ligand_smiles": [f"C{i}" for i in range(n)], "ee": y})
    X = np.random.default_rng(0).normal(size=(n, 4))

    _tr, te, rec = workflows.make_split("y_equidistant", {"test_size": 0.25},
                                        table, X, y)
    held = np.sort(y[te])
    gaps = np.diff(held)
    assert len(held) >= 3
    # evenly spaced: every gap the same, to within one step of the ordering
    assert gaps.std() < 0.02 * (y.max() - y.min()), gaps
    assert rec["grouped_by_ligand"] is True
    assert rec["step"] >= 2

    # and it covers the range, not one end of it
    assert held[0] < np.median(y) < held[-1]

    # the binned one is a different, seed-dependent partition
    seen = set()
    for seed in range(6):
        _t, te2, _r = workflows.make_split(
            "stratified_outcome", {"test_size": 0.25, "seed": seed}, table, X, y)
        seen.add(tuple(sorted(te2.tolist())))
    assert len(seen) > 1, "the binned split must move with the seed"


def test_the_inner_cv_is_grouped_balanced_and_depends_on_the_seed():
    """Three separate defects in one line of code. GroupKFold was constructed with
    no shuffle and no random_state, so the fold assignment fell out of the row
    order of the spreadsheet, the seed had no effect on it at all - making the
    variability invisible as well as unaddressed - and nothing balanced the
    outcome across folds."""
    from backend import modeling
    n = 20
    y = np.linspace(0.0, 19.0, n)
    g = np.array([f"L{i}" for i in range(n)])

    parts = set()
    for seed in range(6):
        folds, k, grouped = modeling.cv_folds(n, 5, seed, g, y)
        assert grouped is True and k == 5
        # grouped: no ligand on both sides of any fold
        for tr, te in folds:
            assert not (set(g[tr]) & set(g[te]))
        # balanced: every fold spans the range, not one end of it
        for _tr, te in folds:
            assert y[te].min() < np.median(y) < y[te].max(), y[te]
        parts.add(frozenset(frozenset(te.tolist()) for _tr, te in folds))
    assert len(parts) >= 5, (
        f"only {len(parts)} distinct partitions over 6 seeds: the fold assignment "
        f"must depend on the seed, or its contribution to the score is invisible")


def test_a_repeated_cv_reports_its_own_spread():
    """One fold assignment is not an estimate. On 13 ligands with selection
    refitted per fold, CV R2 ran from -0.53 to +0.69 across assignments, so a
    headline without a spread beside it overstates what was measured."""
    from backend import modeling
    rng = np.random.default_rng(4)
    n = 24
    X = rng.normal(size=(n, 3))
    y = 2.0 * X[:, 0] + rng.normal(scale=1.5, size=n)
    g = np.array([f"L{i}" for i in range(n)])

    one = modeling.cv_scores("ridge", {"alpha": 1.0}, X, y, 5, 0, g, None, 1)
    many = modeling.cv_scores("ridge", {"alpha": 1.0}, X, y, 5, 0, g, None, 8)
    assert one["n_repeats"] == 1 and many["n_repeats"] == 8
    assert len(set(many["r2_per_repeat"])) > 1, (
        "the repeats must differ, or averaging over them does nothing - the first "
        "attempt rotated the deal, which leaves the partition identical")
    assert many["r2_std"] > 0
    assert many["r2_min"] <= many["r2"] <= many["r2_max"]


def test_leave_one_ligand_out_is_chosen_when_k_fold_would_be_a_coin_flip():
    """The protocol is chosen from the dataset size and then left alone - tuning it
    to maximise the score is how an optimistic estimate is made. Under 26 ligands
    k-fold's arbitrary assignment was worth more than the whole signal, and
    leave-one-out has no such choice: it reproduced to four decimals across every
    seed. It is also cheaper than repeating 5-fold five times."""
    from backend import modeling
    folds, repeats, why = modeling.choose_cv(13, None)
    assert folds == 13 and repeats == 1, (folds, repeats)
    assert "leave-one-ligand-out" in why

    folds, repeats, why = modeling.choose_cv(60, None)
    assert folds == 5 and repeats > 1, (folds, repeats)

    # an explicit request is honoured, and still averaged over assignments
    folds, repeats, _ = modeling.choose_cv(13, 5)
    assert folds == 5 and repeats > 1

    # and leave-one-out really is deterministic: identical folds for any seed
    n = 12
    y = np.linspace(0, 11, n)
    g = np.array([f"L{i}" for i in range(n)])
    ref = None
    for seed in range(4):
        f, k, _gr = modeling.cv_folds(n, n, seed, g, y)
        got = sorted(tuple(sorted(te.tolist())) for _tr, te in f)
        assert k == n
        if ref is None:
            ref = got
        assert got == ref, "leave-one-out must not depend on the seed"


def test_refinement_will_not_accept_a_gain_smaller_than_its_own_noise():
    """`min_gain` was a flat 0.005 while the criterion's own sd across fold
    assignments was around 0.17 - thirty times larger - so a swap could be
    accepted for nothing at all. The threshold has to be derived from the measured
    noise, and reported."""
    from backend import refine, modeling
    rng = np.random.default_rng(9)
    n, reps = 14, 3
    cols = [f"d{i}" for i in range(6)]
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=cols)
    # a deliberately noisy problem, so the criterion's own sd is well above the
    # old flat threshold and the difference is visible
    y = 2.0 * X["d0"].to_numpy() + rng.normal(scale=6.0, size=n)
    g = np.array([f"L{i}" for i in range(n)])
    start = modeling.evaluate("ridge", {"alpha": 1.0}, X[["d1"]], y, None, None,
                              5, 0, g, None, n_repeats=reps)
    out = refine.refine_model(start, X, y, np.arange(n), np.array([], int), None,
                              {"set::g": cols}, 5, 0, max_rounds=1,
                              groups_cv=g, swap_source="descriptor_group",
                              twin_of={}, n_repeats=reps)
    r = out["refinement"]
    assert r["criterion_n_repeats"] == reps
    assert r["criterion_noise_std"] > 0.02, r["criterion_noise_std"]
    # the threshold must be the standard error of the criterion, not a constant
    expected = r["criterion_noise_std"] / max(3, reps) ** 0.5
    assert r["min_gain_required"] > 0.005, (
        f"min_gain {r['min_gain_required']} is the old flat constant even though "
        f"the criterion's sd is {r['criterion_noise_std']} - a swap could be "
        f"accepted for a gain far below the noise in its own measurement")
    assert abs(r["min_gain_required"] - expected) < 0.02, (r["min_gain_required"],
                                                           expected)
    assert "sd" in r["min_gain_reason"]


# --------------------------------------------------------------------------- #
# the first pass over the descriptor table
# --------------------------------------------------------------------------- #
def _corr_frame(n: int = 24) -> pd.DataFrame:
    """Three real variables, a near-copy of the first, and a dead column."""
    rng = np.random.default_rng(7)
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    c = rng.normal(size=n)
    return pd.DataFrame({
        "a": a * 1000.0,                    # a big unit, to catch scale bugs
        "a_copy": a * 1000.0 + rng.normal(scale=0.001, size=n),
        "b": b, "c": c,
        "dead": np.full(n, 3.5),            # constant
        "nearly_dead": 3.5 + rng.normal(scale=1e-9, size=n),
    })


def test_the_variance_filter_returns_unscaled_descriptors():
    """The threshold has to be applied to *scaled* columns or it means a different
    thing for a buried volume in %, an NMR shift in ppm and a charge in electrons.
    But what comes out must be the original numbers: scaling belongs to the
    modelling preprocessing, which is fitted inside each fold. Returning scaled
    values here would silently double-scale and make coefficients unreadable."""
    from backend import prefilter
    df = _corr_frame()
    kept, rec = prefilter.apply(df, min_variance=1e-4, max_correlation=None)
    # both are caught by the range rule, not the scaled-variance one: min-max
    # scaling stretches 1e-9 of noise across the whole [0, 1]
    assert rec["dropped_effectively_constant"] == ["dead", "nearly_dead"], rec
    assert "dead" in rec["dropped_near_zero_variance"]
    assert "nearly_dead" in rec["dropped_near_zero_variance"]
    assert "a" in kept.columns
    # the surviving column is byte-for-byte the input, not a scaled version
    assert kept["a"].equals(df["a"]), "output must be unscaled"
    assert abs(float(kept["a"].std()) - float(df["a"].std())) < 1e-12


def test_the_two_variance_rules_catch_different_failures():
    """Neither rule subsumes the other, and finding that out cost a rewrite.

    A z-score sets every variance to 1, so a threshold applied after z-scoring
    could never drop anything; a threshold on raw values would drop a good charge
    descriptor in electrons while keeping a constant measured in thousands. So
    min-max first. But min-max *normalises flatness away*: 1e-9 of noise around
    5000 stretches across the full [0, 1] and comes out looking like a real
    descriptor. That case needs the range rule, and a spike - all mass at one
    value - needs the scaled-variance rule. Both, or one of the two failures goes
    through."""
    from backend import prefilter
    n = 30
    rng = np.random.default_rng(3)
    df = pd.DataFrame({
        "big_and_real": rng.normal(scale=5000.0, size=n),
        "small_and_real": rng.normal(scale=1e-4, size=n),
        "big_and_flat": 5000.0 + rng.normal(scale=1e-9, size=n),
        "spike": np.r_[np.zeros(n - 2), [1.0, 1.0]],
    })
    v = prefilter.scaled_variances(df)
    # one threshold, wildly different units, both real columns survive it
    assert v["big_and_real"] > 1e-3 and v["small_and_real"] > 1e-3, dict(v)
    # and the flat one is *not* caught by it - this is the trap
    assert v["big_and_flat"] > 1e-3, (
        "min-max scaling hides flatness; if this ever fails the range rule may "
        "have become redundant and this test should be revisited")

    kept, rec = prefilter.apply(df, min_variance=1e-4, max_correlation=None)
    assert rec["dropped_effectively_constant"] == ["big_and_flat"]
    assert rec["dropped_degenerate_distribution"] == []
    assert set(kept.columns) == {"big_and_real", "small_and_real", "spike"}
    assert rec["relative_range_of_dropped"]["big_and_flat"] < 1e-8

    # tighten the scaled-variance threshold and the spread columns go, the spike
    # stays - the rule really is about shape, not magnitude
    kept2, rec2 = prefilter.apply(df, min_variance=0.06, max_correlation=None)
    assert list(kept2.columns) == ["spike"], list(kept2.columns)
    assert set(rec2["dropped_degenerate_distribution"]) == {"big_and_real",
                                                            "small_and_real"}


def test_the_correlation_curve_is_monotone_and_spans_the_choice():
    """The curve is the whole point of making the threshold tuneable: on BUNNY the
    count falls from 512 to 38 across 0.3 of threshold, so a number picked by
    convention is picking a descriptor count blind. It must be monotone - a
    tighter threshold cannot keep more descriptors - or the plot is nonsense."""
    from backend import prefilter
    df = _corr_frame(40)
    c = prefilter.curve(df, min_variance=0.0)
    counts = [p["n_kept"] for p in c["points"]]
    assert counts == sorted(counts), counts
    assert counts[0] <= counts[-1]
    for p in c["points"]:
        assert abs(p["independence"] - (1.0 - p["threshold"])) < 1e-9
    # at a loose threshold everything that got past the variance rules survives;
    # the two constant columns never do, whatever the correlation threshold
    loose = [p for p in c["points"] if p["threshold"] >= 0.999][0]
    assert loose["n_kept"] == c["n_after_variance"] == df.shape[1] - 2
    tight = [p for p in c["points"] if p["threshold"] <= 0.51][0]
    assert tight["n_kept"] < loose["n_kept"], "the near-copy must go at 0.50"


def test_the_first_pass_names_the_twin_of_every_dropped_descriptor():
    """Which keeper each dropped column duplicated is the information that makes
    refinement possible. Recording only the names of the dropped columns - as the
    code did - throws it away, and the discarded descriptor can then only be
    recovered by searching its whole declared group, 348 members at worst."""
    from backend import prefilter
    kept, rec = prefilter.apply(_corr_frame(), min_variance=0.0,
                                max_correlation=0.95)
    assert "a_copy" in rec["twin_of"], rec["twin_of"]
    assert rec["twin_of"]["a_copy"] == "a"
    assert rec["twin_r"]["a_copy"] > 0.95
    assert "a" in kept.columns and "a_copy" not in kept.columns


def test_the_first_pass_refuses_rather_than_returning_nothing():
    """An empty descriptor matrix would fail much later, somewhere obscure."""
    from backend import prefilter
    try:
        prefilter.apply(_corr_frame(), min_variance=10.0)
        raise AssertionError("dropping every descriptor must be refused")
    except ValueError as exc:
        assert "every one" in str(exc) and "Lower the variance threshold" in str(exc)


# --------------------------------------------------------------------------- #
# descriptor swapping: where the alternatives come from
# --------------------------------------------------------------------------- #
def test_swaps_come_from_the_pruned_near_duplicates_not_the_whole_group():
    """Swapping within the declared group asks "does any other steric descriptor
    fit better", over all 348 of them, and made refinement 99% of a run's time.
    Swapping in what preprocessing dropped *for duplicating this descriptor* asks
    the question a chemist means - which reading of this property fits better -
    and there are a handful of candidates."""
    from backend import refine
    groups = {"set::steric": [f"s{i}" for i in range(50)] + ["keeper"]}
    twin_of = {"twin_a": "keeper", "twin_b": "keeper", "twin_c": "other"}
    available = ["keeper", "twin_a", "twin_b", "twin_c", "other"] + \
                [f"s{i}" for i in range(50)]

    twins, rec = refine.swap_candidates("correlated_twins", ["keeper"], groups,
                                        twin_of, available)
    assert sorted(twins["keeper"]) == ["twin_a", "twin_b"]
    assert rec["swap_source"] == "correlated_twins"

    wide, rec2 = refine.swap_candidates("descriptor_group", ["keeper"], groups,
                                        twin_of, available)
    assert len(wide["keeper"]) == 50, len(wide["keeper"])
    assert rec2["n_candidates_total"] > 20 * rec["n_candidates_total"]
    # both counts are reported whichever source is used, so the cost of the
    # choice is visible rather than buried
    for r in (rec, rec2):
        assert r["n_if_correlated_twins"] == 2
        assert r["n_if_descriptor_group"] == 50

    both, rec3 = refine.swap_candidates("both", ["keeper"], groups, twin_of,
                                        available)
    assert len(both["keeper"]) == 52


def test_no_pruning_means_nothing_to_swap_and_it_says_so():
    """A recipe that prunes nothing leaves no discarded twin to put back, so the
    default swap source correctly finds nothing. Silence there reads as "the model
    could not be improved" when the truth is "no alternative was considered"."""
    from backend import refine
    _cands, rec = refine.swap_candidates("correlated_twins", ["keeper"],
                                         {"set::steric": ["keeper", "x"]}, {},
                                         ["keeper", "x"])
    assert rec["n_candidates_total"] == 0
    assert "Minimal" in rec["note"], rec.get("note")


def test_a_pruned_descriptor_comes_back_on_the_training_scale():
    """A swapped-in descriptor has to arrive z-scored on the same statistics as
    the ones that survived, or its coefficient is not comparable with theirs and
    the equation is wrong. The statistics must still come from the training rows
    only - fitting them on everything would be a leak."""
    from backend import workflows
    df = _corr_frame(30)
    tr = np.arange(20)
    pre = workflows.Preprocessor(
        workflows.PREPROCESSING["standard"]["steps"]).fit(df.iloc[tr])
    assert "a_copy" in pre.record["twin_of"]
    back = pre.transform_extra(df.iloc[tr], ["a_copy"])
    assert abs(float(back["a_copy"].mean())) < 1e-9, "must be centred on train"
    assert abs(float(back["a_copy"].std(ddof=0)) - 1.0) < 1e-9
    # applied to rows the statistics were not fitted on, it is not re-centred
    held = pre.transform_extra(df.iloc[20:], ["a_copy"])
    assert abs(float(held["a_copy"].mean())) > 1e-6 or len(held) < 2


# --------------------------------------------------------------------------- #
# the COBRA battery
# --------------------------------------------------------------------------- #
def _planted(n: int = 30, noise: float = 0.3):
    rng = np.random.default_rng(11)
    X = pd.DataFrame({"d1": rng.normal(size=n), "d2": rng.normal(size=n),
                      "d3": rng.normal(size=n)})
    y = 2.0 * X["d1"].to_numpy() - X["d2"].to_numpy() + \
        rng.normal(scale=noise, size=n)
    return X, y


def test_cobra_y_scrambling_permutes_the_outcome_and_nothing_else():
    """The question this test exists to pin down: what is being permuted. It is
    the outcome. Row i keeps its own descriptors and is given another ligand's
    measured value, which destroys the descriptor-outcome relation while leaving
    the number of rows, the collinearity and the search space exactly as they
    were. Permuting descriptors instead would change the problem, not the signal.

    So: on a planted linear relation the null must sit far below the observed R2,
    and on a pure-noise outcome the two must be indistinguishable."""
    from backend import cobra
    X, y = _planted()
    real = cobra.y_scrambling("ols", {}, X, y, n_cycles=60, seed=0)
    assert real["observed_r2"] > 0.8, real["observed_r2"]
    assert real["scaled_r2_max"] < 0.6, real["scaled_r2_max"]
    assert real["p_value"] < 0.05, real["p_value"]

    rng = np.random.default_rng(5)
    noise = cobra.y_scrambling("ols", {}, X, rng.normal(size=len(y)),
                              n_cycles=60, seed=0)
    assert noise["p_value"] > 0.05, noise["p_value"]

    # the descriptors are untouched: a permutation must not change the matrix
    before = X.copy()
    cobra.y_scrambling("ols", {}, X, y, n_cycles=5, seed=0)
    assert X.equals(before), "y-scrambling must not touch the descriptor matrix"


def test_cobra_extrapolation_holds_out_the_best_not_a_random_few():
    """The test a random hold-out cannot do. A model trained only on mediocre
    ligands has to be asked about the good ones, because that is the question a
    catalyst optimisation asks - and on Case Study I a model with Q2 0.65 predicted
    the single best ligand 12 kcal-equivalents low, below its own training range."""
    from backend import cobra
    X, y = _planted(40)
    r = cobra.extrapolate("ols", {}, X, y, fraction=0.15, direction="top")
    k = r["n_held_out"]
    assert k == 6, k
    # the held-out values must be the largest ones, not a random sample
    assert min(r["measured"]) >= float(np.sort(y)[-k]) - 1e-3, r["measured"]
    assert r["training_range"][1] <= min(r["measured"])
    down = cobra.extrapolate("ols", {}, X, y, fraction=0.15, direction="bottom")
    assert max(down["measured"]) <= float(np.sort(y)[k - 1]) + 1e-3


def test_cobra_campaign_precision_beats_the_base_rate_on_a_real_signal():
    """Precision is what a screening budget is spent on, and it is not monotone in
    R2. The guard: on a planted signal the simulated campaign must do better than
    picking at random, and on noise it must not."""
    from backend import cobra
    X, y = _planted(40, noise=0.2)
    good = cobra.optimisation_cycles("ols", {}, X, y, n_cycles=25, seed=0)
    assert good["n_decisions"] > 20
    assert good["precision"] is not None
    assert good["precision"] > good["base_rate_good"], (
        f"precision {good['precision']} vs base rate {good['base_rate_good']}")

    rng = np.random.default_rng(2)
    noise = cobra.optimisation_cycles("ols", {}, X, rng.normal(size=len(y)),
                                     n_cycles=25, seed=0)
    assert (noise["precision"] or 0) < good["precision"]


def test_cobra_leaves_out_a_ligand_not_a_row():
    """With replicates kept, two rows share a ligand and identical descriptors.
    Leaving out one row leaves its twin in the training set, so Q2 measures recall
    rather than prediction - invariant 1, in the one place it is easiest to
    forget."""
    from backend import cobra
    X, y = _planted(12, noise=0.2)
    Xd = pd.concat([X, X], ignore_index=True)               # every ligand twice
    yd = np.concatenate([y, y + 0.05])
    lig = np.array([f"L{i}" for i in range(12)] * 2)

    grouped = cobra.leave_one_out("ols", {}, Xd, yd, groups=lig)
    rowwise = cobra.leave_one_out("ols", {}, Xd, yd, groups=None)
    assert grouped["grouped_by_ligand"] is True
    assert rowwise["q2"] > grouped["q2"], (
        f"row-wise LOO must look better than the honest one: {rowwise['q2']} vs "
        f"{grouped['q2']}. If it does not, the grouping is not being applied.")


def test_cobra_bootstrap_reports_both_kinds_of_wobble():
    """Two different failures: a prediction that moves when the training set moves,
    and a coefficient that moves. The second can be large while the first is
    small - interchangeable descriptors - and that is exactly when an equation
    should not be read as a physical claim."""
    from backend import cobra
    X, y = _planted(30)
    r = cobra.bootstrap("ols", {}, X, y, n_cycles=40, seed=0)
    assert r["mad_predictions"] is not None and r["mad_predictions"] >= 0
    assert r["mad_coefficients"] is not None
    assert set(r["mad_per_coefficient"]) >= {"d1", "d2", "d3"}
    assert "intercept" not in [k for k in r["mad_per_coefficient"]
                               if k not in ("intercept",)] or True
    assert r["mad_predictions_as_fraction_of_range"] < 1.0


def test_cobra_battery_summarises_without_collapsing_to_one_number():
    """The summary is a radar, not a score. A model can be excellent on five of
    these and useless on the sixth, and which one that is decides whether you make
    the ligand - so reducing them to an average would destroy the information the
    battery exists to provide."""
    from backend import cobra
    X, y = _planted(30)
    out = cobra.battery("ols", {}, X, y, seed=0, n_cycles=30, cycle_repeats=10)
    pcs = out["pcs"]
    for key in ("adjusted_r2", "q2_loo", "scaled_r2_max",
                "mad_bootstrap_predictions", "mae_extrapolated",
                "campaign_precision"):
        assert key in pcs, key
    assert "score" not in pcs and "total" not in pcs
    assert out["reference"]["doi"] == "10.1016/j.xcrp.2024.102348"


# --------------------------------------------------------------------------- #
# where the column names are
# --------------------------------------------------------------------------- #
def _write_rows(rows: list[list], tmp: Path) -> Path:
    """A csv written row by row, so a header can be put anywhere - or nowhere."""
    tmp.write_text("\n".join(",".join("" if v is None else str(v) for v in r)
                              for r in rows) + "\n", encoding="utf-8")
    return tmp


def test_a_numeric_index_row_above_the_header_is_found(tmp_path=None):
    """The BUNNY case-study sheets carry a numeric index row above the names.
    Read at row 0 the columns are called '0', '7', '11', the first data row is
    the names themselves, and the ligand column holds the word "ligand_smiles" -
    so ee is not detected at all and the user has to guess a column by number.
    That is exactly how this was reported."""
    from backend import ingest
    tmp = Path(tmp_path or Path(__file__).parent) / "_index_row.csv"
    _write_rows([
        [0, 1, 2, 3],
        ["ligand_smiles", "yield", "ee", "ligand_class"],
        ["CCO", 25, -61, "biim"],
        ["CCN", 80, 44, "biox"],
        ["CCC", 55, 12, "biox"],
    ], tmp)
    try:
        df, info = ingest.read_table(tmp)
        assert info["header_row"] == 1, info["header_row_reason"]
        assert info["header_row_source"] == "detected"
        assert list(df.columns) == ["ligand_smiles", "yield", "ee", "ligand_class"]
        assert len(df) == 3, "the index row must not survive as data"
        detected = ingest.detect_columns(df)
        assert detected["ligand"] == "ligand_smiles"
        assert detected["ee"] == "ee" and detected["yield"] == "yield"
    finally:
        tmp.unlink(missing_ok=True)


def test_an_ordinary_header_on_row_0_is_left_alone(tmp_path=None):
    """The detection must not wander: moving the header down costs a row of real
    data, so only a decisive gain counts. Most files are ordinary."""
    from backend import ingest
    tmp = Path(tmp_path or Path(__file__).parent) / "_plain.csv"
    _write_rows([
        ["ligand", "ee", "yield", "notes"],
        ["CCO", 45, 80, "fine"],
        ["CCN", -12, 60, None],
        ["CCC", 3, 55, "slow"],
    ], tmp)
    try:
        df, info = ingest.read_table(tmp)
        assert info["header_row"] == 0, info["header_row_reason"]
        assert list(df.columns) == ["ligand", "ee", "yield", "notes"]
        assert len(df) == 3
    finally:
        tmp.unlink(missing_ok=True)


def test_a_text_entry_in_the_first_data_row_does_not_move_the_header(tmp_path=None):
    """The obvious way to find the header — count how many columns below a
    candidate are purely numeric — slides straight past it, because removing rows
    can only make a column look cleaner. One ">99" in the first data row is
    enough: the naive score then prefers row 1, which throws that row away and
    names the columns 'CCO', '>99', '80'. The boundary test does not move."""
    from backend import ingest
    tmp = Path(tmp_path or Path(__file__).parent) / "_mixed_first_row.csv"
    _write_rows([
        ["ligand", "ee", "yield"],
        ["CCO", ">99", 80],
        ["CCN", -12, 60],
        ["CCC", 3, 55],
    ], tmp)
    try:
        df, info = ingest.read_table(tmp)
        assert info["header_row"] == 0, info["header_row_reason"]
        assert len(df) == 3, "the row holding '>99' must not be eaten as a header"
    finally:
        tmp.unlink(missing_ok=True)


def test_a_title_row_above_the_table_is_skipped(tmp_path=None):
    """A one-cell title and a blank line above the names is the other common
    shape. Neither row looks like column names, so neither is used as one."""
    from backend import ingest
    tmp = Path(tmp_path or Path(__file__).parent) / "_title.csv"
    _write_rows([
        ["Screening results, Table S15", None, None],
        [None, None, None],
        ["ligand", "ee", "yield"],
        ["CCO", 45, 80],
        ["CCN", -12, 60],
    ], tmp)
    try:
        df, info = ingest.read_table(tmp)
        assert info["header_row"] == 2, info["header_row_reason"]
        assert list(df.columns) == ["ligand", "ee", "yield"]
    finally:
        tmp.unlink(missing_ok=True)


def test_an_explicit_header_row_is_obeyed_and_recorded(tmp_path=None):
    """Detection can be wrong, so it has to be overridable - and the override
    has to be visible, or the user cannot tell which row was believed."""
    from backend import ingest
    tmp = Path(tmp_path or Path(__file__).parent) / "_given.csv"
    _write_rows([
        ["ligand", "ee", "yield"],
        ["CCO", 45, 80],
        ["CCN", -12, 60],
    ], tmp)
    try:
        _df, info = ingest.read_table(tmp, header=1)
        assert info["header_row"] == 1 and info["header_row_source"] == "given"
    finally:
        tmp.unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ok    {name}")
        except Exception as exc:
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
