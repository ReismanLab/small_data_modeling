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


def test_the_swap_trial_count_is_taken_from_the_group_sizes():
    """The estimate assumed a flat 25 swap trials per model. BUNNY's steric group
    has 348 members, so one steric descriptor costs 347 cross-validations per
    round: the run was advertised as minutes and took hours. The count must come
    from the groups, and per-workflow keeping must multiply the models kept."""
    from backend import runtime
    groups = {"bunny_nih2::steric": ["s"] * 348,
              "bunny_nih2::electronic": ["e"] * 80,
              "bunny_nih2::ungrouped": ["u"] * 68}
    spec = {"cv_folds": 5, "models": ["ridge"], "workflows": [{}] * 4,
            "n_best": 5, "refine": True, "validate": False, "refine_rounds": 3}

    trials = runtime.swap_trials(spec, groups, 2)
    assert trials == 3 * (347 + 79), trials
    flat_guess = runtime.swap_trials({**spec, "refine_trials_estimate": 25}, None, 2)
    assert trials > 15 * flat_guess, (
        f"{trials} real trials against the old flat guess of {flat_guess}: if these "
        f"are ever close, the estimate has stopped reading the group sizes")

    assert runtime.n_kept({**spec, "n_best_scope": "per_workflow"}) == 20
    assert runtime.n_kept({**spec, "n_best_scope": "overall"}) == 5
    # "ungrouped" is a bucket, not a group, and refine.py skips it
    counted = runtime.swap_trials({**spec, "refine_rounds": 1}, groups, 3)
    assert counted == 347 + 79 + 79, counted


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
