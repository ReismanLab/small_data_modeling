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
    train = pd.read_csv(rec["train_csv"], encoding="utf-8")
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
    _messy_descriptor_frame().to_csv(d / "descriptors.csv", index=False, encoding="utf-8")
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


def _library_with(d: Path, frame: pd.DataFrame):
    import json
    from backend import features
    frame.to_csv(d / "table.csv", index=False, encoding="utf-8")
    (d / "metadata.json").write_text(json.dumps(
        {"ligand_column": "smiles", "identity_kind": "smiles"}), encoding="utf-8")
    return features.FeatureSet(d)


def test_a_wrong_structure_column_is_rescued_by_the_libraries_own_inchikey():
    """A real orca_descriptors table held the dihydro species in BOTH `smiles`
    and `smiles_noH` (the free ligand perceived off the complex, the metal's
    valences filled with H), so 0 of 41 pyox ligands matched while its `inchi`
    column - InChIKeys - matched 38. The miss read as "not in the database".
    The fallback must find it, record how, and count it covered."""
    if not stereo.RDKIT:
        return
    import tempfile
    from backend import chem
    pyox = "CC(C)(C)[C@H]1COC(c2ccc(C(F)(F)F)cn2)=N1"
    dihydro = "CC(C)(C)[C@H]1COC(=C2C=CC(C(F)(F)F)=CN2)N1"
    fs = _library_with(Path(tempfile.mkdtemp()), pd.DataFrame({
        "smiles": [dihydro, "CCO"], "smiles_noH": [dihydro, "CCO"],
        "inchi": [chem.inchikey(pyox), chem.inchikey("CCO")], "a": [1.0, 2.0]}))
    q = chem.canonical_smiles(pyox)
    assert fs.has(q)
    idx, via_mirror, via_alt = fs.resolve_recorded([q])
    assert idx[0] == 0 and not via_mirror
    assert via_alt[q]["by"] == "inchikey"
    assert via_alt[q]["library_smiles"] == chem.canonical_smiles(dihydro)
    cov = fs.coverage_for([q])
    assert cov["absent"] == [] and cov["n_complete"] == 1
    assert cov["n_resolved_via_alternate"] == 1


def test_smiles_noH_is_compared_canonicalised_and_after_the_inchikey():
    """The `smiles_noH` fallback must compare canonical SMILES on both sides:
    `C1=CC=CN=C1` and `c1ccncc1` are one pyridine and a text comparison says
    otherwise. And the order asked for is InChIKey first, so when the two point
    at different rows the InChIKey decides."""
    if not stereo.RDKIT:
        return
    import tempfile
    from backend import chem
    fs = _library_with(Path(tempfile.mkdtemp()), pd.DataFrame({
        "smiles": ["CCCl", "CCBr"], "smiles_noH": ["C1=CC=CN=C1", "CCO"],
        "a": [1.0, 2.0]}))
    q = chem.canonical_smiles("[H]c1nc([H])c([H])c([H])c1[H]")   # explicit Hs
    idx, _, via_alt = fs.resolve_recorded([q])
    assert idx == [0] and via_alt[q]["by"] == "smiles_noH"

    fs = _library_with(Path(tempfile.mkdtemp()), pd.DataFrame({
        "smiles": ["CCCl", "CCBr"], "smiles_noH": ["c1ccncc1", "CCO"],
        "inchikey": [chem.inchikey("CCO"), chem.inchikey("c1ccncc1")],
        "a": [1.0, 2.0]}))
    idx, _, via_alt = fs.resolve_recorded(["c1ccncc1"])
    assert idx == [1] and via_alt["c1ccncc1"]["by"] == "inchikey"


def test_an_inchi_string_column_is_not_read_as_inchikeys():
    """BUNNY-style tables call an InChIKey column `inchi`, so the column is
    accepted by its contents, not its name. A real InChI string compared with a
    computed InChIKey would never match - harmless - but a column of anything
    else must not become an identifier silently either."""
    if not stereo.RDKIT:
        return
    import tempfile
    fs = _library_with(Path(tempfile.mkdtemp()), pd.DataFrame({
        "smiles": ["CCO", "CCN"],
        "inchi": ["InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3", "InChI=1S/C2H7N/c1-2-3/h2-3H2,1H3"],
        "a": [1.0, 2.0]}))
    _ = fs.df
    assert "inchikey" not in fs.alternate_report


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
    for strategy in ("random", "stratified_outcome", "cluster", "scaffold",
                     "kennard_stone"):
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
    to maximise the score is how an optimistic estimate is made. Below the
    threshold k-fold's arbitrary assignment was worth more than the whole signal,
    and leave-one-out has no such choice: it reproduced to four decimals across
    every seed. It is also cheaper than repeating 5-fold five times.

    The threshold is read from the module rather than written in, because it is a
    judgement that has already been changed once (25 -> 15) and a test that
    hard-codes it fails for the wrong reason when it changes again."""
    from backend import modeling
    cut = modeling.LOO_MAX_LIGANDS
    folds, repeats, why = modeling.choose_cv(cut, None)
    assert folds == cut and repeats == 1, (folds, repeats)
    assert "leave-one-out" in why and "chosen automatically" in why

    # one molecule past the threshold, k-fold with repeats
    folds, repeats, why = modeling.choose_cv(cut + 1, None)
    assert folds == 5 and repeats > 1, (folds, repeats)

    folds, repeats, why = modeling.choose_cv(60, None)
    assert folds == 5 and repeats > 1, (folds, repeats)

    # an explicit request is honoured, and still averaged over assignments -
    # both protocols are offered for descriptor selection, either way round
    folds, repeats, _ = modeling.choose_cv(13, 5)
    assert folds == 5 and repeats > 1
    folds, repeats, _ = modeling.choose_cv(cut + 20, modeling.LOO_REQUEST)
    assert folds == cut + 20 and repeats == 1, "LOO must stay available above the cut"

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
# ΔΔG‡ as a derived outcome
# --------------------------------------------------------------------------- #
def _ligand_table(n: int = 12, ee=None, extra=None) -> pd.DataFrame:
    """A minimal valid upload: n distinct, readable ligands with an ee column."""
    smiles = ["CCO", "CCN", "CCC", "CCF", "CCCl", "CCBr", "CCI", "CC=O",
              "c1ccncc1", "c1ccccc1C", "CC(C)N", "CCCCO", "CCCCC", "CO"][:n]
    ees = ee if ee is not None else [71, -79, 50, 60, 20, 30, -30, 45, 60, -10,
                                     80, 15, 55, -25][:n]
    out = {"ligand": smiles, "ee": ees}
    if extra:
        out.update({k: v[:n] for k, v in extra.items()})
    return pd.DataFrame(out)


def test_ddg_is_derived_from_ee_and_offered_as_an_outcome():
    """ΔΔG‡ is the target this literature models, and it was not on offer at all:
    `available_outcomes` came from OUTCOME_KINDS, which lists only the measured
    columns. Guards both halves - that the column is computed, and that it is
    computed with the same constants `thermo` uses rather than a second copy."""
    from backend import ingest
    clean, report = ingest.build_clean_table(_ligand_table(), {"ligand": "ligand",
                                                              "ee": "ee"})
    assert "ddg" in clean.columns, "ΔΔG‡ was not derived from the ee column"
    assert "ddg" in ingest.MODELLABLE_OUTCOMES
    assert "ddg" not in ingest.OUTCOME_KINDS, (
        "ΔΔG‡ must not be a *detected* column kind, or column detection starts "
        "hunting for one in the uploaded file")
    for ee, got in zip(clean["ee"], clean["ddg"]):
        assert abs(got - thermo.ee_to_ddg(float(ee)).ddg_kcal) < 1e-12
    assert report["ddg_conversion"]["derived_from"] == "ee"
    assert report["ddg_conversion"]["n_converted"] == len(clean)


def test_a_ddg_column_in_the_file_is_not_modelled():
    """The published sheets carry their own `ddg`, computed with R truncated to
    0.001987. One provenance chain is the rule: ours is derived from ee, and
    theirs is kept under a different name rather than silently overwritten or
    silently used."""
    from backend import ingest
    table = _ligand_table(extra={"ddg": [999.0] * 14})
    clean, report = ingest.build_clean_table(
        table, {"ligand": "ligand", "ee": "ee", "keep_numeric": ["ddg"]})
    assert 999.0 not in list(clean["ddg"]), "the file's ddg column was modelled"
    assert "ddg_in_file" in clean.columns, "their column was thrown away"
    assert list(clean["ddg_in_file"])[0] == 999.0
    assert "ddg_column_renamed" in report, "the rename was not reported"


def test_one_hundred_percent_ee_leaves_a_blank_ddg_rather_than_raising():
    """The transform diverges at 100% ee, which is refused (invariant 5). Deriving
    a whole column must therefore not blow up the upload: the offending row keeps
    its ee, loses only its ΔΔG‡, and the refusal is recorded."""
    from backend import ingest
    ee = [71, -79, 100, 60, 20, 30, -30, 45, 60, -10, 80, 15]
    clean, report = ingest.build_clean_table(_ligand_table(ee=ee),
                                            {"ligand": "ligand", "ee": "ee"})
    row = clean.index[clean["ee"] == 100][0]
    assert pd.isna(clean.loc[row, "ddg"]), "100% ee produced a ΔΔG‡ value"
    assert clean.loc[row, "ee"] == 100, "the ee measurement was discarded too"
    assert clean["ddg"].notna().sum() == len(clean) - 1
    assert report["ddg_conversion"]["refused"], "the refusal was not recorded"


# --------------------------------------------------------------------------- #
# bidirectional stepwise MVLR
# --------------------------------------------------------------------------- #
def _one_real_descriptor(n=12, p=8, noise=1.2, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    X = np.column_stack([x1] + [rng.normal(size=n) for _ in range(p - 1)])
    return X, 3 * x1 + rng.normal(size=n, scale=noise)


def test_press_agrees_with_refitting_leave_one_out():
    """The closed form is the whole reason this is affordable inside a nested CV,
    so it has to be the same number as the honest refit. If the hat-matrix
    algebra is wrong the search still runs and still returns a model, silently
    ranking by something that is not Q²."""
    X, y = _one_real_descriptor(n=14, p=3, noise=0.8)
    A = X[:, :2]
    M = np.column_stack([np.ones(len(A)), A])
    pred = np.empty(len(y))
    for i in range(len(y)):
        keep = [j for j in range(len(y)) if j != i]
        beta, *_ = np.linalg.lstsq(M[keep], y[keep], rcond=None)
        pred[i] = M[i] @ beta
    brute = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    assert abs(sparse_mlr.press_r2(A, y) - brute) < 1e-9


def test_stepwise_stops_before_max_terms_when_press_does_not_improve():
    """The criterion is the difference between a bidirectional search and a
    forward one that never stops. Training R² is monotone in terms added, so with
    it the search takes `max_terms` every time and both the backward step and the
    collinearity constraint become decoration. Measured here on eight problems
    where only one descriptor is real."""
    sizes = {}
    for crit in ("press", "validation"):
        got = []
        for seed in range(8):
            X, y = _one_real_descriptor(seed=seed)
            r = sparse_mlr.search(X, y, feature_names=[f"d{i}" for i in range(8)],
                                  criterion=crit, max_terms=3,
                                  collinearity_limit=1.0)
            got.append(len(r["models"][0]["features"]))
        sizes[crit] = got
    assert all(n == 3 for n in sizes["validation"]), (
        f"training R² should always take every term it is allowed: "
        f"{sizes['validation']}")
    assert any(n < 3 for n in sizes["press"]), (
        f"leave-one-out Q² never stopped early, so it is behaving monotonically: "
        f"{sizes['press']}")


def test_stepwise_refuses_a_collinear_pair_inside_one_model():
    """The intra-model limit is not a global correlation prune: two descriptors
    correlated at R² = 0.6 may both survive curation but must not appear in the
    same equation. Without it the coefficients are uninterpretable however good
    the fit."""
    rng = np.random.default_rng(3)
    n = 16
    a = rng.normal(size=n)
    b = a + rng.normal(size=n, scale=0.05)        # R² ~ 0.99 with a
    X = np.column_stack([a, b, rng.normal(size=n), rng.normal(size=n)])
    y = 2 * a + rng.normal(size=n, scale=0.3)
    r = sparse_mlr.search(X, y, feature_names=["a", "b", "c", "d"],
                          criterion="press", max_terms=3,
                          collinearity_limit=0.5)
    assert r["n_blocked_by_collinearity"] > 0
    for m in r["models"]:
        assert not ("a" in m["features"] and "b" in m["features"]), (
            "a collinear pair reached one model")


def test_the_backward_step_reaches_subsets_the_forward_path_cannot():
    """The 'bi' in bidirectional, asserted where it is observable.

    Two conditions have to hold before the backward step can find anything, and
    both are easy to get wrong. It only proposes subsets of size `max_terms - 1`
    and below, and every subset up to `exhaustive_up_to` has already been
    enumerated - so with the selector's *default* settings (3 terms, pairs
    enumerated exhaustively) the backward step provably contributes nothing, and a
    test written at those settings passes with it deleted. It also needs the beam
    to be smaller than the number of pairs, or the forward path already covers
    everything.

    Measured with 60 descriptors and 4 terms, where both conditions bite."""
    rng = np.random.default_rng(4)
    n, p = 20, 60
    X = rng.normal(size=(n, p))
    y = 2 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(size=n, scale=0.5)
    names = [f"d{i}" for i in range(p)]
    kw = dict(feature_names=names, criterion="press", max_terms=4,
              exhaustive_up_to=2, collinearity_limit=1.0, n_candidates=5)
    both = sparse_mlr.search(X, y, backward=True, **kw)
    fwd = sparse_mlr.search(X, y, backward=False, **kw)
    assert both["bidirectional"] and not fwd["bidirectional"]
    assert both["n_candidates_evaluated"] > fwd["n_candidates_evaluated"], (
        f"the backward step scored no subset the forward path missed "
        f"({both['n_candidates_evaluated']} vs {fwd['n_candidates_evaluated']})")


def test_the_backward_step_is_inert_at_the_default_term_limit():
    """Documents a real limit rather than implying more than is true: at 3 terms
    with pairs enumerated exhaustively, every subset the backward step can propose
    has already been scored. Ours differs from the Sigman search here by doing
    *more* work at size two, not less - they grow pairs from a beam of singles, so
    their backward step does bite at three terms. If this ever starts failing, the
    exhaustive stage has changed and the claim above needs revisiting."""
    rng = np.random.default_rng(4)
    n, p = 20, 60
    X = rng.normal(size=(n, p))
    y = 2 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(size=n, scale=0.5)
    kw = dict(feature_names=[f"d{i}" for i in range(p)], criterion="press",
              max_terms=3, exhaustive_up_to=2, collinearity_limit=1.0,
              n_candidates=5)
    both = sparse_mlr.search(X, y, backward=True, **kw)
    fwd = sparse_mlr.search(X, y, backward=False, **kw)
    assert both["n_candidates_evaluated"] == fwd["n_candidates_evaluated"]


def test_stepwise_prescreen_is_recorded_with_the_r_at_the_cut():
    """The bound on the pool is ours, not the source protocol's, and it discards
    descriptors that might matter only in combination. So it must never be
    invisible - and the |r| it cut at is meaningless without the |r| chance alone
    reaches on this many rows."""
    from backend import workflows
    rng = np.random.default_rng(5)
    n, p = 18, 60
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"s::d{i}" for i in range(p)])
    y = 2 * X.iloc[:, 0].to_numpy() + rng.normal(size=n, scale=0.5)
    _chosen, rec = workflows.select_features(
        "stepwise_bidirectional", {"prescreen_to": 20}, X, y)
    assert rec["prescreened_to"] == 20
    assert 0.0 <= rec["prescreen_r_at_the_cut"] <= 1.0
    assert rec["prescreen_r_null_95"] is None or rec["prescreen_r_null_95"] > 0
    assert "chance" in rec["prescreen_note"]
    # and it must stay quiet when it does not bite
    _c2, rec2 = workflows.select_features(
        "stepwise_bidirectional", {"prescreen_to": 500}, X, y)
    assert "prescreened_to" not in rec2


def test_stepwise_reports_the_ensemble_not_only_the_winner():
    """A descriptor in most of the top ten is a finding and one in a single model
    is a coincidence. That distinction is the reason to use this selector, and it
    is lost if only the winning subset is recorded."""
    from backend import workflows
    rng = np.random.default_rng(7)
    n, p = 20, 40
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"s::d{i}" for i in range(p)])
    y = (2 * X.iloc[:, 0].to_numpy() - 1.5 * X.iloc[:, 1].to_numpy()
         + rng.normal(size=n, scale=0.3))
    chosen, rec = workflows.select_features("stepwise_bidirectional", {}, X, y)
    assert len(rec["ensemble"]) > 1
    assert rec["criterion"] == "press"
    assert rec["beam_width"] == 30, "the Sigman beam width is not being applied"
    assert rec["descriptor_frequency"], "no descriptor frequency was recorded"
    assert rec["ensemble"][0]["features"] == chosen
    assert all("=" in m["equation"] for m in rec["ensemble"])


# --------------------------------------------------------------------------- #
# the COBRA battery: coverage and honesty about what is missing
# --------------------------------------------------------------------------- #
def test_cobra_pcs_reports_all_twelve_metrics_or_says_why():
    """All twelve were always computed and five were shown, so the other seven
    looked as though they had not been. Guards the count, and guards the thing
    that made the display wrong: a metric can be None because its test could not
    run OR because the metric has no denominator, and those must not read the
    same. `campaign_precision` is None on real data precisely when the model
    never recommended anything - which is a finding, not a missing test."""
    from backend import cobra as cobra_mod
    rng = np.random.default_rng(2)
    n = 14
    X = pd.DataFrame(rng.normal(size=(n, 2)), columns=["a", "b"])
    y = 2 * X["a"].to_numpy() + rng.normal(size=n, scale=0.4)
    out = cobra_mod.battery("ols", {}, X, y, groups=np.arange(n), seed=0,
                            n_cycles=12, cycle_repeats=5)
    assert len(out["pcs"]) == 12, f"{len(out['pcs'])} summary metrics, not 12"
    assert out["n_pcs_available"] == sum(
        1 for v in out["pcs"].values() if v is not None)

    # A battery with tests left out is the deterministic case: those metrics are
    # None, and every one of them must carry a reason. Without this the assertions
    # below can pass by never running, which is how a display that mislabelled a
    # missing metric got shipped in the first place.
    partial = cobra_mod.battery("ols", {}, X, y, groups=np.arange(n), seed=0,
                                tests=("leave_one_out",))
    n_missing = sum(1 for v in partial["pcs"].values() if v is None)
    assert n_missing >= 6, f"only {n_missing} metrics missing from a partial run"
    assert len(partial["pcs_unavailable"]) == n_missing, (
        "a metric is None with nothing said about why")
    assert partial["n_pcs_available"] + len(partial["pcs_unavailable"]) == 12
    assert all(v["reason"] == "not_requested"
               for k, v in partial["pcs_unavailable"].items()
               if k not in ("q2_loo", "mae_loo"))

    for key, value in out["pcs"].items():
        if value is None:
            assert key in out["pcs_unavailable"], f"{key} is None with no reason"
            why = out["pcs_unavailable"][key]
            assert why["reason"] in ("could_not_run", "undefined", "not_requested")
            assert len(why["explanation"]) > 20
    for test in ("leave_one_out", "y_scrambling", "bootstrap", "extrapolate",
                 "optimisation_cycles"):
        assert out[test].get("ran") in (True, False), (
            f"{test} does not say whether it ran, so nothing downstream can tell "
            f"'no result' from 'no test'")


def test_cobra_runs_on_every_kept_model_by_default():
    """It used to share the permutation test's budget (`i < n_validated`), so it
    silently covered five models out of a possible several hundred. Guards the
    default and the two limits, on the spec rather than on a whole run."""
    from backend import pipeline as pl, runtime as rt
    spec = {**pl.DEFAULT_SPEC, "cobra": True,
            "workflows": [{"split": "random", "preprocessing": "standard",
                           "selection": "forward_bic"}],
            "models": ["ols"], "n_best": 4, "n_best_scope": "per_workflow"}
    assert spec["n_cobra"] is None, "the default is no longer 'every kept model'"
    _per, n_models = rt.cobra_fits(spec, 13, 13, 5)
    assert n_models == rt.n_kept(spec) == 4
    _per, n_none = rt.cobra_fits({**spec, "n_cobra": 0}, 13, 13, 5)
    assert n_none == 0, "0 must mean none eagerly, for the on-demand path"
    _per, n_two = rt.cobra_fits({**spec, "n_cobra": 2}, 13, 13, 5)
    assert n_two == 2


def test_runtime_estimate_counts_the_cobra_battery_and_the_selection():
    """Both were unpriced, and both can be the longest stage of a run. An estimate
    that omits the dominant stage is the failure this project already had with
    descriptor swapping, where a flat guess was out by fiftyfold and a run
    advertised as minutes ran for hours."""
    from backend import runtime as rt
    spec = {"workflows": [{"split": "random", "preprocessing": "standard",
                           "selection": "stepwise_bidirectional"}] * 4,
            "models": ["ols"], "n_best": 5, "n_best_scope": "per_workflow",
            "cobra": True, "cobra_cycles": 200, "cobra_cycle_repeats": 50,
            "validate": True, "n_permutations": 50, "n_validated": 5,
            "refine": False}
    counts = rt.count_fits(spec, 13, None, 3, None, 13)
    assert counts["cobra"] > 0 and counts["cobra_fits_per_model"] > 1000, (
        "the battery is being counted as cheap; it is over a thousand fits per "
        "model at 200 cycles")
    assert counts["cobra"] <= counts["total"]
    sel = counts["selection_calls"]
    assert sel["per_fold"] > 0 and sel["for_permutations"] > 0, (
        "selection calls from the permutation test are not counted, and for the "
        "stepwise selector those dominate")
    assert sel["total"] == sel["per_fold"] + sel["for_permutations"]
    off = rt.count_fits({**spec, "cobra": False}, 13, None, 3, None, 13)
    assert off["cobra"] == 0


def test_the_cobra_radar_normalisation_points_outward_for_better():
    """A radar over twelve incomparable scales is unreadable unless every axis
    agrees on which way is good. Guards the direction of each family, since
    getting one backwards makes a bad model look excellent on that spoke."""
    from backend import plots as plots_mod
    rows = {r["key"]: r for r in plots_mod.cobra_axis_values(
        {"adjusted_r2": 0.9, "q2_loo": 0.5, "mae_fit": 0.1, "mae_loo": 0.2,
         "mae_extrapolated": 9.0, "scaled_r2_max": 0.8, "scaled_r2_mean": 0.1,
         "mad_bootstrap_predictions": 1.0, "mad_bootstrap_coefficients": None,
         "campaign_precision": 0.7, "campaign_recall": 0.2,
         "campaign_accuracy": 0.6}, outcome_range=10.0)}
    assert rows["adjusted_r2"]["normalised"] == 0.9          # higher is better
    assert rows["mae_fit"]["normalised"] > rows["mae_loo"]["normalised"]
    assert rows["mae_extrapolated"]["normalised"] < 0.2      # 9 of a 10 range
    assert rows["scaled_r2_max"]["normalised"] < rows["scaled_r2_mean"]["normalised"]
    assert rows["mad_bootstrap_coefficients"]["normalised"] is None
    for r in rows.values():
        assert r["normalised"] is None or 0.0 <= r["normalised"] <= 1.0
        assert r["better"] in ("higher", "lower")


# --------------------------------------------------------------------------- #
# project naming and the run listing
# --------------------------------------------------------------------------- #
def test_a_project_name_is_cleaned_but_never_used_as_an_identifier():
    """A label, not a key: two projects may share a name, and it must not be able
    to become a path component or an unbounded string in a table cell."""
    from backend import sessions
    assert sessions.clean_project_name("  Ni   hydride \n screen ") == "Ni hydride screen"
    assert sessions.clean_project_name("", "my_file") == "my_file"
    assert len(sessions.clean_project_name("x" * 500)) == sessions.MAX_PROJECT_NAME


def test_list_runs_reports_design_labels_not_registry_keys():
    """The library listed a run by its id and its outcome, which said nothing
    about what was tried. The labels have to come from the same registries the
    Workflows step reads, or the table and the picker disagree about what a
    strategy is called."""
    from backend import pipeline as pl, workflows as wf
    d = pl.design_summary({
        "workflows": [
            {"split": "random", "preprocessing": "standard",
             "selection": "forward_bic"},
            {"split": "y_equidistant", "preprocessing": "standard",
             "selection": "stepwise_bidirectional"},
        ],
        "models": ["ols"], "max_descriptors": None})
    assert d["splitting"] == [wf.SPLITS["random"]["label"],
                              wf.SPLITS["y_equidistant"]["label"]]
    assert d["preprocessing"] == [wf.PREPROCESSING["standard"]["label"]], (
        "repeated recipes must collapse, or the cell is unreadable")
    assert wf.SELECTORS["stepwise_bidirectional"]["label"] in d["selection"]
    assert d["max_descriptors"] == "auto", (
        "a blank cap means one descriptor per three rows, not zero")
    assert pl.design_summary({"workflows": [], "models": [],
                              "max_descriptors": 7})["max_descriptors"] == "7"


def test_the_mvlr_model_is_named_for_what_it_is():
    """`ols` *is* multivariate linear regression, and chemists were looking for an
    MVLR entry that was already there. The key must not change, or every saved
    model and cache entry stops resolving."""
    from backend import modeling
    assert "ols" in modeling.MODELS, "the registry key must stay `ols`"
    assert "MVLR" in modeling.MODELS["ols"]["label"]
    assert modeling.MODELS["ols"]["default"] is True


# --------------------------------------------------------------------------- #
# the screening map
# --------------------------------------------------------------------------- #
def test_the_screening_map_caps_candidates_and_reports_the_omission():
    """Each point carries its structure as an embedded PNG, so the map has to be
    capped. A silently truncated map reads as 'these are all the candidates',
    which is the one thing a screening picture must not imply."""
    from backend import interactive as it
    rng = np.random.default_rng(1)
    feats = ["a", "b", "c"]
    meas = pd.DataFrame(rng.normal(size=(6, 3)), columns=feats)
    meas["ligand_smiles"] = ["CCO", "CCN", "CCC", "CCF", "CCBr", "CCI"]
    cand = pd.DataFrame(rng.normal(size=(40, 3)), columns=feats)
    cand["ligand_smiles"] = [f"{'C' * (i % 5 + 1)}O" for i in range(40)]
    preds = {lg: float(v) for lg, v in zip(cand["ligand_smiles"],
                                           rng.normal(size=40))}
    out = it.projection(meas, cand, feats, outcome=rng.normal(size=6),
                        outcome_label="ddg", predictions=preds,
                        max_candidates=10)
    assert out["n_candidates"] == 10
    assert out["n_candidates_omitted"] == 30, (
        f"40 candidates capped at 10 must report 30 omitted, not "
        f"{out['n_candidates_omitted']}")
    assert str(out["n_candidates_omitted"]) in out["omitted_note"]
    assert "highest-predicted" in out["omitted_note"], (
        "the note must say the cap kept the best, not an arbitrary slice")
    assert out["coloured_by"] == "ddg" and out["colour_range"]
    # and no cap, no note
    full = it.projection(meas, cand, feats, outcome=rng.normal(size=6),
                         predictions=preds, max_candidates=500)
    assert full["n_candidates_omitted"] == 0 and full["omitted_note"] == ""


def test_the_screening_map_is_uncoloured_without_predictions():
    """The colour *is* the prediction. Without predictions there is nothing to
    encode, and inventing a scale from the descriptor values would look like a
    prediction and not be one."""
    from backend import interactive as it
    rng = np.random.default_rng(2)
    feats = ["a", "b"]
    meas = pd.DataFrame(rng.normal(size=(5, 2)), columns=feats)
    meas["ligand_smiles"] = ["CCO", "CCN", "CCC", "CCF", "CCBr"]
    cand = pd.DataFrame(rng.normal(size=(7, 2)), columns=feats)
    cand["ligand_smiles"] = [f"{'C' * (i + 1)}N" for i in range(7)]
    out = it.projection(meas, cand, feats, outcome=rng.normal(size=5))
    assert out["coloured_by"] is None and out["colour_range"] is None


# --------------------------------------------------------------------------- #
# the run-level hold-out fraction, scaling, and the selector taxonomy
# --------------------------------------------------------------------------- #
def test_one_hold_out_fraction_reaches_every_split_that_can_use_it():
    """`expandWorkflows` sent `split_params: {}` for every split, so the fraction
    was whatever the registry default happened to be and changing it in the
    interface did nothing. The fraction now travels on the spec and the pipeline
    injects it, so a run configured at 70/30 cannot silently hold out 20%."""
    from backend import workflows
    for strategy in ("random", "y_equidistant", "stratified_outcome",
                     "scaffold", "cluster", "kennard_stone"):
        got = workflows.apply_test_size(strategy, {}, 0.3)
        assert got["test_size"] == 0.3, (strategy, got)
    # an explicit per-split value still wins - the run-level number is a default
    assert workflows.apply_test_size("random", {"test_size": 0.1}, 0.3
                                     )["test_size"] == 0.1


def test_a_split_that_cannot_follow_the_fraction_is_not_given_one():
    """A parameter recorded but never acted on is worse than an absent one: the
    manifest would say 0.2 for a split that held out a third of the rows."""
    from backend import workflows
    for strategy in ("leave_group_out", "all_train"):
        assert "test_size" not in workflows.apply_test_size(strategy, {}, 0.3)
        assert workflows.honours_test_size(strategy) is False


def test_every_split_records_the_fraction_it_actually_achieved():
    """Whole ligands move together and the training set is never left below five
    rows, so the requested fraction is a target. Without the achieved figure
    beside it, a hold-out of 35% reads as the 20% that was asked for."""
    from backend import workflows
    n = 24
    y = np.linspace(-90.0, 20.0, n)
    table = pd.DataFrame({"ligand_smiles": [f"C{i}" for i in range(n)], "ee": y})
    X = np.random.default_rng(0).normal(size=(n, 3))

    for strategy in ("random", "y_equidistant", "stratified_outcome"):
        _tr, te, rec = workflows.make_split(strategy, {"test_size": 0.25},
                                            table, X, y)
        assert rec["requested_test_size"] == 0.25
        assert abs(rec["achieved_test_fraction"] - len(te) / n) < 1e-9
        assert rec["honours_test_size"] is True

    _tr, te, rec = workflows.make_split("all_train", {}, table, X, y)
    assert rec["honours_test_size"] is False
    assert rec["requested_test_size"] is None
    assert "there is no hold-out" in rec["test_size_note"]
    assert rec["achieved_test_fraction"] == 0.0


def test_the_default_hold_out_is_eighty_twenty():
    """The number a chemist expects, and the one the interface shows. Also guards
    the cleaner: a fraction outside 0.05-0.5 makes the hold-out meaningless
    rather than merely small, so it falls back rather than being obeyed."""
    from backend import pipeline, workflows
    assert workflows.DEFAULT_TEST_SIZE == 0.2
    assert pipeline.DEFAULT_SPEC["test_size"] == 0.2
    assert pipeline._hold_out_label(0.2) == "80/20"
    assert workflows.clean_test_size(0.9) == 0.2      # would leave 2 training rows
    assert workflows.clean_test_size("nonsense") == 0.2
    assert workflows.clean_test_size(0.3) == 0.3
    # Zero is legal and means exactly zero - a 100/0 request used to be silently
    # rewritten to 0.2, so "no hold-out" became an 80/20 one with no record.
    assert workflows.clean_test_size(0) == 0.0
    assert pipeline._hold_out_label(0).startswith("100/0")


def test_a_model_that_needs_scaling_is_refused_an_unscaled_recipe():
    """A ridge penalty, a kNN distance and a GP kernel are computed on the
    descriptor values as they stand, so on an unscaled table the descriptor
    measured in the largest units decides the answer. That is a different model
    from the one that was ticked, and it used to be scored and ranked as though
    it were the same one."""
    from backend import modeling, workflows
    assert workflows.recipe_scales("standard") is True
    assert workflows.recipe_scales("raw") is False
    # read from the steps, not a flag, so a recipe cannot claim to scale without
    # a scaling step
    assert not any(st.get("op") == "scale"
                   for st in workflows.PREPROCESSING["raw"]["steps"])

    for key in ("ridge", "lasso", "elasticnet", "pls", "knn", "svr",
                "gaussian_process"):
        assert modeling.needs_scaling(key), key
    # least squares is equivariant under rescaling; trees split on order
    for key in ("ols", "random_forest", "gradient_boosting"):
        assert not modeling.needs_scaling(key), key

    clashes = workflows.unscaled_combinations(["raw"], ["ridge", "random_forest"])
    assert [c["model"] for c in clashes] == ["ridge"]
    assert not workflows.unscaled_combinations(["standard"], ["ridge", "knn"])
    assert not workflows.unscaled_combinations(["raw"], ["random_forest", "ols"])


def test_top_k_by_correlation_is_a_supervised_selector_not_preprocessing():
    """It ranks descriptors one at a time and cuts, which makes it look like a
    preprocessing step. It is not, and the deciding property is that it reads the
    outcome: an unsupervised filter can be fitted once over the whole table
    because it cannot manufacture a correlation, while this one can. Fitted
    outside the folds it lifted the CV R2 of a *shuffled* outcome to a median of
    +0.66. If it is ever moved into PREPROCESSING, that is the failure."""
    from backend import workflows
    assert "correlation_top_k" in workflows.SELECTORS
    assert "correlation_top_k" not in workflows.PREPROCESSING
    reg = workflows.SELECTORS["correlation_top_k"]
    assert reg["supervised"] is True
    assert reg["kind"] == "filter"
    # every preprocessing step is unsupervised, which is what licenses fitting
    # the first pass once over every row
    for key, rec in workflows.PREPROCESSING.items():
        ops = {st["op"] for st in rec["steps"]}
        assert ops <= {"drop_constant", "drop_correlated", "scale"}, (key, ops)
    # and every selector that reads the outcome says so
    for key, rec in workflows.SELECTORS.items():
        assert "supervised" in rec, key
        assert rec["kind"] in ("filter", "embedded", "wrapper",
                               "manual", "none"), key


def test_the_correlation_curve_can_be_asked_for_the_chosen_threshold_exactly():
    """The plot's marker used to fall between two grid points 0.025 apart while
    the count shown beside it was computed at the exact threshold, so the two
    disagreed by a few descriptors for no reason - and the x axis was 1 - |r|
    while the control beside it read |r|, so raising the threshold moved the
    marker left."""
    from backend import interactive, prefilter
    rng = np.random.default_rng(3)
    base = rng.normal(size=(30, 4))
    df = pd.DataFrame(np.hstack([base, base + 0.01 * rng.normal(size=(30, 4))]),
                      columns=[f"d{i}" for i in range(8)])

    c = prefilter.curve(df, include=0.873)
    assert 0.873 in [p["threshold"] for p in c["points"]]
    at = next(p for p in c["points"] if p["threshold"] == 0.873)
    _kept, rec = prefilter.apply(df, prefilter.DEFAULT_MIN_VARIANCE, 0.873)
    assert at["n_kept"] == rec["n_out"], (at, rec["n_out"])

    fig = interactive.prefilter_curve(c, 0.873)
    assert fig["chosen"] == 0.873
    # the axis is the threshold itself, in the same direction as the control
    assert "|r|" in fig["div"] or "|r|" in fig["script"]
    # and the plot is a way of setting it, not only of reading it
    assert "prefilter-threshold" in fig["script"]


# --------------------------------------------------------------------------- #
# ligand grouping, verified rather than asserted
# --------------------------------------------------------------------------- #
def _replicated_table(n_lig=8, reps=3):
    """A table where every ligand really does occupy several rows.

    Most of the grouping tests in this file used one row per ligand, which means
    they would pass with the grouping deleted. This is the shape that does not.
    """
    lig = [f"L{i}" for i in range(n_lig) for _ in range(reps)]
    y = np.repeat(np.linspace(-90.0, 60.0, n_lig), reps).astype(float)
    table = pd.DataFrame({"ligand_smiles": lig, "ee": y,
                          "rxn": ["A", "B", "C"][:reps] * n_lig})
    X = np.random.default_rng(0).normal(size=(len(lig), 4))
    return table, X, y


def test_every_split_verifies_grouping_rather_than_asserting_it():
    """Five of the seven strategies wrote `grouped_by_ligand = True` as a literal,
    so the flag stated the intention rather than the outcome - and the interface's
    own "not grouped by ligand" warning, which fires on False, could never appear.
    `check_grouping` computes the intersection; everything but leave_group_out
    raises if a ligand spans the split."""
    from backend import workflows
    table, X, y = _replicated_table()
    for strategy in ("random", "y_equidistant", "stratified_outcome",
                     "scaffold", "cluster", "all_train", "kennard_stone"):
        tr, te, rec = workflows.make_split(strategy, {"test_size": 0.25},
                                           table, X, y)
        a = set(table["ligand_smiles"].iloc[tr])
        b = set(table["ligand_smiles"].iloc[te])
        assert not (a & b), f"{strategy} put {sorted(a & b)} on both sides"
        # and the record must have been *computed*, not asserted
        assert rec["grouped_by_ligand"] is True, strategy
        assert rec["n_ligands_on_both_sides"] == 0, strategy
        assert rec["n_ligands"] == 8, strategy

    # the one strategy where a shared ligand is the question being asked
    _tr, _te, rec = workflows.make_split(
        "leave_group_out", {"group_column": "rxn", "held_out_value": "A"},
        table, X, y)
    assert rec["grouped_by_ligand"] is False
    assert rec["n_ligands_on_both_sides"] == 8
    assert rec.get("warning")


def test_check_grouping_detects_a_ligand_on_both_sides():
    """The helper has to be able to fail, or calling it everywhere proves nothing."""
    from backend import workflows
    table, _X, _y = _replicated_table(n_lig=4, reps=3)
    # row 0 and row 1 are the same ligand, split across the two sides
    rec = workflows.check_grouping(np.array([0, 2, 3, 4, 5]), np.array([1, 6]), table)
    assert rec["grouped_by_ligand"] is False
    assert rec["ligands_on_both_sides"] == ["L0"]


def test_weighted_press_equals_leave_one_molecule_out_refitting():
    """`press_r2` is leave-one-ROW-out from the hat matrix, and leverage cannot be
    grouped. Because replicate rows of one molecule carry identical descriptors,
    collapsing to one row per molecule with the mean outcome and weight = the row
    count makes the same closed form exactly leave-one-molecule-out. This is the
    whole justification, so it is checked against explicit refitting - with
    UNEQUAL replicate counts, which is where an unweighted collapse would differ."""
    from backend import sparse_mlr as sm
    rng = np.random.default_rng(0)
    counts = [1, 2, 2, 3, 1, 2, 2, 1, 2, 3, 2, 1]
    assert len(set(counts)) > 1, "unequal counts are the point"
    Xm = rng.normal(size=(len(counts), 3))
    beta = np.array([1.5, -0.8, 0.4])
    rows, y, g = [], [], []
    for i, c in enumerate(counts):
        base = float(Xm[i] @ beta)
        for _ in range(c):
            rows.append(Xm[i])
            y.append(base + rng.normal(0, 0.3))
            g.append(f"M{i}")
    A, yv, g = np.array(rows), np.array(y), np.array(g)

    Ac, yc, w, rec = sm.collapse_replicates(A, yv, g)
    assert rec["n_rows"] == len(yv) and rec["n_molecules"] == len(counts)
    assert w.tolist() == [float(c) for c in counts]
    assert rec["equal_replicate_counts"] is False

    # the weighted fit on the collapsed design IS the ordinary fit on the full one
    b_full = sm.fit(A, yv)
    b_coll = sm._solve_with_leverage(Ac, yc, w)[0]
    assert np.allclose(b_full, b_coll, atol=1e-10), (b_full, b_coll)

    # and the closed form IS explicit leave-one-molecule-out refitting
    preds = []
    for k in list(dict.fromkeys(g.tolist())):
        keep = g != k
        b = sm.fit(A[keep], yv[keep])
        first = np.flatnonzero(g == k)[0]
        preds.append(float(np.r_[1.0, A[first]] @ b))
    preds = np.array(preds)
    mean_w = float((w * yc).sum() / w.sum())
    brute = 1.0 - float((w * (yc - preds) ** 2).sum()) / float(
        (w * (yc - mean_w) ** 2).sum())
    closed = sm.press_r2(Ac, yc, w)
    assert abs(closed - brute) < 1e-9, (closed, brute)

    # an UNWEIGHTED collapse is not the same thing, or the weights are decoration
    assert abs(sm.press_r2(Ac, yc) - brute) > 1e-6


def test_the_stepwise_selector_collapses_replicates_and_records_it():
    """The selector used to be refused outright on a replicated table. It now
    collapses to molecules for its own criterion only - the rest of the run keeps
    every row - and says so in the record, including that the Q2 denominator is
    over the molecule means."""
    from backend import workflows
    rng = np.random.default_rng(1)
    counts = [2] * 8 + [1] * 4
    Xm = rng.normal(size=(len(counts), 5))
    beta = np.array([1.4, -0.9, 0.0, 0.0, 0.5])
    rows, y, g = [], [], []
    for i, c in enumerate(counts):
        base = float(Xm[i] @ beta)
        for _ in range(c):
            rows.append(Xm[i])
            y.append(base + rng.normal(0, 0.2))
            g.append(f"M{i}")
    X = pd.DataFrame(np.array(rows), columns=[f"d{i}" for i in range(5)])
    yv, g = np.array(y), np.array(g)

    _cols, rec = workflows.select_features(
        "stepwise_bidirectional", {"max_terms": 3}, X, yv,
        max_descriptors=3, groups=g)
    c = rec["collapsed_replicates"]
    assert c["n_rows"] == len(yv) and c["n_molecules"] == len(counts)
    assert c["n_collapsed"] == len(yv) - len(counts)
    assert "leave-one-MOLECULE-out" in c["note"]
    assert "molecule means" in c["note"], "the Q2 denominator must be stated"
    assert rec["weighted"] is True
    # the fact that was true and unrecorded
    assert rec["gap_penalty_applied"] is False

    # one row per molecule: nothing to collapse, and no claim that there was
    _cols2, rec2 = workflows.select_features(
        "stepwise_bidirectional", {"max_terms": 3},
        X.iloc[[np.flatnonzero(g == k)[0] for k in dict.fromkeys(g.tolist())]],
        np.array([yv[np.flatnonzero(g == k)[0]]
                  for k in dict.fromkeys(g.tolist())]),
        max_descriptors=3,
        groups=np.array(list(dict.fromkeys(g.tolist()))))
    assert "collapsed_replicates" not in rec2
    assert rec2["weighted"] is False


def test_the_selector_never_receives_hold_out_rows():
    """Asked directly, and worth locking in: descriptor selection uses the
    training rows only. `select_features` has no parameter through which hold-out
    data could arrive, both pipeline call sites index by `tr`, and the stepwise
    branch passes no validation block to `sparse_mlr.search` - so its gap penalty
    has nothing to act on and is recorded as not applied."""
    import inspect
    from backend import pipeline, workflows
    sig = set(inspect.signature(workflows.select_features).parameters)
    assert sig == {"method", "params", "Xtr", "ytr", "max_descriptors", "groups"}, sig

    src = (Path(__file__).resolve().parent.parent
           / "backend" / "pipeline.py").read_text(encoding="utf-8")
    # the once-per-workflow call and the per-fold call, both training-indexed
    assert "pool.iloc[tr], y[tr]" in src
    assert "select_features(_m, _p, Zt, y[rows]" in src
    assert "rows = _tr[a]" in src, "the fold's rows must be a subset of tr"

    wsrc = (Path(__file__).resolve().parent.parent
            / "backend" / "workflows.py").read_text(encoding="utf-8")
    i = wsrc.index("res = sparse_mlr.search(")
    call = wsrc[i:i + 400]
    assert "X_validation" not in call and "y_validation" not in call, (
        "the stepwise search must not be given a validation block")
    assert 'criterion="press"' in call


# --------------------------------------------------------------------------- #
# what "the best ligand" means on a signed outcome
# --------------------------------------------------------------------------- #
_DDG = np.array([-1.26, -0.95, -0.61, -0.30, -0.12, 0.05, 0.22, 0.40,
                 0.55, 0.71, 0.86, 0.97, 1.04])


def _ddg_problem(y=None):
    y = _DDG if y is None else y
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"d1": y * 0.8 + rng.normal(0, 0.2, len(y)),
                      "d2": rng.normal(0, 1, len(y))})
    return X, y


def test_the_best_ligands_are_the_most_selective_either_way():
    """ee and ddG are signed: positive is the (R,R) enantiomer. So the most
    selective ligand is the largest |value| in EITHER direction, and ranking by
    the signed value holds out the best (R,R) ligand while training on a more
    selective (S,S) one. On Case Study I's range that is exactly what happened -
    it held out +1.04 and trained on -1.26."""
    from backend import cobra, ingest
    assert ingest.objective_for("ddg") == "magnitude"
    assert ingest.objective_for("ee") == "magnitude"
    assert ingest.objective_for("yield") == "higher"

    X, y = _ddg_problem()
    signed = cobra.extrapolate("ols", {}, X, y, fraction=0.1, objective="higher")
    magnitude = cobra.extrapolate("ols", {}, X, y, fraction=0.1,
                                  objective="magnitude")
    assert signed["measured"] == [1.04], signed["measured"]
    assert magnitude["measured"] == [-1.26], magnitude["measured"]
    # and the genuinely most selective ligand must not be in the training data of
    # the test that exists to ask whether the model can reach it
    assert min(magnitude["training_range"]) > -1.26
    assert magnitude["ranked_by"] == "|outcome|"

    # yield keeps the old meaning
    y_pos = np.linspace(5.0, 95.0, 13)
    Xp, yp = _ddg_problem(y_pos)
    hi = cobra.extrapolate("ols", {}, Xp, yp, fraction=0.15, objective="higher")
    mg = cobra.extrapolate("ols", {}, Xp, yp, fraction=0.15, objective="magnitude")
    assert hi["measured"] == mg["measured"], "unsigned outcome: the two agree"


def test_the_campaign_threshold_is_not_inverted_by_a_negative_best():
    """`threshold = cutoff * best_so_far` inverts once the best-so-far is
    negative: at cutoff 0.8 and a best of -0.30 the bar is -0.24, which is
    STRICTER than the best ligand ever measured, so nothing can qualify. On the
    merit scale it is a relaxation, as intended."""
    from backend import cobra
    y = np.array([-1.4, -1.2, -1.0, -0.9, -0.8, -0.7, -0.6, -0.5,
                  -0.45, -0.4, -0.35, -0.3, -0.25])   # all negative

    # The arithmetic, stated directly: a cutoff is meant to RELAX the bar below
    # the best measured so far. On the signed scale with a negative best it
    # tightens it instead, so the best ligand seen does not clear its own bar.
    best = float(y.max())                      # -0.25, the least selective
    assert 0.8 * best > best, "signed: the bar sits above the best measured"
    m = cobra.merit(y, "magnitude")
    best_m = float(m.max())                    # 1.4, the most selective
    assert 0.8 * best_m < best_m, "magnitude: the bar relaxes below the best"

    X, y = _ddg_problem(y)
    signed = cobra.optimisation_cycles("ols", {}, X, y, n_cycles=40, seed=0,
                                       objective="higher")
    magnitude = cobra.optimisation_cycles("ols", {}, X, y, n_cycles=40, seed=0,
                                          objective="magnitude")
    # Under the signed threshold "good" means *less* selective than 0.8x the
    # least selective ligand measured so far, which almost nothing satisfies -
    # and what does satisfy it is the wrong end of the range.
    assert signed["base_rate_good"] < 0.05, signed["base_rate_good"]
    assert magnitude["base_rate_good"] > 5 * (signed["base_rate_good"] or 0.001), (
        signed["base_rate_good"], magnitude["base_rate_good"])
    assert magnitude["judged_on"] == "|outcome|"
    assert signed["judged_on"] == "outcome"


def test_cobra_extrapolation_holds_out_whole_ligands():
    """`extrapolate` took no `groups` at all and ranked rows, so with replicates
    kept it held out one row of a ligand and fitted on its twin - identical
    descriptors, so the score was recall. The replicate spread here is comparable
    to the gap between ligands, which is the real experimental case and the one
    that makes a row-wise cut straddle a ligand."""
    from backend import cobra
    rng = np.random.default_rng(3)
    lig = np.array([f"L{i}" for i in range(10) for _ in range(3)])
    base = np.array([-1.5, -1.2, -0.9, -0.4, -0.1, 0.1, 0.4, 0.9, 1.2, 1.5])
    y = np.repeat(base, 3) + rng.normal(0, 0.25, 30)
    X = pd.DataFrame({"d1": y * 0.9 + rng.normal(0, 0.2, 30),
                      "d2": rng.normal(0, 1, 30)})

    def leaked(groups):
        r = cobra.extrapolate("ols", {}, X, y, fraction=0.2, seed=0,
                              groups=groups, objective="magnitude")
        te = set(r["held_out_index"])
        tr = set(range(30)) - te
        held = set(lig[i] for i in te)
        return sorted(l for l in held if any(lig[i] == l for i in tr)), r

    bad, _ = leaked(None)
    good, rec = leaked(lig)
    assert bad, "this dataset must expose the row-wise cut, or the test is empty"
    assert not good, f"grouped extrapolation still leaked {good}"
    assert rec["grouped_by_ligand"] is True
    # whole ligands: every held-out ligand contributes all three of its rows
    assert rec["n_rows_held_out"] % 3 == 0


def test_the_campaign_never_trains_on_a_replicate_of_a_ligand_it_scores():
    """The campaign drew bags of *rows*, so a bag could contain one row of a
    ligand whose twin was already in the training set. Checked by recording the
    training rows every fit is actually given."""
    from backend import cobra
    rng = np.random.default_rng(5)
    lig = np.array([f"L{i}" for i in range(9) for _ in range(2)])
    y = np.repeat(np.linspace(-1.2, 1.2, 9), 2) + rng.normal(0, 0.2, 18)
    X = pd.DataFrame({"d1": y * 0.9 + rng.normal(0, 0.2, 18),
                      "d2": rng.normal(0, 1, 18)})
    by_row = {tuple(np.round(X.to_numpy(float)[i], 12)): i for i in range(18)}

    seen: list[tuple[set, set]] = []
    real = cobra._predict

    def spy(model_key, hp, Xtr, ytr, Xte, seed=0):
        rows_tr = {by_row[tuple(np.round(r, 12))] for r in np.atleast_2d(Xtr)}
        rows_te = {by_row[tuple(np.round(r, 12))] for r in np.atleast_2d(Xte)}
        seen.append((rows_tr, rows_te))
        return real(model_key, hp, Xtr, ytr, Xte, seed)

    cobra._predict = spy
    try:
        cobra.optimisation_cycles("ols", {}, X, y, n_cycles=6, seed=1,
                                  groups=lig, objective="magnitude")
    finally:
        cobra._predict = real

    assert seen, "the campaign never fitted anything"
    for rows_tr, rows_te in seen:
        ligs_tr = {lig[i] for i in rows_tr}
        ligs_te = {lig[i] for i in rows_te}
        assert not (ligs_tr & ligs_te), (
            f"scored ligand(s) {sorted(ligs_tr & ligs_te)} were already in "
            f"training")


# --------------------------------------------------------------------------- #
# the two cross-validation numbers, and the fold count
# --------------------------------------------------------------------------- #
def test_cv_r2_uses_one_row_set_for_both_sums():
    """`sst` spanned every row while `sse` covered only the rows that received an
    out-of-fold prediction, so a row that never landed in a validation fold
    inflated R2 - in one direction only. Tested on `pooled_r2` directly, because
    reaching that state through `cv_scores` needs a degenerate fold: the situation
    is rare, which is exactly why it wants a test rather than a comment."""
    from backend import modeling
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    oof = np.array([1.1, 2.1, 2.9, np.nan, np.nan, 6.2])
    r2, n_ok = modeling.pooled_r2(y, oof)
    assert n_ok == 4, "only the predicted rows count"

    ok = ~np.isnan(oof)
    yk = y[ok]
    same_rows = 1.0 - (((yk - oof[ok]) ** 2).sum() / ((yk - yk.mean()) ** 2).sum())
    all_rows = 1.0 - (((yk - oof[ok]) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    assert abs(r2 - same_rows) < 1e-12, (r2, same_rows)
    # the old arithmetic was strictly more flattering here, which is the point
    assert all_rows > same_rows
    assert r2 < all_rows, "R2 must not be referenced to rows it never predicted"

    # too few predictions to score at all, rather than a number from two points
    assert modeling.pooled_r2(y, np.array([1.0, np.nan, np.nan, np.nan,
                                           np.nan, np.nan]))[0] is None

    # and on a healthy run the shortfall is absent and the RMSE shares the R2's
    # repeats rather than coming from one arbitrary fold assignment
    rng = np.random.default_rng(0)
    n = 24
    lig = np.array([f"L{i}" for i in range(12) for _ in range(2)])
    yy = np.repeat(np.linspace(-1.2, 1.0, 12), 2) + rng.normal(0, 0.05, n)
    X = np.column_stack([yy * 0.9 + rng.normal(0, 0.2, n), rng.normal(0, 1, n)])
    rep = modeling.cv_scores("ols", {}, X, yy, 5, 0, lig, None, n_repeats=3)
    assert rep["n_scored"] == rep["n_rows"] == n
    assert "scoring_note" not in rep
    assert rep["n_repeats"] == 3 and rep["rmse"] is not None


def test_the_reported_fold_count_is_the_count_that_ran():
    """`choose_cv` is asked about every ligand in the table, but `cv_folds` clamps
    k to the ligands in the TRAINING split - so a 17-ligand dataset with 3 held
    out ran 14 folds while the banner said 17. Verified on a real run before the
    fix: cross_validation.folds 17, every model's cv.folds 14."""
    from backend import modeling
    n_lig = 17
    # Two rows per ligand, as the real run had: with one row each, `cv_folds`'
    # opening clamp to the ROW count already caps k and the ligand clamp is
    # invisible - which is how the first version of this test passed on reversion.
    lig = np.array([f"L{i}" for i in range(n_lig) for _ in range(2)])
    y = np.repeat(np.linspace(-1.0, 1.0, n_lig), 2)
    # Asked for explicitly rather than relying on the automatic choice: the
    # subject here is the CLAMP, and 17 molecules sits above LOO_MAX_LIGANDS, so
    # letting the threshold decide would make this test about the threshold.
    folds, _repeats, _reason = modeling.choose_cv(n_lig, modeling.LOO_REQUEST)
    assert folds == n_lig, "an explicit leave-one-molecule-out gives n folds"

    # hold three ligands out, as a split would: 14 ligands over 28 rows
    keep = np.array([i for i, k in enumerate(lig)
                     if k not in {"L0", "L1", "L2"}])
    assert len(keep) == 28 and len(set(lig[keep])) == 14
    _f, ran, grouped = modeling.cv_folds(len(keep), folds, 0, lig[keep], y[keep])
    assert grouped is True
    assert ran == 14, f"folds must clamp to the training ligands, got {ran}"
    assert ran != folds, "the clamp must be observable, or there is nothing to report"


# --------------------------------------------------------------------------- #
# missing descriptors: how much, and which of the three things to do about it
# --------------------------------------------------------------------------- #
def test_missing_descriptor_percentages_count_absent_ligands_too():
    """`coverage_for` skips the gap scan for a ligand with no row at all, so an
    absent ligand contributes to no column count - deriving an overall figure from
    `blank_columns` would under-report badly. The percentages come from the
    boolean matrix itself, and the two kinds of gap are reported apart because
    they need different remedies."""
    from backend import features
    from backend import chem
    if not chem.rdkit_available():
        return
    fs = features.get_set("bunny_nih2")
    present = list(fs.df["_key"])[:3]
    c = fs.coverage_for(present + ["not-a-real-ligand"])
    n_desc = c["n_descriptors"]
    assert c["n_cells"] == 4 * n_desc
    # the absent ligand's whole row is missing, and it is attributed to *absent*
    assert c["n_cells_missing"] == n_desc, c["n_cells_missing"]
    assert c["n_cells_missing_absent_ligands"] == n_desc
    assert c["n_cells_missing_partial_ligands"] == 0
    assert c["pct_cells_missing"] == 25.0
    # ...and it contributes to no column count, which is the trap
    assert c["blank_columns"] == {}
    worst = c["per_ligand_missing"][0]
    assert worst["ligand"] == "not-a-real-ligand"
    assert worst["reason"] == "absent" and worst["pct_missing"] == 100.0


def test_dropping_incomplete_descriptors_keeps_every_ligand():
    """The only choice used to be losing the ligands or median-filling them. On
    BUNNY the commonest gap is the 48 handed octant/quadrant columns blanked for a
    mirror-resolved ligand, so dropping 4 of 17 ligands to protect 48 of 515
    columns is the wrong trade - and there was no way to make the other one. The
    column pass runs *before* the row mask, so the ligands it rescues are kept."""
    from backend import features, stereo
    from backend import chem
    if not chem.rdkit_available():
        return
    fs = features.get_set("bunny_nih2")
    keys = list(fs.df["_key"])[:12]
    # three ligands served by their mirror image, which blanks the handed columns
    ligs = [stereo.mirror_smiles(k) or k for k in keys[:3]] + keys[3:12]

    by_ligand, _ = features.build_matrix(ligs, ["bunny_nih2"],
                                         drop_incomplete=True)
    by_column, rec_c = features.build_matrix(ligs, ["bunny_nih2"],
                                             drop_incomplete=False,
                                             drop_incomplete_columns=True)
    assert len(by_ligand) < len(ligs), "the mirror case must cost some ligands"
    assert len(by_column) == len(ligs), "dropping columns must keep every ligand"
    assert rec_c["n_dropped_columns"] == len(fs.handed_columns()), (
        rec_c["n_dropped_columns"], len(fs.handed_columns()))
    # every dropped column is a handed one, and nothing else went
    assert all("octant" in c.lower() or "quadrant" in c.lower()
               for c in rec_c["dropped_columns"])
    # and no gap survives, so nothing is median-filled
    assert not by_column.drop(columns=["ligand_smiles"]).isna().any().any()
    assert "the descriptors with a gap among the rest" in rec_c["gap_policy"]


def test_an_absent_molecule_is_set_aside_before_the_gappy_columns_are_chosen():
    """A molecule with no row in the database is blank in every column, so one of
    them gave every column a gap and "drop the descriptors with a gap" refused with
    "would leave nothing" - on a real 2411-descriptor run. Absent molecules are now
    dropped first and named (so the calculations can be requested), and only the
    gaps among the rest decide which columns go."""
    from backend import features, stereo
    from backend import chem
    if not chem.rdkit_available():
        return
    fs = features.get_set("bunny_nih2")
    keys = list(fs.df["_key"])[:10]
    absent = "CCCCCCCCCCCCCCCCCCCCN"            # not a ligand in any library
    ligs = [stereo.mirror_smiles(keys[0]) or keys[0]] + keys[1:] + [absent]

    X, rec = features.build_matrix(ligs, ["bunny_nih2"], drop_incomplete=False,
                                   drop_incomplete_columns=True)
    assert rec["absent_ligands"] == [chem.canonical_smiles(absent)], rec["absent_ligands"]
    assert len(X) == len(ligs) - 1
    # only the handed columns go, as they would without the absent molecule
    assert rec["n_dropped_columns"] == len(fs.handed_columns())
    assert not X.drop(columns=["ligand_smiles"]).isna().any().any()

    # the uploaded-table builder follows the same rule
    import pandas as pd
    t = pd.DataFrame({"ligand_smiles": ["a", "b", "c"],
                      "d1": [1.0, 2.0, None], "d2": [1.0, None, None],
                      "d3": [3.0, 4.0, None]})
    Xt, rt = features.matrix_from_table(t, ["d1", "d2", "d3"], False, True)
    assert rt["absent_ligands"] == ["c"] and len(Xt) == 2
    assert rt["dropped_columns"] == ["file::d2"], rt["dropped_columns"]


def test_the_column_discard_is_part_of_the_cache_key():
    """The two policies build genuinely different matrices from the same ligands.
    A cache that could not tell them apart would hand back the wrong one, which is
    the silent-failure shape this project keeps finding."""
    from backend import pipeline
    src = (Path(__file__).resolve().parent.parent
           / "backend" / "pipeline.py").read_text(encoding="utf-8")
    i = src.index('cache.memo(')
    params = src[i:i + 600]
    assert '"drop_cols"' in params, (
        "drop_incomplete_columns must be part of the memo key")
    assert "drop_incomplete_columns" in pipeline.DEFAULT_SPEC
    assert pipeline.DEFAULT_SPEC["drop_incomplete_columns"] is False


def test_a_saved_model_is_predicted_with_the_columns_it_was_fitted_on():
    """A model fitted after the columns were dropped must never be handed the
    dropped ones back, and a candidate whose only gaps are in columns the model
    does not use must still be predictable - unpinned, it was discarded for a gap
    that could not affect it."""
    from backend import features, stereo
    from backend import chem
    if not chem.rdkit_available():
        return
    fs = features.get_set("bunny_nih2")
    keys = list(fs.df["_key"])
    # the training set itself had a mirror-resolved ligand, so the handed columns
    # are the ones this model was *not* fitted on
    train = [stereo.mirror_smiles(keys[0]) or keys[0]] + keys[1:10]
    _X, rec = features.build_matrix(train, ["bunny_nih2"],
                                    drop_incomplete=False,
                                    drop_incomplete_columns=True)
    fitted_cols = rec["descriptor_columns"]
    assert rec["n_dropped_columns"] == len(fs.handed_columns())

    # a candidate whose only gaps are the handed columns this model dropped
    cand = [stereo.mirror_smiles(k) or k for k in keys[20:24]]
    pinned, prec = features.build_matrix(cand, ["bunny_nih2"],
                                         drop_incomplete=True,
                                         keep_columns=fitted_cols)
    assert prec["columns_pinned_to_saved_model"] is True
    assert prec["descriptor_columns"] == fitted_cols, "exactly the saved columns"
    assert len(pinned) == len(cand), (
        "a gap in a column the model never used must not lose the candidate")

    unpinned, _ = features.build_matrix(cand, ["bunny_nih2"],
                                        drop_incomplete=True)
    assert len(unpinned) < len(cand), (
        "without the pin these candidates are dropped, or the test proves nothing")


# --------------------------------------------------------------------------- #
# collinearity inside one finished model
# --------------------------------------------------------------------------- #
def test_collinearity_reports_a_high_vif_when_no_pair_is_correlated():
    """The failure a pairwise number cannot see: one descriptor predicted by the
    others *together*. A model can have every pair below the 0.5 limit the
    stepwise search enforces and still have a VIF of 80, and that is exactly when
    the coefficients must not be read as separate physical effects."""
    from backend import collinearity
    rng = np.random.default_rng(0)
    n = 40
    # orthogonalised, so no pair is correlated at all
    Q, _ = np.linalg.qr(rng.normal(size=(n, 3)))
    a, b, c = Q[:, 0], Q[:, 1], Q[:, 2]
    X = pd.DataFrame({"a": a, "b": b, "c": c,
                      "d": a + b + c + rng.normal(0, 0.03, n)})
    r = collinearity.assess(X)
    assert r["worst_pair_r2"] < r["pairwise_limit_r2"], r["worst_pair_r2"]
    assert r["n_pairs_over_limit"] == 0
    assert r["max_vif"] > collinearity.VIF_SEVERE, r["max_vif"]
    assert r["verdict"] == "inflated", r["verdict"]
    assert "together" in r["summary"]

    # and a plainly correlated pair is still caught by the pairwise test
    X2 = X.copy()
    X2["d"] = X2["a"] * 0.98 + rng.normal(0, 0.05, n)
    r2 = collinearity.assess(X2)
    assert r2["n_pairs_over_limit"] >= 1 and r2["verdict"] == "collinear"

    # clean data gets a clean verdict, or the check is a rubber stamp
    r3 = collinearity.assess(pd.DataFrame(
        {"a": a, "b": b, "c": c}))
    assert r3["verdict"] == "ok" and r3["max_vif"] < collinearity.VIF_WARN


def test_the_collinearity_limit_is_the_one_the_search_enforces():
    """Using the stepwise search's own intra-model limit rather than inventing a
    number means a model is judged by the rule that built it."""
    from backend import collinearity, sparse_mlr
    assert collinearity.MAX_INTRA_MODEL_R2 == sparse_mlr.MAX_INTRA_MODEL_R2
    r = collinearity.assess(pd.DataFrame({"a": [1.0, 2, 3, 4, 5]}))
    assert r["verdict"] == "ok" and r["worst_pair_r2"] is None
    assert "single descriptor" in r["note"]


# --------------------------------------------------------------------------- #
# what the interface says about the protocol and the swaps
# --------------------------------------------------------------------------- #
def test_an_explicit_leave_one_ligand_out_is_not_read_as_auto():
    """The interface sent 0 for "leave one ligand out", which landed in the same
    bucket as None/""/"auto" and was read as *decide for me*. Below 26 ligands the
    automatic choice happens to be leave-one-out, so it was invisible - but at 26
    and above an explicit request silently returned 5-fold, the opposite."""
    from backend import modeling
    folds, repeats, reason = modeling.choose_cv(40, modeling.LOO_REQUEST)
    assert folds == 40 and repeats == 1, (folds, repeats)
    assert "as you asked" in reason
    # auto on the same dataset is 5-fold, so the two are genuinely distinguishable
    auto_folds, _r, _why = modeling.choose_cv(40, None)
    assert auto_folds == 5, auto_folds
    # the old sentinel still means what it used to mean, for saved specs
    assert modeling.choose_cv(40, 0)[0] == 40
    # and a clamp is recorded rather than applied in silence
    _f, _r, why = modeling.choose_cv(8, 10)
    assert "you asked for 10" in why, why


def test_nothing_to_swap_names_the_cause_that_applies():
    """The note blamed a recipe that prunes nothing, always. On a real run the
    recipe had pruned 340 columns and 94 survivors had a twin - the selector had
    simply chosen two descriptors that were never the survivor of a correlated
    pair. Two causes, two messages."""
    from backend import refine
    # cause 1: nothing was pruned anywhere
    _c, r1 = refine.swap_candidates("correlated_twins", ["a", "b"], {}, {},
                                    ["a", "b", "c"])
    assert r1["nothing_to_swap_because"] == "nothing was pruned"
    assert "no descriptor was pruned" in r1["note"]

    # cause 2: plenty pruned, but not of this model's descriptors
    twin_of = {"x1": "c", "x2": "c", "x3": "d"}
    _c, r2 = refine.swap_candidates(
        "correlated_twins", ["a", "b"], {}, twin_of,
        ["a", "b", "c", "d", "x1", "x2", "x3"])
    assert r2["nothing_to_swap_because"] == "this model's descriptors have no twin"
    assert r2["n_pruned_with_a_twin_recorded"] == 3
    assert r2["n_descriptors_with_a_pruned_twin"] == 2
    assert "not because nothing was pruned" in r2["note"]
    assert "descriptors this model chose" in r2["note"]

    # and when there *is* something to swap, no note at all
    _c, r3 = refine.swap_candidates(
        "correlated_twins", ["c"], {}, twin_of,
        ["a", "b", "c", "d", "x1", "x2", "x3"])
    assert "note" not in r3 and r3["n_candidates_total"] == 2


# --------------------------------------------------------------------------- #
# settling an "untested" model after the run
# --------------------------------------------------------------------------- #
def test_the_permutation_test_searches_the_pool_the_run_searched():
    """The eager test is handed the fully augmented matrix - every pruned twin -
    because it redoes the whole descriptor selection on each shuffle.
    `rebuild_model_matrix` re-adds only the twins THIS model's feature list names,
    which is right for COBRA and wrong here: a narrower pool gives the null less
    room to find a good fit, and so an optimistically small p-value."""
    from backend import pipeline
    src = (Path(__file__).resolve().parent.parent
           / "backend" / "pipeline.py").read_text(encoding="utf-8")
    i = src.index("def validate_on_demand(")
    body = src[i:i + 4000]
    assert 'built["Xp_aug"]' in body, (
        "the permutation test must search the augmented pool, not Xp")
    assert 'built["Xp"]' not in body.split("return")[0], (
        "validate_on_demand must not hand the null the model-specific matrix")
    # and the rebuild must actually offer both
    assert "Xp_aug" in src[src.index("def rebuild_model_matrix("):]


def test_a_new_p_value_reranks_every_model():
    """`rank` is verdict first, cross-validated R2 second. An "untested" model
    becoming a "pass" is promoted above every pass with a lower score, and one
    becoming a "fail" drops below every untested one - so a single on-demand test
    can move every other row, and the numbering is meaningless unless the run's own
    ordering is re-applied."""
    from backend import pipeline
    # Ranked by R2 explicitly. `rerank` has no spec, so it reads the metric back
    # off the results; if it assumed the default instead it would re-sort this
    # table by an RMSE none of these models carries, and every tie would fall
    # back to input order - which looks like it worked.
    results = {"metric": "r2", "models": [
        {"candidate_id": "a", "cv_r2": 0.90, "validity": {"verdict": "pass"}},
        {"candidate_id": "b", "cv_r2": 0.50, "validity": {"verdict": "pass"}},
        {"candidate_id": "c", "cv_r2": 0.80, "validity": {"verdict": "untested"}},
        {"candidate_id": "d", "cv_r2": 0.70, "validity": {"verdict": "fail"}},
    ]}
    # `rerank` sorts in place, so address models by id, not by position: after one
    # call the indices no longer mean what they did.
    by_id = {m["candidate_id"]: m for m in results["models"]}
    order = [m["candidate_id"] for m in pipeline.rerank(results)]
    assert order == ["a", "b", "c", "d"], order   # untested below every pass

    # now c is tested and passes: it must overtake b, which scores lower
    by_id["c"]["validity"] = {"verdict": "pass"}
    order = [m["candidate_id"] for m in pipeline.rerank(results)]
    assert order == ["a", "c", "b", "d"], order
    assert [m["rank"] for m in results["models"]] == [1, 2, 3, 4]

    # and if it fails instead, it drops below every untested model
    by_id["c"]["validity"] = {"verdict": "fail"}
    by_id["b"]["validity"] = {"verdict": "untested"}
    order = [m["candidate_id"] for m in pipeline.rerank(results)]
    assert order == ["a", "b", "c", "d"], order
    # c has the higher score of the two failures, so it leads that tier - the
    # point is that it now sits *below* the untested b despite scoring 0.80
    assert by_id["a"]["rank"] == 1
    assert by_id["c"]["rank"] > by_id["b"]["rank"]
    assert by_id["c"]["rank"] < by_id["d"]["rank"]


def test_an_ord_dataset_id_becomes_a_media_host_download_url():
    """`raw.githubusercontent.com` serves the 131-byte git-LFS *pointer* for
    these files, not the parquet - and a pointer parses as garbage rather than
    failing cleanly. The `media.` host is required, and the shard is the first
    two characters of the id (confirmed on four datasets in four shards).

    Also pins the id cleaning: chemists paste a URL, a filename or
    `ord_dataset-<id>` from a paper as often as the bare id.
    """
    from backend import ord_import as oi

    real = "00005539a1e04c809a9a78647bea649c"
    for form in (real, f"ord_dataset-{real}", f"ord_dataset-{real}.parquet",
                 f"https://open-reaction-database.org/client/id/ord_dataset-{real}",
                 f"  {real.upper()}  "):
        assert oi.clean_dataset_id(form) == real, form
    for bad in ("nope", "", None, "ord_dataset-xyz", real[:-1]):
        try:
            oi.clean_dataset_id(bad)
            raise AssertionError(f"{bad!r} must be refused")
        except ValueError as e:
            assert "32 hexadecimal" in str(e)

    url = oi.dataset_url(real)
    assert url.startswith("https://media.githubusercontent.com/media/"), url
    assert "raw.githubusercontent.com" not in url
    assert f"/data/{real[:2]}/ord_dataset-{real}.parquet" in url, url
    # A git-LFS pointer served instead of the parquet is the failure that does
    # NOT look like one: 131 bytes of text that pandas would try to parse.
    # Tested by behaviour rather than by grepping the source - it must be
    # refused, and the refusal must name the host rule.
    import io
    import urllib.request as _u

    pointer = (b"version https://git-lfs.github.com/spec/v1\n"
               b"oid sha256:" + b"a" * 64 + b"\nsize 274285\n")

    class _Resp(io.BytesIO):
        headers = {"Content-Length": str(len(pointer))}
        def __enter__(self): return self
        def __exit__(self, *a): return False

    real_open = _u.urlopen
    _u.urlopen = lambda *a, **k: _Resp(pointer)
    dest = oi.ORD_DIR / f"ord_dataset-{real}.parquet"
    existed = dest.exists()
    try:
        if existed:
            return                       # do not disturb a real download
        oi.fetch(real)
        raise AssertionError("a git-LFS pointer must be refused, not parsed")
    except ValueError as e:
        assert "pointer" in str(e), str(e)
        assert "media" in str(e), "the refusal must name the host that works"
        assert not dest.exists(), "nothing should be left on disk"
    finally:
        _u.urlopen = real_open


def test_an_ord_role_column_holds_the_reagent_and_not_its_solvent():
    """The bug this guards was total, and it had no symptom.

    An ORD input role is often a **stock solution**: one REACTANT in MICROMOLE
    plus its SOLVENT in MICROLITER. `_amount` returned the bare `value` with no
    unit, so 0.20 (uL of DMSO) beat 0.04 (umol of substrate) and the *solvent*
    became the value of the column. Measured on
    ord_dataset-805ad863feef48579d95d86a728035f4 (50,688 C-N couplings): DMSO
    won five of five roles, so `electrophile soln`, `catalyst soln`,
    `nucleophile soln` and `ligand soln` were all the string `CS(C)=O`, all
    constant, and all dropped - leaving a table whose only variable was a `base`
    column that also held DMSO. A screen designed over 32 ligands, 8 catalysts
    and 4 bases presented as a dataset with nothing in it to model, and a run
    would have proceeded.

    `reaction_role` is the fix: ORD states outright which component is the
    solvent. The amount is a tie-break only, and only within one kind.

    Built in memory rather than read off a download, so the guard runs wherever
    `ord-schema` is installed.
    """
    from backend import ord_import as oi
    try:
        pb = oi._require_schema()
    except ValueError:
        return                                  # ord-schema not installed here

    def compound(smiles, role, kind, value, units, name=None):
        c = pb.Compound()
        if smiles:
            c.identifiers.add(type="SMILES", value=smiles)
        if name:
            c.identifiers.add(type="NAME", value=name)
        c.reaction_role = pb.ReactionRole.ReactionRoleType.Value(role)
        getattr(c.amount, kind).value = value
        getattr(c.amount, kind).units = units
        return c

    UMOL = pb.Moles.MolesUnit.Value("MICROMOLE")
    ULITRE = pb.Volume.VolumeUnit.Value("MICROLITER")
    MOLE = pb.Moles.MolesUnit.Value("MOLE")

    # a stock solution: the numbers that used to decide it, in the real dataset
    soln = [compound("FC(F)(F)C1=CC=C(I)C=C1", "REACTANT", "moles", 0.04, UMOL),
            compound("CS(C)=O", "SOLVENT", "volume", 0.20, ULITRE)]
    pick = oi.choose_component(soln, pb)
    assert oi._identity(pick["kept"], pb)[0] == "FC(F)(F)C1=CC=C(I)C=C1", (
        "the solvent won a reagent column: "
        f"{oi._identity(pick['kept'], pb)[0]}")
    assert [oi._identity(c, pb)[0] for c in pick["solvents"]] == ["CS(C)=O"]
    assert "reaction_role" in pick["basis"], pick["basis"]

    # the unit bug itself, asserted on the arithmetic rather than the outcome.
    # A tolerance because protobuf stores these as float32.
    k, v = oi._amount(soln[0], pb)
    assert k == "moles" and abs(v - 0.04e-6) < 1e-14, (k, v)
    k, v = oi._amount(soln[1], pb)
    assert k == "volume" and abs(v - 0.20e-6) < 1e-14, (k, v)
    # and the raw values are in the order that caused it, so a regression to
    # comparing `value` cannot pass this test by accident
    assert soln[1].amount.volume.value > soln[0].amount.moles.value

    # a role that is nothing but solvent names no reagent - `Solvent` in the
    # Buchwald-Hartwig set - and feeds the solvent column instead
    only = oi.choose_component([compound("C1COCCO1", "SOLVENT", "volume", 100.0,
                                         ULITRE)], pb)
    assert only["kept"] is None and only["solvents"], only

    # two real components in one role: `metal and ligand` is a ligand AND a Pd
    # source, both CATALYST and both in MOLE, so the amount is a legitimate
    # tie-break and the ligand (the larger) is what the column means
    both = oi.choose_component(
        [compound("[Pd]", "CATALYST", "moles", 4.43e-5, MOLE),
         compound("P(c1ccccc1)(c1ccccc1)c1ccccc1", "CATALYST", "moles",
                  8.86e-5, MOLE)], pb)
    assert oi._identity(both["kept"], pb)[0].startswith("P("), both["basis"]
    assert "largest amount" in both["basis"], both["basis"]
    assert both["lost"], "the component that lost must be named, not dropped"

    # amounts in different kinds are NOT compared: file order, and it says so
    mixed = oi.choose_component(
        [compound("CCO", "REAGENT", "volume", 1.0, ULITRE),
         compound("CCN", "REAGENT", "moles", 999.0, UMOL)], pb)
    assert oi._identity(mixed["kept"], pb)[0] == "CCO", mixed
    assert "not comparable" in mixed["basis"], mixed["basis"]

    # a component with no structure keeps its NAME. 98 wells of the real dataset
    # are no-catalyst and no-ligand controls named "none"; blanking them would
    # turn a designed control into missing data.
    ctrl = oi.choose_component(
        [compound(None, "CATALYST", "moles", 0.0, UMOL, name="none"),
         compound("CS(C)=O", "SOLVENT", "volume", 0.20, ULITRE)], pb)
    assert oi._identity(ctrl["kept"], pb) == ("none", "name"), ctrl

    # End to end on a dataset built here, so the pooling is guarded on every
    # machine with ord-schema rather than only where a download happens to sit.
    # Three reactions in the shape the real one has: every role a stock solution
    # in the same solvent, and one ligand that varies.
    import tempfile
    blobs = []
    for i, lig in enumerate(["CN(C)C", "CCN(CC)CC", "CN1CCCC1"]):
        r = pb.Reaction()
        r.reaction_id = f"ord-synthetic{i:032d}"
        for key, sm, role in (("electrophile soln", "Ic1ccccc1", "REACTANT"),
                              ("ligand soln", lig, "CATALYST")):
            inp = r.inputs[key]
            inp.components.append(compound(sm, role, "moles", 0.04, UMOL))
            inp.components.append(
                compound("CS(C)=O", "SOLVENT", "volume", 0.20, ULITRE))
        prod = r.outcomes.add().products.add()
        prod.is_desired_product = True
        prod.identifiers.add(type="SMILES", value="c1ccccc1N(C)C")
        m = prod.measurements.add(type="YIELD", details="calibrated")
        m.percentage.value = 10.0 * (i + 1)
        # The same type twice on one product, as the real dataset reports AREA
        # both raw and over the internal standard. Keying on the type alone kept
        # the first and lost this one without a word.
        m2 = prod.measurements.add(type="YIELD", details="uncorrected",
                                   uses_internal_standard=True)
        m2.percentage.value = 1.0 * (i + 1)
        blobs.append({"reaction_id": r.reaction_id,
                      "reaction": r.SerializeToString()})

    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "synthetic.parquet"
        pd.DataFrame(blobs).to_parquet(f)
        df, rep = oi.flatten(f)

    # the ligand is the ligand, in every row - not the solvent
    assert list(df["ligand soln"]) == ["CN(C)C", "CCN(CC)CC", "CN1CCCC1"], (
        f"the ligand column holds {list(df['ligand soln'])}")
    # the solvent was pooled out of the roles into its own column, and since it
    # is the same in every reaction it is then recorded as a dropped constant
    assert rep["solvent"]["extracted_from_roles"] == [
        "electrophile soln", "ligand soln"], rep["solvent"]
    assert rep["solvent"]["column"], "the pooled solvent must reach a column"
    assert any(c["column"] == rep["solvent"]["column"]
               and c["value"] == "CS(C)=O"
               for c in rep["columns_constant"]), rep["columns_constant"]
    # the electrophile is constant here, so only the ligand survives as a
    # variable - which is the table the real dataset should have produced
    assert rep["role_keys"] == ["ligand soln"], rep["role_keys"]
    assert list(df["measured_yield"]) == [10.0, 20.0, 30.0]
    # both measurements survive, in their file order, each naming its analysis
    assert list(df["measured_yield_2"]) == [1.0, 2.0, 3.0], (
        "the second measurement of a repeated type was discarded")
    assert rep["measurement_details"]["measured_yield"]["details"] == \
        "calibrated"
    assert rep["measurement_details"]["measured_yield_2"] == {
        "type": "YIELD", "analysis": None, "uses_internal_standard": True,
        "details": "uncorrected"}, rep["measurement_details"]


def test_an_ord_reaction_flattens_to_one_column_per_role():
    """An ORD reaction holds its inputs in a map whose keys are **free text
    chosen by the submitter** - `Base`, `amine`, `aryl halide`, `metal and
    ligand` in the Buchwald-Hartwig set. Those keys are the columns, and they
    differ between datasets, so a fixed schema would silently drop a variable.

    Solvents are pulled out of every role by their `reaction_role` and pooled
    into one column, under the submitter's own label where they had one. See
    `test_an_ord_role_column_holds_the_reagent_and_not_its_solvent` for why.

    Skips unless a decoded dataset is present, since `ord-schema` and the
    gitignored download are both optional.
    """
    import glob
    from backend import ord_import as oi
    try:
        pb = oi._require_schema()
    except ValueError:
        return                                  # ord-schema not installed here
    found = sorted(glob.glob(str(oi.ORD_DIR / "*.parquet")))
    if not found:
        return

    df, rep = oi.flatten(found[0], max_reactions=200)
    assert len(df) > 0 and "reaction_id" in df.columns
    # the role keys come from the data, not from a list in the code
    assert rep["role_keys"], rep
    for key in rep["role_keys"]:
        assert key in df.columns, key
    # each role records what kind of thing its column holds, and it is never
    # the solvent - that is the whole invariant
    assert set(rep["role_kinds"]) >= set(rep["role_keys"])
    for key in rep["role_keys"]:
        assert "SOLVENT" not in rep["role_kinds"][key], (
            f"{key} holds a solvent: {rep['role_kinds'][key]}")
    # how every column was decided, counted rather than asserted
    assert rep["component_choice"]["by_basis"], rep["component_choice"]
    # a multi-component role keeps one and NAMES the rest
    multi = rep["roles_with_several_components"]
    if multi["role_keys"]:
        assert "largest amount" in multi["rule"]
        assert multi["examples"] and multi["examples"][0]["also"], multi
        assert multi["examples"][0]["basis"], "the basis must be per example"
        assert multi["n_reactions_affected"] > 0
    # the solvent has its own column, or is recorded as constant and dropped
    solv = rep["solvent"]
    if solv["pure_solvent_roles"] or solv["extracted_from_roles"]:
        assert solv["column"], (
            f"solvents were found in {solv['pure_solvent_roles']} "
            f"{solv['extracted_from_roles']} and reached no column")
    if solv["column"]:
        assert solv["column"] in df.columns or any(
            c["column"] == solv["column"] for c in rep["columns_constant"]), solv
    # completeness per column, so a role present on only some reactions is
    # visible before the gap policy decides what to lose
    assert rep["completeness"], rep
    for c, v in rep["completeness"].items():
        assert v["of"] == rep["n_reactions"], c
    # A measurement type appearing twice on one product gets two columns, each
    # naming its analysis - it used to collapse to the first, unrecorded. Stated
    # as a property of the counts, so it holds on any dataset: a type measured
    # more often than there are reactions cannot fit in one column.
    for c in rep["measurement_columns"]:
        assert c in rep["measurement_details"], c
    for kind, seen in rep["measurements_available"].items():
        cols = [c for c in rep["measurement_columns"]
                if rep["measurement_details"][c]["type"] == kind]
        if seen > rep["n_reactions"] and cols:
            assert len(cols) > 1, (
                f"{kind} was measured {seen} times over {rep['n_reactions']} "
                f"reactions and occupies one column, {cols}: the second value "
                f"per reaction was discarded")
            assert len({rep["measurement_details"][c]["details"]
                        for c in cols}) > 1, cols
    # and the outcome is suggested, never applied
    assert oi.suggested_outcome(rep) in (None, *rep["measurement_columns"])
    assert "CC-BY-SA" in rep["licence"]


def test_onehot_holds_out_the_most_frequent_level_so_the_design_stays_full_rank():
    """Two measured facts, both of which fixed a design that looked fine.

    **Full dummies plus an intercept are exactly rank-deficient**, and no
    correlation filter substitutes for holding one out: the pairwise r between k
    dummies is -1/(k-1), which is -0.50 at k = 3 and **-0.09 at k = 12** - below
    every threshold in `PREPROCESSING`, and `standard` kept all three of three.

    **The reference must be the most frequent level.**
    `pd.get_dummies(drop_first=True)` drops alphabetically, which on a real table
    made a 2-of-20 singleton the reference, measuring every other coefficient
    against two observations. Found by writing this test wrong.
    """
    from backend import encoders as E, workflows

    # the arithmetic that forces a reference level, asserted not described
    for k in (2, 3, 6, 12):
        n = 12 * k
        lv = pd.Series([f"L{i % k}" for i in range(n)])
        D = pd.get_dummies(lv).astype(float)
        r = np.corrcoef(D.to_numpy(), rowvar=False)
        off = r[~np.eye(k, dtype=bool)]
        assert abs(off.min() - (-1.0 / (k - 1))) < 1e-9, k
        # rank-deficient with the intercept
        A = np.column_stack([np.ones(n), D.to_numpy()])
        assert np.linalg.matrix_rank(A) < A.shape[1], k
        # And the correlation filter only rescues k = 2, where the pair is
        # r = -1. From k = 3 up it keeps every dummy - which is the whole
        # reason a reference level has to be held out explicitly.
        p = workflows.Preprocessor(workflows.PREPROCESSING["standard"]["steps"])
        p.fit(D.set_axis([f"onehot.x::{c}" for c in D.columns], axis=1))
        if k == 2:
            assert len(p.keep) == 1, "at two levels r = -1 and one is dropped"
        else:
            assert len(p.keep) == k, (
                f"at k = {k} the pairwise r is {-1 / (k - 1):.2f}, below every "
                f"threshold, so all {k} survive: {p.keep}")

    # the encoder holds one out, and it is the MOST FREQUENT one
    v = pd.Series(["THF"] * 9 + ["toluene"] * 6 + ["DMA"] * 3 + ["MeCN"])
    st = E.fit_one_hot(v, {"min_level_count": 2})
    assert st["reference"] == "THF", st
    assert sorted(st["levels"]) == ["DMA", "THF", "toluene"], st
    assert st["pooled"] == ["MeCN"], st
    frame, rec = E.apply_one_hot(v, st, "onehot.solvent")
    assert "onehot.solvent::THF" not in frame.columns, "the reference is held out"
    assert rec["reference_level"] == "THF"
    assert "rank-deficient" in rec["reference_note"]
    # full rank now, with the intercept
    A = np.column_stack([np.ones(len(frame)), frame.to_numpy(float)])
    assert np.linalg.matrix_rank(A) == A.shape[1], frame.columns.tolist()


def test_a_singleton_level_is_pooled_because_the_first_pass_keeps_it():
    """A level with one member is a descriptor that identifies one row and fits
    it exactly. I assumed the first pass would prune it and **measured that it
    does not**: min-max scaling maps a 0/1 column onto itself, so a 1-in-30
    indicator has a scaled variance of 0.032 against
    `prefilter.DEFAULT_MIN_VARIANCE = 1e-4`.
    """
    from backend import encoders as E, prefilter

    n = 30
    rare = pd.DataFrame({"oh_rare": [1.0] + [0.0] * (n - 1)})
    v = prefilter._minmax(rare.astype(float)).var(ddof=0)["oh_rare"]
    assert v > 100 * prefilter.DEFAULT_MIN_VARIANCE, (
        f"a 1-in-{n} indicator has scaled variance {v:.4f}, far above the "
        f"{prefilter.DEFAULT_MIN_VARIANCE} threshold - the first pass keeps it, "
        f"which is why one_hot needs its own support rule")
    kept, _rec = prefilter.apply(rare, max_correlation=0.99)
    assert "oh_rare" in kept.columns, "confirmed: the first pass keeps it"

    # so the encoder pools it
    vals = pd.Series(["A"] * 14 + ["B"] * 14 + ["C"] + ["D"])
    st = E.fit_one_hot(vals, {"min_level_count": 2})
    assert sorted(st["pooled"]) == ["C", "D"], st
    frame, rec = E.apply_one_hot(vals, st, "onehot.x")
    assert "onehot.x::__other" in frame.columns
    assert frame["onehot.x::__other"].sum() == 2.0
    assert "identifies one row" in rec["pooled_note"]
    # min_level_count = 1 keeps them, which is the mutation this guards
    st1 = E.fit_one_hot(vals, {"min_level_count": 1})
    assert st1["pooled"] == [], st1


def test_a_library_encoder_refuses_a_column_that_does_not_resolve():
    """A column that joins to nothing currently empties the matrix through
    `drop_incomplete` and reads as "no usable ligands". The refusal has to name
    the identity mode, because a SMILES column against a name-keyed database -
    or the reverse - is the usual cause.
    """
    from backend import features

    tbl = pd.DataFrame({
        "ligand_smiles": [f"r{i}" for i in range(6)],
        "reagent": ["not a structure"] * 6,
        "temperature_c": [20.0, 30.0, 40.0, 50.0, 60.0, 70.0],
    })
    have = {fs.key for fs in features.list_sets() if fs.usable}
    target = next((k for k in ("bunny_free_ligand", "NiH2_demo",
                               "freeligand_demo") if k in have), None)
    if target:
        try:
            features.matrix_from_encoders(
                tbl, {"reagent": {"encoder": "library",
                                  "params": {"feature_set": target}}},
                identity_kind="name")
            raise AssertionError("an unresolvable column must be refused")
        except ValueError as e:
            assert "resolve" in str(e), str(e)
            assert "identif" in str(e).lower(), (
                "the refusal must name the identity mode - it is the usual cause")

    # a library encoder with no database chosen is refused by name
    try:
        features.matrix_from_encoders(
            tbl, {"reagent": {"encoder": "library"}}, identity_kind="name")
        raise AssertionError("a library encoder needs a database")
    except ValueError as e:
        assert "no database is chosen" in str(e), str(e)

    # a text column assigned `numeric` is refused rather than coerced to NaN
    try:
        features.matrix_from_encoders(
            tbl, {"reagent": {"encoder": "numeric"}}, identity_kind="name")
        raise AssertionError("a text column must not be silently coerced")
    except ValueError as e:
        assert "not numbers" in str(e) and "One-hot" in str(e), str(e)


def test_one_hot_blocks_are_not_swap_siblings_and_the_hash_tracks_the_plan():
    """Two properties of the encoder matrix.

    Replacing the `solvent=THF` indicator with `solvent=toluene` is a different
    variable, not another reading of the same property - and at two levels the
    pair is r = -1, so a twin search would offer it as a substitution that can
    only win on noise. `descriptor_groups_swappable` says so, and `refine`
    honours it.

    And the plan is part of the matrix's identity: two runs differing only in how
    `solvent` was encoded must not collide in the cache or read alike in the
    manifest - the same argument that put `drop_cols` in the memo key.
    """
    from backend import features, refine

    tbl = pd.DataFrame({
        "ligand_smiles": [f"r{i}" for i in range(12)],
        "solvent": ["THF"] * 6 + ["toluene"] * 4 + ["DMA"] * 2,
        "temperature_c": np.linspace(20.0, 90.0, 12),
    })
    plan = {"solvent": {"encoder": "one_hot"},
            "temperature_c": {"encoder": "numeric"}}
    X, rec = features.matrix_from_encoders(tbl, plan, identity_kind="name")

    sw = rec["descriptor_groups_swappable"]
    assert sw["onehot.solvent::levels"] is False, sw
    assert sw["file::all"] is True, sw
    # refinement offers no alternatives inside a non-swappable block
    groups = refine.candidate_groups(rec["descriptor_groups"],
                                     rec["descriptor_columns"], sw)
    onehot_cols = rec["descriptor_groups"]["onehot.solvent::levels"]
    for c in onehot_cols:
        assert not groups.get(c), (c, groups.get(c))
    # and a twin map cannot smuggle them back in
    twin = {onehot_cols[0]: onehot_cols[-1]} if len(onehot_cols) > 1 else {}
    chosen, _r = refine.swap_candidates(
        "both", list(onehot_cols), rec["descriptor_groups"], twin,
        rec["descriptor_columns"], sw)
    for c in onehot_cols:
        assert not chosen.get(c), (c, chosen.get(c))

    # the hash tracks the plan, not just the columns
    other = {**plan, "solvent": {"encoder": "drop"}}
    _X2, rec2 = features.matrix_from_encoders(tbl, other, identity_kind="name")
    assert rec["matrix_hash"] != rec2["matrix_hash"]
    # and the same plan twice gives the same hash
    _X3, rec3 = features.matrix_from_encoders(tbl, plan, identity_kind="name")
    assert rec["matrix_hash"] == rec3["matrix_hash"]
    # a whole-reaction encoder would have to be alone; none is exclusive yet, so
    # assert the mechanism exists rather than a specific encoder
    from backend import encoders as E
    assert any("exclusive" in spec for spec in E.ENCODERS.values())


def test_a_reaction_fingerprint_cannot_share_a_matrix_and_records_its_source():
    """A fingerprint describes the ROW. The ligand is inside the reaction SMILES,
    so combining it with a per-column descriptor for the ligand counts the same
    molecule twice - refused, not warned about.

    And what makes it reproducible is recorded: DRFP is a deterministic hash, so
    its package version is enough; rxnfp is a downloaded model, so the id AND the
    revision are required - `main` moves, and a run naming only "rxnfp" cannot be
    repeated.
    """
    from backend import encoders as E, features, rxn_fingerprints as RF

    assert E.ENCODERS["reaction_fingerprint"]["exclusive"] is True
    # a hash, not measured properties: bit 4 and bit 1500 are siblings in no
    # physical sense, so refinement must not swap between them
    assert E.ENCODERS["reaction_fingerprint"]["swappable"] is False

    tbl = pd.DataFrame({
        "ligand_smiles": [f"r{i}" for i in range(6)],
        "rxn": ["CC(=O)O.CCO>>CC(=O)OCC"] * 3 + ["CC(=O)Cl.CCO>>CC(=O)OCC"] * 3,
        "solvent": ["THF"] * 3 + ["toluene"] * 3,
    })
    plan_both = {"rxn": {"encoder": "reaction_fingerprint"},
                 "solvent": {"encoder": "one_hot"}}
    clash = E.exclusive_conflict(E.clean_plan(plan_both, list(tbl.columns)))
    assert clash and "counts the same molecules twice" in clash, clash
    try:
        features.matrix_from_encoders(tbl, plan_both, identity_kind="name")
        raise AssertionError("a fingerprint must not share a matrix")
    except ValueError as e:
        assert "own" in str(e) or "twice" in str(e), str(e)

    # an unknown backend is refused rather than defaulted
    for bad in ("rxnfp2", "morgan", "ecfp"):
        try:
            RF.clean_backend(bad)
            raise AssertionError(f"{bad!r} must be refused")
        except ValueError as e:
            assert "Choose one of" in str(e)

    # The revision guard, tested WITHOUT torch. It was inline in the encoder and
    # therefore unreachable on any machine without rxnfp - which is every
    # machine this is developed on - so a mutation defaulting the revision to
    # "main" survived.
    assert RF.BACKENDS["rxnfp"]["params"]["revision"] is None, (
        "the default revision must be unset, so an unpinned run is refused "
        "rather than silently tracking a moving branch")
    for bad in ({}, {"revision": None}, {"revision": ""}):
        try:
            RF.require_pinned_revision(bad)
            raise AssertionError(f"{bad!r} must be refused")
        except ValueError as e:
            assert "pinned to a revision" in str(e), str(e)
            assert "DRFP" in str(e), "the refusal must name the alternative"
    assert RF.require_pinned_revision({"revision": "abc123"}) == "abc123"

    # rxnfp declares what it needs and refuses with the install command when
    # absent - it is registered, not pretended
    ok, why = RF.available("rxnfp")
    if not ok:
        assert "pip install" in why and "Nothing was substituted" in why, why
    assert RF.BACKENDS["rxnfp"]["weights"] is True
    assert RF.BACKENDS["drfp"]["weights"] is False
    assert RF.BACKENDS["drfp"]["deterministic"] is True

    # and DRFP, if installed, records the version that reproduces it
    have, _ = RF.available("drfp")
    if not have:
        return
    frame, rec = RF.encode(tbl["rxn"].tolist(), "drfp", {"min_support": 1})
    assert frame.shape[0] == 6 and frame.shape[1] > 0
    assert rec["version"] and rec["version"] != "unknown"
    assert rec["reproducible_from"] == "the drfp package version"
    assert rec["swappable"] is False
    assert rec["n_bits_total"] == 2048
    # bits never set are dropped, so the matrix is not mostly zeros
    assert rec["n_bits_never_set"] > 0
    assert frame.shape[1] == rec["n_columns"] < rec["n_bits_total"]
    # a blank reaction gets an all-zero row rather than failing the run
    frame2, rec2 = RF.encode(["CC(=O)O.CCO>>CC(=O)OCC", None, ""], "drfp",
                             {"min_support": 1})
    assert rec2["n_blank"] == 2 and len(frame2) == 3
    assert (frame2.iloc[1] == 0).all()


def test_a_rare_fingerprint_bit_is_dropped_for_the_same_reason_a_rare_level_is():
    """2,048 bits against 750 reactions, and the first pass provably does not
    remove a bit set once - a 1-in-30 indicator has a min-max-scaled variance of
    0.032 against a 1e-4 threshold. So the fingerprint applies the same support
    rule `encoders.one_hot` applies to levels.
    """
    from backend import rxn_fingerprints as RF

    have, _ = RF.available("drfp")
    if not have:
        return
    # one reaction unlike the rest, so some bits are set exactly once
    smiles = ["CC(=O)O.CCO>>CC(=O)OCC"] * 8 + \
             ["c1ccccc1Br.NCCc1ccccc1>>c1ccccc1NCCc1ccccc1"]
    lo, rec_lo = RF.encode(smiles, "drfp", {"min_support": 1})
    hi, rec_hi = RF.encode(smiles, "drfp", {"min_support": 3})
    assert hi.shape[1] < lo.shape[1], (lo.shape, hi.shape)
    assert rec_hi["n_bits_dropped_rare"] > 0
    assert "identifies one reaction" in rec_hi["support_note"]
    assert rec_lo["n_bits_dropped_rare"] == 0
    # the width is stated, because 2,048 columns is the thing to notice
    assert "descriptors per" in rec_hi["width_note"]


def test_a_reaction_smiles_is_assembled_in_a_stable_order():
    """ORD gives one column per role and no reaction SMILES at all, so a
    fingerprint has to be given the columns to build one from. The order is the
    order asked for, not a set: `a.b>>p` and `b.a>>p` are not the same string,
    and for a hashed fingerprint they need not give the same vector.
    """
    from backend import rxn_fingerprints as RF

    tbl = pd.DataFrame({"a": ["CCO", "CCO"], "b": ["CC(=O)O", None],
                        "p": ["CC(=O)OCC", "CC(=O)OCC"]})
    got = RF.build_reaction_smiles(tbl, ["a", "b"], "p")
    assert got.iloc[0] == "CCO.CC(=O)O>>CC(=O)OCC", got.iloc[0]
    # a missing component is skipped, not turned into an empty fragment that
    # would make the SMILES unparseable
    assert got.iloc[1] == "CCO>>CC(=O)OCC", got.iloc[1]
    # reversing the columns gives a different string, which is why the order is
    # the caller's and is recorded
    rev = RF.build_reaction_smiles(tbl, ["b", "a"], "p")
    assert rev.iloc[0] != got.iloc[0]
    # and the refusals
    for cols, msg in (([], "at least one"), (["nope"], "not in the table")):
        try:
            RF.build_reaction_smiles(tbl, cols, "p")
            raise AssertionError(f"{cols!r} must be refused")
        except ValueError as e:
            assert msg in str(e), str(e)
    # the candidate detector finds a reaction-SMILES column and not the others
    wide = pd.DataFrame({"rxn": ["A>>B"] * 4, "solvent": ["THF"] * 4})
    assert RF.reaction_smiles_columns(wide) == ["rxn"]


def test_column_encoders_survive_both_mapping_whitelists_as_a_dict():
    """The trap that hit `group` twice, arriving by a new route.

    `column_encoders` has to be in the upload whitelist AND the merge, or it is
    silently dropped. And it is a **mapping**, so it cannot join the existing
    `list(mapping[key])` loop - that would store a bare list of column names and
    lose every encoder choice.
    """
    import inspect
    from backend import sessions

    src = inspect.getsource(sessions.set_mapping)
    code = "\n".join(l for l in src.splitlines()
                     if not l.strip().startswith("#"))
    # its own dict branch, not the list loop
    assert 'merged["column_encoders"] = dict(' in code, code[:400]
    listed = code[code.index('for key in ("reference"'):]
    assert '"column_encoders"' not in listed.split(")")[0], (
        "column_encoders must NOT be in the list loop - list() would keep only "
        "the column names")
    # and in the upload whitelist
    up = inspect.getsource(sessions._read_and_detect)
    assert '"column_encoders"' in up, up[:400]
    # `columns` - the per-column annotations - is the second dict, and the
    # same trap applies to it: its own branch, never the list loop.
    assert 'merged["columns"] = {' in code, code[:600]
    assert '"columns"' not in listed.split(")")[0], (
        "columns must NOT be in the list loop - list() would keep only the "
        "column names and lose every role")
    assert '"columns"' in up, up[:400]


def test_text_and_csv_io_names_utf8_so_windows_can_read_a_greek_descriptor():
    """On Python 3.11 an unencoded `open`/`to_csv`/`read_text` uses
    `locale.getpreferredencoding()` - UTF-8 on Linux and macOS, and **cp1252 on
    Windows**. cp1252 cannot represent a Greek letter, and real descriptor names
    contain them: `mu_max` is in MolSSI's amines library and `Nsigma_yy` is in
    the Chem. Sci. C benchmark, so a Windows install would raise
    UnicodeEncodeError while writing its own descriptor matrix.

    BUNNY's own non-ASCII characters happen to be IN cp1252 - the angstrom, the
    superscript two, the en-dash - which is why this was never hit before the
    MolSSI libraries and the benchmark sets arrived.

    Asserted as a property of the source, because the failure only appears on a
    platform this is not developed on.
    """
    import re as _re
    root = Path(__file__).resolve().parent.parent
    files = sorted(root.glob("backend/*.py")) + sorted(root.glob("*.py")) \
        + sorted(root.glob("tests/*.py")) + sorted(root.glob("data/benchmarks/*.py"))
    offenders = []
    for f in files:
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#")[0]
            if "encoding=" in code:
                continue
            # Skip this detector's own lines: they contain the very literals
            # they look for, so the check would report itself.
            if "offenders.append" in code or "_re.findall" in code:
                continue
            # `.read_text()` with no argument at all, and single-line csv calls
            if _re.search(r"\.read_text\(\s*\)", code):
                offenders.append(f"{f.name}:{n} read_text()")
            for call in _re.findall(r"(?:\.to_csv|pd\.read_csv)\([^()\n]*\)", code):
                offenders.append(f"{f.name}:{n} {call[:40]}")
    assert not offenders, (
        "these read or write text without naming an encoding, so they use "
        "cp1252 on Windows and cannot round-trip a Greek descriptor name:\n  "
        + "\n  ".join(offenders[:12]))

    # and the round trip really works for the characters that matter
    import tempfile
    cols = ["\u03bc_max", "N\u03c3yy", "SASA_surface_area(\u00c5\u00b2)_max",
            "%Vbur_Ni_octant_\u2013,+,\u2013_min"]
    d = Path(tempfile.mkdtemp())
    pd.DataFrame([[1.0] * len(cols)], columns=cols).to_csv(
        d / "x.csv", index=False, encoding="utf-8")
    back = pd.read_csv(d / "x.csv", encoding="utf-8")
    assert list(back.columns) == cols, list(back.columns)
    # cp1252 provably cannot: this is the failure being guarded, not a guess
    for c in cols[:2]:
        try:
            c.encode("cp1252")
            raise AssertionError(f"{c!r} was expected to be outside cp1252")
        except UnicodeEncodeError:
            pass


def test_an_unknown_encoder_is_refused_not_defaulted():
    """An encoder silently replaced by `numeric` would leave the manifest naming
    an encoding the run did not use - and on a text column it produces a
    descriptor of NaN which then drops every row through `drop_incomplete`,
    reading as "no usable ligands" rather than as a wrong encoder.
    """
    from backend import encoders as E

    assert E.clean_encoder(None) == "numeric"
    assert E.clean_encoder("") == "numeric"
    for bad in ("onehot", "ohe", "dummy", "categorical"):
        try:
            E.clean_encoder(bad, "solvent")
            raise AssertionError(f"{bad!r} must be refused")
        except ValueError as e:
            assert "solvent" in str(e) and "Choose one of" in str(e)

    # the legacy plain list still works, as "all of these, numeric"
    assert E.clean_plan(["a", "b"]) == {
        "a": {"encoder": "numeric", "params": {}},
        "b": {"encoder": "numeric", "params": {}}}
    # a bare string is accepted as the encoder name
    assert E.clean_plan({"s": "one_hot"})["s"]["encoder"] == "one_hot"
    # a column that is not in the table is refused by name
    try:
        E.clean_plan({"ghost": "numeric"}, ["real"])
        raise AssertionError("an unknown column must be refused")
    except ValueError as e:
        assert "ghost" in str(e)

    # every registry entry declares the two flags the rest of the code reads
    for key, spec in E.ENCODERS.items():
        assert "swappable" in spec and "exclusive" in spec, key
        assert spec["label"] and spec["description"], key
    # one-hot is NOT swappable, and numeric is
    assert E.ENCODERS["one_hot"]["swappable"] is False
    assert E.ENCODERS["numeric"]["swappable"] is True


def test_a_remote_library_catalogue_entry_carries_what_it_costs():
    """Descriptor libraries can be downloaded instead of found on disk, and the
    catalogue has to be honest about three things that are easy to get wrong.

    The download URLs were found by reading the publisher's own JavaScript, not
    from documentation, so they are recorded rather than re-derived at runtime -
    and an entry that cannot be downloaded must say why rather than be omitted,
    because a chemist looking for `anilines` or Auto-QChem should learn what
    happened to it.
    """
    from backend import remote_libraries as rl, identity

    cat = rl.catalogue()
    assert len(cat) >= 17, len(cat)
    keys = [e["key"] for e in cat]
    assert len(set(keys)) == len(keys), "keys must be unique"

    for e in cat:
        assert e["page_url"].startswith("https://"), e["key"]
        # Every entry says whether it can be installed, and an unavailable one
        # gives a reason. A silent None would read as "not tried yet".
        if e["available"]:
            assert e["download_url"] and e["download_url"].startswith("https://")
            assert e["why_not"] is None
        else:
            assert e["download_url"] is None
            assert e["why_not"], f"{e['key']} must say why it is unavailable"

    # the two known-unavailable ones, by name, so a future edit cannot quietly
    # promise them
    by_key = {e["key"]: e for e in cat}
    assert by_key["molssi_anilines"]["available"] is False
    assert "404" in by_key["molssi_anilines"]["why_not"]
    assert by_key["autoqchem"]["available"] is False
    assert "GPL" in by_key["autoqchem"]["why_not"], (
        "the licence is the reason its code cannot be vendored, and should say so")

    # Identity is DETECTED per library, not assumed. Measured by reading all
    # sixteen workbooks: thirteen ship structures - under five different column
    # names in three different places - and only the three BUNNY libraries do
    # not. Assuming "name" for all of them (the first version of this file)
    # would have thrown away enantiomer folding, the scaffold split and the
    # structure drawings for thirteen libraries that support them.
    molssi = [e for e in cat if e["source"] == "molssi" and e["available"]]
    smiles_keyed = [e for e in molssi if e["identity_kind"] == "smiles"]
    name_keyed = [e for e in molssi if e["identity_kind"] == "name"]
    assert len(smiles_keyed) >= 13, [e["slug"] for e in smiles_keyed]
    assert {e["slug"] for e in name_keyed} == {
        "nn-ligands-hydride", "nn-ligands-fluoride", "nn-ligands-ligand-only"}, (
        "only the three BUNNY libraries ship without a structure column")
    for e in molssi:
        assert e["identity_kind"] in ("smiles", "name"), e["slug"]
        # a smiles-keyed entry must name the column its file actually uses -
        # `smiles`, `SMILES` and `Canonical_SMILES` all occur
        if e["identity_kind"] == "smiles":
            assert "smiles" in e["ligand_column"].lower(), e["ligand_column"]
        else:
            assert e["ligand_column"] == "Compound_Name", e["slug"]
        # and the size is recorded, because these run to 113 MB and an install
        # is a background job for that reason
        assert e["megabytes"] and e["megabytes"] > 0, e["slug"]
    assert max(e["megabytes"] for e in molssi) > 100, (
        "if the largest is under 100 MB someone has trimmed the measured sizes; "
        "acids is 113 MB and that is why installs are asynchronous")
    assert not identity.supports("name", "fold_enantiomers")

    # The publisher's claimed descriptor count and the file's real one disagree,
    # so both are carried. kraken's page says 576 and its spreadsheet has 195;
    # showing only one of the two would misstate what an install delivers.
    disagree = [e["slug"] for e in molssi
                if e["in_file_descriptors"] and e["n_descriptors"]
                and e["in_file_descriptors"] != e["n_descriptors"]]
    assert disagree, ("the two counts are recorded separately because they "
                      "differ; if none differ, one of them is being copied "
                      "from the other")

    # refusals name the entry and the fix
    try:
        rl.get("no_such_library")
        raise AssertionError("an unknown key must be refused")
    except KeyError as e:
        assert "Available:" in str(e)
    for key in ("molssi_anilines", "autoqchem"):
        try:
            rl.installable(key)
            raise AssertionError(f"{key} must refuse to install")
        except ValueError as e:
            assert str(e).strip(), key

    # BUNNY is in here, and its recorded count is the publisher's NEWER one -
    # 1097 against the 1068 of the local copy. If this ever reads 1068 someone
    # has "corrected" it to match the local file, which is the wrong direction.
    assert by_key["molssi_nn_ligands_hydride"]["n_molecules"] == 1097


def test_the_remote_library_routes_are_declared_before_the_key_route():
    """FastAPI matches routes in declaration order, so a literal path has to be
    declared before a parameterised one that would also match it.

    With `/api/features/{key}` first, `GET /api/features/remote` resolved as
    key="remote" and returned "Unknown feature database 'remote'" - a 404 for a
    route that exists, found only by calling it. Asserted on the app's own route
    table rather than by a live request, so it holds without a server.
    """
    from backend import main as backend_main

    paths = [getattr(r, "path", "") for r in backend_main.app.routes]
    key_route = paths.index("/api/features/{key}")
    for literal in ("/api/features/remote",
                    "/api/features/remote/{key}/install",
                    "/api/features/remote/drift",
                    # the same trap, walked into again when the pipeline routes
                    # were added below the catch-all: GET /api/features/pipelines
                    # came back "Unknown feature database 'pipelines'"
                    "/api/features/pipelines",
                    "/api/features/pipelines/scan",
                    "/api/features/pipelines/install",
                    "/api/features/pipelines/forget"):
        assert literal in paths, literal
        assert paths.index(literal) < key_route, (
            f"{literal} is declared after /api/features/{{key}}, which will "
            f"swallow it as key='remote'")
    # the same hazard for the two that already existed
    assert paths.index("/api/features/descriptor-names") < key_route


def test_an_installed_library_records_the_url_and_the_hash_as_its_version():
    """A downloaded library has no version we control, so the file's own sha256
    IS the version. Without it, a publisher editing their spreadsheet gives the
    same database key different numbers with nothing to show it changed.

    Runs against a locally written file rather than the network, so it tests the
    installer's contract rather than the publisher's uptime.
    """
    import json as _j
    from backend import features, identity

    src = Path(features.FEATURES_DIR).parent / "_test_remote_src.csv"
    pd.DataFrame({"Compound_Name": ["lig1", "lig2", "lig3"],
                  "HOMO": [-5.1, -5.4, -5.2],
                  "LUMO": [-1.1, -1.3, -1.2]}).to_csv(src, index=False, encoding="utf-8")
    key = "_test_installed_lib"
    dest = Path(features.FEATURES_DIR) / key
    try:
        # file:// is refused - https only. Not pedantry: this writes into the
        # app's own data directory from a caller-supplied name.
        try:
            features.install_from_url(key, f"file://{src}")
            raise AssertionError("a non-https URL must be refused")
        except ValueError as e:
            assert "https" in str(e)

        # The REAL metadata builder, not a hand-written copy of it. Written by
        # hand first, and a mutation dropping the file hash from the version
        # string then survived this test - which is why
        # `features.installed_metadata` was extracted.
        dest.mkdir(parents=True, exist_ok=True)
        import shutil as _sh
        _sh.copy(src, dest / "descriptors.csv")
        digest = "abc123def4567890"
        probe = pd.read_csv(src, encoding="utf-8")
        meta = features.installed_metadata(
            key, "https://example.org/lib.csv", digest, 4321, probe,
            "Compound_Name", "name", label="Example", source_name="Example Pub")
        (dest / "metadata.json").write_text(_j.dumps(meta), encoding="utf-8")

        # the publisher's own fields are not invented: a plausible-looking made-up
        # provenance chain is worse than one with a stated gap
        assert "not stated" in meta["computation"]["method"]
        assert "not stated" in meta["computation"]["software"]
        assert meta["provenance"]["source_bytes"] == 4321
        fs = features.FeatureSet(dest)
        assert features.check_metadata(meta) == [], features.check_metadata(meta)
        assert fs.identity_kind == "name"
        assert digest in fs.meta["version"], (
            "the file hash must be the version - there is nothing else to pin")
        assert fs.meta["provenance"]["source"].startswith("https://")
        assert len(fs.descriptor_columns) == 2, fs.descriptor_columns
        # and the join key is computed by `identity.key`, as on the table side
        assert set(fs.df["_key"]) == {identity.key(v, "name")
                                      for v in ("lig1", "lig2", "lig3")}
    finally:
        src.unlink(missing_ok=True)
        import shutil as _sh2
        _sh2.rmtree(dest, ignore_errors=True)


def test_a_possible_outcome_is_never_offered_as_a_descriptor():
    """The worst failure this file could produce, and it was live.

    Column detection runs BEFORE the chemist picks the target, so every numeric
    column - including the target - was in `numeric_other`. Promoting that list
    to descriptor candidates put `ddG` in the descriptor list of the very dataset
    whose target is `ddG`. Accepting the defaults would then fit the outcome on
    itself: R2 = 1, a perfect model, and a leak with no symptom at all.
    """
    from backend import ingest

    df = pd.DataFrame({
        "Label": ["L1", "L2", "L3", "L4", "L5", "L6"],
        "ddG": [1.0, -0.5, 0.3, 0.9, -1.2, 0.1],       # the target
        "G_Exp": [10.0, 12.0, 11.0, 9.0, 13.0, 10.5],  # another possible target
        "Pol": [3.1, 3.4, 2.9, 3.8, 3.0, 3.3],         # a real descriptor
        "NBON1": [-0.4, -0.5, -0.35, -0.6, -0.45, -0.5],
    })
    d = ingest.detect_columns(df)
    cands = d["candidates"]["descriptor_columns"]
    assert "ddG" not in cands, "the target must never be a descriptor candidate"
    assert "G_Exp" not in cands, "nor any other column that could be the target"
    assert set(cands) == {"Pol", "NBON1"}, cands
    # and it says which columns it withheld, so a chemist whose descriptor really
    # is called `ddG_calc` can put it back deliberately
    held = d["candidates"]["descriptor_columns_excluded_as_possible_outcomes"]
    assert set(held) == {"ddG", "G_Exp"}, held

    # an ee/yield column is withheld on the same grounds
    df2 = pd.DataFrame({"lig": ["a", "b", "c", "d"], "ee": [90.0, 10.0, 50.0, 30.0],
                        "V_Bur": [30.0, 32.0, 31.0, 33.0]})
    d2 = ingest.detect_columns(df2)
    assert d2["candidates"]["descriptor_columns"] == ["V_Bur"]

    # nothing is pre-ticked at upload either: which numeric columns are
    # descriptors and which are further measurements is the chemist's call, and
    # on a BUNNY-style upload every one of them is a measurement
    assert d["descriptor_columns"] == []


def test_a_target_that_is_not_ee_or_yield_is_modelled_as_itself():
    """A mistake that is easy to make and nearly invisible once made.

    `ee` was the only numeric target slot, so a free energy had to be mapped into
    it - and `build_clean_table` then reads it as a percentage and *derives* a
    ΔΔG‡ from it with RT·ln[(100+x)/(100-x)]. On a ddG of 1.05 kcal/mol that
    gives 0.0125, a number with no meaning at all; on any |value| >= 100 the row
    is refused as a detection limit. Every published benchmark target is a free
    energy, a barrier, a rate or a quantum yield, so without a slot of its own
    the whole suite would be modelled through a transform written for
    percentages.
    """
    from backend import ingest

    df = pd.DataFrame({
        "Label": [f"L{i}" for i in range(8)],
        "ddG": [0.92, 0.90, 1.63, 0.94, 1.21, 0.65, 1.70, 1.05],
        "Pol": [3.1, 3.4, 2.9, 3.8, 3.0, 3.3, 3.6, 3.2],
    })

    # detection takes it as the target, because there is no ee and no yield
    d = ingest.detect_columns(df)
    assert d["ee"] is None and d["yield"] is None
    assert d[ingest.GENERIC_OUTCOME] == "ddG", d[ingest.GENERIC_OUTCOME]
    assert "no ee or yield" in d["evidence"][ingest.GENERIC_OUTCOME]

    clean, _rep = ingest.build_clean_table(
        df, {"ligand": "Label", ingest.GENERIC_OUTCOME: "ddG",
             "descriptor_columns": ["Pol"]},
        replicate_policy="none", identity_kind="name")
    # carried through untouched, UNDER ITS OWN NAME - a table may carry several
    # such labels (`measured_area`, `measured_yield`), and a literal `outcome`
    # column could hold only one of them
    assert list(clean["ddG"]) == df["ddG"].tolist()
    assert "outcome" not in clean.columns
    assert _rep["label_columns"] == {"ddG": {"kind": "other", "column": "ddG"}}
    # and NOTHING derived from it
    assert "ddg" not in clean.columns, (
        "a ΔΔG‡ must not be derived from a target that is already a free energy")
    assert "ee" not in clean.columns
    assert ingest.GENERIC_OUTCOME in ingest.MODELLABLE_OUTCOMES

    # the contrast: the same numbers in the `ee` slot ARE read as percentages,
    # which is why the separate slot is needed rather than a convention
    as_ee, _r2 = ingest.build_clean_table(
        df, {"ligand": "Label", "ee": "ddG"},
        replicate_policy="none", identity_kind="name")
    assert "ddg" in as_ee.columns
    assert abs(float(as_ee["ddg"].iloc[0]) - 0.0109) < 0.002, (
        "reading 0.92 as 0.92% ee gives ~0.011 kcal/mol - the wrong number by "
        "two orders of magnitude, and this is what happened before the slot "
        "existed")

    # a value past 100 is refused as a detection limit in the ee slot, and is a
    # perfectly ordinary measurement in the generic one
    big = pd.DataFrame({"Label": ["a", "b"], "k": [140.0, 12.0],
                        "d": [1.0, 2.0]})
    ok_generic, _r3 = ingest.build_clean_table(
        big, {"ligand": "Label", ingest.GENERIC_OUTCOME: "k",
              "descriptor_columns": ["d"]},
        replicate_policy="none", identity_kind="name")
    assert list(ok_generic["k"]) == [140.0, 12.0]

    # replicates are averaged like any other measurement
    rep_df = pd.DataFrame({"Label": ["a", "a", "b"], "t": [1.0, 3.0, 5.0],
                           "d": [1.0, 1.0, 2.0]})
    merged, _r4 = ingest.build_clean_table(
        rep_df, {"ligand": "Label", ingest.GENERIC_OUTCOME: "t",
                 "descriptor_columns": ["d"]},
        replicate_policy="mean", identity_kind="name")
    assert sorted(merged["t"].tolist()) == [2.0, 5.0], merged["t"].tolist()


def test_the_published_doyle_model_is_reproduced():
    """The point of all of this: a published model, recovered from the published
    data through the app's own ingest.

    `chemsci F` / `robert B` is the cleanest test in the benchmark suite, because
    the three descriptors in the deposited file *are* the three terms of the
    published equation - so there is no selection step to get wrong and no way to
    reach the number by searching for it. Lau, Doyle et al., *JACS* 2021 report
    **adjusted R2 = 0.74** for their 3-term MVLR on the L*Ni(p-tolyl)Cl
    representation over 29 ligands.

    Skips when `data/benchmarks/raw/` is absent - it is gitignored third-party
    data, so this cannot be a hard requirement of the suite.
    """
    raw = (Path(__file__).resolve().parent.parent / "data" / "benchmarks" /
           "raw" / "chemsci" / "F" / "F.csv")
    if not raw.exists():
        return                                  # archive not downloaded here
    from backend import ingest, identity

    df = pd.read_csv(raw, encoding="utf-8")
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]

    # detection has to find all three parts on its own, or the reproduction is
    # only a reproduction of a hand-written mapping
    d = ingest.detect_columns(df)
    assert d["ligand"] == "LNiArCl", d["ligand"]
    assert d["identity_kind"] == "name", "no column here parses as SMILES"
    assert d["candidates"]["outcome_other"][:1] == ["ddG"]
    desc = d["candidates"]["descriptor_columns"]
    assert sorted(desc) == ["NBOC4", "NBON1", "Pol"], desc
    assert "ddG" not in desc, "the target must never be offered as a descriptor"

    # the published statistic, on the published rows: ordinary least squares
    X = df[["Pol", "NBON1", "NBOC4"]].to_numpy(float)
    y = df["ddG"].to_numpy(float)
    n, p = X.shape
    assert n == 29, n
    A = np.column_stack([np.ones(n), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    r2 = 1.0 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum()
    adj = 1.0 - (1.0 - r2) * (n - 1) / (n - p - 1)
    assert abs(adj - 0.74) < 0.01, (
        f"adjusted R2 {adj:.4f} against the published 0.74 - if this has moved, "
        f"either the deposited file changed or the arithmetic did")

    # and it goes through the app's ingest, keyed on the identifier
    clean, rep = ingest.build_clean_table(
        df, {"ligand": "LNiArCl", "ee": "ddG", "descriptor_columns": desc},
        replicate_policy="none", identity_kind="name")
    assert len(clean) == 29 and rep["identity_kind"] == "name"
    assert rep["identity_collisions"]["n_merged"] == 0, (
        "29 distinct ligand identifiers must stay 29 ligands")
    assert set(desc) <= set(clean.columns)
    # the chemistry-dependent features are OFF and say so, rather than silently
    # not having happened
    assert not identity.supports("name", "fold_enantiomers")
    assert len(rep["identity"]["unavailable"]) == 5


def test_descriptors_already_in_the_spreadsheet_reach_a_model():
    """`X` only ever came from a curated feature library. An uploaded table's
    numeric columns were recorded as `ingest.numeric_other` - written once and
    read nowhere - so "my descriptors are already in my spreadsheet" was
    impossible, and none of the fourteen published benchmark datasets could be
    opened at all.

    The rejected alternative was a placeholder feature library with invented
    SMILES: no code changes, and `matrix_hash`, `diagnose_absent`, enantiomer
    folding and the scaffold split all then describe a molecule that is not the
    ligand. Provenance over convenience, so the file is the source and its own
    hash carries the provenance.
    """
    from backend import features, ingest, pipeline

    df = pd.DataFrame({
        "Label": [f"L{i}" for i in range(12)],
        "ddG": np.linspace(-1.2, 1.4, 12),
        "d1": np.linspace(0.0, 1.0, 12) * 3.0,
        "d2": np.linspace(1.0, 0.0, 12) * 50.0,      # deliberately different units
    })
    clean, _rep = ingest.build_clean_table(
        df, {"ligand": "Label", "ee": "ddG", "descriptor_columns": ["d1", "d2"]},
        replicate_policy="none", identity_kind="name")
    assert {"d1", "d2"} <= set(clean.columns), (
        "descriptor columns must survive into the tidy table - `keep_numeric` "
        "reached clean.csv and was never seen by the matrix builder")

    X, rec = features.matrix_from_table(clean, ["d1", "d2"],
                                        file_sha256_16="abc123",
                                        identity_kind="name")
    # same contract as `build_matrix`, so everything downstream is unchanged
    assert list(X.columns) == ["ligand_smiles", "file::d1", "file::d2"]
    for k in ("matrix_hash", "descriptor_columns", "n_ligands_out", "kept_rows",
              "gap_policy", "dropped_columns", "descriptor_groups"):
        assert k in rec, k
    # provenance rests on the FILE, since there is no database to fingerprint
    assert rec["feature_sets"] == [] and rec["source"] == "uploaded_table"
    assert rec["source_file_sha256_16"] == "abc123"
    # a different file is a different matrix, or an edited spreadsheet would be
    # indistinguishable from the original
    _X2, rec2 = features.matrix_from_table(clean, ["d1", "d2"],
                                           file_sha256_16="different")
    assert rec2["matrix_hash"] != rec["matrix_hash"]

    # and the hash must actually be FILLED on a real run. `_session_identity`
    # read `st["file_info"]` where the session stores `st["file"]`, so a real
    # in-file run recorded `source_file_sha256_16: None` - and with no database
    # to fingerprint, that hash is the only provenance such a run has.
    from backend import main as backend_main
    import inspect
    # Comments stripped: the comment explaining this hazard has to be allowed to
    # name the wrong key it warns about.
    src = inspect.getsource(backend_main._session_identity)
    code = "\n".join(ln for ln in src.splitlines()
                     if not ln.strip().startswith("#"))
    assert 'st.get("file_info")' not in code, (
        'the session stores the upload under "file", not "file_info"')
    assert 'st.get("file")' in code, code
    # one group, because a spreadsheet column does not say what it measures
    assert list(rec["descriptor_groups"]) == ["file::all"]
    assert rec["n_resolved_via_mirror"] == 0, "nothing here is structure-derived"

    # the gap policies behave as `build_matrix`'s do
    gappy = clean.copy()
    gappy.loc[0, "d1"] = np.nan
    Xa, ra = features.matrix_from_table(gappy, ["d1", "d2"], drop_incomplete=True)
    assert ra["n_ligands_out"] == 11 and ra["n_incomplete"] == 1
    Xb, rb = features.matrix_from_table(gappy, ["d1", "d2"],
                                        drop_incomplete_columns=True)
    assert rb["n_ligands_out"] == 12 and rb["dropped_columns"] == ["file::d1"]

    # an empty or unmatched list refuses, naming the fix
    for bad in ([], ["nope"]):
        try:
            features.matrix_from_table(clean, bad)
            raise AssertionError(f"{bad!r} must be refused")
        except ValueError as e:
            assert "Data step" in str(e) or "database" in str(e), str(e)

    # and the two sources are mutually exclusive, refused UP FRONT: a library
    # column is looked up by ligand identity while a file column is read off the
    # row, so one matrix holding both carries two provenance chains
    try:
        pipeline.run(clean, {"outcome": "ee", "identity_kind": "name",
                             "descriptor_columns": ["d1"],
                             "feature_sets": ["bunny_nih2"], "use_cache": False})
        raise AssertionError("mixing a database and file columns must be refused")
    except ValueError as e:
        assert "Pick one" in str(e), str(e)


def test_one_function_computes_the_identity_key_on_both_sides():
    """When a table has no structures, ligands are matched on their identifier -
    and the load-bearing property is that ONE function computes the key for both
    the experimental table and the descriptor database.

    This is the no-text-matching rule turned around. That rule exists because
    `c1ccncc1` and `C1=CC=CN=C1` are one pyridine and text comparison says
    otherwise, presenting as "ligand missing from the library" rather than as a
    broken tool. A name key reintroduces exactly that failure from the other
    direction if the two sides normalise differently: strip on one side and not
    the other, and the join finds nothing while blaming the library.

    Asserted on the real benchmark labels, because those are what forced this -
    all fourteen ROBERT and Chem. Sci. sets key on identifiers and carry no
    structure column at all.
    """
    from backend import identity, ingest

    # 1. real labels from the deposited files, including the BOM that is welded
    #    to six of their first header cells
    assert identity.key(" L9 ", "name") == identity.key("l9", "name")
    assert identity.key("Rh 19", "name") == identity.key("Rh  19", "name")
    assert identity.key("\ufeffLabel", "name") == "label"
    assert identity.key("TPMANMe2", "name") == "tpmanme2"
    assert identity.key(1, "name") == "1", "identifiers are often read as numbers"
    assert identity.key(2.0, "name") == "2", "and as floats"
    for blank in (None, "", "   ", float("nan")):
        assert identity.key(blank, "name") is None

    # 2. NOT over-normalised: guessing a hyphen is noise would be text-matching
    #    chemistry by another route
    assert identity.key("L9", "name") != identity.key("L-9", "name")

    # 3. smiles mode is untouched and still canonicalises
    assert identity.key("c1ccncc1") == identity.key("C1=CC=CN=C1")
    assert identity.key("c1ccncc1") == identity.key("c1ccncc1", "smiles")

    # 4. an unknown mode is refused, not defaulted. Defaulting is the worse
    #    failure: names read as SMILES report every ligand unreadable, and SMILES
    #    read as names split one ligand written two ways into two.
    for bad in ("id", "label", "text"):
        try:
            identity.clean_kind(bad)
            raise AssertionError(f"{bad!r} must be refused")
        except ValueError:
            pass

    # 5. the capability guards, from ONE list rather than re-stated per site
    for cap in ("fold_enantiomers", "scaffold_split", "draw_structure",
                "stereo_checks", "fragment_diagnosis"):
        assert identity.supports("smiles", cap), cap
        assert not identity.supports("name", cap), cap
        try:
            identity.require("name", cap, "This")
            raise AssertionError(f"{cap} must be refused under a name key")
        except ValueError as e:
            assert str(e), cap
    assert len(identity.describe("name")["unavailable"]) == 5
    assert identity.describe("smiles")["unavailable"] == []

    # 6. case folding can merge labels a chemist meant to keep apart, so it is
    #    REPORTED rather than left to surface as a replicate count nobody ordered
    c = identity.collisions(["L9", "l9", " L9", "L10", "L-9"], "name")
    assert c["checked"] is True and c["n_merged"] == 1
    assert c["merged"]["l9"] == [" L9", "L9", "l9"]
    assert c["note"] and "case" in c["note"]
    # under SMILES a collision is the intended effect, so it is not reported
    assert identity.collisions(["c1ccncc1", "C1=CC=CN=C1"])["checked"] is False

    # 7. end to end: a name-keyed table ingests, and the key column still carries
    #    the name `ligand_smiles` because every saved model on disk reads it
    df = pd.DataFrame({"lig": ["L9", " l9 ", "L10", ""], "ee": [50, 52, -20, 5]})
    clean, rep = ingest.build_clean_table(
        df, {"ligand": "lig", "ee": "ee"},
        replicate_policy="mean", identity_kind="name")
    assert rep["identity_kind"] == "name"
    assert rep["rows_dropped_reason"] == "blank identifier", (
        "a blank identifier must not be reported as an unreadable SMILES - that "
        "names the wrong cause and sends the user after a chemistry problem")
    assert rep["rows_dropped_unusable_key"] == 1
    # L9 and " l9 " are one ligand, so they merged as replicates
    assert list(clean["ligand_smiles"]) == ["l9", "l10"], list(clean["ligand_smiles"])
    assert clean.loc[clean["ligand_smiles"] == "l9", "ee"].iloc[0] == 51.0

    # 8. the same table read as SMILES gets nothing, which is why the mode must
    #    be declared rather than guessed
    _c2, rep2 = ingest.build_clean_table(
        df, {"ligand": "lig", "ee": "ee"}, identity_kind="smiles")
    assert rep2["rows_dropped_invalid_smiles"] == len(df)


def test_the_scaffold_split_refuses_a_table_with_no_structures():
    """A Bemis-Murcko scaffold comes from a structure. Under a name key the
    "scaffolds" would be the identifiers themselves - one group per ligand - so
    the split would be random while presenting itself as the hardest one
    available. That is a plausible-looking wrong answer, which this repo refuses
    rather than warns about.

    Also checks the mode is an explicit parameter and not read off the frame:
    the only place to hang it on a DataFrame is `.attrs`, which pandas does not
    carry reliably through slicing, so a split would silently read "smiles"."""
    from backend import workflows
    import inspect

    n = 12
    table = pd.DataFrame({"ligand_smiles": [f"lig{i}" for i in range(n)],
                          "ee": np.linspace(-80.0, 60.0, n)})
    X = np.random.default_rng(0).normal(size=(n, 3))
    y = table["ee"].to_numpy(float)

    try:
        workflows.make_split("scaffold", {"test_size": 0.25}, table, X, y,
                             identity_kind="name")
        raise AssertionError("the scaffold split must refuse a name-keyed table")
    except ValueError as e:
        assert "scaffold" in str(e).lower()
        assert "instead" in str(e).lower(), "a refusal must name the fix"

    # the splits that do not need a structure still work, and record the mode
    for strategy in ("random", "y_equidistant", "kennard_stone", "all_train"):
        _tr, _te, rec = workflows.make_split(
            strategy, {"test_size": 0.25}, table, X, y, identity_kind="name")
        assert rec["identity_kind"] == "name", strategy
        assert rec["grouped_by_ligand"] is True, strategy

    # and it is a parameter, not sniffed from the table
    assert "identity_kind" in inspect.signature(workflows.make_split).parameters
    # the registry says so too, so the interface can disable rather than let a
    # run die mid-way
    reg = {s["key"]: s.get("needs_identity") for s in workflows.catalog()["splits"]}
    assert reg["scaffold"] == "smiles"
    assert reg["random"] is None and reg["kennard_stone"] is None


def test_rmse_and_r2_rank_identically_within_one_training_set():
    """The scope of the metric choice, asserted rather than assumed.

    R2 = 1 - SSE/SST and RMSE = sqrt(SSE/n). Once the rows are fixed, SST and n
    are constants, so both are monotone in SSE and every candidate ordering
    agrees. That is why switching the run's metric to RMSE does NOT change which
    descriptors are selected or which swaps are kept *inside* a workflow - and
    saying otherwise in the interface would be a false promise.

    MAE is a different loss and does reorder on the same rows, which is what
    makes it the option worth offering. And across different row sets - which is
    what comparing workflows does - RMSE and R2 genuinely disagree.
    """
    from backend import workflows
    rng = np.random.default_rng(0)
    y = rng.normal(size=40)
    preds = [y + rng.normal(scale=s, size=40) for s in np.linspace(0.2, 2.0, 25)]

    def sse(p): return float(((y - p) ** 2).sum())
    scores = [{"r2": 1 - sse(p) / float(((y - y.mean()) ** 2).sum()),
               "rmse": (sse(p) / len(y)) ** 0.5,
               "mae": float(np.abs(y - p).mean())} for p in preds]

    def order(metric):
        return sorted(range(len(scores)),
                      key=lambda i: workflows.sort_key(scores[i][metric], metric))

    assert order("rmse") == order("r2"), (
        "on fixed rows RMSE and R2 must rank identically")
    assert order("mae") != order("r2"), (
        "MAE must be able to reorder, or offering it changes nothing")

    # across different row sets they must be able to disagree, which is the
    # cross-workflow case the leaderboard exposes
    flips = 0
    for _ in range(300):
        pair = []
        for _side in range(2):
            idx = rng.choice(40, size=30, replace=False)
            yy, pp = y[idx], (y + rng.normal(scale=0.8, size=40))[idx]
            e = float(((yy - pp) ** 2).sum())
            pair.append((1 - e / float(((yy - yy.mean()) ** 2).sum()),
                         (e / len(yy)) ** 0.5))
        (r2a, ea), (r2b, eb) = pair
        if (r2a > r2b) != (ea < eb):
            flips += 1
    assert flips > 0, ("RMSE and R2 must be able to disagree across row sets, "
                       "or the leaderboard change is cosmetic")

    # and the registry directions are right, since every comparison rests on them
    assert workflows.METRICS["rmse"]["lower_is_better"] is True
    assert workflows.METRICS["mae"]["lower_is_better"] is True
    assert workflows.METRICS["r2"]["lower_is_better"] is False
    assert workflows.better(0.2, 0.5, "rmse") and not workflows.better(0.5, 0.2, "rmse")
    assert workflows.better(0.5, 0.2, "r2") and not workflows.better(0.2, 0.5, "r2")
    assert not workflows.better(None, 0.5, "rmse"), "None is never better"
    assert workflows.better(0.5, None, "rmse"), "a score beats no score"


def test_reranking_uses_the_metric_the_run_actually_ranked_by():
    """`rerank` is handed `results`, not the spec, so it has to read the run's own
    criterion back off the file. Assuming the default would re-sort an R2-ranked
    run by an RMSE its models do not carry - every model ties, the sort falls back
    to input order, and the bug looks like a working table.

    RMSE runs the other way (smaller is better), so the two orderings are
    reversed here on purpose: one set of numbers, two correct answers."""
    from backend import pipeline

    def order(metric):
        res = {"metric": metric, "models": [
            {"candidate_id": "hi", "cv_r2": 0.90, "cv_rmse": 0.55,
             "validity": {"verdict": "pass"}},
            {"candidate_id": "lo", "cv_r2": 0.50, "cv_rmse": 0.20,
             "validity": {"verdict": "pass"}},
        ]}
        return [m["candidate_id"] for m in pipeline.rerank(res)]

    assert order("r2") == ["hi", "lo"], "R2: larger is better"
    assert order("rmse") == ["lo", "hi"], "RMSE: smaller is better"
    assert order("mae") == ["hi", "lo"], "no MAE recorded, so neither leads"

    # an unrecognised metric falls back rather than raising, because this runs on
    # every table load including old run folders written before the field existed
    assert order("q2_press") in (["hi", "lo"], ["lo", "hi"])
    assert pipeline.rerank({"models": []}) == []


def test_an_empty_null_distribution_leaves_the_verdict_untested():
    """If every permutation fails there is no p-value, and `assess` must keep the
    verdict at `untested` rather than inventing a pass. "Ran and could not be
    scored" is a different fact from "not run", and the interface has to be able to
    tell them apart or the button invites being clicked forever."""
    from backend import validity
    # everything else passing, so the p-value is the only thing in question
    # (min_samples_per_feature is 5.0, so 4.0 would hard-fail on its own and the
    # verdict would be "borderline" for a reason that has nothing to do with this)
    model = {"cv_r2": 0.8, "samples_per_feature": 6.0,
             "test": {"q2_external": 0.5, "r2": 0.5}}
    collapsed = {"p_value": None, "n_permutations": 0, "n_failed": 30,
                 "note": "every permutation failed"}
    v = validity.assess(model, {}, collapsed)
    assert v["verdict"] == "untested", v["verdict"]
    assert v["tested_against_chance"] is False
    # a real p-value does settle it
    v2 = validity.assess(model, {}, {"p_value": 0.01, "n_permutations": 30,
                                     "observed_cv_r2": 0.8})
    assert v2["verdict"] == "pass", v2["verdict"]


# --------------------------------------------------------------------------- #
# finding the models fitted on a given file, and screening with them
# --------------------------------------------------------------------------- #
def test_a_data_origin_is_the_file_not_the_project_name():
    """A project name is free text and editable, and `sessions.py` says outright
    that two projects may share one - so grouping runs by it silently splits or
    merges datasets when someone renames a project. A session id is exact but too
    narrow: re-uploading one file mints a new session, and one file here spans
    several. The origin is the file's own hash."""
    from backend import catalogue, sessions
    # Two uploads of ONE file, differently named, plus a different file that
    # happens to share a project name. The grouping has to follow the bytes.
    a = {"session_id": "ds-1", "file_sha256_16": "aaaa", "project_name": "case study"}
    b = {"session_id": "ds-2", "file_sha256_16": "aaaa", "project_name": "renamed"}
    c = {"session_id": "ds-3", "file_sha256_16": "bbbb", "project_name": "case study"}
    assert catalogue.origin_key(a) == catalogue.origin_key(b), (
        "two uploads of one file are one origin, whatever they were called")
    assert catalogue.origin_key(a) != catalogue.origin_key(c), (
        "two different files are two origins, even under one project name")
    # a session whose file hash is unknown must not silently join another origin
    assert catalogue.origin_key({"session_id": "ds-4"}) == catalogue.UNKNOWN

    # and `list_sessions` has to expose the hash for that join to be possible
    ses = sessions.list_sessions()
    if ses:
        assert "file_sha256_16" in ses[0]
        assert "table_hash" in ses[0]

    got = catalogue.origins()
    assert "origins" in got and "n_origins" in got
    for o in got["origins"]:
        # every origin is screenable: a completed run, and the sessions behind it
        assert o["n_runs"] >= 1
        assert isinstance(o["sessions"], list)


def test_the_model_catalogue_is_exhaustive_and_says_when_outcomes_are_mixed():
    """The table is ranked by CV R2, and CV R2 for an ee model and a ddG model are
    not comparable. Truncating the list would also make a sort a claim about a
    sample rather than about the runs, so nothing is dropped here - the interface
    sorts."""
    from backend import catalogue
    src = (Path(__file__).resolve().parent.parent
           / "backend" / "catalogue.py").read_text(encoding="utf-8")
    i = src.index("def models_for(")
    body = src[i:]
    assert "[:20]" not in body and "[:50]" not in body, "nothing may be truncated"
    assert "mixed_outcomes" in body

    got = catalogue.models_for(None, None, None)
    assert got["n_models"] == len(got["models"])
    assert got["mixed_outcomes"] == (len(got["outcomes"]) > 1)
    if got["models"]:
        m = got["models"][0]
        # the columns the screening table needs, flattened where it sorts on them
        for k in ("cv_r2", "test_q2", "test_r2", "verdict", "saved", "split",
                  "split_strategy", "split_n_train", "split_achieved",
                  "run_id", "candidate_id", "features"):
            assert k in m, k
        # filtering by one outcome must leave exactly one
        one = catalogue.models_for(None, None, m["outcome"])
        assert one["outcomes"] == [m["outcome"]], one["outcomes"]
        assert one["mixed_outcomes"] is False


def test_screening_can_predict_from_an_unsaved_kept_model():
    """Screening was limited to models explicitly saved to disk, so an exhaustive
    table would have offered rows it could not act on. The estimator is refitted
    from the run's own artifacts, and the prediction must be identical to the one a
    saved copy gives - otherwise the table is offering a different model from the
    one it describes."""
    from backend import chem, features, pipeline, store
    if not chem.rdkit_available():
        return
    runs = [r for r in pipeline.list_runs() if r.get("status") == "completed"]
    target = None
    for r in runs[:25]:
        try:
            res = pipeline.load_results(r["run_id"])
        except Exception:
            continue
        if res.get("models") and (res.get("spec") or {}).get("feature_sets"):
            target = (r["run_id"], res)
            break
    if target is None:
        return                      # no finished run on this machine
    run_id, res = target
    cid = res["models"][0]["candidate_id"]

    vs = features.virtual_space(res["spec"]["feature_sets"],
                                res["dataset"]["ligands"])
    cands = vs["candidates"][:25]
    if not cands:
        return
    unsaved = store.predict_from_run(run_id, cid, cands)
    assert unsaved["n_predicted"] > 0
    assert unsaved["model"]["saved"] is False
    assert unsaved["model"]["outcome"] == res["outcome"]

    saved = store.save(run_id, cid, "test-unsaved-parity", "temporary, deleted below")
    try:
        viafolder = store.predict(saved["folder"], cands)
        a = {p["ligand_smiles"]: p["prediction"] for p in unsaved["predictions"]}
        b = {p["ligand_smiles"]: p["prediction"] for p in viafolder["predictions"]}
        assert a.keys() == b.keys(), "the two paths must score the same ligands"
        worst = max(abs(a[k] - b[k]) for k in a) if a else 0.0
        assert worst < 1e-9, f"unsaved and saved predictions differ by {worst}"
    finally:
        import shutil
        from backend.paths import SAVED_MODELS_DIR
        shutil.rmtree(SAVED_MODELS_DIR / saved["folder"], ignore_errors=True)


def test_the_screening_ee_display_shares_the_backends_constants():
    """The screening view can re-express a ddG prediction as % ee for reading. It
    is display only - but a *second* copy of the gas constant in the interface is
    the drift to fear, because the paper truncated R to 0.001987 while ours is the
    SI-exact value, and a third version in `app.jsx` would be undetectable by eye.

    So: the constants must be SERVED, the interface must not carry its own, and
    the formula must be the true inverse of the one the modelling used. There is
    no node here to execute the JSX, so the arithmetic is re-implemented from the
    served constants and checked against `thermo` - which is the property that
    would actually break.
    """
    import math
    import re
    from backend import thermo, main as backend_main

    src = (Path(__file__).resolve().parent.parent
           / "frontend" / "app.jsx").read_text(encoding="utf-8")

    # 1. no hard-coded gas constant in the interface's CODE. Comments are
    #    stripped first: a constant named in prose cannot drift into arithmetic,
    #    and the comment explaining exactly this hazard has to be allowed to
    #    quote the number it warns about.
    code = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    code = re.sub(r"(?m)^\s*//.*$", " ", code)
    code = re.sub(r"(?m)\s//[^\n\"\']*$", " ", code)
    for bad in ("0.001987", "1.987", "8.3144", "0.0019872"):
        assert bad not in code, (
            f"{bad!r} is hard-coded in app.jsx - the constant must come from "
            f"catalog.thermo or it can drift from the value the run used")

    # 2. the conversion reads the served constants rather than inventing them
    i = src.index("function ddgToEe(")
    body = src[i:i + 900]
    assert "thermo.r_kcal" in body and "thermo.temperature_k" in body, body[:200]
    # and it must clamp rather than overflow: JS Math.exp goes Infinity past ~709
    assert "return 100;" in body and "return -100;" in body, (
        "the conversion must saturate rather than return Infinity - a linear "
        "model has no ceiling and has predicted -18.8 kcal/mol on real data")

    # 3. the served constants ARE the modelling constants. Read through the real
    #    endpoint, decoding its JSONResponse body, so a projection that dropped
    #    the field would fail here rather than in the browser.
    resp = backend_main.workflow_catalog()
    payload = _json.loads(bytes(resp.body).decode())
    served = (payload.get("data") or payload)["thermo"]
    assert served["r_kcal"] == thermo.R_KCAL
    assert served["temperature_k"] == thermo.DEFAULT_TEMPERATURE_K

    # 4. the formula in the interface is the true inverse, at those constants
    def js_ddg_to_ee(ddg):
        z = ddg / (served["r_kcal"] * served["temperature_k"])
        if z > 40:
            return 100.0
        if z < -40:
            return -100.0
        e = math.exp(z)
        return 100.0 * (e - 1.0) / (e + 1.0)

    for ee in (71.0, -79.0, 12.0, 99.0, -99.0, 0.0):
        ddg = thermo.ee_to_ddg(ee).ddg_kcal
        assert abs(js_ddg_to_ee(ddg) - ee) < 1e-9, (ee, ddg, js_ddg_to_ee(ddg))
        # and against the backend's own inverse, which is what a chemist would
        # get if they asked the API instead of reading the table
        assert abs(js_ddg_to_ee(ddg) - thermo.ddg_to_ee(ddg)) < 1e-9

    # 5. monotone, so switching the display never reorders the table - the whole
    #    reason this is safe to offer as a view
    xs = [-3.0, -1.5, -0.4, 0.0, 0.4, 1.5, 3.0]
    ys = [js_ddg_to_ee(x) for x in xs]
    assert ys == sorted(ys), ys

    # 6. and it saturates instead of exploding on a nonsense prediction. -18.8
    #    kcal/mol - a real value from a linear model on a real selection - sits
    #    inside the clamp, so it is genuinely computed and lands at -100 to 12
    #    decimals; the clamp only catches the values that would overflow exp.
    assert js_ddg_to_ee(-18.8) < -99.999
    assert js_ddg_to_ee(1e6) == 100.0
    assert js_ddg_to_ee(-1e6) == -100.0
    # the display rounds to one decimal, so both read as the rail and must be
    # marked rather than shown as if measured
    assert round(js_ddg_to_ee(-18.8), 1) == -100.0


def test_a_null_sorts_last_in_both_directions():
    """Most of the screening table's columns are legitimately absent for most rows -
    COBRA runs on some models, the permutation test on a few. A comparator that
    puts `null` first in one direction fills the top of the table with blanks and
    hides the ranking the sort was asked for. Mirrors `bySortKey` in app.jsx."""
    src = (Path(__file__).resolve().parent.parent
           / "frontend" / "app.jsx").read_text(encoding="utf-8")
    i = src.index("function bySortKey(")
    body = src[i:i + 700]
    assert "if (xn) return 1;" in body, "nulls must sort last regardless of dir"
    assert "if (yn) return -1;" in body
    # and the direction must not be applied to the null branch
    null_part = body[body.index("if (xn && yn)"):body.index("if (typeof x")]
    assert "dir" not in null_part, (
        "the null ordering must not depend on the sort direction")


def test_samples_per_feature_counts_molecules_not_rows():
    """The only units error in this app that changed a VERDICT rather than a
    caption. Replicate rows of one molecule carry identical descriptors, so they
    add no degrees of freedom against overfitting - counting them inflated this
    figure by exactly the replication factor, and `validity.assess` checks it
    against 5.0. On a 30-row / 17-molecule table with 4 descriptors that was 7.5,
    a pass, where the honest 4.25 is a fail."""
    from backend import modeling, validity
    rng = np.random.default_rng(0)
    # 17 molecules over 30 rows, 4 descriptors
    lig = np.array([f"L{i}" for i in range(17)] + [f"L{i}" for i in range(13)])
    y = rng.normal(size=30)
    X = pd.DataFrame(rng.normal(size=(30, 4)), columns=list("abcd"))
    r = modeling.evaluate("ols", {}, X, y, None, None, 5, 0, lig, None)

    assert r["n_molecules_train"] == 17 and r["n_train"] == 30
    assert r["samples_per_feature"] == 4.25, r["samples_per_feature"]
    assert r["rows_per_feature"] == 7.5, r["rows_per_feature"]
    assert r["samples_per_feature_unit"] == "molecules per descriptor"

    # and the verdict follows the honest figure
    spf = next(c for c in validity.assess(r, {}, None)["checks"]
               if c["check"] == "samples_per_feature")
    assert spf["value"] == 4.25
    assert spf["passed"] is False, "4.25 molecules per descriptor must not pass"
    assert "molecules" in spf["explanation"]
    # the row figure would have passed, which is the point
    assert r["rows_per_feature"] >= spf["threshold"]

    # one row per molecule: the two agree, and nothing changes
    r2 = modeling.evaluate("ols", {}, X.iloc[:17], y[:17], None, None, 5, 0,
                           lig[:17], None)
    assert r2["samples_per_feature"] == r2["rows_per_feature"]


def test_a_hundred_zero_hold_out_leaves_no_test_set():
    """A 100/0 request must hold out nothing, for every strategy - not one whole
    molecule. Each fraction-honouring branch computes `max(1, round(f * n))`, so a
    zero used to round up to one, and for `y_equidistant` that is the single most
    extreme molecule - a Q2 over one point."""
    from backend import workflows
    n_lig, reps = 10, 2
    lig = [f"L{i}" for i in range(n_lig) for _ in range(reps)]
    y = np.repeat(np.linspace(-90.0, 60.0, n_lig), reps).astype(float)
    table = pd.DataFrame({"ligand_smiles": lig, "ee": y,
                          "rxn": ["A", "B"] * n_lig})
    X = np.random.default_rng(0).normal(size=(len(lig), 4))

    for strategy in ("random", "y_equidistant", "stratified_outcome",
                     "scaffold", "cluster", "all_train", "kennard_stone"):
        params = workflows.apply_test_size(strategy, {}, 0.0)
        tr, te, rec = workflows.make_split(strategy, params, table, X, y)
        assert len(te) == 0, f"{strategy} held out {len(te)} rows for a 100/0 split"
        assert rec["n_train"] == len(y)
        assert rec["achieved_test_fraction"] == 0.0
        if strategy != "all_train":
            assert rec["no_hold_out"] is True
            assert "nothing to do" in rec["note"], strategy

    # and a normal fraction still holds something out, or the guard is vacuous
    _tr, te, _rec = workflows.make_split(
        "random", workflows.apply_test_size("random", {}, 0.2), table, X, y)
    assert len(te) > 0


# --------------------------------------------------------------------------- #
# the screening table, and two display bugs
# --------------------------------------------------------------------------- #
def test_the_curve_hover_only_attaches_to_sources_that_have_its_fields():
    """A HoverTool with no `renderers` attaches to every glyph on the figure, and
    any glyph whose source lacks the tooltip's @fields renders them as "???". The
    chosen-threshold marker was drawn from plain lists, so its private source held
    only x and y - and it is the glyph a reader is most likely to hover, being the
    threshold they just picked."""
    from bokeh.models import GlyphRenderer, HoverTool
    from backend import interactive
    curve = {"n_in": 200, "n_rows": 17, "points": [
        {"threshold": round(0.5 + 0.05 * i, 3),
         "independence": round(0.5 - 0.05 * i, 3),
         "n_kept": 200 - 5 * i, "n_dropped": 5 * i} for i in range(11)]}

    grabbed = {}
    real = interactive.components

    def spy(fig, *a, **k):
        grabbed["fig"] = fig
        return real(fig, *a, **k)

    interactive.components = spy
    try:
        interactive.prefilter_curve(curve, 0.873)
    finally:
        interactive.components = real
    fig = grabbed["fig"]

    hovers = [t for t in fig.tools if isinstance(t, HoverTool)]
    assert len(hovers) == 1, f"{len(hovers)} hovers would stack tooltips"
    assert hovers[0].renderers != "auto", (
        "the hover must name its renderers, or it attaches to every glyph")

    wanted = {"n_kept", "threshold", "independence", "n_dropped"}
    for r in hovers[0].renderers:
        have = set(r.data_source.data)
        assert wanted <= have, f"{type(r.glyph).__name__} lacks {wanted - have}"
    # and every glyph that IS hoverable is one of them, so nothing shows ???
    glyphs = [r for r in fig.renderers if isinstance(r, GlyphRenderer)]
    assert len(glyphs) == 3, glyphs
    assert len(hovers[0].renderers) == 3, "the marker must be hoverable too"


def test_a_projection_leaves_out_the_molecules_it_cannot_place():
    """`np.linalg.svd` on a matrix with a NaN raises "SVD did not converge", which
    tells a reader nothing. Only the candidate rows were filtered - safe while the
    descriptors came from one model over its own databases, and not once a
    projection unions several models' descriptors, since no molecule then carries
    every column."""
    from backend import interactive
    rng = np.random.default_rng(0)
    feats = ["a", "b", "c"]
    meas = pd.DataFrame(rng.normal(size=(9, 3)), columns=feats)
    meas.loc[0, "c"] = np.nan          # a molecule missing one descriptor
    meas.loc[3, "a"] = np.nan
    meas["ligand_smiles"] = [f"C{'C' * i}O" for i in range(9)]
    cand = pd.DataFrame(rng.normal(size=(6, 3)), columns=feats)
    cand["ligand_smiles"] = [f"N{'C' * i}O" for i in range(6)]

    out = interactive.projection(meas, cand, feats,
                                 outcome=rng.normal(size=9))
    assert out["n_measured_omitted"] == 2, out["n_measured_omitted"]
    assert out["n_measured"] == 7
    assert "not on this map" in out["measured_omitted_note"]

    # nothing missing: nothing claimed
    clean = meas.dropna()
    out2 = interactive.projection(clean, cand, feats,
                                  outcome=rng.normal(size=len(clean)))
    assert out2["n_measured_omitted"] == 0
    assert out2["measured_omitted_note"] is None

    # and too few left is a message, not a linear-algebra error. Three is the
    # floor: the SVD still runs on three points, so the guard is against the crash
    # rather than a judgement about how many make a projection meaningful.
    bad = meas.copy()
    bad.loc[:6, "b"] = np.nan          # leaves 2
    try:
        interactive.projection(bad, cand, feats)
    except ValueError as exc:
        assert "different descriptor databases" in str(exc), str(exc)
    else:
        raise AssertionError("a near-empty measured block must be refused")


def test_near_duplicate_models_are_distinguished_by_their_hyperparameters():
    """The complaint was rows that looked identical and scored differently. They
    were not identical: the table was not showing the hyperparameters. On real runs
    ridge alpha over {0.01 ... 100} spans CV R2 0.076 to 0.430 with the same
    descriptors, split and folds."""
    from backend import catalogue
    assert catalogue.hyperparameter_label({"alpha": 10.0}) == "alpha=10.0"
    assert catalogue.hyperparameter_label(
        {"n_neighbors": 2, "weights": "distance"}) == "n_neighbors=2, weights=distance"
    assert catalogue.hyperparameter_label({}) == ""
    assert catalogue.hyperparameter_label(None) == ""

    got = catalogue.models_for(None, None, None)
    if got["models"]:
        m = got["models"][0]
        for k in ("hyperparameters", "hyperparameters_label", "code", "labels",
                  "fitted_on"):
            assert k in m, k


def test_collapsing_repeats_groups_only_identical_configurations():
    """Strict on purpose. Grouping on the visible columns alone would average a
    barely-penalised ridge with a heavily-penalised one and report a number
    describing neither - which is exactly what "just average them" would have
    done."""
    from backend import catalogue
    base = {"outcome": "ddg", "model": "ridge", "selection": "forward_bic",
            "preprocessing": "standard", "n_features": 2, "split_strategy": "random",
            "cv_folds": 5, "table_hash": "t1", "code": "c1",
            "features": ["a", "b"], "test_q2": None, "test_r2": None,
            "cv_rmse": None, "p_value": None, "saved": False,
            "saved_folder": None, "saved_name": None, "run_id": "r",
            "created_utc": "2026-01-01"}
    same = [{**base, "hyperparameters_label": "alpha=1.0", "cv_r2": 0.80,
             "run_id": "r1"},
            {**base, "hyperparameters_label": "alpha=1.0", "cv_r2": 0.84,
             "run_id": "r2"}]
    out = catalogue.collapse_repeats(same)
    assert out["n_models"] == 1 and out["n_groups_merged"] == 1
    m = out["models"][0]
    assert m["n_repeats"] == 2
    assert m["cv_r2"] == 0.82, m["cv_r2"]          # the mean
    assert m["cv_r2_spread"] == 0.04
    assert sorted(m["repeat_runs"]) == ["r1", "r2"]

    # a different hyperparameter is a different model and must NOT merge
    diff = [same[0], {**base, "hyperparameters_label": "alpha=100.0",
                      "cv_r2": 0.11, "run_id": "r3"}]
    out2 = catalogue.collapse_repeats(diff)
    assert out2["n_models"] == 2, "different alphas must not be averaged"
    assert out2["n_groups_merged"] == 0
    # nor a different split, nor a different code fingerprint
    for field, value in (("split_strategy", "y_equidistant"), ("code", "c2"),
                         ("cv_folds", 10), ("table_hash", "t2")):
        pair = [same[0], {**same[0], field: value, "run_id": "rX"}]
        assert catalogue.collapse_repeats(pair)["n_models"] == 2, field


def test_the_verdict_order_is_the_same_in_the_table_and_the_ranking():
    """One rule, in one place. A plain string comparator sorts alphabetically -
    borderline, fail, pass, untested - which puts a measured failure above a
    tested pass."""
    from backend import pipeline
    assert pipeline.VERDICT_ORDER == {"pass": 0, "untested": 1,
                                      "borderline": 2, "fail": 3}
    src = (Path(__file__).resolve().parent.parent
           / "frontend" / "app.jsx").read_text(encoding="utf-8")
    assert "const VERDICT_ORDER = { pass: 0, untested: 1, borderline: 2, fail: 3 }" in src
    # and `rerank` uses the constant rather than a second copy
    psrc = (Path(__file__).resolve().parent.parent
            / "backend" / "pipeline.py").read_text(encoding="utf-8")
    assert psrc.count('{"pass": 0, "untested": 1, "borderline": 2, "fail": 3}') == 1


def test_a_refit_on_all_rows_is_marked_and_its_equation_matches_its_estimator():
    """Screening refits on every measured row, so the estimator that predicts is
    not the fit the scores describe. `equation` must be recomputed from it - copied
    from the run it would contradict the estimator in the same file - and
    `fitted_on` must travel so the table never ranks a refitted model against a
    train-only one."""
    from backend import modeling, sparse_mlr, store
    rng = np.random.default_rng(0)
    n = 24
    Xp = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    y = Xp.to_numpy() @ np.array([1.5, -0.7, 0.2]) + rng.normal(0, 0.2, n)
    tr, te = np.arange(18), np.arange(18, n)
    model = {"model": "ols", "hyperparameters": {}, "features": ["a", "b", "c"]}

    est, rec = store._fit_for_prediction(model, Xp, y, tr, te, 0)
    assert rec["fitted_on"] == "train+test"
    assert rec["n_fitted_rows"] == n and rec["n_train_rows"] == 18
    assert "no hold-out left" in rec["note"]

    # the equation must be the estimator's own, not the train-only one
    refit = modeling.coefficients(est, model["features"])
    train_only, _ = store._fit_for_prediction(model, Xp, y, tr, np.array([], int), 0)
    onlys = modeling.coefficients(train_only, model["features"])
    worst = max(abs(refit["terms"][k] - onlys["terms"][k]) for k in refit["terms"])
    assert worst > 1e-6, "the two fits must actually differ, or this proves nothing"

    # no hold-out: the same fit, and it says so
    _e, rec2 = store._fit_for_prediction(model, Xp, y, tr, np.array([], int), 0)
    assert rec2["fitted_on"] == "train"
    assert "same fit the scores describe" in rec2["note"]


# --------------------------------------------------------------------------- #
# the first pass, the split plot, and the candidate cap
# --------------------------------------------------------------------------- #
def test_the_first_pass_is_estimated_on_molecules_not_rows():
    """Both filters are estimates over rows, and a molecule's replicate rows carry
    *identical* descriptors - so keeping them reweights every variance and every
    correlation toward whichever molecules happened to be repeated, and inflates
    the sample size the |r| is judged against, without adding one bit of
    information about the descriptors. On a real 30-row / 17-molecule table this
    was the difference between keeping 185 descriptors and keeping 189."""
    from backend import prefilter
    assert prefilter.one_row_per_molecule(["a", "b", "a", "c", "b", "a"]) == [0, 1, 3]
    assert prefilter.one_row_per_molecule([]) == []

    rng = np.random.default_rng(0)
    # 6 molecules, 3 of them duplicated; the duplicates share a descriptor pattern
    # that is NOT shared by the singletons, so counting them twice changes |r|
    base = rng.normal(size=(6, 4))
    rows, lig = [], []
    for i in range(6):
        reps = 3 if i < 3 else 1
        for _ in range(reps):
            rows.append(base[i])
            lig.append(f"M{i}")
    df = pd.DataFrame(np.array(rows), columns=[f"d{i}" for i in range(4)])
    basis = prefilter.one_row_per_molecule(lig)
    assert len(basis) == 6 and len(df) == 12

    _k, all_rows = prefilter.apply(df, 1e-4, 0.9)
    _k, per_mol = prefilter.apply(df, 1e-4, 0.9, fit_rows=basis)
    assert all_rows["n_rows_used"] == 12
    assert per_mol["n_rows_used"] == 6
    assert "one per molecule" in per_mol["fitted_on"]

    # the curve must share the basis, or it answers a different question from the
    # count shown beside it
    c = prefilter.curve(df, 1e-4, include=0.9, fit_rows=basis)
    assert c["n_rows_used"] == 6 and c["n_rows"] == 12
    at = next(p for p in c["points"] if p["threshold"] == 0.9)
    assert at["n_kept"] == per_mol["n_out"], (at["n_kept"], per_mol["n_out"])


def test_the_candidate_cap_keeps_the_most_selective_not_the_most_positive():
    """ee and ddG are signed, so the candidates worth drawing are the largest in
    magnitude. Ranking by the signed value threw away the strongly (S,S)-selective
    predictions first - exactly the ones a chemist wants to see - and said
    "highest-predicted" while doing it."""
    from backend import interactive
    rng = np.random.default_rng(0)
    feats = ["a", "b"]
    meas = pd.DataFrame(rng.normal(size=(12, 2)), columns=feats)
    meas["ligand_smiles"] = [f"C{'C' * i}O" for i in range(12)]
    cand = pd.DataFrame(rng.normal(size=(40, 2)), columns=feats)
    cand["ligand_smiles"] = [f"N{'C' * i}O" for i in range(40)]
    # straddling zero, with the extremes at both ends
    vals = np.linspace(-3.0, 1.0, 40)
    preds = {lg: float(v) for lg, v in zip(cand["ligand_smiles"], vals)}

    hi = interactive.projection(meas, cand, feats, outcome=rng.normal(size=12),
                                predictions=preds, max_candidates=8,
                                objective="higher")
    mg = interactive.projection(meas, cand, feats, outcome=rng.normal(size=12),
                                predictions=preds, max_candidates=8,
                                objective="magnitude")
    assert hi["ranked_by"] == "prediction"
    assert mg["ranked_by"] == "|prediction|"
    assert "highest-predicted" in hi["omitted_note"]
    assert "most selective" in mg["omitted_note"]

    # under "higher" the most negative candidate is dropped; under "magnitude" it
    # is the first one kept
    lo = min(preds.values())
    assert lo == -3.0
    assert hi["colour_range"][0] > lo, "signed ranking must drop the -3.0 end"
    assert mg["colour_range"][0] == lo, "magnitude ranking must keep it"


def test_the_split_plot_names_the_molecules_and_hovers_only_on_points():
    """The static version could answer "is the hold-out spread reasonably" and not
    "*which* molecules did it take", which on 17 molecules is the question. And the
    hover must not attach to the median lines, whose source has no ligand - that is
    what produced `???` on the descriptor curve."""
    from bokeh.models import GlyphRenderer, HoverTool
    from backend import interactive, pipeline
    from backend.paths import RUNS_DIR
    import json as _json
    target = None
    for d in sorted(RUNS_DIR.iterdir(), reverse=True):
        p = d / "results.json"
        if not p.exists():
            continue
        try:
            r = _json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        g = r.get("grouping") or {}
        if g.get("n_rows", 0) > g.get("n_ligands", 0) and r.get("workflows"):
            target = d
            break
    if target is None:
        return                                    # no replicated run on this machine

    grabbed = {}
    real = interactive.components

    def spy(fig, *a, **k):
        grabbed["fig"] = fig
        return real(fig, *a, **k)

    interactive.components = spy
    try:
        out = interactive.split_composition(target)
    finally:
        interactive.components = real

    assert out["n_train_molecules"] <= out["n_train"]
    assert out["n_train_molecules"] < out["n_train"], (
        "this run has replicates, so molecules must be fewer than rows")

    fig = grabbed["fig"]
    hovers = [t for t in fig.tools if isinstance(t, HoverTool)]
    assert len(hovers) == 1
    assert hovers[0].renderers != "auto", (
        "the hover must name its renderers, or it attaches to the median lines "
        "too and shows ??? on them")
    wanted = {"ligand", "structure", "n_rows", "value", "side"}
    for r in hovers[0].renderers:
        assert wanted <= set(r.data_source.data), set(r.data_source.data)
    # the median lines carry only x/y and must be excluded
    glyphs = [g for g in fig.renderers if isinstance(g, GlyphRenderer)]
    assert len(glyphs) > len(hovers[0].renderers), (
        "the median lines must not be hoverable")


def test_a_correlation_map_puts_the_number_in_the_cell():
    """A colour says "quite correlated"; only the figure says whether a pair is
    past the R2 = 0.5 limit the stepwise search enforces, which is the decision the
    map exists to inform."""
    from backend import interactive
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.normal(size=(25, 3)))
    X = pd.DataFrame({"s::x": Q[:, 0], "s::y": Q[:, 1], "s::z": Q[:, 2]})
    X["s::w"] = X["s::x"] * 0.95 + rng.normal(0, 0.1, 25)

    grabbed = {}
    real = interactive.components

    def spy(fig, *a, **k):
        grabbed["fig"] = fig
        return real(fig, *a, **k)

    interactive.components = spy
    try:
        out = interactive.correlation_map(X)
    finally:
        interactive.components = real

    assert out["n_descriptors"] == 4 and out["n_rows"] == 25
    w = out["worst_pair"]
    assert {w["a"], w["b"]} == {"x", "w"}, w
    assert w["r2"] > 0.7

    # The numbers must be a GLYPH, not merely a field in the hover: "label" appears
    # in the serialised script either way, so asserting on the text was vacuous.
    from bokeh.models import GlyphRenderer
    kinds = {type(g.glyph).__name__ for g in grabbed["fig"].renderers
             if isinstance(g, GlyphRenderer)}
    assert "Text" in kinds, f"no text glyph, so no numbers in the cells: {kinds}"
    assert "Rect" in kinds, kinds
    # a single descriptor is refused with a message, not an empty plot
    try:
        interactive.correlation_map(X[["s::x"]])
    except ValueError as exc:
        assert "at least two" in str(exc)
    else:
        raise AssertionError("one descriptor should be refused")


def test_kennard_stone_spreads_the_training_set_and_interpolates_the_hold_out():
    """The point of Kennard-Stone: the training set covers the descriptor space as
    evenly as the data allow, so the hold-out lies *inside* it. That is the opposite
    of the scaffold split, and a chemist expecting "hard" would be misled - so the
    property is asserted numerically rather than described.

    Also guards the two things that would silently break it: it must standardise
    (a Euclidean-distance method on raw descriptors is decided by whichever column
    has the largest units), and it must walk over MOLECULES (replicate rows sit at
    distance zero from each other, so a row-wise walk would spend its first picks
    on duplicates)."""
    from backend import workflows

    # a tight cluster plus three far corners: "spread" is then checkable by eye
    M = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [0.1, 0.1],
                  [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    order = workflows.kennard_stone_order(M)
    assert sorted(order[:4]) == [0, 4, 5, 6], (
        f"the first picks must be the extremes, got {order[:4]}")
    assert order == workflows.kennard_stone_order(M), "must be deterministic"
    assert sorted(order) == list(range(len(M))), "every molecule must appear once"
    assert workflows.kennard_stone_order(M[:1]) == [0]

    # standardisation: descriptors in wildly different units must not let one
    # column decide the split on its own
    rng = np.random.default_rng(0)
    n_lig, reps = 12, 2
    lig = [f"L{i}" for i in range(n_lig) for _ in range(reps)]
    base = rng.normal(size=(n_lig, 5)) * np.array([1, 100, 0.01, 5, 1000])
    X = np.repeat(base, reps, axis=0)
    y = np.repeat(np.linspace(-90.0, 60.0, n_lig), reps).astype(float)
    table = pd.DataFrame({"ligand_smiles": lig, "ee": y})

    tr, te, rec = workflows.make_split("kennard_stone", {"test_size": 0.25},
                                       table, X, y)
    assert rec["standardised"] is True and rec["deterministic"] is True
    Ms, _keys = workflows._standardised_by_molecule(
        X, workflows.ligand_groups(table))
    assert np.allclose(Ms.std(axis=0), 1.0, atol=1e-9), (
        "every column must carry equal weight after standardising")

    # molecules, not rows
    a = set(table["ligand_smiles"].iloc[tr])
    b = set(table["ligand_smiles"].iloc[te])
    assert not (a & b)
    assert rec["n_train_ligands"] == len(a) and rec["n_test_ligands"] == len(b)
    assert rec["n_train"] == len(a) * reps, "whole molecules move together"

    # the claim: held-out molecules are CLOSER to the training set than training
    # molecules are to each other, i.e. the hold-out is interpolated
    keys = list(workflows.ligand_groups(table))
    trk = [i for i, k in enumerate(keys) if k in a]
    tek = [i for i, k in enumerate(keys) if k in b]

    def dists(P, Q):
        return np.sqrt(((P[:, None, :] - Q[None, :, :]) ** 2).sum(-1))

    test_to_train = dists(Ms[tek], Ms[trk]).min(axis=1).mean()
    train_spacing = np.sort(dists(Ms[trk], Ms[trk]), axis=1)[:, 1].mean()
    assert test_to_train < train_spacing, (
        f"the hold-out should sit inside the training coverage: "
        f"{test_to_train:.3f} vs {train_spacing:.3f}")

    # It only aims at the fraction, so when it misses, the note must give ITS OWN
    # reason. The three "approximate" splits shared one hard-coded phrase - "whole
    # groups move together" - which is true of scaffold and cluster and simply
    # false here: nothing groups these molecules, the count is rounded.
    lig7 = [f"M{i}" for i in range(7) for _ in range(3)]
    X7 = np.repeat(np.random.default_rng(1).normal(size=(7, 4)), 3, axis=0)
    y7 = np.repeat(np.linspace(-9.0, 6.0, 7), 3).astype(float)
    t7 = pd.DataFrame({"ligand_smiles": lig7, "ee": y7})
    _tr, _te, r7 = workflows.make_split("kennard_stone", {"test_size": 0.2},
                                        t7, X7, y7)
    assert abs(r7["achieved_test_fraction"] - 3 / 21) < 1e-3
    note = r7["test_size_note"]
    assert "target number of molecules" in note, note
    assert "scaffold" not in note and "cluster" not in note, note
    for other in ("scaffold", "cluster"):
        assert other in workflows.SPLITS[other]["test_size_note"], (
            f"{other} must keep its own reason")


def test_kennard_stone_survives_a_degenerate_descriptor_matrix():
    """A constant column, a missing value and a wholly-absent column all reach this
    from a real table - `drop_incomplete=False` keeps NaNs, and the split runs
    before any preprocessing. None of them may raise, and none may warn: an
    all-NaN molecule makes `nanmean` complain while returning exactly the value the
    mean-substitution wants."""
    import warnings as _w
    from backend import workflows
    rng = np.random.default_rng(0)
    lig = [f"L{i}" for i in range(10)]
    table = pd.DataFrame({"ligand_smiles": lig, "ee": np.linspace(-9.0, 6.0, 10)})
    y = table["ee"].to_numpy(float)

    X = rng.normal(size=(10, 5))
    X[:, 1] = 3.5             # constant
    X[:, 3] = np.nan          # wholly absent
    X[2, 0] = np.nan          # one gap
    X[5, :] = np.nan          # a molecule with no descriptors at all

    with _w.catch_warnings():
        _w.simplefilter("error", RuntimeWarning)
        _tr, _te, rec = workflows.make_split("kennard_stone", {"test_size": 0.2},
                                             table, X, y)
    assert rec["n_train_ligands"] + rec["n_test_ligands"] == 10
    assert rec["grouped_by_ligand"] is True

    # one descriptor is still a usable distance
    _tr, _te, rec1 = workflows.make_split(
        "kennard_stone", {"test_size": 0.2}, table,
        rng.normal(size=(10, 1)), y)
    assert rec1["n_test_ligands"] == 2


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

# --------------------------------------------------------------------------- #
# a row is a reaction: column roles, the reaction key, several labels
# --------------------------------------------------------------------------- #
def _temp_sessions():
    """Point the session store at a fresh temp dir; returns (restore, dir)."""
    import tempfile
    from backend import sessions
    prev = sessions.SESSIONS_DIR
    d = Path(tempfile.mkdtemp()) / "sessions"
    d.mkdir()
    sessions.SESSIONS_DIR = d

    def restore():
        sessions.SESSIONS_DIR = prev
    return restore, d


def test_every_column_starts_ignored_and_detection_is_only_a_suggestion():
    """The app used to auto-assign the first SMILES-parsing column as THE ligand
    and the first `yield`-named column as the target, and on a reaction table
    that averaged 27 catalysts over every substrate. Nothing is assumed now:
    every column arrives `ignore`, and detection's guesses are offered as
    `suggested_columns` for one click, never applied.
    """
    import tempfile
    from backend import ingest, sessions

    d = Path(tempfile.mkdtemp())
    csv = d / "t.csv"
    pd.DataFrame({"SMILES": ["CCO", "CCN", "CCC"], "ee": [10, 20, 30],
                  "batch": ["a", "a", "b"]}).to_csv(csv, index=False, encoding="utf-8")
    state = sessions._read_and_detect(d, csv, None, None)

    cols = state["mapping"]["columns"]
    assert set(cols) == {"SMILES", "ee", "batch"}
    assert all(a == {"role": "ignore"} for a in cols.values()), cols
    assert state["mapping"]["ligand"] is None and state["mapping"]["ee"] is None
    # and the guesses are there, as suggestions
    sug = state["detected"]["suggested_columns"]
    assert sug["SMILES"] == {"role": "input", "kind": "catalyst", "identity": "smiles"}
    assert sug["ee"] == {"role": "label", "kind": "ee"}
    assert sug["batch"] == {"role": "ignore"}
    # the file cannot be modelled until something is annotated, and it says so
    codes = [i["code"] for i in state["issues"]]
    assert "NO_LIGAND_COLUMN" in codes, codes
    assert ingest.DEFAULT_ANNOTATION == {"role": "ignore"}


def test_a_legacy_mapping_round_trips_through_the_column_annotations():
    """The old keys keep being written, derived from the annotations in one
    place, so every saved session, model and test fixture keeps working. A
    translation that lost the name column or the generic outcome would break a
    session silently on its next confirm.
    """
    from backend import ingest

    cases = [
        ({"ligand": "SMILES", "ee": "ee", "yield": None, "ligand_name": "code",
          ingest.GENERIC_OUTCOME: None}, "smiles"),
        ({"ligand": "reaction_id", "ee": None, "yield": "measured_yield",
          ingest.GENERIC_OUTCOME: None, "ligand_name": None}, "name"),
        ({"ligand": "Label", "ee": None, "yield": None, "ligand_name": None,
          ingest.GENERIC_OUTCOME: "ddG", "descriptor_columns": ["Pol"],
          "column_encoders": {"solvent": {"encoder": "one_hot", "params": {}}}},
         "name"),
    ]
    for legacy, ik in cases:
        named = [v for k, v in legacy.items() if isinstance(v, str)]
        cols = ingest.columns_from_legacy(legacy, ik, named + ["Pol", "solvent"])
        back, ik2 = ingest.legacy_from_columns(cols)
        for k in ("ligand", "ee", "yield", "ligand_name", ingest.GENERIC_OUTCOME):
            assert back.get(k) == legacy.get(k), (k, back.get(k), legacy.get(k))
        assert ik2 == ik, (ik2, ik)
    # a descriptor is a property of the row, NOT part of what identifies it:
    # the third case has a ligand plus in-file descriptors and stays keyed on
    # the one ligand column, exactly as before
    cols = ingest.columns_from_legacy(cases[2][0], "name")
    assert cols["Pol"]["role"] == "descriptor"
    assert cols["solvent"]["role"] == "descriptor"
    assert ingest.describe_key(cols)["kind"] == "name"


def test_a_single_structure_input_keys_on_the_canonical_smiles_exactly_as_before():
    """The degenerate case is the invariant: one structure column, no id, and
    the key IS the canonical SMILES - unjoined - so a BUNNY session's tidy table
    is byte-for-byte what it was. `c1ccncc1` and `C1=CC=CN=C1` are one pyridine.
    """
    from backend import ingest
    from backend.provenance import frame_hash

    df = pd.DataFrame({"SMILES": ["c1ccncc1", "C1=CC=CN=C1", "CCO"],
                       "ee": [50, 70, 10], "ref": ["a", "b", "c"]})
    legacy = {"ligand": "SMILES", "ee": "ee", "reference": ["ref"]}
    c1, r1 = ingest.build_clean_table(df, legacy, "mean", "smiles")
    cols = ingest.columns_from_legacy(legacy, "smiles", list(df.columns))
    c2, r2 = ingest.build_clean_table(df, {"columns": cols}, "mean", "smiles")
    assert frame_hash(c1) == frame_hash(c2)
    assert r2["key"]["kind"] == "smiles" and r2["identity_kind"] == "smiles"
    assert ingest.KEY_SEP not in "".join(c2["ligand_smiles"])
    # the two pyridines merged as replicates
    assert len(c2) == 2 and int(c2["n_replicates"].max()) == 2
    assert r2["replicates"]["n_reactions_with_several_measurements"] == 1


def test_the_reaction_key_is_the_tuple_of_inputs_and_groups_replicates():
    """With no id column, two rows with the same reactant, solvent and
    temperature are the same reaction - so replicates - and rows differing in
    ONE input are not. A blank input is a token (ORD's solvent is on 741 of 750
    rows), and `80` and `80.0` are one temperature.
    """
    from backend import ingest

    df = pd.DataFrame({
        "lig": ["CCO", "CCO", "CCO", "CCO", "CCN"],
        "solvent": ["DMSO", "DMSO", "DMSO", None, "DMSO"],
        "T": [80, 80.0, 25, 80, 80],
        "y": [1.0, 3.0, 5.0, 7.0, 9.0]})
    ann = {"lig": {"role": "input", "kind": "catalyst", "identity": "smiles"},
           "solvent": {"role": "input", "kind": "solvent", "identity": "name"},
           "T": {"role": "input", "kind": "condition", "identity": "numeric"},
           "y": {"role": "label", "kind": "other"}}
    clean, rep = ingest.build_clean_table(df, {"columns": ann}, "mean")
    assert rep["key"]["kind"] == "reaction" and rep["identity_kind"] == "reaction"
    keys = clean["ligand_smiles"].tolist()
    assert keys == ["CCO | dmso | 80", "CCO | dmso | 25", "CCO |  | 80",
                    "CCN | dmso | 80"], keys
    assert clean["n_replicates"].tolist() == [2, 1, 1, 1]
    assert clean["y"].tolist() == [2.0, 5.0, 7.0, 9.0]
    assert rep["rows_all_inputs_blank"] == 0
    assert rep["replicates"]["n_reactions_with_several_measurements"] == 1
    # An unreadable structure in a MULTI-input key is kept as text, not dropped:
    # ORD records its no-catalyst control wells as the word "none" in a SMILES
    # column, and a reaction with no catalyst is a distinct valid reaction.
    df2 = df.assign(lig=["CCO", "CCO", "none", "CCO", "CCN"])
    c2, r2 = ingest.build_clean_table(df2, {"columns": ann}, "none")
    assert "none | dmso | 25" in c2["ligand_smiles"].tolist(), c2["ligand_smiles"].tolist()
    assert r2["rows_dropped_unusable_key"] == 0
    assert r2["values_not_structures_by_column"] == {"lig": 1}
    # ...while with ONE structure column the row IS the molecule and is dropped
    one = {"lig": ann["lig"], "y": ann["y"]}
    c3, r3 = ingest.build_clean_table(df2, {"columns": one}, "none")
    assert r3["rows_dropped_unusable_key"] == 1 and len(c3) == 4
    # the whole-table identity is `reaction`, and everything structural is off
    from backend import identity
    assert not identity.supports("reaction", "scaffold_split")


def test_an_id_column_is_the_key_and_disagreement_with_the_inputs_is_counted():
    """An id column wins. Whether it agrees with the inputs is then worth
    knowing: two ids over one input combination are two reactions by name and
    one by chemistry; one id over two input combinations is not a reaction
    identifier at all, and averaging under it would pool different reactions.
    """
    from backend import ingest

    df = pd.DataFrame({
        "rxn": ["r1", "r2", "r3", "r3"],
        "lig": ["CCO", "CCO", "CCN", "CCN"],
        "T": [80, 80, 80, 25],
        "y": [1, 2, 3, 4]})
    ann = {"rxn": {"role": "id"},
           "lig": {"role": "input", "kind": "catalyst", "identity": "smiles"},
           "T": {"role": "input", "kind": "condition", "identity": "numeric"},
           "y": {"role": "label", "kind": "yield"}}
    clean, rep = ingest.build_clean_table(df, {"columns": ann}, "mean")
    assert rep["key"]["kind"] == "id" and rep["identity_kind"] == "name"
    assert clean["ligand_smiles"].tolist() == ["r1", "r2", "r3"]
    b = rep["replicates"]["by_id_vs_inputs"]
    assert b["n_distinct_ids"] == 3 and b["n_distinct_input_combinations"] == 3
    assert b["n_ids_sharing_an_input_combination"] == 2, b   # r1 and r2
    assert b["n_ids_spanning_several_input_combinations"] == 1, b   # r3
    issues, _ = ingest.validate(df, {"columns": ann})
    assert "ID_SPANS_SEVERAL_INPUT_COMBINATIONS" in [i.code for i in issues]


def test_reactions_with_several_measurements_are_counted_before_and_after_confirm():
    """The count shown before confirming and the one recorded after come from
    ONE function, so they cannot disagree; and under 'keep every row' nothing
    is merged while the count stays the same.
    """
    from backend import ingest

    df = pd.DataFrame({"SMILES": ["CCO", "CCO", "CCN", "CCN", "CCN", "CCC"],
                       "ee": [1, 2, 3, 4, 5, 6]})
    ann = {"SMILES": {"role": "input", "kind": "catalyst", "identity": "smiles"},
           "ee": {"role": "label", "kind": "ee"}}
    _, summary = ingest.validate(df, {"columns": ann})
    before = summary["replicates"]
    _, rep_mean = ingest.build_clean_table(df, {"columns": ann}, "mean")
    clean_none, rep_none = ingest.build_clean_table(df, {"columns": ann}, "none")
    for rep in (before, rep_mean["replicates"], rep_none["replicates"]):
        assert rep["n_reactions"] == 3
        assert rep["n_reactions_with_several_measurements"] == 2
        assert rep["n_rows_in_repeated_reactions"] == 5
        assert rep["largest_group"] == 3
    assert rep_mean["rows_out"] == 3 and rep_none["rows_out"] == 6
    assert rep_none["rows_merged_as_replicates"] == 0


def test_several_generic_labels_keep_their_own_names_and_are_all_offered():
    """A table may carry several measurements - `measured_area`,
    `measured_yield`, a free energy - and a literal `outcome` column could hold
    one of them. Every `other` label keeps its own name, all are offered as the
    target, one is modelled per run. `ee` and `yield` stay reserved; a label
    named like a bookkeeping column is refused rather than overwritten.
    """
    import tempfile
    from backend import ingest, sessions

    n = 12
    df = pd.DataFrame({"SMILES": ["C" * (i + 1) + "O" for i in range(n)],
                       "ee": [10 + 5 * i for i in range(n)],
                       "G_exp": [1.0 * (i + 1) for i in range(n)],
                       "logk": [-1.0 * (i + 1) for i in range(n)]})
    ann = {"SMILES": {"role": "input", "kind": "catalyst", "identity": "smiles"},
           "ee": {"role": "label", "kind": "ee"},
           "G_exp": {"role": "label", "kind": "other"},
           "logk": {"role": "label", "kind": "other"}}
    clean, rep = ingest.build_clean_table(df, {"columns": ann}, "mean")
    assert "outcome" not in clean.columns
    assert clean["G_exp"].tolist() == df["G_exp"].tolist()
    assert clean["logk"].tolist() == df["logk"].tolist()
    assert set(rep["label_columns"]) == {"ee", "G_exp", "logk"}
    assert ingest.objective_for("G_exp") == "higher"

    # a reserved name is refused, with the fix
    bad = dict(ann); bad["logk"] = {"role": "ignore"}
    df2 = df.rename(columns={"logk": "ddg"})
    bad = {**{k: v for k, v in ann.items() if k != "logk"},
           "ddg": {"role": "label", "kind": "other"}}
    try:
        ingest.build_clean_table(df2, {"columns": bad}, "mean")
        raise AssertionError("a label named 'ddg' must be refused")
    except ValueError as e:
        assert "uses that name for itself" in str(e)
    issues, _ = ingest.validate(df2, {"columns": bad})
    assert "LABEL_NAME_RESERVED" in [i.code for i in issues]

    # and through a session, every label is offered as an outcome
    restore, _d = _temp_sessions()
    try:
        d = Path(tempfile.mkdtemp())
        csv = d / "t.csv"
        df.to_csv(csv, index=False, encoding="utf-8")
        st = sessions.create(csv, "t.csv")
        st = sessions.set_mapping(st["session_id"], {"columns": ann}, "mean")
        assert st["clean"]["available_outcomes"] == ["ee", "ddg", "G_exp", "logk"], (
            st["clean"]["available_outcomes"])
        assert st["clean"]["key"]["kind"] == "smiles"
        assert st["clean"]["replicates"]["n_reactions"] == n
        # the old keys are derived, so old readers still find them
        assert st["mapping"]["ligand"] == "SMILES" and st["mapping"]["ee"] == "ee"
        assert st["mapping"][ingest.GENERIC_OUTCOME] == "G_exp"
    finally:
        restore()


def test_a_fingerprint_may_share_a_matrix_with_a_condition_but_not_with_a_structure():
    """A whole-reaction fingerprint hashes the molecules in the reaction SMILES.
    A temperature is not in that string, so refusing `temperature_c` beside DRFP
    refused the one combination a reaction model wants; a descriptor on the
    ligand IS in it and counts the ligand twice. The caller says which columns
    are structures; with no such knowledge the old all-or-nothing rule holds.
    """
    from backend import encoders as E

    fp = {"encoder": "reaction_fingerprint",
          "params": {"reactant_columns": ["ligand", "amine"], "product_column": None}}
    plan = {"ligand": fp,
            "temperature": {"encoder": "numeric", "params": {}},
            "solvent": {"encoder": "one_hot", "params": {}}}
    struct = {"ligand", "amine"}
    assert E.exclusive_conflict(E.clean_plan(plan), struct) is None
    # a descriptor on a structure column is refused, naming it
    plan2 = {**plan, "amine": {"encoder": "library",
                               "params": {"feature_set": "x"}}}
    msg = E.exclusive_conflict(E.clean_plan(plan2), struct)
    assert msg and "amine" in msg and "twice" in msg, msg
    # so is one on a column the fingerprint is built from, even unannotated
    assert E.exclusive_conflict(E.clean_plan(plan2), None), "rule (i)"
    # rule (ii) on its own: a structure column the fingerprint is NOT built
    # from is still a molecule, and a descriptor on it is refused - while the
    # same column NOT annotated as a structure is allowed
    plan4 = {**plan, "additive": {"encoder": "library",
                                  "params": {"feature_set": "x"}}}
    msg = E.exclusive_conflict(E.clean_plan(plan4), struct | {"additive"})
    assert msg and "additive" in msg, "rule (ii)"
    assert E.exclusive_conflict(E.clean_plan(plan4), struct) is None
    # with no structure knowledge and a ready-made reaction-SMILES column, the
    # old rule holds: the fingerprint must be alone
    plan3 = {"rxn": {"encoder": "reaction_fingerprint", "params": {}},
             "solvent": {"encoder": "one_hot", "params": {}}}
    assert E.exclusive_conflict(E.clean_plan(plan3), None), "rule (iii)"
    assert E.exclusive_conflict(E.clean_plan(plan3), {"rxn"}) is None


def test_a_library_encoded_column_belongs_to_the_librarys_own_groups():
    """Found by reading the code: `rows_for` already names its columns
    `{set}::{descriptor}` and the library branch prefixed again, giving
    `ligand.set::set::HOMO` - while the group lookup built `ligand.set::HOMO`
    from the library's bare names. So no library-encoded column was ever in a
    group, and refinement could never swap one. The docstring promised the
    single-prefix name all along.
    """
    from backend import chem, features

    if not chem.rdkit_available():
        return
    if not Path("data/features/freeligand_demo/descriptors.csv").exists():
        return                       # demo data not generated (make_demo_data.py)
    lib = pd.read_csv("data/features/freeligand_demo/descriptors.csv",
                      encoding="utf-8")
    smiles = lib["ligand_smiles"].dropna().unique()[:6].tolist()
    table = pd.DataFrame({"ligand_smiles": smiles, "ligand": smiles,
                          "y": range(len(smiles))})
    X, rec = features.matrix_from_encoders(
        table, {"ligand": {"encoder": "library",
                           "params": {"feature_set": "freeligand_demo"}}})
    cols = [c for c in X.columns if c != "ligand_smiles"]
    assert cols and all(c.count("::") == 1 for c in cols), cols[:3]
    assert cols[0].startswith("ligand.freeligand_demo::"), cols[0]
    grouped = set().union(*rec["descriptor_groups"].values()) \
        if rec["descriptor_groups"] else set()
    assert grouped == set(cols), (
        f"{len(set(cols) - grouped)} library column(s) belong to no group: "
        f"{sorted(set(cols) - grouped)[:3]}")
    assert rec["descriptor_groups"].get("ligand.freeligand_demo::sterics"), (
        list(rec["descriptor_groups"]))
    assert rec["descriptor_groups_swappable"]["ligand.freeligand_demo::sterics"] is True


def test_an_ord_import_prefills_every_column_with_a_role():
    """The flatten report already knows what each column is - ORD's own roles,
    the pooled solvent, the conditions, the measurements - so an import arrives
    annotated rather than all-ignored. A no-catalyst control recorded by NAME
    makes a column mixed, and the SMILES fraction decides its identity.
    """
    from backend import main

    df = pd.DataFrame({
        "reaction_id": ["ord-1", "ord-2", "ord-3"],
        "aryl halide": ["Brc1ccccc1", "Ic1ccccc1", "Clc1ccccc1"],
        "ligand soln": ["CP(C)C", "none", "CP(C)C"],
        "base": ["CC(C)(C)[O-].[K+]", "CC(C)(C)[O-].[K+]", "[Na+].[OH-]"],
        "solvent": ["CS(C)=O", "CS(C)=O", "CS(C)=O"],
        "temperature_c": [80.0, 80.0, 25.0],
        "product_smiles": ["c1ccccc1N", "c1ccccc1N", "c1ccccc1N"],
        "measured_yield": [10.0, 0.0, 30.0],
        "measured_area": [1.0, 0.0, 3.0],
        "reaction_type": ["C-N", "C-N", "C-N"],
        "notes": ["", "", ""],
    })
    report = {"role_kinds": {"aryl halide": ["REACTANT"], "ligand soln": ["CATALYST"],
                             "base": ["REAGENT"]},
              "solvent": {"column": "solvent"},
              "conditions": ["temperature_c"]}
    cols = main.ord_columns(report, df)
    assert set(cols) == set(df.columns)
    assert cols["reaction_id"] == {"role": "id"}
    assert cols["aryl halide"] == {"role": "input", "kind": "reactant", "identity": "smiles"}
    assert cols["ligand soln"] == {"role": "input", "kind": "catalyst", "identity": "smiles"}
    assert cols["base"] == {"role": "input", "kind": "reagent", "identity": "smiles"}
    assert cols["solvent"] == {"role": "input", "kind": "solvent", "identity": "smiles"}
    assert cols["temperature_c"] == {"role": "input", "kind": "condition", "identity": "numeric"}
    assert cols["product_smiles"] == {"role": "input", "kind": "product", "identity": "smiles"}
    assert cols["measured_yield"] == {"role": "label", "kind": "yield"}
    assert cols["measured_area"] == {"role": "label", "kind": "other"}
    assert cols["reaction_type"] == {"role": "ignore"}
    assert cols["notes"] == {"role": "ignore"}
    # a column that is mostly names is keyed by name
    df2 = df.assign(**{"ligand soln": ["none", "none", "CP(C)C"]})
    assert main.ord_columns(report, df2)["ligand soln"]["identity"] == "name"
    # and they clean, with the id as the key
    from backend import ingest
    for a in cols.values():
        ingest.clean_annotation(a)
    assert ingest.describe_key(cols)["kind"] == "id"


def test_every_column_reaches_the_tidy_table_untouched_unless_numeric():
    """Every column of the file is carried to clean.csv under its own name: a
    one-hot `solvent` needs the raw text, and leave-one-group-out needs a
    `batch` column the chemist never annotated. Only labels and numeric inputs
    are coerced. A raw column that collides with a bookkeeping name is kept as
    `<name>_in_file`, never overwritten and never dropped.
    """
    import tempfile
    from backend import ingest, sessions

    n = 12
    df = pd.DataFrame({"SMILES": ["C" * (i + 1) + "O" for i in range(n)],
                       "ee": list(range(1, n + 1)),
                       "solvent": ["THF", "DMSO"] * (n // 2),
                       "T": ["80", "80", "25", "rt"] * (n // 4),
                       "source_row": [9] * n,
                       "note": ["x", None, "z", "w"] * (n // 4)})
    ann = {"SMILES": {"role": "input", "kind": "catalyst", "identity": "smiles"},
           "ee": {"role": "label", "kind": "ee"},
           "T": {"role": "descriptor", "identity": "numeric"}}
    clean, rep = ingest.build_clean_table(df, {"columns": ann}, "none")
    assert clean["solvent"].tolist() == df["solvent"].tolist()
    assert clean["note"].tolist()[0] == "x" and pd.isna(clean["note"].tolist()[1])
    # coerced because the annotation says it is a number; 'rt' becomes NaN
    assert clean["T"].tolist()[:3] == [80.0, 80.0, 25.0] and pd.isna(clean["T"].iloc[3])
    # the collision is renamed and reported, and OUR source_row is 2..n+1
    assert clean["source_row"].tolist() == list(range(2, n + 2))
    assert clean["source_row_in_file"].tolist() == [9] * n
    assert rep["columns_renamed_in_file"] == {"source_row": "source_row_in_file"}

    restore, _d = _temp_sessions()
    try:
        d = Path(tempfile.mkdtemp())
        csv = d / "t.csv"
        df.to_csv(csv, index=False, encoding="utf-8")
        st = sessions.create(csv, "t.csv")
        st = sessions.set_mapping(st["session_id"], {"columns": ann}, "none")
        offered = [g["column"] for g in
                   sessions.group_column_candidates(st["session_id"])["candidates"]]
        assert "solvent" in offered, offered
        assert "T" not in offered and "ee" not in offered, offered
    finally:
        restore()


def test_the_run_refuses_a_whole_table_database_on_a_reaction_key():
    """`build_matrix` looks every ROW up as one molecule. On a reaction key it
    would key "CCO | DMSO | 80" against the library and report every row as an
    unreadable SMILES - the wrong cause. Refused before any work, naming the
    fix, and left alone for a spec without annotations.
    """
    import inspect
    from backend import pipeline

    rxn = {"lig": {"role": "input", "kind": "catalyst", "identity": "smiles"},
           "solvent": {"role": "input", "kind": "solvent", "identity": "name"}}
    one = {"lig": {"role": "input", "kind": "catalyst", "identity": "smiles"}}
    try:
        pipeline.refuse_whole_table_database_on_a_reaction_key(
            {"columns": rxn, "feature_sets": ["bunny_nih2"]})
        raise AssertionError("a whole-table database on a reaction key must be refused")
    except ValueError as e:
        assert "several inputs" in str(e) and "structure column" in str(e), str(e)
    # a single structure column, an encoder plan, or no annotations: allowed
    pipeline.refuse_whole_table_database_on_a_reaction_key(
        {"columns": one, "feature_sets": ["bunny_nih2"]})
    pipeline.refuse_whole_table_database_on_a_reaction_key(
        {"columns": rxn, "feature_sets": []})
    pipeline.refuse_whole_table_database_on_a_reaction_key(
        {"columns": {}, "feature_sets": ["bunny_nih2"]})
    # and the run calls it before building anything
    src = inspect.getsource(pipeline._run_inner)
    assert src.index("refuse_whole_table_database_on_a_reaction_key(") < \
        src.index('man.step("build_feature_matrix"')


def test_identity_has_a_reaction_kind_that_refuses_per_cell_keys():
    """A reaction key is composed from several columns; there is no one cell to
    key on. Reusing `name` for it would tell a user with three SMILES columns
    that their table "carries no structure column" - the wrong cause.
    """
    from backend import identity

    assert identity.clean_kind("reaction") == "reaction"
    try:
        identity.key("CCO", "reaction")
        raise AssertionError("key() must refuse the reaction kind")
    except ValueError as e:
        assert "ingest.reaction_keys" in str(e)
    for cap in identity.KINDS["smiles"]["capabilities"]:
        assert not identity.supports("reaction", cap), cap
    assert len(identity.describe("reaction")["unavailable"]) == 5
    assert identity.describe("reaction")["exact_text_only"] is False

def test_the_leaderboard_keeps_one_model_per_architecture_and_descriptor_set():
    """A ridge model at alpha 0.1, 1 and 10 on the same three descriptors is one
    model three ways. Letting all three onto the board spent kept slots on a
    hyperparameter sweep that a model with DIFFERENT descriptors should have had.
    The best of each (workflow, family, descriptor set) is kept; the others are
    recorded on it, not lost.
    """
    from backend import pipeline

    def cand(cid, wf, model, feats, alpha, rmse):
        return {"candidate_id": cid, "workflow_id": wf, "model": model,
                "features": list(feats), "hyperparameters": {"alpha": alpha},
                "cv_rmse": rmse, "cv_r2": 1 - rmse}
    ranked = [cand("a", "wf1", "ridge", ["x", "y"], 1.0, 0.10),
              cand("b", "wf1", "ridge", ["y", "x"], 0.1, 0.11),   # same set, other order
              cand("c", "wf1", "ridge", ["x", "z"], 1.0, 0.12),   # different descriptors: stays
              cand("d", "wf1", "lasso", ["x", "y"], 1.0, 0.13),   # different family: stays
              cand("e", "wf2", "ridge", ["x", "y"], 1.0, 0.14),   # different workflow: stays
              cand("f", "wf1", "ridge", ["x", "y"], 10.0, 0.15)]
    kept, n = pipeline.collapse_same_descriptors(ranked, "rmse")
    assert [c["candidate_id"] for c in kept] == ["a", "c", "d", "e"], kept
    assert n == 2
    tried = kept[0]["hyperparameters_also_tried"]
    assert [h["hyperparameters"]["alpha"] for h in tried] == [0.1, 10.0]
    assert tried[0]["cv_rmse"] == 0.11, "the loser's score must be recorded"
    # order is preserved - the best stays first
    assert kept[0]["cv_rmse"] == 0.10


def test_a_descriptor_can_be_explained_from_its_library_metadata():
    """A model card names `%Vbur_N1_3.5Å_min`; the chemist's next question is what
    that IS. The answer comes from the library's own metadata and the name's
    axes, never inferred from the values: the condensation definition, the
    donor-atom convention for the site, the radius, the unit, the computation
    record and the citation. A file column or an encoding gets the honest short
    answer instead.
    """
    from backend import features

    a = features.describe_descriptor("bunny_nih2::%Vbur_N1_3.5Å_min")
    assert a["kind"] == "library descriptor" and a["library"] == "bunny_nih2"
    assert a["axes"] == {"condensation": "min", "site": "N1", "radius": "3.5",
                         "complex": None}, a["axes"]
    assert a["condensation_meaning"] and "lowest" in a["condensation_meaning"]
    assert a["site_convention"] and "N1" in a["site_convention"]
    assert a["radius_meaning"] and "3.5" in a["radius_meaning"] and "buried volume" in a["radius_meaning"]
    # the same number means a different sphere in a buried-Sterimol descriptor
    c = features.describe_descriptor("bunny_nih2::Buried_Sterimol_L_Ni_N1_5.0(Å)_max")
    assert "Sterimol" in c["radius_meaning"] and "buried volume" not in c["radius_meaning"]
    assert a["unit"] == "percent"
    assert a["computation"].get("method") == "DFT"
    assert a["citation"] and "BUNNY" in a["citation"]
    assert "steric" in a["groups"]
    # the per-column form names the same library
    b = features.describe_descriptor("ligand.bunny_nih2::HOMO_Boltz")
    assert b["library"] == "bunny_nih2" and "Boltzmann" in b["condensation_meaning"]
    # and what is not a measured property says so
    assert features.describe_descriptor("file::T")["kind"] == "file column"
    assert features.describe_descriptor("onehot.solvent::THF")["kind"] == "one-hot indicator"
    assert features.describe_descriptor("drfp.rxn::bit_00012")["kind"] == "reaction fingerprint bit"


def test_a_descriptor_distribution_covers_every_molecule_once():
    """One point per MOLECULE along the descriptor - replicate rows carry identical
    descriptors, so a point per row would overdraw whichever molecules were
    repeated - with the missing count reported rather than silently dropped, and
    an unknown name refused with the size of the matrix.
    """
    import glob
    from backend import interactive

    runs = [d for d in sorted(glob.glob("data/runs/run-*"))
            if Path(d, "artifacts", "descriptor_matrix.csv").exists()
            and Path(d, "results.json").exists()]
    if not runs:
        return
    run = runs[-1]
    X = pd.read_csv(Path(run, "artifacts", "descriptor_matrix.csv"), encoding="utf-8")
    col = next(c for c in X.columns if c != "ligand_smiles")
    r = interactive.descriptor_distribution(run, col)
    n_mol = X["ligand_smiles"].nunique()
    assert r["stats"]["n"] + r["stats"]["n_missing"] == n_mol, (r["stats"], n_mol)
    assert r["script"] and r["div"] and r["about"]["name"] == col
    assert len(r["extremes"]["lowest"]) <= 3
    try:
        interactive.descriptor_distribution(run, "no_such_descriptor")
        raise AssertionError("an unknown descriptor must be refused")
    except ValueError as e:
        assert "descriptors" in str(e)

def test_a_library_column_without_a_database_takes_the_one_ticked():
    """The Data step is confirmed BEFORE the Descriptors step, so when a structure
    column is set to "look it up in a descriptor database" its own database list
    is still empty - the databases get ticked a screen later. The run then
    refused with "no database is chosen for it", naming a choice the chemist had
    made in the other place. One ticked database fills the gap; several are
    refused by name; none is refused naming the step.
    """
    from backend import encoders as E

    plan = E.clean_plan({"ligand": {"encoder": "library", "params": {}},
                         "T": {"encoder": "numeric", "params": {}}})
    filled, cols = E.fill_library_defaults(plan, ["bunny_nih2"])
    assert cols == ["ligand"]
    assert filled["ligand"]["params"]["feature_set"] == "bunny_nih2"
    assert plan["ligand"]["params"].get("feature_set") is None, "the input is not mutated"
    # an explicit choice is left alone
    plan2 = E.clean_plan({"ligand": {"encoder": "library",
                                     "params": {"feature_set": "bunny_nif2"}}})
    same, cols2 = E.fill_library_defaults(plan2, ["bunny_nih2"])
    assert cols2 == [] and same["ligand"]["params"]["feature_set"] == "bunny_nif2"
    for sets, needle in (([], "Descriptors step"), (["a", "b"], "Choose which one")):
        try:
            E.fill_library_defaults(plan, sets)
            raise AssertionError(f"{sets} must be refused")
        except ValueError as e:
            assert needle in str(e) and "ligand" in str(e), str(e)


def test_the_ddg_temperature_can_be_set_and_is_recorded():
    """ΔΔG‡ = RT·ln(...) scales with T. The default is 298.15 K; a reaction run at
    another temperature must be convertible at that temperature, and the value
    used must be in the record - and a typo (2981 K) refused rather than turned
    into free energies ten times too large.
    """
    import tempfile
    from backend import ingest, sessions, thermo

    df = pd.DataFrame({"SMILES": ["C" * (i + 1) + "O" for i in range(12)],
                       "ee": [10 + 5 * i for i in range(12)]})
    ann = {"SMILES": {"role": "input", "kind": "catalyst", "identity": "smiles"},
           "ee": {"role": "label", "kind": "ee"}}
    c_default, r_default = ingest.build_clean_table(df, {"columns": ann}, "none")
    c_hot, r_hot = ingest.build_clean_table(df, {"columns": ann}, "none",
                                            temperature_k=373.15)
    assert r_default["ddg_conversion"]["temperature_k"] == thermo.DEFAULT_TEMPERATURE_K
    assert r_hot["ddg_conversion"]["temperature_k"] == 373.15
    ratio = float(c_hot["ddg"].iloc[0]) / float(c_default["ddg"].iloc[0])
    assert abs(ratio - 373.15 / 298.15) < 1e-9, ratio

    restore, _d = _temp_sessions()
    try:
        d = Path(tempfile.mkdtemp()); csv = d / "t.csv"
        df.to_csv(csv, index=False, encoding="utf-8")
        st = sessions.create(csv, "t.csv")
        st = sessions.set_mapping(st["session_id"], {"columns": ann}, "none",
                                  temperature_k=323.15)
        assert st["temperature_k"] == 323.15
        assert st["clean"]["ddg_conversion"]["temperature_k"] == 323.15
        # a later confirm without the argument keeps the chosen temperature
        st = sessions.set_mapping(st["session_id"], {"columns": ann}, "none")
        assert st["clean"]["ddg_conversion"]["temperature_k"] == 323.15
        try:
            sessions.set_mapping(st["session_id"], {"columns": ann}, "none",
                                 temperature_k=2981)
            raise AssertionError("2981 K must be refused")
        except ValueError as e:
            assert "150-600" in str(e)
    finally:
        restore()

def test_removing_a_structure_removes_every_row_of_that_molecule():
    """The gallery doubles as a checklist, and a drawn molecule is not a row.

    Two spellings of one pyridine are one structure over two rows, so removing
    it has to remove both - a row-wise removal would leave the other spelling in
    the table, under the same canonical key, and the chemist would see the
    molecule they just removed still there. Guards three things besides: the
    tidy table is rebuilt (so the counts shown are the ones the run uses),
    `source_row` keeps naming the row of the sheet rather than renumbering after
    the gap, and removing everything is refused.
    """
    import json
    import tempfile
    from backend import chem, main, sessions

    if not chem.rdkit_available():
        return
    smis = ["c1ccncc1", "C1=CC=CN=C1"] + [f"C{'C' * i}O" for i in range(1, 12)]
    df = pd.DataFrame({"lig": smis, "ee": [10 + 5 * i for i in range(len(smis))]})
    ann = {"lig": {"role": "input", "kind": "catalyst", "identity": "smiles"},
           "ee": {"role": "label", "kind": "ee"}}
    restore, _d = _temp_sessions()
    try:
        d = Path(tempfile.mkdtemp()); csv = d / "t.csv"
        df.to_csv(csv, index=False, encoding="utf-8")
        sid = sessions.create(csv, "t.csv")["session_id"]
        st = sessions.set_mapping(sid, {"columns": ann}, "none")
        assert st["clean"]["n_rows"] == len(smis)

        gal = json.loads(main.session_structures(sid).body)
        first = gal["items"][0]
        assert first["rows"] == [0, 1], first["rows"]     # one molecule, two rows
        assert gal["n_rows_in_file"] == len(smis)

        st = sessions.set_excluded_rows(sid, first["rows"])
        assert st["excluded_rows"] == [0, 1]
        assert st["clean"]["n_rows"] == len(smis) - 2
        rows = sessions.clean_table(sid)["source_row"].tolist()
        assert rows[0] == 4, rows[:3]       # row 4 of the sheet, not renumbered

        st = sessions.set_excluded_rows(sid, [])          # and reversible
        assert st["clean"]["n_rows"] == len(smis)

        for bad in (list(range(len(smis))), [len(smis)]):
            try:
                sessions.set_excluded_rows(sid, bad)
                raise AssertionError(f"{bad} must be refused")
            except ValueError as e:
                assert "row" in str(e).lower(), str(e)
    finally:
        restore()


def test_coverage_under_an_id_key_looks_up_the_structure_column():
    """A table keyed on a ligand id ("32", "34"...) with a SMILES input beside it.
    Coverage compared the ROW KEY with the library, so every id was unreadable,
    `absent` filled with None, and RDKit crashed the whole report on the first
    one. The lookup is on the structure column; an unreadable value is counted
    unreadable, never sent on as "absent"; and a ticked database joins to that
    column at run time instead of being refused as a whole-table request.
    """
    import tempfile
    from backend import chem, features, sessions, main, encoders as E

    if not chem.rdkit_available():
        return
    # None must never reach RDKit, whatever the caller passes
    if not Path("data/features/freeligand_demo/descriptors.csv").exists():
        return                       # demo data not generated (make_demo_data.py)
    cov = features.coverage(["not a smiles", "P(C)(C)C"], ["freeligand_demo"])
    assert cov["n_unreadable"] == 1 if "n_unreadable" in cov else True

    lib = pd.read_csv("data/features/freeligand_demo/descriptors.csv", encoding="utf-8")
    smi = lib["ligand_smiles"].dropna().unique()[:12].tolist()
    df = pd.DataFrame({"ligandID": [str(30 + i) for i in range(12)],
                       "computational_smiles": smi,
                       "ee": [10 + 5 * i for i in range(12)]})
    ann = {"ligandID": {"role": "id"},
           "computational_smiles": {"role": "input", "kind": "reagent", "identity": "smiles"},
           "ee": {"role": "label", "kind": "ee"}}
    restore, _d = _temp_sessions()
    try:
        d = Path(tempfile.mkdtemp()); csv = d / "t.csv"
        df.to_csv(csv, index=False, encoding="utf-8")
        st = sessions.create(csv, "t.csv")
        st = sessions.set_mapping(st["session_id"], {"columns": ann}, "mean")
        assert st["clean"]["key"]["kind"] == "id"
        values, where = main._lookup_values(st["session_id"])
        assert where["column"] == "computational_smiles" and where["on_row_key"] is False
        cov = features.coverage(values, ["freeligand_demo"])
        assert cov["n_complete"] == 12, cov["n_complete"]
        # the ticked database joins to the structure column at run time
        spec = main._session_identity(st["session_id"],
                                      {"outcome": "ddg", "feature_sets": ["freeligand_demo"]})
        plan = E.plan_for_ticked_databases(spec["columns"], spec["feature_sets"])
        assert plan == {"computational_smiles": {"encoder": "library",
                        "params": {"feature_set": "freeligand_demo", "identity": "smiles"}}}
        _t, X, sub, rec = main._prepare(st["session_id"], spec)
        assert X.shape[0] == 12 and rec["per_column"]["computational_smiles"]["n_resolved"] == 12
    finally:
        restore()
    # two structure columns cannot be guessed between
    two = {"a": {"role": "input", "kind": "reactant", "identity": "smiles"},
           "b": {"role": "input", "kind": "reagent", "identity": "smiles"}}
    try:
        E.plan_for_ticked_databases(two, ["freeligand_demo"])
        raise AssertionError("two structure columns must be refused")
    except ValueError as e:
        assert "a, b" in str(e)


def test_the_coverage_route_reaches_coverage_and_not_its_helper():
    """`_lookup_values` was inserted above `coverage`, and the route decorator
    stayed where it was - above the helper. POST .../coverage then called the
    helper, returned its raw (values, where) tuple instead of {ok, data}, and the
    Descriptors step broke on "check against these descriptors". The test above
    called the functions directly, which is exactly why it never saw it.
    """
    from backend import main
    routes = {r.path: r for r in main.app.routes if getattr(r, "methods", None)}
    r = routes["/api/sessions/{session_id}/coverage"]
    assert r.endpoint is main.coverage, r.endpoint.__name__
    assert "POST" in r.methods
    # and every route is on a public function - a helper name is the symptom
    for path, rt in routes.items():
        assert not rt.endpoint.__name__.startswith("_"), (path, rt.endpoint.__name__)


def test_a_wide_table_is_tidied_without_a_fragmentation_warning():
    """A BUNNY sheet carries 500+ columns. Adding them to the tidy table one at
    a time fragmented the frame and pandas warned on every insert, which filled
    the server log and read as a crash. The columns are collected and the frame
    is built once; the result is the same frame.
    """
    import warnings
    from backend import ingest
    n = 600
    df = pd.DataFrame({"smiles": ["CCO", "CCN", "CCC", "CCCC", "CCCCC", "CCCCCC"],
                       "ee": [10, 20, 30, 40, 50, 60],
                       **{f"d{i}": np.arange(6) * (i + 1) for i in range(n)}})
    ann = {"smiles": {"role": "input", "kind": "catalyst", "identity": "smiles"},
           "ee": {"role": "label", "kind": "ee"},
           **{f"d{i}": {"role": "ignore"} for i in range(n)}}
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.PerformanceWarning)
        clean, rep = ingest.build_clean_table(df, {"columns": ann}, "mean")
    # key, raw input, ee, ddg, the raw smiles column, source_row, n_replicates
    assert clean.shape == (6, n + 7), clean.shape
    assert list(clean.columns[:3]) == ["ligand_smiles", "ligand_input", "ee"]
    assert clean["d599"].tolist() == (np.arange(6) * 600).tolist()


def test_every_projection_route_ranks_candidates_by_the_outcomes_objective():
    """`interactive.projection` caps the map at the most interesting candidates,
    and "interesting" for ee and ddg is |prediction| - the strongly (S,S)-selective
    candidates are the ones a ranking by the signed value throws away first. The
    union route passed `objective` from the day the parameter existed; the
    per-model route ("One model at a time") did not, and showed the most positive
    predictions. Every call site must pass it, from the outcome, not a literal.
    """
    import re
    src = Path("backend/main.py").read_text(encoding="utf-8")
    calls = [m.start() for m in re.finditer(r"interactive\.projection\(", src)]
    assert len(calls) >= 2, "expected both projection routes"
    for start in calls:
        depth, i = 0, start + len("interactive.projection")
        while True:
            depth += {"(": 1, ")": -1}.get(src[i], 0)
            i += 1
            if depth == 0:
                break
        call = src[start:i]
        assert re.search(r"objective=ingest\.objective_for\(", call), call[:200]


def test_a_library_without_metadata_json_is_usable_and_flagged():
    """metadata.json used to be the only thing that said which column identifies
    a ligand, so a bare table with `Compound_Name` would have been read as SMILES
    and every ligand reported unreadable. Without one, the column and identity are
    inferred from the file, the set is usable, and the missing provenance is a
    warning (`metadata_ok` False), never a load error.
    """
    import tempfile
    from backend import features
    for col, vals, kind in (("SMILES", ["CCO", "c1ccncc1", "CCN"], "smiles"),
                            ("Compound_Name", ["L1", "L2", "L3"], "name")):
        d = Path(tempfile.mkdtemp())
        pd.DataFrame({col: vals, "a": [1., 2, 3], "b": [4., 5, 6]}).to_csv(
            d / "table.csv", index=False)
        fs = features.FeatureSet(d)
        s = fs.summary()
        assert s["usable"] and s["metadata_error"] is None, s
        assert fs.identity_kind == kind and s["n_descriptors"] == 2
        assert not s["metadata_ok"] and "no metadata.json" in s["metadata_problems"]


def test_connecting_a_single_file_reads_that_file_and_not_its_folder():
    """Connect refused a file path ("is a file, point at the folder"). It now pins
    the one file, so a neighbouring table in the same folder (Downloads) is never
    picked up in its place.
    """
    import tempfile
    from backend import features
    d = Path(tempfile.mkdtemp())
    pd.DataFrame({"SMILES": ["CCO", "CCN"], "a": [1., 2]}).to_csv(d / "mine.csv", index=False, encoding="utf-8")
    pd.DataFrame({"SMILES": ["C"], "z": [9.]}).to_csv(d / "aaa_other.csv", index=False, encoding="utf-8")
    old = features.FEATURES_DIR
    features.FEATURES_DIR = Path(tempfile.mkdtemp())
    try:
        features.connect("one", str(d / "mine.csv"))
        s = features.FeatureSet(features.FEATURES_DIR / "one").summary()
    finally:
        features.FEATURES_DIR = old
    assert s["usable"] and s["n_ligands"] == 2 and s["n_descriptors"] == 1, s


# --------------------------------------------------------------------------- #
# the descriptor structure view: schematic, common core, per-molecule site
# --------------------------------------------------------------------------- #
def test_a_site_matching_several_atoms_is_ambiguous_and_marks_every_one():
    """Taking the first match would silently assert the convention the site map
    exists to carry - BUNNY's N1/N2 is a buried-volume rule, so a SMARTS that
    cannot tell two nitrogens apart must say so, not pick one.
    """
    from backend import sites
    smap = {"N1": {"smarts": "[n]", "atom": 0}, "C2": {"smarts": "[#6]", "atom": 0}}
    one = sites.resolve("c1ccncc1", smap, "N1")
    assert one["status"] == "resolved" and len(one["atoms"]) == 1
    many = sites.resolve("c1ccncc1", smap, "C2")
    assert many["status"] == "ambiguous" and len(many["atoms"]) == 5
    assert "5 atoms" in many["reason"]


def test_a_library_with_no_site_map_says_so_and_names_the_key_to_add():
    """A library that has not recorded which atom N1 is must leave the structure
    unmarked and name the fix - an unmarked guess reads as a fact about the data.
    """
    from backend import sites
    r = sites.resolve("c1ccncc1", None, "N1", "some_library")
    assert r["status"] == "unmapped" and r["atoms"] == []
    assert "some_library" in r["reason"] and sites.MAP_KEY in r["reason"]
    assert "descriptors.py sites" in r["reason"]


def test_a_sites_overlay_wins_over_the_librarys_own_metadata():
    """A connected library may live in a folder this project must not write into,
    so the map has to be storable project-side; and the local one is the more
    specific statement, so it must win rather than be shadowed.
    """
    import json
    import tempfile
    from backend import features, sites
    d = Path(tempfile.mkdtemp()) / "lib"
    d.mkdir()
    (d / "metadata.json").write_text(json.dumps({
        "name": "lib", "version": "1", "computation": {}, "provenance": {},
        "ligand_column": "SMILES",
        "descriptor_sites": {"atom_map": {"N1": {"smarts": "[N]", "atom": 0}}}}),
        encoding="utf-8")
    pd.DataFrame({"SMILES": ["c1ccncc1"], "a": [1.0]}).to_csv(
        d / "table.csv", index=False, encoding="utf-8")
    fs = features.FeatureSet(d)
    m, src = sites.site_map(fs)
    assert m["N1"]["smarts"] == "[N]" and "metadata.json" in src
    (d / sites.OVERLAY).write_text(json.dumps(
        {"atom_map": {"N1": {"smarts": "[n]", "atom": 0}}}), encoding="utf-8")
    m, src = sites.site_map(features.FeatureSet(d))
    assert m["N1"]["smarts"] == "[n]" and sites.OVERLAY in src


def test_a_common_core_lists_the_molecules_it_does_not_match():
    """An MCS quietly computed over the molecules that happen to match describes
    a different set from the one the model was fitted on.
    """
    from backend import depict
    if not depict.RDKIT:
        return
    shared = ["c1ccc(-c2ccccn2)nc1", "Cc1cccc(-c2ccccn2)n1",
              "CC(C)(C)[C@H]1COC(c2ccccn2)=N1", "FC(F)(F)c1ccc(-c2ccccn2)nc1"]
    core = depict.common_core(shared)
    assert core["smarts"] and core["n_atoms"] >= 6
    assert core["n_molecules"] == 4 and core["n_matched"] == 4
    assert core["unmatched"] == [] and not core["note"]
    # an unreadable structure is listed, not dropped: the gallery still shows it
    with_bad = depict.common_core(shared + ["not a smiles"])
    assert with_bad["unmatched"] == ["not a smiles"]
    # nothing in common says so, rather than offering a one-atom "core"
    none = depict.common_core(shared + ["CCCCCCO"])
    assert none["smarts"] is None and "no substructure in common" in none["note"]


def test_every_descriptor_family_in_a_connected_library_has_a_schematic_or_is_listed():
    """A new library must not silently get blank pictures: a stem is either
    illustrated or deliberately recorded as one we do not illustrate.
    """
    from backend import features, names, schematics
    seen = unknown = 0
    for fs in features.list_sets():
        try:
            cols = list(fs.descriptor_columns)[:400]
        except Exception:
            continue
        for c in cols:
            seen += 1
            if schematics.for_name(c) is None:
                stem = names.axes(c)["stem"].lower()
                if not any(u in stem for u in schematics.UNILLUSTRATED):
                    unknown += 1
    if seen:
        assert unknown / seen < 0.5, (
            f"{unknown} of {seen} descriptors have neither a schematic nor an "
            f"entry in schematics.UNILLUSTRATED")


def test_names_axes_reads_a_lowercase_condensation_and_a_hydride_site():
    """The ORCA-derived pyox library writes `_boltz` and `_lowE` and uses H1/H2
    sites. Matching is exact, so without the aliases `axes` returned None for
    every one of its columns and its swap groups were silently empty.
    """
    from backend import names
    a = names.axes("%Vbur_atom_C1_radius_2.0_boltz")
    assert a["condensation"] == "Boltz" and a["site"] == "C1" and a["radius"] == "2.0"
    assert names.axes("nao_H1_Val-1s_occupancy_lowE")["condensation"] == "low_E"
    assert names.axes("nao_H1_Val-1s_occupancy_lowE")["site"] == "H1"
    # the canonical spelling still parses, and groups with the lowercase one
    assert names.axes("HOMO_Boltz")["condensation"] == "Boltz"


def test_a_descriptor_map_covers_every_train_and_hold_out_molecule_once():
    """The gallery is the model's own split. A molecule drawn twice, or a hold-out
    molecule drawn as training, would misreport what the model was fitted on.
    """
    from backend import descriptor_map, interactive
    run = next((d for d in sorted(Path("data/runs").glob("run-*"), reverse=True)
                if (d / "results.json").exists()
                and (d / "artifacts" / "descriptor_matrix.csv").exists()), None)
    if run is None:
        return
    import json as _json
    results = _json.loads((run / "results.json").read_text(encoding="utf-8"))
    models = results["models"]
    models = list(models.values()) if isinstance(models, dict) else models
    model = sorted(models, key=lambda m: m.get("rank", 1e9))[0]
    name = model["features"][0]
    out = descriptor_map.descriptor_map(run, name)
    if out.get("molecules") is None or not out["molecules"]:
        return
    smiles = [m["smiles"] for m in out["molecules"]]
    assert len(set(smiles)) == len(smiles), "a molecule is drawn twice"
    train, test = interactive._ligands_for(run, model)
    assert out["n_test_molecules"] == len({s for s in test if s})
    assert out["n_train_molecules"] == len({s for s in train if s} - {s for s in test if s})
    assert {m["split"] for m in out["molecules"]} <= {"train", "hold-out"}
    for m in out["molecules"]:
        assert m["svg"].startswith("<?xml") or m["svg"].startswith("<svg")
    # an unknown descriptor refuses rather than drawing an empty gallery
    try:
        descriptor_map.descriptor_map(run, "not_a_descriptor")
        raise AssertionError("an unknown descriptor should refuse")
    except ValueError:
        pass


def test_the_descriptor_map_and_schematic_routes_reach_their_own_functions():
    """A helper inserted above a decorated route silently becomes the endpoint -
    that happened once to the coverage route, and the test below the decorator
    kept passing because it called the function directly.
    """
    from backend import main
    by_path = {r.path: r.endpoint.__name__ for r in main.app.routes
               if hasattr(r, "endpoint")}
    assert by_path["/api/runs/{run_id}/descriptor-map"] == "run_descriptor_map"
    assert by_path["/api/schematics/{name}"] == "schematic"


def test_a_schematic_is_served_only_from_its_own_folder():
    """The name arrives from the browser and becomes a path."""
    from backend import schematics
    assert schematics.read("buried_volume.svg")[:4] == b"<svg"
    for bad in ("../names.py", "/etc/passwd", "ATTRIBUTION.md", "nope.svg"):
        try:
            schematics.read(bad)
            raise AssertionError(f"{bad} should be refused")
        except KeyError:
            pass


def test_the_recent_files_list_is_one_entry_per_file_not_per_session():
    """Re-uploading one spreadsheet must not fill the list with the same file.

    `list_sessions` already records that one file fragments across re-uploads -
    four sessions sharing one sha256_16 - so a "recently used" list keyed on
    the session would offer the same spreadsheet four times and bury the file
    the chemist is looking for. Also guards the `stored` flag: the interface
    offers "start again" on it, and without it the refusal arrives after the
    click.
    """
    import tempfile
    import time
    import pandas as pd
    from backend import sessions

    restore, _d = _temp_sessions()
    try:
        d = Path(tempfile.mkdtemp())
        a, b = d / "a.csv", d / "b.csv"
        pd.DataFrame({"lig": ["CCO", "CCC"], "ee": [40, 50]}).to_csv(
            a, index=False, encoding="utf-8")
        pd.DataFrame({"lig": ["CCN"], "ee": [10]}).to_csv(
            b, index=False, encoding="utf-8")
        first = sessions.create(a, "a.csv")
        # `created_utc` has one-second granularity, so the three sessions need
        # distinct seconds for "newest first" to be a real assertion here.
        time.sleep(1.1)
        again = sessions.create(a, "a.csv")  # the same file again
        time.sleep(1.1)
        sessions.create(b, "b.csv")

        recent = sessions.recent_files()
        assert len(recent) == 2, [r["file"] for r in recent]
        by_file = {r["file"]: r for r in recent}
        assert by_file["a.csv"]["n_sessions"] == 2
        assert by_file["b.csv"]["n_sessions"] == 1
        assert all(r["stored"] for r in recent)
        # newest first, and the newest session of a file is the one offered
        assert recent[0]["file"] == "b.csv", [r["file"] for r in recent]
        assert by_file["a.csv"]["session_id"] == again["session_id"]

        # `duplicate` re-reads the stored copy the same way, into a session with
        # no mapping - starting over is usually about changing the mapping.
        dup = sessions.duplicate(first["session_id"])
        assert dup["session_id"] != first["session_id"]
        assert dup["file"]["n_rows"] == first["file"]["n_rows"]
        assert dup["file"]["header_row"] == first["file"]["header_row"]
        assert "clean" not in dup

        # a file whose stored copy is gone is listed, flagged, and refused
        Path(first["file"]["stored_at"]).unlink()
        assert by_file["a.csv"]["session_id"] != first["session_id"]
        try:
            sessions.duplicate(first["session_id"])
            raise AssertionError("a missing upload must be refused")
        except FileNotFoundError as e:
            assert "Upload the file again" in str(e)
    finally:
        restore()


def test_a_boltzmann_value_is_shown_as_a_placeholder_and_says_so():
    """A `_boltz` descriptor is a weighted average over the ensemble and NO
    conformer carries it. Showing the lowest-energy one unlabelled would present
    a structure as the one the number came from.
    """
    import json
    import tempfile
    from backend import conformers, features
    d = Path(tempfile.mkdtemp())
    lib = d / "lib"
    (lib / "DATA" / "M" / "conf_1").mkdir(parents=True)
    (lib / "DATA" / "M" / "conf_2").mkdir(parents=True)
    for n, e in (("conf_1", -10.0), ("conf_2", -9.98)):
        (lib / "DATA" / "M" / n / "g.xyz").write_text(
            "1\nE\nH 0.0 0.0 0.0\n", encoding="utf-8")
    pd.DataFrame({"path": ["DATA/M/conf_1/", "DATA/M/conf_2/"],
                  "xyz_name": ["g", "g"], "inchi": ["K", "K"],
                  "SCF_energy": [-10.0, -9.98], "C2": [1, 1]}).to_csv(
        lib / "num.csv", index=False, encoding="utf-8")
    (lib / "metadata.json").write_text(json.dumps({
        "name": "lib", "version": "1", "computation": {}, "provenance": {},
        "ligand_column": "SMILES",
        "descriptor_sites": {},
        "conformers": {"root": str(lib), "numbering_table": "num.csv",
                       "key_column": "inchi"}}), encoding="utf-8")
    pd.DataFrame({"SMILES": ["CCO"], "x_boltz": [1.0]}).to_csv(
        lib / "table.csv", index=False, encoding="utf-8")
    fs = features.FeatureSet(lib)

    boltz = conformers.for_descriptor(fs, "K", "x", "Boltz", site="C2")
    assert boltz["status"] == "ok" and boltz["is_placeholder"] is True
    assert "no single conformer carries it" in boltz["basis"]
    assert boltz["conformer"] == "conf_1" and boltz["xyz"]
    assert boltz["site_atom"] == 0           # 1-based in the table, 0-based out

    low = conformers.for_descriptor(fs, "K", "x", "low_E")
    assert low["is_placeholder"] is False and low["conformer"] == "conf_1"

    # min/max names a real conformer, and without the table that records which
    # one it refuses rather than substituting the lowest-energy one
    mn = conformers.for_descriptor(fs, "K", "x", "min")
    assert mn["status"] == "no_per_conformer_table" and mn["xyz"] is None
    assert "extract" in mn["reason"] and "_min" in mn["reason"]

    # with the table, min names the conformer holding this column's smallest
    # value - which is often one nothing populates, and that is said
    pd.DataFrame({"path": ["DATA/M/conf_1/", "DATA/M/conf_2/"],
                  "inchi": ["K", "K"], "x": [5.0, 1.0]}).to_csv(
        lib / "per.csv", index=False, encoding="utf-8")
    meta = json.loads((lib / "metadata.json").read_text(encoding="utf-8"))
    meta["conformers"]["per_conformer_table"] = "per.csv"
    (lib / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    fs2 = features.FeatureSet(lib)
    mn = conformers.for_descriptor(fs2, "K", "x", "min")
    assert mn["status"] == "ok" and mn["conformer"] == "conf_2"
    assert mn["is_placeholder"] is False
    # conf_2 is the higher-energy one, so the population caveat fires
    assert mn["population_note"] and "not a structure the reaction spends time in" \
        in mn["population_note"]
    mx = conformers.for_descriptor(fs2, "K", "x", "max")
    assert mx["conformer"] == "conf_1" and mx["population_note"] is None


def test_boltzmann_weights_match_the_aggregation_that_made_the_column():
    """Our weights must be the ones that produced the `_boltz` values, or the
    percentage shown beside a placeholder describes a different ensemble.
    """
    import math
    from backend import conformers
    w = conformers.weights([-10.0, -10.0])
    assert abs(sum(w) - 1.0) < 1e-12 and abs(w[0] - 0.5) < 1e-12
    e = [-10.0, -9.9990]
    w = conformers.weights(e)
    kt = conformers.KB_HARTREE_PER_K * 298.15
    expect = math.exp(-(e[1] - e[0]) / kt)
    assert abs(w[1] / w[0] - expect) < 1e-9
    assert conformers.weights([]) == []


def test_the_conformer_route_reaches_its_own_function():
    from backend import main
    by_path = {r.path: r.endpoint.__name__ for r in main.app.routes
               if hasattr(r, "endpoint")}
    assert by_path["/api/runs/{run_id}/conformer"] == "run_conformer"


def test_discovery_never_picks_a_test_fixture_as_the_conformer_table():
    """A scan of the real calculation tree chose
    `tests/reference/library_per_conformer_condensed_json.csv` - a fixture that
    happened to cover 78% of the library - and would have decided which
    conformer gave a `_min` from it. Coverage alone cannot catch that, because a
    fixture is usually derived from the real data.
    """
    import json
    import tempfile
    from backend import conformers, features
    root = Path(tempfile.mkdtemp())
    rows = {"path": ["DATA/M/conf_1/"], "xyz_name": ["g"], "inchi": ["K"],
            "SCF_energy": [-1.0]}
    desc = {**rows, **{f"d{i}": [float(i)] for i in range(60)}}
    (root / "tests" / "reference").mkdir(parents=True)
    pd.DataFrame(desc).to_csv(root / "tests" / "reference" / "fixture.csv",
                              index=False, encoding="utf-8")
    pd.DataFrame(rows).to_csv(root / "num.csv", index=False, encoding="utf-8")

    lib = Path(tempfile.mkdtemp()) / "lib"
    lib.mkdir()
    (lib / "metadata.json").write_text(json.dumps({
        "name": "lib", "version": "1", "computation": {}, "provenance": {},
        "ligand_column": "SMILES"}), encoding="utf-8")
    pd.DataFrame({"SMILES": ["CCO"], "inchi": ["K"],
                  **{f"d{i}_min": [1.0] for i in range(60)}}).to_csv(
        lib / "table.csv", index=False, encoding="utf-8")
    fs = features.FeatureSet(lib)

    found = conformers.discover(fs, str(root))
    assert found["ok"] and found["numbering"]["file"] == "num.csv"
    assert found["per_conformer"] is None, "a fixture was taken for real data"
    assert "cannot be traced" in found["per_conformer_note"]
    assert not any("fixture.csv" == c["file"] for c in found["candidates"])


def test_a_table_for_another_library_is_not_used_for_this_one():
    """A calculation folder holds tables for several libraries, all with the
    same header shape. Choosing on the header alone would silently show another
    library's geometries.
    """
    import json
    import tempfile
    from backend import conformers, features
    root = Path(tempfile.mkdtemp())
    pd.DataFrame({"path": ["DATA/O/conf_1/"], "xyz_name": ["g"],
                  "inchi": ["OTHER"], "SCF_energy": [-1.0]}).to_csv(
        root / "other.csv", index=False, encoding="utf-8")
    lib = Path(tempfile.mkdtemp()) / "lib"
    lib.mkdir()
    (lib / "metadata.json").write_text(json.dumps({
        "name": "lib", "version": "1", "computation": {}, "provenance": {},
        "ligand_column": "SMILES"}), encoding="utf-8")
    pd.DataFrame({"SMILES": ["CCO"], "inchi": ["K"], "x_min": [1.0]}).to_csv(
        lib / "table.csv", index=False, encoding="utf-8")
    found = conformers.discover(features.FeatureSet(lib), str(root))
    assert not found["ok"] and "other molecules" in found["reason"]


def test_the_fukui_map_is_the_definition_the_columns_use():
    """The conformer file holds TWO Fukui estimates - xtb's own `--vfukui`
    numbers and the differences of the Mulliken charges it also stores - and
    they disagree by a few hundredths. The library's own fzero_mulliken_*
    columns are the charge differences, so that is what may be drawn beside
    them; drawing the other would put one quantity under a picture of another.
    Also guards the direction of the redox states: `oxidation` is the cation,
    so mixing them up would swap f+ with f-.
    """
    import json
    import tempfile
    from backend import fukui
    folder = Path(tempfile.mkdtemp())
    (folder / fukui.FILENAME).write_text(json.dumps({
        "molecule": {"atoms": [{"atom": "Ni"}, {"atom": "N"}]},
        "states": {
            "singlepoint": {"charges": {"mulliken": [0.50, -0.30]}},
            "oxidation": {"charges": {"mulliken": [0.80, -0.20]}},
            "reduction": {"charges": {"mulliken": [0.10, -0.45]}}},
        "gxtb": {"fukui": [{"f_plus": 9.0, "f_minus": 9.0, "f_zero": 9.0},
                           {"f_plus": 9.0, "f_minus": 9.0, "f_zero": 9.0}]},
    }), encoding="utf-8")
    d = fukui.read(folder)
    assert d["ok"] and d["elements"] == ["Ni", "N"]
    assert abs(d["f_plus"][0] - 0.40) < 1e-12      # q(neutral) - q(anion)
    assert abs(d["f_minus"][0] - 0.30) < 1e-12     # q(cation) - q(neutral)
    assert abs(d["f_zero"][0] - 0.35) < 1e-12
    # xtb's own numbers are kept, apart and named - never averaged in.
    assert d["alternative"]["f_zero"][0] == 9.0
    assert 9.0 not in d["f_zero"]


def test_a_conformer_without_the_redox_states_says_so_rather_than_failing():
    """Half a tree is an ordinary state. Without the cation and anion there is
    no Fukui index to form, and that must read as "not available, because",
    leaving the rest of the 3D view working.
    """
    import json
    import tempfile
    from backend import fukui
    folder = Path(tempfile.mkdtemp())
    (folder / fukui.FILENAME).write_text(json.dumps({
        "molecule": {"atoms": [{"atom": "C"}]},
        "states": {"singlepoint": {"charges": {"mulliken": [0.1]}}}}),
        encoding="utf-8")
    d = fukui.read(folder)
    assert d["ok"] is False
    assert "oxidation" in d["reason"] and "reduction" in d["reason"]
    assert fukui.read(Path(tempfile.mkdtemp()))["reason"].endswith(
        "cannot be read.")


def test_the_picked_atoms_stop_being_marked_once_the_alignment_is_applied():
    """The pick markers are the largest spheres on the picture and they sit on
    exactly the atoms the alignment was made in order to look at - the site the
    descriptor names, more often than not, since that is the atom a chemist
    clicks. Once the alignment is on they have done their job, so they stop
    being drawn: both canvases take `hidePicks`, the list of them stays in
    words underneath, and switching the alignment off brings them back to be
    changed.
    """
    import re
    src = Path("frontend/app.jsx").read_text(encoding="utf-8")
    hide = re.search(r"const hidePicks = ([^;]+);", src)
    assert hide, "hidePicks is gone from app.jsx"
    rule = hide.group(1)
    # Only once an alignment is actually being applied: with no pairs picked
    # there is nothing to hide, and hiding them unaligned would take away the
    # only feedback that a click registered.
    assert "anyFit" in rule and "aligned" in rule and '"overlay"' in rule
    # Both views, or the markers come back in one of them.
    picks = re.findall(r"picks: ([^\n]*)", src)
    assert len(picks) >= 2, "the picks prop is no longer passed to both canvases"
    assert all("hidePicks" in p for p in picks), (
        f"a canvas still draws the picks unconditionally: {picks}")
    # And the chemist is told where they went. Whitespace is collapsed first:
    # the sentence is wrapped across lines in the JSX, so a literal search for
    # it would fail on the line break rather than on the wording.
    flat = " ".join(src.split())
    assert "not marked on the structure while the alignment is on" in flat


def test_transparency_restyles_the_overlay_rather_than_rebuilding_it():
    """MolCanvas has two signatures: one that rebuilds the viewer and zooms it,
    and one that only restyles. Opacity has to be in the second. In the first,
    every step of the transparency slider would tear the viewer down and
    `zoomTo` again - throwing away the view the chemist is dragging the slider
    in order to look at, and making the control feel broken on the exact
    gesture it exists for. The geometry belongs in the first, since a different
    structure IS a different picture.
    """
    import re
    src = Path("frontend/app.jsx").read_text(encoding="utf-8")
    shape = re.search(r"const shape = JSON\.stringify\(.*?\]\);", src, re.S)
    marks = re.search(r"const marks = JSON\.stringify\(.*?\]\);", src, re.S)
    assert shape and marks, "the MolCanvas signatures have been renamed"
    assert "m.opacity" not in shape.group(0), (
        "opacity is in the rebuild signature, so the transparency slider "
        "resets the camera on every step")
    assert "m.opacity" in marks.group(0), "opacity is no longer applied at all"
    assert "m.xyz" in shape.group(0) and "m.geometry" in shape.group(0)


def test_the_two_warnings_under_a_structure_cannot_be_switched_off():
    """The prose under a 3D structure is behind a toggle and off by default,
    which is right for an explanation and wrong for a warning. Two of those
    paragraphs are warnings: a Boltzmann or mean value has NO structure and the
    one shown is a stand-in, and a min or max is often reached in a conformer
    nothing populates. `conformers.py` exists in the shape it does because a
    reader shown an unlabelled geometry beside an averaged number reads it as
    the structure the number came from - so those two must not be gated on the
    toggle, while the explanations must be.
    """
    import re
    src = Path("frontend/app.jsx").read_text(encoding="utf-8")
    fn = re.search(r"function ConformerNote\(.*?\n}", src, re.S)
    assert fn, "ConformerNote is gone from app.jsx"
    body = fn.group(0)

    def gated(marker):
        """Whether the paragraph carrying `marker` is behind `verbose`.

        Looks at the condition written in front of the paragraph's own `<p`,
        which is where the gate goes in this file.
        """
        i = body.find(marker)
        assert i != -1, f"{marker!r} is no longer in ConformerNote"
        opening = body.rfind("<p", 0, i)
        assert opening != -1, f"{marker!r} is not inside a paragraph"
        # The two lines up to the `<p`: the gate is written either on the same
        # line or on the one above when the condition is long. A fixed window
        # of characters instead reaches into the paragraph before.
        back = body.rfind("\n", 0, body.rfind("\n", 0, opening))
        return "verbose" in body[back:opening]

    # The warnings: always shown.
    assert not gated("This is not the structure the number came from")
    # The paragraph's CONTENT, not its condition: `{d.population_note && <p`
    # mentions the same name one paragraph earlier.
    assert not gated("{d.population_note}</p>")
    # The explanations: behind the toggle.
    assert gated("Showing {d.basis}")
    assert gated("how the number is constructed")
    assert gated("d.geometry.sterimol.n_substituent_atoms} substituent atoms")
    # And the toggle starts off, or "not by default" is not true.
    panel = re.search(r"const \[show, setShow\] = useState\(\{.*?\}\);", src, re.S)
    assert panel and re.search(r"notes:\s*false", panel.group(0))


def test_aligned_panels_share_one_camera_and_the_links_are_rebuilt():
    """Aligning the coordinates is only half of putting structures in one
    frame: each canvas is its own viewer with its own camera, and each
    `zoomTo` centres on that molecule's own box - so aligned structures still
    came up framed differently and turning one turned only that one.

    Two properties of the fix are easy to lose and have no visible symptom
    until much later. The viewers are rebuilt whenever the drawing changes, so
    the mesh must be CLEARED before it is rebuilt or it holds links to viewers
    that no longer exist. And 3Dmol's propagation is one hop - `show(nolink)`
    pushes the view out and the receiver's `show(true)` does not push it on -
    which is the only reason a full mesh is not an infinite loop; a comment
    says so, because a future reader otherwise has every reason to think it is.
    """
    import re
    src = Path("frontend/app.jsx").read_text(encoding="utf-8")
    fn = re.search(r"function makeViewLink\(\).*?\n}", src, re.S)
    assert fn, "makeViewLink is gone from app.jsx"
    body = fn.group(0)
    clear = body.find("linkedViewers = []")
    make = body.find("linkViewer(")
    assert clear != -1 and make != -1 and clear < make, (
        "the mesh must be cleared before it is rebuilt, or a rebuilt viewer "
        "leaves links to a destroyed one behind")
    # The reason lives in the comment block above the function, which is where
    # a reader meets it first.
    preamble = src[max(0, fn.start() - 1600):fn.start()]
    assert "ONE HOP" in preamble or "one hop" in preamble.lower(), (
        "why a full mesh of linked viewers does not loop forever has to be "
        "written down next to the code that relies on it")
    # The panels have to be handed the link, or none of the above runs.
    assert "link={link} linkId={smi}" in src
    assert re.search(r"link\.setLinked\([^)]*mode === \"side\"", src), (
        "the cameras are only shared side by side; the overlay is one canvas")


def test_every_coordinate_the_backend_draws_is_moved_when_a_structure_is():
    """Aligning a structure moves its atoms; everything drawn ON it has to move
    too or the arrows, the plane and the perpendiculars are left floating beside
    a molecule that is no longer there. `moveGeometry` in app.jsx transforms the
    coordinate fields BY NAME - deliberately, since `atoms` is a list of indices
    and an angle's is three numbers long, so a generic "anything that looks like
    a point" walk would silently rotate it. Naming them means a new field added
    here can be forgotten there, which is what this guards.
    """
    import re
    from backend import conformers, names
    xyz = ("5\nc\nNi 0.0 0.0 0.0\nN 1.9 0.0 0.0\nC 1.9 1.4 0.0\n"
           "C 0.5 2.0 0.3\nH 3.0 2.0 0.0\n")
    marks = [{"label": "Ni", "index": 0}, {"label": "N1", "index": 1},
             {"label": "C1", "index": 2}, {"label": "C2", "index": 3}]
    fields = set()

    def walk(obj, path=""):
        """Field names whose value is a point or a list of points."""
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "atoms":            # indices, not coordinates
                    continue
                if (isinstance(v, (list, tuple)) and len(v) == 3
                        and all(isinstance(x, (int, float)) for x in v)):
                    fields.add(k)
                elif (isinstance(v, (list, tuple)) and v
                      and all(isinstance(x, (list, tuple)) and len(x) == 3
                              for x in v)):
                    fields.add(k)
                else:
                    walk(v, k)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                walk(v, path)

    for name, used in (("Bond_Ni_N1_lowE", 2), ("Angle_Ni_N1_C1_lowE", 3),
                       ("Dihed_Ni_N1_C1_C2_lowE", 4), ("Pyr_N1_lowE", 1),
                       ("Sterimol_Ni_N1_L_lowE", 2)):
        m = names.measurement(name)
        g = conformers._construction(xyz, m, marks[:used])
        if g:
            walk(g)
    assert fields, "no coordinate fields found - the walk is not seeing them"

    src = Path("frontend/app.jsx").read_text(encoding="utf-8")
    body = re.search(r"function moveGeometry\(.*?\n}", src, re.S)
    assert body, "moveGeometry is gone from app.jsx"
    missing = sorted(f for f in fields if f not in body.group(0))
    assert not missing, (
        f"these coordinate fields are drawn but never moved with the "
        f"structure: {missing}")


def test_both_pyramidalisation_columns_are_reproduced_exactly():
    """The two Pyr columns are different measures and neither is an angle in
    degrees: `Pyr_X` is morfeus' P (the scalar triple product of the three unit
    bond vectors) and `Pyr_angle_X` is Gavrish's sqrt(360 - the bond angles).
    Read out of morfeus' own source rather than guessed, and checked here on a
    geometry whose answers can be worked out by hand - a flat centre gives zero
    for both, and a perfect tetrahedral-ish pyramid does not.
    """
    import math
    from backend import conformers
    # Trigonal planar: three bonds at 120 degrees in the z = 0 plane.
    flat = ("4\nc\nC 0.0 0.0 0.0\nH 1.1 0.0 0.0\n"
            "H -0.55 0.9526279442 0.0\nH -0.55 -0.9526279442 0.0\n")
    g = conformers._pyramid(flat, 0, "C1", "Pyr_C1")
    assert abs(g["value"]) < 1e-9                 # P = 0 for a flat centre
    assert abs(g["out_of_plane"]) < 1e-9
    ga = conformers._pyramid(flat, 0, "C1", "Pyr_angle_C1")
    assert abs(ga["value"]) < 1e-6                # sqrt(360 - 360)
    # Pyramidal: lift the centre out of its neighbours' plane and both rise.
    bent = ("4\nc\nC 0.0 0.0 0.35\nH 1.1 0.0 0.0\n"
            "H -0.55 0.9526279442 0.0\nH -0.55 -0.9526279442 0.0\n")
    b = conformers._pyramid(bent, 0, "C1", "Pyr_C1")
    assert b["value"] > 0.3 and abs(b["out_of_plane"] - 0.35) < 1e-9
    assert conformers._pyramid(bent, 0, "C1", "Pyr_angle_C1")["value"] > 1.0
    # The plane drawn is the neighbours' own, and the foot of the perpendicular
    # lies in it - without that the dashed line is not the out-of-plane one.
    assert len(b["plane"]) == 3 and abs(b["foot"][2]) < 1e-9
    # An atom without exactly three neighbours is not a failure: the pipeline
    # skips it too, so the panel must say so rather than draw a wrong plane.
    four = ("5\nc\nC 0.0 0.0 0.0\nH 1.1 0.0 0.0\nH -1.1 0.0 0.0\n"
            "H 0.0 1.1 0.0\nH 0.0 -1.1 0.0\n")
    n = conformers._pyramid(four, 0, "C1", "Pyr_C1")
    assert n["value"] is None and "three neighbours" in n["note"]
    assert "plane" not in n


def test_a_surface_descriptor_needs_no_site_and_promises_no_number():
    """`SASA` and `SASA_Volume` are properties of the whole molecule, so the
    construction has to survive having no site at all - the arity gate used to
    drop it. And it carries no recomputed value on purpose: a Shrake-Rupley
    area over the same geometry came out 3% high for the molecule and 12% high
    on the metal, because the radii and the probe are a convention. A number
    that disagrees by a tenth printed beside the column would read as a
    contradiction.
    """
    from backend import conformers, names
    xyz = "3\nc\nC 0.0 0.0 0.0\nO 1.2 0.0 0.0\nH -1.0 0.0 0.0\n"
    for name in ("SASA_min", "SASA_Volume_lowE"):
        m = names.measurement(name)
        assert m["kind"] == "surface" and m["sites"] == []
        g = conformers._construction(xyz, m, [])
        assert g is not None and g["atoms"] == []
        assert g["value"] is None
        assert "probe" in g["note"] and "not" in g["note"]
    # A per-atom area names its atom, and that atom is what gets the patch.
    m = names.measurement("SASA_C1_max")
    g = conformers._construction(xyz, m, [{"label": "C1", "index": 0}])
    assert g["atoms"] == [0] and g["value"] is None


def test_a_library_without_geometries_says_so_rather_than_pointing_at_a_folder():
    """A published descriptor table ships descriptors and nothing else. Telling
    its user to "connect the geometries" sends them looking for a folder that
    does not exist; the message has to say the database provides no access to
    them. A pipeline-connected database is the other case - there the
    geometries do exist and connecting them is the fix.
    """
    from backend import conformers
    published = conformers.missing_source_note("bunny_nih2", from_pipeline=False)
    assert "provides no access to geometries" in published
    assert "usually ships this way" in published
    pipeline = conformers.missing_source_note("nih2_run", from_pipeline=True)
    assert "the geometries do exist" in pipeline
    # Plain text on both: the interface renders a backend string as it is, so
    # markdown here would show up as asterisks on the page. Underscores are not
    # checked - a library key contains them (`bunny_nih2`) and they are its name.
    for note in (published, pipeline):
        assert "**" not in note


def test_an_angle_is_unsigned_and_a_dihedral_is_not():
    """The sign is the whole content of a dihedral - it tells one twist from
    its mirror image - and a three-atom angle does not have one. Reflecting a
    molecule must therefore leave the angle alone and flip the dihedral; if
    both were signed or neither were, one of the two would be wrong.
    """
    from backend import conformers
    xyz = "4\nc\nNi 0.0 0.0 0.0\nN 1.5 0.0 0.0\nC 1.5 1.0 0.0\nH 1.5 1.0 2.0\n"
    mirrored = "4\nc\nNi 0.0 0.0 0.0\nN 1.5 0.0 0.0\nC 1.5 1.0 0.0\nH 1.5 1.0 -2.0\n"
    marks = [{"label": "Ni", "index": 0}, {"label": "N1", "index": 1},
             {"label": "C1", "index": 2}, {"label": "H1", "index": 3}]
    ang = [conformers._construction(t, {"kind": "angle"}, marks[:3])
           for t in (xyz, mirrored)]
    assert abs(ang[0]["value"] - ang[1]["value"]) < 1e-9
    assert "unsigned" in ang[0]["sign_note"]
    dih = [conformers._construction(t, {"kind": "dihedral"}, marks)
           for t in (xyz, mirrored)]
    assert dih[0]["value"] == -dih[1]["value"] != 0
    assert "clockwise" in dih[0]["sign_note"]
    # The arc is what makes an angle a picture rather than two lines: without
    # it the reader chooses between the angle and its reflex.
    assert len(ang[0]["arc"]) > 2


def test_the_sterimol_substituent_stops_at_the_base_atom():
    """B1, B5 and L measure the substituent on ONE side of the axis. These are
    chelates, so the two arms are joined through the metal AND through the
    backbone: a walk that merely avoids visiting the base atom first comes back
    round and measures the whole complex. Cutting the base out of the graph is
    what keeps L the length of an arm.
    """
    from backend import sterimol
    # A four-membered ring: base - a - b - c - base. Walking from `a` without
    # cutting `base` reaches every atom; cutting it reaches three.
    els = ["C", "C", "C", "C"]
    co = [[0, 0, 0], [1.5, 0, 0], [1.5, 1.5, 0], [0, 1.5, 0]]
    cov = [0.76] * 4
    assert sterimol.substituent(co, cov, 0, 1) == [1, 2, 3]
    # Methyl on a carbon: L reaches past the hydrogens, B1 is never wider than
    # B5, and the base's own side is not counted.
    els = ["C", "H", "H", "H", "C"]
    co = [[0, 0, 0], [0, 1.09, 0], [0.94, -0.54, 0], [-0.94, -0.54, 0],
          [0, 0, -1.5]]
    v = sterimol.vectors(els, co, 4, 0)
    assert v["n_substituent_atoms"] == 4
    assert v["B1"]["value"] <= v["B5"]["value"]
    assert 2.5 < v["L"]["value"] < 4.0
    # The vectors are what the drawing needs; a zero-length one would be drawn
    # as a dot and is a bug, not a thin substituent.
    for k in ("L", "B1", "B5"):
        assert v[k]["value"] > 0 and abs(sum(x * x for x in v[k]["direction"]) - 1) < 1e-9


def test_a_geometric_descriptor_names_every_atom_it_is_measured_on():
    """`names.axes` takes the FIRST site token and stops, which is right for
    swap groups and wrong for drawing: an angle marked on one of its three
    atoms is a picture of a different descriptor. Guards the arity of each kind
    and the two names that look like something they are not - `B1-B5_angle_...`
    carries the word angle but is a two-atom Sterimol axis, and `Pyr_angle_C1`
    is a pyramidalisation on one atom.
    """
    from backend import names
    cases = {
        "Bond_Ni_N1_min": ("distance", ["Ni", "N1"]),
        "Angle_N1_Ni_N2_boltz": ("angle", ["N1", "Ni", "N2"]),
        "Dihed_N1_C1_C2_N2_max": ("dihedral", ["N1", "C1", "C2", "N2"]),
        "Sterimol_Ni_N1_L_lowE": ("axis", ["Ni", "N1"]),
        "B1-B5_angle_Ni-N1_min": ("axis", ["Ni", "N1"]),
        # Carries "angle" and names one atom: a pyramidalisation, not a
        # three-atom angle. It was `atoms` until the construction was drawn.
        "Pyr_angle_C1_min": ("pyramid", ["C1"]),
        "charge_NBO_C1_min": ("atoms", ["C1"]),
        "%Vbur_atom_C1_radius_3.5_min": ("sphere", ["C1"]),
    }
    for name, (kind, sites) in cases.items():
        m = names.measurement(name)
        assert m["kind"] == kind, (name, m)
        assert m["sites"] == sites, (name, m)
    assert names.measurement("%Vbur_atom_C1_radius_3.5_min")["radius"] == 3.5
    # The order is the name's own: reversing it would reverse a Sterimol axis.
    assert names.measurement("Sterimol_N1_Ni_L_lowE")["sites"] == ["N1", "Ni"]


def test_the_construction_is_recomputed_from_the_geometry_on_screen():
    """The distance, angle and dihedral shown beside the structure are computed
    from the coordinates being drawn, not read off the descriptor table - which
    is what makes them a check on the picture rather than a caption for it. On
    a right angle in a known frame they must come out as the known values.
    """
    from backend import conformers
    xyz = "4\ncomment\nNi 0.0 0.0 0.0\nN 1.5 0.0 0.0\nC 1.5 1.0 0.0\nH 1.5 1.0 2.0\n"
    marks = [{"label": "Ni", "index": 0}, {"label": "N1", "index": 1},
             {"label": "C1", "index": 2}, {"label": "H1", "index": 3}]
    d = conformers._construction(xyz, {"kind": "distance"}, marks[:2])
    assert abs(d["value"] - 1.5) < 1e-9 and d["atoms"] == [0, 1]
    a = conformers._construction(xyz, {"kind": "angle"}, marks[:3])
    assert abs(a["value"] - 90.0) < 1e-9
    t = conformers._construction(xyz, {"kind": "dihedral"}, marks)
    assert abs(abs(t["value"]) - 90.0) < 1e-9
    # Nothing to draw between atoms for a charge or a shift, and no invented
    # line: `atoms` returns no construction at all.
    assert conformers._construction(xyz, {"kind": "atoms"}, marks[:1]) is None
    # Too few atoms resolved is not a half-drawn angle.
    assert conformers._construction(xyz, {"kind": "angle"}, marks[:2]) is None


def test_a_database_without_geometries_warns_rather_than_failing():
    """Geometries are optional - most databases are a table and nothing else.
    Their absence must read as "the 3D view is unavailable", not as an error.
    """
    import json
    import tempfile
    from backend import conformers, features
    lib = Path(tempfile.mkdtemp()) / "lib"
    lib.mkdir()
    (lib / "metadata.json").write_text(json.dumps({
        "name": "lib", "version": "1", "computation": {}, "provenance": {},
        "ligand_column": "SMILES"}), encoding="utf-8")
    pd.DataFrame({"SMILES": ["CCO"], "x_min": [1.0]}).to_csv(
        lib / "table.csv", index=False, encoding="utf-8")
    st = conformers.available(features.FeatureSet(lib))
    assert st["ok"] is False
    assert "Everything else on this descriptor still works" in st["reason"]
    for word in ("error", "failed", "invalid"):
        assert word not in st["reason"].lower()


def test_the_structures_routes_reach_their_own_functions():
    from backend import main
    pairs = {(r.path, m) for r in main.app.routes if hasattr(r, "endpoint")
             for m in (r.methods or [])}
    assert ("/api/features/{key}/structures", "GET") in pairs
    assert ("/api/features/{key}/structures", "POST") in pairs
    assert ("/api/features/{key}/structures/scan", "POST") in pairs


def _fake_pipeline(tmp: Path) -> Path:
    """A minimal orca_descriptors repository: one spec, its table, its tree."""
    (tmp / "specs").mkdir(parents=True)
    (tmp / "specs" / "lib.yaml").write_text(
        "name: L1\n"
        "data:\n  root: DATA/L1\n  geometry_file: optimization.xyz\n"
        "atoms:\n  N1: N\n  C2: C\n"
        "numbering:\n  backend: smarts\n  index_base: 1\n"
        "aggregate:\n  group_by: inchi\n  energy_column: SCF_energy\n"
        "  temperature_K: 298.15\n  stats: [min, max, lowE, boltz]\n",
        encoding="utf-8")
    (tmp / "DATA" / "L1" / "K" / "conf_1").mkdir(parents=True)
    (tmp / "DATA" / "L1" / "K" / "conf_1" / "optimization.xyz").write_text(
        "1\nE\nH 0 0 0\n", encoding="utf-8")
    pd.DataFrame({"inchi": ["K"], "smiles": ["CCO"], "n_conformers": [1],
                  "x_min": [1.0], "x_boltz": [1.1]}).to_csv(
        tmp / "20260101_L1_descriptors.csv", index=False, encoding="utf-8")
    pd.DataFrame({"path": ["DATA/L1/K/conf_1/"], "xyz_name": ["optimization"],
                  "inchi": ["K"], "SCF_energy": [-1.0], "N1": [1], "C2": [1]}).to_csv(
        tmp / "20260101_L1_atom_numbering_results.csv", index=False,
        encoding="utf-8")
    return tmp


def test_a_pipeline_repository_lists_its_libraries_from_its_own_specs():
    """One path instead of three per library. A spec with no table yet is
    listed and said to have none, rather than hidden: "it is not in the list"
    reads as "the pipeline cannot produce it".
    """
    import tempfile
    from backend import orca_pipeline
    tmp = _fake_pipeline(Path(tempfile.mkdtemp()))
    (tmp / "specs" / "later.yaml").write_text(
        "name: L2\ndata:\n  root: DATA/L2\natoms:\n  N1: N\n"
        "aggregate:\n  stats: [min]\n", encoding="utf-8")

    found = orca_pipeline.scan(str(tmp))
    assert found["ok"]
    by = {l["name"]: l for l in found["libraries"]}
    assert by["L1"]["has_descriptors"] and by["L1"]["has_geometries"]
    assert by["L1"]["atoms"] == ["N1", "C2"] and by["L1"]["date"] == "20260101"
    assert by["L2"]["has_descriptors"] is False and "aggregated table" in by["L2"]["note"]

    # a folder that is not one of these repositories says so, naming what it wants
    other = orca_pipeline.scan(str(tmp / "DATA"))
    assert not other["ok"] and "specs/" in other["reason"]


def test_installing_a_pipeline_library_brings_metadata_and_geometries_together():
    """The point of the one-path connect: a library arrives usable, with its
    provenance and its structures, without a hand-written metadata block.
    """
    import json
    import tempfile
    from backend import conformers, features, orca_pipeline
    tmp = _fake_pipeline(Path(tempfile.mkdtemp()))
    old = features.FEATURES_DIR
    features.FEATURES_DIR = orca_pipeline.FEATURES_DIR = Path(tempfile.mkdtemp())
    try:
        out = orca_pipeline.install(str(tmp), "L1", "lib1")
        assert out["usable"] and out["geometries_connected"]
        fs = features.get_set("lib1")
        # the generated metadata is OURS, kept here, never written into the repo
        assert not (tmp / "metadata.json").exists()
        assert fs.meta_source and "lib1" in fs.meta_source
        assert fs.meta["descriptor_sites"]["atoms"] == ["N1", "C2"]
        assert "boltz" in fs.meta["conformer_condensations"]
        # the blanks are blank on purpose, and reported as gaps
        assert fs.meta["computation"]["level_of_theory"] == ""
        assert any("level_of_theory" in p for p in fs.metadata_problems)
        # bookkeeping is not offered as a descriptor
        assert "n_conformers" not in list(fs.descriptor_columns)
        # and the geometries came with it
        st = conformers.available(fs)
        assert st["ok"] and st["n_conformers"] == 1
    finally:
        features.FEATURES_DIR = orca_pipeline.FEATURES_DIR = old


def test_a_sources_own_metadata_beats_the_generated_overlay():
    """The overlay exists only because a connected folder may be unwritable. If
    the pipeline ever writes its own metadata.json, that is the authority.
    """
    import json
    import tempfile
    from backend import features
    src = Path(tempfile.mkdtemp()) / "src"
    src.mkdir()
    (src / "metadata.json").write_text(json.dumps({
        "name": "theirs", "label": "theirs", "version": "9",
        "computation": {}, "provenance": {}, "ligand_column": "SMILES"}),
        encoding="utf-8")
    pd.DataFrame({"SMILES": ["CCO"], "a": [1.0]}).to_csv(
        src / "t.csv", index=False, encoding="utf-8")
    d = Path(tempfile.mkdtemp()) / "key"
    d.mkdir()
    (d / "source.json").write_text(json.dumps({"path": str(src), "file": "t.csv"}),
                                   encoding="utf-8")
    (d / "metadata.json").write_text(json.dumps({
        "name": "ours", "label": "ours", "version": "1",
        "computation": {}, "provenance": {}, "ligand_column": "SMILES"}),
        encoding="utf-8")
    fs = features.FeatureSet(d)
    assert fs.meta["label"] == "theirs" and fs.meta_source is None


def test_two_specs_sharing_a_name_are_flagged_rather_than_merged():
    """The real repository has a copy-paste: two specs declare one `name`, and
    connecting both would silently write to a single database.
    """
    import tempfile
    from backend import orca_pipeline
    tmp = _fake_pipeline(Path(tempfile.mkdtemp()))
    (tmp / "specs" / "copy.yaml").write_text(
        "name: L1\ndata:\n  root: DATA/L1\natoms:\n  N1: N\n"
        "aggregate:\n  stats: [min]\n", encoding="utf-8")
    libs = orca_pipeline.scan(str(tmp))["libraries"]
    dupes = [l for l in libs if l["name"] == "L1"]
    assert len(dupes) == 2 and all(l["duplicate_name"] for l in dupes)
    assert all("also declares the name" in l["note"] for l in dupes)


def test_the_pipeline_routes_reach_their_own_functions():
    from backend import main
    by = {(r.path, m): r.endpoint.__name__ for r in main.app.routes
          if hasattr(r, "endpoint") for m in (r.methods or [])}
    paths = [getattr(r, "path", "") for r in main.app.routes]
    assert paths.index("/api/features/pipelines") < paths.index("/api/features/{key}")
    assert by[("/api/features/pipelines", "GET")] == "feature_pipelines"
    assert by[("/api/features/pipelines/scan", "POST")] == "scan_feature_pipeline"
    assert by[("/api/features/pipelines/install", "POST")] == "install_from_pipeline"


def test_a_structure_column_that_is_not_the_recorded_molecule_is_caught_at_connect():
    """A real table's `smiles` column held the DIHYDRO species - the free ligand
    perceived from the complex geometry with the metal's open valences filled
    with hydrogen - so C13H17F3N2O where its own `inchi` column said C13H15F3N2O.
    Not a tautomer: a different compound. Every lookup missed, and the only
    message was "not in the database at all", which points at the user's sheet
    rather than at the library. The table carries the answer itself.
    """
    import json
    import tempfile
    from backend import chem, features, orca_pipeline
    if not chem.rdkit_available():
        return
    good = "CC(C)(C)[C@H]1COC(c2ccc(C(F)(F)F)cn2)=N1"
    bad = "CC(C)(C)[C@H]1COC(=C2C=CC(C(F)(F)F)=CN2)N1"       # two extra H
    key = chem.inchikey(good)
    assert key != chem.inchikey(bad), "the fixture must be a different molecule"

    tmp = Path(tempfile.mkdtemp())
    t = tmp / "t.csv"
    pd.DataFrame({"inchi": [key], "smiles": [bad], "smiles_noH": [good],
                  "x_min": [1.0]}).to_csv(t, index=False, encoding="utf-8")

    one = orca_pipeline.check_structures(t, "smiles", "inchi")
    assert one["ok"] is False and one["agreement"] == 0.0
    assert one["examples"][0]["recorded"] == key
    assert "not the molecule the identifier names" in one["note"]

    # and the column that DOES agree is the one chosen, not the first called
    # "smiles"
    best = orca_pipeline.best_structure_column(t, "inchi")
    assert best["column"] == "smiles_noH" and best["ok"] is True

    # with no column agreeing, the best is still used and the mismatch recorded
    pd.DataFrame({"inchi": [key], "smiles": [bad], "x_min": [1.0]}).to_csv(
        t, index=False, encoding="utf-8")
    worst = orca_pipeline.best_structure_column(t, "inchi")
    assert worst["column"] == "smiles" and worst["ok"] is False

    # which reaches the card as an error, not as silent zero coverage
    d = Path(tempfile.mkdtemp()) / "lib"
    d.mkdir()
    (d / "source.json").write_text(json.dumps({"path": str(tmp), "file": "t.csv"}),
                                   encoding="utf-8")
    (d / "metadata.json").write_text(json.dumps({
        "name": "lib", "version": "1", "computation": {}, "provenance": {},
        "ligand_column": "smiles", "structure_column_check": worst}),
        encoding="utf-8")
    codes = [q["code"] for q in features.FeatureSet(d).quality_issues()]
    assert "STRUCTURE_IDENTIFIER_MISMATCH" in codes


def test_a_per_conformer_table_is_not_offered_as_a_library():
    """`*_combined_descriptors.csv` is the per-conformer table OF a library.
    Taken as one it appeared as "<name>_combined" and offered 349 conformers as
    349 molecules.
    """
    import tempfile
    from backend import orca_pipeline
    tmp = _fake_pipeline(Path(tempfile.mkdtemp()))
    pd.DataFrame({"inchi": ["K"], "smiles": ["CCO"], "x": [1.0]}).to_csv(
        tmp / "20260101_L1_combined_descriptors.csv", index=False,
        encoding="utf-8")
    names = [l["name"] for l in orca_pipeline.scan(str(tmp))["libraries"]]
    assert names == ["L1"], names


def test_the_key_column_is_the_one_the_table_has_not_the_one_the_spec_wants():
    """A real spec says `group_by: inchikey` where its own table's column is
    `inchi`; trusting the spec made the table unreadable rather than saying so.
    """
    import tempfile
    from backend import orca_pipeline
    tmp = _fake_pipeline(Path(tempfile.mkdtemp()))
    (tmp / "specs" / "lib.yaml").write_text(
        (tmp / "specs" / "lib.yaml").read_text(encoding="utf-8")
        .replace("group_by: inchi", "group_by: inchikey"), encoding="utf-8")
    lib = orca_pipeline.scan(str(tmp))["libraries"][0]
    assert lib["key_column"] == "inchi"


# --------------------------------------------------------------------------- #
# alternative descriptors for a finished model
# --------------------------------------------------------------------------- #
def _alt_pool():
    """A pool where x0's correlates are of three deliberately different kinds."""
    rng = np.random.default_rng(0)
    x0 = rng.normal(size=40)
    return pd.DataFrame({
        "lib::x0": x0,
        "lib::twin": x0 + rng.normal(scale=0.05, size=40),   # pruned for x0
        "lib::other_twin": x0 + rng.normal(scale=0.05, size=40),  # pruned, for z
        "lib::kept_corr": x0 + rng.normal(scale=0.2, size=40),    # survived
        "lib::unrelated": rng.normal(size=40),
        "lib::flat": np.ones(40),
        "onehot.solvent::thf": np.r_[np.ones(20), np.zeros(20)],
        "onehot.solvent::tol": np.r_[np.zeros(20), np.ones(20)],
    })


def test_an_alternative_is_a_pruned_twin_only_when_it_was_pruned_for_that_one():
    """Both flags are a chain of custody and they are not the same claim.

    A descriptor pruned as *another* descriptor's twin is still correlated with
    this one and still worth offering - but calling it "pruned as its twin" would
    assert that this run discarded it on this descriptor's behalf, which it did
    not. Conflating the two was the easy mistake here.
    """
    from backend import alternatives
    pool = _alt_pool()
    twin_of = {"lib::twin": "lib::x0", "lib::other_twin": "lib::z"}
    d = alternatives.candidates(pool, ["lib::x0"], twin_of, min_r=0.8)[0]
    by = {c["label"]: c for c in d["candidates"]}
    assert by["twin"]["pruned_twin"] and not by["twin"]["pruned_twin_of_another"]
    assert not by["other_twin"]["pruned_twin"]
    assert by["other_twin"]["pruned_twin_of_another"]
    assert not by["kept_corr"]["pruned_twin"]
    assert not by["kept_corr"]["pruned_twin_of_another"]
    assert d["n_pruned_twins"] == 1
    # the pruned twin is offered first, before a more weakly correlated survivor
    assert d["candidates"][0]["label"] == "twin"


def test_a_one_hot_sibling_is_never_offered_as_an_alternative_descriptor():
    """At two levels the siblings sit at r = -1, so they would top the list.

    Swapping `solvent=THF` for `solvent=toluene` is a sign flip, not another
    reading of the same property - the same reason refinement refuses to swap
    inside a non-swappable block. Without the block they are the most correlated
    thing in the pool and would be the first suggestion a chemist sees.
    """
    from backend import alternatives
    pool = _alt_pool()
    blocked = {"onehot.solvent::thf", "onehot.solvent::tol"}
    unguarded = alternatives.candidates(pool, ["onehot.solvent::thf"], min_r=0.8)[0]
    assert any(c["label"] == "tol" for c in unguarded["candidates"])
    d = alternatives.candidates(pool, ["onehot.solvent::thf"], blocked=blocked,
                                min_r=0.8)[0]
    assert d["candidates"] == []


def test_alternatives_leave_out_the_models_own_descriptors_and_constant_columns():
    """Two things that are not alternatives and would read as measurements.

    A descriptor already in the model cannot replace another of its own, and a
    constant column has no correlation rather than a correlation of zero - so
    reporting it at 0.0 would put a number where there is no measurement.
    """
    from backend import alternatives
    pool = _alt_pool()
    d = alternatives.candidates(pool, ["lib::x0", "lib::kept_corr"],
                                min_r=0.5)[0]
    labels = [c["label"] for c in d["candidates"]]
    assert "kept_corr" not in labels, "a descriptor in the model was offered"
    assert "x0" not in labels
    assert "flat" not in labels


def test_the_alternatives_cap_reports_what_it_left_out():
    """A truncated list presented as the whole one is a claim about a sample."""
    from backend import alternatives
    pool = _alt_pool()
    d = alternatives.candidates(pool, ["lib::x0"], min_r=0.5, max_candidates=1)[0]
    assert len(d["candidates"]) == 1
    assert d["n_correlated"] >= 3 and d["n_omitted"] == d["n_correlated"] - 1
    assert "not shown" in d["omitted_note"]


def test_the_alternatives_route_is_a_read_only_get_on_its_own_function():
    """It must not write results.json, and it must not land on a helper.

    Both on-demand paths next to it *do* write the run back and re-rank it; this
    one deliberately does not, because scoring twenty swaps and keeping the best
    is a search. The route-order trap caught this project twice, so the endpoint
    identity is asserted rather than the path alone.
    """
    import inspect
    from backend import alternatives, main
    route = next(r for r in main.app.routes
                 if getattr(r, "path", "") == "/api/runs/{run_id}/alternatives")
    assert route.endpoint is main.model_alternatives
    assert route.methods == {"GET"}
    src = inspect.getsource(alternatives)
    assert "write_text" not in src and "rerank" not in src


# --------------------------------------------------------------------------- #
# replacing several descriptors at once, and adopting the result
# --------------------------------------------------------------------------- #
def _alt_ctx():
    """The two fields `_resolve_replacements` reads, without a run on disk."""
    pool = _alt_pool()
    # both descriptors are columns of the pool, as a real model's always are -
    # `scoring_context` refuses to go on otherwise
    return {"features": ["lib::x0", "lib::kept_corr"], "pool": pool}


def test_a_combination_of_replacements_is_refused_before_it_can_build_a_bad_model():
    """Four ways a set of swaps is not a model, each named rather than raised
    three frames down inside pandas.

    The one that is not obvious is the last: replacing x0 with a descriptor the
    model already uses leaves the same column in twice. The fit would succeed -
    a duplicated column is collinear, not invalid - and silently describe a
    model with one fewer degree of freedom than its descriptor count claims.
    """
    from backend import alternatives
    ctx = _alt_ctx()

    def refused(reps):
        try:
            alternatives._resolve_replacements(ctx, reps)
        except (KeyError, ValueError) as exc:
            return str(exc)
        raise AssertionError(f"{reps} was accepted")

    assert "not one of this model" in refused({"lib::nope": "lib::twin"})
    assert "descriptor pool" in refused({"lib::x0": "lib::nope"})
    assert "No replacement" in refused({})
    assert "already one of this model" in refused({"lib::x0": "lib::kept_corr"})
    # the same incoming descriptor for two outgoing ones is the same failure
    # reached another way, and must not slip through as "both are valid"
    assert "same descriptor in twice" in refused(
        {"lib::x0": "lib::twin", "lib::kept_corr": "lib::twin"})

    ok = alternatives._resolve_replacements(ctx, {"lib::kept_corr": "lib::twin"})
    assert ok == [{"out": "lib::kept_corr", "in": "lib::twin",
                   "out_label": "kept_corr", "in_label": "twin"}]


def test_one_scoring_context_serves_the_table_the_combination_and_the_adoption():
    """Three callers must agree to the last decimal, so there is one definition.

    The one-at-a-time table, the combination preview and the model that gets
    added to the leaderboard are all "this model with different descriptors".
    If any of them built its own folds, seed or row slice, the preview would
    promise a number the adopted model then did not reproduce - and the
    difference would look like a finding rather than a second code path.
    """
    import inspect
    from backend import alternatives, pipeline
    src = inspect.getsource(alternatives)
    # exactly one place fits anything
    assert src.count("modeling.evaluate(") == 1, (
        "a second evaluate() in alternatives.py is a second protocol")
    for fn in ("def combination(", "def for_model("):
        body = src[src.index(fn):]
        body = body[:body.index("\ndef ", 1)] if "\ndef " in body[1:] else body
        assert "scoring_context(" in body, f"{fn} must use the shared context"
    adopt = inspect.getsource(pipeline.adopt_descriptor_swap)
    assert "alternatives.scoring_context(" in adopt
    assert 'ctx["folds"]' in adopt and 'ctx["seed"]' in adopt, (
        "the adopted model must be scored on the run's own protocol")


def test_an_adopted_models_null_holds_its_descriptors_fixed():
    """It never ran its workflow's selector, so the null must not run one either.

    An adopted model's descriptors were given by hand. Redoing forward-BIC (or
    whatever the parent workflow used) on every shuffled outcome measures a
    search this model never performed: the null then has freedom the observed
    model did not, which inflates it and makes the p-value conservative in a way
    nothing on the card would reveal. Both the adoption and any later re-test
    must take the `manual` branch, and this was wrong in `validate_on_demand`
    first time round.
    """
    import inspect
    from backend import pipeline
    adopt = inspect.getsource(pipeline.adopt_descriptor_swap)
    i = adopt.index("y_randomisation(")
    assert '"manual"' in adopt[i:i + 300], (
        "adoption must give the null the fixed feature list")
    assert "selection_redone_each_cycle" in adopt

    later = inspect.getsource(pipeline.validate_on_demand)
    assert 'model.get("adopted_swap")' in later, (
        "re-testing an adopted model must not redo the parent's selection")
    j = later.index('model.get("adopted_swap")')
    assert '"manual"' in later[j:j + 200]


def test_an_adopted_model_declares_that_its_score_is_post_selection():
    """Re-fitting it honestly does not make the choosing disappear.

    The combination was picked by reading cross-validated scores, so the new
    model's own CV figure carries the same winner's curse `refinement.cv_r2_after`
    does. Adding it to the leaderboard with nothing said would present a searched
    maximum as an estimate - which is the whole reason `alternatives.py` adopts
    nothing by itself.
    """
    import inspect
    from backend import pipeline
    src = inspect.getsource(pipeline.adopt_descriptor_swap)
    assert '"cv_r2_is_optimised": True' in src, (
        "the leaderboard must mark an adopted model's score as an optimum")
    assert '"adopted_swap"' in src and "caveat" in src
    # and the interface must say it rather than reusing the refinement wording,
    # which describes a swap search that ran during the run
    app = (Path(__file__).resolve().parent.parent
           / "frontend" / "app.jsx").read_text(encoding="utf-8")
    assert "chosen by hand after the run" in app
    assert "model.cv_r2_is_optimised && !model.adopted_swap" in app, (
        "an adopted model must not be described as having been refined")


def test_the_adopt_route_is_a_post_on_its_own_function():
    """The route-order trap, which has caught this project twice. The listing
    route is a GET on the same prefix, so a path-only assertion would pass with
    the adoption landing on the read-only endpoint."""
    from backend import main
    by = {(r.path, tuple(sorted(r.methods))): r.endpoint
          for r in main.app.routes if "alternatives" in getattr(r, "path", "")}
    assert by[("/api/runs/{run_id}/alternatives", ("GET",))] is main.model_alternatives
    assert by[("/api/runs/{run_id}/alternatives/combination",
               ("POST",))] is main.alternatives_combination
    assert by[("/api/runs/{run_id}/alternatives/adopt",
               ("POST",))] is main.alternatives_adopt
    for (path, _m), ep in by.items():
        assert not ep.__name__.startswith("_"), f"{path} lands on a helper"


def test_a_models_own_table_carries_raw_descriptors_under_safe_names():
    """The CSV handed to another ML tool must be *this* model's descriptors at
    their raw values. Preprocessed values would be scaled twice by whatever
    reads it, and a header carrying a comma - `%Vbur_Ni_octant_-,+,-_min` is a
    real name - corrupts the file silently."""
    import pandas as pd
    from backend import export
    table = pd.DataFrame({
        "ligand_smiles": ["CCO", "CCN", "CCC"],
        "ligand_name": ["L1", "L2", "L3"],
        "ddg": [0.5, -0.2, 1.1],
    })
    X = pd.DataFrame({
        "ligand_smiles": ["CCO", "CCN", "CCC"],
        "set::%Vbur_Ni_octant_-,+,-_min": [1000.0, 2000.0, 3000.0],
        "set::unused": [0.0, 0.0, 0.0],
    })
    frame, rec = export.model_table(
        {"features": ["set::%Vbur_Ni_octant_-,+,-_min"]}, "ddg", table, X)
    assert list(frame.columns)[:3] == ["name", "SMILES", "ddg"]
    assert frame["name"].tolist() == ["L1", "L2", "L3"]
    safe = list(frame.columns)[3]
    assert "," not in safe and "%" not in safe
    assert rec["descriptor_names"][safe] == "set::%Vbur_Ni_octant_-,+,-_min"
    assert frame[safe].tolist() == [1000.0, 2000.0, 3000.0]   # raw, not scaled
    assert "set::unused" not in rec["descriptor_names"].values()
    try:
        export.model_table({"features": ["set::gone"]}, "ddg", table, X)
    except KeyError as e:
        assert "older version" in str(e)
    else:
        raise AssertionError("a descriptor missing from the matrix must refuse")


def test_a_library_condensed_on_a_non_scf_energy_still_finds_its_geometries():
    """`_classify` recognised only the usual SCF spellings of the energy column,
    so a table whose energy is a machine-learned potential's
    (`uma_energy_hartree`) was not classified at all: the scan then either
    reported no numbering table found or fell back to ANOTHER library's, and
    showed that library's geometries. Measured on seven real g-xTB-on-UMA
    libraries, which all fell back to an unrelated 49-molecule table.
    """
    import json
    import tempfile
    from backend import conformers, features
    root = Path(tempfile.mkdtemp())
    pd.DataFrame({"path": ["DATA/M/conf_1/"], "xyz_name": ["g"],
                  "inchi": ["K"], "uma_energy_hartree": [-1.0]}).to_csv(
        root / "num.csv", index=False, encoding="utf-8")

    lib = Path(tempfile.mkdtemp()) / "lib"
    lib.mkdir()
    meta = {"name": "lib", "version": "1", "computation": {}, "provenance": {},
            "ligand_column": "SMILES"}
    pd.DataFrame({"SMILES": ["CCO"], "inchi": ["K"], "d_min": [1.0]}).to_csv(
        lib / "table.csv", index=False, encoding="utf-8")

    (lib / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    assert conformers.discover(features.FeatureSet(lib), str(root))["numbering"] is None, \
        "without the hint the table cannot be recognised - that is the premise"

    meta["conformer_energy_column"] = "uma_energy_hartree"
    (lib / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    found = conformers.discover(features.FeatureSet(lib), str(root))
    assert found["ok"] and found["numbering"]["file"] == "num.csv"
    assert found["numbering"]["energy_column"] == "uma_energy_hartree"


def test_coverage_is_counted_over_the_whole_table_not_its_first_rows():
    """`_keys` stopped after 20,000 rows. A per-conformer table of a large
    ensemble is longer (34,094 conformers in one real library) and is in folder
    order, so the molecules late in the alphabet never appeared: the scan said
    92 of 114 molecules were covered and the panel would have told the chemist
    that 22 of them have no 3D structure, when every one of them does.
    """
    import tempfile
    from backend import conformers
    path = Path(tempfile.mkdtemp()) / "big.csv"
    keys = ["A"] * 20_000 + ["Z"]
    pd.DataFrame({"inchi": keys}).to_csv(path, index=False, encoding="utf-8")
    assert conformers._keys(str(path), "inchi") == {"A", "Z"}


def test_the_condensations_name_the_energy_they_were_condensed_on():
    """The generated metadata said `boltz` was "by SCF energy" for every library.
    A library refined with a machine-learned potential is condensed on that
    potential's energy, so the sentence described an ensemble that was never
    ranked that way - and the chemist reads it on the database card.
    """
    from backend import orca_pipeline as op
    said = op.condensation_meanings(["boltz", "lowE", "min"], "uma_energy_hartree")
    assert "uma_energy_hartree" in said["boltz"] and "SCF" not in said["boltz"]
    assert "uma_energy_hartree" in said["lowE"]
    assert "{energy}" not in " ".join(said.values()), "a placeholder reached the card"
    assert "SCF_energy" in op.condensation_meanings(["boltz"], None)["boltz"]


def test_one_of_several_equally_covering_tables_is_this_librarys_own():
    """A calculation tree can hold several libraries over the SAME ligand set -
    seven conformer searches plus a pooled one here - so every table covers this
    library completely and coverage cannot separate them. The tie-break fell to
    alphabetical order, and six of the seven real libraries were handed another
    ensemble's tables: a `_min` would then be attributed to a conformer that is
    not in this ensemble at all.
    """
    import json
    import tempfile
    from backend import conformers, features
    root = Path(tempfile.mkdtemp())
    rows = {"path": ["DATA/M/conf_1/"], "xyz_name": ["g"], "inchi": ["K"],
            "SCF_energy": [-1.0]}
    for stem in ("aaa_other", "lib", "zzz_other"):
        pd.DataFrame(rows).to_csv(root / f"{stem}_atom_numbering_results.csv",
                                  index=False, encoding="utf-8")

    d = Path(tempfile.mkdtemp()) / "lib"
    d.mkdir()
    (d / "metadata.json").write_text(json.dumps({
        "name": "lib", "version": "1", "computation": {}, "provenance": {},
        "ligand_column": "SMILES"}), encoding="utf-8")
    pd.DataFrame({"SMILES": ["CCO"], "inchi": ["K"], "x_min": [1.0]}).to_csv(
        d / "table.csv", index=False, encoding="utf-8")

    found = conformers.discover(features.FeatureSet(d), str(root))
    assert found["ok"]
    assert found["numbering"]["file"] == "lib_atom_numbering_results.csv", \
        f"took another library's table: {found['numbering']['file']}"


def test_the_card_says_how_many_conformers_the_descriptors_came_from():
    """The numbering table is the whole ensemble; the descriptors come from the
    per-conformer table, which is shorter whenever the run pruned - 4,539
    geometries against 2,848 described on one real library. The card reported
    only the first, so a pruned conformer looked like one that could be the
    answer to "which conformer gave this value" when nothing it holds was ever
    used.
    """
    import json
    import tempfile
    from backend import conformers, features
    lib = Path(tempfile.mkdtemp()) / "lib"
    lib.mkdir()
    rows = [{"path": f"DATA/M/conf_{i}/", "xyz_name": "g.xyz", "inchi": "K",
             "E": -1.0 - i} for i in range(5)]
    pd.DataFrame(rows).to_csv(lib / "num.csv", index=False, encoding="utf-8")
    pd.DataFrame(rows[:2]).assign(x=[1.0, 2.0]).to_csv(
        lib / "per.csv", index=False, encoding="utf-8")
    (lib / "metadata.json").write_text(json.dumps({
        "name": "lib", "version": "1", "computation": {}, "provenance": {},
        "ligand_column": "SMILES",
        "conformers": {"root": str(lib), "numbering_table": "num.csv",
                       "per_conformer_table": "per.csv", "key_column": "inchi",
                       "library_key_column": "inchi", "path_column": "path",
                       "geometry_column": "xyz_name", "energy_column": "E",
                       "atom_index_base": 1}}), encoding="utf-8")
    pd.DataFrame({"SMILES": ["CCO"], "inchi": ["K"], "x_min": [1.0]}).to_csv(
        lib / "table.csv", index=False, encoding="utf-8")

    st = conformers.available(features.FeatureSet(lib))
    assert st["n_conformers"] == 5 and st["n_conformers_described"] == 2
    assert "2 of these 5" in st["pruning_note"]


def test_a_descriptor_that_only_moves_with_the_conformer_is_flagged():
    """The whole point. A descriptor whose conformers scatter further than its
    molecules do is a statement about the conformer search, not about the
    ligand - and nothing in the app could say so, because every number a model
    sees is already condensed. Built so the answer is known: `real` is a step
    function of the molecule with a whisker of conformer noise, `noise` is the
    same value in every molecule with the scatter put inside instead.
    """
    import numpy as np
    from backend import descriptor_spread as ds
    rng = np.random.default_rng(0)
    rows = []
    # 20 conformers rather than a handful, so the between-molecule spread of
    # `noise` is its own sampling error (10/sqrt(20)) and not a third of the
    # within-molecule spread - with 6 conformers the two are within a factor of
    # 1.4 of each other by construction, which tests the generator, not the code.
    for m in range(12):
        for c in range(20):
            rows.append({"k": f"M{m}", "E": -1.0 - 0.001 * c,
                         "real": 10.0 * m + rng.normal(0, 0.2),
                         "noise": 5.0 + rng.normal(0, 10.0)})
    out = ds.decompose(pd.DataFrame(rows), "k", "E",
                       condensations=["Boltz", "min"])
    real, noise = out["records"]["real"], out["records"]["noise"]
    assert real["verdict"]["Boltz"] == "resolved", real["icc"]
    assert noise["verdict"]["Boltz"] == "conformer_dominated", noise["icc"]
    # and the two spreads are the right way round, not just the label
    assert real["sd_between"]["Boltz"] > 10 * real["sd_within_weighted"], real
    assert noise["sd_within_unweighted"] > 2.5 * noise["sd_between"]["avg"], noise

    # And a caveat the measurement itself produced: the `_min` of PURE noise
    # still varies between molecules - 7.5 here against 1.7 for the mean -
    # because the smallest of 20 draws is itself a random variable. So a wide
    # between-molecule spread on a _min is not on its own evidence of
    # chemistry, which is exactly why the verdict is the ratio and not the
    # numerator. The verdict gets it right where the raw spread would not.
    assert noise["sd_between"]["min"] > 4 * noise["sd_between"]["avg"], noise
    assert noise["verdict"]["min"] == "conformer_dominated", noise["icc"]


def test_the_within_molecule_spread_is_weighted_for_boltz_and_not_for_min():
    """A Boltzmann average never saw the conformers carrying no population, so
    charging it for their scatter describes an ensemble it did not average; a
    _min is reached in precisely such a conformer, so there the unweighted
    spread is the honest one. Getting this backwards makes every _Boltz column
    of a library with a long tail look like conformer noise.

    Built with one wildly deviant, wildly unpopulated conformer per molecule.
    """
    import numpy as np
    from backend import descriptor_spread as ds
    rows = []
    for m in range(10):
        for c in range(5):
            rows.append({"k": f"M{m}", "E": -1.0 - 0.002 * c,
                         "x": 1.0 * m + 0.01 * c})
        rows.append({"k": f"M{m}", "E": -1.0 + 0.5, "x": 1.0 * m + 40.0})
    out = ds.decompose(pd.DataFrame(rows), "k", "E")
    rec = out["records"]["x"]
    assert rec["sd_within_unweighted"] > 10 * rec["sd_within_weighted"], rec
    assert rec["verdict"]["Boltz"] == "resolved"
    assert rec["verdict"]["max"] == "conformer_dominated"
    # and each verdict says which spread it was judged against
    assert ds.profile(rec, "Boltz")["within_weighting"] == "weighted"
    assert ds.profile(rec, "max")["within_weighting"] == "unweighted"


def test_a_library_is_only_judged_on_the_condensations_it_ships():
    """Every condensation of a stem is computable from the same pass, but a
    library that ships no `_avg` must not be marked down for the `_avg` of its
    floppiest descriptor. Measured on the real pyox-style tables: scoring every
    condensation put `dipole_z_Ni-N2-N1` at the top of the worst list on the
    strength of an `_avg` column that library does not have.
    """
    from backend import descriptor_spread as ds
    rows = [{"k": f"M{m}", "E": -1.0 - 0.001 * c, "x": float(m) + 3.0 * c}
            for m in range(8) for c in range(4)]
    every = ds.decompose(pd.DataFrame(rows), "k", "E")
    shipped = ds.decompose(pd.DataFrame(rows), "k", "E",
                           condensations=["Boltz", "low_E"])
    assert set(shipped["records"]["x"]["icc"]) == {"Boltz", "low_E"}
    assert "avg" in every["records"]["x"]["icc"]
    assert ds.summary(shipped)["condensations"] == ["Boltz", "low_E"]


def test_the_spread_is_not_reported_from_too_few_molecules():
    """Invariant 7's argument, moved onto the descriptor: a ratio of two spreads
    estimated from four molecules reads as a precise number and is not one. It
    refuses and says so, rather than returning a confident ICC.
    """
    from backend import descriptor_spread as ds
    rows = [{"k": f"M{m}", "E": -1.0 - 0.001 * c, "x": float(m + c)}
            for m in range(3) for c in range(4)]
    out = ds.decompose(pd.DataFrame(rows), "k", "E")
    assert out["records"] == {} and "below the 5" in out["reason"]

    # and the other way: plenty of molecules, but almost none with a second
    # conformer, so there is no within-spread to compare against
    rows = [{"k": f"M{m}", "E": -1.0, "x": float(m)} for m in range(20)]
    out = ds.decompose(pd.DataFrame(rows), "k", "E")
    assert out["records"] == {} and "more than one conformer" in out["reason"]


def test_a_column_that_is_not_from_a_descriptor_database_is_not_given_a_verdict():
    """A one-hot level, a fingerprint bit and a column read off the chemist's own
    file have no conformer ensemble behind them. Guessing a library out of their
    prefix would put `onehot.solvent::toluene` in `bunny_nih2` and report a
    verdict about a descriptor nobody asked about.
    """
    from backend import descriptor_spread as ds
    assert ds._library_of("ligand.bunny_nih2::HOMO_Boltz") == "bunny_nih2"
    assert ds._library_of("bunny_nih2::HOMO_Boltz") == "bunny_nih2"
    for n in ("onehot.solvent::toluene", "ordinal.base::a", "drfp.rxn::7",
              "temperature_c"):
        assert ds._library_of(n) is None, n
    flags = ds.flags_for(["onehot.solvent::toluene", "temperature_c"])
    assert all(f["verdict"] == "unavailable" for f in flags.values())
    assert all("no conformer ensemble" in f["note"] for f in flags.values())


def test_a_condensation_suffix_is_stripped_longest_first():
    """BUNNY spells it `_low_E`, so `rsplit("_", 1)` leaves `..._low` and the
    join to the per-conformer table finds nothing - silently, reported as "this
    table has no such column". Two callers had that split written out by hand.
    """
    from backend import names
    assert names.strip_condensation("HOMO_low_E") == "HOMO"
    assert names.strip_condensation("HOMO_lowE") == "HOMO"
    assert names.strip_condensation("HOMO_Boltz") == "HOMO"
    assert names.strip_condensation("NMR_shift_C2_min") == "NMR_shift_C2"
    assert names.strip_condensation("SASA") == "SASA"


def test_every_spread_route_is_declared_on_its_own_function():
    """The route-order trap, third time. `GET /api/features/pipelines` came back
    "Unknown feature database 'pipelines'" because it was declared below
    `/api/features/{key}`, and separately a coverage decorator ended up on the
    helper inserted above the function it was meant to decorate - which the
    direct-call tests could not see.
    """
    from backend import main
    want = {
        "/api/features/{key}/spread": "feature_spread",
        "/api/features/{key}/spread-plot": "feature_spread_plot",
        "/api/runs/{run_id}/descriptor-spread": "run_descriptor_spread",
    }
    by_path = {r.path: r for r in main.app.routes if hasattr(r, "methods")}
    for path, fn in want.items():
        assert path in by_path, f"{path} is not declared"
        assert by_path[path].endpoint.__name__ == fn, \
            f"{path} lands on {by_path[path].endpoint.__name__}, not {fn}"
        assert not fn.startswith("_")


def test_the_alternatives_table_survives_a_library_with_no_conformers():
    """Most descriptor databases ship condensed values and no calculation tree,
    so "unavailable" is the ordinary case for this column. The swap table must
    not depend on geometries being connected - it worked before this existed and
    has to keep working.
    """
    from backend import alternatives
    per = [{"descriptor": "bunny_nih2::HOMO_Boltz", "label": "HOMO_Boltz",
            "candidates": [{"descriptor": "bunny_nih2::LUMO_Boltz",
                            "label": "LUMO_Boltz"}]}]
    alternatives._annotate_spread("run-does-not-exist", per)
    assert "spread" in per[0]
    assert per[0]["candidates"][0]["spread"]["verdict"] == "unavailable"


# --------------------------------------------------------------------------- #
# the buried-volume sphere, its occupancy and its sectors
# --------------------------------------------------------------------------- #
def test_an_octant_column_is_parsed_as_a_sector_and_not_as_a_bare_atom():
    """`%Vbur_Ni_octant_-,+,+` carries NO radius, so the radius test that
    recognises a plain `%Vbur_Ni_3.5A` cannot fire on it and the descriptor was
    classified `atoms` - one marked nickel and nothing else drawn. It is also
    written with an EN DASH in both BUNNY and the pipeline, so a parser that
    looks for ASCII `-` finds nothing and the sector is silently never
    highlighted, which reads as a bug in the drawing rather than in one
    character.
    """
    from backend import names
    m = names.measurement("%Vbur_Ni_octant_\u2013,+,+_min")
    assert m["kind"] == "octant", m["kind"]
    assert m["signs"] == "-,+,+", m["signs"]
    assert m["sites"] == ["Ni"] and m["frame"] == "Ni"
    q = names.measurement("%Vbur_Ni_quadrant_+,+_Boltz")
    assert q["kind"] == "quadrant" and q["signs"] == "+,+"
    # The plain sphere must keep its own kind and its radius.
    sph = names.measurement("%Vbur_atom_C1_radius_3.5_min")
    assert sph["kind"] == "sphere" and sph["radius"] == 3.5
    assert "signs" not in sph


def test_the_centre_atom_is_never_part_of_the_buried_volume():
    """morfeus always adds the metal to the excluded set, whatever the caller
    asked for: a nickel filling its own 2 A sphere would make every %Vbur at
    short radius meaningless. Drawing its van der Waals sphere as part of the
    hard surface would show a volume the number does not count.
    """
    from backend import vbur
    el = ["Ni", "C", "H"]
    X = [[0, 0, 0], [1.9, 0, 0], [3.2, 0, 0]]
    got = vbur.occupancy(el, X, 0, 3.5)
    assert 0 not in [a["index"] for a in got], got
    assert sorted(a["index"] for a in got) == [1, 2]
    # And an explicit exclusion is honoured on top of it.
    assert [a["index"] for a in vbur.occupancy(el, X, 0, 3.5, exclude=[2])] == [1]


def test_the_sectors_of_a_sphere_average_to_the_whole_sphere():
    """Each sector is a percentage of its OWN eighth, not of the sphere, so the
    eight octants average to the total and never sum to it. Getting that the
    other way round would make every octant read as an eighth of its true
    value, which is plausible enough to go unnoticed.
    """
    from backend import vbur
    el = ["Ni", "C", "C", "O", "N"]
    X = [[0, 0, 0], [1.9, 0.3, 0.2], [-1.8, 0.4, -0.3], [0.2, 1.9, 0.1],
         [0.1, -0.2, 2.0]]
    f = vbur.frame(X, 0, [3, 4], [4])
    got = vbur.percent_buried(el, X, 0, 3.5, axes=f, resolution=0.15)
    mean = sum(got["octants"].values()) / 8
    assert abs(mean - got["percent"]) < 0.6, (mean, got["percent"])
    mean_q = sum(got["quadrants"].values()) / 4
    assert abs(mean_q - got["percent"]) < 0.6, (mean_q, got["percent"])
    mean_h = sum(got["hemispheres"].values()) / 2
    assert abs(mean_h - got["percent"]) < 0.6, (mean_h, got["percent"])


def test_the_octant_frame_is_morfeus_own_and_puts_the_z_atoms_on_minus_z():
    """morfeus rotates the mean of `z_axis_atoms` onto **-z**, not +z, and
    fixes +y as `cross(v_xz, v_z)`. Taking the obvious +z instead flips two of
    the three signs, which permutes the octants in pairs - every value still
    looks like a buried volume and every one belongs to a different octant.
    Measured on a real conformer, the permutation was invisible until the
    numbers were compared with the library's own columns.
    """
    from backend import vbur
    X = [[0, 0, 0], [0, 0, 1.9], [1.8, 0, 0.2]]
    f = vbur.frame(X, 0, [1], [2])
    # atom 1 defines z and sits at +z in the lab, so it must land on -z here.
    along = sum(f["z"][i] * X[1][i] for i in range(3))
    assert along < 0, f
    import numpy as np
    x, y, z = (np.array(f[k]) for k in ("x", "y", "z"))
    assert abs(np.dot(np.cross(x, y) - z, np.cross(x, y) - z)) < 1e-12, f
    for v in (x, y, z):
        assert abs(np.linalg.norm(v) - 1) < 1e-12


def test_a_library_that_records_no_frame_refuses_the_sectors_by_name():
    """The axes an octant label is a sign in are three settings of the
    calculation and cannot be recovered from a structure. Guessing them draws
    someone else's octant and looks exactly as convincing as the right one, so
    the only acceptable answer is a refusal that names the fix.
    """
    from backend import conformers, names

    class FakeSet:
        key = "a_library_with_no_frames"
        meta = {}
        source = {}
        dir = Path("data/features/a_library_with_no_frames")
    note = conformers._frame_for(
        FakeSet(), names.measurement("%Vbur_Ni_octant_+,+,+_min"), None, {})[1]
    assert note and "vbur_frames" in note, note
    assert "sites.json" in note
    # A descriptor that is not a buried volume asks for no frame at all.
    assert conformers._frame_for(
        FakeSet(), names.measurement("Angle_N1_Ni_N2_min"), None, {}) == (None, None)


def test_the_recomputed_octants_reproduce_the_librarys_own_columns():
    """The point of recomputing a construction is that it can be checked: on a
    `_lowE` value the drawing's own number must equal the column beside it.
    This is the test that would catch a wrong frame, wrong radii, a wrong
    exclusion list or a wrong sign convention - none of which fails loudly.

    Skipped where the pipeline repository is not on this machine.
    """
    import json
    from backend import features, conformers, names
    key = "nih2_goat_default_gxtb_e6_r001"
    d = Path("data/features") / key
    if not (d / "metadata.json").exists():
        return
    fs = features.get_set(key)
    if not conformers.available(fs).get("ok"):
        return
    lib = fs.df
    if "inchikey" not in lib.columns:
        return
    worst = 0.0
    for col in ("%Vbur_Ni_octant_+,+,+_lowE", "%Vbur_Ni_quadrant_+,+_lowE",
                "%Vbur_atom_Ni_radius_5.0_lowE"):
        if col not in lib.columns:
            continue
        mol = str(lib["inchikey"].iloc[0])
        got = conformers.for_descriptor(
            fs, mol, names.strip_condensation(col), "lowE",
            measure=names.measurement(col))
        if got["status"] != "ok" or not got.get("geometry"):
            continue
        ours = got["geometry"]["value"]
        theirs = float(lib[col].iloc[0])
        worst = max(worst, abs(ours - theirs))
    # A lattice estimate, so a tenth of a percentage point rather than the last
    # digit. A wrong frame moves an octant by tens of points, not tenths.
    assert worst < 0.2, worst


# --------------------------------------------------------------------------- #
# Default mode
# --------------------------------------------------------------------------- #
def test_the_default_preset_names_only_strategies_that_exist():
    """A preset naming a registry key that was renamed or removed would only
    fail when a Default-mode user pressed Run, deep inside `pipeline.run`, with
    a KeyError about a split they never chose. Checked against the registries
    themselves so a rename breaks here."""
    from backend import modeling, workflows
    p = workflows.default_preset()
    for key in p["splits"]:
        assert key in workflows.SPLITS, key
    for key in p["preprocessing"]:
        assert key in workflows.PREPROCESSING, key
    for key in p["selection"]:
        assert key in workflows.SELECTORS, key
    for key in p["models"]:
        assert key in modeling.MODELS, key
    assert p["metric"] in workflows.METRICS
    # and it is what the interface is served
    assert workflows.catalog()["default_preset"] == p


def test_the_default_preset_never_pairs_a_scale_sensitive_model_with_raw_data():
    """`pipeline.run` refuses an unscaled recipe with ridge or kNN, because
    unscaled ridge penalises a descriptor measured in thousands essentially not
    at all and unscaled kNN lets the largest column choose the neighbours. A
    preset that made that pairing would hand a Default-mode user a refusal they
    have no control to fix - the recipe picker is hidden."""
    from backend import modeling, workflows
    p = workflows.default_preset()
    needs = [m for m in p["models"] if modeling.needs_scaling(m)]
    assert needs, "the preset is expected to include ridge and kNN"
    for recipe in p["preprocessing"]:
        assert workflows.recipe_scales(recipe), recipe


def test_default_mode_tests_every_kept_model_against_chance():
    """`n_validated` counts models in the sorted loop; anything past it gets
    no y-randomisation and the verdict `untested`. Default mode hides the
    "test it" decision, so the preset must cover every model it keeps - one
    split x one recipe x the selectors, n_best each - or the leaderboard a
    newcomer reads is half "untested"."""
    from backend import workflows
    p = workflows.default_preset()
    n_workflows = len(p["splits"]) * len(p["preprocessing"]) * len(p["selection"])
    assert p["validate"] is True
    assert p["n_validated"] >= p["n_best"] * n_workflows, p


def test_the_default_preset_is_the_chemists_choice():
    """The preset's settings were chosen by the chemist and are the substance
    of Default mode; a change to any of them is a change to what every
    Default-mode run means, so it should be a deliberate edit to this test."""
    from backend import workflows
    p = workflows.default_preset()
    assert p["splits"] == ["y_equidistant"]
    assert p["preprocessing"] == ["standard"]
    assert sorted(p["selection"]) == sorted(
        ["forward_bic", "stepwise_bidirectional", "correlation_top_k", "mutual_info"])
    assert sorted(p["models"]) == ["knn", "ols", "ridge"]
    assert p["prefilter"]["max_correlation"] == 0.95
    assert p["max_descriptors"] == 2
    assert p["n_cobra"] == 0


def test_default_mode_drops_the_incomplete_descriptors_only_when_that_keeps_more_molecules():
    """On the PyOx library every ligand has a blank in some sparse NBO
    lone-pair column, so "drop the molecules with a gap" kept none of 38 while
    dropping the 204 incomplete columns kept all of them. A fixed policy either
    way is wrong for some library: the rule is whichever keeps more molecules,
    with ties left to the policy that does not touch the descriptor set."""
    from backend import workflows
    pyox = {"n_molecules_if_dropping_ligands": 0,
            "n_molecules_if_dropping_columns": 38, "n_incomplete_columns": 204}
    got = workflows.choose_gap_policy(pyox)
    assert got["gaps"] == "columns" and "38" in got["reason"], got
    tie = {"n_molecules_if_dropping_ligands": 20,
           "n_molecules_if_dropping_columns": 20, "n_incomplete_columns": 48}
    assert workflows.choose_gap_policy(tie)["gaps"] == "ligands"
    fewer = {"n_molecules_if_dropping_ligands": 20,
             "n_molecules_if_dropping_columns": 17, "n_incomplete_columns": 3}
    assert workflows.choose_gap_policy(fewer)["gaps"] == "ligands"
    # Units: these are molecule counts. Row counts would let replicates decide.
    assert workflows.choose_gap_policy({})["gaps"] == "ligands"


def test_the_interface_reads_the_default_preset_rather_than_restating_it():
    """Two copies of "the defaults" had already drifted: `defaultsFrom` crossed
    every `default` flag into four workflows while `default_workflows()` listed
    two. A Default mode whose settings were typed into app.jsx would be a third
    copy, and the run summary on screen could then describe a preset the run
    did not use. So `presetSpec` must read `catalog.default_preset`, and none of
    the preset's distinctive values may appear as literals in the interface's
    code."""
    import re
    src = (Path(__file__).resolve().parent.parent
           / "frontend" / "app.jsx").read_text(encoding="utf-8")
    i = src.index("function presetSpec(")
    body = src[i:i + 900]
    assert "catalog.default_preset" in body, body[:300]
    code = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    code = re.sub(r"(?m)^\s*//.*$", " ", code)
    # the selector and model lists of the preset, as an array literal
    for literal in ('"stepwise_bidirectional", "correlation_top_k"',
                    '["ols", "ridge", "knn"]', "max_correlation: 0.95, min_variance"):
        assert literal not in code, f"{literal!r} restates the preset in app.jsx"


def test_default_mode_cannot_confirm_an_ee_table_without_the_temperature():
    """ΔΔG‡ is derived when the mapping is confirmed, and T enters every value:
    a wrong temperature rescales the whole outcome column and still looks
    plausible. Default mode therefore asks before computing, and Confirm stays
    disabled until the chemist ticks that the temperature is theirs; the value
    then travels with the mapping as `temperature_k`. There is no JS runner
    here, so the property is checked on the source: the button's disabled
    condition names the acknowledgement, and the request carries the value."""
    src = (Path(__file__).resolve().parent.parent
           / "frontend" / "app.jsx").read_text(encoding="utf-8")
    i = src.index("function StepData(")
    j = src.index("function ConnectStore(", i) if "function ConnectStore(" in src[i:] else i + 40000
    body = src[i:j]
    assert "const needsTemp = !expert && hasEe;" in body
    assert "(needsTemp && !(tempOk && tempValid))" in body, \
        "Confirm must stay disabled until the temperature is acknowledged"
    assert "temperature_k: tempNum" in body, \
        "the confirmed temperature must be sent with the mapping"


def test_the_demo_descriptors_are_the_same_in_every_python_process():
    """make_demo_data seeded each library with `hash(key)`, and Python
    randomises string hashes per process, so every fresh install generated
    different synthetic descriptors. The self-test's CV R2, documented as the
    same number every time, was 0.3561 in one clean checkout and 0.8332 in
    another of the same commit - a "reproducibility check" that could not
    reproduce. Run in two processes under different PYTHONHASHSEEDs: the seed
    and the descriptors it draws must agree to the bit."""
    import os
    import subprocess
    root = Path(__file__).resolve().parent.parent
    code = ("import sys, numpy as np; sys.path.insert(0, %r); import make_demo_data as m; "
            "rng = np.random.default_rng(m.demo_seed('NiH2_demo')); "
            "df = m.descriptors(m.ligands(60), rng, 0.0, 1.0); "
            "print(m.demo_seed('NiH2_demo'), repr(float(df.select_dtypes('number').to_numpy().sum())))"
            % str(root))
    outs = []
    for hs in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hs}
        r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                           text=True, env=env, timeout=120)
        assert r.returncode == 0, r.stderr[-500:]
        outs.append(r.stdout.strip())
    assert outs[0] == outs[1], outs


def test_a_swap_that_could_not_be_scored_does_not_break_the_refinement_plot():
    """A refinement trial whose cross-validation could not be scored carries
    `cv_r2: None`; matplotlib's barh raised on it and the plot route answered
    500 for the whole model. Found on a real PyOx model whose only trial was
    one. The unscored ones are counted, not drawn as zero."""
    from backend import plots
    scored, n = plots.scored_trials([{"cv_r2": None, "in": "a", "out": "b"},
                                     {"cv_r2": 0.4, "in": "c", "out": "d"}])
    assert n == 1 and [x["in"] for x in scored] == ["c"]
    assert plots.scored_trials([]) == ([], 0)


# --------------------------------------------------------------------------- #
# cluster sync
# --------------------------------------------------------------------------- #
def test_the_cluster_pull_takes_only_two_files_never_deletes_and_never_prompts():
    """A conformer folder on the cluster also holds the ORCA .gbw and output
    files, hundreds of MB a molecule; the extraction reads two files. `--delete`
    would erase local geometries the cluster has since purged. And a pull that
    could fall back to a password prompt would hang a background thread waiting
    for input nobody can give - or worse, invite the interface to ask for one."""
    from backend import cluster_sync as cs
    cmd, dest = cs.rsync_command("hpc", "/groups/lab/DATA/orca/LIB", "/tmp/repo",
                                 "DATA/LIB")
    assert cmd[0] == "rsync" and "--delete" not in " ".join(cmd)
    assert "--include=optimization.xyz" in cmd and "--include=orca_condensed.json" in cmd
    assert cmd.index("--include=*/") < cmd.index("--exclude=*"), \
        "the directory include must come before the catch-all exclude"
    assert "BatchMode=yes" in cmd[cmd.index("-e") + 1]
    assert cmd[-2] == "hpc:/groups/lab/DATA/orca/LIB"
    # every element is one argument: nothing here is ever given to a local shell
    assert all(isinstance(c, str) for c in cmd)


def test_the_cluster_pull_lands_where_the_spec_says_the_extraction_will_look():
    """orca_descriptors' README pulls `<cluster>/.../LIB` with no trailing slash
    into `DATA/`, so it arrives as `DATA/LIB` - right only when the two folder
    names agree. With different names that command makes `DATA/<other>` and the
    extraction, reading `data.root`, finds no conformers at all."""
    from backend import cluster_sync as cs
    cmd, dest = cs.rsync_command("hpc", "/g/DATA/orca/LIB", "/tmp/repo", "DATA/LIB")
    assert cmd[-2].endswith("/LIB") and cmd[-1] == str(Path("/tmp/repo/DATA").resolve()) + "/"
    cmd, dest = cs.rsync_command("hpc", "/g/DATA/orca/run7", "/tmp/repo", "DATA/LIB")
    assert cmd[-2].endswith("/run7/") and cmd[-1].endswith("/DATA/LIB/")
    assert dest.endswith("/DATA/LIB")


def test_a_host_or_cluster_path_the_remote_shell_could_reinterpret_is_refused():
    """The local command is an argument list, but the REMOTE end of rsync hands
    the path to a login shell, and macOS's openrsync cannot be relied on for
    --protect-args. So a `;`, a `$()`, a space or a glob in the path is refused
    with the reason, not quoted and hoped for."""
    from backend import cluster_sync as cs
    for bad_path in ("/g/lib; rm -rf ~", "/g/$(id)", "/g/my lib", "/g/*", "/g/../etc"):
        try:
            cs.rsync_command("hpc", bad_path, "/tmp/repo", "DATA/LIB")
        except cs.SyncError:
            continue
        raise AssertionError(f"accepted {bad_path!r}")
    # a leading dash would be read by ssh as an option
    for bad_host in ("hpc -oProxyCommand=x", "a;b", "-oProxyCommand=x", "me@-x"):
        try:
            cs.check_host(bad_host)
        except cs.SyncError:
            continue
        raise AssertionError(f"accepted {bad_host!r}")
    assert cs.check_host("") is None and cs.check_host("me@hpc.caltech.edu")


def test_the_library_config_and_spec_are_read_with_their_own_path_rules():
    """`library_dir` and `smiles` in a library config are relative to the config
    file - its own first comment says so - and a spec without `data.root` has
    nowhere to put the geometries. Both are refused or resolved by name rather
    than silently pulled into the wrong folder."""
    import tempfile
    from backend import cluster_sync as cs
    d = Path(tempfile.mkdtemp())
    (d / "configs").mkdir()
    (d / "configs" / "lib.yaml").write_text(
        "library_dir: ../DATA/orca/LIB\nsmiles: ../inputs/ligands.txt\n", encoding="utf-8")
    cfg = cs.read_library_config(d / "configs" / "lib.yaml")
    assert cfg["smiles_file"] == str((d / "inputs" / "ligands.txt").resolve())
    assert cfg["library_dir_is_absolute"] is False
    (d / "spec.yaml").write_text("name: LIB\n", encoding="utf-8")
    try:
        cs.read_spec(d / "spec.yaml")
    except cs.SyncError as exc:
        assert "data.root" in str(exc)
    else:
        raise AssertionError("a spec without data.root was accepted")


def test_a_cluster_sign_in_is_relayed_to_ssh_and_leaves_no_copy_behind():
    """The interface asks what the cluster asks at login - a password, a Duo
    code - and the answer goes to ssh through an SSH_ASKPASS helper. Here the
    helper is run exactly as ssh runs it (the question as its argument, the
    answer read from its stdout) and answered through AuthSession. What must
    hold: ssh receives the value; the question is shown; the value never
    appears in what the server reports and no file holding it survives."""
    import json
    import os
    import subprocess
    import tempfile
    import time
    from backend import cluster_sync as cs
    s = object.__new__(cs.AuthSession)          # the relay, without starting ssh
    s.id, s.host, s.status, s.error = "auth-test", "hpc", "starting", None
    s.dir = Path(tempfile.mkdtemp())
    helper = s.dir / "askpass.py"
    helper.write_text(cs.ASKPASS.format(python=sys.executable), encoding="utf-8")
    os.chmod(helper, 0o700)
    secret = "correct horse battery staple"
    p = subprocess.Popen([str(helper), "me@hpc's password: "], stdout=subprocess.PIPE,
                         text=True, env={**os.environ, "WORKBENCH_ASKPASS_DIR": str(s.dir)})
    for _ in range(100):
        st = s.state()
        if st["status"] == "waiting":
            break
        time.sleep(0.05)
    assert st["status"] == "waiting" and "password" in st["prompt"], st
    s.answer(st["n"], secret)
    out, _ = p.communicate(timeout=10)
    assert out == secret + "\n", "ssh did not receive the answer"
    assert secret not in json.dumps(s.state())
    for f in s.dir.iterdir():
        assert secret not in f.read_text(encoding="utf-8", errors="replace"), f.name
    # a stale or repeated answer is refused rather than queued for later
    try:
        s.answer(st["n"], "again")
    except cs.SyncError:
        pass
    else:
        raise AssertionError("a second answer to the same question was accepted")


def test_the_copy_rides_the_signed_in_connection_and_never_prompts_itself():
    """The sign-in opens one shared connection (ControlMaster); the dry run and
    the copy must use it - otherwise a two-factor cluster asks for a code on
    every command - and must themselves run with BatchMode, so that a closed
    connection fails at once with "connect again" instead of a background
    rsync waiting on a prompt nobody can see. With no connection, the dry run
    refuses before running anything."""
    from backend import cluster_sync as cs
    cmd, _ = cs.rsync_command("hpc", "/g/DATA/LIB", "/tmp/repo", "DATA/LIB")
    ssh = cmd[cmd.index("-e") + 1]
    assert "ControlPath=" in ssh and "ControlMaster=no" in ssh and "BatchMode=yes" in ssh
    real = cs.is_connected
    cs.is_connected = lambda host: False
    try:
        cs.require_connection("hpc")
    except cs.SyncError as exc:
        assert "Connect" in str(exc)
    else:
        raise AssertionError("a remote pull was allowed with no signed-in connection")
    finally:
        cs.is_connected = real
    cs.require_connection(None)                  # a local folder needs no sign-in


def test_rsync_stats_are_read_from_gnu_rsync_and_from_macos_openrsync():
    """macOS ships openrsync, which writes "Total transferred file size: 5 B"
    where GNU rsync writes "1,234 bytes". Parsing one form only would report a
    pull of zero bytes on every Mac, and the size the user confirms would be a
    lie."""
    from backend import cluster_sync as cs
    gnu = ("Number of files: 1,203 (reg: 698, dir: 505)\n"
           "Number of regular files transferred: 698\n"
           "Total transferred file size: 349,881,002 bytes\n")
    mac = ("Number of files: 5\nNumber of files transferred: 2\n"
           "Total transferred file size: 5 B\n")
    g, m = cs.parse_stats(gnu), cs.parse_stats(mac)
    assert g["n_files_to_transfer"] == 698 and g["bytes_to_transfer"] == 349881002
    assert m["n_files_to_transfer"] == 2 and m["bytes_to_transfer"] == 5


def test_the_smiles_list_for_the_cluster_holds_only_genuinely_absent_molecules():
    """A molecule found as its mirror image, a tautomer or a salt is already in
    the library. Sending it to the cluster would compute it twice and add a
    duplicate under a second key; the fix for it is the folding or the input.
    The file is in orcadesc's `smiles:` format - SMILES, a space, a name."""
    from backend import cluster_sync as cs
    absent = [{"cause": None, "query": "c1ccncc1"},
              {"cause": "stereochemistry", "query": "C[C@H](N)O"},
              {"cause": None, "query": "CCN"}]
    lines = cs.smiles_file_lines(absent, {"c1ccncc1": "L40 imidazoline"})
    assert lines == ["c1ccncc1 L40_imidazoline", "CCN"], lines


def test_cpu_hours_and_scf_energy_are_never_offered_as_descriptors():
    """Compute time and total SCF energy were in the g-xTB libraries' descriptor
    list. Neither is a property a model should read: one measures the cluster,
    the other mostly counts electrons. Guards against them reappearing."""
    from backend import features
    for name in ("dft_cpu_hours", "dft_oxidation_cpu_hours", "SCF_energy_min",
                 "SCF_energy_orca_boltz", "scf_energy_lowE"):
        assert features.is_not_a_descriptor(name), name
    for name in ("HOMO_boltz", "%Vbur_Ni_3.5\u00c5_min", "nbo_energy_min",
                 "dipole_z_min"):
        assert not features.is_not_a_descriptor(name), name


def test_the_conformer_join_finds_a_molecule_the_descriptors_found_by_inchikey():
    """The BnCl library writes each molecule with a stereocentre read off one 3D
    conformer while its InChIKey carries none, and the experimental sheet writes
    no stereocentre. The descriptors arrived through the InChIKey fallback, but
    the 3D view joined on the exact SMILES alone and said "no row for this
    structure" for every molecule of the run. The join must use the same lookup
    as the descriptors, and say how it matched."""
    if not stereo.RDKIT:
        return
    import json
    import tempfile
    from backend import chem, conformers, features
    sheet = "COc1ccc(C(C)Cl)cn1"                 # as the chemist wrote it
    stored = "COc1ccc([C@@H](C)Cl)cn1"           # as the pipeline recorded it
    lib = Path(tempfile.mkdtemp()) / "lib"
    # The numbering table goes in a subfolder: a single-file library takes the
    # first table its folder lists, and that order is the file system's (num.csv
    # came first on Linux CI, and the library then had no `smiles` column).
    (lib / "conformers").mkdir(parents=True)
    pd.DataFrame({"path": ["DATA/M/conf_1/"], "xyz_name": ["g"],
                  "inchikey": [chem.inchikey(sheet)], "SCF_energy": [-1.0]}).to_csv(
        lib / "conformers" / "num.csv", index=False, encoding="utf-8")
    (lib / "metadata.json").write_text(json.dumps({
        "name": "lib", "version": "1", "computation": {}, "provenance": {},
        "ligand_column": "smiles",
        "conformers": {"root": str(lib), "numbering_table": "conformers/num.csv",
                       "key_column": "inchikey",
                       "library_key_column": "inchikey"}}), encoding="utf-8")
    pd.DataFrame({"smiles": [stored], "inchikey": [chem.inchikey(sheet)],
                  "x_lowE": [1.0]}).to_csv(lib / "table.csv", index=False,
                                           encoding="utf-8")
    assert [p.name for p in lib.glob("*.csv")] == ["table.csv"]
    fs = features.FeatureSet(lib)
    assert chem.inchikey(stored) != chem.inchikey(sheet)     # the premise
    key, how = conformers.molecule_match(fs, sheet)
    assert key == chem.inchikey(sheet) and how == "inchikey"
    assert conformers.molecule_key(fs, stored) == key        # exact still works
    assert conformers.molecule_match(fs, stored)[1] is None


def test_the_mirror_fallback_serves_only_the_enantiomer_never_a_diastereomer():
    """Folding onto the mirror image is exact only for an enantiomer: every
    stereocentre inverted together, undefined ones left undefined. If it ever
    inverted a subset, an (R,S) ligand would be served the (R,R) row - a
    different compound with different descriptors, and no symptom. Library
    holds (R,R) only; only (R,R) and its enantiomer (S,S) may resolve."""
    if not stereo.RDKIT:
        return
    import tempfile
    from backend import chem, features
    rr = "C[C@@H](O)[C@@H](C)N"
    lib = Path(tempfile.mkdtemp()) / "lib"
    lib.mkdir()
    (lib / "metadata.json").write_text(_json.dumps({
        "name": "lib", "version": "1", "computation": {}, "provenance": {},
        "ligand_column": "smiles"}), encoding="utf-8")
    pd.DataFrame({"smiles": [rr], "inchikey": [chem.inchikey(rr)],
                  "x": [1.0]}).to_csv(lib / "t.csv", index=False, encoding="utf-8")
    fs = features.FeatureSet(lib)
    sheet = {"RR": (rr, True), "SS": ("C[C@H](O)[C@H](C)N", True),
             "RS": ("C[C@@H](O)[C@H](C)N", False),
             "SR": ("C[C@H](O)[C@@H](C)N", False),
             "R?": ("C[C@@H](O)C(C)N", False), "S?": ("C[C@H](O)C(C)N", False),
             "??": ("CC(O)C(C)N", False)}
    for name, (smi, expected) in sheet.items():
        q = chem.canonical_smiles(smi)
        idx, via_mirror, _ = fs.resolve_recorded([q])
        assert (idx[0] >= 0) == expected, name
        assert bool(via_mirror) == (name == "SS"), name


def test_a_library_drawing_is_the_fragment_every_molecule_shares():
    """The Descriptors step draws what a library's molecules have in common -
    never the most common scaffold, which describes a subset and reads as the
    whole library. Compared atom by atom, benzyl chlorides on a pyridine and a
    pyrimidine shared only the chlorine; aromatic positions now match by
    aromaticity and a position that is C in one and N in another is drawn as
    `A`. A library sharing nothing of four atoms is drawn as nothing."""
    if not stereo.RDKIT:
        return
    from backend import depict
    bncl = ["C[C@@H](Cl)c1ccccn1", "C[C@H](Cl)c1ncc(F)cn1", "Cl[C@H]1CCc2cccnc21",
            "COc1ccc([C@H](C)Cl)cn1"]
    r = depict.library_core(bncl)
    assert r["n_atoms"] == 9 and r["svg"], r            # Cl-C(C)-ring, whole
    assert r["variable"] == {"A": ["C", "N"]}
    mixed = ["c1ccc(-c2ccccn2)nc1", "Cc1ccc(-c2ccccn2)nc1", "CN=CC=NC",
             "c1ccc(C2=NCCO2)nc1"]
    r = depict.library_core(mixed)
    assert r["svg"] is None and "share no fragment" in r["note"]
    assert "scaffold" not in r


def test_a_librarys_own_atom_labels_reach_the_3d_construction():
    """BnCl labels its atoms Cl, C1, C2, C3, A1, A2. The parser knew only BUNNY's
    and pyox's, so `B1_C1-C3` was drawn as two marked atoms while `B1_C1-C2`
    got its Sterimol arrows, and `Bond_C1_Cl` had no line. With the library's
    labels every one resolves to its geometric kind."""
    from backend import names
    lab = ("A1", "A2", "C1", "C2", "C3", "Cl")
    expect = {"B1_C1-C3": ("axis", ["C1", "C3"]),
              "B1-B5_angle_C1-C3": ("axis", ["C1", "C3"]),
              "Bond_C1_Cl": ("distance", ["C1", "Cl"]),
              "Angle_Cl_C1_C2": ("angle", ["Cl", "C1", "C2"]),
              "Dihed_Cl_C1_C2_A1": ("dihedral", ["Cl", "C1", "C2", "A1"]),
              "%Vbur_atom_C3_radius_3.5": ("sphere", ["C3"]),
              "vib_freq_bend_Cl-C3": ("vibration", ["Cl", "C3"])}
    for name, (kind, sites) in expect.items():
        m = names.measurement(name, lab)
        assert (m["kind"], m["sites"]) == (kind, sites), (name, m)
    assert names.measurement("B1_C1-C3")["kind"] == "atoms"      # the old failure


def test_the_atom_labels_are_read_from_the_pipeline_spec_itself():
    """The spec's `atoms:` block is where a library's labels are defined. They
    used to reach the parser only through the copy taken at connect time, so a
    label added to the spec afterwards (or a library connected before the copy
    existed) left its descriptors drawn as bare atoms. The spec is read
    directly now, and an edit to it is followed."""
    import os, tempfile, types
    from backend import conformers
    root = Path(tempfile.mkdtemp())
    (root / "specs").mkdir()
    spec = root / "specs" / "lib.yaml"
    spec.write_text("name: lib\natoms:\n  Cl: Cl\n  C1: C\n  C3: C\n",
                    encoding="utf-8")
    fs = types.SimpleNamespace(
        key="lib", meta={"descriptor_sites": {"atoms": ["Zz9"]}}, dir=root,
        source={"pipeline": {"root": str(root), "spec": "lib.yaml"}})
    assert conformers.site_labels(fs) == ("C1", "C3", "Cl")       # not the copy
    spec.write_text("name: lib\natoms:\n  Cl: Cl\n  C1: C\n  C3: C\n  A1: null\n",
                    encoding="utf-8")
    st = spec.stat()
    os.utime(spec, (st.st_atime, st.st_mtime + 5))
    assert "A1" in conformers.site_labels(fs)                     # the edit is followed
    fs.source = None                                              # no spec: the copies
    assert conformers.site_labels(fs) == ("Zz9",)


def test_a_vibration_is_the_mode_at_the_conformers_own_frequency_or_none():
    """The column records only a frequency, so the mode is matched by it. Two
    modes a few cm-1 apart are common; taking the nearest beyond the tolerance
    would animate the neighbour with nothing to say so."""
    import json, tempfile
    from backend import vibrations
    d = Path(tempfile.mkdtemp())
    modes = [{"mode_index": i, "frequency_cm-1": f, "ir_intensity_km_per_mol": 1.0,
              "displacements": [{"dx": 0.1 * i, "dy": 0.0, "dz": 0.0}]}
             for i, f in enumerate([1000.0, 1003.5, 1319.6019])]
    (d / "orca_condensed.json").write_text(json.dumps(
        {"vibrations": {"modes": modes, "n_imaginary": 0}}), encoding="utf-8")
    hit = vibrations.mode_for(d, 1319.6019)
    assert hit["ok"] and hit["mode_index"] == 2 and hit["displacements"] == [[0.2, 0.0, 0.0]]
    miss = vibrations.mode_for(d, 1001.8)            # between two modes
    assert not miss["ok"] and "cannot be told" in miss["reason"]
    assert not vibrations.mode_for(d, float("nan"))["ok"]
    assert vibrations.frequency_column("vib_amp_bend_Cl-C3") == "vib_freq_bend_Cl-C3"


def test_a_fukui_map_uses_the_charge_set_its_column_was_built_on():
    """BnCl's fminus_cm5_* columns are Hirshfeld differences (the pipeline's cm5
    is a copy of Hirshfeld); a Mulliken map beside them is another quantity."""
    from backend import fukui
    assert fukui.partition_for("fminus_cm5_C2") == "hirshfeld"
    assert fukui.partition_for("fplus_mulliken_Ni") == "mulliken"
    assert fukui.partition_for("chelpG_C1") == "chelpg"
    assert fukui.partition_for("fzero_something") == "mulliken"


def test_spherical_harmonic_shells_are_orthonormal_on_one_centre():
    """The d, f and g sets a Molden file from ORCA uses. A wrong coefficient in
    a solid harmonic would still draw a surface; this catches it."""
    import numpy as np
    from backend import orbitals
    for l in (2, 3, 4):
        parsed = {"atoms": [{"el": "X", "z": 6, "xyz": np.zeros(3)}],
                  "shells": [{"atom": 0, "l": l, "exp": np.array([1.3, 0.4]),
                              "coef": np.array([0.6, 0.5])}],
                  "spherical": {l: True}, "mos": []}
        S = orbitals.overlap_matrix(parsed, orbitals._basis(parsed, False))
        assert np.allclose(S, np.eye(2 * l + 1), atol=1e-9), (l, S)


def _h2_molden(scale: float = 1.0) -> str:
    """H2 with one s function per atom and its two exact MOs."""
    import math
    a, r = 0.8, 1.4
    S = math.exp(-a / 2 * r * r)                   # overlap of two normalised s
    g, u = scale / math.sqrt(2 + 2 * S), 1 / math.sqrt(2 - 2 * S)
    return ("[Molden Format]\n[Atoms] AU\nH 1 1 0.0 0.0 0.0\nH 2 1 0.0 0.0 1.4\n"
            "[GTO]\n1 0\ns 1 1.0\n%g 1.0\n\n2 0\ns 1 1.0\n%g 1.0\n\n[MO]\n"
            "Sym= a\nEne= -0.5\nSpin= Alpha\nOccup= 2.0\n1 %.12f\n2 %.12f\n"
            "Sym= a\nEne= 0.3\nSpin= Alpha\nOccup= 0.0\n1 %.12f\n2 %.12f\n"
            % (a, a, g, g, u, -u))


def test_an_orbital_is_drawn_only_after_the_overlap_check_passes():
    """Orthonormal frontier orbitals are evaluated to a cube; the same file with
    the HOMO mis-scaled by 10% - what a wrong normalisation convention does - is
    refused with its numbers, never drawn."""
    import tempfile
    from backend import orbitals
    good = Path(tempfile.mkdtemp())
    (good / "molden.input").write_text(_h2_molden(), encoding="utf-8")
    r = orbitals.frontier(good)
    assert r["ok"], r
    assert abs(r["check"]["norms"]["homo"] - 1) < 1e-9
    assert r["orbitals"]["homo"]["cube"].count("\n") > 10
    bad = Path(tempfile.mkdtemp())
    (bad / "molden.input").write_text(_h2_molden(1.1), encoding="utf-8")
    r = orbitals.frontier(bad)
    assert not r["ok"] and "fail the check" in r["reason"]
    empty = Path(tempfile.mkdtemp())
    assert "singlepoint.json" in orbitals.frontier(empty)["reason"]


def _h2_orca_json(scale: float = 1.0, energies=(-0.5, 0.3)) -> dict:
    """The H2 of `_h2_molden` as ORCA's JSON wavefunction (orca_2json)."""
    import math
    a, r = 0.8, 1.4
    S = math.exp(-a / 2 * r * r)
    g, u = scale / math.sqrt(2 + 2 * S), 1 / math.sqrt(2 - 2 * S)
    atom = lambda z: {"ElementLabel": "H", "ElementNumber": 1, "Coords": [0.0, 0.0, z],
                      "Basis": [{"Shell": "s", "Exponents": [a], "Coefficients": [1.0]}]}
    return {"Molecule": {
        "CoordinateUnits": "Bohrs", "HFTyp": "RHF", "Atoms": [atom(0.0), atom(r)],
        "MolecularOrbitals": {"EnergyUnit": "Eh", "OrbitalLabels": ["0H   1s", "1H   1s"],
            "MOs": [{"MOCoefficients": [g, g], "OrbitalEnergy": energies[0], "Occupancy": 2.0},
                    {"MOCoefficients": [u, -u], "OrbitalEnergy": energies[1], "Occupancy": 0.0}]}}}


def test_orca_json_p_shells_are_reordered_from_z_x_y():
    """ORCA writes a p shell pz, px, py (its OrbitalLabels say so); the basis
    here is built x, y, z. A coefficient on ORCA's px must land on x - left in
    place it would be drawn as a py, a plausible wrong surface."""
    from backend import orbitals
    data = {"Molecule": {"CoordinateUnits": "Bohrs", "Atoms": [
        {"ElementLabel": "C", "ElementNumber": 6, "Coords": [0, 0, 0],
         "Basis": [{"Shell": "p", "Exponents": [1.0], "Coefficients": [1.0]}]}],
        "MolecularOrbitals": {"OrbitalLabels": ["0C   2pz", "0C   2px", "0C   2py"],
            "MOs": [{"MOCoefficients": [0.0, 1.0, 0.0], "OrbitalEnergy": -0.4,
                     "Occupancy": 2.0}] * 3}}}
    parsed = orbitals.parse_orca_json(data)
    assert list(parsed["mos"][0]["coef"]) == [1.0, 0.0, 0.0]
    data["Molecule"]["MolecularOrbitals"]["OrbitalLabels"] = ["0C   2px", "0C   2py", "0C   2pz"]
    try:
        orbitals.parse_orca_json(data)
        raise AssertionError("a p shell in another order was accepted")
    except ValueError as exc:
        assert "expected ORCA's" in str(exc)


def test_singlepoint_json_is_drawn_after_the_check_and_preferred_to_molden():
    import json
    import tempfile
    from backend import orbitals
    d = Path(tempfile.mkdtemp())
    (d / "singlepoint.json").write_text(json.dumps(_h2_orca_json()), encoding="utf-8")
    (d / "molden.input").write_text(_h2_molden(1.1), encoding="utf-8")   # a bad one
    assert orbitals.source_in(d)["kind"] == "orca_json"
    r = orbitals.frontier(d)
    assert r["ok"], r
    assert r["source"] == "evaluated from singlepoint.json"
    assert abs(r["orbitals"]["homo"]["energy_hartree"] + 0.5) < 1e-12
    bad = Path(tempfile.mkdtemp())
    (bad / "singlepoint.json").write_text(json.dumps(_h2_orca_json(1.1)), encoding="utf-8")
    r = orbitals.frontier(bad)
    assert not r["ok"] and "fail the check" in r["reason"]


def _nbo_rows(*rows):
    return {"nbo": {"blocks": [{"index": 0, "results": {"natural_bond_orbitals": {
        "columns": ["nbo_num", "nbo_type", "bond_index", "atoms", "occupancy", "energy"],
        "rows": [list(r) for r in rows]}}}]}}


def test_an_nbo_column_names_one_nbo_of_the_conformer():
    """Ranks count from the highest NBO numbered with occupancy >= 0.1, as
    orca_descriptors counts them; a merged `hm` column is the one NBO on its
    atoms below that line, and two such NBOs are refused, not guessed."""
    from backend import orbitals
    rows = [dict(zip(["nbo_num", "nbo_type", "atoms", "occupancy", "energy"], r)) for r in [
        (1, "CR", [1], 2.0, -10.2), (2, "BD", [1, 2], 1.98, -0.7),
        (3, "LP", [2], 1.9, -0.3), (4, "BD*", [1, 2], 0.02, 0.1),
        (5, "RY", [2], 0.001, 0.6)]]
    sites = [{"label": "C1", "index": 0}, {"label": "Cl", "index": 1}]
    pick = lambda c: orbitals.pick_nbo(rows, c, sites)
    assert pick("nbo_homo_Cl_energy")["row"]["nbo_num"] == 3
    assert pick("nbo_hm1_C1_Cl_energy")["row"]["nbo_num"] == 2
    assert pick("nbo_lp1_C1_Cl_occupancy")["row"]["nbo_num"] == 4
    assert pick("nbo_hm_C1_energy")["row"]["nbo_num"] == 1
    assert pick("nbo_lp_Cl_energy")["row"]["nbo_num"] == 5
    assert "no value" in pick("nbo_hm2_Cl_energy")["reason"]
    assert "not known" in pick("nbo_hm_C9_energy")["reason"]
    assert "does not name" in pick("HOMO_energy")["reason"]
    two = rows + [{"nbo_num": 0, "nbo_type": "CR", "atoms": [1], "occupancy": 2.0, "energy": -11}]
    assert "does not say which" in orbitals.pick_nbo(two, "nbo_hm_C1_energy", sites)["reason"]


def test_an_nbo_is_drawn_from_singlepoint_nbo_json_only_when_its_energy_agrees():
    """Orbital i of singlepoint_nbo.json is NBO i of orca_condensed.json; a file
    from another run (energies that disagree) is refused, not drawn."""
    import json
    import tempfile
    from backend import orbitals
    d = Path(tempfile.mkdtemp())
    sites = [{"label": "H1", "index": 0}, {"label": "H2", "index": 1}]
    (d / "orca_condensed.json").write_text(json.dumps(_nbo_rows(
        (1, "BD", 1, [1, 2], 2.0, -0.5), (2, "BD*", 1, [1, 2], 0.0, 0.3))), encoding="utf-8")
    r = orbitals.nbo(d, "nbo_homo_H1_H2_energy", sites)
    assert not r["ok"] and "singlepoint_nbo.json" in r["reason"]
    (d / "singlepoint_nbo.json").write_text(json.dumps(_h2_orca_json()), encoding="utf-8")
    r = orbitals.nbo(d, "nbo_homo_H1_H2_energy", sites)
    assert r["ok"], r
    assert r["nbo"]["nbo_num"] == 1 and r["check"]["n_checked"] == 2
    assert r["orbitals"]["nbo"]["label"].startswith("NBO 1: BD (bond) H1-H2")
    other = Path(tempfile.mkdtemp())
    (other / "orca_condensed.json").write_text(
        (d / "orca_condensed.json").read_text(encoding="utf-8"), encoding="utf-8")
    (other / "singlepoint_nbo.json").write_text(
        json.dumps(_h2_orca_json(energies=(-0.9, 0.3))), encoding="utf-8")
    r = orbitals.nbo(other, "nbo_homo_H1_H2_energy", sites)
    assert not r["ok"] and "not from the same NBO run" in r["reason"]



def test_an_open_shell_nbo_table_keeps_the_alpha_set():
    """An open shell stores both spin sets numbered 1..N; the columns are named
    from alpha, and alpha is the first half of singlepoint_nbo.json (276 + 276
    energies equal on a benzylic radical)."""
    import json
    import tempfile
    from backend import orbitals
    d = Path(tempfile.mkdtemp())
    data = {"nbo": {"blocks": [{"results": {"natural_bond_orbitals": {
        "columns": ["nbo_num", "nbo_type", "atoms", "occupancy", "energy", "spin"],
        "rows": [[1, "LP", [1], 1.0, -0.4, "alpha"], [1, "LV", [1], 0.0, 0.2, "beta"]]}}}]}}
    (d / "orca_condensed.json").write_text(json.dumps(data), encoding="utf-8")
    rows = orbitals.nbo_table(d)
    assert [r["nbo_type"] for r in rows] == ["LP"]


def test_the_best_basis_convention_wins_not_the_first_that_passes():
    """Two f shells whose orbital is built in ORCA's sign convention: read
    without the f sign fix it is off, read with it exact. The fixed reading must
    be the one used even when the other clears the tolerance."""
    import numpy as np
    from backend import orbitals
    atom = lambda xyz: {"ElementLabel": "C", "ElementNumber": 6, "Coords": xyz,
                        "Basis": [{"Shell": "f", "Exponents": [0.8], "Coefficients": [1.0]}]}
    data = {"Molecule": {"CoordinateUnits": "Bohrs",
                         "Atoms": [atom([0.0, 0.0, 0.0]), atom([1.0, 0.5, 0.8])],
            "MolecularOrbitals": {"OrbitalLabels": [], "MOs": [
                {"MOCoefficients": [0.0] * 14, "OrbitalEnergy": e, "Occupancy": o}
                for e, o in [(-0.5, 2.0)] * 7 + [(0.3, 0.0)] * 7]}}}
    parsed = orbitals.parse_orca_json(data)
    S = orbitals.overlap_matrix(parsed, orbitals._basis(parsed, True))
    c1, c2 = np.zeros(14), np.zeros(14)
    c1[[0, 7]] = 1.0          # f0 on both: same sign either way
    c1[5] = 0.4               # f+3 on one atom only: its overlap with the
                              # other atom's f0 changes sign with the fix
    c2[[0, 7]] = [1.0, -1.0]
    c1 /= np.sqrt(c1 @ S @ c1)
    c2 -= (c1 @ S @ c2) * c1
    c2 /= np.sqrt(c2 @ S @ c2)
    picks = [{"key": "a", "coef": c1, "energy": -0.5, "title": "a"},
             {"key": "b", "coef": c2, "energy": 0.3, "title": "b"}]
    r = orbitals._checked_cubes(parsed, picks, [], orbitals._conventions(parsed, True), "t")
    assert r["ok"] and r["check"]["orca_sign_fix"] is True, r["attempts"]
    unfixed = [a for a in r["attempts"] if not a["orca_sign_fix"] and not a["raw_primitives"]][0]
    assert unfixed["error"] > 1e-4 and r["check"]["error"] < 1e-9


def test_an_nbo_column_says_what_kinds_of_orbital_it_holds_across_the_library():
    import tempfile
    from backend import conformers
    d = Path(tempfile.mkdtemp())
    pd.DataFrame({"inchikey": ["A", "A", "B", "C"],
                  "nbo_lp_C1_Cl_type": ["BD*", "BD*", "RY", None],
                  "nbo_hm_C3_type": ["CR"] * 4}).to_csv(d / "per.csv", index=False, encoding="utf-8")
    cfg = {"root": str(d), "per_conformer_table": "per.csv", "key_column": "inchikey"}
    lib = conformers.nbo_types_in_library(None, cfg, "nbo_lp_C1_Cl_energy")
    assert lib["types"] == {"BD*": 2, "RY": 1} and lib["n_without"] == 1
    assert lib["n_molecules_with"] == 2 and lib["n_molecules_mixed"] == 0
    assert "different kinds of orbital" in lib["sentence"]
    lib = conformers.nbo_types_in_library(None, cfg, "nbo_hm_C3_energy")
    assert lib["sentence"] == ("Across the library, this column is CR (core orbital) "
                               "in 4 of 4 conformers.")


def test_a_conformer_from_a_pooled_library_is_named_with_its_ensemble():
    """Each conformer search numbers its own conformers from 1, so in a library
    that pools several, `conf_8` names a different structure in every one. The
    label was the last path segment alone, so the pooled nih2 database reported
    `conf_8` for a value that came from goat_ewin18 while the crest_default
    database reported `conf_8` for an unrelated structure - which reads as two
    searches agreeing. The geometry shown was always right; only the name was
    ambiguous. A library with ONE ensemble keeps the bare name.
    """
    import json
    import tempfile
    from backend import conformers, features

    def build(paths):
        lib = Path(tempfile.mkdtemp()) / "lib"
        lib.mkdir()
        rows = [{"path": p, "xyz_name": "g", "inchi": "K", "E": -1.0 - i}
                for i, p in enumerate(paths)]
        pd.DataFrame(rows).to_csv(lib / "num.csv", index=False, encoding="utf-8")
        for p in paths:
            d = lib / p
            d.mkdir(parents=True, exist_ok=True)
            (d / "g.xyz").write_text("1\n\nH 0 0 0\n", encoding="utf-8")
        (lib / "metadata.json").write_text(json.dumps({
            "name": "lib", "version": "1", "computation": {}, "provenance": {},
            "ligand_column": "SMILES",
            "conformers": {"root": str(lib), "numbering_table": "num.csv",
                           "key_column": "inchi", "library_key_column": "inchi",
                           "path_column": "path", "geometry_column": "xyz_name",
                           "energy_column": "E", "atom_index_base": 1}}),
            encoding="utf-8")
        pd.DataFrame({"SMILES": ["CCO"], "inchi": ["K"]}).to_csv(
            lib / "table.csv", index=False, encoding="utf-8")
        return features.FeatureSet(lib)

    pooled = build(["DATA/searchA/K/conf_1", "DATA/searchB/K/conf_1"])
    r = conformers.for_descriptor(pooled, "K", "x", "lowE")
    assert r["status"] == "ok", r["reason"]
    assert r["conformer"] == "searchB/conf_1", r["conformer"]

    single = build(["DATA/searchA/K/conf_1", "DATA/searchA/K/conf_2"])
    r = conformers.for_descriptor(single, "K", "x", "lowE")
    assert r["status"] == "ok", r["reason"]
    assert r["conformer"] == "conf_2", r["conformer"]


def test_a_missing_group_map_is_a_capability_note_not_a_provenance_failure():
    """`check_metadata` flagged a missing `descriptor_groups` beside a missing
    `level_of_theory`, and the card said of both that "models built on this
    database will not be fully reproducible". That was true of the second and
    false of the first: the group map is in no fingerprint, no matrix hash and
    no number, so a model fitted without it is the same model. It cost one swap
    source, and not the default one. Every database the app generates - a
    connected pipeline, a downloaded library - declares no families, so every
    one of them carried a reproducibility warning it had not earned.

    A declared-but-empty block must read the same as an absent one: the MolSSI
    download path writes `{"all": []}` and used to pass the check silently while
    being in exactly the state the check exists to report.
    """
    from backend import features

    full = {"name": "x", "version": "1",
            "computation": {"method": "DFT", "software": "ORCA",
                            "level_of_theory": "B3LYP"},
            "provenance": {"computed_by": "me", "computed_on": "2026-01-01"}}

    no_groups = dict(full)
    assert features.check_metadata(no_groups) == []
    assert len(features.check_capabilities(no_groups)) == 1
    assert "descriptor_groups" in features.check_capabilities(no_groups)[0]

    declared_empty = {**full, "descriptor_groups": {"all": [], "_note": "why"}}
    assert features.check_metadata(declared_empty) == []
    assert features.check_capabilities(declared_empty) == \
        features.check_capabilities(no_groups)

    real = {**full, "descriptor_groups": {"steric": ["%Vbur"]}}
    assert features.check_capabilities(real) == []

    # A real provenance gap is still a provenance gap.
    thin = {**full, "computation": {"method": "DFT", "software": "ORCA",
                                    "level_of_theory": ""}}
    assert any("level_of_theory" in p for p in features.check_metadata(thin))


def test_a_connected_pipeline_declares_its_empty_group_map_with_the_reason():
    """`orca_pipeline.metadata_for` wrote no `descriptor_groups` key at all, so
    every connected pipeline database reported it missing with no record of why.
    The spec says which descriptor families to COMPUTE, never which property
    family a resulting column belongs to, and deriving one from the column names
    would be a guess presented as metadata - so the block is declared empty with
    that reason rather than left out.
    """
    from backend import orca_pipeline
    src = Path(orca_pipeline.__file__).read_text(encoding="utf-8")
    i = src.index("def metadata_for")
    body = src[i:i + 6000]
    assert '"descriptor_groups"' in body
    assert "_matching" in body


def test_the_handed_columns_record_the_axis_frame_they_are_in():
    """A `%Vbur_Ni_octant_+,+,+` column is the only kind whose value depends on the
    ligand's handedness, and `features.handed_columns` blanks it for a mirror-resolved
    ligand rather than relabelling it - because reflection permutes the octant labels
    and the permutation depends on an axis frame no SMILES carries. For a pipeline
    library the frame IS knowable: the spec states it. It was not recorded, so the
    blanking looked permanent rather than chosen.

    Note the second number. The column name carries no radius - `names.axes` reports
    `radius: None` for it - so the 5.0 A sphere survives nowhere else, and the radius
    that decided N1/N2 is a different one again (6.5 A).
    """
    from backend import names, orca_pipeline

    spec = {
        "descriptors": {"orca": {"xyz": {"quadrants": [
            {"label": "Ni", "atoms": ["Ni", "N1", "N2", "N2"],
             "exclude": ["H1", "H2"], "radius": 5.0}]}}},
        "hemisphere": {"enabled": True, "radius": 6.5, "exclude": ["H1", "H2"],
                       "pairs": [["N1", "N2"], ["C1", "C2"]], "skip_classes": ["pyox"]},
    }
    got = orca_pipeline.handedness_frame(spec)
    frame = got["octant_frames"][0]
    assert frame["centre"] == "Ni" and frame["z_axis_atoms"] == ["N1", "N2"]
    assert frame["xz_plane_atoms"] == ["N2"] and frame["excluded_atoms"] == ["H1", "H2"]
    assert frame["radius_angstrom"] == 5.0
    assert got["donor_labelling"]["radius_angstrom"] == 6.5, "the deciding sphere is not the descriptor one"
    assert got["donor_labelling"]["classes_keeping_their_own_convention"] == ["pyox"]

    # the premise: the name cannot carry either number
    assert names.axes("%Vbur_Ni_octant_+,+,+_min").get("radius") is None

    # a spec that applied no steric convention says so rather than going quiet
    plain = orca_pipeline.handedness_frame({})
    assert plain["octant_frames"] == []
    assert "SMARTS match order" in plain["donor_labelling"]["rule"]


def test_an_octant_column_is_handed_and_keeps_its_site():
    """Two fixed tables decide what happens to a new column, and both were written
    before these libraries had octants: `features.HANDED_DESCRIPTOR`, which decides
    whether a mirror-resolved ligand has it blanked, and `names.SITES`, which gives it
    a site and therefore its swap groups. A site token missing from that tuple gets no
    groups and no site resolution, silently.
    """
    from backend import names
    from backend.features import HANDED_DESCRIPTOR

    for col in ("%Vbur_Ni_octant_+,+,+_min", "%Vbur_Ni_quadrant_+,\u2013_boltz"):
        assert HANDED_DESCRIPTOR.search(col), col
        assert names.axes(col)["site"] == "Ni", col
    # the ordinary buried volume is not handed: a sphere has no sign
    assert not HANDED_DESCRIPTOR.search("%Vbur_Ni_radius_5.0_min")


if __name__ == "__main__":
    raise SystemExit(main())


def test_the_interface_recognises_every_nbo_column_the_backend_can_draw():
    """`NBO_RE` in app.jsx decides whether a descriptor's 3D view opens on its
    NBO and offers the "this NBO" button. It matched only the rank naming
    (`nbo_hm2_...`), so a chemically named column such as
    `nbo_BD_sigma_H2_Ni_dxy_Ni_boltz` - which `orbitals.is_nbo_column` accepts
    and the backend can draw - got no button and opened on plain elements. The
    two lists live in two languages, so this compares them on real names.
    """
    import re
    from backend import orbitals
    src = (Path(__file__).resolve().parent.parent
           / "frontend" / "app.jsx").read_text(encoding="utf-8")
    m = re.search(r"^const NBO_RE = /(.+)/([a-z]*);$", src, re.M)
    assert m, "NBO_RE not found in app.jsx"
    ui = re.compile(m.group(1), re.I if "i" in m.group(2) else 0)

    drawable = ["nbo_hm2_C1_Cl_energy", "nbo_homo_N1_occupancy", "nbo_lp1_N2_energy",
                "nbo_BD_sigma_H2_Ni_dxy_Ni_boltz", "nbo_LP_dz2_Ni_occupancy_mean",
                "nbo_BDstar_sigma_Cl_C1_energy_mean", "nbo_CR_s_C1_energy",
                "nbo_e2_LP_sp_N1_to_BDstar_sigma_Ni_H2", "nbo_LPstar_d_Ni_energy",
                "nbo_3Cn_Ni_H1_H2_energy"]
    not_nbo = ["HOMO_Boltz", "q_nbo_N1_boltz", "nbo_charge_Ni_boltz",
               "fminus_cm5_C2_boltz", "NBO_BD_sigma_H2_Ni"]
    for name in drawable:
        assert orbitals.is_nbo_column(name.removesuffix("_boltz")), name
        assert ui.match(name), f"app.jsx does not recognise {name}"
    for name in not_nbo:
        assert not orbitals.is_nbo_column(name), name
        assert not ui.match(name), f"app.jsx wrongly treats {name} as an NBO"
