"""Tests for the modules this project owns, as opposed to those it delegates.

Runs under pytest, or standalone with `python tests/test_layer.py` — useful
because these need only numpy and pandas, so they pass in environments where
scikit-learn and RDKit are absent.

Each test names the failure mode it guards against. Several are regressions for
bugs already found and fixed once.
"""
from __future__ import annotations

import sys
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
