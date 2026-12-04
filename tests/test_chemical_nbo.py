"""Chemically named NBO columns (orca_descriptors `naming: chemical`) resolve to an NBO through the
pipeline's per-conformer `nbo_keys.json`, never by re-deriving the naming here."""
import json

from backend import orbitals


def _folder(tmp_path, keys):
    (tmp_path / "nbo_keys.json").write_text(json.dumps({"version": 1, "keys": keys}))
    return tmp_path


KEYS = {
    "LP_p_Cl": [{"nbo_num": 12, "spin": None, "type": "LP", "energy": -0.40, "occupancy": 1.93, "primary": True},
                {"nbo_num": 13, "spin": None, "type": "LP", "energy": -0.38, "occupancy": 1.95, "primary": True}],
    "BDstar_sigma_C1_Cl": [{"nbo_num": 90, "spin": None, "type": "BD*", "energy": 0.21, "occupancy": 0.04, "primary": True}],
    "LP_p_Ca_alpha": [{"nbo_num": 20, "spin": "alpha", "type": "LP", "energy": -0.2, "occupancy": 0.98, "primary": True}],
    "LP_p_Ca_beta": [{"nbo_num": 20, "spin": "beta", "type": "LV", "energy": 0.1, "occupancy": 0.01, "primary": True}],
}


def test_column_recognised():
    for c in ("nbo_LP_p_Cl_energy_mean", "nbo_BDstar_sigma_C1_Cl_occupancy_max",
              "nbo_e2_LP_p_Cl_to_BDstar_sigma_C1_Cl", "nbo_hm2_C1_Cl_energy"):
        assert orbitals.is_nbo_column(c), c
    for c in ("npa_Cl_charge", "nao_Ca_Val-2px_frame_spin", "nbo_nlmo_error"):
        assert not orbitals.is_nbo_column(c), c


def test_statistic_picks_the_member(tmp_path):
    f = _folder(tmp_path, KEYS)
    assert orbitals.nbo_identity(f, "nbo_LP_p_Cl_energy_min", [])["row"]["nbo_num"] == 12
    assert orbitals.nbo_identity(f, "nbo_LP_p_Cl_energy_max", [])["row"]["nbo_num"] == 13
    ident = orbitals.nbo_identity(f, "nbo_LP_p_Cl_n", [])
    assert ident["row"]["nbo_num"] == 12 and "1 of 2" in ident["label"]


def test_longest_key_wins_and_spin_is_kept(tmp_path):
    f = _folder(tmp_path, {**KEYS, "LP_p_Cl_extra": [{"nbo_num": 99, "spin": None, "type": "LP",
                                                     "energy": 0, "occupancy": 0}]})
    assert orbitals.nbo_identity(f, "nbo_LP_p_Cl_extra_energy_mean", [])["row"]["nbo_num"] == 99
    beta = orbitals.nbo_identity(f, "nbo_LP_p_Ca_beta_occupancy_mean", [])
    assert beta["spin"] == "beta" and beta["row"]["nbo_type"] == "LV"


def test_e2_draws_the_donor(tmp_path):
    ident = orbitals.nbo_identity(_folder(tmp_path, KEYS), "nbo_e2_LP_p_Cl_to_BDstar_sigma_C1_Cl", [])
    assert ident["row"]["nbo_num"] == 12 and "donor" in ident["label"]


def test_absent_key_and_missing_index_say_why(tmp_path):
    assert "no NBO under" in orbitals.nbo_identity(_folder(tmp_path, KEYS), "nbo_LP_sp_N1_energy_mean", [])["reason"]
    empty = tmp_path / "empty"; empty.mkdir()
    assert "nbo_keys.json" in orbitals.nbo_identity(empty, "nbo_LP_p_Cl_energy_mean", [])["reason"]


def test_subset_wavefunction_keeps_orbital_positions():
    """A cut file (Subset, Index) parses with each orbital at its full-list position and spin."""
    basis = [{"Shell": "s", "Exponents": [1.0], "Coefficients": [1.0]}]
    data = {"Molecule": {"Atoms": [{"ElementLabel": "H", "ElementNumber": 1, "Coords": [0, 0, 0], "Basis": basis * 2}],
                         "CoordinateUnits": "Bohrs",
                         "MolecularOrbitals": {"OrbitalLabels": ["0H s", "0H s"], "Subset": True, "NBasisFunctions": 2,
                                               "MOs": [{"Index": 1, "MOCoefficients": [0, 1], "OrbitalEnergy": 0.1, "Occupancy": 0},
                                                       {"Index": 2, "MOCoefficients": [1, 0], "OrbitalEnergy": -0.5, "Occupancy": 1}]}}}
    parsed = orbitals.parse_orca_json(data)
    assert [(m["spin"], m["index"]) for m in parsed["mos"]] == [("Alpha", 1), ("Beta", 0)]
