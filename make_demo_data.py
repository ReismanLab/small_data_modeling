"""Create a small synthetic dataset and two descriptor databases.

Purpose: let the whole interface be exercised before your real databases are
in place. Everything it writes is clearly labelled as synthetic.

    python make_demo_data.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FEAT = ROOT / "data" / "features"
DEMO = ROOT / "data" / "demo"

# 60 plausible P-ligand SMILES built combinatorially (synthetic, not curated)
CORES = ["P({a})({b}){c}", "c1ccc(P({a}){b})cc1", "C1CCC(P({a}){b})CC1"]
SUBS = ["c1ccccc1", "C(C)C", "C1CCCCC1", "c1ccc(F)cc1", "c1ccc(OC)cc1",
        "C(C)(C)C", "c1ccc(C(F)(F)F)cc1", "CC"]
TAILS = ["C", "c1ccccc1", "N(C)C", "OC"]

GROUPS = {
    "sterics": ["buried_volume", "cone_angle", "sasa", "min_donor_angle"],
    "electronics": ["homo", "lumo", "nbo_charge_p", "dipole"],
    "geometry": ["m_p_distance", "bite_angle"],
}
ALL_DESC = [c for g in GROUPS.values() for c in g]


def ligands(n: int = 60) -> list[str]:
    """Deterministic, distinct, and guaranteed to terminate."""
    from itertools import product

    seen: list[str] = []
    for core, a, b, c in product(CORES, SUBS, SUBS, TAILS):
        s = core.format(a=a, b=b, c=c)
        if s not in seen:
            seen.append(s)
        if len(seen) == n:
            return seen
    raise RuntimeError(f"only {len(seen)} distinct ligands available, wanted {n}")


def descriptors(smis: list[str], rng, shift: float, scale: float) -> pd.DataFrame:
    n = len(smis)
    base = rng.normal(0, 1, (n, len(ALL_DESC)))
    # make within-group descriptors correlated, as real ones are
    k = 0
    for members in GROUPS.values():
        shared = rng.normal(0, 1, n)
        for m in members:
            base[:, ALL_DESC.index(m)] = 0.75 * shared + 0.55 * base[:, k % len(ALL_DESC)]
            k += 1
    df = pd.DataFrame(base, columns=ALL_DESC)
    df["buried_volume"] = 30 + 8 * df["buried_volume"] * scale + shift
    df["cone_angle"] = 150 + 25 * df["cone_angle"] * scale
    df["sasa"] = 300 + 40 * df["sasa"]
    df["min_donor_angle"] = 100 + 12 * df["min_donor_angle"]
    df["homo"] = -6.0 + 0.6 * df["homo"]
    df["lumo"] = -0.5 + 0.7 * df["lumo"]
    df["nbo_charge_p"] = 0.6 + 0.15 * df["nbo_charge_p"]
    df["dipole"] = 3.0 + 1.2 * np.abs(df["dipole"])
    df["m_p_distance"] = 2.2 + 0.08 * df["m_p_distance"]
    df["bite_angle"] = 95 + 9 * df["bite_angle"]
    df.insert(0, "ligand_smiles", smis)
    df.insert(1, "ligand_name", [f"L{i + 1:03d}" for i in range(n)])
    return df.round(4)


def metadata(name: str, label: str, note: str) -> dict:
    return {
        "name": name, "label": label, "version": "1.0",
        "description": f"SYNTHETIC demo database ({label}). Replace with real values.",
        "ligand_column": "ligand_smiles",
        "computation": {
            "method": "SYNTHETIC - random numbers, not a calculation",
            "level_of_theory": "n/a (demo)",
            "software": "make_demo_data.py",
            "geometry": "n/a", "conformer_protocol": "n/a", "solvation": "n/a",
            "descriptor_engine": "numpy random generator",
        },
        "provenance": {
            "computed_by": "make_demo_data.py",
            "computed_on": "generated on demand",
            "notes": note,
        },
        "descriptor_groups": GROUPS,
        "units": {"cone_angle": "degrees", "buried_volume": "percent",
                  "homo": "eV", "lumo": "eV", "dipole": "debye",
                  "m_p_distance": "angstrom", "bite_angle": "degrees",
                  "sasa": "angstrom^2", "min_donor_angle": "degrees"},
        "citation": "none - synthetic demonstration data",
    }


def demo_seed(key: str) -> int:
    """A seed for one demo library, the same in every Python process.

    It was `abs(hash(key)) % 2**31`. Python randomises string hashes per process
    (PYTHONHASHSEED), so every fresh install generated different synthetic
    descriptors, and the self-test's CV R2 - documented as "0.7794, the same
    number every time" - came out 0.3561 in one clean checkout and 0.8332 in
    another of the same commit. CRC32 of the name is fixed by the bytes.
    """
    import zlib
    return zlib.crc32(key.encode("utf-8"))


def main() -> None:
    rng = np.random.default_rng(7)
    smis = ligands(60)
    DEMO.mkdir(parents=True, exist_ok=True)

    specs = [("NiH2_demo", "Ni(H)2 complex (demo)", 0.0, 1.0),
             ("freeligand_demo", "Free ligand (demo)", 2.0, 0.8)]
    frames = {}
    for key, label, shift, scale in specs:
        d = FEAT / key
        d.mkdir(parents=True, exist_ok=True)
        df = descriptors(smis, np.random.default_rng(demo_seed(key)), shift, scale)
        # leave 6 ligands out of the second database, to exercise coverage warnings
        if key == "freeligand_demo":
            df = df.iloc[:-6].reset_index(drop=True)
        df.to_csv(d / "descriptors.csv", index=False, encoding="utf-8")
        (d / "metadata.json").write_text(json.dumps(
            metadata(key, label, "Synthetic data for interface testing."), indent=2))
        frames[key] = df
        print(f"wrote {d/'descriptors.csv'}  ({len(df)} ligands)")

    # an outcome that genuinely depends on two descriptors, plus noise
    ref = frames["NiH2_demo"].set_index("ligand_smiles")
    bv = ref["buried_volume"].to_numpy()
    homo = ref["homo"].to_numpy()
    z = lambda a: (a - a.mean()) / a.std()
    ee = 70 + 12 * z(bv) - 7 * z(homo) + rng.normal(0, 5, len(bv))
    yld = 60 + 9 * z(bv) + rng.normal(0, 12, len(bv))

    table = pd.DataFrame({
        "Ligand SMILES": ref.index,
        "Ligand": ref["ligand_name"].to_numpy(),
        "ee (%)": np.clip(ee, -99, 99).round(1),
        "Yield %": np.clip(yld, 0, 100).round(1),
        "Exp ref": [f"JS-{200 + i}" for i in range(len(bv))],
        "Notes": [""] * len(bv),
    })
    # a few deliberate messes, so the warning screen has something to say
    table["Yield %"] = table["Yield %"].astype(object)
    table.loc[3, "Yield %"] = "n.d."
    table.loc[7, "Ligand SMILES"] = "not-a-molecule"
    table.loc[11, "ee (%)"] = None
    table = pd.concat([table, table.iloc[[0]]], ignore_index=True)  # a replicate

    p = DEMO / "demo_ligand_results.csv"
    table.to_csv(p, index=False, encoding="utf-8")
    table.to_excel(DEMO / "demo_ligand_results.xlsx", index=False)
    print(f"wrote {p}  ({len(table)} rows, with deliberate mistakes)")
    print("\nStart the app, then drop data/demo/demo_ligand_results.csv on it.")


if __name__ == "__main__":
    main()
