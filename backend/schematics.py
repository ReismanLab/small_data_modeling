"""A picture of what the quantity IS, keyed by the descriptor's stem.

`features.describe_descriptor` answers "what is this" in prose from the
library's metadata. A chemist reading `nao_C2_Ryd-3p_occupancy_boltz` for the
first time wants the other half: a diagram of a natural atomic orbital
occupancy, drawn once, independent of any molecule.

Two of these are DescriPyTor's, MIT, vendored unchanged - see
`assets/schematics/ATTRIBUTION.md`. The rest are ours. A schematic illustrates
the **quantity**, never this run's numbers: the DescriPyTor charge map is CM5 on
its own example molecule, so its caption says so rather than letting it read as
a picture of our NPA values.

A stem with no schematic returns None and the panel shows the prose alone. That
is deliberate: an unrelated picture beside a descriptor is worse than no picture,
because it reads as an explanation.
"""
from __future__ import annotations

from pathlib import Path

ASSETS = Path(__file__).parent / "assets" / "schematics"

# Two ways to match the lowercased descriptor name. `tokens` is a substring
# test, longest wins, which is what most families need (`%vbur`, `nao`). `exact`
# is matched against the name split on non-alphanumerics, for the short Sterimol
# names - `L_Ni-N1_lowE` and `B5_Ni-N2_min` carry no family word at all, and a
# substring test for "l" or "b5" would also fire on "lumo" and "sb5".
_VENDOR = "DescriPyTor (Milo group), MIT - see ATTRIBUTION.md"
_OURS = "This project"

SCHEMATICS: list[tuple[tuple[str, ...], dict]] = [
    (("sterimol", "b1-b5"), {
        "file": "sterimol.descripytor.svg",
        "caption": "The Sterimol construction on an example ligand: L along the "
                   "attachment axis, B1 the smallest perpendicular width, B5 the "
                   "largest, and θ the angle between them. Drawn on "
                   "DescriPyTor's own structure, not on yours.",
        "source": _VENDOR, "exact": ("l", "b1", "b5", "b1-b5", "loc")}),
    (("%vbur", "vbur", "buried_volume"), {
        "file": "buried_volume.svg",
        "caption": "The fraction of a sphere of the stated radius, centred on the "
                   "site atom, that the ligand fills.",
        "source": _OURS}),
    (("sasa", "surface_area"), {
        "file": "sasa.svg",
        "caption": "The surface traced by the centre of a probe sphere rolled over "
                   "the van der Waals spheres.",
        "source": _OURS}),
    (("nao", "nho", "nbo_occupancy", "occupancy"), {
        "file": "nao_occupancy.svg",
        "caption": "The electron density on one atom resolved into natural atomic "
                   "orbitals; the descriptor is the occupancy of one of them, in "
                   "electrons.",
        "source": _OURS}),
    (("fplus", "fminus", "fzero", "fukui"), {
        "file": "fukui.svg",
        "caption": "How much density one atom gains or loses on reduction or "
                   "oxidation.",
        "source": _OURS}),
    (("npa", "nbo_charge", "charge", "mulliken", "loewdin"), {
        "file": "atomic_charge.descripytor.svg",
        "caption": "An atomic-charge map. DescriPyTor's example, computed with CM5 "
                   "on its own molecule - your charges are from a different "
                   "population analysis and a different structure, so read this as "
                   "a picture of the quantity, not of your numbers.",
        "source": _VENDOR}),
    (("nmr_shift", "nmr", "shift", "siso", "saniso"), {
        "file": "nmr_shift.svg",
        "caption": "The computed shift of the site nucleus; more density around it "
                   "shields it and moves the shift upfield.",
        "source": _OURS}),
    (("angle", "dist", "bond_length"), {
        "file": "geometry.svg",
        "caption": "A distance between two named atoms of the optimised structure, "
                   "or the angle at the atom between two of them.",
        "source": _OURS}),
    (("vib", "freq", "stretch", "bend"), {
        "file": "vibration.svg",
        "caption": "A normal mode of the optimised structure; the descriptor is its "
                   "frequency or intensity.",
        "source": _OURS}),
]

# Stems we have looked at and deliberately do not illustrate, so the coverage
# test distinguishes "not drawn yet" from "nothing useful to draw".
UNILLUSTRATED = {
    "homo", "lumo", "gap", "omega", "dipole", "energy", "scf_energy", "volume",
    "polarizability", "electronegativity", "hardness", "softness", "pyr",
    "tf", "n_conformers", "cpu_hours", "mass", "scf", "nbo_energy",
}


def for_name(full_name: str) -> dict | None:
    """The schematic for one descriptor column, or None.

    Matched on the name itself rather than on `names.axes`'s stem, because the
    stem keeps the family token (`nao_<site>_Ryd-3p_occupancy`) and a plain
    substring test over the whole name needs no second vocabulary to drift.
    """
    import re
    col = str(full_name).split("::")[-1].lower()
    words = set(re.split(r"[^a-z0-9%]+", col))
    best, best_len = None, 0
    for tokens, entry in SCHEMATICS:
        for t in tokens:
            if t in col and len(t) > best_len:
                best, best_len = entry, len(t)
        if best is not entry and words & set(entry.get("exact", ())):
            best, best_len = (best, best_len) if best_len else (entry, 1)
    if best is None:
        return None
    path = ASSETS / best["file"]
    if not path.exists():                            # pragma: no cover
        return None
    return {"name": path.name, "caption": best["caption"],
            "source": best["source"],
            "url": f"/api/schematics/{path.name}"}


def read(name: str) -> bytes:
    """The bytes of one schematic. The name is checked, not trusted."""
    safe = Path(str(name)).name
    path = ASSETS / safe
    if safe != str(name) or not path.is_file() or path.suffix != ".svg":
        raise KeyError(f"No schematic called '{str(name)[:60]}'")
    return path.read_bytes()
