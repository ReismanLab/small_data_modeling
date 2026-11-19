"""The normal mode behind a vibrational descriptor, so it can be animated.

DescriPyTor's `vib_freq_A-B` / `vib_amp_A-B` (and the `_bend_` pair) are the
frequency and amplitude of ONE normal mode: among the modes inside a frequency
window, the one that moves the atom pair A-B the most. The column records the
frequency and nothing else - not which mode - so the mode is found again here
by matching that frequency against the conformer's own mode list in
`orca_condensed.json`, which is the frequency calculation the column was read
from. A match further than `MATCH_TOL_CM` is refused rather than taken as the
nearest: two modes a few cm-1 apart are common, and animating the neighbour
would show the wrong motion with nothing to say so.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

FILENAME = "orca_condensed.json"
MATCH_TOL_CM = 1.0


def frequency_column(stem: str) -> str:
    """`vib_amp_bend_Cl-C3` -> `vib_freq_bend_Cl-C3`: the column that names the
    mode. An amplitude descriptor is a property of the same mode as its
    frequency twin, so it is drawn from it."""
    return re.sub(r"^vib_amp", "vib_freq", stem)


def mode_for(folder: Path, frequency: float | None) -> dict:
    """The mode of this conformer at `frequency` cm-1, with its displacements.

    Displacements are ORCA's normal-mode vectors as the pipeline stored them
    (mass-weighted, unit length over the molecule), one [dx, dy, dz] per atom
    in the order of the conformer's xyz.
    """
    out = {"ok": False, "reason": None, "frequency_cm": None,
           "ir_intensity_km_mol": None, "mode_index": None,
           "displacements": None, "n_modes": 0, "n_imaginary": None,
           "delta_cm": None, "normalization": None}
    if frequency is None or frequency != frequency:            # None or NaN
        out["reason"] = ("This conformer has no value for this descriptor - no "
                         "mode fell inside the frequency window that defines "
                         "it - so there is no mode to show.")
        return out
    path = Path(folder) / FILENAME
    if not path.exists():
        out["reason"] = f"This conformer has no {FILENAME}, so its modes cannot be read."
        return out
    try:
        vib = (json.loads(path.read_text(encoding="utf-8")) or {}).get("vibrations") or {}
    except Exception as exc:                                    # noqa: BLE001
        out["reason"] = f"{FILENAME} could not be read: {exc}"
        return out
    modes = vib.get("modes") or []
    out.update(n_modes=len(modes), n_imaginary=vib.get("n_imaginary"),
               normalization=vib.get("note"))
    if not modes:
        out["reason"] = ("This conformer's calculation stored no vibrational "
                         "modes, so the motion cannot be shown.")
        return out
    best = min(modes, key=lambda m: abs(float(m.get("frequency_cm-1") or 0) - frequency))
    delta = abs(float(best.get("frequency_cm-1") or 0) - frequency)
    out["delta_cm"] = delta
    if delta > MATCH_TOL_CM:
        out["reason"] = (f"No mode of this conformer is within {MATCH_TOL_CM:g} "
                         f"cm-1 of the descriptor's {frequency:.1f} cm-1 (nearest "
                         f"{float(best['frequency_cm-1']):.1f}), so which mode it "
                         f"came from cannot be told and none is shown.")
        return out
    out.update(ok=True, frequency_cm=float(best["frequency_cm-1"]),
               ir_intensity_km_mol=best.get("ir_intensity_km_per_mol"),
               mode_index=best.get("mode_index"),
               displacements=[[d.get("dx", 0.0), d.get("dy", 0.0), d.get("dz", 0.0)]
                              for d in best.get("displacements") or []])
    return out


def dipole(folder: Path, xyz: str) -> dict:
    """The molecular dipole of this conformer, to draw as an arrow.

    ORCA reports it in the frame of the input coordinates about the centre of
    mass, so it is drawn from the centre of mass of the same xyz. Physics
    convention: the vector points from the negative end to the positive one.
    The `dipole_x_C1-Cl-C2` style columns are components in a frame built on
    three atoms; the arrow is the whole vector, and those three atoms are marked.
    """
    out = {"ok": False, "reason": None}
    path = Path(folder) / FILENAME
    try:
        props = (json.loads(path.read_text(encoding="utf-8")) or {}).get("properties") or {}
    except Exception as exc:                                    # noqa: BLE001
        out["reason"] = f"{FILENAME} could not be read: {exc}"
        return out
    d = props.get("dipole") or {}
    if not all(isinstance(d.get(k), (int, float)) for k in ("x", "y", "z")):
        out["reason"] = "This conformer's calculation stored no dipole vector."
        return out
    try:
        from rdkit.Chem import GetPeriodicTable
        pt = GetPeriodicTable()
        rows = [ln.split() for ln in xyz.strip().splitlines()[2:] if ln.strip()]
        m = [pt.GetAtomicWeight(r[0]) for r in rows]
        c = [sum(w * float(r[k + 1]) for w, r in zip(m, rows)) / sum(m) for k in range(3)]
    except Exception:                                           # noqa: BLE001
        out["reason"] = "The centre of mass could not be computed from the geometry."
        return out
    out.update(ok=True, vector=[float(d["x"]), float(d["y"]), float(d["z"])],
               total=float(d.get("total") or 0.0), units=d.get("units") or "debye",
               origin=c, state=d.get("state"))
    return out
