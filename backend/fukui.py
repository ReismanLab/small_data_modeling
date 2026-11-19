"""Condensed Fukui indices on the structure, per atom.

A Fukui index says where a molecule reacts: f+ where it accepts an electron,
f- where it gives one up, f0 for radical attack. The descriptor tables carry
them for the labelled sites only - `fzero_mulliken_C2` and twenty others - but
the conformer's own `orca_condensed.json` carries the charges for EVERY atom in
all three states, so the whole map can be drawn beside the number.

Two things decided by measurement rather than taste:

**Which definition.** The file holds two. `gxtb.fukui` is xtb's own `--vfukui`
output; the other is the difference of Mulliken charges between the neutral,
cation and anion states. They are not the same number - on a real conformer the
Ni atom is 0.276 under the first and 0.315 under the second. The descriptor
columns are the SECOND (checked on seven labelled sites of one conformer:
0.315, -0.010, 0.050, 0.031, 0.069, 0.087, -0.009, every one an exact match to
three decimals), so that is what is drawn, or the picture would be of a
different quantity from the number it sits beside. xtb's own values are
returned alongside under `alternative` rather than discarded.

**Not an isosurface.** A condensed Fukui index is one number per atom, not a
density. Drawn as a coloured sphere per atom it says exactly what it is; drawn
as a smooth surface it would claim a resolution the data does not have.
"""
from __future__ import annotations

import json
from pathlib import Path

FILENAME = "orca_condensed.json"

# The three states, under the names the condensed file uses. `oxidation` is the
# cation (one electron removed) and `reduction` the anion - not the other way
# round, which is the easy mistake here and would silently swap f+ with f-.
NEUTRAL, CATION, ANION = "singlepoint", "oxidation", "reduction"

KINDS = {
    "f_plus": "f+, where the molecule accepts an electron - the electrophilic site",
    "f_minus": "f-, where it gives one up - the nucleophilic site",
    "f_zero": "f0, the average of the two - the radical site",
}


# Which charge set a descriptor name is built on. The ORCA libraries' `cm5`
# is a copy of Hirshfeld (their own `charges.note` says the CM5 correction is
# not implemented), and their `fminus_cm5_*` columns are exactly Hirshfeld
# differences over the three states - checked on BnCl, C2 f- 0.0981 both ways.
# Drawing Mulliken beside a cm5 column would be a map of a different quantity.
PARTITION_OF = (("cm5", "hirshfeld"), ("hirshfeld", "hirshfeld"),
                ("loewdin", "loewdin"), ("chelpg", "chelpg"),
                ("mulliken", "mulliken"))

# Atomic charges a descriptor can be drawn against, under their own names.
CHARGE_SETS = ("mulliken", "loewdin", "hirshfeld", "chelpg", "nbo")


def partition_for(name: str) -> str:
    """The charge set behind a Fukui or charge column; Mulliken by default."""
    low = str(name).lower()
    for token, partition in PARTITION_OF:
        if token in low:
            return partition
    return "mulliken"


def neutral_charges(doc: dict) -> dict:
    """Every atomic charge set of the neutral molecule, per atom.

    NPA (`nbo`) is only stored for the neutral state at the top level, so it
    can be drawn as a charge but not differenced into a Fukui index here.
    """
    sp = ((doc.get("states") or {}).get(NEUTRAL) or {}).get("charges") or {}
    top = doc.get("charges") or {}
    out = {}
    for k in CHARGE_SETS:
        q = sp.get(k) if k in sp else top.get(k)
        if q and all(x is not None for x in q):
            out[k] = [float(x) for x in q]
    return out


def _charges(state: dict | None, partition: str) -> list[float] | None:
    if not state:
        return None
    q = (state.get("charges") or {}).get(partition)
    if not q or any(x is None for x in q):
        return None
    return [float(x) for x in q]


def read(folder: Path, partition: str = "mulliken") -> dict:
    """Per-atom f+, f- and f0 for one conformer folder.

    Always returns a dict with a `reason` when it cannot: a missing redox state
    is an ordinary state of a half-run tree, not an error, and the rest of the
    3D view works without it.
    """
    out = {"ok": False, "reason": None, "partition": partition,
           "elements": [], "f_plus": [], "f_minus": [], "f_zero": [],
           "alternative": None, "definition": None, "charges": {}}
    path = Path(folder) / FILENAME
    if not path.exists():
        out["reason"] = (f"This conformer has no {FILENAME}, so its Fukui "
                         f"indices cannot be read.")
        return out
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:                                   # noqa: BLE001
        out["reason"] = f"{FILENAME} could not be read: {exc}"
        return out

    out["charges"] = neutral_charges(doc)
    out["elements"] = [str(a.get("atom")) for a in (doc.get("molecule") or {}).get("atoms") or []]
    states = doc.get("states") or {}
    qn = _charges(states.get(NEUTRAL), partition)
    qc = _charges(states.get(CATION), partition)
    qa = _charges(states.get(ANION), partition)
    missing = [name for name, q in ((NEUTRAL, qn), (CATION, qc), (ANION, qa))
               if q is None]
    if missing:
        out["reason"] = (
            "Fukui indices need the neutral, cation and anion of this "
            "conformer and this one has no " + ", ".join(missing) + " "
            + f"{partition} charges, so they cannot be formed.")
        return out
    if not (len(qn) == len(qc) == len(qa)):
        out["reason"] = ("The three redox states of this conformer have "
                         "different numbers of atoms, so their charges cannot "
                         "be subtracted.")
        return out

    out["elements"] = [str(a.get("atom")) for a in (doc.get("molecule") or {}).get("atoms") or []]
    out["f_plus"] = [n - a for n, a in zip(qn, qa)]
    out["f_minus"] = [c - n for c, n in zip(qc, qn)]
    out["f_zero"] = [0.5 * (p + m) for p, m in zip(out["f_plus"], out["f_minus"])]
    out["ok"] = True
    out["definition"] = (
        f"f+ = q(neutral) - q(anion), f- = q(cation) - q(neutral), "
        f"f0 their mean, on {partition} charges - the same construction the "
        f"library's own fplus_/fminus_/fzero_{partition}_* columns use.")

    # xtb's own --vfukui numbers, when the run asked for them. Kept apart and
    # named: they are a different estimate of the same quantity and differ by
    # a few hundredths, so merging the two would make the map unattributable.
    own = (doc.get("gxtb") or {}).get("fukui")
    if isinstance(own, list) and own:
        out["alternative"] = {
            "name": "xtb --vfukui",
            "f_plus": [x.get("f_plus") for x in own],
            "f_minus": [x.get("f_minus") for x in own],
            "f_zero": [x.get("f_zero") for x in own],
            "note": ("The calculation also printed its own Fukui indices. They "
                     "are a different estimate - on a measured conformer the "
                     "metal came out 0.276 against 0.315 - and the descriptor "
                     "columns follow the charge differences, which is what is "
                     "drawn."),
        }
    return out
