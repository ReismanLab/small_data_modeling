"""The structure behind a condensed descriptor.

`%Vbur_atom_C1_radius_3.5_min` is one number taken from a conformer ensemble.
The schematic says what buried volume is and the 2D picture says which atom it
was measured on; neither shows the geometry that actually produced the number,
which for a steric descriptor is the thing a chemist wants to look at.

Each condensation needs a different answer, and only one of them is a single
structure in any honest sense:

    low_E   the lowest-SCF-energy conformer. Exact.
    min/max the conformer with the smallest/largest value OF THIS COLUMN. Exact,
            but different columns of the same molecule win on different
            conformers, so it has to be looked up per descriptor.
    Boltz   a weighted average over the whole ensemble. **No conformer is the
            Boltzmann value.** The lowest-energy one is shown as a placeholder,
            labelled, with the weight it carries and how many conformers are
            needed to reach 90% - so a 12% placeholder cannot be mistaken for
            the structure the number came from.
    avg     the same, unweighted; also a placeholder.

What this needs from the library is a `conformers` block naming the calculation
tree and two tables; see `data/features/README.md`. Nothing is copied: the
geometries are read from where they were computed, so the descriptor file's own
hash still carries the provenance.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import pandas as pd

from . import fukui as _fukui
from . import names, sites

BLOCK = "conformers"

# How many atoms each drawable kind uses. One table, in `names`, so the parser
# and the drawing cannot disagree about what a kind means.
ARITY_FOR = names.ARITY

# ORCA's own Boltzmann constant in Hartree/K, matching the aggregation that
# produced the `_boltz` columns. A second value here would make our weights
# disagree with theirs in the last digits for no reason.
KB_HARTREE_PER_K = 3.166811563e-6
HARTREE_KCAL = 627.5094740631

# Below this Boltzmann weight a conformer is, for practical purposes, not
# populated. Used only to annotate a min/max, never to hide one.
UNPOPULATED = 0.01

DEFAULTS = {
    "numbering_table": None, "per_conformer_table": None,
    "path_column": "path", "geometry_column": "xyz_name",
    "key_column": "inchi", "library_key_column": "inchikey",
    "energy_column": "SCF_energy", "temperature_k": 298.15,
    "atom_index_base": 1, "site_columns": None,
}


def source(fs) -> tuple[dict | None, str | None]:
    """(the conformers block, where it came from). Overlay first.

    Deliberately not `sites._blocks`: that narrows the library's metadata to its
    `descriptor_sites` sub-block, and the conformer tree is a property of the
    whole database rather than of its sites. It is read from the top level of
    `sites.json` or of `metadata.json`.
    """
    import json
    candidates = []
    path = sites.overlay_path(fs)
    if path.exists():
        try:
            candidates.append((json.loads(path.read_text(encoding="utf-8")),
                               f"{fs.key}/{sites.OVERLAY}"))
        except Exception:                            # noqa: BLE001
            pass
    candidates.append((fs.meta or {}, "metadata.json"))
    for block, label in candidates:
        cfg = block.get(BLOCK)
        if cfg:
            out = dict(DEFAULTS)
            out.update(cfg)
            return out, f"{label} {BLOCK}"
    return None, None


def missing_source_note(library: str) -> str:
    """Deliberately a warning, not a refusal. Everything else about the
    descriptor works; the only thing missing is the 3D view."""
    return (f"No conformer geometries are connected for '{library}', so the 3D "
            f"structure behind a value cannot be shown. Everything else on this "
            f"descriptor still works. Connect them on the Descriptors step, "
            f"under the database's own card.")


@lru_cache(maxsize=8)
def _read(path: str, mtime: float) -> pd.DataFrame:
    """Cached on the file's mtime, so an edited table is re-read."""
    return pd.read_csv(path, encoding="utf-8", low_memory=False)


def _table(cfg: dict, which: str) -> pd.DataFrame | None:
    name = cfg.get(which)
    if not name:
        return None
    path = Path(cfg.get("root") or ".").expanduser() / str(name)
    if not path.exists():
        return None
    return _read(str(path), path.stat().st_mtime)


def weights(energies) -> list[float]:
    """Boltzmann weights from energies in Hartree, as the aggregation computed them."""
    e = [float(x) for x in energies]
    if not e:
        return []
    lo = min(e)
    kt = KB_HARTREE_PER_K * 298.15
    w = [math.exp(-(x - lo) / kt) for x in e]
    total = sum(w)
    return [x / total for x in w] if total else [float("nan")] * len(w)


def available(fs) -> dict:
    """What this library can show, without looking up any one molecule."""
    cfg, where = source(fs)
    if not cfg:
        return {"ok": False, "reason": missing_source_note(fs.key)}
    num = _table(cfg, "numbering_table")
    per = _table(cfg, "per_conformer_table")
    if num is None:
        return {"ok": False, "reason": (
            f"The conformer block of '{fs.key}' names a numbering table that is "
            f"not there ({cfg.get('root')}/{cfg.get('numbering_table')}).")}
    # The numbering table is the whole ensemble; the per-conformer table is what
    # the descriptors were actually computed from. They differ whenever the run
    # pruned (4,539 geometries against 2,848 described on one real library), and
    # a pruned conformer can never be the answer to "which one gave this value"
    # although its geometry is right there - so both counts are reported.
    described = int(len(per)) if per is not None else None
    return {
        "ok": True, "source": where,
        "n_conformers": int(len(num)),
        "n_conformers_described": described,
        "pruning_note": None if described is None or described == len(num) else (
            f"Descriptors were computed from {described:,} of these "
            f"{len(num):,} conformers; the rest were pruned before extraction, "
            f"so their geometries open but no condensed value comes from them."),
        "n_molecules": int(num[cfg["key_column"]].nunique()),
        "has_per_conformer_values": per is not None,
        "per_conformer_note": None if per is not None else (
            "Only the lowest-energy conformer can be shown: this library has no "
            "per-conformer descriptor table, so which conformer gave a _min or "
            "_max value is not recorded anywhere. Re-run the extract stage of "
            "orca_descriptors to produce one - the numbering stage is already "
            "done - and name it as per_conformer_table."),
    }


def for_descriptor(fs, key_value: str, column: str,
                   condensation: str | None, site: str | None = None,
                   measure: dict | None = None) -> dict:
    """The conformer behind one condensed value of one molecule.

    `column` is the descriptor name with its condensation suffix removed - the
    per-conformer table stores exactly those un-suffixed names.

    `measure` is `names.measurement(...)`: which atoms the quantity is measured
    on and what shape that is. Every one of them is marked, and for the
    geometric kinds the construction itself is drawn - the line through the two
    atoms of a distance, the two lines of an angle. `site` alone is kept for
    callers that know only one atom; `measure` wins where both are given.
    """
    out = {"status": "unavailable", "reason": None, "basis": None,
           "conformer": None, "xyz": None, "energy_hartree": None,
           "relative_energy_kcal": None, "weight": None, "n_conformers": 0,
           "n_for_90_percent": None, "site_atom": None, "is_placeholder": False,
           "population_note": None, "site_atoms": [], "geometry": None,
           "folder": None, "fukui": None,
           "geometry_note": None}
    cfg, _ = source(fs)
    if not cfg:
        out["reason"] = missing_source_note(fs.key)
        return out
    num = _table(cfg, "numbering_table")
    if num is None:
        out["reason"] = available(fs)["reason"]
        return out

    g = num[num[cfg["key_column"]].astype(str) == str(key_value)]
    if g.empty:
        out.update(status="not_found", reason=(
            f"No conformers are recorded for '{key_value}' in this library's "
            f"numbering table."))
        return out
    e = pd.to_numeric(g[cfg["energy_column"]], errors="coerce")
    g, e = g[e.notna()], e[e.notna()]
    if g.empty:
        out.update(status="not_found",
                   reason="Every conformer of this molecule has no SCF energy.")
        return out
    out["n_conformers"] = int(len(g))
    w = weights(e.tolist())
    order = sorted(range(len(w)), key=lambda i: -w[i])
    cum, n90 = 0.0, len(w)
    for n, i in enumerate(order, 1):
        cum += w[i]
        if cum >= 0.9:
            n90 = n
            break
    out["n_for_90_percent"] = n90

    pos = None
    cond = (condensation or "").lower()
    if cond in ("min", "max"):
        per = _table(cfg, "per_conformer_table")
        if per is None:
            out.update(status="no_per_conformer_table",
                       reason=available(fs)["per_conformer_note"])
            return out
        sub = per[per[cfg["key_column"]].astype(str) == str(key_value)]
        if column not in per.columns or sub.empty:
            out.update(status="no_per_conformer_table", reason=(
                f"'{column}' is not a column of this library's per-conformer "
                f"table, so which conformer gave its {cond} is not recorded."))
            return out
        v = pd.to_numeric(sub[column], errors="coerce")
        if v.notna().sum() == 0:
            out.update(status="not_found", reason=(
                f"No conformer of this molecule has a value for '{column}'."))
            return out
        want = sub.loc[v.idxmin() if cond == "min" else v.idxmax(),
                       cfg["path_column"]]
        hit = g[g[cfg["path_column"]].astype(str).str.rstrip("/")
                == str(want).rstrip("/")]
        if hit.empty:
            out.update(status="not_found", reason=(
                "The conformer that gave this value is in the per-conformer "
                "table but not in the numbering table, so its geometry cannot "
                "be located."))
            return out
        pos = g.index.get_loc(hit.index[0])
        out["basis"] = f"the conformer with the {cond} value of this descriptor"
    else:
        pos = int(e.reset_index(drop=True).idxmin())
        if cond in ("boltz", "avg"):
            out["is_placeholder"] = True
            out["basis"] = (
                "the lowest-energy conformer, shown as a placeholder: a "
                f"{'Boltzmann-weighted' if cond == 'boltz' else 'mean'} value is "
                "an average over the whole ensemble and no single conformer "
                "carries it")
        else:
            out["basis"] = "the lowest-energy conformer"

    row = g.iloc[pos]
    rel = (float(e.iloc[pos]) - float(e.min())) * HARTREE_KCAL
    # A min or max is the extreme over the ensemble, and the extreme is often
    # reached in a conformer nothing populates - measured on a real 41-conformer
    # ligand, %Vbur_C1_3.5_min came from one 5.35 kcal/mol up carrying 0.0% of
    # the weight. That is not a bug in the descriptor, but it changes how the
    # picture should be read, so it is said rather than left to be noticed.
    if cond in ("min", "max") and w[pos] < UNPOPULATED:
        out["population_note"] = (
            f"This conformer carries under {UNPOPULATED:.0%} of the Boltzmann "
            f"population and sits {rel:.1f} kcal/mol above the lowest-energy "
            f"one. The {cond} is a real extreme over the ensemble, but it is "
            f"not a structure the reaction spends time in.")
    out.update(status="ok", weight=float(w[pos]),
               energy_hartree=float(e.iloc[pos]),
               relative_energy_kcal=rel,
               conformer=str(row[cfg["path_column"]]).rstrip("/").split("/")[-1])

    base = Path(cfg.get("root") or ".").expanduser()
    geo = base / str(row[cfg["path_column"]]).strip("/") / (
        f"{row[cfg['geometry_column']]}.xyz")
    if not geo.exists():
        out.update(status="no_geometry", xyz=None, reason=(
            f"The conformer is recorded but its geometry file is not there "
            f"({geo})."))
        return out
    out["xyz"] = geo.read_text(encoding="utf-8")
    # The reactivity map of the SAME conformer, from the calculation that is
    # already open beside it. Read here rather than behind a route of its own
    # because it is one small file in the folder the geometry just came from,
    # and a second round trip would let the two drift apart - a Fukui map drawn
    # on a different conformer from the structure under it would be invisible.
    out["folder"] = str(row[cfg["path_column"]]).strip("/")
    out["fukui"] = _fukui.read(geo.parent)

    # The numbering table gives the site atom per conformer, which is exact -
    # it is what the descriptor was computed against, not a SMARTS guess.
    wanted = list((measure or {}).get("sites") or ([site] if site else []))
    marks, missing = [], []
    for label in wanted:
        if label not in g.columns:
            missing.append(label)
            continue
        try:
            marks.append({"label": label,
                          "index": int(row[label]) - int(cfg["atom_index_base"])})
        except (TypeError, ValueError):
            missing.append(label)
    out["site_atoms"] = marks
    out["site_atom"] = marks[0]["index"] if marks else None
    if missing:
        out["geometry_note"] = (
            "This library's numbering table does not say which atom is "
            + ", ".join(missing) + ", so "
            + ("it is" if len(missing) == 1 else "they are") + " not marked.")
    out["geometry"] = _construction(out["xyz"], measure, marks)
    return out


# --------------------------------------------------------------------------- #
# the construction behind the number
# --------------------------------------------------------------------------- #
def _coords(xyz: str) -> list[list[float]]:
    lines = str(xyz).splitlines()
    try:
        n = int(lines[0].split()[0])
    except (IndexError, ValueError):
        return []
    out = []
    for line in lines[2:2 + n]:
        f = line.split()
        if len(f) < 4:
            return []
        out.append([float(f[1]), float(f[2]), float(f[3])])
    return out


def _sub(a, b):
    return [a[i] - b[i] for i in range(3)]


def _norm(v):
    return math.sqrt(sum(x * x for x in v))


def _dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]]


def _construction(xyz, measure, marks) -> dict | None:
    """What to draw, and the value the geometry itself gives.

    The value is recomputed from the coordinates rather than taken from the
    descriptor table, and that is the point of showing it: it is the geometry
    on screen, so if it disagrees with the condensed value the reader is looking
    at the wrong conformer. The two agree only for `_lowE`, `_min` and `_max`;
    a Boltzmann average is not any one structure's number and says so already.
    """
    kind = (measure or {}).get("kind")
    if not kind or kind == "atoms" or not xyz or not marks:
        return None
    need = ARITY_FOR.get(kind)
    if need and len(marks) < need:
        return None
    pts = _coords(xyz)
    used = marks[:need] if need else marks
    idx = [m["index"] for m in used]
    labels = [m["label"] for m in used]
    if any(i < 0 or i >= len(pts) for i in idx):
        return None
    p = [pts[i] for i in idx]

    if kind == "sphere":
        return {"kind": "sphere", "atoms": idx, "labels": labels,
                "radius": (measure or {}).get("radius"),
                "value": (measure or {}).get("radius"), "unit": "\u00c5",
                "text": (f"a sphere of radius "
                         f"{(measure or {}).get('radius')} \u00c5 on {labels[0]}")}
    if kind in ("distance", "axis"):
        d = _norm(_sub(p[1], p[0]))
        if kind == "axis":
            out = {"kind": "axis", "atoms": idx, "labels": labels,
                   "value": d, "unit": "\u00c5",
                   # Short, because it is drawn ON the picture next to three
                   # arrow labels; the sentence goes in the prose below it.
                   "label": f"{labels[0]}\u2192{labels[1]} axis",
                   "text": (f"measured along the {labels[0]}\u2192{labels[1]} "
                            f"axis, which is {d:.3f} \u00c5 long"),
                   "note": ("The dashed line is the axis the Sterimol quantity "
                            "is measured along, in the order the descriptor "
                            "names the two atoms.")}
            out["sterimol"] = _sterimol_vectors(xyz, idx, labels)
            return out
        return {"kind": "distance", "atoms": idx, "labels": labels,
                "value": d, "unit": "\u00c5",
                "text": f"{labels[0]}\u2013{labels[1]} = {d:.3f} \u00c5"}
    if kind == "angle":
        u, v = _sub(p[0], p[1]), _sub(p[2], p[1])
        if not _norm(u) or not _norm(v):
            return None
        a = math.degrees(math.acos(max(-1.0, min(1.0, _dot(u, v) / (_norm(u) * _norm(v))))))
        return {"kind": "angle", "atoms": idx, "labels": labels,
                "value": a, "unit": "\u00b0",
                "text": f"{labels[0]}\u2013{labels[1]}\u2013{labels[2]} = {a:.1f}\u00b0",
                "arc": _arc(p[1], u, v),
                # A three-atom angle has no sign and cannot be given one: it is
                # the angle between two rays, which is the same number whichever
                # way round they are taken, and there is no third direction to
                # call positive. Only the dihedral below has a sign.
                "sign_note": ("A bond angle runs 0-180 degrees and is unsigned: "
                              "the two lines meeting at "
                              f"{labels[1]} are rays, and swapping {labels[0]} "
                              f"and {labels[2]} gives the same angle. The signed "
                              "one is the dihedral.")}
    if kind == "dihedral":
        b1, b2, b3 = _sub(p[1], p[0]), _sub(p[2], p[1]), _sub(p[3], p[2])
        n1, n2 = _cross(b1, b2), _cross(b2, b3)
        if not _norm(n1) or not _norm(n2) or not _norm(b2):
            return None
        x = _dot(n1, n2)
        y = _dot(_cross(n1, n2), [c / _norm(b2) for c in b2])
        a = math.degrees(math.atan2(y, x))
        sense = "clockwise" if a >= 0 else "anticlockwise"
        return {"kind": "dihedral", "atoms": idx, "labels": labels,
                "value": a, "unit": "\u00b0",
                "text": (f"{labels[0]}\u2013{labels[1]}\u2013{labels[2]}"
                         f"\u2013{labels[3]} = {a:+.1f}\u00b0"),
                # The sign is the whole content of a dihedral - it is what
                # distinguishes one enantiomeric twist from the other - so the
                # convention it is measured under is stated rather than assumed.
                "sign_note": (
                    f"Positive is clockwise (IUPAC): looking along "
                    f"{labels[1]}\u2192{labels[2]}, this one turns {sense} from "
                    f"{labels[0]} to {labels[3]}, so it is "
                    f"{'positive' if a >= 0 else 'negative'}. Reversing the "
                    f"order of the four atoms leaves the sign unchanged; "
                    f"reflecting the molecule flips it.")}
    return None


@lru_cache(maxsize=16)
def _key_index(lib_key: str, fingerprint: str) -> dict[str, str]:
    """canonical SMILES -> the library's own molecule key (an InChIKey here).

    Cached on the library's fingerprint, which already covers the file and the
    RDKit version, so a reconnected or edited database is re-indexed.
    """
    from . import chem, features
    fs = features.get_set(lib_key)
    cfg, _ = source(fs)
    col = (cfg or {}).get("library_key_column")
    lig = fs.meta.get("ligand_column")
    df = fs.df
    if not col or col not in df.columns or lig not in df.columns:
        return {}
    out: dict[str, str] = {}
    for raw, key in zip(df[lig], df[col]):
        c = chem.canonical_smiles(str(raw))
        if c and c not in out:
            out[c] = str(key)
    return out


def molecule_key(fs, smiles: str) -> str | None:
    """The key the conformer tables use for this molecule, or None.

    The run's tables are keyed on canonical SMILES and the calculation tree on
    InChIKey; the descriptor library carries both, so it is the only thing that
    can join them. Never guessed - a wrong join would show someone else's
    geometry.
    """
    from . import chem
    c = chem.canonical_smiles(str(smiles))
    return _key_index(fs.key, str(fs.fingerprint())).get(c) if c else None


# --------------------------------------------------------------------------- #
# finding the tables, so the block does not have to be hand-written
# --------------------------------------------------------------------------- #
# Header shapes. A numbering table is one row per conformer with an energy and
# a geometry filename; a per-conformer table is the same rows carrying the
# un-suffixed descriptor values. Both are recognised from the header alone, so
# a folder of 130 tables costs 130 cheap reads rather than 130 full ones.
_PATH_COLUMNS = ("path", "conf_path", "conformer_path")
_GEOMETRY_COLUMNS = ("xyz_name", "geometry", "xyz")
_ENERGY_COLUMNS = ("SCF_energy", "scf_energy", "energy", "E")
_KEY_COLUMNS = ("inchi", "inchikey", "InChIKey", "inchi_key", "molecule", "name")
MAX_FILES_SCANNED = 500

# Folders whose tables are never the real thing. A scan of one real tree picked
# `tests/reference/library_per_conformer_condensed_json.csv` - a fixture, 78% of
# the library by chance - and would have decided which conformer gave a `_min`
# from it. Skipped by name rather than by coverage, because a fixture is often
# derived from the real data and so overlaps it well.
SKIP_PARTS = {"tests", "test", "reference", "fixtures", "examples", ".git",
              "__pycache__", "node_modules", "_removed"}

# How much of the library a table must cover before it is filled in by itself.
# Below this it is still listed as a candidate, for a person to choose.
MIN_AUTO_COVERAGE = 0.9

# And how many of the library's own descriptors a per-conformer table must
# carry. Coverage of the MOLECULES is not enough: the question a `_min` asks is
# "which conformer gave THIS column", so a table without the column cannot
# answer it however many molecules it names.
MIN_DESCRIPTOR_OVERLAP = 0.5


def _first(cols, names):
    lower = {str(c).strip().lower(): c for c in cols}
    for n in names:
        if n in cols:
            return n
        if str(n).lower() in lower:
            return lower[str(n).lower()]
    return None


def _classify(path: Path, energy_hint: str | None = None) -> dict | None:
    """What kind of table this is, from its header. None if neither kind.

    `energy_hint` is the energy column THIS library condensed on, which is not
    always an SCF energy: a library refined with a machine-learned potential
    names it something the fixed list below cannot know (`uma_energy_hartree`).
    Without the hint such a table is not classified at all, and the scan then
    falls back to another library's table or reports none found - the wrong
    cause either way.
    """
    try:
        cols = list(pd.read_csv(path, nrows=0, encoding="utf-8").columns)
    except Exception:                                # noqa: BLE001
        return None
    p = _first(cols, _PATH_COLUMNS)
    e = _first(cols, ((energy_hint,) if energy_hint else ()) + _ENERGY_COLUMNS)
    k = _first(cols, _KEY_COLUMNS)
    if not (p and e and k):
        return None
    g = _first(cols, _GEOMETRY_COLUMNS)
    # Everything that is not bookkeeping is a candidate descriptor column.
    book = {p, e, k, g} | {c for c in cols if str(c).lower() in
                           ("smiles", "smiles_noh", "ligand_type", "ligand_class",
                            "numbering_backend", "numbering_status",
                            "numbering_notes", "orca_job_status",
                            "n_conformer_folders")}
    n_desc = len([c for c in cols if c not in book])
    return {"file": path.name, "path": str(path), "n_columns": len(cols),
            "n_descriptor_columns": n_desc,
            "path_column": p, "energy_column": e, "key_column": k,
            "geometry_column": g,
            "kind": "per_conformer" if n_desc >= 50 else
                    ("numbering" if g else None)}


def _keys(path: str, column: str, chunk: int = 100_000) -> set[str]:
    """Every identifier in one column, read in chunks.

    It used to stop after 20,000 rows. A per-conformer table of a large ensemble
    is longer than that (34,094 conformers for one of these libraries), and the
    molecules are in folder order, so the tail of the alphabet simply never
    appeared: the scan reported 92 of 114 molecules covered and the panel would
    have told the chemist that 22 of them have no 3D structure, when every one
    of them does. One column is cheap to read whole.
    """
    out: set[str] = set()
    try:
        for part in pd.read_csv(path, usecols=[column], chunksize=chunk,
                                encoding="utf-8"):
            out |= {str(v) for v in part[column].dropna().unique()}
    except Exception:                                # noqa: BLE001
        return set()
    return out


def library_keys(fs) -> tuple[str | None, set[str]]:
    """(the library's own key column, its values). The join side we control."""
    try:
        df = fs.df
    except Exception:                                # noqa: BLE001
        return None, set()
    col = _first(df.columns, _KEY_COLUMNS)
    if col is None:
        return None, set()
    return str(col), {str(v) for v in df[col].dropna().unique()}


def discover(fs, root: str) -> dict:
    """Look in `root` for the tables that locate this library's geometries.

    Reports what it found and how much of THIS library each candidate covers,
    rather than picking the first plausible file: a calculation folder holds
    tables for several libraries (130 of them in one real tree), and a table
    that covers 2 of 49 molecules is the wrong one even though its header is
    right.
    """
    base = Path(str(root)).expanduser()
    out = {"root": str(base), "ok": False, "reason": None,
           "numbering": None, "per_conformer": None, "candidates": [],
           "per_conformer_note": None, "partial_note": None,
           "library_key_column": None, "n_library_molecules": 0,
           "n_files_scanned": 0, "truncated": False}
    if not base.is_dir():
        out["reason"] = f"{base} is not a folder this computer can see."
        return out

    lib_col, lib_keys = library_keys(fs)
    out["library_key_column"] = lib_col
    out["n_library_molecules"] = len(lib_keys)
    if not lib_keys:
        out["reason"] = (
            f"'{fs.key}' has no column of molecule identifiers (looked for "
            f"{', '.join(_KEY_COLUMNS[:3])}), so a conformer table cannot be "
            f"matched to it.")
        return out

    stems = _library_stems(fs)
    files = []
    for p in sorted(base.rglob("*.csv")):
        if SKIP_PARTS & {part.lower() for part in p.relative_to(base).parts}:
            continue
        files.append(p)
        if len(files) >= MAX_FILES_SCANNED:
            out["truncated"] = True
            break
    out["n_files_scanned"] = len(files)

    energy_hint = (fs.meta or {}).get("conformer_energy_column") or \
        ((fs.meta or {}).get("conformer_pruning") or {}).get("energy_column")
    for p in files:
        info = _classify(p, energy_hint)
        if not info or not info["kind"]:
            continue
        shared = _keys(info["path"], info["key_column"]) & lib_keys
        info["n_molecules_matched"] = len(shared)
        info["coverage"] = len(shared) / len(lib_keys)
        info["descriptor_overlap"] = None
        if info["kind"] == "per_conformer" and stems:
            try:
                cols = set(pd.read_csv(info["path"], nrows=0,
                                       encoding="utf-8").columns)
            except Exception:                        # noqa: BLE001
                cols = set()
            info["descriptor_overlap"] = len(cols & stems) / len(stems)
        out["candidates"].append(info)

    # The numbering table is accepted on any overlap at all and its coverage is
    # reported: a tree where only some molecules have been run is a real and
    # usable state, and rejecting it would say "none found" about a table that
    # is right there. The per-conformer table is held to both thresholds,
    # because it is what decides which conformer a `_min` came from.
    # A tree can hold several libraries of the SAME ligand set - seven conformer
    # searches over one set, plus the pooled one - and then every table covers
    # this library completely. Coverage cannot separate them, and the old
    # tie-break fell to `max`'s first maximum, i.e. alphabetical order: six of
    # seven real libraries were handed another ensemble's tables, which would
    # attribute a `_min` to a conformer that is not in this ensemble at all.
    # The library's own key is in its filenames, so prefer a table that names it.
    def _is_own(c):
        return fs.key.lower() in Path(c["path"]).name.lower()

    def _best(kind):
        hits = [c for c in out["candidates"] if c["kind"] == kind]
        return max(hits, key=lambda c: (_is_own(c), c["coverage"],
                                        c["n_columns"])) if hits else None

    best_num = _best("numbering")
    if best_num and best_num["n_molecules_matched"]:
        out["numbering"] = best_num
    per = _best("per_conformer")
    if (per and per["coverage"] >= MIN_AUTO_COVERAGE
            and (per["descriptor_overlap"] or 0) >= MIN_DESCRIPTOR_OVERLAP):
        out["per_conformer"] = per

    if out["per_conformer"] is None:
        near = [c for c in out["candidates"] if c["kind"] == "per_conformer"]
        out["per_conformer_note"] = (
            "No per-conformer descriptor table matched this database, so a "
            "_min or _max value cannot be traced to its conformer - the "
            "aggregation that wrote those columns did not record which one won."
            + (f" The closest was {near[0]['file']}, covering "
               f"{near[0]['n_molecules_matched']} of {len(lib_keys)} molecules "
               f"and {int(100 * (near[0]['descriptor_overlap'] or 0))}% of this "
               f"database's descriptors." if near else ""))
    out["candidates"].sort(key=lambda c: -c["coverage"])

    if out["numbering"] is None:
        out["reason"] = (
            f"The tables under {base} describe other molecules: none of "
            f"'{fs.key}'s {len(lib_keys)} identifiers appears in them."
            if best_num else
            f"No conformer numbering table was found under {base}. One is a CSV "
            f"with one row per conformer carrying a folder path, a geometry "
            f"filename and an energy - orca_descriptors writes it as "
            f"*_atom_numbering_results.csv.")
        return out
    if out["numbering"]["coverage"] < 1.0:
        out["partial_note"] = (
            f"{out['numbering']['n_molecules_matched']} of {len(lib_keys)} "
            f"molecules in this database have conformers in that table; the "
            f"rest will have no 3D structure to show.")
    out["ok"] = True
    return out


def _library_stems(fs) -> set[str]:
    """The library's descriptor names with their condensation suffix removed.

    These are exactly the column names a per-conformer table carries, so the
    overlap is the honest test of whether a table belongs to this database.
    """
    from . import names as _names
    out = set()
    try:
        cols = list(fs.descriptor_columns)
    except Exception:                                # noqa: BLE001
        return out
    for c in cols:
        ax = _names.axes(str(c))
        out.add(str(c).rsplit("_", 1)[0] if ax["condensation"] else str(c))
    return out


def config_from(discovered: dict, fs) -> dict:
    """The `conformers` block implied by a scan, ready to be saved."""
    num, per = discovered["numbering"], discovered.get("per_conformer")
    root = Path(discovered["root"])
    cfg = {
        "root": str(root),
        "numbering_table": str(Path(num["path"]).relative_to(root)),
        "key_column": num["key_column"],
        "library_key_column": discovered["library_key_column"],
        "path_column": num["path_column"],
        "geometry_column": num["geometry_column"],
        "energy_column": num["energy_column"],
        "atom_index_base": 1,
    }
    if per and per["n_molecules_matched"]:
        cfg["per_conformer_table"] = str(Path(per["path"]).relative_to(root))
    sites_block = ((fs.meta or {}).get("descriptor_sites") or {}).get("atoms")
    if sites_block:
        cfg["site_columns"] = list(sites_block)
    return cfg


def save(fs, cfg: dict | None) -> dict:
    """Write (or clear) the block in the project-side overlay.

    The overlay rather than the library's metadata.json, for the same reason the
    site map lives there: a connected database is usually a folder this project
    has no business writing into.
    """
    import json
    path = sites.overlay_path(fs)
    block = {}
    if path.exists():
        block = json.loads(path.read_text(encoding="utf-8"))
    if cfg:
        block[BLOCK] = cfg
    else:
        block.pop(BLOCK, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(block, indent=2) + "\n", encoding="utf-8")
    _read.cache_clear()
    return available(features_reload(fs))


def features_reload(fs):
    from . import features
    return features.get_set(fs.key)


def _arc(vertex, u, v, n: int = 24, fraction: float = 0.45) -> list[list[float]]:
    """Points along the arc between two rays, for drawing the angle itself.

    Drawn at a fraction of the shorter ray so it sits inside the angle rather
    than crossing the bonds. Computed here and not in the browser because it is
    the same arithmetic as the angle it annotates, and two copies of it could
    disagree.
    """
    lu, lv = _norm(u), _norm(v)
    if not lu or not lv:
        return []
    r = fraction * min(lu, lv)
    a = [x / lu for x in u]
    b = [x / lv for x in v]
    cos = max(-1.0, min(1.0, _dot(a, b)))
    theta = math.acos(cos)
    # Gram-Schmidt: the component of b perpendicular to a, which with a spans
    # the plane the angle lies in.
    perp = [b[i] - cos * a[i] for i in range(3)]
    lp = _norm(perp)
    if not lp:
        return []
    perp = [x / lp for x in perp]
    out = []
    for k in range(n + 1):
        t = theta * k / n
        out.append([vertex[i] + r * (math.cos(t) * a[i] + math.sin(t) * perp[i])
                    for i in range(3)])
    return out


def _sterimol_vectors(xyz: str, idx: list[int], labels: list[str]) -> dict | None:
    """L, B1 and B5 as drawable vectors - ours, not the table's.

    `sterimol.py` says why these are recomputed rather than read: the columns
    carry three numbers and no directions, and the direction is the thing a
    picture adds. The lengths come back with them so the drawing can be checked
    against the column, NOT so it can be passed off as it - the radii and the
    substituent rule differ between the two implementations that wrote these
    libraries, and the B1 direction differs more than that.
    """
    from . import sterimol as _sterimol
    lines = str(xyz).splitlines()
    try:
        n = int(lines[0].split()[0])
    except (IndexError, ValueError):
        return None
    els, co = [], []
    for line in lines[2:2 + n]:
        f = line.split()
        if len(f) < 4:
            return None
        els.append(f[0])
        co.append([float(f[1]), float(f[2]), float(f[3])])
    try:
        v = _sterimol.vectors(els, co, idx[0], idx[1])
    except Exception as exc:                                    # noqa: BLE001
        return {"error": f"The Sterimol vectors could not be computed: {exc}"}
    if not v:
        return None

    def ray(block, start):
        return {"value": block["value"],
                "from": list(start),
                "to": [start[i] + block["value"] * block["direction"][i]
                       for i in range(3)]}

    return {
        "L": ray(v["L"], v["origin"]),
        "B1": ray(v["B1"], v["B1"]["from"]),
        "B5": ray(v["B5"], v["B5"]["from"]),
        "b1_b5_angle": v["B1_B5_angle"],
        "n_substituent_atoms": v["n_substituent_atoms"],
        "labels": labels,
        "convention": v["convention"],
        "caveat": (
            "These three arrows are recomputed from the geometry on screen so "
            "that the directions can be seen; the lengths beside them are this "
            "construction's, not the column's. The libraries connected here "
            "were written by two different Sterimol implementations - morfeus "
            "for Sterimol_*_L/Bmin/Bmax, DescriPyTor for L_/B1_/B5_ - which use "
            "different radii, so expect agreement to a tenth of an angstrom or "
            "so on L and B5, and a constant offset on L. The B1 DIRECTION "
            "differs by more: this one is the true narrowest direction over the "
            "whole plane, while the B1-B5_angle_* column restricts B1 to the "
            "axes of a scanned frame. On a real conformer the two angles were "
            "104 and 24 degrees, so read the arrows as the construction and the "
            "column as the number."),
    }
