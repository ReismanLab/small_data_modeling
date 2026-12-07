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
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from . import fukui as _fukui
from . import names, sites, vbur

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


# The key of the octant/quadrant frames block, read the same way as the
# conformer block: the installation's overlay first, then the library's own
# metadata. A connected library usually lives in a folder this project must
# not write into, so an overlay is the only place a correction can go.
FRAMES = "vbur_frames"


def frames(fs) -> dict:
    """The buried-volume frames this library declares, keyed by column label.

    `{}` when it declares none - which is the usual case and not a fault. A
    frame is three choices made by the calculation; a library that does not
    record them simply cannot have its octants drawn, and the panel says so
    rather than picking axes that look plausible.
    """
    import json
    for block in (_overlay(fs), fs.meta or {}):
        got = (block or {}).get(FRAMES)
        if got:
            return dict(got)
    return {}


def _overlay(fs) -> dict:
    import json
    path = sites.overlay_path(fs)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:                                # noqa: BLE001
        return {}


def missing_source_note(library: str, from_pipeline: bool = False) -> str:
    """Deliberately a warning, not a refusal. Everything else about the
    descriptor works; the only thing missing is the 3D view.

    The two cases read differently on purpose. A database connected from a
    calculation pipeline HAS geometries somewhere and simply has not been
    pointed at them, so "connect them" is the fix. A published descriptor
    table - the BUNNY spreadsheets, the MolSSI downloads - is descriptors and
    nothing else: there is no folder of geometries to point at, and telling a
    chemist to connect one sends them looking for a thing that does not exist.
    """
    head = (f"{library} provides no access to geometries. The descriptors "
            f"are a table of numbers; the structures they were computed on are "
            f"not part of it, so there is no 3D view behind a value. "
            f"Everything else on this descriptor still works.")
    if from_pipeline:
        return (head + " This database came from a calculation pipeline, so "
                "the geometries do exist: point at the calculation folder on "
                "the Descriptors step, under the database's own card.")
    return (head + " A published descriptor library usually ships this way. If "
            "you have the calculations it was made from, point at that folder "
            "on the Descriptors step, under the database's own card.")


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
        src = fs.source if isinstance(fs.source, dict) else {}
        return {"ok": False, "has_geometries": False,
                "reason": missing_source_note(fs.key,
                                              bool(src.get("pipeline")))}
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


def _ensemble_of(path: str) -> str:
    """The ensemble a conformer path belongs to: the folder above the molecule.

    Paths are `<root>/<ensemble>/<molecule>/<conformer>`, so the ensemble is the
    third segment from the end.
    """
    parts = str(path).rstrip("/").split("/")
    return parts[-3] if len(parts) >= 3 else ""


def _pools_several_ensembles(num, path_column: str) -> bool:
    """Whether this library's conformers come from more than one ensemble.

    A pooled library holds the same molecule's conformers from several searches,
    and each search numbers its own conformers from 1 - so `conf_8` names a
    different structure in each. The geometry shown is still the right one, it
    is resolved from the whole path; the LABEL beside it is what would read as
    agreement with another database's `conf_8`. Measured on the real pooled set:
    seven ensembles, 50,029 conformers, every molecule in several of them.
    """
    try:
        return num[path_column].map(_ensemble_of).nunique() > 1
    except Exception:                                    # noqa: BLE001
        return False


def _conformer_label(path: str, qualify: bool) -> str:
    """What to call this conformer. Qualified by its ensemble in a pooled library."""
    name = str(path).rstrip("/").split("/")[-1]
    return f"{_ensemble_of(path)}/{name}" if qualify else name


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
               conformer=_conformer_label(
                   str(row[cfg["path_column"]]),
                   _pools_several_ensembles(num, cfg["path_column"])))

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
    out["fukui"] = _fukui.read(geo.parent, _fukui.partition_for(column))
    # Only whether a wavefunction is there - the orbitals themselves are a few
    # megabytes of cube each and come from their own route when asked for.
    from . import orbitals as _orbitals
    src = _orbitals.source_in(geo.parent)
    is_nbo = _orbitals.is_nbo_column(column)
    if is_nbo:
        out["nbo"] = _nbo_of(fs, cfg, column, geo.parent, wanted_marks(measure, site, row, cfg))
    out["orbitals"] = {"available": bool(src["kind"]),
                       "kind": src["kind"],
                       "note": None if src["kind"] else _orbitals.missing_note(geo.parent),
                       "nbo_column": is_nbo,
                       "nbo_available": bool(src["nbo"]),
                       "nbo_note": (_orbitals.nbo_missing_note(geo.parent)
                                    if is_nbo and not src["nbo"] else None)}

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
    frame, frame_note = _frame_for(fs, measure, row, cfg)
    out["vbur_frame_note"] = frame_note
    out["geometry"] = _construction(out["xyz"], measure, marks, frame)
    if column.lower().startswith("dipole"):
        from . import vibrations
        out["dipole"] = vibrations.dipole(geo.parent, out["xyz"])
    if (measure or {}).get("kind") == "vibration":
        out["vibration"] = _vibration_of(cfg, key_value, row, column, geo.parent)
    return out


def wanted_marks(measure, site, row, cfg) -> list[dict]:
    """The measured atoms of this conformer, 0-based, from the numbering row."""
    out = []
    for label in list((measure or {}).get("sites") or ([site] if site else [])):
        try:
            out.append({"label": label,
                        "index": int(row[label]) - int(cfg["atom_index_base"])})
        except (KeyError, TypeError, ValueError):
            pass
    return out


def nbo_types_in_library(fs, cfg: dict, column: str) -> dict | None:
    """What kind of NBO an `nbo_*` column holds across the whole library, from
    the per-conformer table's `<column>_type` twin: how many conformers carry
    each NBO type, how many have no value, and in how many molecules the type
    changes from one conformer to another. A rank-named column is a position
    in the NBO list, not a chemical orbital, so this is what says whether it
    is the same orbital everywhere."""
    per = _table(cfg, "per_conformer_table")
    tcol = re.sub(r"_(energy|occupancy|bond_index|type)$", "_type", column)
    if per is None or tcol not in per.columns:
        return None
    t = per[tcol].astype("string").str.strip().replace("", pd.NA)
    have = t.notna()
    by_mol = t[have].groupby(per.loc[have, cfg["key_column"]].astype(str)).nunique()
    from .orbitals import NBO_TYPES
    types = {str(k): int(v) for k, v in t[have].value_counts().items()}
    n, n_mol = int(len(t)), int(per[cfg["key_column"]].nunique())
    mixed = int((by_mol > 1).sum())
    parts = [f"{k} ({NBO_TYPES.get(k, 'orbital')}) in {v}" for k, v in types.items()]
    sentence = (f"Across the library, this column is " + "; ".join(parts)
                + f" of {n} conformers")
    if int((~have).sum()):
        sentence += (f", and has no value in {int((~have).sum())} (in "
                     f"{n_mol - len(by_mol)} of {n_mol} molecules no conformer "
                     f"has it)")
    sentence += "."
    if len(types) > 1:
        sentence += (" The column holds different kinds of orbital"
                     + (f", changing between conformers of the same molecule "
                        f"in {mixed} molecules." if mixed else
                        " in different molecules."))
    return {"column": tcol, "types": types,
            "n_conformers": n, "n_without": int((~have).sum()),
            "n_molecules": n_mol, "n_molecules_with": int(len(by_mol)),
            "n_molecules_mixed": mixed, "sentence": sentence}


def _nbo_of(fs, cfg: dict, column: str, folder: Path, marks: list[dict]) -> dict:
    from . import orbitals as _orbitals
    ident = _orbitals.nbo_identity(folder, column, marks)
    out = {"label": ident.get("label"), "reason": ident.get("reason"),
           "kind": ident.get("kind")}
    if "row" in ident:
        r = ident["row"]
        out.update(nbo_num=r.get("nbo_num"), type=r.get("nbo_type"),
                   occupancy=r.get("occupancy"), energy_hartree=r.get("energy"),
                   rank_from=ident.get("rank_from"))
    out["library"] = nbo_types_in_library(fs, cfg, column)
    return out


def _vibration_of(cfg: dict, key_value: str, row, column: str, folder: Path) -> dict:
    """The normal mode behind a `vib_*` value on THIS conformer.

    The frequency that names the mode is this conformer's own, read from the
    per-conformer table, not the condensed value on the card: a `_boltz`
    frequency is an average over conformers that no single mode has.
    """
    from . import vibrations
    fcol = vibrations.frequency_column(column)
    per = _table(cfg, "per_conformer_table")
    if per is None or fcol not in per.columns:
        return {"ok": False, "reason": (
            f"The per-conformer table is not connected or has no '{fcol}', so "
            f"which mode this conformer's value came from cannot be found.")}
    hit = per[(per[cfg["key_column"]].astype(str) == str(key_value))
              & (per[cfg["path_column"]].astype(str).str.rstrip("/")
                 == str(row[cfg["path_column"]]).rstrip("/"))]
    freq = pd.to_numeric(hit[fcol], errors="coerce").iloc[0] if len(hit) else None
    out = vibrations.mode_for(folder, None if freq is None else float(freq))
    out["frequency_column"] = fcol
    return out


def _frame_for(fs, measure: dict | None, row, cfg: dict
               ) -> tuple[dict | None, str | None]:
    """The buried-volume frame for this descriptor, with its atoms resolved.

    Only for the buried-volume kinds: every other descriptor is drawn on atoms
    alone and a frame would be scaffolding around nothing.

    A sector column names its frame (`%Vbur_**Ni**_octant_...`); a plain
    `%Vbur_atom_Ni_radius_3.5` names none, so a frame centred on the same atom
    is used for its axes - the axes are a property of the molecule and not of
    the radius. Its radius and exclusions are NOT taken from the frame: those
    two columns were computed by different calls, and on a real conformer the
    difference is 36.8% against 33.1% because the frame excludes the hydrides.
    """
    kind = (measure or {}).get("kind")
    if kind not in ("sphere",) and kind not in names.SECTOR_KINDS:
        return None, None
    declared = frames(fs)
    site = ((measure or {}).get("sites") or [None])[0]
    if not declared:
        return None, (
            f"'{fs.key}' does not record the axes its buried-volume sectors "
            f"are signs in, so the sphere is drawn and its hemispheres, "
            f"quadrants and octants are not. They are three settings of the "
            f"calculation - the centre, the z direction and the atom fixing "
            f"the xz plane - and nothing in a structure or a column name says "
            f"what they were. Add a `vbur_frames` block to "
            f"data/features/{fs.key}/sites.json, or re-connect the library "
            f"from its pipeline spec, which declares them.")
    want = (measure or {}).get("frame")
    cfgf = declared.get(want) if want else None
    if cfgf is None:
        hits = [v for v in declared.values() if v.get("centre") == site]
        cfgf = hits[0] if len(hits) == 1 else None
    if cfgf is None:
        return None, (
            f"'{fs.key}' declares the buried-volume frames "
            f"{sorted(declared)} and none of them is "
            + (f"'{want}'" if want else f"centred on {site}")
            + ", so the sectors are not drawn. Taking another frame would "
              "label the picture with someone else's axes.")
    atoms = ([cfgf.get("centre")] + list(cfgf.get("z_axis_atoms") or [])
             + list(cfgf.get("xz_plane_atoms") or [])
             + list(cfgf.get("exclude") or []))
    missing = [a for a in atoms if a not in getattr(row, "index", [])
               or pd.isna(row.get(a))]
    if missing:
        return None, (
            "This library's numbering table does not say which atom is "
            + ", ".join(sorted(set(str(m) for m in missing)))
            + ", so the frame its octant labels are signs in cannot be placed "
              "on this conformer.")
    base = int(cfg["atom_index_base"])
    at = lambda label: int(row[label]) - base
    return {
        "label": want or cfgf.get("centre"),
        "centre": at(cfgf["centre"]),
        "z_axis_atoms": [at(a) for a in cfgf["z_axis_atoms"]],
        "xz_plane_atoms": [at(a) for a in cfgf["xz_plane_atoms"]],
        "exclude": [at(a) for a in (cfgf.get("exclude") or [])],
        "radius": float(cfgf.get("radius") or 0) or None,
        "include_hs": bool(cfgf.get("include_hs", True)),
        "source": cfgf.get("source"),
        "atom_labels": {"centre": cfgf["centre"],
                        "z_axis_atoms": list(cfgf["z_axis_atoms"]),
                        "xz_plane_atoms": list(cfgf["xz_plane_atoms"]),
                        "exclude": list(cfgf.get("exclude") or [])},
    }, None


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


def _construction(xyz, measure, marks, frame=None) -> dict | None:
    """What to draw, and the value the geometry itself gives.

    The value is recomputed from the coordinates rather than taken from the
    descriptor table, and that is the point of showing it: it is the geometry
    on screen, so if it disagrees with the condensed value the reader is looking
    at the wrong conformer. The two agree only for `_lowE`, `_min` and `_max`;
    a Boltzmann average is not any one structure's number and says so already.
    """
    kind = (measure or {}).get("kind")
    if not kind or kind == "atoms" or not xyz:
        return None
    # A surface is the one construction that stands without a marked atom: the
    # total area and the volume are properties of the whole molecule.
    if not marks and kind != "surface":
        return None
    # Before the arity gate: a total area or a volume names no site, so a
    # surface with no marked atom is the normal case rather than a short one.
    if kind == "surface":
        return _surface(xyz, marks, measure)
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

    if kind == "pyramid":
        return _pyramid(xyz, idx[0], labels[0], (measure or {}).get("name", ""))
    if kind == "sphere" or kind in names.SECTOR_KINDS:
        return _buried(xyz, measure, idx, labels, frame)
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


def site_labels(fs) -> tuple[str, ...]:
    """The atom labels this library uses in its descriptor names.

    From the pipeline spec's `atoms:` block when the library was connected
    from one - that is where the labels are defined, and reading the spec
    itself means an edited spec is followed rather than the copy taken at
    connect time. Otherwise from its numbering table's site columns and its
    `descriptor_sites.atoms`. Either way `names.measurement` recognises `C3`
    or `Cl` in a library that labels those atoms, rather than only the BUNNY
    and pyox vocabulary.
    """
    from . import orca_pipeline
    declared = orca_pipeline.spec_atoms(getattr(fs, "source", None))
    if declared:
        return tuple(sorted(set(declared)))
    cfg, _ = source(fs)
    labels = list((cfg or {}).get("site_columns") or [])
    labels += list(((fs.meta or {}).get("descriptor_sites") or {}).get("atoms") or [])
    return tuple(sorted({str(x) for x in labels if str(x).strip()}))


def molecule_match(fs, smiles: str) -> tuple[str | None, str | None]:
    """(the key the conformer tables use for this molecule, how it was found).

    The run's tables are keyed on canonical SMILES and the calculation tree on
    InChIKey; the descriptor library carries both, so it is the only thing that
    can join them. Never guessed - a wrong join would show someone else's
    geometry.

    The row is found by `FeatureSet.resolve_recorded`, the lookup the
    descriptors themselves were served by, so the geometry shown is always the
    one behind the numbers. This used to be an exact canonical-SMILES index
    alone, and the two disagreed: the BnCl library records each molecule with
    a stereocentre perceived from one 3D conformer while the experimental sheet
    writes it without one, so the descriptors arrived through the InChIKey
    fallback and the 3D view reported "no row for this structure" for every
    molecule of a run built on them.

    `how` is None for an exact match, else "inchikey", "smiles_noH" or
    "mirror" - the last meaning the library holds the other enantiomer, whose
    geometry is the mirror image of the molecule in the sheet.
    """
    from . import chem
    c = chem.canonical_smiles(str(smiles))
    if not c:
        return None, None
    cfg, _ = source(fs)
    col = (cfg or {}).get("library_key_column")
    if not col or col not in fs.df.columns:
        return None, None
    idx, via_mirror, via_alt = fs.resolve_recorded([c])
    if idx[0] < 0:
        return None, None
    how = "mirror" if c in via_mirror else (via_alt.get(c) or {}).get("by")
    return str(fs.df[col].iloc[idx[0]]), how


def molecule_key(fs, smiles: str) -> str | None:
    """The key the conformer tables use for this molecule, or None.

    See `molecule_match`, which also says how the molecule was found.
    """
    return molecule_match(fs, smiles)[0]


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
        out.add(_names.strip_condensation(str(c)))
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
        v = _sterimol.vectors(els, co, idx[0], idx[1])  # noqa: F841 - els below
    except Exception as exc:                                    # noqa: BLE001
        return {"error": f"The Sterimol vectors could not be computed: {exc}"}
    if not v:
        return None

    def ray(block, start):
        out = {"value": block["value"],
               "from": list(start),
               "to": [start[i] + block["value"] * block["direction"][i]
                      for i in range(3)],
               "atom": block.get("atom"),
               "atom_label": (els[block["atom"]] if block.get("atom") is not None
                              else None)}
        # The perpendicular from the axis to the atom that sets the value. An
        # arrow alone gives the magnitude; this says which atom owns it, which
        # is the question a chemist asks next.
        if block.get("foot") and block.get("atom_position"):
            out["drop"] = {"from": list(block["foot"]),
                           "to": list(block["atom_position"])}
        return out

    return {
        "L": ray(v["L"], v["origin"]),
        "B1": ray(v["B1"], v["B1"]["from"]),
        "B5": ray(v["B5"], v["B5"]["from"]),
        "b1_b5_angle": v["B1_B5_angle"],
        # The angle between the two cross arrows, as a wedge rather than a
        # number: which of the two angles between them is meant, and which way
        # round it runs, cannot be read off a figure in a caption.
        "angle_wedge": _wedge(v["anchor"], v["b1_direction"], v["b5_direction"],
                              radius=0.85 * min(v["B1"]["value"],
                                                v["B5"]["value"])),
        "angle_sense": v["angle_sense"],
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


# --------------------------------------------------------------------------- #
# pyramidalisation and the solvent-accessible surface
# --------------------------------------------------------------------------- #
# The pipeline bonds by covalent radii at this scale and hands the three
# neighbours it finds to morfeus rather than letting morfeus redo the search at
# its tighter 1.2 (`orca_descriptors.py:compute_connectivity`, and the comment
# above its Pyramidalization call). Matching the scale is what makes the drawn
# neighbours the ones the number was computed from.
BOND_SCALE = 1.25


def _atoms(xyz: str) -> tuple[list[str], list[list[float]]]:
    """(elements, coordinates) of an xyz block; ([], []) if it cannot be read."""
    lines = str(xyz).splitlines()
    try:
        n = int(lines[0].split()[0])
    except (IndexError, ValueError):
        return [], []
    els, co = [], []
    for line in lines[2:2 + n]:
        f = line.split()
        if len(f) < 4:
            return [], []
        els.append(f[0])
        co.append([float(f[1]), float(f[2]), float(f[3])])
    return els, co


def _neighbours(els, co, centre: int) -> list[int]:
    from rdkit import Chem
    pt = Chem.GetPeriodicTable()

    def rcov(el):
        try:
            return float(pt.GetRcovalent(pt.GetAtomicNumber(el.capitalize())))
        except Exception:                                       # noqa: BLE001
            return 0.77
    out = []
    for j in range(len(co)):
        if j == centre:
            continue
        d = _norm(_sub(co[centre], co[j]))
        if 0.1 < d <= BOND_SCALE * (rcov(els[centre]) + rcov(els[j])):
            out.append(j)
    return out


# How the sector names in a column map onto what is drawn. One table, so a
# column name and a highlighted wedge cannot come to mean different things.
SECTOR_SETS = {"hemisphere": vbur.HEMISPHERE_SIGNS,
               "quadrant": vbur.QUADRANT_SIGNS,
               "octant": vbur.OCTANT_SIGNS}


def _elements(xyz: str) -> list[str]:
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
        out.append(f[0])
    return out


def _occupancy_note(frame) -> str:
    """What the drawn spheres are. The exclusions are named because an atom
    left out of the volume is drawn nowhere, and a reader looking at a hydride
    that is not there would read it as a drawing fault rather than as the
    calculation's own setting."""
    head = (f"van der Waals spheres at Bondi radii scaled by "
            f"{vbur.RADII_SCALE}, which is what the calculation used. The "
            f"centre atom is always left out of the volume")
    excl = ((frame or {}).get("atom_labels") or {}).get("exclude") or []
    if not excl:
        return head + "."
    return head + f", and this frame also excludes {', '.join(str(x) for x in excl)}."


def _buried(xyz, measure, idx, labels, frame) -> dict | None:
    """A buried-volume sphere, what fills it, and - with a frame - its sectors.

    The percentage is recomputed from the coordinates on screen, as every other
    construction here is, and that is what makes the picture checkable: on a
    `_lowE`, `_min` or `_max` it must agree with the column beside it. Verified
    against both morfeus and the library's own columns to under 0.1 percentage
    points on real conformers.

    The sphere is drawn whether or not a frame is known; only the sectors need
    one. So a library that records no frame loses the octant wedges and keeps
    everything else, which is the right way round.
    """
    kind = (measure or {}).get("kind")
    sector = kind in names.SECTOR_KINDS
    radius = (measure or {}).get("radius")
    exclude, include_hs = (), True
    if sector:
        # A sector column carries no radius of its own: the sphere is the one
        # the frame was computed on, hydrides excluded and all.
        if not frame or not frame.get("radius"):
            return None
        radius, exclude = frame["radius"], frame.get("exclude") or ()
        include_hs = frame.get("include_hs", True)
    if not radius:
        return None
    el = _elements(xyz)
    pts = _coords(xyz)
    if not el or len(el) != len(pts):
        return None
    centre = idx[0]
    axes = None
    if frame:
        axes = vbur.frame(pts, frame["centre"], frame["z_axis_atoms"],
                          frame["xz_plane_atoms"])
    buried = vbur.percent_buried(el, pts, centre, radius, exclude=exclude,
                                 include_hs=include_hs, axes=axes)
    signs = vbur.normalise_signs((measure or {}).get("signs") or "") or None
    value = buried["percent"]
    if sector and signs:
        table = {"hemisphere": buried["hemispheres"],
                 "quadrant": buried["quadrants"],
                 "octant": buried["octants"]}[kind]
        value = (table or {}).get(signs)
    occupied = vbur.occupancy(el, pts, centre, radius, exclude, include_hs)
    out = {
        "kind": kind, "atoms": idx, "labels": labels, "radius": float(radius),
        "value": value, "unit": "%",
        "signs": signs,
        "sector_signs": SECTOR_SETS.get(kind),
        "sphere_radius": float(radius),
        "buried": buried,
        "occupancy": {
            "atoms": [{"index": a["index"], "element": a["element"],
                       "radius": a["radius"]} for a in occupied],
            "excluded": [int(i) for i in exclude],
            "include_hs": bool(include_hs),
            "centre": centre,
            "note": _occupancy_note(frame),
        },
    }
    if frame and axes:
        out["frame"] = dict(axes)
        out["frame"].update({
            "label": frame.get("label"),
            "centre": frame["centre"],
            "z_axis_atoms": list(frame["z_axis_atoms"]),
            "xz_plane_atoms": list(frame["xz_plane_atoms"]),
            "atom_labels": frame.get("atom_labels"),
            "source": frame.get("source"),
            "note": (
                "The z axis points AWAY from the atoms that define it: the "
                "calculation puts their mean on -z (morfeus' own convention), "
                "and the signs in the column name are signs in this frame. "
                "+y is cross(xz-plane atom, z-axis atom), +x completes it."),
        })
    name = labels[0] if labels else "the centre"
    if sector:
        out["text"] = (f"the {signs} {kind} of a {radius} \u00c5 sphere on "
                       f"{name}: {value:.1f}% buried"
                       if value is not None else
                       f"the {signs} {kind} of a {radius} \u00c5 sphere on {name}")
        out["label"] = f"{kind} {signs} {value:.1f}%" if value is not None else kind
    else:
        out["text"] = (f"a sphere of radius {radius} \u00c5 on {name}, "
                       f"{value:.1f}% of it buried"
                       if value is not None else
                       f"a sphere of radius {radius} \u00c5 on {name}")
        out["label"] = f"%Vbur {value:.1f}%" if value is not None else name
    return out


def _pyramid(xyz: str, centre: int, label: str, name: str) -> dict | None:
    """The atom, its three neighbours, their plane, and the perpendicular.

    Both pyramidalisation columns are reproduced exactly here, which is why
    they can be printed beside the drawing - read out of morfeus' own source
    (`morfeus/pyramidalization.py`) rather than guessed:

        Pyr_X        P = sin(theta) * cos(alpha), which for unit bond vectors
                     is the magnitude of their scalar triple product
        Pyr_angle_X  P_angle = sqrt(360 - sum of the three bond angles),
                     Gavrish's measure, so it is NOT an angle in degrees
                     despite the name

    Checked against the library's own columns on a real conformer: C1 0.006075
    and 0.040744, N1 0.043896 and 0.294644, each to six decimals.
    """
    els, co = _atoms(xyz)
    if not co or centre >= len(co):
        return None
    ns = _neighbours(els, co, centre)
    if len(ns) != 3:
        # Not a failure of ours: the pipeline skips pyramidalisation for an atom
        # without exactly three neighbours too, so the column is usually blank.
        return {"kind": "pyramid", "atoms": [centre], "labels": [label],
                "value": None, "unit": "",
                "text": f"{label} has {len(ns)} neighbours here, not 3",
                "note": ("Pyramidalisation is defined for an atom with exactly "
                         "three neighbours, so there is nothing to draw. The "
                         "descriptor pipeline skips such an atom as well, which "
                         "is why its column is usually empty.")}
    p = [co[j] for j in ns]
    u = [_unit_v(_sub(q, co[centre])) for q in p]
    if any(v is None for v in u):
        return None
    triple = abs(_dot(u[0], _cross(u[1], u[2])))
    angles = []
    for a, b in ((0, 1), (1, 2), (0, 2)):
        angles.append(math.degrees(math.acos(
            max(-1.0, min(1.0, _dot(u[a], u[b]))))))
    gavrish = math.sqrt(max(0.0, 360.0 - sum(angles)))

    # The plane is the neighbours' own, and the perpendicular from the atom to
    # it is what "out of plane" means. Drawn rather than described because the
    # two pyramidalisation numbers are both small and unitless.
    nrm = _unit_v(_cross(_sub(p[1], p[0]), _sub(p[2], p[0])))
    if nrm is None:
        return None
    height = _dot(_sub(co[centre], p[0]), nrm)
    foot = [co[centre][i] - height * nrm[i] for i in range(3)]
    angle_kind = "angle" in str(name).lower()
    value = gavrish if angle_kind else triple
    return {
        "kind": "pyramid", "atoms": [centre] + ns,
        "labels": [label] + [els[j] for j in ns],
        "plane": [list(q) for q in p], "foot": list(foot),
        "apex": list(co[centre]),
        "value": value, "unit": "",
        "out_of_plane": abs(height),
        "text": (f"{label} sits {abs(height):.3f} \u00c5 out of its "
                 f"neighbours' plane"),
        "note": (
            ("P_angle = sqrt(360 - the three bond angles) = "
             f"{gavrish:.4f} (Gavrish): despite the name it is not an angle in "
             "degrees, and it is 0 for a flat centre."
             if angle_kind else
             "P = the scalar triple product of the three unit bond vectors = "
             f"{triple:.4f} (Radhakrishnan), 0 for a flat centre.")
            + " Both are recomputed from the geometry on screen; the bonds are"
              " the ones the pipeline itself found, by covalent radii at"
              f" {BOND_SCALE}."),
    }


def _surface(xyz: str, marks: list[dict], measure: dict | None) -> dict:
    """The solvent-accessible surface, as a picture of the quantity only.

    Deliberately carries NO recomputed number. A Shrake-Rupley area over this
    geometry came out 494.3 against the library's 479.9 for the whole molecule
    and 25.0 against 27.8 on the metal - 3% and 12% - because the radii and the
    probe are a convention and morfeus' are not RDKit's. A drawn surface beside
    a number that disagrees by a tenth would read as a contradiction, so the
    surface is labelled as the viewer's own and the number stays the column's.
    """
    name = str((measure or {}).get("name", ""))
    volume = "volume" in name.lower()
    atom = marks[0] if marks else None
    return {
        "kind": "surface",
        "atoms": [atom["index"]] if atom else [],
        "labels": [atom["label"]] if atom else [],
        "probe_radius": 1.4,
        "value": None, "unit": "",
        "text": (f"the solvent-accessible surface at {atom['label']}"
                 if atom else
                 ("the volume enclosed by the solvent-accessible surface"
                  if volume else "the solvent-accessible surface")),
        "note": (
            ("This atom's own patch of the surface is opaque and the rest of "
             "the molecule's is translucent, so what is drawn is the part of "
             "it a solvent can reach. "
             if atom else
             ("The surface is drawn; the descriptor is the volume it encloses. "
              if volume else "The whole surface is drawn. "))
            + "It is the viewer's surface, rolled with a 1.4 \u00c5 probe over "
              "its own van der Waals radii, so read it as a picture of the "
              "quantity and not as the column: recomputing the area here came "
              "out 3% high for the molecule and 12% high on the metal, because "
              "the radii are a convention and these are not the ones the "
              "library used."),
    }


def _unit_v(v):
    n = _norm(v)
    return [x / n for x in v] if n else None


def _wedge(centre, a, b, radius: float, n: int = 20) -> dict:
    """A filled sector between two directions, as a triangle fan.

    Returned as points rather than as two angles because the browser would then
    have to rebuild the plane the two vectors span, and a second copy of that
    arithmetic is a second thing that can disagree with the number in the note.
    """
    cos = max(-1.0, min(1.0, _dot(a, b)))
    theta = math.acos(cos)
    perp = [b[i] - cos * a[i] for i in range(3)]
    lp = _norm(perp)
    if not lp or radius <= 0:
        return {}
    perp = [x / lp for x in perp]
    rim = []
    for k in range(n + 1):
        t = theta * k / n
        rim.append([centre[i] + radius * (math.cos(t) * a[i]
                                          + math.sin(t) * perp[i])
                    for i in range(3)])
    return {"centre": list(centre), "rim": rim,
            "degrees": math.degrees(theta)}
