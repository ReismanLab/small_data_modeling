"""Read a whole ORCA-descriptors repository, not one file at a time.

`orca_descriptors` (the user's own pipeline) produces, per library: an
aggregated descriptor table, a numbering table naming every conformer and its
site atoms, and a tree of optimised geometries. Connecting those by hand means
three paths and a hand-written metadata block, repeated per library.

Its `specs/*.yaml` already describe all of it - the library name, where its
conformer tree is, which atoms are labelled, how the ensemble was condensed and
what the output files are called - so one path to the repository is enough to
list every library in it and connect one complete: descriptors, provenance,
site labels and geometries together.

**Nothing is copied and nothing is written into the repository.** The library
is read where it sits; the generated metadata goes in this project's own folder
(`data/features/<key>/metadata.json`), which `FeatureSet` reads as an overlay
when the source folder has none of its own. A metadata.json the pipeline writes
itself always wins over the generated one.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from .paths import DATA_DIR, FEATURES_DIR

PIPELINES_FILE = DATA_DIR / "pipelines.json"
SPEC_DIR = "specs"

# Columns of an aggregated table that are bookkeeping, not descriptors. Listed
# so they are never offered as modelling inputs; `n_conformers` especially,
# which is numeric and would otherwise look like a property of the ligand.
BOOKKEEPING = [
    "inchi_folder", "inchikey_folder", "inchi", "inchikey", "smiles_noH",
    "ligand_class", "ligand_type", "n_conformers", "n_conformers_completed",
    "n_conformer_folders", "all_conformers_completed", "numbering_status",
    "numbering_notes", "numbering_backend",
]

CONDENSATION_MEANING = {
    "min": "The smallest value this descriptor takes over the conformer ensemble.",
    "max": "The largest value over the ensemble.",
    "lowE": "The value in the single lowest-energy conformer on {energy}.",
    "boltz": "Boltzmann-weighted average over the ensemble, weighted by {energy}.",
    "Boltz": "Boltzmann-weighted average over the ensemble, weighted by {energy}.",
}


def condensation_meanings(stats, energy_column: str) -> dict:
    """What each condensation means, naming the energy it was condensed on.

    The energy is not always the SCF one: a library refined with a machine-learned
    potential condenses on that potential's energy, and saying "SCF energy" there
    describes an ensemble that was never ranked.
    """
    energy = energy_column or "SCF_energy"
    return {c: CONDENSATION_MEANING.get(c, "").replace("{energy}", energy)
            for c in (stats or [])}


# --------------------------------------------------------------------------- #
# remembering the repository
# --------------------------------------------------------------------------- #
def roots() -> list[str]:
    if not PIPELINES_FILE.exists():
        return []
    try:
        return list(json.loads(PIPELINES_FILE.read_text(encoding="utf-8")) or [])
    except Exception:                                # noqa: BLE001
        return []


def remember(path: str) -> list[str]:
    p = str(Path(str(path)).expanduser())
    out = [r for r in roots() if r != p]
    out.insert(0, p)
    PIPELINES_FILE.write_text(json.dumps(out[:8], indent=2) + "\n", encoding="utf-8")
    return out[:8]


def forget(path: str) -> list[str]:
    out = [r for r in roots() if r != str(path)]
    PIPELINES_FILE.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


# --------------------------------------------------------------------------- #
# reading it
# --------------------------------------------------------------------------- #
def _newest(root: Path, name: str, suffix: str) -> Path | None:
    """The most recent `<date>_<name>_<suffix>.csv`.

    The pipeline stamps the date into the filename and keeps old runs beside
    new ones (two `aryl_alkynes` sets differing only by date in the real repo),
    so the newest is taken and the others are reported rather than guessed at.
    """
    hits = sorted(root.glob(f"*{name}_{suffix}.csv"))
    return hits[-1] if hits else None


def _date_of(path: Path | None) -> str | None:
    if path is None:
        return None
    m = re.match(r"(\d{8})_", path.name)
    return m.group(1) if m else None


def read_spec(path: Path) -> dict | None:
    try:
        import yaml
    except ImportError:                              # pragma: no cover
        raise ImportError(
            "Reading a pipeline spec needs PyYAML - pip install pyyaml")
    try:
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception:                                # noqa: BLE001
        return None
    return spec if isinstance(spec, dict) and spec.get("name") else None


def spec_of(source: dict | None) -> Path | None:
    """The spec file a connected library was installed from, if it still exists.

    `source.json` records `pipeline.root` and `pipeline.spec` at install time.
    """
    pipe = (source or {}).get("pipeline") or {}
    if not pipe.get("root") or not pipe.get("spec"):
        return None
    path = Path(pipe["root"]).expanduser() / SPEC_DIR / str(pipe["spec"])
    return path if path.is_file() else None


@lru_cache(maxsize=64)
def _spec_atoms(path: str, mtime: float) -> tuple[str, ...]:
    spec = read_spec(Path(path)) or {}
    return tuple(str(a) for a in (spec.get("atoms") or {}))


def spec_atoms(source: dict | None) -> tuple[str, ...] | None:
    """The atom labels the library's spec declares under `atoms:`, read from
    the spec itself rather than from the copy made when it was connected.

    The spec is where the labels are defined - its numbering stage assigns
    them and its descriptor blocks name them - so an edited spec is what the
    descriptor names mean. None when there is no spec to read.
    """
    path = spec_of(source)
    if path is None:
        return None
    return _spec_atoms(str(path), path.stat().st_mtime) or None


# Columns of a numbering table that are bookkeeping rather than atom labels.
# Used to recover the labelled atoms when no spec declares them.
NUMBERING_BOOKKEEPING = {
    "path", "xyz_name", "inchi", "inchikey", "smiles", "smiles_noh",
    "scf_energy", "energy", "ligand_type", "ligand_class", "numbering_backend",
    "numbering_status", "numbering_notes", "orca_job_status",
    "n_conformer_folders",
}


def atoms_from_numbering(path: Path | None) -> list[str]:
    """The site labels a numbering table carries, for a library with no spec."""
    if path is None or not path.exists():
        return []
    try:
        import pandas as pd
        cols = list(pd.read_csv(path, nrows=0, encoding="utf-8").columns)
    except Exception:                                # noqa: BLE001
        return []
    return [str(c) for c in cols
            if str(c).strip().lower() not in NUMBERING_BOOKKEEPING]


def _key_column_of(table: Path | None, preferred: str | None) -> str:
    """The identifier column this table actually has.

    The spec's `group_by` is the intent, but one real spec says `inchikey`
    where its own table's column is `inchi`; trusting the spec then made the
    table unreadable rather than saying so.
    """
    if table is None or not table.exists():
        return preferred or "inchi"
    try:
        import pandas as pd
        cols = list(pd.read_csv(table, nrows=0, encoding="utf-8").columns)
    except Exception:                                # noqa: BLE001
        return preferred or "inchi"
    if preferred and preferred in cols:
        return preferred
    lower = {str(c).strip().lower(): c for c in cols}
    for cand in ("inchi", "inchikey", "inchi_key"):
        if cand in lower:
            return lower[cand]
    return preferred or "inchi"


def _entry(base: Path, name: str, spec: dict | None, spec_path: Path | None) -> dict:
    """One library, from its spec where there is one and from its files where
    there is not."""
    data = (spec or {}).get("data") or {}
    agg = (spec or {}).get("aggregate") or {}
    desc = _newest(base, name, "descriptors")
    num = _newest(base, name, "atom_numbering_results")
    per = _newest(base, name, "combined_descriptors")
    n_molecules = None
    if data.get("root"):
        tree = base / str(data["root"])
        if tree.is_dir():
            n_molecules = sum(1 for d in tree.iterdir() if d.is_dir())
    atoms = list((spec or {}).get("atoms") or {}) or atoms_from_numbering(num)
    return {
        "name": name,
        "spec": spec_path.name if spec_path else None,
        "spec_path": str(spec_path) if spec_path else None,
        "from_spec": spec is not None,
        "descriptors_csv": desc.name if desc else None,
        "numbering_csv": num.name if num else None,
        "per_conformer_csv": per.name if per else None,
        "date": _date_of(desc),
        "data_root": str(data.get("root") or ""),
        "geometry_file": data.get("geometry_file") or "optimization.xyz",
        "has_descriptors": desc is not None,
        "has_geometries": num is not None,
        "n_molecules_on_disk": n_molecules,
        "atoms": atoms,
        "condensations": list(agg.get("stats") or []),
        "temperature_k": agg.get("temperature_K"),
        "key_column": _key_column_of(desc or num, agg.get("group_by")),
        "energy_column": agg.get("energy_column") or "SCF_energy",
        "note": None,
        "structures": None,
    }


def scan(root: str) -> dict:
    """Every library this repository describes, and whether each is ready.

    "Ready" is deliberately per-part: a library whose descriptors exist but
    whose geometries have not been copied down is perfectly usable, just
    without the 3D view, and saying "not ready" about it would be wrong.
    """
    base = Path(str(root)).expanduser()
    out = {"root": str(base), "ok": False, "reason": None, "libraries": []}
    if not base.is_dir():
        out["reason"] = f"{base} is not a folder this computer can see."
        return out
    spec_dir = base / SPEC_DIR
    if not spec_dir.is_dir():
        out["reason"] = (
            f"{base} has no {SPEC_DIR}/ folder, so it does not look like an "
            f"orca_descriptors repository. Point at the repository itself, the "
            f"one holding specs/, desc_utils/ and DATA/.")
        return out

    declared: set[str] = set()
    for sp in sorted(spec_dir.glob("*.y*ml")):
        spec = read_spec(sp)
        if not spec:
            continue
        name = str(spec["name"])
        declared.add(name)
        lib = _entry(base, name, spec, sp)
        if lib["has_descriptors"]:
            lib["structures"] = best_structure_column(
                base / lib["descriptors_csv"], lib["key_column"])
        if not lib["has_descriptors"]:
            lib["note"] = (
                f"The spec is there but no aggregated table has been written "
                f"for it yet (expected {name}_descriptors.csv in {base}).")
        out["libraries"].append(lib)

    # A table whose spec has been moved or renamed is still a library, and
    # reporting "none found" about a file sitting in the folder is worse than
    # listing it with less to say. Its atoms come from its numbering table
    # instead of the spec; the condensations and temperature are simply unknown.
    for f in sorted(base.glob("*_descriptors.csv")):
        # `*_combined_descriptors.csv` is the PER-CONFORMER table of a library,
        # not a library: taken as one it became "LNiH2_library_002_combined",
        # 349 rows of conformers offered as 349 molecules.
        if f.name.endswith("_combined_descriptors.csv"):
            continue
        name = re.sub(r"^\d{8}_", "", f.stem)
        name = name[: -len("_descriptors")] if name.endswith("_descriptors") else name
        if not name or name in declared:
            continue
        declared.add(name)
        lib = _entry(base, name, None, None)
        if lib["has_descriptors"]:
            lib["structures"] = best_structure_column(
                base / lib["descriptors_csv"], lib["key_column"])
        lib["note"] = (
            f"Found as a table in {base} with no spec in {SPEC_DIR}/ declaring "
            f"it. Usable, but how its conformers were condensed is not "
            f"recorded, so that is left out of its provenance.")
        out["libraries"].append(lib)

    # Two specs in the real repository carry the same `name:` (a copy-paste in
    # LNiH2_library_001_orca-diversity.yaml). They would otherwise appear as two
    # identical rows writing to one database, so each says which spec it is from.
    seen: dict[str, int] = {}
    for lib in out["libraries"]:
        seen[lib["name"]] = seen.get(lib["name"], 0) + 1
    for lib in out["libraries"]:
        lib["duplicate_name"] = seen[lib["name"]] > 1
        if lib["duplicate_name"]:
            lib["note"] = (lib["note"] + " " if lib["note"] else "") + (
                f"Another spec in this repository also declares the name "
                f"'{lib['name']}', so they would write to the same database - "
                f"give this one a different name when connecting it.")

    out["ok"] = any(lib["has_descriptors"] for lib in out["libraries"])
    if not out["ok"]:
        out["reason"] = (
            f"{len(out['libraries'])} spec(s) found under {spec_dir}, but none "
            f"has an aggregated descriptor table yet. Run the pipeline's "
            f"aggregate stage first.")
    return out


# --------------------------------------------------------------------------- #
# connecting one
# --------------------------------------------------------------------------- #

# The pipeline's own default when a quadrant entry sets no radius
# (`orca_descriptors.quadrant_radius`). Written here because a spec that leaves
# it out still has a definite radius, and a drawing of the wrong sphere is not
# obviously wrong.
QUADRANT_RADIUS_DEFAULT = 6.5


def vbur_frames(spec: dict) -> dict:
    """The octant/quadrant frames a spec declares, keyed by the column label.

    A quadrant entry is `(centre, z1, z2, xz...)` in the pipeline's own order
    (`orca_descriptors._quadrant_frame`): the mean of `z1`/`z2` sets the z axis
    and the rest fix the xz plane. The labels are the spec's atom labels, so
    they resolve against the numbering table exactly as a site does - no SMARTS
    guess enters anywhere.

    A spec with no quadrants gets `{}`, which is the honest answer: that
    library has no octant columns either.
    """
    xyz = (((spec.get("descriptors") or {}).get("orca") or {}).get("xyz") or {})
    out = {}
    for i, entry in enumerate(xyz.get("quadrants") or []):
        if isinstance(entry, dict):
            atoms = list(entry.get("atoms") or [])
            label = entry.get("label")
            exclude = list(entry.get("exclude") or [])
            radius = entry.get("radius")
        else:
            atoms = list(entry or [])
            label, exclude, radius = None, [], None
        if len(atoms) < 4:
            continue                     # the pipeline refuses these too
        out[str(label or "_".join(atoms))] = {
            "centre": atoms[0],
            "z_axis_atoms": atoms[1:3],
            "xz_plane_atoms": atoms[3:],
            "exclude": exclude,
            "radius": float(radius if radius is not None
                            else QUADRANT_RADIUS_DEFAULT),
            "include_hs": True,
            "source": f"spec {spec.get('name')}, descriptors.orca.xyz.quadrants[{i}]",
        }
    return out


def handedness_frame(spec: dict) -> dict:
    """The axis convention behind the octant and quadrant columns, and the N1/N2 rule.

    These columns are the only ones whose value depends on the ligand's handedness,
    and `features.handed_columns` blanks them for a mirror-resolved ligand rather than
    relabelling them - because reflection permutes the octant labels and the permutation
    depends on the axis frame, which a SMILES cannot carry. The frame IS knowable here:
    the spec states it. Recording it is what makes the blanking a deliberate choice
    rather than a permanent one.

    Note what the column NAMES do not carry: the sphere radius. `%Vbur_Ni_octant_+,+,+`
    says nothing about 5.0 A, so `names.axes` reports no radius for it and this block is
    the only place the number survives. The deciding radius for N1/N2 is a DIFFERENT
    number again (6.5 A) and is recorded beside it for the same reason.
    """
    xyz = (((spec.get("descriptors") or {}).get("orca") or {}).get("xyz") or {})
    frames = []
    for q in (xyz.get("quadrants") or []):
        if isinstance(q, dict):
            atoms = list(q.get("atoms") or [])
            frames.append({
                "label": q.get("label") or (atoms[0] if atoms else None),
                "centre": atoms[0] if atoms else None,
                "z_axis_atoms": atoms[1:3],
                "xz_plane_atoms": atoms[3:],
                "excluded_atoms": list(q.get("exclude") or []),
                "radius_angstrom": q.get("radius"),
            })
        else:
            frames.append({"label": "_".join(q), "centre": q[0] if q else None,
                           "z_axis_atoms": list(q[1:3]), "xz_plane_atoms": list(q[3:]),
                           "excluded_atoms": [], "radius_angstrom": None})
    hemi = dict(spec.get("hemisphere") or {})
    return {
        "octant_frames": frames,
        "donor_labelling": ({
            "rule": "buried-volume hemispheres: the bulkier donor is the second label",
            "decided_on": "each molecule's lowest-energy conformer, applied to all of them",
            "radius_angstrom": hemi.get("radius"),
            "pairs_swapped_together": [list(x) for x in (hemi.get("pairs") or [])],
            "excluded_atoms": list(hemi.get("exclude") or []),
            "classes_keeping_their_own_convention": list(hemi.get("skip_classes") or []),
        } if hemi.get("enabled") else {
            "rule": "the numbering SMARTS match order; no steric convention was applied",
        }),
    }


def metadata_for(lib: dict, root: Path, spec: dict) -> dict:
    """A metadata.json from what the spec actually says.

    Everything here is read from the spec or from the filenames. The level of
    theory and who ran it are **left blank on purpose**: the spec does not
    record them, and inventing "DFT, B3LYP" for a provenance record would be
    worse than an empty field the interface already flags as a gap.
    """
    num = (spec.get("numbering") or {})
    agg = (spec.get("aggregate") or {})
    energy_column = lib.get("energy_column") or agg.get("energy_column") or "SCF_energy"
    conds = condensation_meanings(agg.get("stats"), energy_column)
    pruning = prune_sentence(spec)
    return {
        "name": lib["name"],
        "label": lib["name"].replace("_", " "),
        "version": lib["date"] or "unversioned",
        "description": (
            f"Produced by the orca_descriptors pipeline from "
            f"{lib['spec']}; one row per molecule, condensed over its "
            f"conformers."),
        "ligand_column": "smiles",
        "identity_kind": "smiles",
        "computation": {
            "method": "DFT",
            "software": "ORCA",
            "level_of_theory": "",
            "geometry": (
                f"Conformers optimised; descriptors taken from "
                f"{lib['geometry_file']} in each {lib['data_root']}/<molecule>/"
                f"<conformer>/ folder."),
            "conformer_protocol": (
                f"Condensed with {', '.join(agg.get('stats') or [])} at "
                f"{agg.get('temperature_K')} K, grouped on "
                f"{agg.get('group_by')}. {pruning}").strip(),
            "descriptor_engine": "orca_descriptors (desc_utils) + morfeus + DescriPyTor",
        },
        "provenance": {
            "computed_by": "",
            "computed_on": lib["date"] or "",
            "source": str(root),
            "notes": (
                f"Generated by this app from {lib['spec_path']}. The level of "
                f"theory and who ran it are not recorded in the spec - fill "
                f"them in here if the numbers are going into a paper."),
        },
        # Declared empty, with the reason, rather than left out. The spec names
        # descriptor FAMILIES to compute (morfeus sterics, charges, redox) but
        # not which property family each resulting COLUMN belongs to, and
        # deriving families from the names - `%Vbur_*` steric, `NMR_shift_*`
        # electronic - would be a guess presented as metadata, and the guess
        # refinement would then swap within. The same choice, for the same
        # reason, as `installed_metadata` makes for a downloaded library.
        "descriptor_groups": {
            "all": [],
            "_matching": (
                "Ungrouped on purpose. The pipeline spec declares which "
                "descriptor families to COMPUTE but not which property family "
                "each column belongs to, so no grouping is asserted here. "
                "Refinement's default swap source does not need one; fill this "
                "in by hand to enable swapping within a declared family."),
        },
        "conformer_condensations": conds,
        # The column the condensations and the pruning were computed on. Named
        # here so the geometry scan can recognise this library's own tables:
        # `conformers._classify` otherwise only knows the usual SCF spellings.
        "conformer_energy_column": energy_column,
        "conformer_pruning": dict(spec.get("prune") or {}),
        # Which axis frame the handed columns are in, and how N1/N2 were decided.
        "handedness": handedness_frame(spec),
        "descriptor_sites": {
            "atoms": lib["atoms"],
            "_note": (
                f"Labelled by the pipeline's own numbering "
                f"({num.get('backend')}, {num.get('index_base')}-based), "
                f"recorded per conformer in {lib['numbering_csv']}."),
        },
        "exclude_columns": list(BOOKKEEPING),
        # The frame the octant and quadrant columns are signs in. Read from the
        # spec because it is NOWHERE else: three settings - the centre, the z
        # direction, the atom fixing the xz plane - that cannot be recovered
        # from a structure or a column name. Without it `%Vbur_Ni_octant_+,+,+`
        # can be drawn as a sphere and not as the sector it names.
        "vbur_frames": vbur_frames(spec),
    }


def prune_sentence(spec: dict) -> str:
    """What the spec's `prune` block did, in a sentence, for the provenance record.

    Two libraries built from the same ensemble under two windows are different libraries, and the
    database card is the only place a chemist comparing them can see which is which. A spec with no
    prune block, or one switched off, says so rather than leaving the reader to assume either.
    """
    cfg = spec.get("prune") or {}
    if not cfg.get("enabled"):
        return "Every conformer of the ensemble was described (no pruning)."
    parts = []
    if cfg.get("energy_window_kcal_mol") is not None:
        parts.append(f"within {cfg['energy_window_kcal_mol']} kcal/mol of each molecule's lowest "
                     f"conformer on {cfg.get('energy_column')}")
    if cfg.get("rmsd_threshold_angstrom") is not None:
        parts.append(f"de-duplicated at {cfg['rmsd_threshold_angstrom']} A heavy-atom RMSD, "
                     f"keeping the lowest-energy conformer of each group")
    return "Conformers " + ", then ".join(parts) + "." if parts else ""


def conformers_block(lib: dict, root: Path) -> dict | None:
    if not lib["has_geometries"]:
        return None
    out = {
        "root": str(root),
        "numbering_table": lib["numbering_csv"],
        "key_column": lib["key_column"],
        "library_key_column": lib["key_column"],
        "path_column": "path",
        "geometry_column": "xyz_name",
        "energy_column": lib["energy_column"],
        "atom_index_base": 1,
        "site_columns": lib["atoms"],
        "_note": f"From the pipeline spec {lib['spec']}.",
    }
    if lib["per_conformer_csv"]:
        out["per_conformer_table"] = lib["per_conformer_csv"]
    return out


def install(root: str, name: str, key: str | None = None) -> dict:
    """Connect one library of a pipeline repository, complete.

    Writes only inside this project: a pointer at the table, the generated
    metadata, and where the geometries are.
    """
    from . import features
    base = Path(str(root)).expanduser()
    found = scan(str(base))
    lib = next((x for x in found["libraries"] if x["name"] == name), None)
    if lib is None:
        raise KeyError(f"'{name}' is not a library of {base}. "
                       f"It has: {', '.join(x['name'] for x in found['libraries']) or 'none'}")
    if not lib["has_descriptors"]:
        raise ValueError(lib["note"] or f"'{name}' has no aggregated table yet.")

    key = str(key or name)
    if not features.SAFE_KEY.fullmatch(key):
        raise ValueError(f"'{key}' is not a usable name: letters, digits, "
                         f"dot, dash and underscore only.")
    d = FEATURES_DIR / key
    d.mkdir(parents=True, exist_ok=True)
    spec = read_spec(Path(lib["spec_path"])) or {}

    (d / "source.json").write_text(json.dumps({
        "path": str(base), "file": lib["descriptors_csv"],
        "note": f"orca_descriptors pipeline, spec {lib['spec']}",
        "pipeline": {"root": str(base), "spec": lib["spec"], "library": name},
    }, indent=2) + "\n", encoding="utf-8")

    # The overlay, used only when the source folder has no metadata.json of its
    # own - the pipeline's word beats ours if it ever writes one.
    meta = metadata_for(lib, base, spec)
    check = lib.get("structures") or best_structure_column(
        base / lib["descriptors_csv"], lib["key_column"])
    if check.get("column"):
        # The column that agrees with the recorded identifiers, not the first
        # one called "smiles". When none agrees the best is still used and the
        # mismatch is recorded, so the card says so instead of the coverage
        # step reporting every molecule absent.
        meta["ligand_column"] = check["column"]
    meta["structure_column_check"] = check
    (d / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n",
                                     encoding="utf-8")

    block = {}
    overlay = d / "sites.json"
    if overlay.exists():
        try:
            block = json.loads(overlay.read_text(encoding="utf-8"))
        except Exception:                            # noqa: BLE001
            block = {}
    cb = conformers_block(lib, base)
    if cb:
        block["conformers"] = cb
    if block:
        overlay.write_text(json.dumps(block, indent=2) + "\n", encoding="utf-8")

    fs = features.get_set(key)
    out = fs.summary()
    out["library"] = lib
    out["geometries_connected"] = bool(cb)
    out["structures"] = check
    return out


# --------------------------------------------------------------------------- #
# does the structure column describe the molecule the key says?
# --------------------------------------------------------------------------- #
# Measured on a real table (20260923_LNiH2_library_002_descriptors.csv): its
# `smiles` column holds C13H17F3N2O where its own `inchi` column says
# C13H15F3N2O - the free ligand was perceived from the complex geometry with the
# metal deleted, and the open valences were filled with hydrogen, so every
# structure is the dihydro species. Not a tautomer: a different compound, with a
# different formula. Coverage against an experimental sheet is then exactly
# zero, and the only message a chemist gets is "not in the database at all",
# which points at the sheet rather than at the library.
#
# The table carries the answer itself, so this is checkable: an InChIKey
# computed from the structure column must equal the recorded one.
STRUCTURE_CHECK_ROWS = 60
STRUCTURE_AGREEMENT_OK = 0.9


def check_structures(table: Path, smiles_column: str, key_column: str,
                     rows: int = STRUCTURE_CHECK_ROWS) -> dict:
    """Whether a table's structure column agrees with its own InChIKey column."""
    from . import chem
    out = {"checked": 0, "agree": 0, "agreement": None, "ok": None,
           "column": smiles_column, "examples": [], "note": None}
    if not chem.rdkit_available():
        out["note"] = "RDKit is not installed, so the structures were not checked."
        return out
    try:
        import pandas as pd
        df = pd.read_csv(table, usecols=[smiles_column, key_column],
                         nrows=rows, encoding="utf-8")
    except Exception as exc:                         # noqa: BLE001
        out["note"] = f"Could not read {smiles_column} and {key_column}: {exc}"
        return out

    for smi, key in zip(df[smiles_column], df[key_column]):
        got = chem.inchikey(str(smi))
        if got is None:
            continue
        out["checked"] += 1
        if str(key).strip() == got:
            out["agree"] += 1
        elif len(out["examples"]) < 3:
            out["examples"].append({"recorded": str(key), "from_structure": got,
                                    "smiles": str(smi)})
    if not out["checked"]:
        out["note"] = (f"No row of '{smiles_column}' could be read as a "
                       f"structure, so it could not be checked.")
        return out
    out["agreement"] = out["agree"] / out["checked"]
    out["ok"] = out["agreement"] >= STRUCTURE_AGREEMENT_OK
    if not out["ok"]:
        out["note"] = (
            f"The '{smiles_column}' column disagrees with this table's own "
            f"'{key_column}' column for {out['checked'] - out['agree']} of "
            f"{out['checked']} molecules checked: the structure written there "
            f"is not the molecule the identifier names. A library keyed on it "
            f"will match nothing from an experimental sheet. This is what a "
            f"free ligand perceived from a complex geometry looks like when the "
            f"metal's open valences were filled with hydrogen.")
    return out


def best_structure_column(table: Path, key_column: str,
                          candidates=("smiles", "smiles_noH")) -> dict:
    """The structure column that agrees best with the recorded identifiers.

    Reported whether or not any passes: choosing silently would hide exactly
    the failure this exists to find.
    """
    results = []
    for col in candidates:
        try:
            import pandas as pd
            if col not in pd.read_csv(table, nrows=0, encoding="utf-8").columns:
                continue
        except Exception:                            # noqa: BLE001
            continue
        results.append(check_structures(table, col, key_column))
    if not results:
        return {"column": None, "ok": None, "results": [],
                "note": "This table has no structure column to check."}
    best = max(results, key=lambda r: (r["agreement"] or -1))
    return {**best, "results": results}
