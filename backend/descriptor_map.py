"""One descriptor, drawn: what it is, where it sits, on which molecules.

The third view of a descriptor, beside its prose (`features.describe_descriptor`)
and its distribution (`interactive.descriptor_distribution`). It answers the two
questions a model card leaves open:

  * **what is this quantity** - a schematic of the family (`schematics.py`);
  * **where on my molecules is it measured** - the maximum common substructure of
    the molecules the model was fitted and tested on, and then every one of them
    with the site marked and its value shown, hold-out molecules marked.

Every limit is in the payload rather than papered over. A library that has not
recorded which atom its sites are gets `status: "unmapped"` and the key to add;
a molecule the common core does not match is listed; a reaction key has no one
molecule per row and says so instead of drawing the first input column.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import conformers, depict, names, schematics, sites

# A gallery is a page of pictures, and every card embeds an inline SVG. Runs
# here are tens of molecules; the cap exists so a future 500-ligand run degrades
# with a note rather than with a browser that stops responding.
MAX_MOLECULES = 150


def _pick_model(results: dict, name: str, candidate_id: str | None) -> dict:
    """The model whose split marks the gallery.

    Preference order: the one asked for, else the best-ranked model that
    actually uses this descriptor, else the best-ranked model. The second rule
    matters - marking the hold-out of a model that never saw this descriptor
    would be a true statement about the wrong thing.
    """
    from .interactive import _model
    if candidate_id:
        return _model(results, candidate_id)
    models = results["models"]
    if isinstance(models, dict):
        models = list(models.values())
    ranked = sorted(models, key=lambda m: m.get("rank", 1e9))
    for m in ranked:
        if name in (m.get("features") or []):
            return m
    return ranked[0]


def _ligand_classes(fs, smiles_list) -> dict[str, str]:
    """SMILES -> ligand_class, for a library whose site map is per class.

    Only read when the library actually ships a per-class map: the table is the
    whole descriptor file, and loading a 2400-column spreadsheet to decorate a
    picture would be a poor trade.
    """
    try:
        df = fs.df
        col = next((c for c in df.columns if str(c).strip().lower() == "ligand_class"), None)
        key = fs.meta.get("ligand_column")
        if col is None or key not in df.columns:
            return {}
        from . import chem
        out = {}
        for raw, cls in zip(df[key], df[col]):
            c = chem.canonical_smiles(str(raw))
            if c:
                out[c] = str(cls)
        return {s: out[s] for s in smiles_list if s in out}
    except Exception:                                # pragma: no cover
        return {}


def descriptor_map(run_dir, name: str, candidate_id: str | None = None) -> dict:
    """The structure view of one descriptor of one run."""
    run_dir = Path(run_dir)
    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    X = pd.read_csv(run_dir / "artifacts" / "descriptor_matrix.csv", encoding="utf-8")
    if name not in X.columns:
        near = [c for c in X.columns if c.split("::")[-1] == name.split("::")[-1]]
        raise ValueError(
            f"'{name}' is not a column of this run's descriptor matrix"
            + (f"; did you mean {near[0]}?" if near else
               f". It has {X.shape[1] - 1} descriptors."))

    model = _pick_model(results, name, candidate_id)
    outcome = results.get("outcome", "outcome")
    col = name.split("::")[-1]
    out: dict = {
        "descriptor": name, "column": col, "outcome": outcome,
        "candidate_id": model.get("candidate_id"),
        "used_by_this_model": name in (model.get("features") or []),
        "schematic": schematics.for_name(name),
        "site": {"token": _site_token(name, col), "status": "unmapped",
                 "map_source": None, "note": None},
        "conformers": None,
        "core": None, "molecules": [], "n_train_molecules": 0,
        "n_test_molecules": 0, "truncated": False, "n_total_molecules": 0,
    }

    # --- is a row one molecule? ------------------------------------------- #
    key_kind = ((results.get("dataset") or {}).get("key") or {}).get("kind")
    if key_kind not in (None, "smiles", "name", "id"):
        out["site"]["note"] = (
            "A row of this run is a reaction described by several input columns, "
            "not one molecule, so there is no single structure to draw the site "
            "on. Open a run keyed on one structure column to see the gallery.")
        return out

    train, test = _import_ligands(run_dir, model)
    seen, molecules = set(), []
    for smi, split in [(s, "train") for s in train] + [(s, "hold-out") for s in test]:
        if not smi or smi in seen:
            continue
        seen.add(smi)
        molecules.append({"smiles": smi, "split": split})
    out["n_train_molecules"] = sum(1 for m in molecules if m["split"] == "train")
    out["n_test_molecules"] = sum(1 for m in molecules if m["split"] == "hold-out")
    out["n_total_molecules"] = len(molecules)
    if not molecules:
        out["site"]["note"] = (
            "This run's modelling table does not record which molecules went into "
            "the split, so no gallery can be drawn for it.")
        return out
    if len(molecules) > MAX_MOLECULES:
        molecules = molecules[:MAX_MOLECULES]
        out["truncated"] = True

    # --- the site map, from the descriptor's own library ------------------ #
    smap, source, library = _site_map_for(name, [m["smiles"] for m in molecules])
    out["site"]["map_source"] = source
    site = out["site"]["token"]
    if site and smap is None:
        out["site"]["note"] = sites.missing_map_note(library, site)
    elif not site:
        out["site"]["note"] = (
            "This descriptor's name carries no site token, so there is no one atom "
            "to mark. The structures below are the molecules it was measured on.")

    # --- the common core -------------------------------------------------- #
    core = depict.common_core([m["smiles"] for m in molecules])
    core_smarts = core.get("smarts")
    out["core"] = {
        "smarts": core_smarts, "n_atoms": core["n_atoms"],
        "n_matched": core["n_matched"], "n_molecules": core["n_molecules"],
        "unmatched": core["unmatched"], "note": core["note"],
        "svg": depict.svg_smarts(core_smarts, 320, 240) if core_smarts else None,
    }

    # --- per molecule ----------------------------------------------------- #
    values = (X[["ligand_smiles", name]].drop_duplicates("ligand_smiles")
              .set_index("ligand_smiles")[name].to_dict())
    classes = _ligand_classes_if_needed(name, [m["smiles"] for m in molecules])
    statuses: dict[str, int] = {}
    for m in molecules:
        smi = m["smiles"]
        per_class, _ = (sites.site_map(_fs(name), classes[smi])
                        if classes.get(smi) else (None, None))
        r = sites.resolve(smi, per_class or smap, site, library)
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
        v = values.get(smi)
        v = None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
        m.update({
            "value": v,
            "site_status": r["status"],
            "site_reason": r["reason"],
            "atoms": r["atoms"],
            "svg": depict.svg_atoms(
                smi, r["atoms"], 240, 190,
                ambiguous=(r["status"] == "ambiguous"), core_smarts=core_smarts),
        })
    # Can the 3D geometry behind each value be shown? Reported once for the
    # panel, and the key each molecule needs is attached to it - the run's
    # tables are keyed on SMILES and the calculation tree on InChIKey.
    try:
        fs = _fs(name)
        out["conformers"] = conformers.available(fs)
        if out["conformers"].get("ok"):
            for m in molecules:
                m["conformer_key"] = conformers.molecule_key(fs, m["smiles"])
    except Exception as exc:                         # noqa: BLE001
        out["conformers"] = {"ok": False, "reason": str(exc)}

    out["molecules"] = molecules
    out["site"]["status"] = _overall(statuses)
    out["site"]["counts"] = statuses
    return out


def _overall(statuses: dict) -> str:
    """One word for the gallery as a whole: the worst thing that happened."""
    for s in ("unmapped", "unreadable", "ambiguous", "absent", "resolved"):
        if statuses.get(s):
            return s
    return "unmapped"


def _import_ligands(run_dir: Path, model: dict):
    from .interactive import _ligands_for
    return _ligands_for(run_dir, model)


def _fs(name: str):
    from . import features
    set_key = str(name).partition("::")[0]
    lib = set_key.split(".", 1)[1] if "." in set_key else set_key
    return features.get_set(lib)


def _site_token(name: str, col: str) -> str | None:
    """The first site the descriptor names, in its library's own vocabulary.

    `names.axes` knows only BUNNY's and pyox's labels, so on a library that
    labels its atoms Cl, C3, A1 the gallery said "this descriptor's name
    carries no site token" for `vib_freq_bend_Cl-C3`.
    """
    try:
        labels = conformers.site_labels(_fs(name))
    except Exception:                                # noqa: BLE001
        labels = ()
    found = names.sites_in(col, labels)
    return found[0] if found else names.axes(col).get("site")


def _site_map_for(name: str, smiles_list):
    """(map, where from, library name) for the descriptor's own library."""
    set_key = str(name).partition("::")[0]
    library = set_key.split(".", 1)[1] if "." in set_key else set_key
    try:
        fs = _fs(name)
    except Exception:                                # noqa: BLE001
        return None, None, library
    smap, source = sites.site_map(fs)
    return smap, source, library


def _ligand_classes_if_needed(name: str, smiles_list) -> dict[str, str]:
    try:
        fs = _fs(name)
    except Exception:                                # noqa: BLE001
        return {}
    if not any(b.get(sites.BY_CLASS_KEY) for b, _ in sites._blocks(fs)):
        return {}
    return _ligand_classes(fs, smiles_list)
