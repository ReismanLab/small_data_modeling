"""Which atom is `C2`? The library has to say.

A descriptor name carries a site token - `N1`, `C2`, `Ni`, `H1` - and
`names.axes` parses it for grouping. Grouping never needed to know *which atom*
that is; drawing it does.

It cannot be inferred. BUNNY's rule is "N2 is the sterically bulkier position by
buried-volume hemispheres with Ni at the centre of a 5 Å sphere" (SI §4.3.1) - a
property of a 3D structure, and the libraries ship descriptors, not geometries.
Inferring it from a SMILES would mean guessing which of two chemically similar
nitrogens the descriptor was measured on, and a wrong highlight is worse than
none: it reads as a fact about the data.

So **the library ships the mapping**, as a SMARTS per site in its own
metadata.json, and where it has not, every function here says `unmapped` and
names the key to add. `descriptors.py sites <library>` is the authoring aid.

    "descriptor_sites": {
      "atoms": ["N1", "N2", "C1", "C2", "Ni"],
      "atom_map": {
        "N1": {"smarts": "[n;$(n1ccccc1)]", "atom": 0},
        "C2": {"smarts": "[#6;R]=[#7;R]",   "atom": 0}
      },
      "atom_map_by_ligand_class": {"pyox": {"N1": {...}, "N2": {...}}}
    }

A library may be a pointer at someone else's folder, which this project must
not write into. So the same block is also read from `data/features/<key>/
sites.json` - a project-side overlay, always writable, which wins over the
library's own metadata because it is the more specific statement about this
installation. `map_source` always says which one was used.

`atom` is the 0-based index *within the SMARTS* whose match is the site; it
defaults to 0. A SMARTS that matches several times is reported `ambiguous` with
every match returned - taking the first would silently assert the very
convention the map exists to carry.
"""
from __future__ import annotations

from . import chem

try:
    from rdkit import Chem
    RDKIT = True
except Exception:                                    # pragma: no cover
    RDKIT = False

MAP_KEY = "atom_map"
BY_CLASS_KEY = "atom_map_by_ligand_class"
OVERLAY = "sites.json"

# One sentence, used wherever a library has no map, so the fix is named in the
# interface, the CLI and the API with the same words.
def missing_map_note(library: str, site: str | None = None) -> str:
    what = (f"which atom the site '{site}' is" if site
            else "where its descriptor sites are")
    return (f"The descriptor database '{library}' does not record {what}. "
            f"Add a SMARTS per site under descriptor_sites.{MAP_KEY} in its "
            f"metadata.json - `python descriptors.py sites {library}` checks one "
            f"against the library's own structures before you write it.")


def overlay_path(fs):
    return fs.dir / OVERLAY


def _blocks(fs) -> list[tuple[dict, str]]:
    """(block, label) candidates, most specific installation first."""
    out = []
    path = overlay_path(fs)
    if path.exists():
        try:
            import json
            out.append((json.loads(path.read_text(encoding="utf-8")),
                        f"{fs.key}/{OVERLAY}"))
        except Exception as exc:                     # noqa: BLE001
            out.append(({"_error": str(exc)}, f"{fs.key}/{OVERLAY} (unreadable)"))
    out.append((((fs.meta or {}).get("descriptor_sites") or {}),
                "metadata.json descriptor_sites"))
    return out


def site_map(fs, ligand_class: str | None = None) -> tuple[dict | None, str | None]:
    """(map, where it came from). `(None, None)` when nothing records one.

    A per-class map wins over the general one, because the one documented
    exception to the donor-atom convention is per class: for PyOx ligands N1 is
    the aromatic nitrogen and N2 the aliphatic one.
    """
    for block, label in _blocks(fs):
        by_class = block.get(BY_CLASS_KEY) or {}
        if ligand_class and isinstance(by_class, dict):
            for key, m in by_class.items():
                if str(key).strip().lower() == str(ligand_class).strip().lower() and m:
                    return dict(m), f"{label} {BY_CLASS_KEY}.{key}"
        general = block.get(MAP_KEY)
        if general:
            return dict(general), f"{label} {MAP_KEY}"
    return None, None


def resolve(smiles: str, smap: dict | None, site: str | None,
            library: str = "this database") -> dict:
    """Atom indices in `smiles` for one site token.

    status is one of:
      resolved   exactly one atom matched
      ambiguous  the SMARTS matched more than once; every match is returned
      absent     the SMARTS is valid and matched nothing in this molecule
      unmapped   the library has no entry for this site
      unreadable the SMILES or the SMARTS could not be parsed
    """
    out = {"site": site, "atoms": [], "status": "unmapped", "reason": None}
    if not site:
        out["reason"] = "This descriptor's name carries no site token."
        return out
    entry = (smap or {}).get(site)
    if not isinstance(entry, dict) or not entry.get("smarts"):
        out["reason"] = missing_map_note(library, site)
        return out
    if not RDKIT:
        out.update(status="unreadable", reason="RDKit is not installed.")
        return out

    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        out.update(status="unreadable",
                   reason=chem.why_unreadable(smiles) or "unreadable structure")
        return out
    patt = Chem.MolFromSmarts(str(entry["smarts"]))
    if patt is None:
        out.update(status="unreadable",
                   reason=f"The SMARTS for '{site}' is not valid: {entry['smarts']}")
        return out

    try:
        pos = int(entry.get("atom", 0))
    except (TypeError, ValueError):
        pos = 0
    matches = mol.GetSubstructMatches(patt)
    atoms = sorted({m[pos] for m in matches if pos < len(m)})
    out["atoms"] = atoms
    if not atoms:
        # A library may know perfectly well why: the pyox descriptors are
        # computed on an L-Ni(H)2 complex while the stored structure is the free
        # ligand, so Ni, H1 and H2 have no atom to mark. Its own note is the
        # honest answer and beats a generic one.
        out.update(status="absent", reason=(
            str(entry.get("note")) if entry.get("note") else
            f"The SMARTS for '{site}' matches nothing in this molecule, so the "
            f"descriptor's site cannot be marked on it."))
    elif len(atoms) == 1:
        out["status"] = "resolved"
    else:
        out.update(status="ambiguous", reason=(
            f"The SMARTS for '{site}' matches {len(atoms)} atoms here. All of them "
            f"are marked: choosing one would assert a convention the database has "
            f"not recorded."))
    return out


def coverage(smap: dict | None, site: str, smiles_list, library: str = "this database",
             n_examples: int = 3) -> dict:
    """How a site's SMARTS fares over many structures. Used by the CLI and the panel."""
    counts = {"resolved": 0, "ambiguous": 0, "absent": 0, "unreadable": 0, "unmapped": 0}
    examples: dict[str, list[str]] = {}
    for s in smiles_list:
        r = resolve(s, smap, site, library)
        counts[r["status"]] = counts.get(r["status"], 0) + 1
        if r["status"] != "resolved":
            ex = examples.setdefault(r["status"], [])
            if len(ex) < n_examples:
                ex.append(str(s))
    return {"site": site, "n": sum(counts.values()), "counts": counts,
            "examples": examples}
