"""Drawing ligands, so a table of SMILES can be read as chemistry.

A SMILES string is an identity key, not something a chemist reads at a glance.
Every screen that lists ligands - the uploaded table, a leaderboard, a list of
suggested candidates - is easier to check when the structure is next to the
string, because a wrong structure is obvious in a picture and invisible in text.

SVG rather than PNG: it scales in the browser, it is small enough to inline in a
JSON payload, and it stays sharp in a screenshot for a paper.
"""
from __future__ import annotations

from functools import lru_cache

from . import chem

try:
    from rdkit import Chem
    from rdkit.Chem import Draw, rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D
    RDKIT = True
except Exception:                                    # pragma: no cover
    RDKIT = False

DEFAULT_SIZE = (260, 200)

# Shown in place of a structure, so a failure is visible rather than an empty box.
_PLACEHOLDER = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">'
    '<rect width="100%" height="100%" fill="#f6f7f9" stroke="#d8dde5"/>'
    '<text x="50%" y="50%" text-anchor="middle" font-family="sans-serif" '
    'font-size="11" fill="#8a929c">{msg}</text></svg>')


def _placeholder(msg: str, size=DEFAULT_SIZE) -> str:
    return _PLACEHOLDER.format(w=size[0], h=size[1], msg=msg[:40])


@lru_cache(maxsize=4096)
def svg(smiles: str, width: int = DEFAULT_SIZE[0], height: int = DEFAULT_SIZE[1],
        highlight: str | None = None) -> str:
    """One ligand as an SVG string. Never raises - a bad structure says so.

    `highlight` is an optional SMARTS; matching atoms are shaded, which is how
    the N1/N2 convention or a substructure query is shown on the picture.
    """
    if not RDKIT:
        return _placeholder("RDKit not installed", (width, height))
    if not isinstance(smiles, str) or not smiles.strip():
        return _placeholder("no structure", (width, height))
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return _placeholder(chem.why_unreadable(smiles) or "unreadable", (width, height))

    rdDepictor.Compute2DCoords(mol)
    rdDepictor.StraightenDepiction(mol)
    atoms = []
    if highlight:
        patt = Chem.MolFromSmarts(highlight)
        if patt is not None:
            atoms = [i for match in mol.GetSubstructMatches(patt) for i in match]

    d = rdMolDraw2D.MolDraw2DSVG(width, height)
    d.drawOptions().addStereoAnnotation = True     # (R)/(S) labels: the sign of
    d.drawOptions().clearBackground = False        # ee depends on them
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol, highlightAtoms=atoms or None)
    d.FinishDrawing()
    return d.GetDrawingText()


def gallery(smiles_list, labels=None, width: int = DEFAULT_SIZE[0],
            height: int = DEFAULT_SIZE[1], limit: int = 400) -> dict:
    """Structures for a list of ligands, in the order given.

    Capped at `limit`, and the cap is reported: a silently truncated gallery
    reads as "that is all the ligands there are".
    """
    smiles_list = list(smiles_list)
    labels = list(labels) if labels is not None else [None] * len(smiles_list)
    shown = smiles_list[:limit]
    items = [{"smiles": s,
              "label": (labels[i] if i < len(labels) else None),
              "canonical": chem.canonical_smiles(s),
              "svg": svg(s, width, height)}
             for i, s in enumerate(shown)]
    return {
        "items": items,
        "n_total": len(smiles_list),
        "n_shown": len(items),
        "truncated": len(smiles_list) > len(items),
        "n_unreadable": sum(1 for it in items if it["canonical"] is None),
        "rdkit": RDKIT,
    }


def png_data_uri(smiles: str, width: int = 220, height: int = 170) -> str | None:
    """A data: URI, for embedding in a Bokeh hover tooltip or an Excel sheet."""
    if not RDKIT:
        return None
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    import base64
    import io
    rdDepictor.Compute2DCoords(mol)
    img = Draw.MolToImage(mol, size=(width, height))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
