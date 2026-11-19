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
    from rdkit.Chem import Draw, rdDepictor, rdFMCS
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


# --------------------------------------------------------------------------- #
# the common core, and drawing every molecule in its frame
# --------------------------------------------------------------------------- #
# Highlight colour for a resolved site, and the paler one for an ambiguous
# match. Two colours rather than one, because "we are not sure which of these"
# must not look like "it is all of these".
_SITE_COLOUR = (0.85, 0.33, 0.20)
_AMBIGUOUS_COLOUR = (0.95, 0.74, 0.52)
_CORE_COLOUR = (0.62, 0.74, 0.88)



def common_core(smiles_list, timeout_s: int = 10) -> dict:
    """The maximum common substructure of a set of molecules.

    The answer to "what do the molecules this model was fitted on have in
    common", and the frame every picture is drawn in, so a site sits in the same
    place on every card. Molecules that do not match the core are **listed**:
    an MCS quietly computed over a subset describes a different set from the one
    the model was fitted on.
    """
    out = {"smarts": None, "n_atoms": 0, "n_molecules": 0, "n_matched": 0,
           "unmatched": [], "note": None}
    if not RDKIT:
        out["note"] = "RDKit is not installed, so no common core could be computed."
        return out
    mols, unreadable = [], []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        (mols.append(m) if m is not None else unreadable.append(str(s)))
    out["n_molecules"] = len(mols)
    if len(mols) < 2:
        out["note"] = "A common core needs at least two readable structures."
        return out
    res = rdFMCS.FindMCS(mols, timeout=timeout_s, ringMatchesRingOnly=True,
                         completeRingsOnly=True,
                         atomCompare=rdFMCS.AtomCompare.CompareElements,
                         bondCompare=rdFMCS.BondCompare.CompareOrder)
    if res.canceled:
        out["note"] = (f"The common-core search hit its {timeout_s} s limit, so this "
                       f"is the best core found in that time, not provably the "
                       f"largest.")
    if not res.smartsString:
        # Deliberately not relaxed to "shared by most of them": rdFMCS's own
        # `threshold` stops at the first substructure meeting it rather than
        # maximising, and on a set with one unrelated molecule it returned a
        # single carbon - a one-atom "common core" drawn beside a gallery would
        # read as a finding. Saying there is none is the honest answer.
        out["note"] = "These molecules have no substructure in common."
        return out
    patt = Chem.MolFromSmarts(res.smartsString)
    matched = sum(1 for m in mols if patt is not None and m.HasSubstructMatch(patt))
    out.update(smarts=res.smartsString, n_atoms=int(res.numAtoms),
               n_matched=matched,
               unmatched=[Chem.MolToSmiles(m) for m in mols
                          if patt is not None and not m.HasSubstructMatch(patt)] + unreadable)
    return out


@lru_cache(maxsize=512)
def _core_template(smarts: str):
    """A 2D-embedded molecule from a SMARTS, used to orient every depiction."""
    patt = Chem.MolFromSmarts(smarts)
    if patt is None:
        return None
    try:
        rdDepictor.Compute2DCoords(patt)
    except Exception:                                # pragma: no cover
        return None
    return patt


def svg_atoms(smiles: str, atoms=(), width: int = DEFAULT_SIZE[0],
              height: int = DEFAULT_SIZE[1], *, ambiguous: bool = False,
              core_smarts: str | None = None, legend: str | None = None) -> str:
    """One structure with given atom **indices** highlighted. Never raises.

    `svg` highlights by SMARTS; this one takes the indices `sites.resolve`
    returns, so the convention the library recorded is what gets marked.
    `core_smarts` orients the drawing on the common core, which is what makes a
    gallery comparable - without it RDKit lays each molecule out on its own and
    the same site appears in a different corner of every card.
    """
    if not RDKIT:
        return _placeholder("RDKit not installed", (width, height))
    if not isinstance(smiles, str) or not smiles.strip():
        return _placeholder("no structure", (width, height))
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return _placeholder(chem.why_unreadable(smiles) or "unreadable", (width, height))

    aligned = False
    if core_smarts:
        tmpl = _core_template(core_smarts)
        if tmpl is not None and mol.HasSubstructMatch(tmpl):
            try:
                rdDepictor.GenerateDepictionMatching2DStructure(mol, tmpl)
                aligned = True
            except Exception:                        # pragma: no cover
                aligned = False
    if not aligned:
        rdDepictor.Compute2DCoords(mol)
        rdDepictor.StraightenDepiction(mol)

    site_atoms = [int(i) for i in atoms if 0 <= int(i) < mol.GetNumAtoms()]
    colour = _AMBIGUOUS_COLOUR if ambiguous else _SITE_COLOUR
    colours = {i: colour for i in site_atoms}
    highlight = list(site_atoms)
    if core_smarts:
        tmpl = _core_template(core_smarts)
        if tmpl is not None:
            for match in mol.GetSubstructMatches(tmpl):
                for i in match:
                    if i not in colours:
                        colours[i] = _CORE_COLOUR
                        highlight.append(i)
                break        # one occurrence of the core is the frame

    d = rdMolDraw2D.MolDraw2DSVG(width, height)
    d.drawOptions().addStereoAnnotation = True
    d.drawOptions().clearBackground = False
    if legend:
        d.drawOptions().legendFontSize = 13
    rdMolDraw2D.PrepareAndDrawMolecule(
        d, mol, legend=legend or "",
        highlightAtoms=highlight or None,
        highlightAtomColors=colours or None)
    d.FinishDrawing()
    return d.GetDrawingText()


def svg_smarts(smarts: str, width: int = 320, height: int = 240) -> str:
    """A SMARTS pattern drawn as a structure. Never raises.

    `svg` reads SMILES; a maximum common substructure comes back as SMARTS and
    `MolFromSmiles` returns None for it, which would have drawn the common core
    as an "unreadable structure" box.
    """
    if not RDKIT:
        return _placeholder("RDKit not installed", (width, height))
    patt = Chem.MolFromSmarts(str(smarts)) if smarts else None
    if patt is None:
        return _placeholder("core not drawable", (width, height))
    try:
        rdDepictor.Compute2DCoords(patt)
        d = rdMolDraw2D.MolDraw2DSVG(width, height)
        d.drawOptions().clearBackground = False
        d.DrawMolecule(patt)
        d.FinishDrawing()
        return d.GetDrawingText()
    except Exception:                                # pragma: no cover
        return _placeholder("core not drawable", (width, height))


# Below this many atoms a shared fragment says nothing about a library (BUNNY's
# 1062 ligands share none at all), so nothing is drawn and the note says so.
LIBRARY_CORE_MIN_ATOMS = 4

# Label for a core position whose element differs between molecules - the
# pipeline specs' own word for it (BnCl's `A1`/`A2`: "C or N").
VARIABLE_ATOM_LABEL = "A"


def _labelled(m):
    """A copy whose isotopes encode how atoms are compared: aromatic atoms by
    aromaticity alone (a pyridine N and a benzene CH are the same ring
    position), every other atom by its element."""
    m = Chem.Mol(m)
    for a in m.GetAtoms():
        a.SetIsotope(1 if a.GetIsAromatic() else 10 + a.GetAtomicNum())
    return m


def _whole_aromatic_rings(m, match) -> bool:
    """Every aromatic atom of the match lies in an aromatic ring wholly inside
    it - a strip of a pyridine drawn on its own reads as a diene."""
    inside = set(match)
    rings = [set(r) for r in m.GetRingInfo().AtomRings()
             if all(m.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    return all(any(i in r and r <= inside for r in rings)
               for i in inside if m.GetAtomWithIdx(i).GetIsAromatic())


def library_core(smiles_list, width: int = 200, height: int = 130,
                 timeout_s: int = 5) -> dict:
    """The fragment EVERY molecule of a descriptor library shares, as one drawing.

    Never the most common fragment: a scaffold carried by 20 of 56 molecules
    describes a subset, and drawn beside the library it reads as the library.

    Two comparison rules make the answer the chemist's one rather than RDKit's
    default. Aromatic positions match by aromaticity alone, because a library
    of benzyl chlorides on pyridines, pyrimidines and quinolines shares the
    ring even though no ring position is the same element everywhere -
    compared by element, BnCl's core was the chlorine alone. Every other atom
    matches by element, and bonds by order. Rings may be cut, since BnCl's
    C1-C3 bond is a chain in most molecules and a ring bond in the fused ones;
    an aromatic ring may not, and a cut one falls back to whole rings only. A
    position whose element varies is drawn as `A`, and `variable` names the
    elements it stands for.
    """
    out = {"n_atoms": 0, "n_molecules": 0, "svg": None, "note": None,
           "variable": {}}
    if not RDKIT:
        out["note"] = "RDKit is not installed, so no shared fragment could be drawn."
        return out
    mols = [m for m in (Chem.MolFromSmiles(x) if isinstance(x, str) else None
                        for x in smiles_list) if m is not None]
    out["n_molecules"] = len(mols)
    if len(mols) < 2:
        out["note"] = "A shared fragment needs at least two readable structures."
        return out
    lab = [_labelled(m) for m in mols]

    def search(complete):
        res = rdFMCS.FindMCS(lab, timeout=timeout_s, ringMatchesRingOnly=False,
                             completeRingsOnly=complete,
                             atomCompare=rdFMCS.AtomCompare.CompareIsotopes,
                             bondCompare=rdFMCS.BondCompare.CompareOrder)
        patt = Chem.MolFromSmarts(res.smartsString) if res.smartsString else None
        matches = [m.GetSubstructMatch(patt) for m in lab] if patt is not None else []
        return res, matches

    res, matches = search(False)
    if matches and not all(_whole_aromatic_rings(m, t)
                           for m, t in zip(mols, matches) if t):
        res, matches = search(True)
    n = int(res.numAtoms) if matches else 0
    if n < LIBRARY_CORE_MIN_ATOMS or not all(matches):
        out["note"] = (f"These {len(mols)} molecules share no fragment of "
                       f"{LIBRARY_CORE_MIN_ATOMS} or more atoms.")
        return out
    if res.canceled:
        out["note"] = (f"The search hit its {timeout_s} s limit, so this is the "
                       f"largest shared fragment found in that time.")
    # Which core positions change element from one molecule to another.
    varies = {}
    for j in range(n):
        els = {mols[k].GetAtomWithIdx(t[j]).GetSymbol() for k, t in enumerate(matches)}
        if len(els) > 1:
            varies[matches[0][j]] = els
    # Hydrogens: the fewest any molecule carries at that position, so an NH
    # that is N-substituted elsewhere in the library is drawn as a bare N, and
    # a neighbour cut away is never filled in with hydrogen.
    frag = Chem.RWMol(mols[0])
    for j, i in enumerate(matches[0]):
        a = frag.GetAtomWithIdx(i)
        a.SetNumExplicitHs(min(mols[k].GetAtomWithIdx(t[j]).GetTotalNumHs()
                               for k, t in enumerate(matches)))
        a.SetNoImplicit(True)
    for i in varies:
        a = frag.GetAtomWithIdx(i)
        a.SetAtomicNum(0)
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(0)
        a.SetFormalCharge(0)
        a.SetProp("atomLabel", VARIABLE_ATOM_LABEL)
    for i in sorted(set(range(frag.GetNumAtoms())) - set(matches[0]), reverse=True):
        frag.RemoveAtom(i)
    frag = frag.GetMol()
    out["n_atoms"] = n
    out["variable"] = ({VARIABLE_ATOM_LABEL: sorted(set().union(*varies.values()))}
                       if varies else {})
    out["svg"] = _draw_fragment(frag, width, height)
    return out


def _draw_fragment(frag, width: int, height: int) -> str:
    """A shared fragment drawn as a molecule, its variable positions as `A`."""
    try:
        frag.UpdatePropertyCache(strict=False)
        rdDepictor.Compute2DCoords(frag)
        try:
            Chem.Kekulize(frag)
        except Exception:                            # noqa: BLE001
            pass
        d = rdMolDraw2D.MolDraw2DSVG(width, height)
        d.drawOptions().clearBackground = False
        d.drawOptions().prepareMolsBeforeDrawing = False
        d.DrawMolecule(frag)
        d.FinishDrawing()
        return d.GetDrawingText()
    except Exception:                                # pragma: no cover
        return _placeholder("fragment not drawable", (width, height))
