"""Thin chemistry helpers. RDKit is used when installed; otherwise the app
still runs and falls back to plain string matching (with a visible warning).
"""
from __future__ import annotations

import re
from functools import lru_cache

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDKIT = True
    RDLogger.DisableLog("rdApp.*")
except Exception:  # pragma: no cover
    RDKIT = False

# Cheap "does this look like a SMILES?" test, used only when RDKit is absent.
_SMILES_CHARS = re.compile(r"^[A-Za-z0-9@+\-\[\]\(\)\\/%=#$:.*]+$")
_ORGANIC = re.compile(r"[CcNnOoPpSsFBrClI]")


def rdkit_available() -> bool:
    return RDKIT


@lru_cache(maxsize=100_000)
def canonical_smiles(smiles: str) -> str | None:
    """Canonical SMILES, or None if unparseable. Identity key for ligands."""
    if not isinstance(smiles, str):
        return None
    s = smiles.strip()
    if not s:
        return None
    if not RDKIT:
        return s if looks_like_smiles(s) else None
    mol = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(mol) if mol is not None else None


@lru_cache(maxsize=100_000)
def inchikey(smiles: str) -> str | None:
    if not RDKIT:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol)
    except Exception:
        return None


def looks_like_smiles(s: str) -> bool:
    if not isinstance(s, str):
        return False
    s = s.strip()
    if len(s) < 2 or " " in s:
        return False
    if RDKIT:
        return Chem.MolFromSmiles(s) is not None
    return bool(_SMILES_CHARS.match(s)) and bool(_ORGANIC.search(s))


def smiles_fraction(values) -> float:
    """Share of non-empty values that parse as SMILES. Used to find the column."""
    vals = [v for v in values if isinstance(v, str) and v.strip()]
    if not vals:
        return 0.0
    return sum(looks_like_smiles(v) for v in vals) / len(vals)


@lru_cache(maxsize=100_000)
def murcko_scaffold(smiles: str) -> str:
    """Bemis-Murcko scaffold, for scaffold-based train/test splitting."""
    if not RDKIT:
        return "no_rdkit"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "unparsed"
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or "acyclic"
    except Exception:
        return "unparsed"
