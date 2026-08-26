"""Chemistry helpers, and the one identity key the whole pipeline depends on.

Every ligand in this project is identified by its RDKit canonical SMILES.
Descriptor lookup, coverage checks, replicate grouping, split grouping and
enantiomer detection all key on it, so if canonicalisation is wrong or absent,
everything downstream is wrong in a way that looks like a data problem rather
than a tooling problem: a ligand written `C1=CC=CN=C1` in one file and
`c1ccncc1` in another is the same pyridine, and text comparison says it is not.

So there is no silent text-matching fallback. Without RDKit, `canonical_smiles`
returns None and the identity-critical paths refuse to run. `looks_like_smiles`
stays heuristic, because guessing *which column* holds structures is a different
and much more forgiving job than deciding whether two structures are the same.

What canonicalisation does and does not unify:

    unifies      atom ordering, ring-closure numbering, aromatic notation
                 (Kekulé vs lowercase), branch order
    keeps        stereochemistry — necessary here, since (R,R) and (S,S) must
                 stay distinct for the enantiomer check in stereo.py
    does NOT     tautomers, protonation state, salts and counterions. A ligand
                 recorded as an HCl salt will not match its free base; see
                 `fragment_report`.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache

try:
    from rdkit import Chem, RDLogger
    from rdkit import __version__ as RDKIT_VERSION
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDKIT = True
    RDLogger.DisableLog("rdApp.*")
except Exception:  # pragma: no cover
    RDKIT = False
    RDKIT_VERSION = "absent"

# Cheap "does this look like a SMILES?" test. Used for column detection only,
# never for deciding whether two structures are the same.
_SMILES_CHARS = re.compile(r"^[A-Za-z0-9@+\-\[\]\(\)\\/%=#$:.*]+$")
_ORGANIC = re.compile(r"[CcNnOoPpSsFBrClI]")

# Escape hatch for demos and for exercising the non-chemistry code paths in an
# environment without RDKit. Keys become "text:<smiles>" so that a degraded key
# can never be mistaken for a canonical one, or quietly persist into a saved
# model or a descriptor batch.
TEXT_MATCHING_ENV = "NN_ALLOW_TEXT_MATCHING"
TEXT_PREFIX = "text:"


def rdkit_available() -> bool:
    return RDKIT


def text_matching_allowed() -> bool:
    return os.environ.get(TEXT_MATCHING_ENV, "").strip() not in ("", "0", "false")


def matching_available() -> bool:
    """Can two structures be compared reliably?"""
    return RDKIT


def require_matching(operation: str = "this operation") -> None:
    """Refuse an identity-critical operation when matching is unreliable.

    Called by descriptor lookup, coverage and the descriptor stores. A coverage
    report produced by text comparison is worse than no report, because it looks
    like an answer.
    """
    if RDKIT:
        return
    if text_matching_allowed():
        return
    raise RuntimeError(
        f"{operation} needs RDKit, because ligands are identified by canonical "
        f"SMILES and without it two spellings of the same molecule will not "
        f"match. Install it with `pip install rdkit`. To run anyway with "
        f"degraded text matching — only sensible for a demo — set "
        f"{TEXT_MATCHING_ENV}=1; keys are then prefixed '{TEXT_PREFIX}' so the "
        f"degradation stays visible.")


def fingerprint() -> dict:
    """What produced the identity keys, for the run manifest.

    The RDKit version belongs in every cache key that stores canonicalised
    keys: RDKit's canonical output has changed between releases, so a cached
    table built under one version can silently stop matching freshly
    canonicalised queries under another.
    """
    return {"rdkit": RDKIT_VERSION, "matching": "canonical_smiles",
            "degraded_text_matching": bool(not RDKIT and text_matching_allowed())}


@lru_cache(maxsize=100_000)
def canonical_smiles(smiles: str) -> str | None:
    """The identity key: RDKit canonical SMILES, or None.

    Stereochemistry is retained (RDKit's default), which the enantiomer check
    relies on. Returns None for anything unparseable, and None without RDKit
    unless text matching has been explicitly enabled.
    """
    if not isinstance(smiles, str):
        return None
    s = smiles.strip()
    if not s:
        return None
    if not RDKIT:
        if text_matching_allowed() and looks_like_smiles(s):
            return TEXT_PREFIX + s
        return None
    mol = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(mol) if mol is not None else None


def is_degraded_key(key: str) -> bool:
    return isinstance(key, str) and key.startswith(TEXT_PREFIX)


@lru_cache(maxsize=100_000)
def fragments(smiles: str) -> int:
    """How many disconnected fragments a SMILES describes."""
    if not RDKIT:
        return 1 + str(smiles).count(".")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0
    return len(Chem.GetMolFrags(mol))


@lru_cache(maxsize=100_000)
def largest_fragment(smiles: str) -> str | None:
    """Canonical SMILES of the biggest fragment — strips counterions.

    Not applied automatically: removing a fragment changes what the row means,
    and doing it silently is exactly the sort of thing that makes a dataset
    untraceable. Offered so that a salt/free-base mismatch can be fixed
    deliberately and recorded.
    """
    if not RDKIT:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    parts = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if not parts:
        return None
    biggest = max(parts, key=lambda m: m.GetNumHeavyAtoms())
    return Chem.MolToSmiles(biggest)


@lru_cache(maxsize=100_000)
def why_unreadable(smiles: str) -> str:
    """Why RDKit rejected a SMILES, in terms a chemist can act on.

    Distinguishing a syntax error from a valence error matters: the first is a
    typo, the second is usually a real drawing mistake.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return "blank"
    if not RDKIT:
        return "RDKit not installed, so the structure could not be read"
    s = smiles.strip()
    if Chem.MolFromSmiles(s) is not None:
        return ""
    try:
        loose = Chem.MolFromSmiles(s, sanitize=False)
    except Exception:
        loose = None
    if loose is not None:
        return ("the SMILES parses but fails sanitisation — usually an "
                "impossible valence or an aromatic ring that cannot be "
                "kekulised")
    return "the SMILES could not be parsed at all — likely a typo or truncation"


def validate_smiles_column(values, label: str = "ligand") -> dict:
    """Check a column of SMILES: what is unreadable, and what collides.

    Used for both the uploaded experimental table and every descriptor file,
    because a descriptor row whose SMILES cannot be read does not merely
    disappear — the ligand it described is later reported as absent from the
    library, which looks like missing data rather than a broken row.

    Duplicates are reported too. Two spellings of one molecule collapsing to a
    single key is normally fine, but if their descriptor values differ, one of
    them is being silently discarded.
    """
    raw = list(values)
    canonical: list[str | None] = []
    unreadable: list[dict] = []
    by_key: dict[str, list[int]] = {}

    for i, v in enumerate(raw):
        key = canonical_smiles(v) if isinstance(v, str) else None
        canonical.append(key)
        if key is None:
            unreadable.append({"row": i, "value": (str(v)[:120] if v is not None
                                                   else None),
                               "reason": why_unreadable(v) or "unknown"})
        else:
            by_key.setdefault(key, []).append(i)

    duplicates = {k: rows for k, rows in by_key.items() if len(rows) > 1}
    return {
        "column": label,
        "n_rows": len(raw),
        "n_readable": sum(1 for c in canonical if c is not None),
        "n_unreadable": len(unreadable),
        "n_unique": len(by_key),
        "unreadable": unreadable[:100],
        "duplicates": {k: v for k, v in list(duplicates.items())[:50]},
        "n_duplicated_keys": len(duplicates),
        "canonical": canonical,
        "rdkit": RDKIT_VERSION,
    }


def duplicate_conflicts(report: dict, frame, columns) -> dict:
    """Of the duplicated structures, which carry disagreeing descriptor values.

    A genuine conflict: the same ligand appearing twice with different numbers
    means one set is about to be discarded by whichever row happens to come
    first.
    """
    import numpy as np

    conflicts = {}
    for key, rows in (report.get("duplicates") or {}).items():
        block = frame.iloc[rows][list(columns)].to_numpy(dtype=float)
        if len(block) < 2:
            continue
        spread = np.nanmax(block, axis=0) - np.nanmin(block, axis=0)
        differing = [c for c, s in zip(columns, spread)
                     if np.isfinite(s) and s > 1e-9]
        if differing:
            conflicts[key] = {"rows": rows, "n_columns_differing": len(differing),
                              "examples": differing[:8]}
    return {
        "n_conflicting": len(conflicts),
        "conflicts": dict(list(conflicts.items())[:25]),
        "advice": ("The same structure appears more than once with different "
                   "descriptor values. Only the first row is kept, so the "
                   "others are being discarded silently — decide which is "
                   "correct and remove the rest." if conflicts else
                   "Duplicated structures carry identical values, so collapsing "
                   "them loses nothing."),
    }


def fragment_report(smiles_list) -> dict:
    """Multi-fragment entries, the most likely cause of a silent match failure.

    A ligand recorded as its hydrochloride will not match the free base in the
    descriptor library, and the coverage check will simply call it absent.
    """
    multi = {}
    for s in smiles_list:
        if not isinstance(s, str) or not s.strip():
            continue
        n = fragments(s)
        if n > 1:
            multi[s] = {"n_fragments": n, "largest": largest_fragment(s)}
    return {
        "n_multi_fragment": len(multi),
        "entries": dict(list(multi.items())[:50]),
        "advice": ("These describe more than one disconnected species — usually "
                   "a salt or a counterion. The descriptor library almost "
                   "certainly stores the free ligand, so these will be reported "
                   "as absent. Use largest_fragment() to strip them, and record "
                   "that you did." if multi else "No multi-fragment entries."),
    }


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
