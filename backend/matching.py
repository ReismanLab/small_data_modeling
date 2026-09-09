"""Why a ligand was not found, when exact matching says it is absent.

Exact canonical-SMILES matching is right for deciding identity, but unhelpful
when it fails: "this ligand has no descriptors" is the same message whether the
ligand was never computed or whether it is sitting in the library written a
slightly different way. The second case is common and each cause has a
different fix.

The search is cheap because it only runs on misses, and because molecular
formula does the filtering. Formula is *invariant* under tautomerism, under
stereochemistry, and under any rearrangement of bonds — so any near-miss of
interest shares a formula with its library entry, and the expensive
normalisations only ever run on the two or three candidates a formula lookup
returns.

Only the formula index is built over the whole library. Everything else is
computed on demand.

Causes, in the order they are tested — most likely first for a chiral ligand
library:

    stereochemistry   same constitution, different or missing stereocentres.
                      The library has (S,S) and the sheet says (R,R), or the
                      sheet has no stereo at all. Very likely here, and the
                      most consequential: it interacts with the ee sign.
    tautomer          same formula, same skeleton, a proton and a double bond
                      moved. Confirmed by RDKit's canonical tautomer.
    protonation/salt  a counterion or an added proton. Formula differs, so this
                      is caught on a neutralised, largest-fragment formula.
    coincidence       same formula, genuinely different molecule.

Nothing is ever substituted automatically. The output is a suggestion with a
named reason, for a person to accept.
"""
from __future__ import annotations

from functools import lru_cache

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    RDKIT = True
except Exception:                                     # pragma: no cover
    RDKIT = False

try:
    from rdkit.Chem.MolStandardize import rdMolStandardize
    STANDARDIZE = True
except Exception:                                     # pragma: no cover
    STANDARDIZE = False

STEREO = "stereochemistry"
TAUTOMER = "tautomer"
PROTONATION = "protonation_or_salt"
COINCIDENCE = "same_formula_different_structure"


# --------------------------------------------------------------------------- #
# keys
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=200_000)
def formula(smiles: str) -> str | None:
    """Molecular formula — the cheap, tautomer-invariant filter."""
    if not RDKIT or not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    return rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None


@lru_cache(maxsize=200_000)
def flat_key(smiles: str) -> str | None:
    """Canonical SMILES with all stereochemistry removed."""
    if not RDKIT:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    flat = Chem.Mol(mol)
    Chem.RemoveStereochemistry(flat)
    return Chem.MolToSmiles(flat)


@lru_cache(maxsize=200_000)
def tautomer_key(smiles: str) -> str | None:
    """Canonical tautomer, stereochemistry removed.

    Stereo is dropped as well because a tautomer shift can destroy or create a
    stereocentre, and we want this key to answer only "same tautomer family?".
    Slow relative to the others, which is why it runs on candidates only.
    """
    if not (RDKIT and STANDARDIZE):
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        canon = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
    except Exception:
        return None
    if canon is None:
        return None
    Chem.RemoveStereochemistry(canon)
    return Chem.MolToSmiles(canon)


@lru_cache(maxsize=200_000)
def neutral_key(smiles: str) -> str | None:
    """Largest fragment, neutralised, stereochemistry removed.

    Catches counterions and protonation-state differences, which change the
    formula and so would otherwise not even reach the candidate stage.
    """
    if not RDKIT:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        parts = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        if parts:
            mol = max(parts, key=lambda m: m.GetNumHeavyAtoms())
        if STANDARDIZE:
            mol = rdMolStandardize.Uncharger().uncharge(mol)
    except Exception:
        pass
    flat = Chem.Mol(mol)
    Chem.RemoveStereochemistry(flat)
    return Chem.MolToSmiles(flat)


def available() -> dict:
    return {"rdkit": RDKIT, "standardize": STANDARDIZE,
            "tautomer_search": RDKIT and STANDARDIZE,
            "note": ("Tautomer comparison needs rdkit.Chem.MolStandardize; "
                     "without it the stereochemistry and formula checks still "
                     "work." if RDKIT and not STANDARDIZE else "")}


# --------------------------------------------------------------------------- #
# the index
# --------------------------------------------------------------------------- #
class LibraryIndex:
    """Formula index over a descriptor library, plus lazy near-miss search."""

    def __init__(self, keys, formula_fn=None, flat_fn=None,
                 tautomer_fn=None, neutral_fn=None):
        self._formula = formula_fn or formula
        self._flat = flat_fn or flat_key
        self._tautomer = tautomer_fn or tautomer_key
        self._neutral = neutral_fn or neutral_key

        self.keys = [k for k in keys if k]
        # The only eager pass: one formula per library ligand.
        self.by_formula: dict[str, list[str]] = {}
        self.n_unformulated = 0
        for k in self.keys:
            f = self._formula(k)
            if f is None:
                self.n_unformulated += 1
                continue
            self.by_formula.setdefault(f, []).append(k)

        # Built only if a protonation-level search is actually needed.
        self._by_neutral: dict[str, list[str]] | None = None

    def __len__(self) -> int:
        return len(self.keys)

    def summary(self) -> dict:
        return {"n_ligands": len(self.keys),
                "n_distinct_formulae": len(self.by_formula),
                "n_without_formula": self.n_unformulated,
                "capability": available()}

    def _neutral_index(self) -> dict[str, list[str]]:
        if self._by_neutral is None:
            self._by_neutral = {}
            for k in self.keys:
                n = self._neutral(k)
                if n:
                    self._by_neutral.setdefault(n, []).append(k)
        return self._by_neutral

    # -- the search --------------------------------------------------------- #
    def explain_miss(self, query: str, deep: bool = True) -> dict:
        """Why `query` is absent, and what the library has instead."""
        out = {"query": query, "cause": None, "candidates": [],
               "n_formula_candidates": 0}

        f = self._formula(query)
        out["formula"] = f
        candidates = list(self.by_formula.get(f, [])) if f else []
        out["n_formula_candidates"] = len(candidates)

        if candidates:
            q_flat = self._flat(query)
            same_constitution = [c for c in candidates
                                 if q_flat and self._flat(c) == q_flat]
            if same_constitution:
                out["cause"] = STEREO
                out["candidates"] = same_constitution
                out["message"] = (
                    f"The library contains {len(same_constitution)} ligand(s) "
                    f"with the same constitution but different stereochemistry. "
                    f"Either the sheet and the library disagree about "
                    f"configuration, or one of them omits it. This matters "
                    f"twice over: descriptors are the same for both "
                    f"enantiomers, and the sign of ee depends on which one you "
                    f"actually used.")
                return out

            if deep:
                q_taut = self._tautomer(query)
                same_taut = [c for c in candidates
                             if q_taut and self._tautomer(c) == q_taut]
                if same_taut:
                    out["cause"] = TAUTOMER
                    out["candidates"] = same_taut
                    out["message"] = (
                        f"The library contains {len(same_taut)} ligand(s) that "
                        f"are the same molecule in a different tautomeric form. "
                        f"Descriptors were computed for the library's tautomer, "
                        f"which may not be the one you drew — decide which is "
                        f"the relevant form before substituting.")
                    return out

            out["cause"] = COINCIDENCE
            out["candidates"] = candidates[:10]
            out["message"] = (
                f"{len(candidates)} library ligand(s) share this molecular "
                f"formula but are different molecules. Probably a coincidence "
                f"rather than a near miss.")
            return out

        # No formula candidates: the H count differs, so look at a neutralised,
        # desalted form. This is the salt and protonation case.
        if deep:
            q_neutral = self._neutral(query)
            hits = self._neutral_index().get(q_neutral, []) if q_neutral else []
            if hits:
                out["cause"] = PROTONATION
                out["candidates"] = hits
                out["message"] = (
                    f"No formula match, but {len(hits)} library ligand(s) match "
                    f"once counterions are removed and charges neutralised. The "
                    f"sheet and the library disagree about salt form or "
                    f"protonation state.")
                return out

        out["message"] = ("Nothing in the library shares this formula, or "
                          "matches it as a salt or tautomer. This ligand looks "
                          "genuinely absent and needs computing.")
        return out

    def explain_misses(self, queries, deep: bool = True,
                       limit: int | None = 200) -> dict:
        """Diagnose a batch of misses, grouped by cause."""
        results = [self.explain_miss(q, deep) for q in list(queries)[:limit or None]]
        by_cause: dict[str, list[dict]] = {}
        for r in results:
            by_cause.setdefault(r["cause"] or "absent", []).append(r)

        recoverable = sum(len(by_cause.get(c, []))
                          for c in (STEREO, TAUTOMER, PROTONATION))
        return {
            "n_examined": len(results),
            "n_recoverable": recoverable,
            "n_genuinely_absent": len(by_cause.get("absent", [])),
            "by_cause": {c: [{k: v for k, v in r.items() if k != "query"}
                             | {"query": r["query"]} for r in rs]
                         for c, rs in by_cause.items()},
            "counts": {c: len(rs) for c, rs in by_cause.items()},
            "capability": available(),
            "advice": (
                f"{recoverable} of {len(results)} ligand(s) reported as absent "
                f"are probably present in a different form. Review them before "
                f"requesting new calculations — recomputing a ligand you "
                f"already have is the expensive mistake here."
                if recoverable else
                "None of the missing ligands appear to be present in another "
                "form; they need computing."),
        }


def diagnose(missing, library_keys, deep: bool = True) -> dict:
    """One-shot convenience: index the library and explain the misses."""
    if not RDKIT:
        return {"n_examined": 0, "capability": available(),
                "advice": "Near-miss diagnosis needs RDKit."}
    index = LibraryIndex(library_keys)
    return {**index.explain_misses(missing, deep), "library": index.summary()}
