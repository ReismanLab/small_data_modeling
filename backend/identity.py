"""How a ligand is identified, when a SMILES is not available.

`CLAUDE.md` says it plainly: **ligand identity is the RDKit canonical SMILES**,
and everything keys on it - descriptor lookup, coverage, replicate grouping,
split grouping, enantiomer detection. That is the right default and it stays the
default. There is deliberately no text-matching *fallback*, because `c1ccncc1`
and `C1=CC=CN=C1` are the same pyridine and text comparison says otherwise,
which presents as "ligand missing from the library" rather than as a broken tool.

But a fallback and a **declared alternative** are different things. Every one of
the fourteen ROBERT and Chem. Sci. benchmark datasets keys on an identifier and
carries no structure column at all - `TPMANMe2`, `L9`, `R118`, `Rh19`,
`01_Zr`, `Ac13-N16`. There is no SMILES to canonicalise, so the choice is not
"structures or text", it is "text or nothing". This module makes that choice
explicit, records it, and refuses the operations that need a structure instead of
degrading them silently.

**The load-bearing property is that one function computes the key on both
sides.** The experimental table and the descriptor database are joined on it, so
if the table normalised `" L9 "` to `l9` and the store normalised it to `L9`, the
join finds nothing and the app reports every ligand as absent - the exact failure
mode the no-text-matching rule exists to prevent, reintroduced from the other
direction. `key()` is therefore the only way either side may compute it, and
`test_one_function_computes_the_identity_key_on_both_sides` asserts that.

**What a name key costs, named rather than discovered.** Each of these needs a
structure, so under `name` it is refused or skipped, and `CAPABILITIES` is what
the interface reads to say so:

- enantiomer folding in descriptor lookup (needs `mirror_smiles`)
- the scaffold split (needs a Murcko scaffold)
- drawing the structure
- the stereochemistry checks, including invariant 6 - an enantiomer pair with
  the same-sign outcome can no longer be detected, so a corrupted pair would go
  through
- tautomer, salt and protonation diagnosis

A name key is also **exact after normalisation and nothing more**: it will not
match `L9` to `L-9`, and it cannot tell you that it failed to. That is the honest
limit of identifying a molecule by what someone typed.
"""
from __future__ import annotations

import unicodedata

from . import chem

# The identity modes, and what each can support. `CAPABILITIES` is read by the
# interface and by the guards below rather than being re-listed at each site,
# because a capability list duplicated at seven call sites is a capability list
# that will disagree with itself.
KINDS: dict[str, dict] = {
    "smiles": {
        "label": "Structure (SMILES)",
        "description": "The default and the one to use whenever structures are "
                       "available. Ligands are identified by their RDKit "
                       "canonical SMILES, so two spellings of the same molecule "
                       "are one ligand and the chemistry-aware features all work.",
        "needs_rdkit": True,
        "capabilities": ("fold_enantiomers", "scaffold_split", "draw_structure",
                         "stereo_checks", "fragment_diagnosis"),
    },
    "name": {
        "label": "Identifier or name (exact text)",
        "description": "For tables that carry no structure column - the ROBERT "
                       "and Chem. Sci. benchmark sets are all like this. Ligands "
                       "are matched on the identifier exactly, after trimming "
                       "whitespace and normalising unicode. Nothing chemical can "
                       "be inferred from a name, so enantiomer folding, the "
                       "scaffold split, structure drawing and the stereochemistry "
                       "checks are all unavailable.",
        "needs_rdkit": False,
        "capabilities": (),
    },
    # A row described by SEVERAL input columns - a ligand AND a base AND a solvent
    # AND a temperature. Its key is composed by `ingest.reaction_keys` from the
    # per-column keys, so there is no single cell to key on and `key()` refuses.
    # Deliberately not folded into `name`: `describe("name")` tells a user that
    # their table "carries no structure column", which is the wrong cause for a
    # table with three SMILES columns. The per-column features (a library lookup
    # on the ligand column, with enantiomer folding) still work - they key each
    # column's own cells - but everything that needs the ROW to be one molecule
    # does not.
    "reaction": {
        "label": "Reaction (several input columns)",
        "description": "The row is a reaction described by more than one input "
                       "column, so it is identified by the combination of its "
                       "inputs (or by a reaction-id column). Each structure "
                       "column is still a molecule and can be looked up in a "
                       "descriptor database on its own; what is unavailable is "
                       "everything that treats the whole row as one molecule.",
        "needs_rdkit": False,
        "capabilities": (),
    },
}

DEFAULT_KIND = "smiles"

# Why each capability needs a structure, phrased for the person who ticked the
# box and is now being told they cannot have it.
WHY_UNAVAILABLE = {
    "fold_enantiomers":
        "Folding a ligand onto its mirror image needs the structure - the "
        "descriptors are looked up for whichever enantiomer the library stores. "
        "With an identifier there is nothing to reflect, so a ligand recorded as "
        "(S,S) will simply not match an (R,R) library entry.",
    "scaffold_split":
        "The scaffold split groups ligands by their Bemis-Murcko scaffold, which "
        "is computed from the structure. Use a random, y-equidistant or "
        "Kennard-Stone split instead.",
    "draw_structure":
        "There is no structure to draw from an identifier.",
    "stereo_checks":
        "The stereochemistry checks - including the one that blocks a run when an "
        "enantiomer pair carries the same-sign outcome - compare mirror images, "
        "which needs the structure. With identifiers a corrupted pair cannot be "
        "detected, so check the sign convention yourself.",
    "fragment_diagnosis":
        "Diagnosing a salt, a tautomer or a protonation-state mismatch needs the "
        "structure. With identifiers, a ligand written two ways is two ligands.",
}


def clean_kind(value) -> str:
    """The identity mode, refusing an unknown name rather than defaulting to one.

    Defaulting silently would be the worse failure here: a table keyed on names
    read as SMILES reports every ligand as unreadable, and a table of SMILES read
    as names splits one ligand written two ways into two.
    """
    if value in (None, "", "auto"):
        return DEFAULT_KIND
    k = str(value).strip().lower()
    if k not in KINDS:
        raise ValueError(
            f"Unknown identity mode '{value}'. Choose one of "
            f"{', '.join(KINDS)}.")
    return k


def supports(kind: str, capability: str) -> bool:
    """Can this identity mode do this? The single source for every guard."""
    return capability in KINDS[clean_kind(kind)]["capabilities"]


def require(kind: str, capability: str, what: str) -> None:
    """Refuse, naming the cause and the fix - the working convention here.

    Used where the alternative is a plausible-looking wrong answer rather than an
    obviously missing one.
    """
    if not supports(kind, capability):
        raise ValueError(
            f"{what} is not available when rows are identified by "
            f"{KINDS[clean_kind(kind)]['label'].lower()}. "
            f"{WHY_UNAVAILABLE.get(capability, '')}")


def normalise_name(value) -> str | None:
    """An identifier reduced to its comparable form. `None` if there is nothing left.

    Deliberately conservative - four things and no more, each because it is a
    difference in *transcription* rather than in the thing named:

    - **NFKC unicode normalisation**, which also strips the byte-order mark. Six
      of the benchmark CSVs have a BOM welded to their first header cell
      (`\\ufeffLabel`, `\\ufeffid`), and a BOM in a key matches nothing.
    - **Leading and trailing whitespace**, the commonest spreadsheet artefact.
    - **Internal whitespace runs collapsed to one space**, so `Rh 19` and
      `Rh  19` agree.
    - **Case folded**, so `L9` and `l9` are one ligand. This is the only rule that
      could in principle merge two genuinely different labels; `collisions()`
      exists to report it when it happens rather than leaving it to be discovered
      as a wrong replicate count.

    Note what is NOT done: no punctuation stripping, so `L9` and `L-9` stay
    distinct. Guessing that a hyphen is noise would be text-matching chemistry by
    another route, and the whole reason SMILES are the default is that we do not
    do that.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        # a spreadsheet identifier is very often read as a number: 1, 2, 3...
        if isinstance(value, float) and value != value:      # NaN
            return None
        value = f"{value:g}" if isinstance(value, float) else str(value)
    s = unicodedata.normalize("NFKC", value).replace("﻿", "")
    s = " ".join(s.split())
    return s.casefold() or None


def key(value, kind: str = DEFAULT_KIND) -> str | None:
    """The identity key for one cell. The ONLY way either side may compute it.

    The experimental table and the descriptor store are joined on this, so both
    must call this function. Two normalisations that differ by a `strip()` join to
    nothing and present as "every ligand is missing from the library".
    """
    k = clean_kind(kind)
    if k == "reaction":
        raise ValueError(
            "A reaction key is composed from several columns by "
            "ingest.reaction_keys, not computed from one cell. Key each input "
            "column with its own identity ('smiles' or 'name') instead.")
    if k == "smiles":
        return chem.canonical_smiles(value) if isinstance(value, str) else None
    return normalise_name(value)


def collisions(values, kind: str = DEFAULT_KIND) -> dict:
    """Distinct inputs that normalise to the same key.

    Under `smiles` this is the *point* - two spellings of one pyridine should
    collide, and reporting it would be noise. Under `name` it is worth surfacing,
    because case folding is the one rule that can merge labels a chemist meant to
    keep apart, and the symptom otherwise is a replicate count nobody ordered.
    """
    if clean_kind(kind) != "name":
        return {"checked": False, "reason": "collisions are expected under SMILES "
                                            "identity and are the intended effect"}
    seen: dict[str, set] = {}
    for v in values:
        k = key(v, "name")
        if k is None:
            continue
        seen.setdefault(k, set()).add(str(v))
    merged = {k: sorted(vs) for k, vs in seen.items() if len(vs) > 1}
    return {
        "checked": True,
        "n_keys": len(seen),
        "n_merged": len(merged),
        "merged": dict(sorted(merged.items())[:50]),
        "note": (None if not merged else
                 f"{len(merged)} identifier(s) differ only by case or spacing and "
                 f"are treated as one ligand, so their rows are replicates. If "
                 f"they are different ligands, make the labels differ by more "
                 f"than that."),
    }


def describe(kind: str) -> dict:
    """What this mode is and what it cannot do - for the interface and the manifest."""
    k = clean_kind(kind)
    spec = KINDS[k]
    missing = [c for c in KINDS["smiles"]["capabilities"]
               if c not in spec["capabilities"]]
    return {
        "kind": k,
        "label": spec["label"],
        "description": spec["description"],
        "capabilities": list(spec["capabilities"]),
        "unavailable": [{"capability": c, "why": WHY_UNAVAILABLE[c]}
                        for c in missing],
        "exact_text_only": k == "name",
    }
