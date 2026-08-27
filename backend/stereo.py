"""Stereochemistry checks, run when the experimental table is uploaded.

The problem this exists to catch: achiral scalar descriptors are invariant under
reflection, so a ligand and its mirror image are *identical* to any model built
on them. If a dataset contains both (R,R)- and (S,S)-BiOx, they enter training
as two rows with the same descriptors and opposite answers, and the correlation
they carry cancels. Nothing downstream can see this - not a duplicate filter
(the y values differ), not a correlation filter, not cross-validation.

One operation settles it. Reflect the molecule, canonicalise, and compare:

    mirror == itself                  the ligand is achiral
    mirror is elsewhere in the table  an enantiomer pair
    mirror is absent                  nothing to do

A consistent pair is not a problem but a gift: two independent measurements of
the same |ΔΔG‡|, which after folding becomes a replicate and feeds the noise
floor in `replicates.py`.

The decision logic is deliberately separated from RDKit so it can be tested
without it, and so a future improvement in stereo perception changes one
function.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from . import chem

try:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    RDKIT = True
except Exception:                                    # pragma: no cover
    RDKIT = False

# Two aromatic rings joined by a single bond, ortho-substituted on both sides:
# the classic atropisomer geometry. RDKit's perception of axial chirality is
# weak, so molecules matching this get an abstention rather than a verdict.
#
# The bond itself is only the start. An earlier version tested nothing but
# `[a;$(a(a)a)]-[a;$(a(a)a)]`, which matches *every* biaryl single bond - every
# aromatic ring atom has two aromatic neighbours - so plain 2,2'-bipyridine and
# even biphenyl came back `undecidable`. Since bipyridine and biimidazole are two
# of BUNNY's six ligand classes, that abstention swallowed a large part of the
# library and made the achiral exclusion useless. The ortho test below is the
# part that was missing.
BIARYL_SMARTS = "[a]-[a]"

ACHIRAL = "achiral"
CHIRAL = "chiral"
UNDECIDABLE = "undecidable"


# --------------------------------------------------------------------------- #
# reflection
# --------------------------------------------------------------------------- #
def invert_tags(smiles: str) -> str:
    """Swap every @ / @@ in a SMILES string. Pure, so it can be tested alone.

    Order matters: replace the two-character token first, via a placeholder,
    or '@@' would be rewritten twice and come back unchanged.
    """
    return smiles.replace("@@", "\x00").replace("@", "@@").replace("\x00", "@")


@lru_cache(maxsize=100_000)
def mirror_smiles(smiles: str) -> str | None:
    """Canonical SMILES of the mirror image, or None if it cannot be built."""
    if not RDKIT or not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    flipped = Chem.MolFromSmiles(invert_tags(Chem.MolToSmiles(mol)))
    return Chem.MolToSmiles(flipped) if flipped is not None else None


def _ortho_is_crowded(end, other_end) -> bool:
    """Does either ortho position of this ring carry something bulkier than H?

    `end` is one atom of the candidate biaryl axis, `other_end` the atom across
    it. The ortho positions are `end`'s aromatic ring neighbours. A plain ring CH
    has two heavy neighbours; anything with three carries a substituent, or is a
    ring-fusion atom (the naphthalene case, which is what makes binaphthyls
    atropisomeric). Counting heavy neighbours therefore covers both without
    enumerating substituent types.
    """
    for ortho in end.GetNeighbors():
        if ortho.GetIdx() == other_end.GetIdx() or not ortho.GetIsAromatic():
            continue
        heavy = sum(1 for nb in ortho.GetNeighbors() if nb.GetAtomicNum() > 1)
        if heavy >= 3:
            return True
    return False


@lru_cache(maxsize=100_000)
def looks_atropisomeric(smiles: str) -> bool:
    """True only for a biaryl axis with ortho bulk on *both* rings.

    A false `undecidable` costs the user a prompt; a false `achiral` costs a
    wrong model. So this stays deliberately generous - one ortho substituent per
    ring is enough to abstain, where real atropisomerism usually needs three
    across the axis - but not so generous that unsubstituted bipyridine trips it.
    """
    if not RDKIT:
        return False
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    for bond in mol.GetBonds():
        # A single bond between two aromatic atoms. Ring-fusion bonds inside a
        # phenanthroline are aromatic, not single, so they are excluded here.
        if bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if not (a.GetIsAromatic() and b.GetIsAromatic()):
            continue
        if _ortho_is_crowded(a, b) and _ortho_is_crowded(b, a):
            return True
    return False


@lru_cache(maxsize=100_000)
def unspecified_stereo(smiles: str) -> int:
    """How many stereo elements RDKit can see but the SMILES leaves undefined."""
    if not RDKIT:
        return 0
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0
    try:
        found = Chem.FindPotentialStereo(mol)
        return sum(1 for e in found if str(e.specified) == "Unspecified")
    except Exception:
        return 0


def classify(smiles: str) -> tuple[str, str | None]:
    """(verdict, reason) for one ligand: achiral, chiral, or undecidable."""
    if not RDKIT:
        return UNDECIDABLE, ("RDKit is not installed, so stereochemistry cannot "
                             "be read. Install it (pip install rdkit) before "
                             "trusting any ee model.")
    mirror = mirror_smiles(smiles)
    if mirror is None:
        return UNDECIDABLE, "structure could not be parsed"

    canonical = Chem.MolToSmiles(Chem.MolFromSmiles(smiles))
    if mirror == canonical:
        if looks_atropisomeric(smiles):
            return UNDECIDABLE, (
                "the mirror image is identical, but this looks like a biaryl "
                "that could be atropisomeric. RDKit reads axial chirality "
                "poorly, so this cannot be called achiral with confidence.")
        return ACHIRAL, "the mirror image is the same molecule"

    n = unspecified_stereo(smiles)
    if n:
        return CHIRAL, (f"{n} stereo element(s) are left unspecified in the "
                        f"SMILES; the ligand drawn is chiral but incompletely "
                        f"defined")
    return CHIRAL, None


# --------------------------------------------------------------------------- #
# pairing
# --------------------------------------------------------------------------- #
@dataclass
class Pair:
    """One enantiomer pair found in the uploaded table."""

    ligand_a: str
    ligand_b: str
    rows_a: list[int]
    rows_b: list[int]
    outcome_a: float | None
    outcome_b: float | None
    status: str = ""                     # consistent | same_sign | magnitude
    message: str = ""

    def dict(self) -> dict:
        return {
            "ligand_a": self.ligand_a, "ligand_b": self.ligand_b,
            "rows_a": self.rows_a, "rows_b": self.rows_b,
            "outcome_a": self.outcome_a, "outcome_b": self.outcome_b,
            "status": self.status, "message": self.message,
        }


@dataclass
class Report:
    achiral: dict[str, str] = field(default_factory=dict)
    undecidable: dict[str, str] = field(default_factory=dict)
    incomplete: dict[str, str] = field(default_factory=dict)
    pairs: list[Pair] = field(default_factory=list)
    rdkit: bool = RDKIT
    # canonical key -> the string the user actually typed, so a message can
    # quote their SMILES rather than our rewritten one.
    originals: dict[str, str] = field(default_factory=dict)

    def dict(self) -> dict:
        return {
            "rdkit_available": self.rdkit,
            "achiral": self.achiral,
            "undecidable": self.undecidable,
            "incomplete_stereochemistry": self.incomplete,
            "pairs": [p.dict() for p in self.pairs],
            "n_pairs": len(self.pairs),
            "n_contradictory_pairs": sum(1 for p in self.pairs
                                         if p.status == "same_sign"),
            "originals": self.originals,
        }


def analyse(ligands: list[str], outcomes: list[float | None],
            magnitude_tolerance: float = 0.35,
            mirror_fn=None, classify_fn=None) -> Report:
    """Find achiral ligands and enantiomer pairs in one uploaded table.

    `outcomes` should be signed - ee or ΔΔG‡, either works, since only the sign
    and relative magnitude are used. `magnitude_tolerance` is the fractional
    disagreement between |outcome| of the two partners that is tolerated before
    the pair is called suspicious.

    `mirror_fn` and `classify_fn` exist so the logic can be exercised without
    RDKit; leave them alone in normal use.
    """
    mirror_fn = mirror_fn or mirror_smiles
    classify_fn = classify_fn or classify

    # Key on the canonical SMILES, not on the string as typed. `mirror_fn`
    # returns a *canonical* SMILES, so keying on the raw text meant the mirror
    # could never be found in `rows` unless the user's own SMILES happened to be
    # canonical already - and a table with no pairs found is indistinguishable
    # from a table with no pairs. That silently defeated the whole module: a
    # same-sign enantiomer pair sailed through and `fold` folded it.
    #
    # Unparseable strings fall back to themselves, so callers that inject
    # `mirror_fn`/`classify_fn` for testing can use plain labels.
    rows: dict[str, list[int]] = {}
    originals: dict[str, str] = {}
    for i, lg in enumerate(ligands):
        if isinstance(lg, str) and lg:
            key = chem.canonical_smiles(lg) or lg
            rows.setdefault(key, []).append(i)
            originals.setdefault(key, lg)

    report = Report(originals=originals)
    for lg in rows:
        verdict, reason = classify_fn(lg)
        if verdict == ACHIRAL:
            report.achiral[lg] = reason or ""
        elif verdict == UNDECIDABLE:
            report.undecidable[lg] = reason or ""
        elif reason:
            report.incomplete[lg] = reason

    def mean_outcome(idxs: list[int]) -> float | None:
        vals = [outcomes[i] for i in idxs
                if i < len(outcomes) and outcomes[i] is not None]
        return sum(vals) / len(vals) if vals else None

    seen: set[str] = set()
    for lg in sorted(rows):
        if lg in seen or lg in report.achiral:
            continue
        mirror = mirror_fn(lg)
        if not mirror or mirror == lg or mirror not in rows:
            continue
        seen.update({lg, mirror})

        a, b = mean_outcome(rows[lg]), mean_outcome(rows[mirror])
        pair = Pair(lg, mirror, rows[lg], rows[mirror], a, b)

        if a is None or b is None:
            pair.status = "consistent"
            pair.message = ("Enantiomer pair found, but at least one partner "
                            "has no measurement, so the signs cannot be checked.")
        elif a == 0 and b == 0:
            pair.status = "consistent"
            pair.message = "Enantiomer pair, both racemic."
        elif (a > 0) == (b > 0):
            pair.status = "same_sign"
            pair.message = (
                f"Enantiomer pair with the SAME sign ({a:+.3g} and {b:+.3g}). "
                f"Mirror-image ligands must give opposite senses of induction, "
                f"so either a sign was entered wrongly or the two rows do not "
                f"mean what they appear to. This blocks modelling: their "
                f"descriptors are identical, so as written they cancel.")
        else:
            denom = max(abs(a), abs(b))
            rel = abs(abs(a) - abs(b)) / denom if denom else 0.0
            if rel > magnitude_tolerance:
                pair.status = "magnitude"
                pair.message = (
                    f"Enantiomer pair with opposite signs, as expected, but "
                    f"magnitudes differ by {rel:.0%} ({a:+.3g} vs {b:+.3g}). "
                    f"Worth checking before folding them together.")
            else:
                pair.status = "consistent"
                pair.message = (
                    f"Consistent enantiomer pair ({a:+.3g} and {b:+.3g}). "
                    f"Folding them onto one configuration turns this into a "
                    f"replicate, which improves the noise-floor estimate.")
        report.pairs.append(pair)

    return report


# --------------------------------------------------------------------------- #
# folding
# --------------------------------------------------------------------------- #
def fold(ligands: list[str], outcomes: list[float | None], report: Report,
         keep: str = "first") -> dict:
    """Map each pair onto a single configuration, flipping the partner's sign.

    Returns the row-level instructions rather than a rewritten table, so the
    caller can apply them to whatever columns it holds and record exactly what
    was done. Contradictory pairs are refused, not folded.
    """
    blocked = [p for p in report.pairs if p.status == "same_sign"]
    if blocked:
        return {
            "folded": False,
            "reason": "contradictory enantiomer pairs must be fixed first",
            "blocking_pairs": [p.dict() for p in blocked],
        }

    actions, links = [], []
    for p in report.pairs:
        if p.status not in ("consistent", "magnitude"):
            continue
        target, mirror = ((p.ligand_a, p.ligand_b) if keep == "first"
                          else (p.ligand_b, p.ligand_a))
        rows_target = p.rows_a if target == p.ligand_a else p.rows_b
        rows_mirror = p.rows_b if target == p.ligand_a else p.rows_a
        for r in rows_mirror:
            actions.append({
                "row": r, "from_ligand": mirror, "to_ligand": target,
                "flip_sign": True,
                "why": "mirror image folded onto its partner; the sign of the "
                       "outcome flips with the configuration",
            })
        links.append({"ligand": target,
                      "rows": sorted(rows_target + rows_mirror),
                      "n_replicates_after_folding": len(rows_target) + len(rows_mirror)})

    return {
        "folded": True,
        "n_pairs_folded": len(links),
        "n_rows_flipped": len(actions),
        "actions": actions,
        "replicate_groups_created": links,
        "keep": keep,
    }
