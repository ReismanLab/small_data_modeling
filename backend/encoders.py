"""How one column of the uploaded table becomes descriptors.

The app modelled one molecule per row: every descriptor was looked up by a single
ligand identity. A reaction depends on a ligand *and* a base *and* a solvent *and*
a temperature, so the chemist has to be able to say, per column, what it means.

Four answers, one per column:

- **numeric** - the column already holds numbers. Today's only behaviour.
- **library** - join the column's values to an installed descriptor database by
  ligand identity. The `amine` column of a Buchwald-Hartwig table joins to the
  amines library; `aryl halide` joins to the aryl bromides one.
- **one_hot** - one indicator per level, for a genuine category. The BUNNY SI
  found `type_pyox` alone reached Q²_test = 0.663, so this is not a fallback.
- **ordinal** - a stated level-to-number map, and **only** when the chemist
  states the order. Inferring one from sort order would assert that
  toluene < THF < water, which is a chemical claim invented by a sort.

Plus **drop**, recorded, so a column left out is a decision rather than an
oversight.

Three things here were measured rather than reasoned about, and each fixed a
design that looked fine:

1. **Full dummies plus an intercept are rank-deficient**, and no correlation
   filter catches it. The pairwise r between k dummies is -1/(k-1): -0.50 at
   k = 3, -0.20 at k = 6, **-0.09 at k = 12** - far below every threshold in
   `workflows.PREPROCESSING`, and `standard` and `strict_pruning` both kept all
   three of three in a test. So a reference level is held out, always.
2. **The reference must be the most frequent level.** `pd.get_dummies(
   drop_first=True)` drops alphabetically, which on a real table made a
   2-of-20 singleton the reference - every other coefficient then measured
   against two observations.
3. **A hold-out-only level is already neutralised.** All five preprocessing
   recipes begin with `drop_constant`, which removes the all-zero training
   column inside every fold: verified with levels {THF, toluene, DMA} and both
   DMA rows held out, `Preprocessor.fit` on the training rows kept only
   `toluene`. So levels may be fitted over every row - a level set is a set of
   *values*, not the outcome, the same argument that lets `prefilter` run before
   the split - and the fitted set is pinned in the record.

A **rare** level is a different matter and needs its own rule, because nothing
existing catches it: min-max scaling maps a 0/1 column onto itself, so a 1-in-30
indicator has a scaled variance of 0.032 against
`prefilter.DEFAULT_MIN_VARIANCE = 1e-4` and survives the first pass. A level with
one member is a descriptor that identifies one row and fits it exactly, so
`min_level_count` pools the rare levels into one `__other` indicator.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Levels appearing fewer times than this are pooled into one `__other`
# indicator. 2 is the least that means anything: a level with one member is a
# free parameter for one row.
DEFAULT_MIN_LEVEL_COUNT = 2

# Above this many levels, one-hot is refused rather than warned about: it is
# approaching one column per row, which fits any outcome and predicts nothing.
MAX_LEVELS = 60

ENCODERS: dict[str, dict] = {
    "numeric": {
        "label": "Numeric - use the column as it is",
        "description": "The column already holds numbers: a temperature, a "
                       "loading, a descriptor computed elsewhere. One "
                       "descriptor, read off the row.",
        "applies_to": "numeric",
        "n_columns": "1",
        "swappable": True,
        "exclusive": False,
        "needs": None,
        "params": {},
    },
    "library": {
        "label": "Look this column up in a descriptor database",
        "description": "Join the column's values to an installed database by "
                       "molecule identity - the same lookup a whole-table run "
                       "does, restricted to one column. Gives that column every "
                       "descriptor the database holds.",
        "applies_to": "identity",
        "n_columns": "the database's descriptor count",
        "swappable": True,
        "exclusive": False,
        "needs": "a descriptor database",
        "params": {"feature_set": None, "fold_enantiomers": True},
    },
    "one_hot": {
        "label": "One-hot - a category",
        "description": "One indicator column per value, with the most frequent "
                       "level held out as the reference so the design stays full "
                       "rank. Rare levels are pooled. Use it for a solvent, a "
                       "base, a class label.",
        "applies_to": "categorical",
        "n_columns": "one per level, minus the reference",
        # Swapping solvent=THF for solvent=toluene is not another reading of the
        # same property - the levels are mutually exclusive, not
        # interchangeable - so refinement must not treat them as siblings.
        "swappable": False,
        "exclusive": False,
        "needs": None,
        "params": {"min_level_count": DEFAULT_MIN_LEVEL_COUNT,
                   "drop_reference": True},
    },
    "ordinal": {
        "label": "Ordinal - a stated order",
        "description": "Map the levels onto numbers in an order you give. The "
                       "order is never inferred: sorting the levels would assert "
                       "that toluene < THF < water, which is a chemical claim "
                       "made by a sort.",
        "applies_to": "categorical",
        "n_columns": "1",
        "swappable": True,
        "exclusive": False,
        "needs": "an explicit order",
        "params": {"order": []},
    },
    "reaction_fingerprint": {
        "label": "Whole-reaction fingerprint",
        "description": "Hash the entire reaction into a fixed vector - DRFP, or "
                       "a pretrained transformer. Use it when the reaction has "
                       "many components and no descriptor library covers them. "
                       "It describes the ROW, so it cannot share a matrix with "
                       "per-column descriptors: the ligand is inside the "
                       "reaction SMILES and would be counted twice.",
        "applies_to": "reaction_smiles",
        "n_columns": "one per bit actually set",
        # A hash, not a set of measured properties: bit 4 and bit 1500 are
        # siblings in no physical sense, so refinement must not swap between
        # them.
        "swappable": False,
        "exclusive": True,
        "needs": "drfp (or torch + transformers for rxnfp)",
        # `min_support` 3 mirrors `rxn_fingerprints.DEFAULT_MIN_SUPPORT`. Not
        # imported from there: this module must not import the fingerprint
        # backends, or every session load would pull in drfp.
        "params": {"backend": "drfp", "reactant_columns": [],
                   "product_column": None, "n_bits": 2048, "radius": 3,
                   "min_support": 3},
    },
    "drop": {
        "label": "Leave this column out",
        "description": "Recorded, so a column left out is a decision rather "
                       "than an oversight.",
        "applies_to": "any",
        "n_columns": "0",
        "swappable": False,
        "exclusive": False,
        "needs": None,
        "params": {},
    },
}

DEFAULT_ENCODER = "numeric"


def catalog() -> list[dict]:
    """The registry for the interface, in `workflows.catalog`'s shape."""
    return [{"key": k, **{kk: vv for kk, vv in v.items()}}
            for k, v in ENCODERS.items()]


def clean_encoder(value, column: str = "") -> str:
    """One column's encoder, refusing an unknown name rather than defaulting.

    Exactly `workflows.clean_metric`'s argument: an encoder silently replaced by
    `numeric` would leave the manifest naming an encoding the run did not use,
    and on a text column it would produce a column of NaN that then drops every
    row through `drop_incomplete` - reading as "no usable ligands".
    """
    if value in (None, "", "auto"):
        return DEFAULT_ENCODER
    key = str(value).strip().lower()
    if key not in ENCODERS:
        where = f" for column '{column}'" if column else ""
        raise ValueError(
            f"Unknown encoder '{value}'{where}. Choose one of "
            f"{', '.join(ENCODERS)}.")
    return key


def clean_plan(raw, columns: list[str] | None = None) -> dict[str, dict]:
    """Normalise a per-column plan, accepting the old plain list.

    `mapping["descriptor_columns"]` used to be a list of names, and saved
    sessions and specs still carry it that way, so a list is read as "all of
    these, numeric". One function does it so no call site has to branch.
    """
    plan: dict[str, dict] = {}
    if not raw:
        return plan
    if isinstance(raw, (list, tuple, set)):
        return {str(c): {"encoder": DEFAULT_ENCODER, "params": {}}
                for c in raw}
    if not isinstance(raw, dict):
        raise ValueError(
            f"Column encoders must be a mapping of column to encoder, or a "
            f"plain list of numeric columns, not {type(raw).__name__}.")
    for col, spec in raw.items():
        if isinstance(spec, str):
            spec = {"encoder": spec}
        if not isinstance(spec, dict):
            raise ValueError(
                f"The encoder for column '{col}' must be a name or a mapping, "
                f"not {type(spec).__name__}.")
        kind = clean_encoder(spec.get("encoder"), str(col))
        params = {**ENCODERS[kind]["params"], **(spec.get("params") or {})}
        plan[str(col)] = {"encoder": kind, "params": params}
    if columns is not None:
        unknown = [c for c in plan if c not in columns]
        if unknown:
            raise ValueError(
                f"{len(unknown)} column(s) have an encoder but are not in the "
                f"table: {', '.join(unknown[:5])}. They may have been renamed, "
                f"or the header row re-read.")
    return plan


def active(plan: dict[str, dict]) -> dict[str, dict]:
    """The plan without the dropped columns."""
    return {c: s for c, s in plan.items() if s["encoder"] != "drop"}


def exclusive_conflict(plan: dict[str, dict],
                       structure_columns: set | None = None) -> str | None:
    """An encoder that must not share the matrix with certain others.

    A whole-reaction fingerprint hashes the reaction SMILES, and the molecules
    inside that string must not be described a second time by a per-column
    encoder - that counts the ligand twice. What is NOT inside the string is a
    different matter: a temperature or a time is a condition, not a molecule,
    and refusing `temperature_c` beside DRFP refused the one combination a
    reaction model actually wants. So, in order:

    (i)   another encoder on a column the fingerprint itself is built from
          (`reactant_columns`, `product_column`) is refused outright;
    (ii)  when the caller says which columns are structures, an encoder on any
          of those is refused and everything else is allowed;
    (iii) when it does not - the fingerprint reads a ready-made reaction-SMILES
          column and nothing says what that string contains - the old rule
          holds and the fingerprint must be alone.
    """
    live = active(plan)
    excl = [c for c, s in live.items() if ENCODERS[s["encoder"]]["exclusive"]]
    if not excl or len(live) == 1:
        return None
    fp = excl[0]
    label = ENCODERS[live[fp]["encoder"]]["label"]
    params = live[fp].get("params") or {}
    inside = set(params.get("reactant_columns") or [])
    if params.get("product_column"):
        inside.add(params["product_column"])
    others = [c for c in live if c != fp]

    twice = [c for c in others if c in inside]
    if twice:
        return (f"'{fp}' uses {label}, which already hashes the molecules in "
                f"{', '.join(sorted(inside))}. Encoding {', '.join(twice)} as "
                f"well counts the same molecules twice. Clear the encoder on "
                f"{', '.join(twice)}, or drop the fingerprint.")
    if structure_columns is not None:
        struct = [c for c in others if c in set(structure_columns)]
        if struct:
            return (f"'{fp}' uses {label}, which describes every structure in "
                    f"the reaction at once. {', '.join(struct)} "
                    f"{'is' if len(struct) == 1 else 'are'} structure "
                    f"column(s), so a descriptor on {'it' if len(struct) == 1 else 'them'} "
                    f"counts the same molecule twice. Conditions - a temperature, "
                    f"a time - may sit beside a fingerprint; structures may not.")
        return None
    return (f"'{fp}' uses {label}, which describes the whole row rather than "
            f"one column's value. Combining it with {len(others)} per-column "
            f"descriptor(s) ({', '.join(others[:3])}) counts the same molecules "
            f"twice. Assign it on its own, or clear it.")


# --------------------------------------------------------------------------- #
# fitting and applying
# --------------------------------------------------------------------------- #
def _levels(values: pd.Series, min_count: int) -> tuple[list[str], list[str], str | None]:
    """(kept levels, pooled levels, reference level).

    The reference is the **most frequent** level, ties broken by sort order for
    reproducibility. Not the alphabetical first: that made a 2-of-20 singleton
    the reference on a real table, measuring every other coefficient against two
    observations.
    """
    counts = values.dropna().astype(str).value_counts()
    if counts.empty:
        return [], [], None
    pooled = [str(v) for v, n in counts.items() if n < max(1, int(min_count))]
    kept = [str(v) for v in counts.index if str(v) not in set(pooled)]
    # most frequent first already; ties -> lowest name, so the choice is stable
    top = counts[counts == counts.max()].index.astype(str).tolist()
    reference = sorted(top)[0] if kept else None
    return kept, pooled, reference


def fit_one_hot(values: pd.Series, params: dict) -> dict:
    """The level set for one column, pinned so a saved model can reuse it."""
    min_count = int(params.get("min_level_count", DEFAULT_MIN_LEVEL_COUNT))
    kept, pooled, reference = _levels(values, min_count)
    n_levels = len(kept) + (1 if pooled else 0)
    return {"levels": kept, "pooled": pooled, "reference": reference,
            "min_level_count": min_count,
            "drop_reference": bool(params.get("drop_reference", True)),
            "n_levels": n_levels}


def apply_one_hot(values: pd.Series, state: dict, prefix: str
                  ) -> tuple[pd.DataFrame, dict]:
    """Indicator columns from a pinned level set."""
    kept = list(state["levels"])
    pooled = set(state["pooled"])
    reference = state["reference"]
    drop_ref = state.get("drop_reference", True)
    text = values.astype("object").where(values.notna(), None)
    text = pd.Series([None if v is None else str(v) for v in text],
                     index=values.index)

    out = {}
    emit = [lv for lv in kept if not (drop_ref and lv == reference)]
    for lv in emit:
        out[f"{prefix}::{lv}"] = (text == lv).astype(float)
    if pooled:
        out[f"{prefix}::__other"] = text.isin(pooled).astype(float)
    frame = pd.DataFrame(out, index=values.index)
    unseen = sorted({v for v in text.dropna().unique()
                     if v not in set(kept) and v not in pooled})
    rec = {
        "n_columns": int(frame.shape[1]),
        "levels_emitted": emit,
        "reference_level": reference if drop_ref else None,
        "reference_note": (
            f"'{reference}' is the most frequent level and is held out as the "
            f"reference, so the design stays full rank - k dummies plus an "
            f"intercept are exactly rank-deficient, and the pairwise r between "
            f"them falls to -0.09 at 12 levels, below every correlation "
            f"threshold this app uses." if drop_ref and reference else None),
        "pooled_levels": sorted(pooled),
        "pooled_note": (
            f"{len(pooled)} level(s) appear fewer than "
            f"{state['min_level_count']} times and are pooled into one "
            f"'__other' indicator. A level with a single member is a descriptor "
            f"that identifies one row, and the first pass does not remove it - a "
            f"1-in-30 indicator has a min-max-scaled variance of 0.032 against a "
            f"1e-4 threshold." if pooled else None),
        "levels_unseen_here": unseen,
        "n_missing": int(text.isna().sum()),
    }
    return frame, rec


def fit_ordinal(values: pd.Series, params: dict, column: str) -> dict:
    """The level order for an ordinal column. Refuses to invent one."""
    order = [str(v) for v in (params.get("order") or [])]
    present = sorted({str(v) for v in values.dropna().astype(str)})
    if not order:
        raise ValueError(
            f"Column '{column}' is set to *Ordinal*, which needs the order "
            f"spelled out - it is never inferred, because sorting the levels "
            f"would assert an order the data does not contain. Its "
            f"{len(present)} values are: {', '.join(present[:8])}"
            f"{'...' if len(present) > 8 else ''}. Give them in the order you "
            f"mean, or use One-hot instead if they are not ordered.")
    missing = [v for v in present if v not in set(order)]
    if missing:
        raise ValueError(
            f"Column '{column}' has {len(missing)} value(s) not in the order "
            f"you gave: {', '.join(missing[:6])}. Add them, or use One-hot.")
    return {"order": order, "levels": present}


def apply_ordinal(values: pd.Series, state: dict, prefix: str
                  ) -> tuple[pd.DataFrame, dict]:
    pos = {lv: i for i, lv in enumerate(state["order"])}
    col = pd.Series([pos.get(str(v)) if v is not None and v == v else None
                     for v in values], index=values.index, dtype="float64")
    frame = pd.DataFrame({f"{prefix}::rank": col})
    return frame, {"n_columns": 1, "order": state["order"],
                   "n_missing": int(col.isna().sum())}


def fill_library_defaults(plan: dict, feature_sets: list[str]) -> tuple[dict, list[str]]:
    """Give a `library` column with no database the one ticked on the Descriptors step.

    The Data step is confirmed BEFORE the Descriptors step, so at confirm time the
    column's own database list is usually empty - the databases are ticked a screen
    later. Refusing at run time with "no database is chosen for it" then named a
    choice the chemist had made, just not in the place the code looked. One ticked
    database is the obvious answer and is filled in; several cannot be guessed
    between and are refused naming them; none is refused naming the step.
    Returns the plan and the columns that were filled.
    """
    live = active(plan)
    empty = [c for c, s in live.items()
             if s["encoder"] == "library" and not (s.get("params") or {}).get("feature_set")]
    if not empty:
        return plan, []
    if not feature_sets:
        raise ValueError(
            f"Column{'s' if len(empty) > 1 else ''} {', '.join(empty)} "
            f"{'are' if len(empty) > 1 else 'is'} set to be looked up in a "
            f"descriptor database, but no database is chosen. Tick one on the "
            f"Descriptors step, or pick it in the column's own list on the Data step.")
    if len(feature_sets) > 1:
        raise ValueError(
            f"Column{'s' if len(empty) > 1 else ''} {', '.join(empty)} "
            f"{'are' if len(empty) > 1 else 'is'} set to be looked up in a "
            f"descriptor database, and {len(feature_sets)} are ticked "
            f"({', '.join(feature_sets)}). Choose which one in the column's list "
            f"on the Data step - guessing would join a different library to the "
            f"one you meant.")
    out = {c: dict(s) for c, s in plan.items()}
    for c in empty:
        out[c]["params"] = {**(out[c].get("params") or {}), "feature_set": feature_sets[0]}
    return out, empty


def structure_columns(annotations: dict) -> list[str]:
    """The input columns keyed by structure, in table order."""
    return [c for c, a in (annotations or {}).items()
            if a.get("role") == "input" and a.get("identity") == "smiles"]


def plan_for_ticked_databases(annotations: dict, feature_sets: list[str]) -> dict:
    """When databases are ticked but no column asks for them, join them to the
    one structure column.

    A table keyed on a reaction id (or on several inputs) has no single molecule
    per row, so a whole-table lookup cannot run - but if exactly one input column
    holds structures, "the ticked database" can only mean that column, and that is
    what the chemist meant. Returns a plan for it, or {} when there is nothing to
    decide (no databases, no annotations). Several structure columns are refused
    naming them, because guessing which one a library describes would join
    descriptors to the wrong molecule.
    """
    if not feature_sets or not annotations:
        return {}
    cols = structure_columns(annotations)
    if len(cols) > 1:
        raise ValueError(
            f"{len(feature_sets)} descriptor database(s) are ticked but the table "
            f"has {len(cols)} structure columns ({', '.join(cols)}), so it is not "
            f"clear which one the database describes. On the Data step set that "
            f"column's descriptors to 'look it up in a descriptor database'.")
    if not cols:
        return {}
    return {cols[0]: {"encoder": "library",
                      "params": {"feature_set": feature_sets[0]
                                 if len(feature_sets) == 1 else None,
                                 "identity": "smiles"}}}
