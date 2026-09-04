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
                       "ligand identity - the same lookup a whole-table run "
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
                       "base, a ligand class.",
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


def exclusive_conflict(plan: dict[str, dict]) -> str | None:
    """An encoder that must be alone in the matrix, when it is not."""
    live = active(plan)
    excl = [c for c, s in live.items() if ENCODERS[s["encoder"]]["exclusive"]]
    if excl and len(live) > 1:
        others = [c for c in live if c not in excl]
        return (f"'{excl[0]}' uses {ENCODERS[live[excl[0]]['encoder']]['label']}, "
                f"which describes the whole row rather than one column's value. "
                f"Combining it with {len(others)} per-column descriptor(s) "
                f"({', '.join(others[:3])}) counts the same molecules twice. "
                f"Assign it on its own, or clear it.")
    return None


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
