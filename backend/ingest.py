"""Read the user's table, work out which columns are which, and say clearly
what is wrong when something is wrong.

Every problem becomes an Issue with:
  code      - stable identifier the GUI can key on
  severity  - "error" (must fix), "warning" (can proceed), "info"
  message   - what happened, in plain language
  fix       - what the user should do about it
  rows      - offending spreadsheet row numbers (1-based, header = row 1)
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import chem, identity, thermo

# --------------------------------------------------------------------------- #
# column name patterns
# --------------------------------------------------------------------------- #
PATTERNS = {
    "ligand": [r"\bsmiles\b", r"\bsmi\b", r"ligand", r"\bphos", r"\bcatalyst\b",
               r"\bstructure\b", r"\bmol\b"],
    "ee": [r"\bee\b", r"\be\.e\.?\b", r"enantio", r"\ber\b", r"%\s*ee", r"ee[_ ]?%"],
    "yield": [r"yield", r"\bconv", r"\byld\b", r"%\s*yield", r"\bproduct\b"],
    # `ligandID` lowercases to "ligandid", which `\bid\b` does not see - so a
    # BUNNY sheet's id column was suggested as nothing, and the chemist's next
    # guess was "reaction id", which keys the row on the text and switches the
    # structure features off. Suggested as a name (a caption), which is what it is.
    "ligand_name": [r"\bname\b", r"\bid\b", r"ligand ?id\b", r"\blabel\b",
                    r"\bligand[_ ]?name\b", r"\bcompound\b", r"\bcode\b"],
    "reference": [r"reference", r"\bref\b", r"experiment", r"\bexp\b", r"notebook",
                  r"\beln\b", r"\bentry\b", r"\bdoi\b", r"\bsource\b"],
    "notes": [r"note", r"comment", r"remark", r"observation"],
    # Columns that label *which experiment* a row belongs to. Carried through so
    # leave-one-group-out has something to group by: a `rxn` or `batch` column
    # used to be dropped here, which made that split impossible to configure
    # however the interface asked for it.
    "group": [r"\brxn\b", r"reaction", r"batch", r"substrate", r"solvent",
              r"\bcondition", r"\bplate\b", r"series", r"campaign", r"\bpaper\b",
              r"\bset\b", r"\bclass\b", r"\btype\b", r"\bgroup\b",
              r"\bligand[_ ]?class\b"],
}
PATTERNS["outcome_other"] = [
    # Free energies and barriers, which is what most of the published
    # selectivity datasets carry as their target.
    r"ddg", r"dd?g[_ ]?exp", r"\bg[_ ]?exp\b", r"\bd\s?g\b", r"dg[\u2260\u2021]", r"d[\s_]?g$",
    r"delta.?delta.?g", r"barrier", r"activation",
    # rates and equilibria
    r"\bk[_ ]?act\b", r"\blog[_ ]?k\b", r"\brate\b", r"\bkobs\b",
    # generic targets used by the benchmark sets
    r"\boutcome\b", r"\btarget\b", r"\bobserved\b", r"\bmeasured\b",
    r"\bresponse\b", r"selectivity", r"integral",
    r"\bquantum[_ ]?yield\b", r"\bqy\b", r"\bsolubility\b", r"\bemission\b",
    r"\blifetime\b", r"\bconversion\b",
]
OUTCOME_KINDS = ("ee", "yield")
# Derived, never mapped from a column. ΔΔG‡ is the modelling target this
# literature works in (CLAUDE.md), so it is offered as an outcome alongside the
# measurements - but it is computed here from `ee` with the full-precision gas
# constant, and a `ddg` column in the uploaded file is deliberately ignored.
# The published sheets carry their own `ddg` computed with R truncated to
# 0.001987; trusting a column whose constant is unknown would put a number in the
# provenance chain that this app cannot explain, and two rows could disagree
# silently. The difference is ≤1.6e-4 kcal/mol, so nothing is lost by recomputing.
DERIVED_OUTCOMES = ("ddg",)
# What "the best ligand" means for each outcome, which is not the same question
# as which column holds it. ee and ΔΔG‡ are **signed** - positive is the
# enantiomer obtained with an (R,R) ligand - so the most selective ligand is the
# one with the largest magnitude in *either* direction. Yield is unsigned and the
# largest value is simply the best.
#
# COBRA's extrapolation test and its simulated campaign both need this, and both
# assumed "higher": on Case Study I that meant holding out the best (R,R) ligand
# (+1.04 kcal/mol) while training on a *more* selective (S,S) one (-1.26), and a
# campaign threshold of 0.8 x best-so-far that inverts once the best is negative.
OUTCOME_OBJECTIVE = {"ee": "magnitude", "ddg": "magnitude", "yield": "higher"}
DEFAULT_OBJECTIVE = "higher"


def objective_for(outcome: str) -> str:
    """Ranking direction for an outcome; unknown columns rank by value."""
    return OUTCOME_OBJECTIVE.get(str(outcome), DEFAULT_OBJECTIVE)
# A target that is neither ee nor yield: a free energy, a barrier, a rate, a
# quantum yield. Modelled AS ITSELF, with no transformation of any kind.
#
# This exists because of a mistake that is easy to make and hard to see. Mapping
# a ddG column into the `ee` slot - the only numeric slot there was - makes the
# app read it as a percentage and *derive* a ΔΔG‡ from it with
# RT·ln[(100+x)/(100-x)]. On a ddG of 1.05 that gives 0.0125 kcal/mol, a number
# with no meaning, and on any |value| >= 100 it refuses the row as a detection
# limit. Every published benchmark target is of this kind, so without a slot of
# its own the whole suite would be modelled through a transform written for
# percentages.
GENERIC_OUTCOME = "outcome"

MODELLABLE_OUTCOMES = OUTCOME_KINDS + DERIVED_OUTCOMES + (GENERIC_OUTCOME,)


# --------------------------------------------------------------------------- #
# column roles: a row is a reaction
# --------------------------------------------------------------------------- #
# The app used to assume one "ligand" column per row and auto-pick it. A row is
# a REACTION described by several variables - a ligand AND a base AND a solvent
# AND a temperature - so every column is annotated with what it is to the
# reaction, and nothing is assumed: every column starts `ignore`, and detection
# only suggests. The annotation then drives two things downstream: the row key
# (which rows are the same reaction, and so replicates), and the representation
# (a whole-reaction fingerprint assembled from the reactant/reagent/product
# columns, or one encoder per input).
# `descriptor` is a property already in the file - a computed polarisability, a
# Hammett constant - that a model may use but that does NOT identify the
# reaction: two rows of the same ligand at the same conditions are replicates
# whatever their descriptor columns say. Making descriptors inputs turned every
# benchmark table (one ligand column plus its descriptors) into a "reaction" key
# and switched off the structure features for no reason.
ROLES = ("ignore", "label", "id", "input", "descriptor", "name")
INPUT_KINDS = ("reactant", "reagent", "catalyst", "solvent", "product", "condition")
LABEL_KINDS = ("ee", "yield", "other")
# How ONE column's cells are keyed: canonical SMILES, normalised text, or a
# number. Per column, not per table - a reaction table has a SMILES column for
# the ligand and a text column for the base side by side.
COLUMN_IDENTITY = ("smiles", "name", "numeric")
DEFAULT_ANNOTATION = {"role": "ignore"}
# Joins the per-column keys of a multi-input reaction into one row key. A value
# containing it would make two different reactions one key, so the join is
# checked for collisions rather than trusted.
KEY_SEP = " | "
# Names the tidy table uses for its own bookkeeping or derives itself. A raw
# column with one of these names is carried as `<name>_in_file`, never
# overwritten and never silently dropped - the `ddg_in_file` rule, generalised.
RESERVED_COLUMNS = ("ligand_smiles", "ligand_input", "ligand_name", "source_row",
                    "n_replicates", "ddg", "ee", "yield")


def clean_annotation(entry, column: str = "") -> dict:
    """One column's annotation, refusing an unknown value by name.

    Never defaults: a label with no kind would be modelled through the ee
    transform or not at all depending on which default was chosen, and an input
    with no identity would be keyed as text or as a structure by accident.
    """
    if entry is None:
        return dict(DEFAULT_ANNOTATION)
    if isinstance(entry, str):
        entry = {"role": entry}
    if not isinstance(entry, dict):
        raise ValueError(f"Column '{column}': the annotation must be a role "
                         f"name or an object with a 'role', not {entry!r}.")
    role = str(entry.get("role") or "ignore").strip().lower()
    if role not in ROLES:
        raise ValueError(f"Column '{column}': unknown role '{role}'. Choose one "
                         f"of {', '.join(ROLES)}.")
    out = {"role": role}
    if role == "label":
        kind = str(entry.get("kind") or "").strip().lower()
        if kind not in LABEL_KINDS:
            raise ValueError(
                f"Column '{column}' is a label but its kind is "
                f"'{kind or 'missing'}'. Choose one of {', '.join(LABEL_KINDS)}: "
                f"'ee' derives ΔΔG‡ from it, 'yield' is unsigned, 'other' is "
                f"modelled as itself.")
        out["kind"] = kind
    elif role == "input":
        kind = str(entry.get("kind") or "").strip().lower()
        if kind not in INPUT_KINDS:
            raise ValueError(
                f"Column '{column}' is a reaction input but its kind is "
                f"'{kind or 'missing'}'. Choose one of {', '.join(INPUT_KINDS)}.")
        ident = str(entry.get("identity") or "").strip().lower()
        if ident not in COLUMN_IDENTITY:
            raise ValueError(
                f"Column '{column}' is a reaction input but how its values are "
                f"keyed is '{ident or 'missing'}'. Choose 'smiles' for "
                f"structures, 'name' for text, 'numeric' for a number.")
        out["kind"] = kind
        out["identity"] = ident
    elif role == "descriptor":
        ident = str(entry.get("identity") or "numeric").strip().lower()
        if ident not in ("numeric", "name"):
            raise ValueError(
                f"Column '{column}' is a descriptor keyed as '{ident}'. A "
                f"descriptor is 'numeric' (used as it is) or 'name' (a category "
                f"to one-hot).")
        out["identity"] = ident
    return out


def columns_from_legacy(mapping: dict, identity_kind: str = identity.DEFAULT_KIND,
                        all_columns=None) -> dict[str, dict]:
    """The annotations a pre-annotation mapping means.

    The old keys - `ligand`, `ee`, `yield`, `outcome`, `ligand_name`, the
    `descriptor_columns` list and the `column_encoders` plan - are still written
    beside the annotations (derived from them in `sessions.set_mapping`, in one
    place) so every saved session, model and test fixture keeps working. This is
    the other direction, for a `session.json` written before annotations existed.
    """
    ik = identity.clean_kind(identity_kind)
    ik = ik if ik in ("smiles", "name") else "smiles"
    cols: dict[str, dict] = {c: dict(DEFAULT_ANNOTATION) for c in (all_columns or [])}
    taken: set = set()

    def put(col, ann):
        if col:
            cols[col] = ann
            taken.add(col)

    # The one molecule column was, in this literature, the catalyst's ligand.
    put(mapping.get("ligand"), {"role": "input", "kind": "catalyst", "identity": ik})
    for kind in OUTCOME_KINDS:
        put(mapping.get(kind), {"role": "label", "kind": kind})
    put(mapping.get(GENERIC_OUTCOME), {"role": "label", "kind": "other"})
    put(mapping.get("ligand_name"), {"role": "name"})
    for c in mapping.get("descriptor_columns") or []:
        if c not in taken:
            put(c, {"role": "descriptor", "identity": "numeric"})
    for c, spec in (mapping.get("column_encoders") or {}).items():
        if c in taken:
            continue
        enc = (spec or {}).get("encoder") if isinstance(spec, dict) else spec
        params = (spec or {}).get("params") or {} if isinstance(spec, dict) else {}
        if enc == "library":
            put(c, {"role": "input", "kind": "catalyst",
                    "identity": params.get("identity") or "smiles"})
        elif enc == "reaction_fingerprint":
            put(c, {"role": "input", "kind": "reactant", "identity": "smiles"})
        elif enc in (None, "", "numeric"):
            put(c, {"role": "descriptor", "identity": "numeric"})
        elif enc in ("one_hot", "ordinal"):
            put(c, {"role": "descriptor", "identity": "name"})
        # `drop` stays `ignore`
    return cols


def describe_key(columns: dict) -> dict:
    """What identifies a row, from the annotations.

    - an `id` column -> its text (kind `id`);
    - one input keyed by structure -> its canonical SMILES (kind `smiles`) -
      exactly the key this app has always used, so a table with one ligand
      column behaves as before;
    - one input keyed by text or number -> that value (kind `name`);
    - several inputs -> their combination (kind `reaction`).
    """
    ids = [c for c, a in columns.items() if a.get("role") == "id"]
    inputs = [c for c, a in columns.items() if a.get("role") == "input"]
    if len(ids) > 1:
        raise ValueError(
            f"Two columns are annotated as the reaction identifier "
            f"({', '.join(ids)}). A row has one identifier; mark the other as "
            f"an input, or ignore it.")
    if ids:
        return {"kind": "id", "columns": ids, "inputs": inputs,
                "identity_kind": "name"}
    if not inputs:
        return {"kind": None, "columns": [], "inputs": [],
                "identity_kind": identity.DEFAULT_KIND}
    if len(inputs) == 1:
        smiles = columns[inputs[0]].get("identity") == "smiles"
        return {"kind": "smiles" if smiles else "name", "columns": inputs,
                "inputs": inputs, "identity_kind": "smiles" if smiles else "name"}
    return {"kind": "reaction", "columns": inputs, "inputs": inputs,
            "identity_kind": "reaction"}


def legacy_from_columns(columns: dict) -> tuple[dict, str]:
    """The old mapping keys and the table-level identity kind, from the annotations.

    `ligand` is whatever the row is keyed on - the id column, else the structure
    input, else the first input - because `ingest.validate`'s structure checks,
    the structures gallery and every existing test read it. `group` is every
    ignored column: harmless, since every column reaches clean.csv now and the
    grouping candidates are computed from the tidy table by exclusion.
    """
    desc = describe_key(columns)
    inputs = desc["inputs"]
    smiles_inputs = [c for c in inputs if columns[c].get("identity") == "smiles"]
    ligand = (desc["columns"][0] if desc["kind"] == "id"
              else smiles_inputs[0] if smiles_inputs
              else inputs[0] if inputs else None)
    labels = {k: [c for c, a in columns.items()
                  if a.get("role") == "label" and a.get("kind") == k]
              for k in LABEL_KINDS}
    names = [c for c, a in columns.items() if a.get("role") == "name"]
    legacy = {
        "ligand": ligand,
        "ee": labels["ee"][0] if labels["ee"] else None,
        "yield": labels["yield"][0] if labels["yield"] else None,
        GENERIC_OUTCOME: labels["other"][0] if labels["other"] else None,
        "ligand_name": names[0] if names else None,
        "group": [c for c, a in columns.items() if a.get("role") == "ignore"],
        "reference": [],
        "notes": [],
        "descriptor_columns": [],
    }
    return legacy, desc["identity_kind"]


def annotations_for(df_columns, mapping: dict,
                    identity_kind: str = identity.DEFAULT_KIND) -> dict[str, dict]:
    """The cleaned annotation of every column in the file, from either shape."""
    raw = mapping.get("columns") or columns_from_legacy(
        mapping, identity_kind, list(df_columns))
    unknown = [c for c in raw if c not in set(df_columns)
               and (raw[c] or {}).get("role", "ignore") != "ignore"]
    if unknown:
        raise ValueError(
            f"{', '.join(map(str, unknown[:3]))} "
            f"{'is' if len(unknown) == 1 else 'are'} annotated but not in the "
            f"file, which has {len(df_columns)} columns. Re-read the file, or "
            f"annotate the columns it actually has.")
    return {c: clean_annotation(raw.get(c), c) for c in df_columns}


def _blank(v) -> bool:
    return (v is None or (isinstance(v, float) and v != v)
            or (isinstance(v, str) and not v.strip()))


def _cell_keys(series: pd.Series, ident: str, text_fallback: bool = False) -> list:
    """Per-cell keys for one input column: '' for a blank, None for unusable.

    `text_fallback` keeps an unreadable structure as its normalised text instead
    of None. Right for a multi-input key and wrong for a single one: ORD records
    its no-catalyst control wells as the word "none" in a SMILES column, and a
    reaction with no catalyst is a distinct valid reaction - dropping 6,336 of
    them for not parsing would throw away the controls. A library lookup on
    that column still cannot resolve them, and says so; a one-hot treats "none"
    as a level, which is what it is. With ONE structure column the row IS the
    molecule, and a row whose only input does not parse has no molecule and is
    dropped as it always was.
    """
    nums = pd.to_numeric(series, errors="coerce") if ident == "numeric" else None
    out = []
    for i, v in enumerate(series.tolist()):
        if _blank(v):
            out.append("")
        elif ident == "smiles":
            k = identity.key(v if isinstance(v, str) else str(v), "smiles")
            if k is None and text_fallback:
                k = identity.key(v, "name")
            out.append(k)
        elif ident == "name":
            out.append(identity.key(v, "name"))
        else:
            x = nums.iloc[i]
            out.append(None if x != x else f"{float(x):g}")
    return out


def reaction_keys(df: pd.DataFrame, columns: dict) -> tuple[pd.Series, dict]:
    """The row key, and a report of how it was made and how often it repeats.

    Computed in ONE place so the count shown before confirming (validate) and
    the one recorded after (build_clean_table) cannot disagree.

    A blank input is a token, not a dropped row: ORD's Buchwald-Hartwig set has
    its solvent on 741 of 750 reactions, and a reaction with no solvent recorded
    is a distinct valid reaction. A row is dropped when every input is blank or
    when a structure cell is present and unreadable, reported per column.
    """
    desc = describe_key(columns)
    if desc["kind"] is None:
        raise ValueError(
            "No column says what a row IS. Annotate at least one column as a "
            "reaction input (the ligand, a substrate, a solvent, a temperature) "
            "or one as the reaction identifier.")
    report: dict = {"key": {**desc, "separator": KEY_SEP}}

    def tuple_keys(cols):
        parts = {c: _cell_keys(df[c], columns[c]["identity"],
                               text_fallback=len(cols) > 1) for c in cols}
        keys, unusable, all_blank = [], {c: 0 for c in cols}, 0
        for i in range(len(df)):
            row = [parts[c][i] for c in cols]
            if any(p is None for p in row):
                for c in cols:
                    if parts[c][i] is None:
                        unusable[c] += 1
                keys.append(None)
            elif all(p == "" for p in row):
                all_blank += 1
                keys.append(None)
            else:
                # Joining ONE part is the part itself, so a table with a single
                # ligand column keys on its canonical SMILES byte-for-byte as it
                # always did - the degenerate case needs no branch.
                keys.append(KEY_SEP.join(row))
        if len(cols) > 1:
            tuples = {tuple(parts[c][i] for c in cols)
                      for i, k in enumerate(keys) if k is not None}
            if len(tuples) != len({k for k in keys if k is not None}):
                raise ValueError(
                    f"Two different reactions produce the same key once their "
                    f"inputs are joined with '{KEY_SEP}' - a value in one of "
                    f"{', '.join(cols)} contains that separator. Annotate a "
                    f"reaction-id column instead, or edit the value.")
        return keys, unusable, all_blank

    if desc["kind"] == "id":
        col = desc["columns"][0]
        keys = [identity.key(v, "name") for v in df[col]]
        report["rows_dropped_by_column"] = {col: int(sum(k is None for k in keys))}
        report["rows_all_inputs_blank"] = 0
    else:
        keys, unusable, all_blank = tuple_keys(desc["inputs"])
        report["rows_dropped_by_column"] = {c: int(n) for c, n in unusable.items()}
        report["rows_all_inputs_blank"] = int(all_blank)

    # Structure cells kept as text - counted per column, because a library
    # encoder on that column will not resolve them and the count is what says
    # so before a run is configured.
    report["values_not_structures_by_column"] = {}
    for c in desc["inputs"]:
        if columns[c].get("identity") != "smiles":
            continue
        n = sum(1 for v in df[c].tolist()
                if not _blank(v) and identity.key(
                    v if isinstance(v, str) else str(v), "smiles") is None)
        if n:
            report["values_not_structures_by_column"][c] = int(n)

    ser = pd.Series(keys, index=df.index, dtype="object")
    sizes = ser.dropna().value_counts()
    report["replicates"] = {
        "n_rows": int(ser.notna().sum()),
        "n_reactions": int(len(sizes)),
        "n_reactions_with_several_measurements": int((sizes > 1).sum()),
        "n_rows_in_repeated_reactions": int(sizes[sizes > 1].sum()),
        "largest_group": int(sizes.max()) if len(sizes) else 0,
        "key_from": list(desc["columns"]),
    }
    # An id column AND inputs: the id is the key, and whether it agrees with the
    # inputs is worth knowing. An id that repeats the same inputs is two
    # reactions by name and one by chemistry; an id spanning several input
    # combinations is not a reaction identifier at all, and averaging under it
    # would pool different reactions.
    if desc["kind"] == "id" and desc["inputs"]:
        ikeys, _, _ = tuple_keys(desc["inputs"])
        pairs = pd.DataFrame({"id": keys, "inp": ikeys}).dropna().drop_duplicates()
        per_inp = pairs.groupby("inp")["id"].nunique()
        per_id = pairs.groupby("id")["inp"].nunique()
        report["replicates"]["by_id_vs_inputs"] = {
            "n_distinct_ids": int(pairs["id"].nunique()),
            "n_distinct_input_combinations": int(pairs["inp"].nunique()),
            "n_ids_sharing_an_input_combination": int(per_inp[per_inp > 1].sum()),
            "n_ids_spanning_several_input_combinations": int((per_id > 1).sum()),
            "input_columns": list(desc["inputs"]),
        }
    return ser, report


@dataclass
class Issue:
    code: str
    severity: str
    message: str
    fix: str = ""
    column: str | None = None
    rows: list[int] = field(default_factory=list)

    def dict(self) -> dict:
        d = asdict(self)
        d["rows"] = d["rows"][:50]
        d["row_count"] = len(self.rows)
        return d


def _match(name: str, kind: str) -> bool:
    low = str(name).strip().lower().replace("_", " ")
    return any(re.search(p, low) for p in PATTERNS[kind])


# --------------------------------------------------------------------------- #
# where is the header?
# --------------------------------------------------------------------------- #
HEADER_SEARCH_ROWS = 8      # how far down the sheet to look for the names
HEADER_PROBE_ROWS = 40      # how much of the data to judge a candidate on


def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == ""


def _looks_like_names(row: pd.Series) -> bool:
    """A row of column names is mostly filled in and does not repeat itself."""
    cells = row.tolist()
    filled = [str(c).strip() for c in cells if not _blank(c)]
    if len(filled) < 2 or len(filled) < 0.5 * len(cells):
        return False
    return len(set(filled)) >= 0.9 * len(filled)


def _is_number(v) -> bool:
    return not _blank(v) and pd.notna(pd.to_numeric(pd.Series([v]),
                                                    errors="coerce").iloc[0])


def _header_likeness(probe: pd.DataFrame, row: int) -> int:
    """How many columns look like "a name sitting above numbers" at this row.

    This is what tells a real header from a row above it, and it deliberately
    does not simply count numeric columns: any test of the data *below* a
    candidate can only improve as the candidate moves down, so it would happily
    slide past the real header. A name above a number is a property of the
    boundary, so it peaks exactly at the header and falls away on either side.

    A sheet with no numeric column at all scores 0 everywhere; the caller then
    keeps the first plausible row, which is right.
    """
    if row + 1 >= len(probe):
        return 0
    above, below = probe.iloc[row], probe.iloc[row + 1]
    return sum(1 for col in probe.columns
               if not _blank(above[col]) and not _is_number(above[col])
               and _is_number(below[col]))


def detect_header_row(probe: pd.DataFrame,
                      search: int = HEADER_SEARCH_ROWS) -> tuple[int, str]:
    """Which row of a header-less read holds the column names, and why.

    Row 0 is not always right: the BUNNY case-study sheets carry a numeric index
    row above the names, and a title row above a table is just as common. Reading
    such a sheet with the default gives columns called '0', '7', '11' and a first
    data row of literal strings — the ligand column then holds the word
    "ligand_smiles", ee is not detected at all, and the user is left picking
    columns by number.

    Returns the 0-based row and a sentence naming the evidence, because a guess
    the user cannot see is a guess they cannot correct.
    """
    rows = min(search, len(probe))
    plausible = [i for i in range(rows) if _looks_like_names(probe.iloc[i])]
    if not plausible:
        return 0, (f"no row in the first {rows} looks like a row of column "
                   f"names, so row 1 of the sheet was assumed")

    first = plausible[0]
    scores = {i: _header_likeness(probe, i) for i in plausible}
    # Ties go to the earliest row: every row skipped is a row of data lost, so
    # the header is assumed to be as high as the evidence allows.
    best = max(plausible, key=lambda i: (scores[i], -i))
    n_cols = int(probe.shape[1])
    if best == first:
        return best, f"row {best + 1} of the sheet holds the column names"
    return best, (
        f"row {best + 1} of the sheet holds the column names, not row "
        f"{first + 1}: at row {best + 1}, {scores[best]} of {n_cols} columns are "
        f"a name sitting above a column of numbers, against {scores[first]} at "
        f"row {first + 1} — so the rows above are an index or title row")


# --------------------------------------------------------------------------- #
# reading
# --------------------------------------------------------------------------- #
def read_table(path: str | Path, sheet: str | int | None = None,
               header: int | str = "auto") -> tuple[pd.DataFrame, dict]:
    """Read csv/tsv/xlsx into a dataframe plus a small record of how.

    `header` is the 0-based row holding the column names, or "auto" to work it
    out (see `detect_header_row`). Whichever it was, `info` records the row, the
    source ("detected" or "given") and the reason, so a run can say which row it
    believed and the user can override it.
    """
    path = Path(path)
    ext = path.suffix.lower()
    probe_rows = HEADER_SEARCH_ROWS + HEADER_PROBE_ROWS
    given = header != "auto"
    reason = f"row {int(header) + 1} of the sheet, as you asked" if given else ""
    info: dict = {"filename": path.name, "extension": ext}

    if ext in (".xlsx", ".xlsm", ".xls"):
        book = pd.ExcelFile(path)
        info["sheets"] = list(book.sheet_names)
        chosen = sheet if sheet is not None else book.sheet_names[0]
        if not given:
            header, reason = detect_header_row(
                book.parse(chosen, header=None, nrows=probe_rows))
        df = book.parse(chosen, header=int(header))
        info["sheet_used"] = str(chosen)
        info["reader"] = "pandas.ExcelFile.parse"
    else:
        sep = "\t" if ext in (".tsv", ".tab") else None
        if not given:
            header, reason = detect_header_row(
                pd.read_csv(path, sep=sep, engine="python", header=None,
                            nrows=probe_rows, dtype=object,
                            encoding="utf-8"))
        df = pd.read_csv(path, sep=sep, engine="python", header=int(header),
                         encoding="utf-8")
        info["reader"] = "pandas.read_csv"
        info["separator"] = sep or "sniffed"

    info["header_row"] = int(header)
    info["header_row_source"] = "given" if given else "detected"
    info["header_row_reason"] = reason
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all").reset_index(drop=True)
    info["n_rows"], info["n_columns"] = int(df.shape[0]), int(df.shape[1])
    return df, info


# --------------------------------------------------------------------------- #
# detection
# --------------------------------------------------------------------------- #
def _numeric_share(s: pd.Series) -> float:
    v = pd.to_numeric(s, errors="coerce")
    return float(v.notna().mean()) if len(v) else 0.0


def detect_columns(df: pd.DataFrame) -> dict:
    """Guess the role of each column. Names first, then content as tie-breaker."""
    result: dict = {"ligand": None, "ee": None, "yield": None,
                    "ligand_name": None, "reference": [], "notes": [], "group": [],
                    "candidates": {}, "evidence": {}}

    # -- ligand column: prefer the one whose values actually parse as SMILES -- #
    scores = {}
    for col in df.columns:
        frac = chem.smiles_fraction(df[col].tolist())
        name_hit = _match(col, "ligand")
        if frac > 0.5 or (name_hit and frac > 0.2):
            scores[col] = frac + (0.5 if name_hit else 0.0)
    result["candidates"]["ligand"] = sorted(scores, key=scores.get, reverse=True)
    result["identity_kind"] = identity.DEFAULT_KIND
    if scores:
        best = max(scores, key=scores.get)
        result["ligand"] = best
        result["evidence"]["ligand"] = (
            f"{chem.smiles_fraction(df[best].tolist()):.0%} of values parse as SMILES"
            + ("" if chem.rdkit_available() else " (heuristic; RDKit not installed)")
        )
    else:
        # Nothing parses as a structure. That used to be the end of it - no
        # ligand column, a blocking issue, and no tidy table ever written - which
        # is why not one of the fourteen ROBERT and Chem. Sci. benchmark sets
        # could be opened: they are all keyed on identifiers like `TPMANMe2`,
        # `L9`, `Rh19`. An identifier column is a usable key, so offer it and say
        # plainly that it is text matching.
        def _mostly_distinct(col):
            return (df[col].astype(str).nunique(dropna=True)
                    >= max(2, int(0.8 * len(df))))

        # A column whose NAME says it is an identifier counts even when its
        # values are numeric: `robert/F` keys on `Name` holding 1, 2, 3..., and
        # a numeric-share test excluded the one column that said what it was.
        # Still requires the values to be mostly distinct, so a numeric
        # DESCRIPTOR called `id_energy` is not mistaken for the key.
        named = [c for c in df.columns
                 if (_match(c, "ligand") or _match(c, "ligand_name"))
                 and (_numeric_share(df[c]) < 0.9 or _mostly_distinct(c))]
        # A label-shaped column: mostly distinct, non-numeric values. Preferred
        # in first-seen order, since a spreadsheet's identifier is nearly always
        # its first column.
        shaped = [c for c in df.columns
                  if c not in named and _numeric_share(df[c]) < 0.5
                  and _mostly_distinct(c)]
        by_name = named + shaped
        result["candidates"]["ligand"] = by_name
        if by_name:
            result["ligand"] = by_name[0]
            result["identity_kind"] = "name"
            n_uniq = df[by_name[0]].astype(str).nunique(dropna=True)
            result["evidence"]["ligand"] = (
                f"no column parses as SMILES, so ligands are identified by the "
                f"'{by_name[0]}' column as text - {n_uniq} distinct identifiers "
                f"over {len(df)} rows. Matched exactly after trimming and case "
                f"folding; nothing chemical can be inferred from a name, so "
                f"enantiomer folding, the scaffold split, structure drawing and "
                f"the stereochemistry checks are unavailable.")

    # -- outcome columns ---------------------------------------------------- #
    for kind in OUTCOME_KINDS:
        hits = [c for c in df.columns
                if _match(c, kind) and c != result["ligand"] and _numeric_share(df[c]) > 0.5]
        result["candidates"][kind] = hits
        if hits:
            result[kind] = hits[0]
            result["evidence"][kind] = f"column name matches '{kind}' and values are numeric"

    # A published target very often matches none of the name patterns: the
    # benchmark sets call theirs `G_Exp`, `ddG`, `Spectral_Integral`, `Outcome`.
    # Offered as candidates rather than chosen, because guessing which numeric
    # column is the measurement and which are descriptors is exactly the guess
    # that should be the chemist's.
    result[GENERIC_OUTCOME] = None
    result["candidates"]["outcome_other"] = [
        c for c in df.columns
        if c != result["ligand"] and c not in (result["ee"], result["yield"])
        and _numeric_share(df[c]) > 0.5 and _match(c, "outcome_other")]
    # Chosen when there is no ee or yield at all. With one, the chemist has a
    # target already and a second guess would only get in the way; without one,
    # leaving this unset means the file cannot be modelled and the reason is not
    # obvious from anything on screen.
    if not (result["ee"] or result["yield"]) \
            and result["candidates"]["outcome_other"]:
        result[GENERIC_OUTCOME] = result["candidates"]["outcome_other"][0]
        result["evidence"][GENERIC_OUTCOME] = (
            f"no ee or yield column was found, so '{result[GENERIC_OUTCOME]}' is "
            f"taken as the target and modelled as itself - no ΔΔG‡ is derived "
            f"from it, because that transform is written for a bounded "
            f"percentage")

    # -- supporting columns ------------------------------------------------- #
    used = {result["ligand"], result["ee"], result["yield"]}
    for col in df.columns:
        if col in used:
            continue
        # A column whose NAME says it is an identifier is one whatever its dtype:
        # `ligandID` holding 30, 31, 32... is a caption, and requiring text here
        # left it unsuggested, so the chemist's next guess was "reaction id" -
        # which keys the row on the number and switches the structure features
        # off. Still requires mostly-distinct values, so a numeric descriptor
        # called `id_energy` is not mistaken for a caption.
        if result["ligand_name"] is None and _match(col, "ligand_name") \
                and (_numeric_share(df[col]) < 0.9
                     or df[col].astype(str).nunique(dropna=True)
                     >= max(2, int(0.8 * len(df)))):
            result["ligand_name"] = col
        elif _match(col, "reference"):
            result["reference"].append(col)
        elif _match(col, "notes"):
            result["notes"].append(col)
        elif _match(col, "group"):
            result["group"].append(col)

    # Content, not just names: any remaining column that reads as a label rather
    # than a measurement - a handful of repeated values, not numbers - is a
    # plausible grouping variable, whatever it is called. Guessing vocabulary
    # alone would miss `Ar`, `entry_type` or a column named after a substrate.
    labelled = used | {result["ligand_name"]} | set(result["reference"]) \
        | set(result["notes"]) | set(result["group"])
    for col in df.columns:
        if col in labelled or _numeric_share(df[col]) > 0.8:
            continue
        n_unique = df[col].astype(str).nunique(dropna=True)
        if 2 <= n_unique < len(df):
            result["group"].append(col)

    numeric_extra = [c for c in df.columns
                     if c not in used and _numeric_share(df[c]) > 0.8]
    result["numeric_other"] = numeric_extra
    # The same list under the name that now reaches a model. `numeric_other` was
    # written once and read nowhere, so a table whose descriptors were already in
    # it had no way to model them - and "my descriptors are already in my
    # spreadsheet" is a real workflow, arguably commoner than owning a curated
    # library. Offered, not selected: which numeric columns are descriptors and
    # which are further measurements is the chemist's call.
    # NEVER offer a column that could be the outcome. Detection runs before the
    # chemist picks the target, so the candidate target columns are still in
    # `numeric_extra` - and `ddG` was in the descriptor candidates for the very
    # dataset whose target is `ddG`. Accepting the defaults would then fit the
    # outcome on itself: a perfect model, a leak with no symptom, and the worst
    # failure this file could produce.
    never = (set(result["group"]) | set(result["reference"])
             | set(result["candidates"].get("outcome_other") or [])
             | {result["ee"], result["yield"], result["ligand"]}
             | set(result["candidates"].get("ee") or [])
             | set(result["candidates"].get("yield") or []))
    result["candidates"]["descriptor_columns"] = [
        c for c in numeric_extra if c not in never]
    result["candidates"]["descriptor_columns_excluded_as_possible_outcomes"] = [
        c for c in numeric_extra
        if c in (set(result["candidates"].get("outcome_other") or [])
                 | set(result["candidates"].get("ee") or [])
                 | set(result["candidates"].get("yield") or []))]
    result["descriptor_columns"] = []
    result["all_columns"] = list(df.columns)
    # The same guesses as annotations. Offered, never applied: every column
    # starts `ignore`, and the interface has a button to take these.
    result["suggested_columns"] = columns_from_legacy(
        result, result["identity_kind"], list(df.columns))
    return result


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #
def _smiles_issues(df: pd.DataFrame, lig: str, check: dict, canon: list,
                   issues: list, summary: dict, dropped: bool = True) -> None:
    """The checks that only mean anything for a structure column.

    Extracted so `validate` can skip all of them under a name key. Running them
    anyway produced two blocking errors on every benchmark file - "29 of 29
    ligand entries could not be read as a structure" and "only 0 rows have both a
    valid ligand and an ee value" - both true about SMILES parsing and both the
    wrong question to ask of a table of identifiers.
    """
    bad = [i + 2 for i, c in enumerate(canon) if c is None]
    if bad:
        sev = "error" if len(bad) > 0.5 * len(df) else "warning"
        reasons: dict[str, int] = {}
        for u in check["unreadable"]:
            reasons[u["reason"]] = reasons.get(u["reason"], 0) + 1
        detail = "; ".join(f"{n}× {r}" for r, n in
                           sorted(reasons.items(), key=lambda kv: -kv[1])[:3])
        examples = ", ".join(f"row {u['row'] + 2}: {u['value']!r}"
                             for u in check["unreadable"][:3])
        issues.append(Issue(
            "INVALID_SMILES", sev if dropped else "warning",
            f"{len(bad)} of {len(df)} entries in '{lig}' could not be read as a "
            f"structure ({detail}).",
            (f"These rows are dropped, and their molecules will be missing from "
             f"every model. Fix them in the file and upload again. "
             if dropped else
             f"The row is kept - the reaction has other inputs - and the value "
             f"is treated as text in the row key. A descriptor database cannot "
             f"be looked up for it; a one-hot encoder treats it as a level. ")
            + f"First few — {examples}.",
            column=lig, rows=bad))

    # Salts and counterions: a likely cause of a ligand later being reported as
    # absent from the descriptor library when it is present as the free base.
    frags = chem.fragment_report([c for c in canon if c])
    if frags["n_multi_fragment"]:
        summary["fragments"] = frags
        issues.append(Issue(
            "MULTI_FRAGMENT_LIGAND", "warning",
            f"{frags['n_multi_fragment']} structure(s) in '{lig}' describe more "
            f"than one disconnected species — usually a salt or counterion.",
            "A descriptor library almost certainly stores the free molecule, so "
            "these will be reported as having no descriptors. Strip the "
            "counterion in your file, or use chem.largest_fragment().",
            column=lig))


def validate(df: pd.DataFrame, mapping: dict,
             identity_kind: str = identity.DEFAULT_KIND
             ) -> tuple[list[Issue], dict]:
    """Check the column annotations against the file. Returns issues + summary.

    Reads `mapping["columns"]`, or translates a pre-annotation mapping. The
    structure checks run on every column keyed by SMILES; the identifier checks
    on an id column or a lone text input; the replicate count comes from
    `reaction_keys`, the same function the tidy table uses.
    """
    issues: list[Issue] = []
    summary: dict = {"n_rows": int(len(df))}

    try:
        columns = annotations_for(df.columns, mapping, identity_kind)
        desc = describe_key(columns)
    except ValueError as e:
        issues.append(Issue("BAD_COLUMN_ROLE", "error", str(e),
                            "Correct the annotation under 'What each column is'."))
        return issues, summary
    summary["key"] = desc
    structure_cols = [c for c in desc["inputs"]
                      if columns[c].get("identity") == "smiles"]
    labels = [(c, a["kind"]) for c, a in columns.items() if a["role"] == "label"]

    if structure_cols and not chem.rdkit_available():
        issues.append(Issue(
            "RDKIT_MISSING", "error",
            "RDKit is not installed, so structures cannot be identified. Every "
            "structure column is keyed on its canonical SMILES, and without "
            "RDKit two spellings of the same molecule - 'c1ccncc1' and "
            "'C1=CC=CN=C1' - do not match. Descriptor lookup would report "
            "molecules as absent from the library when they are present.",
            "Install it: pip install rdkit. Descriptor lookup and coverage "
            "refuse to run until you do."))

    if desc["kind"] is None:
        issues.append(Issue(
            "NO_LIGAND_COLUMN", "error",
            "No column is annotated as a reaction input or as the reaction "
            "identifier, so nothing says what a row is.",
            "Mark the columns that describe the reaction - the ligand, a "
            "substrate, a solvent, a temperature - as inputs, or one column as "
            "the reaction id. Everything starts ignored on purpose.",
            rows=[]))
        return issues, summary

    # -- structure columns: every one, not only the key ----------------------- #
    summary["structure_columns"] = {}
    for c in structure_cols:
        check = chem.validate_smiles_column(df[c].astype("object"), c)
        sub: dict = {"smiles_check": {k: v for k, v in check.items()
                                      if k != "canonical"}}
        # A row whose ONLY input does not parse has no molecule and is dropped;
        # in a multi-input reaction the value stays as text and the row is kept.
        _smiles_issues(df, c, check, check["canonical"], issues, sub,
                       dropped=(desc["kind"] == "smiles"))
        summary["structure_columns"][c] = sub
    if desc["kind"] == "smiles":
        summary["smiles_check"] = summary["structure_columns"][
            desc["columns"][0]]["smiles_check"]

    # -- a text key: blanks and case collisions ------------------------------ #
    if desc["kind"] in ("id", "name"):
        col = desc["columns"][0]
        raw = df[col].astype("object")
        keys = [identity.key(v, "name") for v in raw]
        blank = [i + 2 for i, k in enumerate(keys) if k is None]
        if blank:
            issues.append(Issue(
                "BLANK_LIGAND_IDENTIFIER",
                "error" if len(blank) > 0.5 * len(df) else "warning",
                f"{len(blank)} of {len(df)} rows have no value in '{col}'.",
                "These rows are dropped, because there is nothing to key them "
                "on. Fill the value in the file and upload again.",
                column=col, rows=blank))
        coll = identity.collisions(raw.tolist(), "name")
        summary["identity_collisions"] = coll
        if coll.get("n_merged"):
            issues.append(Issue(
                "IDENTIFIERS_DIFFER_ONLY_BY_CASE", "warning", coll["note"],
                "If those really are different, make the labels differ by more "
                "than case or spacing. If they are the same, this is correct "
                "and their rows are replicates.",
                column=col))

    # -- the key and how often it repeats ------------------------------------ #
    try:
        keys, krep = reaction_keys(df, columns)
    except ValueError as e:
        issues.append(Issue("BAD_REACTION_KEY", "error", str(e),
                            "Change the annotation so every row has a key."))
        return issues, summary
    summary["identity_kind"] = desc["identity_kind"]
    summary["key"] = krep["key"]
    summary["replicates"] = krep["replicates"]
    summary["rows_dropped_by_column"] = krep["rows_dropped_by_column"]
    summary["values_not_structures_by_column"] = krep["values_not_structures_by_column"]
    rep = krep["replicates"]
    summary["n_valid_ligands"] = rep["n_rows"]
    summary["n_unique_ligands"] = rep["n_reactions"]
    noun = "molecule" if desc["kind"] in ("smiles", "name") else "reaction"
    if rep["n_reactions_with_several_measurements"]:
        issues.append(Issue(
            "REPEATED_REACTIONS", "info",
            f"{rep['n_reactions_with_several_measurements']} of "
            f"{rep['n_reactions']} {noun}s carry more than one measurement "
            f"({rep['n_rows_in_repeated_reactions']} rows).",
            "They are averaged unless you say otherwise under 'Repeated "
            f"{noun}s'."))
    span = (rep.get("by_id_vs_inputs") or {}).get(
        "n_ids_spanning_several_input_combinations", 0)
    if span:
        issues.append(Issue(
            "ID_SPANS_SEVERAL_INPUT_COMBINATIONS", "warning",
            f"{span} reaction id(s) cover rows whose inputs differ, so the id "
            f"is not a reaction identifier.",
            "Under 'average the replicates' different reactions would be "
            "pooled. Ignore the id column and key on the inputs, or keep every "
            "row separately.", column=desc["columns"][0]))

    # -- labels -------------------------------------------------------------- #
    if not labels:
        issues.append(Issue(
            "NO_OUTCOME_COLUMN", "info",
            "No column is annotated as a label (ee, yield or another "
            "measurement).",
            "Proceed in virtual-screening mode (predict with a saved model), "
            "or annotate a label column to train a new model."))
    for kind in OUTCOME_KINDS:
        dup = [c for c, k in labels if k == kind]
        if len(dup) > 1:
            issues.append(Issue(
                "DUPLICATE_LABEL_KIND", "error",
                f"{len(dup)} columns are annotated as '{kind}' "
                f"({', '.join(dup)}); only one can be.",
                "Mark the second as 'other' to keep it under its own name, or "
                "ignore it.", column=dup[1]))
    for col, kind in labels:
        if kind == "other" and col in RESERVED_COLUMNS:
            issues.append(Issue(
                "LABEL_NAME_RESERVED", "error",
                f"'{col}' cannot be a label under its own name: the tidy table "
                f"uses that name for itself.",
                "Rename the column in the file, or annotate it as 'ee' or "
                "'yield' if that is what it is.", column=col))
    for col, kind in labels:
        num = pd.to_numeric(df[col], errors="coerce")
        nonnum = [i + 2 for i in np.flatnonzero(num.isna().to_numpy()
                                                & df[col].notna().to_numpy())]
        if nonnum:
            issues.append(Issue(
                "OUTCOME_NON_NUMERIC", "warning",
                f"{len(nonnum)} values in '{col}' are not numbers "
                f"(e.g. {df[col].iloc[nonnum[0] - 2]!r}).",
                "Replace text like 'n.d.' or '>99' with a number or leave the "
                "cell empty.", column=col, rows=nonnum))
        missing = [i + 2 for i in np.flatnonzero(num.isna().to_numpy())]
        if missing:
            issues.append(Issue(
                "OUTCOME_MISSING", "warning",
                f"{len(missing)} rows have no usable value in '{col}'.",
                "Those rows are dropped when modelling this outcome.",
                column=col, rows=missing))
        good = num.dropna()
        target = kind if kind in OUTCOME_KINDS else col
        if len(good):
            lo, hi = float(good.min()), float(good.max())
            summary.setdefault("outcomes", {})[target] = {
                "column": col, "kind": kind, "n": int(len(good)), "min": lo,
                "max": hi, "mean": float(good.mean()),
                "std": float(good.std(ddof=1)) if len(good) > 1 else 0.0,
                "scale_guess": "fraction_0_1" if hi <= 1.001 else "percent_0_100",
            }
            if kind in OUTCOME_KINDS and (hi > 100.5 or lo < -100.5):
                issues.append(Issue(
                    "OUTCOME_OUT_OF_RANGE", "warning",
                    f"'{col}' ranges {lo:g} to {hi:g}, outside the usual 0-100 "
                    f"for {kind}.",
                    "Check the units. Negative ee is fine if you encode both "
                    "enantiomers.", column=col))
            if len(good) >= 3 and good.std(ddof=1) < 1e-9:
                issues.append(Issue(
                    "OUTCOME_CONSTANT", "error",
                    f"Every value in '{col}' is the same ({lo:g}).",
                    "A model cannot be trained on a constant outcome.",
                    column=col))
        n_usable = int((num.notna() & keys.notna()).sum())
        if n_usable < 10:
            issues.append(Issue(
                "TOO_FEW_ROWS", "error" if n_usable < 5 else "warning",
                f"Only {n_usable} rows have both a usable key and a value in "
                f"'{col}'.",
                f"At least ~15-20 {noun}s are needed for a model worth trusting.",
                column=col))

    summary["mode"] = "train" if labels else "virtual_screening"
    return issues, summary


# --------------------------------------------------------------------------- #
# normalisation
# --------------------------------------------------------------------------- #
def build_clean_table(df: pd.DataFrame, mapping: dict,
                      replicate_policy: str = "mean",
                      identity_kind: str = identity.DEFAULT_KIND,
                      temperature_k: float | None = None
                      ) -> tuple[pd.DataFrame, dict]:
    """Produce the tidy table the rest of the pipeline uses.

    Columns: `ligand_smiles` (the row key), `ligand_input`, `ligand_name`, the
    labels (`ee`, `yield`, and every other label under its own name), then
    EVERY other column of the file under its own name - untouched, except that
    labels and numeric-keyed inputs are coerced to numbers.

    The key column keeps the name `ligand_smiles` whatever composes it - one
    structure's canonical SMILES, an identifier, or the joined inputs of a
    reaction - because every saved model, cache entry and run folder on disk
    reads it. What it is made of travels beside it as `report["key"]`, and the
    chemistry-dependent features check that rather than sniffing the values.
    Renaming the column would have been tidier and would have invalidated
    every model already saved.
    """
    columns = annotations_for(df.columns, mapping, identity_kind)
    keys, krep = reaction_keys(df, columns)
    desc = krep["key"]
    id_kind = desc["identity_kind"]

    # Columns are collected in a dict and made into a frame once at the end:
    # a 500-column BUNNY sheet added one column at a time fragments the frame
    # and pandas warns on every insert, which read as a crash in the server log.
    out: dict = {}
    # The raw value the key was made from. For a reaction there is no one cell,
    # so the composed key stands in: it is readable ("CCO | DMSO | 80").
    if desc["kind"] in ("id", "smiles", "name"):
        out["ligand_input"] = df[desc["columns"][0]].astype("object")
    else:
        out["ligand_input"] = keys.astype("object")
    out["ligand_smiles"] = keys
    names = [c for c, a in columns.items() if a["role"] == "name"]
    if names:
        out["ligand_name"] = df[names[0]].astype("object")

    report: dict = {"rows_in": int(len(df)), "replicate_policy": replicate_policy,
                    "key": desc, "columns": columns, "label_columns": {}}

    # -- labels. ee and yield keep their reserved names; every other label is
    # kept under its own, and nothing is derived from it (the ee transform is
    # written for a bounded percentage; a barrier in kcal/mol is already the
    # quantity the descriptors act on).
    labels = [(c, a["kind"]) for c, a in columns.items() if a["role"] == "label"]
    written: set = set()
    for col, kind in labels:
        target = kind if kind in OUTCOME_KINDS else col
        if target in report["label_columns"]:
            raise ValueError(
                f"Two columns are annotated as '{kind}' "
                f"({report['label_columns'][target]['column']} and {col}). "
                f"Only one can be; mark the other as 'other' or ignore it.")
        if kind == "other" and col in RESERVED_COLUMNS:
            raise ValueError(
                f"'{col}' cannot be a label under its own name: the tidy table "
                f"uses that name for itself. Rename the column, or annotate it "
                f"as 'ee' or 'yield' if that is what it is.")
        out[target] = pd.to_numeric(df[col], errors="coerce")
        report["label_columns"][target] = {"kind": kind, "column": col}
        written.add(col)
    others = [t for t, v in report["label_columns"].items() if v["kind"] == "other"]
    if others:
        report["generic_outcome_columns"] = others
        report["generic_outcome_column"] = others[0]        # older readers

    # -- every other column, under its own name. Untouched so `clean.csv` keeps
    # the raw value - a one-hot `solvent`, a leave-one-group-out `batch` - and
    # coerced only where the annotation says the column IS a number.
    renamed: dict = {}
    for col in df.columns:
        if col in written or col in names:
            continue
        target = col
        if col in RESERVED_COLUMNS or col in out:
            target = f"{col}_in_file"
            renamed[col] = target
        a = columns[col]
        if a["role"] in ("input", "descriptor") and a.get("identity") == "numeric":
            out[target] = pd.to_numeric(df[col], errors="coerce")
        else:
            out[target] = df[col]
    report["columns_renamed_in_file"] = renamed
    if "ddg" in renamed:
        report["ddg_column_renamed"] = (
            "A column in your file was already called 'ddg'. It has been kept "
            "as 'ddg_in_file' and is not modelled; the 'ddg' this app models is "
            "computed from your ee column with the full-precision gas constant. "
            "See ingest.DERIVED_OUTCOMES.")

    # The row number in the uploaded sheet, so a message can name it. Taken
    # from the index rather than the position, because rows the chemist
    # removed on the Structures gallery are dropped before this point and a
    # positional count would then renumber every row after the first gap.
    if pd.api.types.is_integer_dtype(pd.Index(df.index)):
        out["source_row"] = [int(i) + 2 for i in df.index]
    else:
        out["source_row"] = [i + 2 for i in range(len(df))]
    out = pd.DataFrame(out, index=df.index)
    dropped = out["ligand_smiles"].isna()
    report["identity_kind"] = id_kind
    report["identity"] = identity.describe(id_kind)
    report["rows_dropped_invalid_smiles"] = int(dropped.sum())
    report["rows_dropped_unusable_key"] = int(dropped.sum())
    report["rows_dropped_by_column"] = krep["rows_dropped_by_column"]
    report["rows_all_inputs_blank"] = krep["rows_all_inputs_blank"]
    report["values_not_structures_by_column"] = krep["values_not_structures_by_column"]
    report["rows_dropped_reason"] = (
        "unreadable SMILES" if desc["kind"] == "smiles"
        else "blank identifier" if desc["kind"] in ("id", "name")
        else "an unreadable structure, or every input blank")
    if id_kind == "name":
        # Case folding is the one normalisation that can merge labels a chemist
        # meant to keep apart, and the symptom is a replicate count nobody asked
        # for. Reported rather than left to be discovered.
        report["identity_collisions"] = identity.collisions(
            out["ligand_input"].tolist(), id_kind)
    out = out[~dropped].copy()
    report["replicates"] = krep["replicates"]

    numeric = [t for t in report["label_columns"] if t in out.columns]
    if replicate_policy in ("mean", "median") and numeric:
        agg = {c: (replicate_policy if c in numeric else "first")
               for c in out.columns if c != "ligand_smiles"}
        out["n_replicates"] = 1
        grouped = out.groupby("ligand_smiles", as_index=False, sort=False).agg(
            {**{c: agg[c] for c in out.columns
                if c not in ("ligand_smiles", "n_replicates")},
             "n_replicates": "size"})
        report["rows_merged_as_replicates"] = int(len(out) - len(grouped))
        out = grouped
    elif replicate_policy == "first":
        before = len(out)
        out = out.drop_duplicates("ligand_smiles", keep="first")
        report["rows_merged_as_replicates"] = int(before - len(out))
    else:
        report["rows_merged_as_replicates"] = 0

    out = out.reset_index(drop=True)
    report["rows_out"] = int(len(out))

    # ΔΔG‡, derived from the ee column that survives replicate aggregation.
    # Deliberately after the aggregation, not before: ee is the measurement, so
    # the mean of the replicate ee values is the quantity to convert. Converting
    # first and averaging ΔΔG‡ would average a non-linear function of the
    # measurement and give a different number with no experimental meaning.
    if "ee" in out.columns:
        conv = thermo.convert_column(
            out["ee"].tolist(),
            temperature_k=(float(temperature_k) if temperature_k is not None
                           else thermo.DEFAULT_TEMPERATURE_K))
        out["ddg"] = pd.to_numeric(pd.Series(conv["ddg_kcal"], index=out.index),
                                   errors="coerce")
        report["ddg_conversion"] = {
            "derived_from": "ee",
            "n_converted": conv["n_converted"],
            "n_unusable": conv["n_unusable"],
            # 100% ee is a detection limit, not a number, so it is refused and the
            # row keeps its ee and gets a blank ΔΔG‡. The outcome-NaN filter in
            # the pipeline then drops it from a ΔΔG‡ run only.
            "refused": conv["refused"],
            "notes": conv["notes"][:20],
            "temperature_k": conv["temperature_k"],
            "constants": conv["constants"],
            "censored_policy": conv["censored_policy"],
            "note": "Computed by this app from the ee column. A ddg column in the "
                    "uploaded file is ignored - see ingest.DERIVED_OUTCOMES.",
        }
    return out, report
