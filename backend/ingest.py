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
    "ligand_name": [r"\bname\b", r"\bid\b", r"\blabel\b", r"\bligand[_ ]?name\b",
                    r"\bcompound\b", r"\bcode\b"],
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
        if result["ligand_name"] is None and _match(col, "ligand_name") \
                and _numeric_share(df[col]) < 0.9:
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
    return result


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #
def _smiles_issues(df: pd.DataFrame, lig: str, check: dict, canon: list,
                   issues: list, summary: dict) -> None:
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
            "INVALID_SMILES", sev,
            f"{len(bad)} of {len(df)} ligand entries could not be read as a "
            f"structure ({detail}).",
            f"These rows are dropped, and their ligands will be missing from "
            f"every model. Fix them in the file and upload again. First few — "
            f"{examples}.",
            column=lig, rows=bad))

    # Salts and counterions: a likely cause of a ligand later being reported as
    # absent from the descriptor library when it is present as the free base.
    frags = chem.fragment_report([c for c in canon if c])
    if frags["n_multi_fragment"]:
        summary["fragments"] = frags
        issues.append(Issue(
            "MULTI_FRAGMENT_LIGAND", "warning",
            f"{frags['n_multi_fragment']} ligand(s) describe more than one "
            f"disconnected species — usually a salt or counterion.",
            "The descriptor library almost certainly stores the free ligand, so "
            "these will be reported as having no descriptors. Strip the "
            "counterion in your file, or use chem.largest_fragment().",
            column=lig))


def validate(df: pd.DataFrame, mapping: dict,
             identity_kind: str = identity.DEFAULT_KIND
             ) -> tuple[list[Issue], dict]:
    """Check a (possibly user-corrected) column mapping. Returns issues + summary."""
    issues: list[Issue] = []
    lig = mapping.get("ligand")
    outcomes = [k for k in (*OUTCOME_KINDS, GENERIC_OUTCOME) if mapping.get(k)]
    summary: dict = {"n_rows": int(len(df))}

    if not chem.rdkit_available():
        issues.append(Issue(
            "RDKIT_MISSING", "error",
            "RDKit is not installed, so ligands cannot be identified. Every "
            "ligand is keyed on its canonical SMILES, and without RDKit two "
            "spellings of the same molecule — 'c1ccncc1' and 'C1=CC=CN=C1' — "
            "do not match. Descriptor lookup would report ligands as absent "
            "from the library when they are present.",
            "Install it: pip install rdkit. Descriptor lookup and coverage "
            "refuse to run until you do."))

    # -- ligand column ------------------------------------------------------ #
    if not lig:
        issues.append(Issue(
            "NO_LIGAND_COLUMN", "error",
            "No column of ligand structures was found.",
            "Add a column of SMILES strings, or pick the right column below.",
            rows=[]))
        return issues, summary
    if lig not in df.columns:
        issues.append(Issue("UNKNOWN_COLUMN", "error",
                            f"Column '{lig}' is not in the file.",
                            "Choose one of the listed columns.", column=lig))
        return issues, summary

    raw = df[lig].astype("object")

    # Under a name key there is no structure to validate, and running the SMILES
    # checks anyway produced two BLOCKING errors on every benchmark file - "29 of
    # 29 ligand entries could not be read as a structure" and "only 0 rows have
    # both a valid ligand and an ee value". Both were true statements about
    # SMILES parsing and both were the wrong question.
    id_kind = identity.clean_kind(identity_kind)
    if id_kind != "smiles":
        keys = [identity.key(v, id_kind) for v in raw]
        blank = [i + 2 for i, k in enumerate(keys) if k is None]
        summary["identity_kind"] = id_kind
        summary["n_valid_ligands"] = int(sum(k is not None for k in keys))
        summary["n_unique_ligands"] = len({k for k in keys if k is not None})
        if blank:
            issues.append(Issue(
                "BLANK_LIGAND_IDENTIFIER",
                "error" if len(blank) > 0.5 * len(df) else "warning",
                f"{len(blank)} of {len(df)} rows have no identifier in "
                f"'{lig}'.",
                "These rows are dropped, because there is nothing to match them "
                "on. Fill the identifier in the file and upload again.",
                column=lig, rows=blank))
        coll = identity.collisions(raw.tolist(), id_kind)
        summary["identity_collisions"] = coll
        if coll.get("n_merged"):
            issues.append(Issue(
                "IDENTIFIERS_DIFFER_ONLY_BY_CASE", "warning",
                coll["note"],
                "If those really are different ligands, make their labels differ "
                "by more than case or spacing. If they are the same ligand, this "
                "is correct and their rows are replicates.",
                column=lig))
        canon = keys                # the identity keys play the same role below
    else:
        canon = None

    # Full validation of the ligand column, now that the user has told us which
    # column it is. Reasons are reported per row, because "could not be parsed"
    # and "impossible valence" call for different corrections. Skipped entirely
    # under a name key: there is no structure to parse, and running these anyway
    # produced two BLOCKING errors on every benchmark file - "29 of 29 ligand
    # entries could not be read as a structure" and "only 0 rows have both a
    # valid ligand and an ee value". Both true about SMILES parsing, both the
    # wrong question.
    if canon is None:
        check = chem.validate_smiles_column(raw, lig)
        canon = check["canonical"]
        summary["smiles_check"] = {k: v for k, v in check.items()
                                   if k != "canonical"}
        _smiles_issues(df, lig, check, canon, issues, summary)

    ser = pd.Series(canon)
    dup_mask = ser.duplicated(keep=False) & ser.notna()
    if dup_mask.any():
        issues.append(Issue(
            "DUPLICATE_LIGANDS", "warning",
            f"{int(dup_mask.sum())} rows share "
            f"{'a structure' if id_kind == 'smiles' else 'an identifier'} with "
            f"another row ({ser[dup_mask].nunique()} distinct duplicated "
            f"ligands).",
            "Replicates are averaged unless you say otherwise on the next screen.",
            column=lig, rows=[i + 2 for i in np.flatnonzero(dup_mask.to_numpy())]))
    summary["n_unique_ligands"] = int(ser.dropna().nunique())
    summary["n_valid_ligands"] = int(sum(c is not None for c in canon))

    # -- outcomes ----------------------------------------------------------- #
    if not outcomes:
        issues.append(Issue(
            "NO_OUTCOME_COLUMN", "info",
            "No yield or ee column was found - only ligands.",
            "Proceed in virtual-screening mode (predict with a saved model), "
            "or map an outcome column to train a new model."))
    for kind in outcomes:
        col = mapping[kind]
        if col not in df.columns:
            issues.append(Issue("UNKNOWN_COLUMN", "error",
                                f"Column '{col}' is not in the file.",
                                "Choose one of the listed columns.", column=col))
            continue
        num = pd.to_numeric(df[col], errors="coerce")
        nonnum = [i + 2 for i in np.flatnonzero(num.isna().to_numpy() & df[col].notna().to_numpy())]
        if nonnum:
            issues.append(Issue(
                "OUTCOME_NON_NUMERIC", "warning",
                f"{len(nonnum)} values in '{col}' are not numbers "
                f"(e.g. {df[col].iloc[nonnum[0] - 2]!r}).",
                "Replace text like 'n.d.' or '>99' with a number or leave the cell empty.",
                column=col, rows=nonnum))
        missing = [i + 2 for i in np.flatnonzero(num.isna().to_numpy())]
        if missing:
            issues.append(Issue(
                "OUTCOME_MISSING", "warning",
                f"{len(missing)} rows have no usable {kind} value.",
                "Those rows are dropped when modelling this outcome.",
                column=col, rows=missing))

        good = num.dropna()
        if len(good):
            lo, hi = float(good.min()), float(good.max())
            summary.setdefault("outcomes", {})[kind] = {
                "column": col, "n": int(len(good)), "min": lo, "max": hi,
                "mean": float(good.mean()), "std": float(good.std(ddof=1)) if len(good) > 1 else 0.0,
                "scale_guess": "fraction_0_1" if hi <= 1.001 else "percent_0_100",
            }
            if hi > 100.5 or lo < -100.5:
                issues.append(Issue(
                    "OUTCOME_OUT_OF_RANGE", "warning",
                    f"'{col}' ranges {lo:g} to {hi:g}, outside the usual 0-100 for {kind}.",
                    "Check the units. Negative ee is fine if you encode both enantiomers.",
                    column=col))
            if len(good) >= 3 and good.std(ddof=1) < 1e-9:
                issues.append(Issue(
                    "OUTCOME_CONSTANT", "error",
                    f"Every value in '{col}' is the same ({lo:g}).",
                    "A model cannot be trained on a constant outcome.", column=col))

        n_usable = int((num.notna() & pd.Series([c is not None for c in canon])).sum())
        if n_usable < 10:
            issues.append(Issue(
                "TOO_FEW_ROWS", "error" if n_usable < 5 else "warning",
                f"Only {n_usable} rows have both a valid ligand and a {kind} value.",
                "At least ~15-20 ligands are needed for a model worth trusting.",
                column=col))

    summary["mode"] = "train" if outcomes else "virtual_screening"
    return issues, summary


# --------------------------------------------------------------------------- #
# normalisation
# --------------------------------------------------------------------------- #
def build_clean_table(df: pd.DataFrame, mapping: dict,
                      replicate_policy: str = "mean",
                      identity_kind: str = identity.DEFAULT_KIND
                      ) -> tuple[pd.DataFrame, dict]:
    """Produce the tidy table the rest of the pipeline uses.

    Columns: ligand_smiles (the identity key), ligand_input, ligand_name, ee,
             yield, plus any reference/notes columns carried through untouched.

    `identity_kind` is `"smiles"` - the default, and the right answer whenever
    structures are available - or `"name"` for a table that carries no structure
    column at all. The key column keeps the name `ligand_smiles` under both,
    because every saved model, cache entry and run folder on disk reads it; the
    mode travels beside it as `identity_kind` and the chemistry-dependent
    features check that rather than sniffing the values. Renaming the column
    would have been tidier and would have invalidated every model already saved.
    """
    lig = mapping["ligand"]
    # NOT `kind`: a few lines below, `for kind in OUTCOME_KINDS` rebinds that
    # name, so reading it after the loop gave "yield".
    id_kind = identity.clean_kind(identity_kind)
    out = pd.DataFrame(index=df.index)
    out["ligand_input"] = df[lig].astype("object")
    # `identity.key` and not a local normalisation: the descriptor store computes
    # its join key with the same function, and two normalisations differing by a
    # strip() would join to nothing and present as "every ligand is missing".
    out["ligand_smiles"] = [identity.key(v, id_kind) for v in out["ligand_input"]]
    if mapping.get("ligand_name"):
        out["ligand_name"] = df[mapping["ligand_name"]].astype("object")

    report = {"rows_in": int(len(df)), "replicate_policy": replicate_policy}
    for kind in OUTCOME_KINDS:
        if mapping.get(kind):
            out[kind] = pd.to_numeric(df[mapping[kind]], errors="coerce")
    # Copied straight through under its own name. Note what is deliberately NOT
    # done: no ΔΔG‡ is derived from it. `ee` is a bounded percentage and the
    # transform is written for that; a barrier in kcal/mol or a rate constant is
    # already the quantity the descriptors act on.
    if mapping.get(GENERIC_OUTCOME):
        out[GENERIC_OUTCOME] = pd.to_numeric(
            df[mapping[GENERIC_OUTCOME]], errors="coerce")
        report["generic_outcome_column"] = mapping[GENERIC_OUTCOME]
    for col in (mapping.get("reference", []) + mapping.get("notes", [])
                + mapping.get("group", [])):
        if col in df.columns:
            out[col] = df[col]
    for col in mapping.get("keep_numeric", []):
        if col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce")
    # Descriptors that are already in the spreadsheet. Carried through under
    # their own name so `features.matrix_from_table` can read them off the tidy
    # table - `keep_numeric` reached `clean.csv` and was never seen by the matrix
    # builder, which is why "my descriptors are in my file" was impossible.
    for col in mapping.get("descriptor_columns", []):
        if col in df.columns and col not in out.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce")
    # Columns with a per-column encoder. Only the `numeric` ones are coerced:
    # running `to_numeric` over a `solvent` column would turn it into NaN, and
    # the one-hot encoder that is meant to read it would then see nothing. The
    # rest are copied untouched, like reference/notes/group, so `clean.csv`
    # keeps the raw value - which is also what leave-one-group-out needs.
    for col, spec in (mapping.get("column_encoders") or {}).items():
        if col not in df.columns or col in out.columns:
            continue
        kind = (spec or {}).get("encoder") if isinstance(spec, dict) else spec
        if kind in (None, "", "numeric"):
            out[col] = pd.to_numeric(df[col], errors="coerce")
        elif kind != "drop":
            out[col] = df[col]

    out["source_row"] = [i + 2 for i in range(len(df))]
    dropped = out["ligand_smiles"].isna()
    # Under `name` an unusable cell is a blank one, not an unreadable structure -
    # reporting "invalid SMILES" for an empty identifier names the wrong cause and
    # sends the user looking for a chemistry problem they do not have. Both keys
    # are written so an older reader still finds the one it expects.
    report["identity_kind"] = id_kind
    report["identity"] = identity.describe(id_kind)
    report["rows_dropped_invalid_smiles"] = int(dropped.sum())
    report["rows_dropped_unusable_key"] = int(dropped.sum())
    report["rows_dropped_reason"] = (
        "unreadable SMILES" if id_kind == "smiles" else "blank identifier")
    if id_kind == "name":
        # Case folding is the one normalisation that can merge labels a chemist
        # meant to keep apart, and the symptom is a replicate count nobody asked
        # for. Reported rather than left to be discovered.
        report["identity_collisions"] = identity.collisions(
            out["ligand_input"].tolist(), id_kind)
    out = out[~dropped].copy()

    numeric = [k for k in (*OUTCOME_KINDS, GENERIC_OUTCOME) if k in out.columns]
    if replicate_policy in ("mean", "median") and numeric:
        agg = {c: (replicate_policy if c in numeric else "first")
               for c in out.columns if c != "ligand_smiles"}
        agg["n_replicates"] = "size"
        out["n_replicates"] = 1
        grouped = out.groupby("ligand_smiles", as_index=False, sort=False).agg(
            {**{c: agg[c] for c in out.columns if c not in ("ligand_smiles", "n_replicates")},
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
        # A reference/notes/numeric column the user carried through may itself be
        # called `ddg`. Renaming it is the safe direction: overwriting it would
        # silently replace their numbers with ours under the same heading, and
        # dropping it would lose data they asked to keep.
        if "ddg" in out.columns:
            out = out.rename(columns={"ddg": "ddg_in_file"})
            report["ddg_column_renamed"] = (
                "A column in your file was already called 'ddg'. It has been kept "
                "as 'ddg_in_file' and is not modelled; the 'ddg' this app models "
                "is computed from your ee column with the full-precision gas "
                "constant. See ingest.DERIVED_OUTCOMES.")
        conv = thermo.convert_column(out["ee"].tolist())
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
