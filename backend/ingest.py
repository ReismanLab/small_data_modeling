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

from . import chem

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
OUTCOME_KINDS = ("ee", "yield")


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
# reading
# --------------------------------------------------------------------------- #
def read_table(path: str | Path, sheet: str | int | None = None,
               header: int = 0) -> tuple[pd.DataFrame, dict]:
    """Read csv/tsv/xlsx into a dataframe plus a small record of how.

    `header` is the 0-based row holding the column names. It is not always row 0:
    the BUNNY case-study sheets carry a numeric index row there, and reading them
    with the default turns every column name into an integer. Recorded in `info`
    so a run can say which row it believed.
    """
    path = Path(path)
    ext = path.suffix.lower()
    info: dict = {"filename": path.name, "extension": ext, "header_row": header}

    if ext in (".xlsx", ".xlsm", ".xls"):
        book = pd.ExcelFile(path)
        info["sheets"] = list(book.sheet_names)
        chosen = sheet if sheet is not None else book.sheet_names[0]
        df = book.parse(chosen, header=header)
        info["sheet_used"] = str(chosen)
        info["reader"] = "pandas.ExcelFile.parse"
    else:
        sep = "\t" if ext in (".tsv", ".tab") else None
        df = pd.read_csv(path, sep=sep, engine="python", header=header)
        info["reader"] = "pandas.read_csv"
        info["separator"] = sep or "sniffed"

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
    if scores:
        best = max(scores, key=scores.get)
        result["ligand"] = best
        result["evidence"]["ligand"] = (
            f"{chem.smiles_fraction(df[best].tolist()):.0%} of values parse as SMILES"
            + ("" if chem.rdkit_available() else " (heuristic; RDKit not installed)")
        )

    # -- outcome columns ---------------------------------------------------- #
    for kind in OUTCOME_KINDS:
        hits = [c for c in df.columns
                if _match(c, kind) and c != result["ligand"] and _numeric_share(df[c]) > 0.5]
        result["candidates"][kind] = hits
        if hits:
            result[kind] = hits[0]
            result["evidence"][kind] = f"column name matches '{kind}' and values are numeric"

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
    result["all_columns"] = list(df.columns)
    return result


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #
def validate(df: pd.DataFrame, mapping: dict) -> tuple[list[Issue], dict]:
    """Check a (possibly user-corrected) column mapping. Returns issues + summary."""
    issues: list[Issue] = []
    lig = mapping.get("ligand")
    outcomes = [k for k in OUTCOME_KINDS if mapping.get(k)]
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

    # Full validation of the ligand column, now that the user has told us which
    # column it is. Reasons are reported per row, because "could not be parsed"
    # and "impossible valence" call for different corrections.
    raw = df[lig].astype("object")
    check = chem.validate_smiles_column(raw, lig)
    canon = check["canonical"]
    summary["smiles_check"] = {k: v for k, v in check.items() if k != "canonical"}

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
    summary["n_valid_ligands"] = int(sum(c is not None for c in canon))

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

    ser = pd.Series(canon)
    dup_mask = ser.duplicated(keep=False) & ser.notna()
    if dup_mask.any():
        issues.append(Issue(
            "DUPLICATE_LIGANDS", "warning",
            f"{int(dup_mask.sum())} rows share a structure with another row "
            f"({ser[dup_mask].nunique()} distinct duplicated ligands).",
            "Replicates are averaged unless you say otherwise on the next screen.",
            column=lig, rows=[i + 2 for i in np.flatnonzero(dup_mask.to_numpy())]))
    summary["n_unique_ligands"] = int(ser.dropna().nunique())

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
                      replicate_policy: str = "mean") -> tuple[pd.DataFrame, dict]:
    """Produce the tidy table the rest of the pipeline uses.

    Columns: ligand_smiles (canonical), ligand_input, ligand_name, ee, yield,
             plus any reference/notes columns carried through untouched.
    """
    lig = mapping["ligand"]
    out = pd.DataFrame(index=df.index)
    out["ligand_input"] = df[lig].astype("object")
    out["ligand_smiles"] = [chem.canonical_smiles(v) if isinstance(v, str) else None
                            for v in out["ligand_input"]]
    if mapping.get("ligand_name"):
        out["ligand_name"] = df[mapping["ligand_name"]].astype("object")

    report = {"rows_in": int(len(df)), "replicate_policy": replicate_policy}
    for kind in OUTCOME_KINDS:
        if mapping.get(kind):
            out[kind] = pd.to_numeric(df[mapping[kind]], errors="coerce")
    for col in (mapping.get("reference", []) + mapping.get("notes", [])
                + mapping.get("group", [])):
        if col in df.columns:
            out[col] = df[col]
    for col in mapping.get("keep_numeric", []):
        if col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce")

    out["source_row"] = [i + 2 for i in range(len(df))]
    dropped = out["ligand_smiles"].isna()
    report["rows_dropped_invalid_smiles"] = int(dropped.sum())
    out = out[~dropped].copy()

    numeric = [k for k in OUTCOME_KINDS if k in out.columns]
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
    return out, report
