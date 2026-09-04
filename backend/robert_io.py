"""Handoff to ROBERT, and back.

ROBERT (Dalmau & Alegre-Requena, WIREs Comput. Mol. Sci. 2024, 14, e1733) does
the generic machine learning: curation, Bayesian-optimised model screening,
SHAP and permutation-importance analysis, and its VERIFY tests. This module is
the boundary. Everything characteristic of this project — ΔΔG‡, stereochemistry,
BUNNY provenance, chemically meaningful splits, replicate noise — happens before
the handoff and is re-attached afterwards.

Three things must be got right at this boundary, all learned from reading
ROBERT's source rather than its documentation:

1. **Splits.** ROBERT's own `split` options are all y-distribution or
   descriptor-space based; none is grouped by ligand. So we pass `test_set 0`
   and hand our own held-out rows to PREDICT via `csv_test`. No fork needed.

2. **`auto_fill` defaults to True** and silently KNN-imputes missing
   descriptors. That would quietly undo the coverage handling upstream, where a
   gap is either dropped or imputed *with a warning*. It is turned off here, and
   we additionally refuse to write a file that still contains gaps — past this
   point an imputed descriptor is indistinguishable from a measured one.

3. **Its internal CV is not group-aware** (`kfold=5`, `repeat_kfolds=10`, drawn
   at random). Replicates are therefore aggregated before the handoff; σ stays
   with us, in `replicates.py`.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .names import NameMap
from .provenance import to_jsonable, utc_now

# Passed on every invocation. Deviations from ROBERT's defaults are deliberate
# and each one is explained.
FIXED_ARGS = {
    "auto_fill": False,      # never silently impute; see (2) above
    "test_set": 0,           # we supply the hold-out ourselves; see (1)
}

NAME_COLUMN = "ligand_id"
TARGET_COLUMN = "ddG_kcal_per_mol"


def available() -> dict:
    """Is ROBERT installed, and which version?"""
    exe = shutil.which("robert")
    if not exe:
        try:
            import robert                                    # noqa: F401
            return {"installed": True, "how": "python module",
                    "version": getattr(robert, "__version__", "unknown")}
        except Exception:
            return {"installed": False,
                    "how_to_install": "pip install robert",
                    "note": "AQME is only needed to generate descriptors from "
                            "SMILES; a precomputed library such as BUNNY needs "
                            "ROBERT alone."}
    out = subprocess.run([exe, "--version"], capture_output=True, text=True)
    return {"installed": True, "how": "command line", "path": exe,
            "version": (out.stdout or out.stderr).strip()[:80]}


# --------------------------------------------------------------------------- #
# writing the handoff
# --------------------------------------------------------------------------- #
def prepare(X: pd.DataFrame, y, ligand_ids, fold: dict, destination: Path,
            extra_columns: dict | None = None) -> dict:
    """Write the train and test CSVs ROBERT will read, and record what was sent.

    `X` holds descriptors under their real names; they are sanitised here, once,
    with the map kept for restoring them afterwards.
    """
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)

    y = np.asarray(y, float)
    if len(X) != len(y):
        raise ValueError(f"{len(X)} descriptor rows for {len(y)} outcomes")

    # (2) refuse rather than warn: this is the last point a gap is visible
    gaps = X.isna().sum()
    if int(gaps.sum()):
        worst = gaps[gaps > 0].sort_values(ascending=False)
        raise ValueError(
            f"{int(gaps.sum())} missing descriptor value(s) across "
            f"{int((gaps > 0).sum())} column(s) — refusing to hand this to "
            f"ROBERT, which would fill them with a KNN imputer and make them "
            f"indistinguishable from measurements. Drop the affected ligands "
            f"or impute explicitly first. Worst: "
            f"{', '.join(f'{c} ({n})' for c, n in worst.head(5).items())}")
    if not np.isfinite(y).all():
        raise ValueError("the outcome column still contains missing values")

    name_map = NameMap.build(list(X.columns))
    safe = X.rename(columns=name_map.to_safe)

    frame = pd.DataFrame({NAME_COLUMN: [str(l) for l in ligand_ids],
                          TARGET_COLUMN: y})
    for col, values in (extra_columns or {}).items():
        frame[name_map.safe(col)] = list(values)
    frame = pd.concat([frame.reset_index(drop=True),
                       safe.reset_index(drop=True)], axis=1)

    tr = np.array(fold["train_index"], int)
    te = np.array(fold["test_index"], int)
    train_path = destination / "robert_train.csv"
    frame.iloc[tr].to_csv(train_path, index=False, encoding="utf-8")
    test_path = None
    if len(te):
        test_path = destination / "robert_test.csv"
        frame.iloc[te].to_csv(test_path, index=False, encoding="utf-8")

    record = {
        "train_csv": str(train_path),
        "test_csv": str(test_path) if test_path else None,
        "n_train_rows": int(len(tr)), "n_test_rows": int(len(te)),
        "n_descriptors": int(safe.shape[1]),
        "target_column": TARGET_COLUMN,
        "name_column": NAME_COLUMN,
        "name_map": name_map.dict(),
        "split": {k: v for k, v in fold.items()
                  if k not in ("train_index", "test_index")},
        "fixed_args": dict(FIXED_ARGS),
        "written_utc": utc_now(),
        "why_these_args": {
            "auto_fill": "off so that missing descriptors are never silently "
                         "KNN-imputed; we assert there are none anyway",
            "test_set": "zero because the hold-out is supplied separately, "
                        "grouped by ligand, which ROBERT's own split options "
                        "cannot express",
        },
    }
    (destination / "handoff.json").write_text(
        json.dumps(to_jsonable(record), indent=2))
    return record


def command(record: dict, destination: Path, models=None,
            extra: dict | None = None) -> list[str]:
    """The ROBERT invocation for a prepared handoff, as an argv list."""
    args = ["robert",
            "--csv_name", record["train_csv"],
            "--y", record["target_column"],
            "--names", record["name_column"],
            "--destination", str(destination),
            "--auto_fill", "False",
            "--test_set", "0"]
    if models:
        args += ["--model", "[" + ",".join(f"'{m}'" for m in models) + "]"]
    if record.get("test_csv"):
        args += ["--csv_test", record["test_csv"]]
    for k, v in (extra or {}).items():
        args += [f"--{k}", str(v)]
    return args


def run(record: dict, destination: Path, models=None, extra=None,
        timeout: int = 7200) -> dict:
    """Invoke ROBERT, capturing everything needed to explain the result later."""
    argv = command(record, destination, models, extra)
    if not available().get("installed"):
        return {"ran": False, "reason": "ROBERT is not installed",
                "command": " ".join(argv)}
    started = utc_now()
    proc = subprocess.run(argv, capture_output=True, text=True,
                          timeout=timeout, cwd=str(destination))
    log = Path(destination) / "robert_stdout.txt"
    log.write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr, encoding="utf-8")
    return {
        "ran": proc.returncode == 0,
        "returncode": proc.returncode,
        "command": " ".join(argv),
        "started_utc": started, "finished_utc": utc_now(),
        "log": str(log),
        "stderr_tail": proc.stderr.strip().splitlines()[-8:],
    }


# --------------------------------------------------------------------------- #
# reading the results back
# --------------------------------------------------------------------------- #
def collect(destination: Path, name_map: dict | None = None) -> dict:
    """Gather ROBERT's outputs and translate descriptor names back.

    Deliberately tolerant about layout: ROBERT's folder names have changed
    between versions, so anything recognisable is collected and anything
    unexpected is listed rather than dropped.
    """
    destination = Path(destination)
    inverse = {}
    if name_map and "map" in name_map:
        inverse = {v: k for k, v in name_map["map"].items()}

    found = {"pdf_reports": [], "curated_csvs": [], "logs": [], "other": []}
    for p in sorted(destination.rglob("*")):
        if p.is_dir():
            continue
        rel = str(p.relative_to(destination))
        if p.suffix == ".pdf":
            found["pdf_reports"].append(rel)
        elif "CURATE" in p.name and p.suffix == ".csv":
            found["curated_csvs"].append(rel)
        elif p.suffix in (".dat", ".txt", ".log"):
            found["logs"].append(rel)
        elif p.suffix in (".csv", ".json"):
            found["other"].append(rel)

    # which descriptors survived curation, per model
    curation = {}
    for rel in found["curated_csvs"]:
        try:
            cols = list(pd.read_csv(destination / rel, nrows=0, encoding="utf-8").columns)
        except Exception:
            continue
        model = rel.split("CURATE_")[-1].replace(".csv", "") \
            if "CURATE_" in rel else "all"
        curation[model] = [inverse.get(c, c) for c in cols
                           if c not in (NAME_COLUMN, TARGET_COLUMN)]

    return {
        "destination": str(destination),
        "files": found,
        "descriptors_retained": curation,
        "n_models_curated": len(curation),
        "collected_utc": utc_now(),
        "note": ("ROBERT can emit one curated CSV per model, so the retained "
                 "descriptor set is recorded per model rather than once per "
                 "run. Names are restored to their originals here."),
    }
