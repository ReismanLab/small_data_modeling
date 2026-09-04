"""Turn the deposited benchmark archives into tables this app can open.

Run it:

    ./.venv/bin/python data/benchmarks/make_tables.py

It writes one CSV per dataset to `data/benchmarks/tables/`, plus an
`INDEX.md` naming, for each, the ligand key, the target, the descriptor columns
and the numbers the original authors reported. Upload any of them on the Data
step; nothing here needs a descriptor database, because the descriptors are
columns of the file.

**These files are the deposited data, not a transformation of it.** Three
things are done and no more, each recorded per dataset in `INDEX.md`:

- the byte-order mark is stripped from the header (six of the CSVs have one
  welded to their first header cell, and a BOM in a key matches nothing);
- column names are trimmed of surrounding whitespace;
- nothing else. No renaming, no unit conversion, no row filtering, no
  imputation. The values are the authors'.

Why a script rather than committed CSVs: `data/benchmarks/raw/` is gitignored
third-party data, so the outputs are derived artefacts and belong beside it
rather than in the repository. Re-run it after re-downloading an archive.

The reproduction targets live in `REPRODUCTION.md`; `reported_models.csv` and
`robert_runs.csv` hold the published numbers this app should be compared with.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
RAW = HERE / "raw"
OUT = HERE / "tables"

sys.path.insert(0, str(REPO))
from backend import ingest, identity                      # noqa: E402


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8")
    # The BOM is the one thing that must be removed rather than tolerated: it is
    # welded to the first header cell of six of these files, and a key carrying
    # one matches nothing on either side of the join.
    df.columns = [str(c).replace("﻿", "").strip() for c in df.columns]
    return df


def sources() -> list[tuple[str, Path]]:
    """Every benchmark input CSV, as (key, path). Sorted, so runs are stable."""
    found: list[tuple[str, Path]] = []
    for d in sorted((RAW / "chemsci").glob("*/")):
        f = d / f"{d.name}.csv"
        if f.exists():
            found.append((f"chemsci_{d.name}", f))
    bench = RAW / "robert" / "Benchmark"
    for d in sorted(bench.glob("*/")) if bench.exists() else []:
        f = d / f"{d.name}.csv"
        if f.exists():
            found.append((f"robert_{d.name}", f))
    for name in ("SMILES_workflows", "Pd_workflow"):
        base = RAW / "robert" / name
        for f in sorted(base.rglob("*.csv")) if base.exists() else []:
            # skip ROBERT's own stage outputs; only the inputs are wanted
            if any(p in f.parts for p in
                   ("CURATE", "GENERATE", "PREDICT", "VERIFY")):
                continue
            found.append((f"robert_{name.lower()}_{f.stem}", f))
    return found


def describe(df: pd.DataFrame) -> dict:
    """What the app's own detection makes of this file.

    Deliberately the real `ingest.detect_columns` rather than a lookup table
    written here: if detection regresses, this script's output changes and the
    problem is visible, where a hand-maintained mapping would hide it.
    """
    d = ingest.detect_columns(df)
    target = d["ee"] or d["yield"] or (
        (d["candidates"].get("outcome_other") or [None])[0])
    return {
        "ligand_column": d["ligand"],
        "identity_kind": d.get("identity_kind", identity.DEFAULT_KIND),
        "target_column": target,
        "target_kind": ("ee" if d["ee"] else "yield" if d["yield"] else "other"),
        "descriptor_columns": d["candidates"]["descriptor_columns"],
        "withheld_as_possible_outcomes":
            d["candidates"]["descriptor_columns_excluded_as_possible_outcomes"],
        "n_rows": int(len(df)),
        "n_distinct_ligands": (int(df[d["ligand"]].astype(str).nunique())
                               if d["ligand"] else None),
        "evidence": d["evidence"].get("ligand"),
    }


def main() -> int:
    if not RAW.exists():
        print(f"No {RAW}. See DOWNLOAD.md - the archives are not committed.")
        return 1
    OUT.mkdir(exist_ok=True)
    rows, index = [], []
    for key, path in sources():
        try:
            df = _read(path)
        except Exception as e:                              # pragma: no cover
            print(f"  !! {key}: {type(e).__name__}: {e}")
            continue
        info = describe(df)
        dest = OUT / f"{key}.csv"
        df.to_csv(dest, index=False, encoding="utf-8")
        rows.append({"key": key, "file": dest.name,
                     "source": str(path.relative_to(HERE)), **info})
        usable = bool(info["ligand_column"] and info["target_column"]
                      and info["descriptor_columns"])
        index.append((key, info, usable))
        flag = "ok " if usable else "!! "
        print(f"  {flag}{key:28} n={info['n_rows']:5} "
              f"key={str(info['ligand_column'])[:12]:12} "
              f"target={str(info['target_column'])[:18]:18} "
              f"d={len(info['descriptor_columns'])}")

    (OUT / "index.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    lines = [
        "# Benchmark tables, ready to upload",
        "",
        "Generated by `make_tables.py` from the archives under `raw/`. Each file",
        "is the deposited data with the byte-order mark stripped from its header",
        "and column names trimmed - nothing renamed, converted, filtered or",
        "imputed.",
        "",
        "None of these needs a descriptor database: the descriptors are columns",
        "of the file. Upload one on the **Data** step, confirm the ligand key and",
        "the target, tick the descriptor columns, and run.",
        "",
        "**Every one is identified by name, not by structure.** No benchmark set",
        "here carries a SMILES column, so enantiomer folding, the scaffold split,",
        "structure drawing and the stereochemistry checks are unavailable - the",
        "app says so on the Data step rather than degrading quietly.",
        "",
        "| dataset | rows | ligands | key column | target | descriptors | withheld |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, info, usable in index:
        held = info["withheld_as_possible_outcomes"]
        lines.append(
            f"| `{key}`{'' if usable else ' **(incomplete)**'} "
            f"| {info['n_rows']} | {info['n_distinct_ligands']} "
            f"| `{info['ligand_column']}` | `{info['target_column']}` "
            f"| {len(info['descriptor_columns'])} "
            f"| {', '.join(f'`{c}`' for c in held) if held else '-'} |")
    lines += [
        "",
        "The **withheld** column lists numeric columns that were kept out of the",
        "descriptor candidates because they could be the target. Detection runs",
        "before you pick one, so offering them would let an accepted default fit",
        "the outcome on itself - `ddG` was in the descriptor list of the dataset",
        "whose target is `ddG`. If one of them really is a descriptor, tick it",
        "deliberately.",
        "",
        "## What to compare against",
        "",
        "`REPRODUCTION.md` has the three-way targets - the original authors'",
        "model, ROBERT's, and ours - with the protocol differences to control",
        "for. `reported_models.csv`, `robert_runs.csv` and `robert_2024_runs.csv`",
        "hold the published numbers.",
        "",
        "One reproduction is already checked, and it is the cleanest test in the",
        "suite because the three descriptors in the file *are* the three terms of",
        "the published equation, so there is no selection step to get wrong:",
        "",
        "> **`chemsci_F` / `robert_B`** - Doyle's Ni/photoredox styrene oxide",
        "> coupling, 29 ligands. Lau et al., *JACS* 2021 report **adjusted",
        "> R² = 0.74** for their 3-term MVLR. Ordinary least squares on all 29",
        "> rows with `Pol`, `NBON1`, `NBOC4` gives **adjusted R² = 0.7435**.",
        "> Under this app's own protocol (y-equidistant 80/20, nested CV, no",
        "> selection) it reaches **CV R² 0.61** against ROBERT 2025's published",
        "> MVL **CV R² 0.60**, with a hold-out R² of 0.92 and a y-randomisation",
        "> p-value of 0.0099.",
        "",
        "`test_the_published_doyle_model_is_reproduced` in `tests/test_layer.py`",
        "guards the adjusted-R² figure, and skips when `raw/` is absent.",
    ]
    (OUT / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    n_ok = sum(1 for _k, _i, u in index if u)
    print(f"\n{n_ok}/{len(index)} datasets ready to upload -> {OUT}")
    print(f"see {OUT / 'INDEX.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
