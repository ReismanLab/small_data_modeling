"""Split a BUNNY case-study spreadsheet into the two halves the pipeline wants.

The published files (`SigmanGroup/BNNY`) hold experimental data and descriptors
*already joined*, one wide sheet per reaction. The pipeline expects an
experimental table plus a separate descriptor library, so this is milestone M1a:
the first exercise of the name sanitisation (R11) and the coverage logic.

Three things about these sheets cost time to rediscover, so they are handled
here rather than assumed away:

1. **The header is not in row 0.** `CS1_BnCl_ddg` has a numeric index row there,
   so a default read names every column `0..533`. The header row is detected and
   printed; `--header-row` overrides it.
2. **The experimental block is not a prefix.** `rxn` is the *last* column of
   `CS1_combined_ddg_yield_cut`, after 500 descriptors. So the split is by name,
   never by position, and anything unrecognised stops the run rather than
   landing silently in the descriptor half.
3. **Ligand identity is not decided here.** Rows carry both
   `experimental_smiles` and `computational_smiles`; reconciling them is done
   externally, so `--ligand-column` is required and nothing is guessed.

    python scripts/split_bunny_xlsx.py \
        --file data/incoming/hydride_modeling_properties_w_experimental_data.xlsx \
        --sheet CS1_BnCl_ddg --ligand-column ligand_smiles
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import chem, ingest, names            # noqa: E402
from backend.provenance import utc_now             # noqa: E402

# Everything the sheets carry that is *not* a descriptor. Compared lowercased and
# whitespace-stripped. A column outside this set that is non-numeric is reported
# rather than assumed, because a stray text column in the descriptor half becomes
# a missing value for every ligand and is invisible by the time it matters.
EXPERIMENTAL = {
    "substrate1_smiles", "substrate2_smiles", "product smiles", "product_smiles",
    "ligandid", "id", "set", "ligand_smiles", "experimental_smiles",
    "computational_smiles", "experimental_stereochem", "computational_stereochem",
    "type", "ligand_class", "yield", "ee", "ddg", "ddg_flipped", "rxn",
    "temperature", "temperature_k",
}


def detect_header_row(path: Path, sheet: str, ligand_column: str,
                      limit: int = 8) -> int:
    """The first row that actually looks like a header, or 0 if none does.

    "Looks like a header" means it contains the named ligand column. Falling back
    to a mostly-non-numeric test would guess; naming the column the caller asked
    for is exact.
    """
    probe = pd.read_excel(path, sheet_name=sheet, header=None, nrows=limit)
    want = ligand_column.strip().lower()
    for i in range(len(probe)):
        cells = [str(v).strip().lower() for v in probe.iloc[i].tolist()]
        if want in cells:
            return i
    raise SystemExit(
        f"could not find a header row containing '{ligand_column}' in the first "
        f"{limit} rows of '{sheet}'.\n"
        f"  Columns in row 0: {[str(v)[:20] for v in probe.iloc[0].tolist()[:8]]}\n"
        f"  Fix: pass --ligand-column with a name that is in the sheet, or "
        f"--header-row N to say where the header is.")


def split(df: pd.DataFrame, ligand_column: str) -> tuple[list[str], list[str]]:
    """Column names for the experimental half and the descriptor half."""
    exp, desc, refused = [], [], []
    for c in df.columns:
        if str(c).strip().lower() in EXPERIMENTAL:
            exp.append(c)
        elif pd.api.types.is_numeric_dtype(df[c]):
            desc.append(c)
        else:
            refused.append(c)
    if refused:
        raise SystemExit(
            "these columns are neither a known experimental field nor numeric, "
            "so they cannot be classified:\n" +
            "".join(f"  - {c!r} (dtype {df[c].dtype}, e.g. "
                    f"{str(df[c].iloc[0])[:40]!r})\n" for c in refused) +
            "  Fix: add them to EXPERIMENTAL in this script if they describe the "
            "experiment, or clean them if they are meant to be descriptors.")
    if ligand_column not in exp:
        raise SystemExit(f"--ligand-column {ligand_column!r} is not in the sheet. "
                         f"Found: {', '.join(map(str, exp))}")
    return exp, desc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", required=True)
    ap.add_argument("--sheet", required=True)
    ap.add_argument("--ligand-column", required=True,
                    help="which SMILES column is the ligand identity. Required: "
                         "these sheets carry more than one, and choosing for you "
                         "would be a silent decision about what a row means.")
    ap.add_argument("--header-row", type=int, default=None,
                    help="0-based row holding the column names. Detected if omitted.")
    ap.add_argument("--out-dir", default="data/incoming/split")
    args = ap.parse_args()

    path = Path(args.file).expanduser()
    header = (args.header_row if args.header_row is not None
              else detect_header_row(path, args.sheet, args.ligand_column))
    src = "given" if args.header_row is not None else "detected"
    print(f"header row {header} ({src})")

    df, info = ingest.read_table(path, args.sheet, header=header)
    print(f"read {info['n_rows']} rows x {info['n_columns']} columns "
          f"from '{info['sheet_used']}'")

    exp_cols, desc_cols = split(df, args.ligand_column)
    print(f"  experimental columns  {len(exp_cols)}: {', '.join(map(str, exp_cols))}")
    print(f"  descriptor columns    {len(desc_cols)}")
    non_ascii = [c for c in map(str, desc_cols) if any(ord(ch) > 127 for ch in c)]
    print(f"  of which non-ASCII    {len(non_ascii)}  e.g. {non_ascii[:3]}")

    # R11: the names must survive sanitisation reversibly, checked before anything
    # is written, since ROBERT sees the sanitised form and our plots the original.
    nmap = names.NameMap.build([str(c) for c in desc_cols])
    restored = nmap.restore([nmap.safe(str(c)) for c in desc_cols])
    if restored != [str(c) for c in desc_cols]:
        bad = [(a, b) for a, b in zip(desc_cols, restored) if str(a) != b][:5]
        raise SystemExit(f"column names do not round-trip through NameMap: {bad}")
    print(f"  names round-trip      all {len(desc_cols)} restored exactly")

    # Ligand identity, on the column the caller named and no other.
    chem.require_matching("Splitting a case-study sheet")
    keys = [chem.canonical_smiles(v) for v in df[args.ligand_column]]
    unreadable = [str(df[args.ligand_column].iloc[i])
                  for i, k in enumerate(keys) if k is None]
    if unreadable:
        print(f"  UNREADABLE structures {len(unreadable)}: {unreadable[:3]}")
    n_unique = len(set(k for k in keys if k))
    print(f"  ligands               {n_unique} unique of {len(keys)} rows")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{path.stem.split('_')[0]}_{args.sheet}"

    exp = df[exp_cols].copy()
    exp.insert(0, "ligand_key", keys)
    exp_path = out / f"{stem}_experimental.csv"
    exp.to_csv(exp_path, index=False)

    desc = df[[args.ligand_column] + desc_cols].copy()
    desc[args.ligand_column] = keys
    desc = desc[[k is not None for k in keys]]
    # One row per ligand, or the descriptor half contradicts itself: the same
    # ligand in two reactions carries the same descriptors, so the duplication is
    # in the experimental half, not here.
    n_rows_before = len(desc)
    desc = desc.drop_duplicates(args.ligand_column, keep="first")
    desc_path = out / f"{stem}_descriptors.csv"
    desc.to_csv(desc_path, index=False)

    gaps = int(desc[desc_cols].isna().sum().sum())
    manifest = {
        "created_utc": utc_now(), "source_file": str(path),
        "sheet": args.sheet, "header_row": header,
        "ligand_column": args.ligand_column,
        "rdkit": chem.fingerprint(),
        "n_rows_read": int(info["n_rows"]),
        "n_experimental_columns": len(exp_cols),
        "n_descriptor_columns": len(desc_cols),
        "n_non_ascii_descriptor_names": len(non_ascii),
        "n_unique_ligands": n_unique,
        "n_unreadable_structures": len(unreadable),
        "unreadable_structures": unreadable,
        "descriptor_rows_deduplicated": n_rows_before - len(desc),
        "missing_descriptor_values": gaps,
        "name_map": nmap.dict(),
    }
    (out / f"{stem}_manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"\nwrote\n  {exp_path}   ({len(exp)} rows x {exp.shape[1]})"
          f"\n  {desc_path}   ({len(desc)} rows x {desc.shape[1]})"
          f"\n  {out / f'{stem}_manifest.json'}")
    if n_rows_before != len(desc):
        print(f"  {n_rows_before - len(desc)} duplicate ligand row(s) dropped from "
              f"the descriptor half; the experimental half keeps all rows.")
    # R13: a gap here becomes a KNN-imputed value indistinguishable from a
    # measured one once ROBERT has it, so say so now rather than at the handoff.
    print(f"\nmissing descriptor values: {gaps}"
          + ("" if gaps == 0 else
             "  <-- these ligands will be dropped, or must be imputed explicitly"))
    print(f"\nNext: connect the descriptor half as a feature set, e.g.\n"
          f"  python descriptors.py connect --key {stem.lower()} "
          f"--path {desc_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
