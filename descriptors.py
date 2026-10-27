"""Manage descriptor databases from the command line.

The interface can do all of this with buttons; this exists for the times you
want it scripted - a cron job, or the tail end of an HPC pipeline.

    # create a new append-only store, wherever it should live
    python descriptors.py init  ~/Box/ligand_descriptors/NiH2 \
        --label "Ni(H)2 complex" --method DFT \
        --level "B3LYP-D3(BJ)/def2-TZVP" --software "Gaussian 16 rev C.01" \
        --by "Jules Schleinitz"

    # tell the app about it (writes data/features/NiH2/source.json)
    python descriptors.py connect NiH2 ~/Box/ligand_descriptors/NiH2

    # append a batch of new rows
    python descriptors.py add NiH2 new_rows.csv --note "phosphites, batch 3"

    # what is in there
    python descriptors.py status
    python descriptors.py status NiH2 --verify
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from backend import chem, features, featurestore, ingest, sites  # noqa: E402


def cmd_init(a) -> None:
    meta = {
        "name": Path(a.path).name,
        "label": a.label or Path(a.path).name,
        "version": "1.0",
        "description": a.description or "",
        "ligand_column": a.ligand_column,
        "computation": {
            "method": a.method or "",
            "level_of_theory": a.level or "",
            "software": a.software or "",
            "geometry": a.geometry or "",
            "conformer_protocol": a.conformers or "",
            "solvation": a.solvation or "",
            "descriptor_engine": a.engine or "",
        },
        "provenance": {
            "computed_by": a.by or "",
            "computed_on": a.on or "",
            "hpc": a.hpc or "",
            "notes": "Append-only store. Each batch records its own date and note.",
        },
        "descriptor_groups": {},
        "citation": a.citation or "",
    }
    info = featurestore.init_store(Path(a.path).expanduser(), meta, a.ligand_column)
    print(json.dumps(info, indent=2))
    missing = features.check_metadata(meta)
    if missing:
        print("\nStill to fill in, in metadata.json - models are not fully "
              "reproducible until you do:")
        for m in missing:
            print(f"  - {m}")
    print("\nDescriptor groups are empty. Add them to metadata.json so the "
          "pipeline can fine-tune models by swapping a descriptor for its "
          "siblings.")


def cmd_connect(a) -> None:
    print(json.dumps(features.connect(a.key, a.path, a.note or ""), indent=2))


def cmd_add(a) -> None:
    table, info = ingest.read_table(Path(a.file).expanduser(), a.sheet)
    print(f"read {info['n_rows']} rows, {info['n_columns']} columns from {a.file}")
    report = features.add_descriptors(
        a.key, table, a.note or Path(a.file).name, a.by or "", Path(a.file).name)

    print(f"\nbatch {report['batch']['n']} written: {report['path']}")
    print(f"  rows stored              {report['n_rows_written']}")
    print(f"  new ligands              {report['n_new_ligands']}")
    print(f"  ligands superseded       {report['n_superseded_ligands']}")
    print(f"  store version now        {report['version']} "
          f"({report['version_hash']})")
    for label, key in (("unreadable structures", "n_unreadable_structures"),
                       ("duplicate rows in input", "n_duplicate_rows_in_input")):
        if report.get(key):
            print(f"  {label:24s} {report[key]}")
    if report["columns_new_to_the_store"]:
        print(f"\n  new columns: {', '.join(report['columns_new_to_the_store'])}")
        print("  every ligand already in the store is blank for these, so they "
              "count as incomplete for this descriptor until a batch fills it in.")
    if report["columns_missing_from_this_batch"]:
        print(f"\n  columns this batch says nothing about: "
              f"{', '.join(report['columns_missing_from_this_batch'])}")
        print("  ligands it introduces are incomplete for those; ligands it "
              "corrects keep the values they already had.")
    if report["unreadable_structures"]:
        print("\n  could not read: " + ", ".join(report["unreadable_structures"]))


def cmd_status(a) -> None:
    sets = [features.get_set(a.key)] if a.key else features.list_sets()
    if not sets:
        print("No descriptor databases. Use 'init' then 'connect', or put a "
              "folder in data/features/.")
        return
    for fs in sets:
        s = fs.summary()
        print(f"\n{s['key']}  [{s['layout']}]"
              f"{'  -> ' + s['location'] if s['location'] else ''}")
        print(f"  {s['label']}  version {s['version']}")
        if not s["usable"]:
            print(f"  UNUSABLE: {s['metadata_error']}")
            continue
        print(f"  {s.get('n_ligands', 0)} ligands, "
              f"{s.get('n_descriptors', 0)} descriptors, "
              f"groups: {s.get('groups', {})}")
        q = s.get("data_quality") or {}
        if q:
            print(f"  structures: {q.get('n_readable')} readable of "
                  f"{q.get('n_rows')}, {q.get('n_unique')} unique "
                  f"(RDKit {q.get('rdkit')})")
        for issue in s.get("quality_issues") or []:
            print(f"  {issue['severity'].upper()}: {issue['message']}")
            if issue.get("fix"):
                print(f"     -> {issue['fix'][:150]}")
        store = s.get("store")
        if store:
            print(f"  {store['n_batches']} batches, last added "
                  f"{store['last_added']}, version hash {store['version_hash']}")
            for b in store["batches"][-5:]:
                print(f"    {b['n']:>4}  {b['n_rows']:>7} rows  "
                      f"{(b['added_utc'] or '')[:10]}  {b['note'] or ''}")
            if store["problems"]:
                for p in store["problems"]:
                    print(f"  PROBLEM: {p}")
            try:
                partial = featurestore.column_coverage(fs.root)["partial"]
                if partial:
                    print("  columns present in only some batches - ligands "
                          "outside those batches count as incomplete:")
                    for col, batches in partial.items():
                        print(f"    {col}: batches {batches}")
            except Exception as exc:
                print(f"  could not check column coverage: {exc}")
        if s["metadata_problems"]:
            print("  metadata gaps: " + "; ".join(s["metadata_problems"]))
        if a.verify and fs.layout == "append-only-batches":
            v = featurestore.verify(fs.root)
            print(f"  full hash check: {'ok' if v['ok'] else 'FAILED'}")
            for p in v["problems"]:
                print(f"    {p}")


def cmd_sites(a) -> None:
    """Check a library's site map against its own structures.

    The map says which atom `N1`, `C2` or `Ni` is, and nothing else can: it is
    the one thing the descriptor files do not carry. This reports how it fares
    over every structure in the library before it is trusted to draw anything.
    """
    fs = features.get_set(a.key)
    smap, source = sites.site_map(fs)
    if a.try_:
        smap = dict(smap or {})
        for spec in a.try_:
            site, _, smarts = str(spec).partition("=")
            if not smarts:
                raise SystemExit(f"--try expects SITE=SMARTS, got '{spec}'")
            smap[site.strip()] = {"smarts": smarts, "atom": a.atom}
        source = "--try (not saved)"
        if a.write:
            path = sites.overlay_path(fs)
            block = {}
            if path.exists():
                block = json.loads(path.read_text(encoding="utf-8"))
            block.setdefault("_note", "Site map for this installation. Read before "
                                      "the library's own metadata.json.")
            block.setdefault(sites.MAP_KEY, {}).update(
                {k: v for k, v in smap.items()})
            path.write_text(json.dumps(block, indent=2) + "\n", encoding="utf-8")
            source = f"{path} (just written)"
    if not smap:
        print(sites.missing_map_note(a.key))
        declared = ((fs.meta or {}).get("descriptor_sites") or {}).get("atoms") or []
        if declared:
            print("\n  sites its descriptors use: " + ", ".join(map(str, declared)))
        return

    col = fs.meta.get("ligand_column")
    df = fs.df
    if col not in df.columns:
        raise SystemExit(f"'{col}' is not a column of {a.key}; nothing to check against.")
    smiles = [chem.canonical_smiles(str(v)) or str(v)
              for v in df[col].dropna().head(a.limit)]
    print(f"{a.key}: site map from {source}, checked on {len(smiles)} structures\n")
    for site in sorted(smap):
        rep = sites.coverage(smap, site, smiles, a.key)
        c = rep["counts"]
        print(f"  {site:<4} resolved {c['resolved']:>5}   ambiguous {c['ambiguous']:>5}"
              f"   no match {c['absent']:>5}   unreadable {c['unreadable']:>5}")
        for status, examples in rep["examples"].items():
            for ex in examples:
                print(f"         {status}: {ex}")
    print("\n  resolved on every structure is what a site needs before its "
          "descriptors can be drawn.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("init", help="create an empty append-only store")
    i.add_argument("path")
    i.add_argument("--label"); i.add_argument("--description")
    i.add_argument("--ligand-column", default="ligand_smiles", dest="ligand_column")
    i.add_argument("--method"); i.add_argument("--level"); i.add_argument("--software")
    i.add_argument("--geometry"); i.add_argument("--conformers")
    i.add_argument("--solvation"); i.add_argument("--engine")
    i.add_argument("--by"); i.add_argument("--on"); i.add_argument("--hpc")
    i.add_argument("--citation")
    i.set_defaults(func=cmd_init)

    c = sub.add_parser("connect", help="point the app at a store")
    c.add_argument("key"); c.add_argument("path"); c.add_argument("--note")
    c.set_defaults(func=cmd_connect)

    dc = sub.add_parser("disconnect", help="forget a store (its data is untouched)")
    dc.add_argument("key")
    dc.set_defaults(func=lambda a: print(json.dumps(
        features.disconnect(a.key), indent=2)))

    a = sub.add_parser("add", help="append a batch of descriptor rows")
    a.add_argument("key"); a.add_argument("file")
    a.add_argument("--note"); a.add_argument("--by"); a.add_argument("--sheet")
    a.set_defaults(func=cmd_add)

    s = sub.add_parser("status", help="what the app can see")
    s.add_argument("key", nargs="?")
    s.add_argument("--verify", action="store_true",
                   help="re-hash every batch (slow)")
    s.set_defaults(func=cmd_status)

    si = sub.add_parser("sites", help="check a library's site map against its structures")
    si.add_argument("key")
    si.add_argument("--try", dest="try_", action="append", metavar="SITE=SMARTS",
                    help="dry-run a candidate SMARTS before writing it "
                         "(repeatable); nothing is saved")
    si.add_argument("--atom", type=int, default=0,
                    help="index within the --try SMARTS that is the site (default 0)")
    si.add_argument("--write", action="store_true",
                    help="save the --try entries to data/features/<key>/sites.json")
    si.add_argument("--limit", type=int, default=2000,
                    help="how many of the library's structures to check")
    si.set_defaults(func=cmd_sites)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
