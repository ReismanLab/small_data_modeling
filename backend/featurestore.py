"""Append-only descriptor stores, for a database that keeps growing.

The problem with a single `descriptors.csv` that you keep editing: every new
ligand changes the file, so every model ever saved reports that its descriptors
"have changed", and you can no longer tell a real inconsistency from ordinary
growth. Nor can you rebuild what a model saw six months ago.

So a growing store is kept as batches that are written once and never touched:

    <wherever it lives>/NiH2/
        metadata.json     the protocol - one file, edited rarely
        index.json        the ordered list of batches, with hashes
        batches/
            0001-2026-03-14-initial.parquet
            0002-2026-08-25-morfeus-rerun.parquet
            0003-2026-09-02-new-phosphites.parquet

Consequences that matter:

  * Adding descriptors only ever *adds a file*. Nothing is rewritten, so a
    syncing folder (Box, SharePoint, Drive) cannot produce a write conflict,
    and only the new few megabytes are uploaded.
  * A version is "batches 1..n". A model pins the batch hashes it used, and
    that set stays valid forever no matter how many batches arrive later.
  * A correction is a new batch: the later row for a ligand wins. The old
    value is still on disk, so you can see what changed and when.
  * Every row knows which batch it came from.
"""
from __future__ import annotations

import json
import os
import re
from datetime import date
from pathlib import Path

import pandas as pd

from . import chem, identity
from .paths import CACHE_DIR
from .provenance import content_hash, file_hash, to_jsonable, utc_now

FORMAT = "append-only-batches/1"
INDEX_NAME = "index.json"
BATCH_DIR = "batches"
MATERIALISED = CACHE_DIR / "featurestore"
MATERIALISED.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# reading
# --------------------------------------------------------------------------- #
def parquet_available() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except Exception:
        try:
            import fastparquet  # noqa: F401
            return True
        except Exception:
            return False


def _read_table(path: Path) -> pd.DataFrame:
    """Batches are read by their own extension, so the two can coexist."""
    return pd.read_parquet(path) if path.suffix == ".parquet" \
        else pd.read_csv(path, encoding="utf-8")


def _write_table(df: pd.DataFrame, path: Path, fmt: str | None = None) -> None:
    """`fmt` must be given when writing to a temporary name.

    Otherwise the suffix of "0001-….parquet.tmp" is ".tmp", and the table would
    be written as CSV into a file that everything later reads as parquet.
    """
    if (fmt or path.suffix) == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False, encoding="utf-8")


def batch_suffix() -> str:
    """Parquet when it is available, CSV otherwise.

    Parquet is smaller and keeps its types, which matters on a synced folder.
    CSV keeps the store readable and writable on a machine without pyarrow -
    worth more than the compression.
    """
    return ".parquet" if parquet_available() else ".csv"


def is_store(root: Path) -> bool:
    return (Path(root) / INDEX_NAME).exists()


def read_index(root: Path) -> dict:
    p = Path(root) / INDEX_NAME
    try:
        idx = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"{p} is missing - this is not an append-only store")
    except Exception as exc:
        raise ValueError(f"{p} is not valid JSON: {exc}")
    idx.setdefault("batches", [])
    return idx


def version_hash(index: dict) -> str:
    """Cheap, exact identity of a version: the ordered batch hashes.

    No file is read, so this can be called on every request.
    """
    return content_hash([(b["n"], b["sha256_16"]) for b in index["batches"]])


def _batch_path(root: Path, entry: dict) -> Path:
    return Path(root) / entry["file"]


def _disk_signature(root: Path, index: dict) -> str:
    """Cheap fingerprint of the files as they are right now, for cache keying."""
    sig = []
    for b in index["batches"]:
        p = _batch_path(root, b)
        try:
            st = p.stat()
            sig.append((b["file"], st.st_size, st.st_mtime_ns))
        except OSError:
            sig.append((b["file"], None, None))
    return content_hash(sig)


def check_batches(root: Path, index: dict, verify_hashes: bool = False) -> list[str]:
    """Problems with the batch files on disk, in plain language.

    Size is always checked because that is what catches the common failure on a
    syncing folder: a file that exists but has not finished downloading.
    Re-hashing is optional because it means reading everything.
    """
    problems = []
    if not parquet_available() and any(
            str(b.get("file", "")).endswith(".parquet") for b in index["batches"]):
        problems.append(
            "this store has parquet batches, but this Python has no parquet "
            "engine. Run: pip install pyarrow")
    for b in index["batches"]:
        p = _batch_path(root, b)
        if not p.exists():
            problems.append(f"batch {b['n']} ({b['file']}) is missing - if this "
                            f"folder syncs, it may not have downloaded yet")
            continue
        size = p.stat().st_size
        if b.get("n_bytes") and size != b["n_bytes"]:
            problems.append(
                f"batch {b['n']} ({b['file']}) is {size} bytes but was recorded "
                f"as {b['n_bytes']}. Either it has not finished downloading, or "
                f"it was edited in place - which an append-only store must never "
                f"be. Corrections go in a new batch.")
            continue
        if verify_hashes and file_hash(p) != b["sha256_16"]:
            problems.append(f"batch {b['n']} ({b['file']}) does not match its "
                            f"recorded hash - it has been modified in place, "
                            f"which an append-only store must never be")
    return problems


def load(root: Path, ligand_column: str | None = None,
         use_cache: bool = True) -> pd.DataFrame:
    """The whole store as one table: later batches win, every row tagged.

    The concatenated result is cached locally under the version hash, so the
    second read costs one parquet load rather than one per batch. That also
    means the app stays usable when the synced folder is slow or offline.
    """
    root = Path(root)
    index = read_index(root)
    if not index["batches"]:
        raise ValueError(f"{root} has no batches yet - add descriptors first")

    problems = check_batches(root, index)
    if problems:
        raise FileNotFoundError("; ".join(problems))

    # The store's own declared identity mode. A database of names has no
    # structures to match, so requiring RDKit for it would refuse a perfectly
    # usable table - every ROBERT benchmark set is one.
    id_kind = identity.clean_kind(index.get("identity_kind"))
    if id_kind == "smiles":
        chem.require_matching("Reading a descriptor store")

    # The cache key includes each file's size and modification time, so a batch
    # edited in place misses the cache and gets caught by the hash check below
    # rather than being served from a stale copy. It also includes the RDKit
    # version, because the materialised table holds canonicalised `_key` values
    # and RDKit's canonical output has changed between releases — a cached key
    # built under one version could silently stop matching queries canonicalised
    # under another.
    vh = version_hash(index)
    rd = content_hash(chem.fingerprint())[:8]
    cached = (MATERIALISED /
              f"{root.name}-{vh}-{_disk_signature(root, index)}-rd{rd}{batch_suffix()}")
    if use_cache and cached.exists():
        try:
            hit = _read_table(cached)
            side = cached.with_suffix(".report.json")
            if side.exists():
                hit.attrs["load_report"] = json.loads(side.read_text(encoding="utf-8"))
            return hit
        except Exception:
            cached.unlink(missing_ok=True)

    frames = []
    for b in index["batches"]:
        p = _batch_path(root, b)
        # Every batch is read here anyway, so verifying costs nothing extra -
        # and an append-only store that has been edited in place must never be
        # used silently.
        if file_hash(p) != b["sha256_16"]:
            raise ValueError(
                f"batch {b['n']} ({b['file']}) no longer matches the hash "
                f"recorded when it was added. A batch must never be edited in "
                f"place; corrections belong in a new batch. Restore the file "
                f"from version history, or remove its entry from index.json.")
        df = _read_table(p)
        df.columns = [str(c).strip() for c in df.columns]
        df["_batch"] = b["n"]
        frames.append(df)

    out = pd.concat(frames, ignore_index=True, sort=False)
    id_col = ligand_column or index.get("ligand_column") or "ligand_smiles"
    if id_col not in out.columns:
        raise ValueError(f"batches have no '{id_col}' column "
                         f"(found: {', '.join(map(str, out.columns[:12]))})")
    # Validate before dropping, and keep the report on the frame: a row whose
    # SMILES cannot be read used to disappear here without trace, and the
    # ligand would later be reported as absent from the library.
    if id_kind == "smiles":
        check = chem.validate_smiles_column(out[id_col], id_col)
        out["_key"] = check["canonical"]
    else:
        # `identity.key` again, and not a local strip/lower: this is the other
        # half of the join, and the two sides must normalise identically or the
        # lookup finds nothing and blames the library.
        keys = [identity.key(v, id_kind) for v in out[id_col]]
        blank = [str(out[id_col].iloc[i]) for i, k in enumerate(keys) if k is None]
        check = {"column": id_col, "n": int(len(keys)),
                 "n_readable": int(sum(k is not None for k in keys)),
                 "n_unreadable": len(blank), "unreadable": blank[:20],
                 "identity_kind": id_kind,
                 "note": ("Identified by identifier, matched as exact text after "
                          "trimming and case folding. No structure is read, so "
                          "nothing chemical is checked.")}
        out["_key"] = keys
    numeric = [c for c in out.columns
               if c not in (id_col, "_key", "_batch")
               and pd.api.types.is_numeric_dtype(out[c])]
    report = {**{k: v for k, v in check.items() if k != "canonical"},
              **chem.duplicate_conflicts(check, out, numeric)}
    out = out[out["_key"].notna()]

    # A later batch supersedes an earlier one cell by cell, not row by row: a
    # batch that supplies only one descriptor for a known ligand corrects that
    # descriptor and leaves the rest of the ligand alone. Row-wise replacement
    # would silently blank everything the batch did not mention - which is
    # exactly what a backfill batch looks like.
    out = (out.sort_values("_batch")
              .groupby("_key", as_index=False, sort=False)
              .last()
              .reset_index(drop=True))

    out.attrs["load_report"] = report
    if use_cache:
        try:
            _write_table(out, cached)
            # attrs do not survive a parquet/CSV round trip, so the report is
            # written beside the cached table
            (cached.with_suffix(".report.json")).write_text(
                json.dumps(to_jsonable(report), indent=2))
        except Exception:
            pass          # a cache we cannot write is not an error
    return out


def column_coverage(root: Path) -> dict:
    """Which descriptor columns are present in which batches.

    Matters because a column added part-way through the store's life is blank
    for every earlier ligand, and blanks are what make ligands unusable later.
    """
    root = Path(root)
    index = read_index(root)
    per_batch, all_cols = {}, []
    for b in index["batches"]:
        cols = b.get("columns")
        if cols is None:
            cols = list(_read_table(_batch_path(root, b)).columns)
        per_batch[b["n"]] = cols
        all_cols += [c for c in cols if c not in all_cols]
    everywhere = [c for c in all_cols if all(c in v for v in per_batch.values())]
    return {
        "columns": all_cols,
        "in_every_batch": everywhere,
        "partial": {c: [n for n, v in per_batch.items() if c in v]
                    for c in all_cols if c not in everywhere},
    }


def describe(root: Path) -> dict:
    """Summary for the interface, cheap enough to call on every page load."""
    root = Path(root)
    if not root.exists():
        return {"reachable": False, "path": str(root),
                "problem": "That folder is not reachable. If it lives in Box, "
                           "SharePoint or Drive, check the sync client is "
                           "running and the folder is downloaded, not "
                           "online-only."}
    index = read_index(root)
    batches = index["batches"]
    return {
        "reachable": True,
        "path": str(root),
        "format": index.get("store_format", FORMAT),
        "n_batches": len(batches),
        "version": len(batches),
        "version_hash": version_hash(index),
        "n_rows_total": sum(b.get("n_rows", 0) for b in batches),
        "problems": check_batches(root, index),
        "batches": [{k: b.get(k) for k in
                     ("n", "file", "n_rows", "added_utc", "added_by", "note")}
                    for b in batches[-25:]],
        "last_added": batches[-1].get("added_utc") if batches else None,
    }


def fingerprint(root: Path) -> dict:
    """What a saved model records, so its exact version can be identified later."""
    index = read_index(Path(root))
    return {
        "store_format": index.get("store_format", FORMAT),
        "version": len(index["batches"]),
        "version_hash": version_hash(index),
        "batches": [{"n": b["n"], "sha256_16": b["sha256_16"],
                     "n_rows": b.get("n_rows")} for b in index["batches"]],
    }


def compare(saved: dict, current: dict) -> dict | None:
    """What changed between the version a model used and the one on disk now.

    Growth is reported as growth, not as corruption - which is the whole point
    of an append-only store.
    """
    if saved.get("version_hash") == current.get("version_hash"):
        return None
    old = {b["n"]: b["sha256_16"] for b in saved.get("batches", [])}
    new = {b["n"]: b["sha256_16"] for b in current.get("batches", [])}
    added = sorted(n for n in new if n not in old)
    changed = sorted(n for n in old if n in new and old[n] != new[n])
    removed = sorted(n for n in old if n not in new)
    return {
        "batches_added": added,
        "batches_changed": changed,
        "batches_removed": removed,
        "message": (
            (f"{len(added)} batch(es) of descriptors were added since this model "
             f"was saved. Its own version is still intact, so its reported "
             f"performance still stands; retrain to make use of the new data. "
             if added and not changed and not removed else "")
            + (f"Batches {changed} were modified in place, which an append-only "
               f"store must never be - this model's provenance is broken. "
               if changed else "")
            + (f"Batches {removed} are gone, so this model cannot be rebuilt. "
               if removed else "")).strip(),
        "provenance_intact": not (changed or removed),
    }


# --------------------------------------------------------------------------- #
# writing
# --------------------------------------------------------------------------- #
def init_store(root: Path, metadata: dict, ligand_column: str = "ligand_smiles",
               identity_kind: str = identity.DEFAULT_KIND) -> dict:
    """Create an empty store. Safe to call on an existing one (does nothing)."""
    root = Path(root)
    (root / BATCH_DIR).mkdir(parents=True, exist_ok=True)
    if not (root / "metadata.json").exists():
        _atomic_write(root / "metadata.json",
                      json.dumps(to_jsonable(metadata), indent=2))
    if not (root / INDEX_NAME).exists():
        _atomic_write(root / INDEX_NAME, json.dumps({
            "store_format": FORMAT,
            "created_utc": utc_now(),
            "ligand_column": ligand_column,
            # Recorded on the store, not inferred per read: a database of
            # identifiers must not be re-read one day as structures.
            "identity_kind": identity.clean_kind(identity_kind),
            "batches": [],
        }, indent=2))
    return describe(root)


def _atomic_write(path: Path, text: str) -> None:
    """Write via a temporary file and rename.

    On a syncing folder this matters: a half-written file must never appear
    under the real name, or the sync client will upload the half.
    """
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _slug(s: str) -> str:
    return (re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-") or "batch")[:40]


def add_batch(root: Path, table: pd.DataFrame, note: str = "",
              added_by: str = "", source: str = "",
              ligand_column: str | None = None) -> dict:
    """Append one batch of new or corrected descriptor rows.

    Validates before writing, and reports exactly what it did - including
    which ligands it could not read and which columns differ from the rest of
    the store, because those are the two things that quietly ruin a dataset.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"{root} is not reachable")
    if not is_store(root):
        raise ValueError(f"{root} is not an append-only store (no {INDEX_NAME})")

    index = read_index(root)
    index_state = content_hash(index)      # to detect a concurrent append later
    id_col = ligand_column or index.get("ligand_column") or "ligand_smiles"

    df = table.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if id_col not in df.columns:
        raise ValueError(f"the new rows have no '{id_col}' column "
                         f"(found: {', '.join(map(str, df.columns[:12]))})")

    ap_kind = identity.clean_kind(index.get("identity_kind"))
    canon = [identity.key(v, ap_kind) for v in df[id_col]]
    unreadable = [str(df[id_col].iloc[i])
                  for i, c in enumerate(canon) if c is None]
    df = df[[c is not None for c in canon]].copy()
    df[id_col] = [c for c in canon if c is not None]
    before = len(df)
    df = df.drop_duplicates(id_col, keep="last").reset_index(drop=True)
    if df.empty:
        raise ValueError(
            "none of these rows had a readable ligand structure" if ap_kind == "smiles"
            else f"none of these rows had a usable '{id_col}' identifier")

    numeric = [c for c in df.columns
               if c != id_col and pd.api.types.is_numeric_dtype(df[c])]
    if not numeric:
        raise ValueError("none of the columns besides the ligand are numeric, "
                         "so there are no descriptors to store")

    # what this batch does to the store as a whole
    existing_cols = column_coverage(root)["columns"] if index["batches"] else []
    existing_keys: set[str] = set()
    if index["batches"]:
        try:
            existing_keys = set(load(root, id_col)["_key"])
        except Exception:
            pass
    new_ligands = [k for k in df[id_col] if k not in existing_keys]
    superseded = [k for k in df[id_col] if k in existing_keys]

    n = (max((b["n"] for b in index["batches"]), default=0)) + 1
    fname = (f"{BATCH_DIR}/{n:04d}-{date.today().isoformat()}"
             f"-{_slug(note or 'batch')}{batch_suffix()}")
    path = root / fname
    path.parent.mkdir(parents=True, exist_ok=True)

    # Claim the name first, exclusively: if another writer got this batch
    # number, fail loudly rather than overwrite their file.
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        os.close(fd)
    except FileExistsError:
        raise ValueError(
            f"batch {n} already exists ({fname}). Another process is writing to "
            f"this store - wait for it to finish and try again.")

    # Write beside the target and rename: a half-written file must never appear
    # under its real name, or a sync client will upload the half.
    tmp = path.with_name(path.name + ".tmp")
    _write_table(df, tmp, path.suffix)
    tmp.replace(path)

    entry = {
        "n": n,
        "file": fname,
        "sha256_16": file_hash(path),
        "n_bytes": path.stat().st_size,
        "n_rows": int(len(df)),
        "columns": list(df.columns),
        "added_utc": utc_now(),
        "added_by": added_by,
        "note": note,
        "source": source,
    }
    # Re-read the index and check nobody else appended while we were writing.
    # One writer is the intended case, but a cron job and the app both count as
    # writers, and a lost batch would be invisible.
    fresh = read_index(root)
    if content_hash(fresh) != index_state:
        path.unlink(missing_ok=True)
        raise ValueError(
            f"the store changed while this batch was being written (it is now at "
            f"version {len(fresh['batches'])}). Nothing was recorded; run the "
            f"same command again.")
    fresh["batches"].append(entry)
    fresh["store_format"] = fresh.get("store_format", FORMAT)
    fresh["ligand_column"] = id_col
    _atomic_write(root / INDEX_NAME, json.dumps(to_jsonable(fresh), indent=2))
    index = fresh

    return {
        "batch": entry,
        "version": len(index["batches"]),
        "version_hash": version_hash(index),
        "n_rows_written": int(len(df)),
        "n_new_ligands": len(new_ligands),
        "n_superseded_ligands": len(superseded),
        "superseded_ligands": superseded[:50],
        "n_duplicate_rows_in_input": int(before - len(df)),
        "n_unreadable_structures": len(unreadable),
        "unreadable_structures": unreadable[:20],
        "columns_new_to_the_store": [c for c in df.columns
                                     if existing_cols and c not in existing_cols],
        "columns_missing_from_this_batch": [c for c in existing_cols
                                           if c not in df.columns],
        "path": str(path),
    }


def verify(root: Path) -> dict:
    """Full check: re-hash every batch. Slow on purpose; run it when in doubt."""
    root = Path(root)
    index = read_index(root)
    problems = check_batches(root, index, verify_hashes=True)
    return {
        "path": str(root),
        "n_batches": len(index["batches"]),
        "version_hash": version_hash(index),
        "ok": not problems,
        "problems": problems,
        "checked_utc": utc_now(),
    }
