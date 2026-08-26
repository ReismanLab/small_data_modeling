"""A session = one uploaded table and everything decided about it.

Kept on disk so the interface can be closed and reopened, and so the record of
"which file, which columns, which corrections" survives with the run.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pandas as pd

from . import ingest
from .paths import SESSIONS_DIR
from .provenance import (content_hash, file_hash, frame_hash, new_id,
                         to_jsonable, utc_now)


def _dir(session_id: str) -> Path:
    name = Path(str(session_id)).name
    if name != session_id or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or ".." in name:
        raise KeyError(f"Unknown session '{session_id}'")
    d = SESSIONS_DIR / name
    if not (d / "session.json").exists():
        raise KeyError(f"Unknown session '{session_id}'")
    return d


def create(upload_path: Path, original_name: str, sheet: str | None = None) -> dict:
    sid = new_id("ds")
    d = SESSIONS_DIR / sid
    (d / "upload").mkdir(parents=True, exist_ok=True)
    # never trust a filename from a browser: strip any directory part
    original_name = Path(str(original_name)).name or "uploaded_table.csv"
    stored = d / "upload" / original_name
    shutil.copy2(upload_path, stored)

    df, info = ingest.read_table(stored, sheet)
    detected = ingest.detect_columns(df)
    mapping = {k: detected.get(k) for k in
               ("ligand", "ee", "yield", "ligand_name")} | \
              {"reference": detected.get("reference", []),
               "notes": detected.get("notes", [])}
    issues, summary = ingest.validate(df, mapping)

    df.to_csv(d / "raw.csv", index=False)
    state = {
        "session_id": sid,
        "created_utc": utc_now(),
        "file": {**info, "original_name": original_name,
                 "stored_at": str(stored), "sha256_16": file_hash(stored)},
        "table_hash": frame_hash(df),
        "detected": detected,
        "mapping": mapping,
        "mapping_source": "auto-detected",
        "issues": [i.dict() for i in issues],
        "summary": summary,
        "preview": _preview(df),
        "history": [{"utc": utc_now(), "action": "upload",
                     "detail": {"file": original_name, "rows": info["n_rows"]}}],
    }
    _write(d, state)
    return state


def _preview(df: pd.DataFrame, n: int = 12) -> dict:
    head = df.head(n)
    # cast to object first: a float64 column cannot hold None, so blanks would
    # survive as NaN and NaN is not valid JSON
    head = head.astype(object).where(pd.notna(head), None)
    return {"columns": list(df.columns),
            "rows": head.to_dict("records"),
            "n_rows": int(len(df))}


def _write(d: Path, state: dict) -> None:
    (d / "session.json").write_text(json.dumps(to_jsonable(state), indent=2))


def get(session_id: str) -> dict:
    return json.loads((_dir(session_id) / "session.json").read_text())


def raw_table(session_id: str) -> pd.DataFrame:
    return pd.read_csv(_dir(session_id) / "raw.csv")


def clean_table(session_id: str) -> pd.DataFrame:
    p = _dir(session_id) / "clean.csv"
    if not p.exists():
        raise FileNotFoundError("Confirm the column mapping first")
    return pd.read_csv(p)


def set_mapping(session_id: str, mapping: dict,
                replicate_policy: str = "mean") -> dict:
    """Apply a user-corrected mapping, re-validate, and build the tidy table."""
    d = _dir(session_id)
    state = get(session_id)
    df = raw_table(session_id)

    # Merge on key presence, not on truthiness: sending ligand_name=None means
    # "there is no such column", and must be able to clear a wrong detection.
    merged = dict(state["mapping"])
    for key in ("ligand", "ee", "yield", "ligand_name"):
        if key in mapping:
            merged[key] = mapping[key] or None
    for key in ("reference", "notes", "keep_numeric"):
        if key in mapping and mapping[key] is not None:
            merged[key] = list(mapping[key])
        merged.setdefault(key, [])

    issues, summary = ingest.validate(df, merged)
    state.update(mapping=merged, mapping_source="user-confirmed",
                 issues=[i.dict() for i in issues], summary=summary,
                 replicate_policy=replicate_policy)

    blocking = [i for i in state["issues"] if i["severity"] == "error"]
    state["blocking_issues"] = blocking
    state["can_proceed"] = not blocking

    if not blocking:
        clean, report = ingest.build_clean_table(df, merged, replicate_policy)
        clean.to_csv(d / "clean.csv", index=False)
        state["clean"] = {
            **report,
            "columns": list(clean.columns),
            "table_hash": frame_hash(clean),
            "ligands": clean["ligand_smiles"].tolist(),
            "available_outcomes": [k for k in ingest.OUTCOME_KINDS
                                   if k in clean.columns and clean[k].notna().any()],
            "group_columns": [c for c in clean.columns
                              if c not in ("ligand_smiles", "ligand_input", "ee",
                                           "yield", "source_row", "n_replicates")],
        }
        state["mode"] = "train" if state["clean"]["available_outcomes"] \
            else "virtual_screening"
    state["history"].append({"utc": utc_now(), "action": "set_mapping",
                             "detail": {"mapping": merged,
                                        "replicate_policy": replicate_policy,
                                        "blocking": len(blocking)}})
    _write(d, state)
    return state


def note(session_id: str, action: str, detail: dict) -> None:
    d = _dir(session_id)
    state = get(session_id)
    state["history"].append({"utc": utc_now(), "action": action, "detail": detail})
    _write(d, state)


def list_sessions() -> list[dict]:
    out = []
    for d in sorted(SESSIONS_DIR.iterdir(), reverse=True):
        p = d / "session.json"
        if not p.exists():
            continue
        try:
            s = json.loads(p.read_text())
        except Exception:
            continue
        out.append({
            "session_id": s["session_id"], "created_utc": s["created_utc"],
            "file": s["file"].get("original_name"),
            "n_rows": s["file"].get("n_rows"),
            "mode": s.get("mode"),
            "outcomes": (s.get("clean") or {}).get("available_outcomes", []),
            "n_ligands": (s.get("clean") or {}).get("rows_out"),
        })
    return out
