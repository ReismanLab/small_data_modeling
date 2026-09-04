"""Traceability layer.

Rule of the project: nothing is produced without a record of how it was produced.

Two ideas only:
  * `content_hash(obj)`  - a stable fingerprint of any JSON-able thing.
  * `Manifest`           - an append-only log of steps written to manifest.json.

A step records: what code ran, on which inputs (by hash), with which
parameters, how long it took, and what it produced (by hash). Given a
manifest you can always answer "where did this number come from?".
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .paths import ROOT

CODE_FILE_GLOB = "backend/*.py"


# --------------------------------------------------------------------------- #
# hashing
# --------------------------------------------------------------------------- #
def _canonical(obj: Any) -> Any:
    """Make numpy / pandas / Path values JSON-able and order-stable.

    NaN and infinity become None: they are not valid JSON, and a blank cell
    must never travel as the string "NaN".
    """
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _canonical(obj[k]) for k in sorted(obj, key=str)}
    if isinstance(obj, (list, tuple)):
        return [_canonical(v) for v in obj]
    if isinstance(obj, set):
        return sorted(_canonical(v) for v in obj)
    if hasattr(obj, "item") and getattr(obj, "shape", None) == ():  # numpy scalar
        return _canonical(obj.item())
    if hasattr(obj, "tolist"):  # numpy array
        return _canonical(obj.tolist())
    return str(obj)


def to_jsonable(obj: Any) -> Any:
    """Public alias - use before json.dump on anything pipeline-produced."""
    return _canonical(obj)


def content_hash(obj: Any) -> str:
    """Fingerprint of a JSON-able object. Same content -> same hash, always."""
    blob = json.dumps(_canonical(obj), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def file_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def frame_hash(df) -> str:
    """Fingerprint of a dataframe's values, columns and index order."""
    import pandas as pd  # local import keeps this module importable bare

    return content_hash(
        {
            "columns": list(map(str, df.columns)),
            "index": list(map(str, df.index)),
            "values": pd.util.hash_pandas_object(df, index=True).tolist(),
        }
    )


# --------------------------------------------------------------------------- #
# environment fingerprint
# --------------------------------------------------------------------------- #
def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def code_version() -> dict:
    """Identify the exact code that ran: git commit if available, else file hashes."""
    files = sorted(ROOT.glob(CODE_FILE_GLOB))
    return {
        "git_commit": _git_commit(),
        "source_hash": content_hash({f.name: file_hash(f) for f in files}),
        "files": {f.name: file_hash(f) for f in files},
    }


def environment() -> dict:
    def ver(mod: str) -> str | None:
        try:
            return __import__(mod).__version__
        except Exception:
            return None

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "packages": {m: ver(m) for m in
                     ("numpy", "pandas", "sklearn", "scipy", "rdkit", "joblib")},
    }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id(prefix: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{prefix}-{stamp}-{uuid.uuid4().hex[:6]}"


# --------------------------------------------------------------------------- #
# manifest
# --------------------------------------------------------------------------- #
class Manifest:
    """Append-only provenance record for one run, persisted after every step."""

    def __init__(self, run_id: str, directory: Path, kind: str, spec: dict | None = None):
        self.path = Path(directory) / "manifest.json"
        self.data: dict = {
            "run_id": run_id,
            "kind": kind,
            "created_utc": utc_now(),
            "spec": spec or {},
            "spec_hash": content_hash(spec or {}),
            "code_version": code_version(),
            "environment": environment(),
            "steps": [],
            "status": "running",
        }
        self.save()

    # -- persistence -------------------------------------------------------- #
    @classmethod
    def load(cls, directory: Path) -> "Manifest":
        obj = cls.__new__(cls)
        obj.path = Path(directory) / "manifest.json"
        obj.data = json.loads(obj.path.read_text(encoding="utf-8"))
        return obj

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(_canonical(self.data), indent=2), encoding="utf-8")
        tmp.replace(self.path)

    # -- steps -------------------------------------------------------------- #
    def step(self, name: str, **params) -> "_Step":
        """`with manifest.step("split", strategy="random") as s: ...`"""
        return _Step(self, name, params)

    def record(self, name: str, params: dict, inputs: dict, outputs: dict,
               duration_s: float, cached: bool = False, notes: str | None = None) -> dict:
        entry = {
            "step_index": len(self.data["steps"]),
            "step": name,
            "step_id": content_hash({"n": name, "p": params, "i": inputs}),
            "params": params,
            "inputs": inputs,
            "outputs": outputs,
            "duration_s": round(duration_s, 4),
            "from_cache": cached,
            "timestamp_utc": utc_now(),
        }
        if notes:
            entry["notes"] = notes
        self.data["steps"].append(entry)
        self.save()
        return entry

    def set(self, key: str, value) -> None:
        self.data[key] = value
        self.save()

    def finish(self, status: str = "completed", error: str | None = None) -> None:
        self.data["status"] = status
        self.data["finished_utc"] = utc_now()
        if error:
            self.data["error"] = error
        self.save()


class _Step:
    def __init__(self, manifest: Manifest, name: str, params: dict):
        self.m, self.name, self.params = manifest, name, params
        self.inputs: dict = {}
        self.outputs: dict = {}
        self.cached = False
        self.notes: str | None = None

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.m.record(self.name, self.params, self.inputs, self.outputs,
                      time.perf_counter() - self.t0, self.cached, self.notes)
        return False
