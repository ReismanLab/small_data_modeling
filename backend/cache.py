"""Content-addressed cache so the same computation never runs twice.

Key = hash of (step name, code version, parameters, input fingerprints).
Change any of those and you get a fresh computation; change none and you get
the stored result back. Each entry keeps a small .json sidecar so the cache
itself is inspectable and traceable.
"""
from __future__ import annotations

import pickle
import shutil
from pathlib import Path
from typing import Any, Callable

from .paths import CACHE_DIR
from .provenance import code_version, content_hash, to_jsonable, utc_now

_CODE = None


def _cv() -> str:
    global _CODE
    if _CODE is None:
        _CODE = code_version()["source_hash"]
    return _CODE


def cache_key(step: str, params: dict, inputs: dict) -> str:
    """Content address for one step.

    The chemistry toolkit version is part of the key, not just the code
    version: ligand identity comes from RDKit canonical SMILES, so an RDKit
    upgrade can change which descriptor row a ligand resolves to without any
    source file changing. Without this, a stale cache would survive that.
    """
    from . import chem
    return content_hash({"step": step, "code": _cv(), "chem": chem.fingerprint(),
                         "params": params, "inputs": inputs})


def _entry(key: str) -> Path:
    return CACHE_DIR / key[:2] / key


def get(key: str) -> tuple[bool, Any]:
    p = _entry(key) / "value.pkl"
    if not p.exists():
        return False, None
    try:
        with open(p, "rb") as fh:
            return True, pickle.load(fh)
    except Exception:
        return False, None


def put(key: str, value: Any, step: str, params: dict, inputs: dict) -> None:
    d = _entry(key)
    d.mkdir(parents=True, exist_ok=True)
    try:
        with open(d / "value.pkl", "wb") as fh:
            pickle.dump(value, fh, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        return
    import json
    (d / "meta.json").write_text(json.dumps(to_jsonable({
        "key": key, "step": step, "params": params, "inputs": inputs,
        "code_version": _cv(), "stored_utc": utc_now(),
    }), indent=2))


def memo(step: str, params: dict, inputs: dict, compute: Callable[[], Any],
         enabled: bool = True) -> tuple[Any, bool, str]:
    """Return (value, came_from_cache, key)."""
    key = cache_key(step, params, inputs)
    if enabled:
        hit, val = get(key)
        if hit:
            return val, True, key
    val = compute()
    if enabled:
        put(key, val, step, params, inputs)
    return val, False, key


def stats() -> dict:
    entries = list(CACHE_DIR.glob("*/*/value.pkl"))
    return {
        "entries": len(entries),
        "size_mb": round(sum(p.stat().st_size for p in entries) / 1e6, 2),
        "path": str(CACHE_DIR),
    }


def clear() -> dict:
    n = stats()
    for child in CACHE_DIR.iterdir():
        shutil.rmtree(child, ignore_errors=True)
    return {"cleared": n["entries"], "freed_mb": n["size_mb"]}
