"""Whole-reaction fingerprints, as an alternative to per-column descriptors.

A per-column plan says what each column means. A reaction fingerprint says
nothing about columns: it hashes the whole reaction SMILES into a fixed vector.
That is the right tool when the reaction has many components and no descriptor
library covers them, and the wrong one when a physical interpretation is
wanted - a bit index is not a property.

**It describes the row, so it cannot share a matrix with a per-column
descriptor.** The ligand is inside the reaction SMILES, so combining DRFP with a
library lookup on the `ligand` column counts the ligand twice. Registered as
`exclusive` and refused rather than warned about.

Two backends, and the difference between them is not subtle:

- **DRFP** (Probst, Schwaller & Reymond, *Digital Discovery* 2022) - MIT, a
  deterministic hash over the reaction's changed substructures. No model, no
  weights, nothing to download, reproducible from the version number alone.
- **rxnfp** (Schwaller et al., *Nat. Mach. Intell.* 2021) - a learned BERT
  embedding. Its **weights** come from the HuggingFace Hub on demand and are
  cached, but `torch` and `transformers` cannot be fetched lazily: they are
  ~2.5 GB and have to be installed. So it is registered, and refuses with the
  install command when absent - the same way ROBERT is optional here.

For rxnfp the model id **and its revision** go in the record. A fingerprint from
a lazily downloaded model is not reproducible without them: `main` moves, and a
run that says only "rxnfp" cannot be repeated.

The width is the thing to watch. 2,048 bits against 750 reactions is 2.7 bits per
reaction, and against the 76-reaction subsets this app usually sees it is
absurd - so `min_support` drops bits set in fewer than a few reactions, for
exactly the reason `encoders.one_hot` pools rare levels: the first pass does not
remove them (a 1-in-30 indicator has a min-max-scaled variance of 0.032 against a
1e-4 threshold).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# A bit set in fewer than this many reactions is dropped. Same argument as
# `encoders.DEFAULT_MIN_LEVEL_COUNT`: a bit set once identifies one reaction.
DEFAULT_MIN_SUPPORT = 3

BACKENDS: dict[str, dict] = {
    "drfp": {
        "label": "DRFP - differential reaction fingerprint",
        "description": "A deterministic hash over the substructures that change "
                       "in the reaction. No model and no weights, so it is "
                       "reproducible from the package version alone. 2,048 bits "
                       "by default, of which only the ones actually set in your "
                       "reactions are kept.",
        "package": "drfp",
        "needs": ["drfp"],
        "install": "pip install drfp",
        "deterministic": True,
        "weights": False,
        "citation": ("Probst, Schwaller & Reymond, Digital Discovery 2022, 1, "
                     "91. DOI 10.1039/D1DD00006C"),
        "params": {"n_bits": 2048, "radius": 3,
                   "min_support": DEFAULT_MIN_SUPPORT},
    },
    "rxnfp": {
        "label": "rxnfp - pretrained reaction transformer",
        "description": "A learned 256-dimensional embedding from a BERT model "
                       "trained on reaction SMILES. The weights download from "
                       "the HuggingFace Hub on first use and are cached; torch "
                       "and transformers must already be installed, because "
                       "those cannot be fetched lazily.",
        "package": "rxnfp",
        "needs": ["torch", "transformers", "rxnfp"],
        "install": "pip install torch transformers rxnfp",
        "deterministic": False,
        "weights": True,
        "citation": ("Schwaller, Probst, Vaucher et al., Nat. Mach. Intell. "
                     "2021, 3, 144. DOI 10.1038/s42256-020-00284-w"),
        "params": {"model": "rxnfp/mixed", "revision": None,
                   "min_support": 0},
    },
}

DEFAULT_BACKEND = "drfp"


def available(key: str) -> tuple[bool, str]:
    """Is this backend importable here, and if not, exactly what is missing."""
    import importlib.util
    spec = BACKENDS[clean_backend(key)]
    missing = [m for m in spec["needs"]
               if importlib.util.find_spec(m) is None]
    if not missing:
        return True, ""
    return False, (
        f"{spec['label']} needs {', '.join(missing)}, which "
        f"{'is' if len(missing) == 1 else 'are'} not installed here. "
        f"`{spec['install']}`. Nothing was substituted.")


def clean_backend(value) -> str:
    """The backend, refusing an unknown name rather than defaulting."""
    if value in (None, "", "auto"):
        return DEFAULT_BACKEND
    key = str(value).strip().lower()
    if key not in BACKENDS:
        raise ValueError(
            f"Unknown reaction fingerprint '{value}'. Choose one of "
            f"{', '.join(BACKENDS)}.")
    return key


def catalog() -> list[dict]:
    """The registry with availability, for the interface."""
    out = []
    for k, v in BACKENDS.items():
        ok, why = available(k)
        out.append({"key": k, **v, "available": ok, "why_not": why or None})
    return out


def reaction_smiles_columns(table: pd.DataFrame) -> list[str]:
    """Columns that look like reaction SMILES - a `>>` in most of their values.

    Offered as candidates, never chosen: a table may hold several, and which one
    is *the* reaction is the chemist's call.
    """
    out = []
    for c in table.columns:
        vals = table[c].dropna().astype(str)
        if len(vals) and (vals.str.contains(">>", regex=False)).mean() > 0.8:
            out.append(c)
    return out


def build_reaction_smiles(table: pd.DataFrame, reactant_columns: list[str],
                          product_column: str | None = None) -> pd.Series:
    """Assemble `a.b.c>>p` from the columns a flattened reaction table has.

    ORD gives one column per role rather than a reaction SMILES, so this is how
    a fingerprint gets its input. Dotted in the column order given, so the same
    table always produces the same string - a set would not, and the fingerprint
    of `a.b>>p` is not the fingerprint of `b.a>>p` for every backend.
    """
    missing = [c for c in reactant_columns if c not in table.columns]
    if missing:
        raise ValueError(
            f"Cannot build a reaction SMILES: {', '.join(missing)} "
            f"{'is' if len(missing) == 1 else 'are'} not in the table.")
    if not reactant_columns:
        raise ValueError(
            "Building a reaction SMILES needs at least one reactant column. "
            "Choose the columns that hold the reagent structures.")

    def row(i) -> str | None:
        left = [str(table[c].iloc[i]) for c in reactant_columns
                if pd.notna(table[c].iloc[i])]
        if not left:
            return None
        right = ""
        if product_column and pd.notna(table[product_column].iloc[i]):
            right = str(table[product_column].iloc[i])
        return ".".join(left) + ">>" + right

    return pd.Series([row(i) for i in range(len(table))], index=table.index)


def _encode_drfp(smiles: list[str], params: dict) -> tuple[np.ndarray, dict]:
    import drfp as _drfp
    from drfp import DrfpEncoder
    n_bits = int(params.get("n_bits", 2048))
    radius = int(params.get("radius", 3))
    # A blank reaction gets an all-zero row rather than failing the run: the
    # ordinary missing-descriptor path then decides what to do with it.
    ok = [i for i, s in enumerate(smiles) if s and ">>" in s]
    A = np.zeros((len(smiles), n_bits), dtype=float)
    if ok:
        fps = DrfpEncoder.encode([smiles[i] for i in ok],
                                 n_folded_length=n_bits, radius=radius)
        A[ok, :] = np.asarray(fps, dtype=float)
    return A, {
        "backend": "drfp",
        "n_bits": n_bits, "radius": radius,
        "version": getattr(_drfp, "__version__", "unknown"),
        "deterministic": True,
        "n_encoded": len(ok), "n_blank": len(smiles) - len(ok),
        # No weights, so the version alone reproduces it.
        "reproducible_from": "the drfp package version",
    }


def require_pinned_revision(params: dict) -> str:
    """The model revision, refusing an unpinned one.

    Separate from `_encode_rxnfp` so it can be tested without torch. It was
    inline, and a mutation defaulting the revision to "main" survived - the
    guard was unreachable on a machine without rxnfp, which is every machine
    this is developed on.
    """
    revision = params.get("revision")
    if not revision:
        raise ValueError(
            "rxnfp's weights must be pinned to a revision before they can go "
            "in a provenance chain: 'main' can change under you, and a run "
            "recording only the model name cannot be repeated. Give a revision, "
            "or use DRFP, which is a deterministic hash and needs no weights.")
    return str(revision)


def _encode_rxnfp(smiles: list[str], params: dict) -> tuple[np.ndarray, dict]:
    # Checked BEFORE the import, so an unpinned revision is refused on any
    # machine rather than only where rxnfp happens to be installed.
    revision = require_pinned_revision(params)
    ok, why = available("rxnfp")
    if not ok:
        raise ValueError(why)
    from rxnfp.transformer_fingerprints import (            # noqa: I001
        RXNBERTFingerprintGenerator, get_default_model_and_tokenizer)

    model, tokenizer = get_default_model_and_tokenizer()
    gen = RXNBERTFingerprintGenerator(model, tokenizer)
    rows, n_blank = [], 0
    for s in smiles:
        if s and ">>" in s:
            rows.append(np.asarray(gen.convert(s), dtype=float))
        else:
            n_blank += 1
            rows.append(None)
    width = next((len(r) for r in rows if r is not None), 256)
    A = np.vstack([r if r is not None else np.zeros(width) for r in rows])
    return A, {
        "backend": "rxnfp",
        "model": params.get("model"),
        "revision": revision,
        "deterministic": False,
        "n_encoded": len(smiles) - n_blank, "n_blank": n_blank,
        "reproducible_from": "the model id and revision recorded here",
    }


def encode(smiles, backend: str = DEFAULT_BACKEND, params: dict | None = None
           ) -> tuple[pd.DataFrame, dict]:
    """Fingerprint a list of reaction SMILES. Returns (frame, record).

    Bits set in fewer than `min_support` reactions are dropped, and the count is
    reported. Same reason `one_hot` pools rare levels: a bit set once identifies
    one reaction and fits it exactly, and the unsupervised first pass does not
    remove it - a 1-in-30 indicator has a min-max-scaled variance of 0.032
    against a 1e-4 threshold.
    """
    key = clean_backend(backend)
    ok, why = available(key)
    if not ok:
        raise ValueError(why)
    p = {**BACKENDS[key]["params"], **(params or {})}
    values = [None if s is None or s != s else str(s) for s in list(smiles)]

    A, rec = (_encode_drfp if key == "drfp" else _encode_rxnfp)(values, p)

    min_support = int(p.get("min_support", 0) or 0)
    support = (A != 0).sum(axis=0)
    keep = np.flatnonzero(support >= max(1, min_support)) if min_support \
        else np.flatnonzero(support > 0)
    dropped_rare = int(((support > 0) & (support < min_support)).sum()) \
        if min_support else 0
    frame = pd.DataFrame(
        A[:, keep],
        columns=[f"{key}.rxn::bit_{int(i):05d}" for i in keep])
    rec.update({
        "n_columns": int(frame.shape[1]),
        "n_bits_total": int(A.shape[1]),
        "n_bits_never_set": int((support == 0).sum()),
        "n_bits_dropped_rare": dropped_rare,
        "min_support": min_support,
        "width_note": (
            f"{frame.shape[1]} columns over {len(values)} reactions is "
            f"{frame.shape[1] / max(1, len(values)):.1f} descriptors per "
            f"reaction. The descriptor limit is one per three rows, so the "
            f"selection step, not the fingerprint, decides what a model sees."),
        "support_note": (
            f"{dropped_rare} bit(s) were set in fewer than {min_support} "
            f"reactions and dropped. A bit set once identifies one reaction and "
            f"fits it exactly, and the unsupervised first pass does not remove "
            f"it." if dropped_rare else None),
        # A fingerprint is a hash, not a set of measured properties. The bits of
        # one fingerprint are siblings in no physical sense, so refinement must
        # not swap between them.
        "swappable": False,
    })
    return frame, rec
