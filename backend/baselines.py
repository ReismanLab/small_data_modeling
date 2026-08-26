"""Baselines, run automatically beside every descriptor model.

From the BUNNY SI §6.4: the descriptor models were benchmarked against Morgan
fingerprints and a one-hot encoding of ligand class, and the class encoding
alone reached Q²_test = 0.663 — competitive with the best descriptor model.

That is the number that decides whether computed descriptors earned their DFT
time. A report that omits it is flattering itself, so these run on the same
split, through the same model, without being asked.

Three baselines, in increasing order of what they concede:

    mean          predict the training mean. Q² ≈ 0 by construction.
    ligand_class  one-hot of chelate family. "Which kind of ligand is it?"
    morgan        circular fingerprints. Structure, but no physics.
"""
from __future__ import annotations

import numpy as np

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    RDKIT = True
except Exception:                                    # pragma: no cover
    RDKIT = False

MORGAN_RADIUS = 2
MORGAN_BITS = 1024


def mean_features(n_rows: int) -> tuple[np.ndarray, list[str]]:
    """No information at all: an intercept-only model."""
    return np.zeros((n_rows, 1)), ["intercept_only"]


def onehot_features(labels: list[str]) -> tuple[np.ndarray, list[str]]:
    """One column per ligand class, as in the SI's `type_pyox`, `type_biox`."""
    levels = sorted({str(v) for v in labels if v is not None})
    A = np.zeros((len(labels), len(levels)))
    for i, v in enumerate(labels):
        if v is not None and str(v) in levels:
            A[i, levels.index(str(v))] = 1.0
    return A, [f"type_{v}" for v in levels]


def morgan_features(smiles: list[str], radius: int = MORGAN_RADIUS,
                    n_bits: int = MORGAN_BITS,
                    drop_constant: bool = True) -> tuple[np.ndarray, list[str]]:
    """Morgan fingerprints, radius 2, as the SI's `morgan_1103` implies.

    Constant bits are dropped: with 30 ligands almost every bit is constant,
    and leaving them in would make the baseline look artificially wide.
    """
    if not RDKIT:
        raise RuntimeError("Morgan fingerprints need RDKit (pip install rdkit)")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    rows = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if mol is None:
            rows.append(np.zeros(n_bits))
            continue
        rows.append(np.frombuffer(
            gen.GetFingerprintAsNumPy(mol).tobytes(), dtype=np.uint8
        ).astype(float)[:n_bits])
    A = np.vstack(rows) if rows else np.zeros((0, n_bits))
    names = [f"morgan_{i}" for i in range(A.shape[1])]
    if drop_constant and len(A):
        keep = [j for j in range(A.shape[1]) if A[:, j].std() > 1e-12]
        A, names = A[:, keep], [names[j] for j in keep]
    return A, names


# --------------------------------------------------------------------------- #
def evaluate(y, folds, feature_blocks: dict, model_fn) -> dict:
    """Score every feature block on the same folds, with the same model.

    `feature_blocks` maps a name to (matrix, column_names). `model_fn(A_tr,
    y_tr, A_te)` returns predictions for the test rows. Using one model across
    all blocks is the point: any difference is then attributable to the
    features, not to the algorithm.
    """
    from . import splits as _splits

    y = np.asarray(y, float)
    out = {}
    for label, (A, names) in feature_blocks.items():
        A = np.asarray(A, float)

        def predict_fold(f, _A=A):
            tr = np.array(f["train_index"], int)
            te = np.array(f["test_index"], int)
            if not len(te):
                return [], [], []
            return te, y[te], model_fn(_A[tr], y[tr], _A[te])

        pooled = _splits.pooled_predictions(folds, predict_fold)
        out[label] = {**pooled, "n_features": int(A.shape[1]),
                      "features": names[:20]}
    return out


def compare(results: dict, descriptor_key: str = "descriptors") -> dict:
    """State plainly whether the descriptors beat every baseline."""
    if descriptor_key not in results:
        return {"verdict": "unknown", "reason": f"no '{descriptor_key}' result"}
    d = results[descriptor_key].get("q2")
    others = {k: v.get("q2") for k, v in results.items() if k != descriptor_key}
    if d is None:
        return {"verdict": "unknown", "reason": "descriptor model has no Q²"}

    beaten = {k: v for k, v in others.items() if v is not None and d > v}
    lost = {k: v for k, v in others.items() if v is not None and d <= v}
    verdict = "descriptors_win" if not lost else "baseline_matches_or_wins"
    return {
        "verdict": verdict,
        "descriptor_q2": d,
        "baseline_q2": others,
        "beaten": beaten,
        "not_beaten": lost,
        "message": (
            f"Descriptors (Q² {d}) beat every baseline: "
            + ", ".join(f"{k} {v}" for k, v in beaten.items())
            if verdict == "descriptors_win" else
            f"Descriptors (Q² {d}) do NOT beat "
            + ", ".join(f"{k} (Q² {v})" for k, v in lost.items())
            + ". On this dataset the computed descriptors are not earning "
              "their keep — the same predictive power is available from much "
              "cheaper information."),
    }
