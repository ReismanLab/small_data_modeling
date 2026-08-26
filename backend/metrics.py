"""Scoring, in numpy only, so the numbers are easy to audit."""
from __future__ import annotations

import numpy as np


def _rank(a: np.ndarray) -> np.ndarray:
    order = a.argsort()
    ranks = np.empty(len(a), float)
    ranks[order] = np.arange(len(a), dtype=float)
    # average ties
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    return (sums / counts)[inv]


def pearson(y: np.ndarray, p: np.ndarray) -> float:
    if y.std() < 1e-12 or p.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(y, p)[0, 1])


def spearman(y: np.ndarray, p: np.ndarray) -> float:
    return pearson(_rank(np.asarray(y, float)), _rank(np.asarray(p, float)))


def score(y_true, y_pred) -> dict:
    """R2 against the mean of y_true, plus the usual error measures."""
    y = np.asarray(y_true, float)
    p = np.asarray(y_pred, float)
    if len(y) == 0:
        return {}
    sse = float(((y - p) ** 2).sum())
    sst = float(((y - y.mean()) ** 2).sum())
    n = len(y)
    return {
        "n": int(n),
        "r2": round(1.0 - sse / sst, 4) if sst > 1e-12 else None,
        "rmse": round(float(np.sqrt(sse / n)), 4),
        "mae": round(float(np.abs(y - p).mean()), 4),
        "max_error": round(float(np.abs(y - p).max()), 4),
        "pearson_r": round(pearson(y, p), 4),
        "spearman_rho": round(spearman(y, p), 4),
    }


def q2_external(y_test, y_pred, y_train_mean: float) -> float | None:
    """Test-set R2 referenced to the TRAINING mean - the honest external metric."""
    y = np.asarray(y_test, float)
    if len(y) == 0:
        return None
    sse = float(((y - np.asarray(y_pred, float)) ** 2).sum())
    sst = float(((y - y_train_mean) ** 2).sum())
    return round(1.0 - sse / sst, 4) if sst > 1e-12 else None
