"""How correlated are the descriptors *inside* one finished model.

Two questions, and neither answers the other:

1. **Pairwise R²** - do two of these descriptors say the same thing? Judged
   against `sparse_mlr.MAX_INTRA_MODEL_R2` (0.5), the intra-model limit the
   bidirectional stepwise search already enforces while searching. Using the same
   number here rather than inventing one means a model this reports on is judged
   by the rule that built it.

2. **VIF** - is one descriptor predicted by the *others together*? No pairwise
   number can see this. A model can have every pair below 0.25 and a VIF of 7,
   which is precisely the case where the coefficients are not separately
   interpretable although nothing looks wrong. Since the published equation is the
   point of the linear models here, that distinction is the whole reason this
   module exists.

        VIF_j = 1 / (1 - R²_j),  R²_j from regressing descriptor j on the rest

Computed on the **training rows of the matrix the model was actually fitted on**,
which is not the same table as `artifacts/descriptor_matrix.csv`: that one is raw,
holds every row including the hold-out, and silently omits a descriptor swapped in
during refinement. Pearson r is invariant under the scaling, but pooling the
hold-out rows into the correlation is a different measurement, and quietly
dropping a column is worse than either.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .sparse_mlr import MAX_INTRA_MODEL_R2

# Above this a descriptor is largely explained by the others together. 5 is the
# usual rule of thumb in this literature; 10 is the looser one. Both are
# conventions rather than tests, so the number is reported beside the verdict.
VIF_WARN = 5.0
VIF_SEVERE = 10.0


def _vif(A: np.ndarray) -> list[float | None]:
    """VIF per column, by regressing each on the others with an intercept.

    `None` where the regression is degenerate - fewer rows than columns, or a
    constant column - rather than a number that looks like an answer.
    """
    n, k = A.shape
    out: list[float | None] = []
    for j in range(k):
        y = A[:, j]
        others = np.delete(A, j, axis=1)
        if k < 2 or n <= others.shape[1] + 1 or float(np.std(y)) < 1e-12:
            out.append(None)
            continue
        M = np.column_stack([np.ones(n), others])
        try:
            beta, *_ = np.linalg.lstsq(M, y, rcond=None)
        except np.linalg.LinAlgError:
            out.append(None)
            continue
        resid = y - M @ beta
        sse = float((resid ** 2).sum())
        sst = float(((y - y.mean()) ** 2).sum())
        if sst <= 1e-12:
            out.append(None)
            continue
        r2 = 1.0 - sse / sst
        # r2 can round to 1 for a perfectly explained column; report the ceiling
        # rather than dividing by zero.
        out.append(None if r2 >= 1.0 - 1e-12 else round(1.0 / (1.0 - r2), 3))
    return out


def assess(X: pd.DataFrame, limit: float = MAX_INTRA_MODEL_R2) -> dict:
    """Pairwise R² and VIF for the descriptors of one model.

    `X` must already be restricted to the model's own descriptors and to the rows
    it was fitted on.
    """
    cols = list(X.columns)
    A = X.to_numpy(float)
    n = A.shape[0]
    out: dict = {
        "n_descriptors": len(cols),
        "n_rows": int(n),
        "descriptors": cols,
        "pairwise_limit_r2": float(limit),
        "vif_warn": VIF_WARN,
        "vif_severe": VIF_SEVERE,
    }
    if len(cols) < 2:
        out.update({
            "note": ("A single descriptor cannot be collinear with anything. "
                     "Nothing to check."),
            "pairs": [], "vif": [], "matrix": [[1.0]] if cols else [],
            "worst_pair": None, "worst_pair_r2": None, "max_vif": None,
            "n_pairs_over_limit": 0, "n_vif_over_warn": 0,
            "verdict": "ok",
            "summary": ("One descriptor, so there is no collinearity to have. "
                        "The coefficient stands on its own."),
        })
        return out

    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(A, rowvar=False)
    C = np.nan_to_num(np.atleast_2d(C))

    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = float(C[i, j])
            pairs.append({"a": cols[i], "b": cols[j],
                          "r": round(r, 4), "r2": round(r * r, 4),
                          "over_limit": bool(r * r > limit)})
    pairs.sort(key=lambda p: -p["r2"])

    vifs = _vif(A)
    out["pairs"] = pairs
    out["matrix"] = [[round(float(v), 4) for v in row] for row in C]
    out["vif"] = [{"descriptor": c, "vif": v,
                   "over_warn": bool(v is not None and v > VIF_WARN),
                   "over_severe": bool(v is not None and v > VIF_SEVERE)}
                  for c, v in zip(cols, vifs)]
    out["worst_pair"] = pairs[0] if pairs else None
    out["worst_pair_r2"] = pairs[0]["r2"] if pairs else None
    finite = [v for v in vifs if v is not None]
    out["max_vif"] = max(finite) if finite else None
    out["n_pairs_over_limit"] = sum(1 for p in pairs if p["over_limit"])
    out["n_vif_over_warn"] = sum(1 for v in finite if v > VIF_WARN)

    # The verdict, and the case worth naming explicitly: pairs are fine and VIF
    # is not. That is one descriptor explained by the others *together*, which no
    # pairwise number can show, and it is exactly when the coefficients should not
    # be read as separate physical effects.
    bad_pairs = out["n_pairs_over_limit"] > 0
    bad_vif = out["max_vif"] is not None and out["max_vif"] > VIF_WARN
    if bad_pairs and bad_vif:
        out["verdict"] = "collinear"
        out["summary"] = (
            f"{out['n_pairs_over_limit']} descriptor pair(s) exceed R2 = {limit} "
            f"and the largest VIF is {out['max_vif']}. The coefficients are not "
            f"separately interpretable.")
    elif bad_pairs:
        out["verdict"] = "collinear"
        w = out["worst_pair"]
        out["summary"] = (
            f"{w['a'].split('::')[-1]} and {w['b'].split('::')[-1]} share "
            f"R2 = {w['r2']}, above the {limit} limit the stepwise search "
            f"enforces. They are measuring much the same thing, so their two "
            f"coefficients cannot be read separately.")
    elif bad_vif:
        out["verdict"] = "inflated"
        worst = max((v for v in out["vif"] if v["vif"] is not None),
                    key=lambda v: v["vif"])
        out["summary"] = (
            f"Every pair is below R2 = {limit}, but "
            f"{worst['descriptor'].split('::')[-1]} has VIF "
            f"{worst['vif']} - it is largely predicted by the other descriptors "
            f"*together*, which no pairwise number can show. The fit is fine; the "
            f"individual coefficients are not a physical claim.")
    else:
        out["verdict"] = "ok"
        out["summary"] = (
            f"No pair exceeds R2 = {limit} and the largest VIF is "
            f"{out['max_vif']}. The descriptors are carrying distinct "
            f"information, so the coefficients can be read individually.")
    return out


def for_model(run_id: str, candidate_id: str) -> dict:
    """Assess one kept model, on the matrix and rows it was fitted on."""
    from . import pipeline
    built = pipeline.rebuild_model_matrix(run_id, candidate_id)
    model, tr = built["model"], built["train_index"]
    feats = list(model["features"])
    missing = [c for c in feats if c not in built["Xp"].columns]
    if missing:
        # Loudly, rather than the silent `if c in X.columns` filter the heatmap
        # used, which made a swapped-in descriptor vanish from the picture.
        raise KeyError(
            f"Cannot rebuild {len(missing)} of this model's descriptors: "
            f"{', '.join(missing[:3])}. The correlation check would otherwise be "
            f"computed on a different model from the one that was scored.")
    out = assess(built["Xp"].iloc[tr][feats])
    out["run_id"] = run_id
    out["candidate_id"] = candidate_id
    out["fitted_on"] = ("the training rows of the matrix this model was fitted "
                        "on, after this workflow's preprocessing")
    return out
