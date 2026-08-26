"""Bidirectional stepwise multivariable linear regression.

This is the interpretable model this literature actually publishes: two or three
standardised descriptors with a stated coefficient each. ROBERT's linear path
filters descriptors by permutation importance rather than searching small
subsets, so it cannot produce these models, and they are what the BUNNY paper
reports.

The protocol follows the Sigman lab workflow (github.com/SigmanGroup/python-modeling,
described in the BUNNY SI §6.1.2): standard-scale the descriptors, search
subsets of 2-3 terms by bidirectional stepwise addition and removal, and refuse
any candidate model whose own terms are collinear beyond R² = 0.5. Implemented
here rather than imported, because that repository carries no licence and this
project is public.

Note the difference from a global correlation prune: the collinearity limit is a
constraint *within* a candidate model, not a filter over the whole matrix. Two
descriptors correlated at R² = 0.6 may both survive curation, but they may not
appear in the same model.

Selection uses out-of-sample performance penalised by the train-validation gap,
following SI §6.4 — a model that fits the training set far better than the
validation set is not preferred simply for fitting.
"""
from __future__ import annotations

import itertools

import numpy as np

MAX_INTRA_MODEL_R2 = 0.5
DEFAULT_MAX_TERMS = 3
DEFAULT_GAP_PENALTY = 0.5


# --------------------------------------------------------------------------- #
# fitting, in closed form
# --------------------------------------------------------------------------- #
def _design(A: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(A)), A])


def fit(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares with an intercept. Returns [intercept, *coefficients]."""
    beta, *_ = np.linalg.lstsq(_design(A), y, rcond=None)
    return beta


def predict(beta: np.ndarray, A: np.ndarray) -> np.ndarray:
    return _design(A) @ beta


def r2(y: np.ndarray, p: np.ndarray) -> float:
    sst = float(((y - y.mean()) ** 2).sum())
    if sst <= 1e-12:
        return float("nan")
    return 1.0 - float(((y - p) ** 2).sum()) / sst


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.abs(y - p).mean())


class Scaler:
    """Standard scaling fitted on training rows only."""

    def fit(self, A: np.ndarray) -> "Scaler":
        A = np.asarray(A, float)
        self.mean_ = A.mean(0)
        sd = A.std(0, ddof=0)
        self.scale_ = np.where(sd < 1e-12, 1.0, sd)
        return self

    def transform(self, A: np.ndarray) -> np.ndarray:
        return (np.asarray(A, float) - self.mean_) / self.scale_


# --------------------------------------------------------------------------- #
# the constraint
# --------------------------------------------------------------------------- #
def collinear(A: np.ndarray, cols: list[int], limit=MAX_INTRA_MODEL_R2) -> bool:
    """True if any pair among `cols` exceeds the intra-model R² limit."""
    if len(cols) < 2:
        return False
    sub = A[:, cols]
    if sub.shape[0] < 3:
        return True
    c = np.corrcoef(sub, rowvar=False)
    c = np.nan_to_num(np.atleast_2d(c))
    iu = np.triu_indices(len(cols), k=1)
    return bool(np.any(c[iu] ** 2 > limit))


# --------------------------------------------------------------------------- #
# search
# --------------------------------------------------------------------------- #
def score_subset(A_tr, y_tr, A_va, y_va, cols, gap_penalty=DEFAULT_GAP_PENALTY) -> dict:
    """Fit one candidate and score it, penalising the train-validation gap."""
    beta = fit(A_tr[:, cols], y_tr)
    r2_tr = r2(y_tr, predict(beta, A_tr[:, cols]))
    out = {"columns": list(cols), "beta": beta.tolist(),
           "r2_train": round(r2_tr, 4),
           "mae_train": round(mae(y_tr, predict(beta, A_tr[:, cols])), 4)}
    if A_va is not None and len(y_va):
        p_va = predict(beta, A_va[:, cols])
        r2_va = r2(y_va, p_va)
        gap = max(0.0, r2_tr - r2_va)
        out.update({"r2_validation": round(r2_va, 4),
                    "mae_validation": round(mae(y_va, p_va), 4),
                    "gap": round(gap, 4),
                    "score": round(r2_va - gap_penalty * gap, 4)})
    else:
        out.update({"r2_validation": None, "score": round(r2_tr, 4)})
    return out


def search(X_train, y_train, X_validation=None, y_validation=None,
           feature_names=None, max_terms=DEFAULT_MAX_TERMS,
           min_terms=1, collinearity_limit=MAX_INTRA_MODEL_R2,
           gap_penalty=DEFAULT_GAP_PENALTY, top_n=10,
           exhaustive_up_to=2, max_candidates=200) -> dict:
    """Search small linear models, returning a ranked ensemble rather than one.

    Subsets up to `exhaustive_up_to` terms are enumerated completely; larger
    ones are grown by bidirectional stepwise search from the best survivors.
    The paper reports several comparable models rather than a single winner, and
    seeing which descriptors recur across them is more informative than any one
    equation.
    """
    A_tr = np.asarray(X_train, float)
    y_tr = np.asarray(y_train, float)
    n_feat = A_tr.shape[1]
    names = list(feature_names) if feature_names is not None else \
        [f"x{i}" for i in range(n_feat)]

    A_va = np.asarray(X_validation, float) if X_validation is not None else None
    y_va = np.asarray(y_validation, float) if y_validation is not None else np.array([])

    # a term must at least be usable on its own
    usable = [j for j in range(n_feat) if np.isfinite(A_tr[:, j]).all()
              and A_tr[:, j].std() > 1e-12]
    rejected_constant = [names[j] for j in range(n_feat) if j not in usable]

    results: list[dict] = []
    n_blocked = 0
    seen: set[tuple] = set()

    def consider(cols) -> dict | None:
        nonlocal n_blocked
        key = tuple(sorted(cols))
        if key in seen:
            return None
        seen.add(key)
        if len(key) > 1 and collinear(A_tr, list(key), collinearity_limit):
            n_blocked += 1
            return None
        if len(key) >= len(y_tr):
            return None
        s = score_subset(A_tr, y_tr, A_va, y_va, list(key), gap_penalty)
        results.append(s)
        return s

    for size in range(min_terms, min(exhaustive_up_to, max_terms) + 1):
        for cols in itertools.combinations(usable, size):
            consider(cols)

    # stepwise growth beyond the exhaustive range
    frontier = [tuple(r["columns"]) for r in
                sorted([r for r in results if len(r["columns"]) == exhaustive_up_to],
                       key=lambda r: -r["score"])[:max(1, max_candidates // 20)]]
    for size in range(exhaustive_up_to + 1, max_terms + 1):
        grown = []
        for base in frontier:
            for j in usable:
                if j in base:
                    continue
                s = consider(base + (j,))
                if s:
                    grown.append(tuple(s["columns"]))
            # backward step: try dropping each term of the grown model
            for cand in list(grown):
                for drop in cand:
                    consider(tuple(c for c in cand if c != drop))
        frontier = [c for c in sorted(grown, key=lambda c: -next(
            r["score"] for r in results if tuple(r["columns"]) == c))][:10]

    scored = [r for r in results if np.isfinite(r["score"])]
    ranked = sorted(scored, key=lambda r: -r["score"])

    # The gap penalty is a judgement call with no stated weight in the source
    # protocol, and on a small validation set it can demote a model that is
    # actually right. So report where each model would rank without it, and let
    # the disagreement be visible instead of buried.
    unpenalised = sorted(
        scored, key=lambda r: -(r.get("r2_validation")
                                if r.get("r2_validation") is not None
                                else r["r2_train"]))
    rank_plain = {tuple(r["columns"]): i + 1 for i, r in enumerate(unpenalised)}

    for i, r in enumerate(ranked):
        r["features"] = [names[j] for j in r["columns"]]
        r["equation"] = _equation(r, names)
        r["rank"] = i + 1
        r["rank_without_gap_penalty"] = rank_plain[tuple(r["columns"])]

    return {
        "models": ranked[:top_n],
        "n_candidates_evaluated": len(results),
        "n_blocked_by_collinearity": n_blocked,
        "collinearity_limit_r2": collinearity_limit,
        "gap_penalty": gap_penalty,
        "max_terms": max_terms,
        "n_features_offered": n_feat,
        "features_rejected_as_constant": rejected_constant,
        "descriptor_frequency": _frequency(ranked[:top_n], names),
        "protocol": ("bidirectional stepwise MLR on standardised descriptors, "
                     "intra-model collinearity limited to R² ≤ "
                     f"{collinearity_limit}, ranked by validation R² penalised "
                     f"by the train-validation gap; after the Sigman lab "
                     f"workflow (SigmanGroup/python-modeling) as described in "
                     f"the BUNNY SI §6.1.2 and §6.4"),
    }


def _equation(model: dict, names: list[str], target: str = "ddG") -> str:
    beta = model["beta"]
    parts = [f"{beta[0]:.4f}"]
    for coef, j in zip(beta[1:], model["columns"]):
        parts.append(f"{'+' if coef >= 0 else '-'} {abs(coef):.4f}*{names[j]}")
    return f"{target} = " + " ".join(parts)


def _frequency(models: list[dict], names: list[str]) -> dict:
    """How often each descriptor appears across the retained ensemble.

    More informative than any single equation: a descriptor in most of the top
    models is a robust finding, one in a single model is a coincidence.
    """
    counts: dict[str, int] = {}
    for m in models:
        for j in m["columns"]:
            counts[names[j]] = counts.get(names[j], 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))
