"""Bidirectional stepwise multivariate linear regression (MVLR).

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

**Two criteria, and the reason there are two.** `criterion="validation"` is the
original: score a subset by its R² on a held-out validation block, penalised by
the train-validation gap. That needs a validation block, and inside a
cross-validation fold there is none — the selector is handed that fold's training
rows and nothing else. With training R² as the fallback the criterion is
*monotone in terms added*, so the search would always take `max_terms`, and the
backward step and the gap penalty would both be inert: it would not be a
bidirectional search at all, just a forward one that never stops.

So `criterion="press"` scores a subset by **leave-one-out Q²**, computed in closed
form from the hat matrix rather than by refitting n times. That is not a departure
from the source protocol: `mlr_utils.calculate_q2` uses `LeaveOneOut()`, so
leave-one-out Q² *is* their criterion. PRESS is not monotone in terms added, which
is what lets the search stop and the collinearity constraint bite.

`n_candidates` is theirs too, and it is easy to mistake for something else: it is
the **beam width over candidate models** (`n_candidates * step` subsets survive
each step), not a limit on descriptors. Their descriptor list is never truncated.
"""
from __future__ import annotations

import itertools

import numpy as np

MAX_INTRA_MODEL_R2 = 0.5
DEFAULT_MAX_TERMS = 3
DEFAULT_GAP_PENALTY = 0.5
# The beam width from mlr_utils.bidirectional_stepwise_regression: how many
# candidate *models* survive each step, not how many descriptors are considered.
DEFAULT_BEAM_WIDTH = 30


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


def _solve_with_leverage(A: np.ndarray, y: np.ndarray, w: np.ndarray | None = None):
    """One QR for the three things a candidate model needs.

    Returns (beta, fitted, leverage) or None when the design is degenerate.
    `score_subset` evaluates this tens of thousands of times per fold, and doing
    it with an `lstsq` for the coefficients plus a `pinv` for the hat diagonal was
    three decompositions where one will do. QR also gives the leverage almost
    free: h_i is the squared norm of row i of Q.

    `w` gives per-row weights, for the collapsed-replicate case: rows are scaled
    by sqrt(w) before the QR, which is the standard reduction of weighted least
    squares to ordinary least squares. `fitted` and `leverage` come back on the
    **unweighted** scale, so callers need not know whether weights were used - the
    leverage is the weighted hat diagonal, which is what a weighted PRESS needs.
    """
    M = _design(A)
    n, k = M.shape
    if n <= k + 1:
        return None
    if w is None:
        Mw, yw, root = M, y, None
    else:
        root = np.sqrt(np.asarray(w, float))
        if np.any(root <= 0) or not np.all(np.isfinite(root)):
            return None
        Mw, yw = M * root[:, None], y * root
    try:
        Q, R = np.linalg.qr(Mw)
        Qty = Q.T @ yw
        beta = np.linalg.solve(R, Qty)
    except np.linalg.LinAlgError:
        return None
    h = np.einsum("ij,ij->i", Q, Q)
    fitted = M @ beta                      # unweighted scale, always
    return beta, fitted, h


def press_r2(A: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    """Leave-one-out Q², in closed form. NaN when the fit is degenerate.

    For a linear model the leave-one-out residual is available without refitting:
    e_i(-i) = e_i / (1 - h_i), where h_i is the i-th diagonal of the hat matrix.
    That makes this the same statistic `mlr_utils.calculate_q2` computes with
    `LeaveOneOut()`, at 1/n of the cost — which matters because this project
    refits the selection inside every fold of every workflow, so the criterion is
    evaluated some five orders of magnitude more often than in a notebook that
    searches once.

    Referenced to the mean of y, the convention for Q²_LOO throughout this
    literature. Returns NaN rather than a number when a point has leverage 1
    (h_i = 1 means the model passes exactly through it and its LOO residual is
    undefined), so a degenerate subset loses the ranking instead of winning it.

    **This leaves out one ROW, and leverage cannot do otherwise** - it is a
    property of a row of the design matrix and has no notion of a group. On a
    table with replicates it therefore fits on a molecule's twin while predicting
    it, so it is not a leave-one-molecule-out Q² at all. Note the direction is
    *not* predictable: measured over 40 synthetic problems with unequal replicate
    counts, the row-wise figure came out higher than the leave-one-molecule-out
    one in 18 of 40 - the leak helps the numerator while the extra within-molecule
    scatter enlarges the denominator. It is the wrong statistic, not a reliably
    optimistic one.

    The fix is to leave the *rows* alone and change what a row is. Replicate rows
    of one molecule carry **identical** descriptors (verified on real data: 0 of
    13 multi-row groups differed across all 512 columns), so collapsing them to
    one row per molecule with the mean outcome and weights `w_i = n_i` makes this
    exactly leave-one-**molecule**-out: the weighted least squares on the collapsed
    design reproduces the full-data OLS coefficients, so each omitted row omits a
    whole molecule and the refit is the full-data refit.
    `workflows.select_features` does that collapse when it is given the molecule
    identities; see `collapse_replicates`.

    One honest consequence: the Q² denominator is then `Σw(y − ȳ_w)²` over the
    **molecule means**, so it excludes within-molecule replicate scatter. That is
    the right target - the scatter is the measurement noise floor, not model error
    - but it makes the number not directly comparable with a row-wise Q² on the
    same table, and the record says so.
    """
    got = _solve_with_leverage(A, y, w)
    if got is None:
        return float("nan")
    _beta, fitted, h = got
    return _press_from(y, fitted, h, w)


def _press_from(y: np.ndarray, fitted: np.ndarray, h: np.ndarray,
                w: np.ndarray | None = None) -> float:
    denom = 1.0 - h
    if np.any(denom <= 1e-10):
        return float("nan")
    resid = (y - fitted) / denom
    if w is None:
        press = float((resid ** 2).sum())
        sst = float(((y - y.mean()) ** 2).sum())
    else:
        wv = np.asarray(w, float)
        press = float((wv * resid ** 2).sum())
        mean_w = float((wv * y).sum() / wv.sum())
        sst = float((wv * (y - mean_w) ** 2).sum())
    if sst <= 1e-12:
        return float("nan")
    return 1.0 - press / sst


def collapse_replicates(A: np.ndarray, y: np.ndarray, groups
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """One row per molecule, mean outcome, weight = how many rows it stood for.

    Returns (A_collapsed, y_collapsed, weights, record). The descriptor rows of a
    molecule are identical, so the collapsed design row is simply that molecule's
    row; only the outcome is averaged. With `w_i = n_i` the weighted fit on this
    design is the ordinary fit on the full table, which is what makes
    leave-one-collapsed-row-out equal leave-one-molecule-out.
    """
    g = np.asarray(groups)
    keys = list(dict.fromkeys(g.tolist()))
    rows, vals, wts = [], [], []
    spread = []
    for k in keys:
        idx = np.flatnonzero(g == k)
        rows.append(A[idx[0]])
        vals.append(float(np.mean(y[idx])))
        wts.append(float(len(idx)))
        if len(idx) > 1:
            spread.append(float(np.std(y[idx], ddof=1)))
    record = {
        "n_rows": int(len(y)),
        "n_molecules": len(keys),
        "n_collapsed": int(len(y)) - len(keys),
        "weights": "n rows per molecule",
        "equal_replicate_counts": len(set(wts)) == 1,
        "mean_within_molecule_sd": (round(float(np.mean(spread)), 4)
                                    if spread else None),
        "note": (
            "Replicates collapsed to one row per molecule with the mean outcome "
            "and weight = the number of rows it stands for. The descriptor rows of "
            "a molecule are identical, so the weighted fit here is the ordinary "
            "fit on the full table and the closed-form leave-one-out becomes "
            "leave-one-MOLECULE-out. The Q\u00b2 denominator is over the molecule "
            "means, so it excludes within-molecule scatter - that scatter is the "
            "measurement noise floor rather than model error, but it makes this "
            "number not directly comparable with a row-wise Q\u00b2."),
    }
    return np.array(rows, float), np.array(vals, float), np.array(wts, float), record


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
def score_subset(A_tr, y_tr, A_va, y_va, cols, gap_penalty=DEFAULT_GAP_PENALTY,
                 criterion: str = "validation",
                 weights: np.ndarray | None = None) -> dict:
    """Fit one candidate and score it. See the module docstring on `criterion`.

    `"validation"` reproduces the original: validation R² penalised by the
    train-validation gap, falling back to training R² when no validation block was
    given. `"press"` scores by leave-one-out Q² and ignores the gap penalty, which
    has nothing to act on. Either way `score` is the field the search ranks by, so
    the search itself does not need to know which was used.

    `weights` applies only to `"press"`, and only one caller sets it: the
    replicate collapse, where `w_i` is how many rows the collapsed row stands for.
    See `collapse_replicates`.
    """
    if criterion == "press":
        got = _solve_with_leverage(A_tr[:, cols], y_tr, weights)
        if got is None:
            return {"columns": list(cols), "beta": [], "criterion": criterion,
                    "r2_train": float("nan"), "q2_loo": None,
                    "r2_validation": None, "score": float("nan")}
        beta, fitted, h = got
        q2 = _press_from(y_tr, fitted, h, weights)
        return {"columns": list(cols), "beta": beta.tolist(),
                "criterion": criterion,
                "r2_train": round(r2(y_tr, fitted), 4),
                "mae_train": round(mae(y_tr, fitted), 4),
                "q2_loo": None if np.isnan(q2) else round(q2, 4),
                "r2_validation": None,
                # NaN, not -inf: `search` filters on isfinite, so a degenerate
                # subset drops out of the ranking rather than sitting at the
                # bottom of it pretending to be a model.
                "score": q2 if np.isnan(q2) else round(q2, 4)}

    beta = fit(A_tr[:, cols], y_tr)
    r2_tr = r2(y_tr, predict(beta, A_tr[:, cols]))
    out = {"columns": list(cols), "beta": beta.tolist(),
           "r2_train": round(r2_tr, 4),
           "mae_train": round(mae(y_tr, predict(beta, A_tr[:, cols])), 4),
           "criterion": criterion}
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
           exhaustive_up_to=2, max_candidates=200,
           criterion: str = "validation",
           n_candidates: int = DEFAULT_BEAM_WIDTH,
           backward: bool = True,
           weights: np.ndarray | None = None) -> dict:
    """Search small linear models, returning a ranked ensemble rather than one.

    Subsets up to `exhaustive_up_to` terms are enumerated completely; larger
    ones are grown by bidirectional stepwise search from the best survivors.
    The paper reports several comparable models rather than a single winner, and
    seeing which descriptors recur across them is more informative than any one
    equation.

    `n_candidates` is the beam width, after `mlr_utils.bidirectional_stepwise_regression`:
    the best `n_candidates * step` subsets survive each step and are the only ones
    grown further. It bounds the search over *models*, not over descriptors -
    those are bounded, if at all, before this function is called.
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
    by_cols: dict[tuple, dict] = {}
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
        s = score_subset(A_tr, y_tr, A_va, y_va, list(key), gap_penalty,
                         criterion, weights)
        results.append(s)
        by_cols[key] = s
        return s

    for size in range(min_terms, min(exhaustive_up_to, max_terms) + 1):
        for cols in itertools.combinations(usable, size):
            consider(cols)

    # stepwise growth beyond the exhaustive range
    def finite(cols) -> float:
        """A subset's score for ranking, with NaN sorting last rather than first.

        Reads `by_cols`, not `results`: scanning the list for each lookup made the
        frontier sort quadratic in the number of subsets evaluated, which on 120
        descriptors was most of the runtime.
        """
        v = by_cols.get(cols, {}).get("score")
        return -1e18 if v is None or not np.isfinite(v) else float(v)

    beam = max(1, int(n_candidates))
    frontier = [tuple(r["columns"]) for r in
                sorted([r for r in results
                        if len(r["columns"]) == exhaustive_up_to
                        and np.isfinite(r["score"])],
                       key=lambda r: -r["score"])[:beam * exhaustive_up_to]]
    for size in range(exhaustive_up_to + 1, max_terms + 1):
        grown = []
        for base in frontier:
            for j in usable:
                if j in base:
                    continue
                s = consider(base + (j,))
                if s:
                    grown.append(tuple(s["columns"]))
            # The backward step, and the reason this is "bidirectional": drop each
            # term of a grown model in turn. Under a monotone criterion these can
            # never win, which is why the criterion matters - see the module
            # docstring. Under PRESS a reduction regularly beats the model it came
            # from, and that is the local optimum being escaped.
            #
            # `backward=False` runs the forward-only search, kept switchable for
            # the same reason `rank_without_gap_penalty` is reported: the
            # alternative protocol should be measurable rather than argued about.
            # Note it can only *find* anything above `exhaustive_up_to`, since
            # every smaller subset has already been enumerated.
            if backward:
                for cand in list(grown):
                    for drop in cand:
                        consider(tuple(c for c in cand if c != drop))
        frontier = sorted(set(grown), key=lambda c: -finite(c))[:beam * size]

    scored = [r for r in results if np.isfinite(r["score"])]
    ranked = sorted(scored, key=lambda r: -r["score"])

    # The gap penalty is a judgement call with no stated weight in the source
    # protocol, and on a small validation set it can demote a model that is
    # actually right. So report where each model would rank without it, and let
    # the disagreement be visible instead of buried. Under PRESS there is no gap
    # penalty to remove, so the two rankings are the same by construction and the
    # field is reported as such rather than as a spurious agreement.
    gap_penalty_applied = (criterion != "press" and A_va is not None
                           and bool(len(y_va)))
    unpenalised = sorted(
        scored, key=lambda r: -(r.get("r2_validation")
                                if r.get("r2_validation") is not None
                                else r["r2_train"]))
    rank_plain = ({tuple(r["columns"]): i + 1 for i, r in enumerate(ranked)}
                  if not gap_penalty_applied else
                  {tuple(r["columns"]): i + 1 for i, r in enumerate(unpenalised)})

    for i, r in enumerate(ranked):
        r["features"] = [names[j] for j in r["columns"]]
        r["equation"] = _equation(r, names)
        r["rank"] = i + 1
        r["rank_without_gap_penalty"] = rank_plain[tuple(r["columns"])]

    return {
        "models": ranked[:top_n],
        "criterion": criterion,
        "beam_width": beam,
        "bidirectional": bool(backward),
        "n_candidates_evaluated": len(results),
        "n_discarded_as_degenerate": len(results) - len(scored),
        "n_blocked_by_collinearity": n_blocked,
        "collinearity_limit_r2": collinearity_limit,
        "gap_penalty": gap_penalty,
        "gap_penalty_applied": gap_penalty_applied,
        "weighted": weights is not None,
        "max_terms": max_terms,
        "n_features_offered": n_feat,
        "features_rejected_as_constant": rejected_constant,
        "descriptor_frequency": _frequency(ranked[:top_n], names),
        "protocol": ("bidirectional stepwise MVLR on standardised descriptors, "
                     "intra-model collinearity limited to R² ≤ "
                     f"{collinearity_limit}, beam width {beam} models per term, "
                     + ("ranked by leave-one-out Q² (PRESS), which is the "
                        "criterion mlr_utils.calculate_q2 computes with "
                        "LeaveOneOut()"
                        if criterion == "press" else
                        "ranked by validation R² penalised by the "
                        "train-validation gap")
                     + "; after the Sigman lab workflow "
                       "(SigmanGroup/python-modeling) as described in the BUNNY "
                       "SI §6.1.2 and §6.4"),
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
