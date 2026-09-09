"""The model zoo and how a single candidate model is evaluated.

Model families are chosen for datasets of tens to a few hundred ligands:
sparse and regularised linear models (interpretable, the workhorses of
descriptor-based catalysis modelling), a couple of ensembles, a Gaussian
process and a kernel machine.

Selection is always made on cross-validation inside the training set. The
hold-out test set is scored once and never used to choose anything.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics

MODELS: dict[str, dict] = {
    "ols": {
        # This *is* the multivariate linear model this literature publishes -
        # least squares on the descriptors the selection step chose, one stated
        # coefficient each. Named for what it is, because "OLS" left chemists
        # looking for an MVLR entry that was already here. The registry key stays
        # `ols` so saved models and cache entries keep resolving.
        "label": "Multivariate linear regression (MVLR)",
        "description": "Least squares on the descriptors the selection step chose - "
                       "the multivariate linear model with one interpretable "
                       "coefficient per descriptor. Only sensible after feature "
                       "selection: with more descriptors than ligands it fits "
                       "noise exactly.",
        # Least squares is equivariant under a linear rescaling of a descriptor:
        # scaling changes the coefficients but not the fit or the prediction. So
        # this is the one linear model here that does not *need* it - though the
        # coefficients are only comparable with each other once it is scaled.
        "default": True, "linear": True, "needs_scaling": False,
        "grid": [{}],
    },
    "ridge": {
        "label": "Ridge regression",
        "description": "Linear with an L2 penalty; stable when descriptors correlate.",
        # The L2 penalty is applied to the coefficients as they are, so a
        # descriptor measured in thousands is penalised a thousand times less than
        # the same information measured in units. Unscaled ridge is a different
        # model, not a worse-conditioned one.
        "default": True, "linear": True, "needs_scaling": True,
        "grid": [{"alpha": a} for a in (0.01, 0.1, 1.0, 10.0, 100.0)],
    },
    "lasso": {
        "label": "LASSO regression",
        "description": "Linear with an L1 penalty; drives coefficients to zero.",
        "default": True, "linear": True, "needs_scaling": True,
        "grid": [{"alpha": a} for a in (0.001, 0.01, 0.1, 1.0)],
    },
    "elasticnet": {
        "label": "Elastic net",
        "description": "Blend of L1 and L2 penalties.",
        "default": False, "linear": True, "needs_scaling": True,
        "grid": [{"alpha": a, "l1_ratio": r}
                 for a in (0.01, 0.1, 1.0) for r in (0.2, 0.5, 0.8)],
    },
    "pls": {
        "label": "Partial least squares",
        "description": "Latent-variable regression; classic for many correlated descriptors.",
        # Components are directions of maximum covariance, so the descriptor with
        # the largest raw variance dominates the first one whatever it means.
        "default": False, "linear": True, "needs_scaling": True,
        "grid": [{"n_components": k} for k in (1, 2, 3, 4)],
    },
    "random_forest": {
        "label": "Random forest",
        "description": "Bagged trees. Robust, captures non-linearity, no scaling needed.",
        # Trees split on order, not distance, so a monotone rescaling changes
        # nothing at all.
        "default": True, "linear": False, "needs_scaling": False,
        "grid": [{"n_estimators": 400, "max_depth": d, "min_samples_leaf": l}
                 for d in (None, 4, 8) for l in (1, 2)],
    },
    "gradient_boosting": {
        "label": "Gradient boosting",
        "description": "Boosted trees. Often the strongest tree model on small tables.",
        "default": False, "linear": False, "needs_scaling": False,
        "grid": [{"n_estimators": n, "learning_rate": lr, "max_depth": d}
                 for n in (200, 500) for lr in (0.03, 0.1) for d in (2, 3)],
    },
    "gaussian_process": {
        "label": "Gaussian process",
        "description": "Smooth non-linear fit that also reports its own uncertainty.",
        # One length scale over every descriptor: an unscaled table makes the
        # kernel a function of whichever descriptor happens to be largest.
        "default": True, "linear": False, "needs_scaling": True,
        "grid": [{"length_scale": ls, "alpha": a}
                 for ls in (1.0, 5.0) for a in (1e-3, 1e-1)],
    },
    "svr": {
        "label": "Support vector regression",
        "description": "Kernel regression, tolerant of a few outliers.",
        "default": False, "linear": False, "needs_scaling": True,
        "grid": [{"C": c, "gamma": g, "epsilon": 0.1}
                 for c in (1.0, 10.0, 100.0) for g in ("scale", 0.1)],
    },
    "knn": {
        "label": "k-nearest neighbours",
        "description": "Predict from the most similar rows. A useful sanity baseline.",
        # "Nearest" is a Euclidean distance over the descriptor columns, so
        # without scaling the largest-valued descriptor decides the neighbours.
        "default": False, "linear": False, "needs_scaling": True,
        "grid": [{"n_neighbors": k, "weights": w}
                 for k in (2, 3, 5) for w in ("uniform", "distance")],
    },
}


# Which estimators are changed by a linear rescaling of a descriptor column. Every
# preprocessing recipe here z-scores except "No preprocessing", so this matters in
# exactly one combination - and in that one it is not a matter of conditioning: a
# penalty, a distance or a kernel computed on unscaled descriptors is a different
# model, whose coefficients answer a question nobody asked.
def needs_scaling(model_key: str) -> bool:
    return bool(MODELS[model_key].get("needs_scaling", False))


def unscaled_models(model_keys) -> list[str]:
    """The chosen models that a recipe without a scaling step would misuse."""
    return [k for k in model_keys if k in MODELS and needs_scaling(k)]


def build(model_key: str, hp: dict, seed: int = 0):
    """Create an unfitted estimator."""
    p = dict(hp)
    if model_key == "ols":
        from sklearn.linear_model import LinearRegression
        return LinearRegression()
    if model_key == "ridge":
        from sklearn.linear_model import Ridge
        return Ridge(**p)
    if model_key == "lasso":
        from sklearn.linear_model import Lasso
        return Lasso(max_iter=50000, random_state=seed, **p)
    if model_key == "elasticnet":
        from sklearn.linear_model import ElasticNet
        return ElasticNet(max_iter=50000, random_state=seed, **p)
    if model_key == "pls":
        from sklearn.cross_decomposition import PLSRegression
        return PLSRegression(**p)
    if model_key == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(random_state=seed, n_jobs=-1, **p)
    if model_key == "gradient_boosting":
        from sklearn.ensemble import GradientBoostingRegressor
        return GradientBoostingRegressor(random_state=seed, **p)
    if model_key == "gaussian_process":
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
        ls = p.pop("length_scale", 1.0)
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(ls, (1e-2, 1e3)) \
            + WhiteKernel(1e-3, (1e-8, 1e1))
        return GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                        random_state=seed, **p)
    if model_key == "svr":
        from sklearn.svm import SVR
        return SVR(**p)
    if model_key == "knn":
        from sklearn.neighbors import KNeighborsRegressor
        return KNeighborsRegressor(**p)
    raise ValueError(f"Unknown model '{model_key}'")


def _fit_predict(est, Xtr, ytr, Xte):
    est.fit(Xtr, ytr)
    p = np.asarray(est.predict(Xte), float).ravel()
    return est, p


# Below this many ligands, k-fold's arbitrary fold assignment is worth more than
# the whole signal, so leave-one-ligand-out is used instead: it is unique, exactly
# reproducible, uses the most training data, and on 13 ligands is *cheaper* than
# repeating 5-fold five times.
# Below this many molecules the train/validation split is leave-one-molecule-out.
#
# Set to 15 on request. Note what the measurement on this repo's own data says,
# because the number is a judgement and not a result: leave-one-out is *both*
# stabler and cheaper than 5-fold x 5 repeats over the whole 13-25 band - it is
# unique, so it scores +0.5411 for every seed exactly, where 5-fold over 60 fold
# assignments ran 0.487 +/- 0.172; and on 13 molecules it costs 13 fits against
# 25. So in the 15-25 band this choice buys a less reproducible number for more
# compute. It is kept because k-fold is what a reader expects to see, and because
# the protocol is reported with its reason either way - but do not raise it back
# to 25 believing you have found a bug.
LOO_MAX_LIGANDS = 15


# What the interface sends to ask for leave-one-ligand-out explicitly. It used to
# send `0`, which fell into the same bucket as `None`/`""`/`"auto"` and was read as
# *decide for me*. Below 26 ligands that is invisible, because the automatic choice
# happens to be leave-one-out anyway - but at 26 and above an explicit request for
# leave-one-out silently returned 5-fold, the opposite of what was asked.
LOO_REQUEST = "loo"
AUTO_REQUESTS = (None, "", "auto")


def choose_cv(n_ligands: int, requested: int | str | None = None
              ) -> tuple[int, int, str]:
    """(n_folds, n_repeats, reason) for the train/validation split.

    Deliberately a *choice made once from the dataset size*, not something tuned.
    Tuning the validation protocol to maximise the score is precisely how an
    optimistic estimate is manufactured - the protocol is part of the measuring
    instrument, not part of the model.

    `requested` is a fold count, `LOO_REQUEST` for leave-one-ligand-out, or one of
    `AUTO_REQUESTS` to decide from the dataset size.
    """
    # Old specs (and old cache entries) sent 0 from the "leave one ligand out"
    # option, which this function then read as "decide for me". Honour the
    # intention rather than silently reinterpreting it.
    if requested == 0:
        requested = LOO_REQUEST
    if requested == LOO_REQUEST:
        return n_ligands, 1, (
            f"leave-one-ligand-out ({n_ligands} folds), as you asked - it is "
            f"unique, so there is no fold assignment to average over")
    if requested not in AUTO_REQUESTS:
        asked = int(requested)
        k = int(max(2, min(asked, max(2, n_ligands))))
        if k >= n_ligands:
            return n_ligands, 1, (
                f"leave-one-out ({n_ligands} folds): you asked for {asked}-"
                f"fold, and with {n_ligands} molecules or reactions that is one per fold"
                if asked != n_ligands else
                f"leave-one-out ({n_ligands} folds), as you asked - it is "
                f"unique, so there is no fold assignment to average over")
        # A clamp that is applied and not recorded is the same trap as a
        # parameter recorded and not applied.
        clamped = ("" if k == asked else
                   f" (you asked for {asked}, which is more folds than there are "
                   f"molecules or reactions to fill them)")
        return k, 5, (f"{k}-fold as you asked{clamped}, averaged over 5 fold "
                      f"assignments; the assignment is arbitrary and the spread "
                      f"is reported")
    if n_ligands <= LOO_MAX_LIGANDS:
        return n_ligands, 1, (
            f"leave-one-out ({n_ligands} folds), chosen automatically "
            f"because {n_ligands} is at or below the {LOO_MAX_LIGANDS} "
            f"where k-fold becomes usable: the choice of fold assignment moved "
            f"CV R2 by more than a unit on a dataset this size, and "
            f"leave-one-out has no such choice to make")
    return 5, 5, (
        f"5-fold over {n_ligands} molecules or reactions, averaged across 5 fold assignments "
        f"because any one assignment is arbitrary; the spread is reported beside "
        f"the mean")


def cv_folds(n: int, n_folds: int, seed: int, groups=None, y=None,
             balance: bool = True):
    """Fold indices for the train/validation split. Grouped by ligand, balanced
    on the outcome, and dependent on the seed - all three were wrong.

    Three properties, each of which cost a real measurement to establish.

    **Grouped by ligand.** A row-wise KFold puts two rows of the same ligand -
    identical descriptors, different measurement - in train and validation of the
    same fold, so the model is partly being asked to recall a value it has already
    seen. Invariant 1 applies to the inner loop as much as to the hold-out.

    **Dependent on the seed.** `GroupKFold(n_splits=k)` takes no `shuffle` or
    `random_state`, so the fold assignment was completely deterministic: it fell
    out of the *row order of the spreadsheet* and the seed had no effect on it
    whatsoever. Re-running with a new seed changed the hold-out and left the
    validation folds identical, so the variability was not merely unaddressed - it
    was invisible.

    **Balanced on the outcome.** Every fold gets one ligand from each part of the
    outcome range: order the ligands by outcome, cut into blocks of k, shuffle
    inside each block and deal. So no fold's model is fitted on a truncated range,
    and each fold's predictions mean the same thing.

    **What balancing does not do, measured rather than assumed:** it does not
    reduce the spread. Over 60 fold assignments on a real 13-ligand run with
    selection refitted per fold, unbalanced assignments gave CV R2 of 0.487 +/-
    **0.172** and balanced ones 0.468 +/- **0.219** - marginally *worse*, and the
    difference is about 3 standard errors, so not noise. Forcing an extreme ligand
    into every fold puts a hard case in every fold. The honest summary is that
    balancing buys interpretability per fold, not stability of the total, and
    `balance=False` is a defensible choice.

    **The spread is the real problem, and k-fold cannot fix it.** 1.2 of R2 across
    arbitrary fold assignments is not a number to publish. Averaging over repeats
    helps sub-sqrt(n) because the repeats share the data: the mean of 5 repeats
    still varied by 0.155 sd over 40 independent tries. **Leave one ligand out has
    no arbitrary choice at all** - it gave +0.5411 for every seed, exactly - and on
    13 ligands it costs 13 fits against 25 for five repeats of 5-fold, so it is
    both stabler and cheaper. `choose_cv` therefore picks it automatically below
    `LOO_MAX_LIGANDS`.
    """
    from sklearn.model_selection import GroupKFold, KFold

    n_folds = int(max(2, min(n_folds, n)))
    if groups is None:
        return list(KFold(n_splits=n_folds, shuffle=True,
                          random_state=seed).split(np.arange(n))), n_folds, False

    g = np.asarray(groups)
    uniq = list(dict.fromkeys(g.tolist()))
    if len(uniq) < 2:
        return list(KFold(n_splits=n_folds, shuffle=True,
                          random_state=seed).split(np.arange(n))), n_folds, False
    k = int(min(n_folds, len(uniq)))

    if balance and y is not None:
        # order the ligands by their mean outcome, break ties and equal-outcome
        # runs with the seed, then deal round-robin into k folds
        yv = np.asarray(y, float)
        rng = np.random.default_rng(seed)
        means = np.array([float(np.nanmean(yv[g == u])) for u in uniq])
        order = np.argsort(means, kind="stable")
        # Blocks of k consecutive ligands in outcome order; shuffle inside each
        # block and give the f-th of every block to fold f. Every fold then holds
        # one ligand from each part of the range - and because the shuffle is
        # inside the block, two seeds give genuinely different *pairings*, not the
        # same partition rotated. (Rotating the deal, which is the obvious thing
        # to write, leaves the partition identical and makes repeats pointless.)
        assign: dict = {}
        for start in range(0, len(order), k):
            block = list(order[start:start + k])
            rng.shuffle(block)
            for f, idx in enumerate(block):
                assign[uniq[idx]] = f % k
        fold_of = np.array([assign[v] for v in g.tolist()])
        folds = [(np.flatnonzero(fold_of != f), np.flatnonzero(fold_of == f))
                 for f in range(k)]
        return [f for f in folds if len(f[1]) and len(f[0]) >= 2], k, True

    shuffled = GroupKFold(n_splits=k, shuffle=True, random_state=seed) \
        if "shuffle" in GroupKFold.__init__.__code__.co_varnames \
        else GroupKFold(n_splits=k)
    return list(shuffled.split(np.arange(n), groups=g)), k, True


def pooled_r2(y: np.ndarray, oof: np.ndarray) -> tuple[float | None, int]:
    """Out-of-fold R2 over the rows that actually got a prediction, and how many.

    Both sums must span the *same* rows. `sst` used to be computed once over every
    row while `sse` covered only the predicted ones, so a row that never landed in
    a validation fold - `cv_folds` drops a fold whose training side has fewer than
    two rows - inflated R2, in one direction only. Reaching that state needs a
    degenerate fold and is rare, which is exactly why it wanted a named function
    and a test rather than a comment.
    """
    y = np.asarray(y, float)
    oof = np.asarray(oof, float)
    ok = ~np.isnan(oof)
    if ok.sum() <= 2:
        return None, int(ok.sum())
    yk = y[ok]
    sst = float(((yk - yk.mean()) ** 2).sum())
    if sst <= 1e-12:
        return None, int(ok.sum())
    sse = float(((yk - oof[ok]) ** 2).sum())
    return 1.0 - sse / sst, int(ok.sum())


def cv_scores(model_key: str, hp: dict, X: np.ndarray, y: np.ndarray,
              n_folds: int = 5, seed: int = 0, groups=None, prepare=None,
              n_repeats: int = 1) -> dict:
    """Repeat the whole cross-validation over several fold assignments.

    This is the answer to "should the train/validation split be tuned?" - **no**.
    Choosing the fold assignment that maximises the score is how an optimistic
    estimate is manufactured, and on 13 ligands the choice is worth over a unit of
    R2. Averaging over assignments costs nothing in bias and removes the arbitrary
    choice; the spread across repeats is reported, because a headline of 0.55
    plus-or-minus 0.17 is a different claim from 0.55.

    Returns the mean out-of-fold R2, its spread, and the pooled predictions of the
    first repeat (for the parity plot, which needs one prediction per ligand).
    """
    per_repeat: list[float] = []
    per_repeat_rmse: list[float] = []
    per_repeat_mae: list[float] = []
    first = None
    n_scored_min = len(y)
    for r in range(max(1, int(n_repeats))):
        oof = cv_predictions(model_key, hp, X, y, n_folds, seed + 1000 * r,
                             groups, prepare)
        if first is None:
            first = oof
        # Both sums over the *same* rows - see `pooled_r2`.
        r2, n_ok = pooled_r2(y, oof)
        if r2 is None:
            continue
        ok = ~np.isnan(oof)
        per_repeat.append(r2)
        # All three over the *same* rows and the same repeats, so the metric the
        # run ranks by and the R2 it reports describe one set of fits. RMSE used
        # to come from the first assignment only, which put a single-assignment
        # error beside a many-assignment R2.
        per_repeat_rmse.append(
            float(np.sqrt(((y[ok] - oof[ok]) ** 2).sum() / n_ok)))
        per_repeat_mae.append(float(np.abs(y[ok] - oof[ok]).sum() / n_ok))
        n_scored_min = min(n_scored_min, n_ok)
    if not per_repeat:
        return {"r2": None, "rmse": None, "mae": None, "predictions": first,
                "n_repeats": 0, "n_scored": 0, "n_rows": len(y)}
    arr = np.array(per_repeat)
    out = {
        "r2": round(float(arr.mean()), 4),
        "r2_std": round(float(arr.std(ddof=1)), 4) if len(arr) > 1 else 0.0,
        "r2_min": round(float(arr.min()), 4),
        "r2_max": round(float(arr.max()), 4),
        "r2_per_repeat": [round(float(v), 4) for v in arr],
        # The RMSE over the same repeats as the R2 beside it. It used to come
        # from the first assignment only, so a single-assignment error sat next
        # to a many-assignment R2 in the results table.
        "rmse": round(float(np.mean(per_repeat_rmse)), 4),
        "rmse_std": (round(float(np.std(per_repeat_rmse, ddof=1)), 4)
                     if len(per_repeat_rmse) > 1 else 0.0),
        "mae": round(float(np.mean(per_repeat_mae)), 4),
        "mae_std": (round(float(np.std(per_repeat_mae, ddof=1)), 4)
                    if len(per_repeat_mae) > 1 else 0.0),
        "n_repeats": len(arr),
        "n_rows": int(len(y)),
        "n_scored": int(n_scored_min),
        "predictions": first,
    }
    if n_scored_min < len(y):
        out["scoring_note"] = (
            f"{len(y) - n_scored_min} of {len(y)} training rows never landed in "
            f"a validation fold, so they are outside this score. Both sums are "
            f"taken over the {n_scored_min} rows that were predicted.")
    return out


def cv_predictions(model_key: str, hp: dict, X: np.ndarray, y: np.ndarray,
                   n_folds: int = 5, seed: int = 0, groups=None,
                   prepare=None, y_for_folds=None) -> np.ndarray:
    """Out-of-fold predictions for the whole training set.

    `prepare(train_pos, test_pos) -> (A_train, A_test)` refits preprocessing and
    feature selection on that fold's training rows only. Pass it, or the score is
    optimistic by however much the supervised steps that built `X` saw of the rows
    they are then tested on - on a real 13-row, 178-descriptor run that was worth
    +0.10 R2, and it lifted the score of a *shuffled* outcome to a median of 0.66.
    A fresh estimator is built inside the loop, so nothing is ever reused.
    """
    folds, _, _ = cv_folds(len(y), n_folds, seed, groups,
                           y if y_for_folds is None else y_for_folds)
    oof = np.full(len(y), np.nan)
    for tr, te in folds:
        if prepare is None:
            A, B = X[tr], X[te]
        else:
            A, B = prepare(tr, te)
        _, p = _fit_predict(build(model_key, hp, seed), A, y[tr], B)
        oof[te] = p
    return oof


def coefficients(est, columns: list[str]) -> dict | None:
    w = getattr(est, "coef_", None)
    if w is None:
        return None
    w = np.asarray(w, float).ravel()
    if len(w) != len(columns):
        return None
    out = {"intercept": float(np.ravel(getattr(est, "intercept_", [0.0]))[0])}
    out["terms"] = {c: round(float(v), 6) for c, v in
                    sorted(zip(columns, w), key=lambda kv: -abs(kv[1]))}
    return out


def importances(est, columns: list[str]) -> dict | None:
    v = getattr(est, "feature_importances_", None)
    if v is None:
        return None
    return {c: round(float(x), 6) for c, x in
            sorted(zip(columns, np.asarray(v, float)), key=lambda kv: -kv[1])}


def evaluate(model_key: str, hp: dict, Xtr: pd.DataFrame, ytr: np.ndarray,
             Xte: pd.DataFrame | None, yte: np.ndarray | None,
             n_folds: int = 5, seed: int = 0, groups=None, prepare=None,
             n_repeats: int = 1) -> dict:
    """Cross-validate on train, fit on train, score the hold-out once.

    `groups` and `prepare` make the cross-validation honest: folds respect ligand
    identity, and preprocessing plus feature selection are refitted inside each
    fold. The headline `cv_r2` is that number. The old figure - selection fitted
    once on the whole training set, outside the loop - is kept alongside as
    `cv_r2_selection_outside` so a past run stays interpretable and the size of
    the difference is visible rather than argued about.
    """
    cols = list(Xtr.columns)
    A, Ate = Xtr.to_numpy(float), (Xte.to_numpy(float) if Xte is not None and len(Xte) else None)

    rep = cv_scores(model_key, hp, A, ytr, n_folds, seed, groups, prepare,
                    n_repeats)
    oof = rep["predictions"]
    # `metrics.score` does not mask NaN, so it is given only the rows that were
    # actually predicted - otherwise one unscored row makes every error measure
    # NaN. The R2 and the RMSE below then both come from `cv_scores`, over the
    # same repeats, rather than one being a first-assignment figure.
    seen = ~np.isnan(oof)
    cv = metrics.score(ytr[seen], oof[seen]) if seen.any() else {}
    # The headline is the mean over fold assignments, not one arbitrary one. On a
    # real 13-ligand run the choice of assignment was worth 1.2 of R2.
    if rep.get("r2") is not None:
        cv["r2"] = rep["r2"]
    if rep.get("rmse") is not None:
        cv["rmse"] = rep["rmse"]
    if rep.get("mae") is not None:
        cv["mae"] = rep["mae"]
    cv["n_scored"] = rep.get("n_scored")
    cv["n_rows"] = rep.get("n_rows")
    if rep.get("scoring_note"):
        cv["scoring_note"] = rep["scoring_note"]
    leaky = None
    if prepare is not None:
        # same folds, but on the matrix whose descriptors were chosen using every
        # training row - the difference is the cost of that shortcut
        leaky = cv_scores(model_key, hp, A, ytr, n_folds, seed, groups, None,
                          n_repeats).get("r2")
    _, n_used, grouped = cv_folds(len(ytr), n_folds, seed, groups, ytr)

    est = build(model_key, hp, seed)
    est.fit(A, ytr)
    train_pred = np.asarray(est.predict(A), float).ravel()

    result = {
        "model": model_key,
        "model_label": MODELS[model_key]["label"],
        "hyperparameters": hp,
        "features": cols,
        "n_features": len(cols),
        "n_train": int(len(ytr)),
        "cv": {"folds": n_used, "grouped_by_ligand": grouped,
               "selection_inside_folds": prepare is not None,
               "balanced_on_outcome": True,
               "n_repeats": rep.get("n_repeats"),
               "r2_std": rep.get("r2_std"),
               "r2_min": rep.get("r2_min"), "r2_max": rep.get("r2_max"),
               "r2_per_repeat": rep.get("r2_per_repeat"),
               "rmse_std": rep.get("rmse_std"),
               "mae_std": rep.get("mae_std"), **cv},
        "cv_r2": cv.get("r2"),
        # RMSE and MAE under their own names, averaged over the same fold
        # assignments as the R2. The run ranks by one of these three and reports
        # all of them, so the criterion and the reported figures cannot describe
        # different fits.
        "cv_rmse": cv.get("rmse"),
        "cv_mae": cv.get("mae"),
        "cv_rmse_std": rep.get("rmse_std"),
        "cv_mae_std": rep.get("mae_std"),
        "cv_r2_std": rep.get("r2_std"),
        "cv_r2_spread": (None if rep.get("r2_max") is None
                         else round(rep["r2_max"] - rep["r2_min"], 4)),
        "cv_r2_selection_outside": leaky,
        "train": metrics.score(ytr, train_pred),
        "coefficients": coefficients(est, cols),
        "importances": importances(est, cols),
        "predictions": {
            "train": {"y": np.asarray(ytr, float).round(4).tolist(),
                      "fitted": train_pred.round(4).tolist(),
                      "cv": np.round(oof, 4).tolist()},
        },
    }

    if Ate is not None and yte is not None and len(yte):
        test_pred = np.asarray(est.predict(Ate), float).ravel()
        result["test"] = metrics.score(yte, test_pred)
        result["test"]["q2_external"] = metrics.q2_external(yte, test_pred, float(np.mean(ytr)))
        result["test_r2"] = result["test"]["r2"]
        result["predictions"]["test"] = {
            "y": np.asarray(yte, float).round(4).tolist(),
            "predicted": test_pred.round(4).tolist(),
        }
    else:
        result["test"], result["test_r2"] = None, None

    # Molecules per descriptor, not ROWS per descriptor. Replicate rows of one
    # molecule carry identical descriptor vectors, so they add no degrees of
    # freedom against overfitting - counting them inflated this figure by exactly
    # the replication factor. On a real 30-row / 17-molecule table with 4
    # descriptors that was 7.5 (a pass against the 5.0 guard) where the honest
    # figure is 4.25 (a fail). `validity.assess` reads this, so the units error
    # was changing a verdict rather than a caption.
    n_molecules = (len(set(np.asarray(groups).tolist())) if groups is not None
                   else len(ytr))
    result["n_molecules_train"] = int(n_molecules)
    result["samples_per_feature"] = round(n_molecules / max(1, len(cols)), 2)
    result["rows_per_feature"] = round(len(ytr) / max(1, len(cols)), 2)
    result["samples_per_feature_unit"] = "molecules per descriptor"
    return result


def grid_for(model_key: str, n_train: int, n_features: int | None = None,
             n_folds: int = 5) -> list[dict]:
    """Hyperparameter grid, trimmed where a setting cannot work on this dataset.

    The binding constraint is the size of a *fold*, not of the training set:
    cross-validation fits on n_train minus one fold, and both PLS components
    and k-nearest-neighbours fail hard if asked for more than that.
    """
    grid = MODELS[model_key]["grid"]
    per_fold = max(2, n_train - -(-n_train // max(2, min(n_folds, n_train))))
    if model_key == "knn":
        grid = [g for g in grid if g["n_neighbors"] <= per_fold]
    if model_key == "pls":
        cap = min(per_fold - 1, n_features if n_features else per_fold - 1)
        grid = [g for g in grid if g["n_components"] <= max(1, cap)]
    return grid or [{}]


def catalog() -> list[dict]:
    return [{"key": k, "label": v["label"], "description": v["description"],
             "default": v["default"], "linear": v["linear"],
             "needs_scaling": bool(v.get("needs_scaling", False)),
             "n_settings": len(v["grid"])} for k, v in MODELS.items()]


def default_models() -> list[str]:
    return [k for k, v in MODELS.items() if v["default"]]
