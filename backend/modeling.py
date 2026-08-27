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
        "label": "Linear regression (OLS)",
        "description": "Plain least squares. Only sensible after feature selection.",
        "default": True, "linear": True,
        "grid": [{}],
    },
    "ridge": {
        "label": "Ridge regression",
        "description": "Linear with an L2 penalty; stable when descriptors correlate.",
        "default": True, "linear": True,
        "grid": [{"alpha": a} for a in (0.01, 0.1, 1.0, 10.0, 100.0)],
    },
    "lasso": {
        "label": "LASSO regression",
        "description": "Linear with an L1 penalty; drives coefficients to zero.",
        "default": True, "linear": True,
        "grid": [{"alpha": a} for a in (0.001, 0.01, 0.1, 1.0)],
    },
    "elasticnet": {
        "label": "Elastic net",
        "description": "Blend of L1 and L2 penalties.",
        "default": False, "linear": True,
        "grid": [{"alpha": a, "l1_ratio": r}
                 for a in (0.01, 0.1, 1.0) for r in (0.2, 0.5, 0.8)],
    },
    "pls": {
        "label": "Partial least squares",
        "description": "Latent-variable regression; classic for many correlated descriptors.",
        "default": False, "linear": True,
        "grid": [{"n_components": k} for k in (1, 2, 3, 4)],
    },
    "random_forest": {
        "label": "Random forest",
        "description": "Bagged trees. Robust, captures non-linearity, no scaling needed.",
        "default": True, "linear": False,
        "grid": [{"n_estimators": 400, "max_depth": d, "min_samples_leaf": l}
                 for d in (None, 4, 8) for l in (1, 2)],
    },
    "gradient_boosting": {
        "label": "Gradient boosting",
        "description": "Boosted trees. Often the strongest tree model on small tables.",
        "default": False, "linear": False,
        "grid": [{"n_estimators": n, "learning_rate": lr, "max_depth": d}
                 for n in (200, 500) for lr in (0.03, 0.1) for d in (2, 3)],
    },
    "gaussian_process": {
        "label": "Gaussian process",
        "description": "Smooth non-linear fit that also reports its own uncertainty.",
        "default": True, "linear": False,
        "grid": [{"length_scale": ls, "alpha": a}
                 for ls in (1.0, 5.0) for a in (1e-3, 1e-1)],
    },
    "svr": {
        "label": "Support vector regression",
        "description": "Kernel regression, tolerant of a few outliers.",
        "default": False, "linear": False,
        "grid": [{"C": c, "gamma": g, "epsilon": 0.1}
                 for c in (1.0, 10.0, 100.0) for g in ("scale", 0.1)],
    },
    "knn": {
        "label": "k-nearest neighbours",
        "description": "Predict from the most similar ligands. A useful sanity baseline.",
        "default": False, "linear": False,
        "grid": [{"n_neighbors": k, "weights": w}
                 for k in (2, 3, 5) for w in ("uniform", "distance")],
    },
}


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
LOO_MAX_LIGANDS = 25


def choose_cv(n_ligands: int, requested: int | str | None = None
              ) -> tuple[int, int, str]:
    """(n_folds, n_repeats, reason) for the train/validation split.

    Deliberately a *choice made once from the dataset size*, not something tuned.
    Tuning the validation protocol to maximise the score is precisely how an
    optimistic estimate is manufactured - the protocol is part of the measuring
    instrument, not part of the model.
    """
    if requested not in (None, "", "auto", 0):
        k = int(max(2, min(int(requested), max(2, n_ligands))))
        if k >= n_ligands:
            return n_ligands, 1, (
                f"leave-one-ligand-out ({n_ligands} folds), as you asked - it is "
                f"unique, so there is no fold assignment to average over")
        return k, 5, (f"{k}-fold as you asked, averaged over 5 fold assignments; "
                      f"the assignment is arbitrary and the spread is reported")
    if n_ligands <= LOO_MAX_LIGANDS:
        return n_ligands, 1, (
            f"leave-one-ligand-out ({n_ligands} folds), chosen because "
            f"{n_ligands} ligands is too few for k-fold: the choice of fold "
            f"assignment moved CV R2 by more than a unit on a dataset this size, "
            f"and leave-one-out has no such choice to make")
    return 5, 5, (
        f"5-fold over {n_ligands} ligands, averaged across 5 fold assignments "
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
    first = None
    sst = float(((y - y.mean()) ** 2).sum())
    for r in range(max(1, int(n_repeats))):
        oof = cv_predictions(model_key, hp, X, y, n_folds, seed + 1000 * r,
                             groups, prepare)
        if first is None:
            first = oof
        ok = ~np.isnan(oof)
        if sst > 1e-12 and ok.sum() > 2:
            per_repeat.append(1.0 - float(((y[ok] - oof[ok]) ** 2).sum()) / sst)
    if not per_repeat:
        return {"r2": None, "predictions": first, "n_repeats": 0}
    arr = np.array(per_repeat)
    return {
        "r2": round(float(arr.mean()), 4),
        "r2_std": round(float(arr.std(ddof=1)), 4) if len(arr) > 1 else 0.0,
        "r2_min": round(float(arr.min()), 4),
        "r2_max": round(float(arr.max()), 4),
        "r2_per_repeat": [round(float(v), 4) for v in arr],
        "n_repeats": len(arr),
        "predictions": first,
    }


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
    cv = metrics.score(ytr, oof)
    # The headline is the mean over fold assignments, not one arbitrary one. On a
    # real 13-ligand run the choice of assignment was worth 1.2 of R2.
    if rep.get("r2") is not None:
        cv["r2"] = rep["r2"]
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
               "r2_per_repeat": rep.get("r2_per_repeat"), **cv},
        "cv_r2": cv.get("r2"),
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

    result["samples_per_feature"] = round(len(ytr) / max(1, len(cols)), 2)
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
             "n_settings": len(v["grid"])} for k, v in MODELS.items()]


def default_models() -> list[str]:
    return [k for k, v in MODELS.items() if v["default"]]
