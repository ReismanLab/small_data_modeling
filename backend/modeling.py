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


def cv_folds(n: int, n_folds: int, seed: int, groups=None):
    """Fold indices. Grouped by ligand when groups are given.

    A row-wise KFold puts two rows of the same ligand - identical descriptors,
    different measurement - in train and test of the same fold, so the model is
    partly being asked to recall a value it has already seen. Invariant 1 applies
    to the *inner* cross-validation just as much as to the hold-out split, and it
    used to be honoured only for the latter.
    """
    from sklearn.model_selection import GroupKFold, KFold

    n_folds = int(max(2, min(n_folds, n)))
    if groups is not None:
        g = np.asarray(groups)
        n_groups = len(np.unique(g))
        if n_groups >= 2:
            k = int(min(n_folds, n_groups))
            return list(GroupKFold(n_splits=k).split(np.arange(n), groups=g)), k, True
    return list(KFold(n_splits=n_folds, shuffle=True,
                      random_state=seed).split(np.arange(n))), n_folds, False


def cv_predictions(model_key: str, hp: dict, X: np.ndarray, y: np.ndarray,
                   n_folds: int = 5, seed: int = 0, groups=None,
                   prepare=None) -> np.ndarray:
    """Out-of-fold predictions for the whole training set.

    `prepare(train_pos, test_pos) -> (A_train, A_test)` refits preprocessing and
    feature selection on that fold's training rows only. Pass it, or the score is
    optimistic by however much the supervised steps that built `X` saw of the rows
    they are then tested on - on a real 13-row, 178-descriptor run that was worth
    +0.10 R2, and it lifted the score of a *shuffled* outcome to a median of 0.66.
    A fresh estimator is built inside the loop, so nothing is ever reused.
    """
    folds, _, _ = cv_folds(len(y), n_folds, seed, groups)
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
             n_folds: int = 5, seed: int = 0, groups=None, prepare=None) -> dict:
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

    oof = cv_predictions(model_key, hp, A, ytr, n_folds, seed, groups, prepare)
    cv = metrics.score(ytr, oof)
    leaky = None
    if prepare is not None:
        # same folds, but on the matrix whose descriptors were chosen using every
        # training row - the difference is the cost of that shortcut
        oof_leaky = cv_predictions(model_key, hp, A, ytr, n_folds, seed, groups, None)
        leaky = metrics.score(ytr, oof_leaky).get("r2")
    _, n_used, grouped = cv_folds(len(ytr), n_folds, seed, groups)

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
               "selection_inside_folds": prepare is not None, **cv},
        "cv_r2": cv.get("r2"),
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
