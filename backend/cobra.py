"""The COBRA test battery, reimplemented against our own estimators.

Cao, Z.; Poater, A.; Cavallo, L. et al. *COBRA web application to benchmark
linear regression models for catalyst optimization with few-entry datasets.*
Cell Reports Physical Science 2024, 5, 102348.
DOI [10.1016/j.xcrp.2024.102348](https://doi.org/10.1016/j.xcrp.2024.102348).
Reference implementation: https://github.com/AOCD-lab/cobra (MIT).

**Reimplemented, not vendored.** Their code drives a Fortran best-subset MLR
through matrix files on disk; ours has to run any of our estimators on an
in-memory dataframe, and has to respect ligand grouping, which their format has
no notion of. The procedures below follow theirs; where we differ it is noted in
the function.

Five tests plus a summary, in the order COBRA runs them:

| test | what it reports | why it exists |
|---|---|---|
| `leave_one_out` | Q², MAE_LOO | the standard small-dataset statistic |
| `y_scrambling` | SR²_max, SR²_avg | how well chance does at this search |
| `bootstrap` | MAD_BP, MAD_BC | is the *model* stable, or just this fit |
| `extrapolate` | MAE on the best few | can it find something better than it saw |
| `optimisation_cycles` | precision, accuracy, recall | would it run a real campaign |

The last two are the point of the paper, and neither is in this project
otherwise. A random hold-out asks "can it interpolate among ligands like these";
a catalyst optimisation asks "can it point at a ligand better than any I have
measured", and those come apart badly on 20-entry datasets. `extrapolate` holds
out the *top* few by measured outcome rather than a random few.

Every function takes the already-preprocessed training matrix and returns plain
numbers, so the caller decides what to do with them. None of them tunes anything.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics, modeling

# COBRA's own defaults, from its README and runtests.py
DEFAULT_CYCLES = 200            # -n, randomisation / bootstrap / optimisation
DEFAULT_TOP_FRACTION = 0.1      # -t, fraction of top systems to predict
DEFAULT_BOOTSTRAP_OUT = 0.2     # -b, fraction held out of the bag
DEFAULT_CYCLE_OUT = 0.3         # -o, fraction held out in optimisation cycles
DEFAULT_CUTOFF = 0.8            # -c, "good" = cutoff x best measured


def _predict(model_key: str, hp: dict, Xtr, ytr, Xte, seed: int = 0):
    est, p = modeling._fit_predict(modeling.build(model_key, hp, seed),
                                   np.asarray(Xtr, float), np.asarray(ytr, float),
                                   np.asarray(Xte, float))
    return est, p


# --------------------------------------------------------------------------- #
# 1. leave one out
# --------------------------------------------------------------------------- #
def leave_one_out(model_key: str, hp: dict, X: pd.DataFrame, y: np.ndarray,
                  groups=None, seed: int = 0) -> dict:
    """Q² and MAE from leaving out one ligand at a time.

    **Leave one _ligand_ out, not one row.** COBRA's datasets have one row per
    system so the distinction does not arise there; ours can have several rows
    per ligand (pooled reactions, kept replicates), and leaving out one row would
    leave its twin in the training set - the leak invariant 1 exists to stop.

    Q² is referenced to the mean of the full y, which is the convention COBRA and
    the MLR literature use for LOO. That is not the same reference as
    `metrics.score()["r2"]` on a hold-out; see CLAUDE.md on the two statistics.
    """
    A = np.asarray(X, float)
    y = np.asarray(y, float)
    n = len(y)
    key = np.arange(n) if groups is None else np.asarray(groups)
    unique = list(dict.fromkeys(key.tolist()))
    pred = np.full(n, np.nan)
    for g in unique:
        te = np.flatnonzero(key == g)
        tr = np.flatnonzero(key != g)
        if len(tr) < 2:
            continue
        _est, p = _predict(model_key, hp, A[tr], y[tr], A[te], seed)
        pred[te] = p

    ok = ~np.isnan(pred)
    if ok.sum() < 3:
        return {"q2": None, "mae": None, "n": int(ok.sum()),
                "note": "too few ligands to leave one out"}
    sst = float(((y[ok] - y[ok].mean()) ** 2).sum())
    sse = float(((y[ok] - pred[ok]) ** 2).sum())
    return {
        "q2": round(1.0 - sse / sst, 4) if sst > 1e-12 else None,
        "mae": round(float(np.abs(y[ok] - pred[ok]).mean()), 4),
        "rmse": round(float(np.sqrt(sse / ok.sum())), 4),
        "n": int(ok.sum()),
        "n_left_out_at_a_time": 1,
        "grouped_by_ligand": groups is not None,
        "predicted": [None if np.isnan(v) else round(float(v), 4) for v in pred],
    }


# --------------------------------------------------------------------------- #
# 2. y-scrambling
# --------------------------------------------------------------------------- #
def y_scrambling(model_key: str, hp: dict, X: pd.DataFrame, y: np.ndarray,
                 n_cycles: int = DEFAULT_CYCLES, groups=None, seed: int = 0,
                 select=None) -> dict:
    """COBRA's scaled-R² form of the permutation test.

    **What is permuted is the outcome, and only the outcome.** The descriptor
    matrix is untouched; row *i* keeps its descriptors and is given some other
    ligand's measured value. That destroys any real descriptor-outcome relation
    while preserving everything else - the number of rows, the collinearity
    structure, the search space - so whatever R² the procedure still reaches is
    what it can reach from noise alone.

    Reported the way COBRA reports it: the *scaled* R², null / observed. SR² near
    0 means chance gets nowhere; SR² near 1 means the procedure would have found
    this fit in random data. COBRA also records the Pearson correlation between
    each shuffled y and the real one, which is worth keeping: a "shuffle" that
    happens to land close to the original is not evidence of anything, and on 13
    rows that happens more often than people expect.

    `select` is an optional callable `(X, y) -> columns`. Pass the real selection
    step and it is redone on every shuffle, which is the only honest way to test a
    procedure that chooses its own descriptors. Leave it None for a fixed model -
    then this measures the model rather than the search.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)

    def r2_of(target: np.ndarray) -> float | None:
        cols = list(X.columns) if select is None else list(select(X, target))
        if not cols:
            return None
        A = X[cols].to_numpy(float)
        oof = modeling.cv_predictions(model_key, hp, A, target, 5, seed, groups)
        sst = float(((target - target.mean()) ** 2).sum())
        if sst < 1e-12:
            return None
        return 1.0 - float(((target - oof) ** 2).sum()) / sst

    observed = r2_of(y)
    null: list[float] = []
    pearson: list[float] = []
    for _ in range(int(n_cycles)):
        yp = rng.permutation(y)
        pearson.append(metrics.pearson(y, yp))
        v = r2_of(yp)
        if v is not None:
            null.append(v)

    if observed is None or not null:
        return {"observed_r2": observed, "n_cycles": len(null),
                "note": "no usable null distribution"}
    arr = np.array(null)
    denom = observed if abs(observed) > 1e-9 else np.nan
    # p-value in the usual (1 + #{null >= observed}) / (1 + n) form, so it is
    # never exactly zero and is comparable with validity.y_randomisation
    p = (1 + int((arr >= observed).sum())) / (len(arr) + 1)
    return {
        "observed_r2": round(float(observed), 4),
        "n_cycles": len(arr),
        "null_max": round(float(arr.max()), 4),
        "null_mean": round(float(arr.mean()), 4),
        "null_std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
        "scaled_r2_max": None if np.isnan(denom) else round(float(arr.max() / denom), 4),
        "scaled_r2_mean": None if np.isnan(denom) else round(float(arr.mean() / denom), 4),
        "scaled_r2_std": None if np.isnan(denom) else round(
            float(arr.std(ddof=1) / denom) if len(arr) > 1 else 0.0, 4),
        "p_value": round(p, 4),
        "shuffle_pearson_max": round(float(np.max(np.abs(pearson))), 4),
        "selection_redone_each_cycle": select is not None,
        "null_distribution": [round(float(v), 4) for v in arr[:500]],
    }


# --------------------------------------------------------------------------- #
# 3. bootstrap
# --------------------------------------------------------------------------- #
def bootstrap(model_key: str, hp: dict, X: pd.DataFrame, y: np.ndarray,
              n_cycles: int = DEFAULT_CYCLES,
              fraction_out: float = DEFAULT_BOOTSTRAP_OUT,
              groups=None, seed: int = 0) -> dict:
    """Is it the model that is stable, or only this particular fit?

    Hold out a fraction at random, refit, and record two spreads:

    - **MAD_BP** - how much the *prediction* for a held-out ligand moves between
      bootstrap replicates. A model whose prediction for the same ligand swings
      by more than the range of the data is not making a prediction.
    - **MAD_BC** - how much each fitted *coefficient* moves. Large swings mean
      the descriptors are interchangeable and the equation should not be read as
      a physical statement, however good its R².

    Held out by ligand when groups are given, for the same reason as everywhere
    else. Coefficients are only available for linear models; for the rest MAD_BC
    is None and only MAD_BP is reported.
    """
    rng = np.random.default_rng(seed)
    A = X.to_numpy(float)
    y = np.asarray(y, float)
    cols = list(X.columns)
    n = len(y)
    key = np.arange(n) if groups is None else np.asarray(groups)
    unique = np.array(list(dict.fromkeys(key.tolist())))
    n_out = max(1, int(round(len(unique) * float(fraction_out))))
    if len(unique) - n_out < 3:
        return {"note": f"only {len(unique)} ligands; holding out {n_out} leaves "
                        f"too few to fit", "n_cycles": 0}

    per_row: dict[int, list[float]] = {}
    coefs: list[dict] = []
    r2s: list[float] = []
    for _ in range(int(n_cycles)):
        out = rng.choice(unique, size=n_out, replace=False)
        te = np.flatnonzero(np.isin(key, out))
        tr = np.flatnonzero(~np.isin(key, out))
        est, p = _predict(model_key, hp, A[tr], y[tr], A[te], seed)
        for i, row in enumerate(te):
            per_row.setdefault(int(row), []).append(float(p[i]))
        c = modeling.coefficients(est, cols)
        if c:
            # flatten: modeling.coefficients nests the per-descriptor weights
            # under "terms" beside a scalar intercept
            coefs.append({"intercept": c["intercept"], **c.get("terms", {})})
        _e, ptr = _predict(model_key, hp, A[tr], y[tr], A[tr], seed)
        s = metrics.score(y[tr], ptr).get("r2")
        if s is not None:
            r2s.append(float(s))

    # MAD_BP: mean over ligands of the mean absolute deviation of that ligand's
    # predictions from their own mean - i.e. how far a prediction wanders.
    spreads = [float(np.abs(np.array(v) - np.mean(v)).mean())
               for v in per_row.values() if len(v) > 1]
    mad_bp = round(float(np.mean(spreads)), 4) if spreads else None

    mad_bc = None
    per_coef = {}
    if coefs:
        frame = pd.DataFrame(coefs)
        dev = (frame - frame.mean()).abs().mean()
        per_coef = {k: round(float(v), 4) for k, v in dev.items()}
        # the intercept moves with the data and is not a descriptor claim
        drop = [k for k in per_coef if k.lower() in ("intercept", "_intercept")]
        mad_bc = round(float(np.mean([v for k, v in per_coef.items()
                                      if k not in drop])), 4) if per_coef else None

    return {
        "n_cycles": int(n_cycles),
        "fraction_out": float(fraction_out),
        "n_ligands_out_per_cycle": n_out,
        "grouped_by_ligand": groups is not None,
        "mad_predictions": mad_bp,
        "mad_coefficients": mad_bc,
        "mad_per_coefficient": per_coef,
        "train_r2_mean": round(float(np.mean(r2s)), 4) if r2s else None,
        "train_r2_std": round(float(np.std(r2s, ddof=1)), 4) if len(r2s) > 1 else None,
        "outcome_range": round(float(y.max() - y.min()), 4),
        "mad_predictions_as_fraction_of_range": (
            None if mad_bp is None or y.max() - y.min() < 1e-12
            else round(mad_bp / float(y.max() - y.min()), 4)),
    }


# --------------------------------------------------------------------------- #
# 4. extrapolation to the extremes
# --------------------------------------------------------------------------- #
def extrapolate(model_key: str, hp: dict, X: pd.DataFrame, y: np.ndarray,
                fraction: float = DEFAULT_TOP_FRACTION,
                direction: str = "top", seed: int = 0) -> dict:
    """Hold out the *best* few ligands by measured outcome, and predict them.

    This is the test that matters for optimisation and the one a random hold-out
    cannot do: you already have the mediocre ligands, and what you want to know
    is whether the model can point above its own training range. A model can have
    an excellent random-split R² and still be useless here, because interpolating
    among ligands you have measured is a different problem from ranking ones you
    have not.

    Reported alongside the MAE: whether the predictions even *rank* the held-out
    extremes above the training set, which is the weaker claim you actually need
    for a screening decision.
    """
    A = X.to_numpy(float)
    y = np.asarray(y, float)
    n = len(y)
    k = max(1, int(round(n * float(fraction))))
    if n - k < 3:
        return {"note": f"{n} ligands is too few to hold out {k} and still fit",
                "n_held_out": k}
    order = np.argsort(y)
    te = order[-k:] if direction == "top" else order[:k]
    tr = np.setdiff1d(np.arange(n), te)

    _est, p = _predict(model_key, hp, A[tr], y[tr], A[te], seed)
    train_max = float(y[tr].max())
    train_min = float(y[tr].min())
    return {
        "direction": direction,
        "fraction": float(fraction),
        "n_held_out": int(k),
        "mae": round(float(np.abs(y[te] - p).mean()), 4),
        "rmse": round(float(np.sqrt(((y[te] - p) ** 2).mean())), 4),
        "measured": [round(float(v), 4) for v in y[te]],
        "predicted": [round(float(v), 4) for v in p],
        "training_range": [round(train_min, 4), round(train_max, 4)],
        # did it predict them beyond everything it was trained on?
        "n_placed_outside_training_range": int(
            (p > train_max).sum() if direction == "top" else (p < train_min).sum()),
        "mean_shortfall": round(float(np.mean(y[te] - p)) if direction == "top"
                                else float(np.mean(p - y[te])), 4),
        "note": "A positive mean shortfall means the model systematically "
                "under-predicts the best ligands, which is the usual failure: "
                "trained on a narrow range, it regresses towards that range.",
    }


# --------------------------------------------------------------------------- #
# 5. simulated optimisation cycles
# --------------------------------------------------------------------------- #
def optimisation_cycles(model_key: str, hp: dict, X: pd.DataFrame, y: np.ndarray,
                        n_cycles: int = 50,
                        fraction_out: float = DEFAULT_CYCLE_OUT,
                        cutoff: float = DEFAULT_CUTOFF, bag_size: int = 3,
                        n_bags: int = 3, seed: int = 0) -> dict:
    """Simulate the campaign the model would actually be used for.

    COBRA's procedure: set aside a fraction of the systems as unmeasured, draw
    small bags from them, and go round the loop a chemist would - predict a bag,
    "measure" it, add it to the training set, retrain, predict the next bag.
    Score the decisions as a classifier against "good" = the outcome exceeding
    `cutoff` x the best value measured so far, and report precision, recall and
    accuracy over every decision in every cycle.

    Precision is the number to read: of the ligands this model told you to make,
    what fraction were actually good. That is the quantity a screening budget is
    spent on, and it is not monotone in R².
    """
    rng = np.random.default_rng(seed)
    A = X.to_numpy(float)
    y = np.asarray(y, float)
    n = len(y)
    n_out = max(bag_size, int(round(n * float(fraction_out))))
    if n - n_out < 3 or n_out < bag_size:
        return {"note": f"{n} ligands cannot be split into a training set and "
                        f"{n_bags} bags of {bag_size}", "n_cycles": 0}

    tp = fp = tn = fn = 0
    history: list[dict] = []
    for c in range(int(n_cycles)):
        pool = rng.permutation(n)
        unmeasured = list(pool[:n_out])
        train = list(pool[n_out:])
        for b in range(int(n_bags)):
            bag = unmeasured[b * bag_size:(b + 1) * bag_size]
            if len(bag) < 1 or len(train) < 3:
                break
            # "good" is judged against the best result seen so far, exactly as it
            # would be during a real campaign - not against the global maximum,
            # which nobody knows yet.
            threshold = float(cutoff) * float(y[train].max())
            _est, p = _predict(model_key, hp, A[train], y[train],
                              A[bag], seed + c)
            for i, row in enumerate(bag):
                predicted_good = bool(p[i] >= threshold)
                actually_good = bool(y[row] >= threshold)
                if predicted_good and actually_good:
                    tp += 1
                elif predicted_good and not actually_good:
                    fp += 1
                elif not predicted_good and actually_good:
                    fn += 1
                else:
                    tn += 1
            train = train + list(bag)          # the bag has now been "measured"
        history.append({"cycle": c + 1, "tp": tp, "fp": fp, "tn": tn, "fn": fn})

    total = tp + fp + tn + fn
    return {
        "n_cycles": int(n_cycles),
        "fraction_out": float(fraction_out),
        "cutoff_fraction_of_best": float(cutoff),
        "bag_size": int(bag_size), "n_bags": int(n_bags),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn, "n_decisions": total,
        "precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "recall": round(tp / (tp + fn), 4) if tp + fn else None,
        "accuracy": round((tp + tn) / total, 4) if total else None,
        "base_rate_good": round((tp + fn) / total, 4) if total else None,
        "note": "Compare precision with the base rate: a model that calls "
                "everything good matches the base rate and has told you nothing.",
        "history": history[-20:],
    }


# --------------------------------------------------------------------------- #
# the whole battery, and COBRA's summary
# --------------------------------------------------------------------------- #
TESTS = ("leave_one_out", "y_scrambling", "bootstrap", "extrapolate",
         "optimisation_cycles")


def battery(model_key: str, hp: dict, X: pd.DataFrame, y: np.ndarray,
            groups=None, seed: int = 0, tests: tuple[str, ...] = TESTS,
            n_cycles: int = DEFAULT_CYCLES, cycle_repeats: int = 50,
            select=None, top_fraction: float = DEFAULT_TOP_FRACTION,
            cutoff: float = DEFAULT_CUTOFF) -> dict:
    """Run the requested tests and collect COBRA's summary numbers.

    The summary (`pcs`) is COBRA's radar: fit quality, LOO, chance, stability,
    extrapolation, campaign. It is deliberately *not* reduced to one score -
    a model can be excellent on five of them and useless on the sixth, and which
    one that is decides whether you should make the ligand.
    """
    out: dict = {"model": model_key, "hyperparameters": hp,
                 "n_rows": int(len(y)), "n_descriptors": int(X.shape[1]),
                 "n_ligands": int(len(set(np.asarray(groups).tolist())))
                 if groups is not None else int(len(y)),
                 "reference": {
                     "paper": "Cao, Cavallo et al., Cell Rep. Phys. Sci. 2024, "
                              "5, 102348",
                     "doi": "10.1016/j.xcrp.2024.102348",
                     "code": "https://github.com/AOCD-lab/cobra (MIT)",
                     "note": "Procedures reimplemented against this project's "
                             "estimators; no code was copied.",
                 }}

    A = X.to_numpy(float)
    _est, fit = _predict(model_key, hp, A, y, A, seed)
    out["fit"] = metrics.score(y, fit)
    p_ = int(X.shape[1])
    r2 = out["fit"].get("r2")
    if r2 is not None and len(y) > p_ + 1:
        out["fit"]["adjusted_r2"] = round(
            1 - (1 - r2) * (len(y) - 1) / (len(y) - p_ - 1), 4)

    if "leave_one_out" in tests:
        out["leave_one_out"] = leave_one_out(model_key, hp, X, y, groups, seed)
    if "y_scrambling" in tests:
        out["y_scrambling"] = y_scrambling(model_key, hp, X, y, n_cycles,
                                           groups, seed, select)
    if "bootstrap" in tests:
        out["bootstrap"] = bootstrap(model_key, hp, X, y, n_cycles,
                                     DEFAULT_BOOTSTRAP_OUT, groups, seed)
    if "extrapolate" in tests:
        out["extrapolate"] = extrapolate(model_key, hp, X, y, top_fraction,
                                          "top", seed)
    if "optimisation_cycles" in tests:
        out["optimisation_cycles"] = optimisation_cycles(
            model_key, hp, X, y, cycle_repeats, DEFAULT_CYCLE_OUT, cutoff,
            seed=seed)

    g = lambda k, f: (out.get(k) or {}).get(f)          # noqa: E731
    out["pcs"] = {
        "adjusted_r2": out["fit"].get("adjusted_r2", out["fit"].get("r2")),
        "mae_fit": out["fit"].get("mae"),
        "q2_loo": g("leave_one_out", "q2"),
        "mae_loo": g("leave_one_out", "mae"),
        "scaled_r2_max": g("y_scrambling", "scaled_r2_max"),
        "scaled_r2_mean": g("y_scrambling", "scaled_r2_mean"),
        "mad_bootstrap_predictions": g("bootstrap", "mad_predictions"),
        "mad_bootstrap_coefficients": g("bootstrap", "mad_coefficients"),
        "mae_extrapolated": g("extrapolate", "mae"),
        "campaign_precision": g("optimisation_cycles", "precision"),
        "campaign_accuracy": g("optimisation_cycles", "accuracy"),
        "campaign_recall": g("optimisation_cycles", "recall"),
    }
    return out
