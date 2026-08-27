"""Descriptor swapping.

Feature selection picks one descriptor and discards its near-twins, but the
discarded twin is sometimes the better physical variable and almost always the
more meaningful one to a chemist. So: for each descriptor in a retained model,
try every other member of its group in its place, and keep a swap only if
cross-validated performance improves.

Groups come from each feature database's metadata (`descriptor_groups`), with
correlated descriptors dropped during preprocessing added back as candidates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import modeling


def candidate_groups(descriptor_groups: dict[str, list[str]],
                     available: list[str]) -> dict[str, list[str]]:
    """descriptor -> the other members of its group that we can actually use."""
    avail = set(available)
    out: dict[str, list[str]] = {}
    for group, members in descriptor_groups.items():
        # "ungrouped" is a bucket, not a group: those descriptors were never
        # declared as measuring the same thing, so swapping between them would
        # be a blind search rather than a physical substitution.
        if group.split("::")[-1] == "ungrouped":
            continue
        present = [m for m in members if m in avail]
        for m in present:
            out[m] = [x for x in present if x != m]
    return out


def refine_model(result: dict, X_all: pd.DataFrame, ytr: np.ndarray,
                 train_idx: np.ndarray, test_idx: np.ndarray,
                 yte: np.ndarray | None, descriptor_groups: dict[str, list[str]],
                 n_folds: int = 5, seed: int = 0, max_rounds: int = 3,
                 min_gain: float = 0.005, groups_cv=None, prepare=None) -> dict:
    """Greedily swap descriptors within their groups while CV R2 improves.

    `X_all` is the preprocessed matrix for every row, including descriptors that
    feature selection excluded - those are the swap candidates.

    **`cv_r2_after` is an optimum, not an estimate of accuracy.** This function
    searches descriptor combinations *by* cross-validated R2, so the winning
    value is the maximum of many correlated estimates and is biased upward by
    construction - nesting the cross-validation cannot fix a search that sits
    outside it. Judge a refined model on the hold-out, and on the y-randomisation
    p-value, never on `cv_r2_after`. The folds are grouped by ligand so the
    comparison between candidate swaps is at least like for like.
    """
    model_key = result["model"]
    hp = result["hyperparameters"]
    current = list(result["features"])
    groups = candidate_groups(descriptor_groups, list(X_all.columns))

    Xtr_all = X_all.iloc[train_idx]
    best_r2 = result.get("cv_r2")
    if best_r2 is None:
        return {**result, "refinement": {"performed": False,
                                         "reason": "no cross-validation score"}}

    trials: list[dict] = []
    history: list[dict] = []
    A_full = Xtr_all.to_numpy(float)
    col_pos = {c: i for i, c in enumerate(Xtr_all.columns)}

    def cv_r2(cols: list[str]) -> float | None:
        A = A_full[:, [col_pos[c] for c in cols]]
        oof = modeling.cv_predictions(model_key, hp, A, ytr, n_folds, seed, groups_cv)
        sst = float(((ytr - ytr.mean()) ** 2).sum())
        if sst < 1e-12:
            return None
        return round(1.0 - float(((ytr - oof) ** 2).sum()) / sst, 4)

    for rnd in range(max_rounds):
        improved = False
        for pos, feat in enumerate(list(current)):
            for alt in groups.get(feat, []):
                if alt in current:
                    continue
                trial = list(current)
                trial[pos] = alt
                r2 = cv_r2(trial)
                trials.append({"round": rnd + 1, "out": feat, "in": alt,
                               "cv_r2": r2, "delta": None if r2 is None
                               else round(r2 - best_r2, 4)})
                if r2 is not None and r2 > best_r2 + min_gain:
                    history.append({"round": rnd + 1, "replaced": feat,
                                    "with": alt, "cv_r2_before": best_r2,
                                    "cv_r2_after": r2})
                    current, best_r2, improved = trial, r2, True
                    break
            if improved:
                break
        if not improved:
            break

    refinement = {
        "performed": True,
        "n_trials": len(trials),
        "n_swaps_accepted": len(history),
        "swaps": history,
        "trials": sorted([t for t in trials if t["cv_r2"] is not None],
                         key=lambda t: -t["cv_r2"])[:50],
        "min_gain_required": min_gain,
        "cv_r2_before": result.get("cv_r2"),
        "cv_r2_after": best_r2,
        "cv_r2_after_is_an_optimum": True,
        "caveat": "cv_r2_after is the best of many descriptor combinations scored "
                  "by cross-validation, so it is biased upward. Use the hold-out "
                  "and the y-randomisation p-value to judge this model.",
        "groups_used": {f: groups.get(f, []) for f in result["features"]},
    }

    if not history:
        return {**result, "refinement": refinement}

    Xte = X_all.iloc[test_idx][current] if len(test_idx) else None
    refined = modeling.evaluate(model_key, hp, Xtr_all[current], ytr,
                               Xte, yte, n_folds, seed, groups_cv, prepare)
    refined["refinement"] = refinement
    refined["refined_from"] = {"features": result["features"],
                              "cv_r2": result.get("cv_r2")}
    return refined
