"""How long will this take? Measured, not guessed.

One real fit per selected model family on the real data, then multiplied by
the number of fits the chosen plan implies.
"""
from __future__ import annotations

import os
import time

import numpy as np

from . import modeling


def count_fits(spec: dict, n_train_guess: int) -> dict:
    folds = int(spec.get("cv_folds", 5))
    n_wf = max(1, len(spec.get("workflows") or []))
    per_model = {}
    for m in spec.get("models") or modeling.default_models():
        settings = len(modeling.grid_for(m, n_train_guess, None, folds))
        per_model[m] = settings * (folds + 1) * n_wf

    search = sum(per_model.values())
    n_best = int(spec.get("n_best", 10))
    refine = int(spec.get("refine_trials_estimate", 25)) * folds * n_best \
        if spec.get("refine", True) else 0
    perms = int(spec.get("n_permutations", 50)) * folds * \
        min(n_best, int(spec.get("n_validated", 5))) if spec.get("validate", True) else 0

    return {"search": search, "refinement": refine, "permutations": perms,
            "total": search + refine + perms, "per_model": per_model,
            "n_workflows": n_wf, "cv_folds": folds}


def measure_unit_cost(models: list[str], X: np.ndarray, y: np.ndarray,
                      n_folds: int = 5) -> dict:
    """Seconds for one fit of each family, timed on this dataset."""
    cost = {}
    n_features = X.shape[1] if getattr(X, "ndim", 1) > 1 else 1
    for m in models:
        grid = modeling.grid_for(m, len(y), n_features, n_folds)
        hp = grid[len(grid) // 2]
        t0 = time.perf_counter()
        try:
            modeling.build(m, hp).fit(X, y)
            cost[m] = max(time.perf_counter() - t0, 1e-4)
        except Exception:
            cost[m] = 0.05
    return cost


def estimate(spec: dict, X, y) -> dict:
    """Full estimate with a per-family breakdown."""
    models = spec.get("models") or modeling.default_models()
    A = np.asarray(X, float)
    counts = count_fits(spec, len(y))
    unit = measure_unit_cost(models, A, np.asarray(y, float),
                             int(spec.get("cv_folds", 5)))

    avg_unit = float(np.mean(list(unit.values()))) if unit else 0.05
    search_s = sum(counts["per_model"].get(m, 0) * unit.get(m, avg_unit) for m in models)
    other_s = (counts["refinement"] + counts["permutations"]) * avg_unit

    workers = max(1, (os.cpu_count() or 1) - 1)
    parallel_factor = 1.0 / min(workers, 4)  # honest: only partly parallel
    total = (search_s + other_s) * parallel_factor

    return {
        "n_fits": counts,
        "seconds_per_fit": {k: round(v, 4) for k, v in unit.items()},
        "estimated_seconds": round(total, 1),
        "estimated_human": human(total),
        "breakdown": {
            "model_search_s": round(search_s * parallel_factor, 1),
            "refinement_and_validation_s": round(other_s * parallel_factor, 1),
        },
        "cpu_count": os.cpu_count(),
        "assumed_parallelism": min(workers, 4),
        "advice": advice(total, counts["total"]),
        "note": "Timed on this dataset with this machine. Cluster execution is not "
                "configured in this build; the estimate is for your laptop.",
    }


def human(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} seconds"
    if seconds < 5400:
        return f"{seconds / 60:.0f} minutes"
    return f"{seconds / 3600:.1f} hours"


def advice(seconds: float, n_fits: int) -> str:
    if seconds < 60:
        return "Quick - run it now."
    if seconds < 900:
        return "A few minutes. Fine to run on this machine."
    if seconds < 3600:
        return ("Under an hour, but keep the laptop awake. Reducing the number of "
                "workflows or dropping Gaussian processes and boosting would speed "
                "it up most.")
    return (f"{n_fits:,} model fits is a lot for a laptop. Consider fewer workflows, "
            f"fewer model families, or fewer permutations - or run it overnight.")
