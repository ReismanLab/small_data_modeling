"""Is the model real, or did the search just find noise?

Three independent checks, all reported, all with an explicit threshold the
user can see and change:

  1. y-randomisation   - shuffle the outcome, redo selection + fitting, and
                         see how often chance beats the real model.
  2. external score    - hold-out R2 referenced to the training mean.
  3. crowding          - samples per descriptor; below ~5 a linear model on
                         this many candidates will fit noise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import modeling, workflows

DEFAULT_THRESHOLDS = {
    "min_cv_r2": 0.4,
    "min_test_r2": 0.3,
    "max_p_value": 0.05,
    "min_samples_per_feature": 5.0,
    "n_permutations": 50,
}


def y_randomisation(model_key: str, hp: dict, Xtr: pd.DataFrame, ytr: np.ndarray,
                    selection: str, selection_params: dict,
                    n_permutations: int = 50, n_folds: int = 5,
                    seed: int = 0, max_descriptors: int | None = None,
                    groups=None) -> dict:
    """Null distribution of CV R2 under a shuffled outcome.

    Feature selection is repeated inside every permutation, and `Xtr` is the full
    preprocessed matrix rather than a pre-selected one. That matters: if selection
    is done once on the real y, the null is optimistic and the test is worthless.

    `groups` makes the folds respect ligand identity, exactly as the main path
    does, so the observed value and the null are computed the same way. (The
    preprocessing itself is still fitted on the whole training set here; it is
    unsupervised - drop constant, drop correlated, z-score - so it cannot carry
    the outcome across a fold boundary.)
    """
    rng = np.random.default_rng(seed)
    observed_cols, _ = workflows.select_features(selection, selection_params, Xtr, ytr,
                                                max_descriptors=max_descriptors)
    A_obs = Xtr[observed_cols].to_numpy(float)
    oof = modeling.cv_predictions(model_key, hp, A_obs, ytr, n_folds, seed, groups)
    sst = float(((ytr - ytr.mean()) ** 2).sum())
    observed = 1.0 - float(((ytr - oof) ** 2).sum()) / sst if sst > 1e-12 else 0.0

    null, failures = [], []
    for i in range(int(n_permutations)):
        yp = rng.permutation(ytr)
        try:
            cols, _ = workflows.select_features(selection, selection_params, Xtr, yp,
                                                max_descriptors=max_descriptors)
            A = Xtr[cols].to_numpy(float)
            o = modeling.cv_predictions(model_key, hp, A, yp, n_folds, seed + i + 1,
                                        groups)
            s = float(((yp - yp.mean()) ** 2).sum())
            null.append(1.0 - float(((yp - o) ** 2).sum()) / s if s > 1e-12 else 0.0)
        except Exception as exc:
            failures.append(f"{type(exc).__name__}: {exc}")

    if not null:
        # Never invent a p-value from an empty null distribution.
        return {
            "observed_cv_r2": round(observed, 4),
            "n_permutations": 0,
            "n_failed": len(failures),
            "p_value": None,
            "null_distribution": [],
            "note": "Every permutation failed to fit, so no p-value could be "
                    "computed. First failure: " + (failures[0] if failures else "unknown"),
        }

    null_arr = np.array(null)
    p = (1 + int((null_arr >= observed).sum())) / (len(null_arr) + 1)
    return {
        "observed_cv_r2": round(observed, 4),
        "n_permutations": len(null),
        "n_failed": len(failures),
        "null_mean": round(float(null_arr.mean()), 4),
        "null_std": round(float(null_arr.std(ddof=1)) if len(null_arr) > 1 else 0.0, 4),
        "null_max": round(float(null_arr.max()), 4),
        "null_p95": round(float(np.quantile(null_arr, 0.95)), 4),
        "p_value": round(p, 4),
        "null_distribution": np.round(null_arr, 4).tolist(),
        "note": "Selection was repeated inside each permutation, so the p-value "
                "accounts for the descriptor search itself.",
    }


def assess(result: dict, thresholds: dict | None = None,
           randomisation: dict | None = None) -> dict:
    """Apply the thresholds and return a verdict with per-check reasons."""
    t = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    checks = []

    cv_r2 = result.get("cv_r2")
    checks.append({
        "check": "cross_validated_r2",
        "value": cv_r2,
        "threshold": t["min_cv_r2"],
        "passed": cv_r2 is not None and cv_r2 >= t["min_cv_r2"],
        "explanation": "Out-of-fold R2 inside the training set.",
    })

    test = result.get("test") or {}
    test_r2 = test.get("q2_external", test.get("r2"))
    if test_r2 is None:
        checks.append({
            "check": "external_r2", "value": None, "threshold": t["min_test_r2"],
            "passed": None,
            "explanation": "No hold-out set was created, so there is no external check.",
        })
    else:
        checks.append({
            "check": "external_r2", "value": test_r2, "threshold": t["min_test_r2"],
            "passed": test_r2 >= t["min_test_r2"],
            "explanation": "Hold-out R2 referenced to the training mean.",
        })

    spf = result.get("samples_per_feature")
    checks.append({
        "check": "samples_per_feature", "value": spf,
        "threshold": t["min_samples_per_feature"],
        "passed": spf is not None and spf >= t["min_samples_per_feature"],
        "explanation": (
            "Distinct training *molecules* per retained descriptor. Low values "
            "mean the model has enough freedom to fit noise. Counted in "
            "molecules, not rows: replicate rows of one molecule carry identical "
            "descriptors, so they add no degrees of freedom - a run before "
            "2026-09 reported rows here and so read high by the replication "
            "factor."),
    })

    # This check is always listed, so that a model which was never tested against
    # chance can never outrank one that was tested and passed.
    p = (randomisation or {}).get("p_value")
    if p is None:
        checks.append({
            "check": "y_randomisation_p", "value": None,
            "threshold": t["max_p_value"], "passed": None,
            "explanation": (randomisation or {}).get("note")
                or "This model was not tested against chance.",
        })
    else:
        checks.append({
            "check": "y_randomisation_p", "value": p,
            "threshold": t["max_p_value"],
            "passed": p <= t["max_p_value"],
            "explanation": f"Chance reached CV R2 >= {randomisation['observed_cv_r2']} "
                           f"in {p:.1%} of {randomisation['n_permutations']} "
                           f"shuffled datasets.",
        })

    hard = [c for c in checks if c["passed"] is False]
    untested = [c["check"] for c in checks if c["passed"] is None]
    tested_vs_chance = p is not None

    if hard:
        verdict = "fail" if len(hard) > 1 else "borderline"
    elif not tested_vs_chance:
        # "Nobody tested it" is not the same as "it passed", and must never be
        # allowed to look like it.
        verdict = "untested"
    else:
        verdict = "pass"

    summary = {
        "pass": "Passes every statistical check.",
        "untested": "Passes the checks that were run, but was never tested against "
                    "chance. Raise the number of validated models to settle it.",
        "borderline": f"Fails one check ({hard[0]['check'] if hard else ''}). "
                      f"Treat as a hypothesis, not a predictor.",
        "fail": "Fails several checks; this model is not statistically supported "
                "by the data.",
    }[verdict]
    if untested and verdict in ("pass", "borderline", "fail"):
        summary += f" Not tested: {', '.join(untested)}."

    return {
        "verdict": verdict,
        "thresholds": t,
        "checks": checks,
        "failed_checks": [c["check"] for c in hard],
        "untested_checks": untested,
        "tested_against_chance": tested_vs_chance,
        "summary": summary,
    }
