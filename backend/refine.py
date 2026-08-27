"""Descriptor swapping.

Preprocessing picks one of each correlated pair and discards the other, but the
discarded twin is sometimes the better physical variable and almost always the
more meaningful one to a chemist. So: for each descriptor in a retained model,
try the alternatives in its place, and keep a swap only if cross-validated
performance improves.

**Where the alternatives come from matters, for meaning and for cost.** Two
sources:

- `correlated_twins` (the default) - exactly the descriptors that preprocessing
  dropped *because they correlated with this one*, above that recipe's threshold.
  This is the substitution that means something: the twin measures the same thing
  the model already found useful, so swapping it in asks "which reading of this
  property fits better", not "does any other descriptor fit better".
- `descriptor_group` - every other member of the declared group in the database's
  metadata. Chemically much looser, and expensive: BUNNY's steric group holds 348
  of its 512 descriptors, so one steric descriptor costs 347 cross-validations
  per round.

Measured on `CS1_combined_ddg_yield_cut` (13 ligands, 512 descriptors, four
descriptors selected by correlation):

| recipe | kept | swap candidates by group | by correlated twin |
|---|---|---|---|
| `standard` (r > 0.95) | 189 | 84 | **38** |
| `strict_pruning` (r > 0.85) | 89 | 139 | **51** |
| `minimal` (no pruning) | 512 | 316 | **0** |

So the twin search is 2-3x cheaper as well as tighter - but note the last row: a
recipe that prunes nothing leaves nothing to swap back in, and the twin search
then has no work to do. That is the honest answer rather than a failure; with
`minimal` there is no discarded twin to recover.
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


def candidate_twins(twin_of: dict[str, str],
                    available: list[str]) -> dict[str, list[str]]:
    """keeper -> the descriptors preprocessing dropped for duplicating it.

    `twin_of` is `Preprocessor.record["twin_of"]`, which maps each dropped column
    to the retained column it correlated with most closely. Inverting it gives,
    for each descriptor a model actually uses, the near-duplicates that were
    thrown away on its behalf - and nothing else.
    """
    avail = set(available)
    out: dict[str, list[str]] = {}
    for dropped, keeper in (twin_of or {}).items():
        if dropped in avail:
            out.setdefault(keeper, []).append(dropped)
    return out


def swap_candidates(source: str, features: list[str],
                    descriptor_groups: dict[str, list[str]] | None,
                    twin_of: dict[str, str] | None,
                    available: list[str]) -> tuple[dict[str, list[str]], dict]:
    """The alternatives to try for each descriptor, and a record of the choice."""
    twins = candidate_twins(twin_of or {}, available)
    groups = candidate_groups(descriptor_groups or {}, available)
    if source == "descriptor_group":
        chosen = {f: list(groups.get(f, [])) for f in features}
    elif source == "both":
        chosen = {f: list(dict.fromkeys(list(twins.get(f, []))
                                        + list(groups.get(f, []))))
                  for f in features}
    else:
        source = "correlated_twins"
        chosen = {f: list(twins.get(f, [])) for f in features}
    record = {
        "swap_source": source,
        "n_candidates": {f: len(v) for f, v in chosen.items()},
        "n_candidates_total": sum(len(v) for v in chosen.values()),
        # both counts, always, so the cost of the choice is visible
        "n_if_correlated_twins": sum(len(twins.get(f, [])) for f in features),
        "n_if_descriptor_group": sum(len(groups.get(f, [])) for f in features),
    }
    if source == "correlated_twins" and not record["n_candidates_total"]:
        record["note"] = (
            "Nothing to swap: this preprocessing recipe dropped no descriptor for "
            "correlating with the ones this model uses. A recipe that prunes "
            "nothing - 'Minimal' - leaves no discarded twin to recover. Use "
            "'Standard' or 'Strict pruning', or switch the swap source to the "
            "declared descriptor groups.")
    return chosen, record


def refine_model(result: dict, X_all: pd.DataFrame, ytr: np.ndarray,
                 train_idx: np.ndarray, test_idx: np.ndarray,
                 yte: np.ndarray | None, descriptor_groups: dict[str, list[str]],
                 n_folds: int = 5, seed: int = 0, max_rounds: int = 3,
                 min_gain: float | None = None, groups_cv=None, prepare=None,
                 swap_source: str = "correlated_twins",
                 twin_of: dict[str, str] | None = None,
                 n_repeats: int = 1) -> dict:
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

    Xtr_all = X_all.iloc[train_idx]
    best_r2 = result.get("cv_r2")
    if best_r2 is None:
        return {**result, "refinement": {"performed": False,
                                         "reason": "no cross-validation score"}}

    trials: list[dict] = []
    history: list[dict] = []
    A_full = Xtr_all.to_numpy(float)
    col_pos = {c: i for i, c in enumerate(Xtr_all.columns)}

    # Recomputed each round: after a swap the model holds a different descriptor,
    # whose own twins are a different set.
    def alternatives(features: list[str]) -> tuple[dict[str, list[str]], dict]:
        return swap_candidates(swap_source, features, descriptor_groups,
                               twin_of, list(X_all.columns))

    groups, source_record = alternatives(current)

    def cv_r2(cols: list[str]) -> float | None:
        """The swap criterion, on the same repeated protocol as the leaderboard.

        One fold assignment is not a usable criterion here: on 13 ligands its
        own noise is about 0.17 of R2, so a swap accepted for a gain of 0.005 was
        being accepted for nothing. Averaging over `n_repeats` assignments divides
        that noise by sqrt(n) and `min_gain` is set from the measured spread.
        """
        A = A_full[:, [col_pos[c] for c in cols]]
        rep = modeling.cv_scores(model_key, hp, A, ytr, n_folds, seed, groups_cv,
                                 None, n_repeats)
        return None if rep.get("r2") is None else round(float(rep["r2"]), 4)

    # How noisy is the criterion? Measure it on the starting model, then require a
    # gain larger than that noise. A flat 0.005 was smaller than it by 30x.
    baseline = modeling.cv_scores(model_key, hp,
                                  A_full[:, [col_pos[c] for c in current]],
                                  ytr, n_folds, seed, groups_cv, None,
                                  max(3, n_repeats))
    noise = float(baseline.get("r2_std") or 0.0)
    if min_gain is None:
        # one standard error of the mean over repeats, floored so that a
        # suspiciously quiet criterion cannot wave everything through
        min_gain = max(0.005, noise / max(1, n_repeats) ** 0.5)

    for rnd in range(max_rounds):
        improved = False
        groups, _ = alternatives(current)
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
        **source_record,
        "n_trials": len(trials),
        "n_swaps_accepted": len(history),
        "swaps": history,
        "trials": sorted([t for t in trials if t["cv_r2"] is not None],
                         key=lambda t: -t["cv_r2"])[:50],
        "min_gain_required": round(float(min_gain), 4),
        "criterion_noise_std": round(noise, 4),
        "criterion_n_repeats": n_repeats,
        "min_gain_reason": (
            f"{min_gain:.4f} = the standard error of the criterion over "
            f"{n_repeats} fold assignments (sd {noise:.3f}). A swap has to beat "
            f"the noise in its own measurement, and the old flat 0.005 did not."),
        "cv_r2_before": result.get("cv_r2"),
        "cv_r2_after": best_r2,
        "cv_r2_after_is_an_optimum": True,
        "caveat": "cv_r2_after is the best of many descriptor combinations scored "
                  "by cross-validation, so it is biased upward. Use the hold-out "
                  "and the y-randomisation p-value to judge this model.",
        "candidates_considered": {f: groups.get(f, []) for f in result["features"]},
        "twin_r": {},
    }

    if not history:
        return {**result, "refinement": refinement}

    Xte = X_all.iloc[test_idx][current] if len(test_idx) else None
    # n_repeats matters here: without it the refined model is re-scored on a
    # single fold assignment and the repeated figure the leaderboard reported is
    # silently replaced by a noisier one.
    refined = modeling.evaluate(model_key, hp, Xtr_all[current], ytr,
                               Xte, yte, n_folds, seed, groups_cv, prepare,
                               n_repeats=n_repeats)
    refined["refinement"] = refinement
    refined["refined_from"] = {"features": result["features"],
                              "cv_r2": result.get("cv_r2")}
    return refined
