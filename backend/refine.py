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
                     available: list[str],
                     swappable: dict[str, bool] | None = None
                     ) -> dict[str, list[str]]:
    """descriptor -> the other members of its group that we can actually use.

    `swappable` marks the groups refinement may substitute *within*. A one-hot
    block is not one: replacing the `solvent=THF` indicator with
    `solvent=toluene` is a different variable, not another reading of the same
    property, and at two levels the pair is r = -1 so the "swap" is a sign flip
    that can only win on noise. Absent - every record written before this
    existed - the `ungrouped` rule below applies unchanged.
    """
    avail = set(available)
    swappable = swappable or {}
    out: dict[str, list[str]] = {}
    for group, members in descriptor_groups.items():
        if swappable.get(group) is False:
            continue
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
                    available: list[str],
                    swappable: dict[str, bool] | None = None
                    ) -> tuple[dict[str, list[str]], dict]:
    """The alternatives to try for each descriptor, and a record of the choice."""
    twins = candidate_twins(twin_of or {}, available)
    groups = candidate_groups(descriptor_groups or {}, available, swappable)
    # A descriptor in a non-swappable block has no alternatives at all, whichever
    # source was asked for: a one-hot level's near-perfect anticorrelation with
    # its siblings would otherwise make them "twins".
    blocked = {m for g, members in (descriptor_groups or {}).items()
               if (swappable or {}).get(g) is False for m in members}
    if blocked:
        twins = {k: [x for x in v if x not in blocked]
                 for k, v in twins.items() if k not in blocked}
    if source == "descriptor_group":
        chosen = {f: list(groups.get(f, [])) for f in features}
    elif source == "both":
        chosen = {f: list(dict.fromkeys(list(twins.get(f, []))
                                        + list(groups.get(f, []))))
                  for f in features}
    else:
        source = "correlated_twins"
        chosen = {f: list(twins.get(f, [])) for f in features}
    # How much pruning happened *anywhere*, against how much of it is reachable
    # from this model's own descriptors. The two are quite different numbers and
    # conflating them gave the wrong diagnosis - see below.
    n_pruned_total = len([d for d in (twin_of or {}) if d in set(available)])
    n_keepers = len(twins)
    record = {
        "swap_source": source,
        "n_candidates": {f: len(v) for f, v in chosen.items()},
        "n_candidates_total": sum(len(v) for v in chosen.values()),
        # both counts, always, so the cost of the choice is visible
        "n_if_correlated_twins": sum(len(twins.get(f, [])) for f in features),
        "n_if_descriptor_group": sum(len(groups.get(f, [])) for f in features),
        "n_pruned_with_a_twin_recorded": n_pruned_total,
        "n_descriptors_with_a_pruned_twin": n_keepers,
    }
    if source == "correlated_twins" and not record["n_candidates_total"]:
        # Two quite different causes, and the note used to give the first one
        # regardless. Measured on a real run: the recipe had pruned 340 columns
        # and 94 of the 172 survivors had a twin, but the selector chose two
        # descriptors and neither was the survivor of a correlated pair - so the
        # message blamed a recipe that prunes nothing, which was simply false.
        n_group = record["n_if_descriptor_group"]
        elsewhere = (f" {n_group} alternative(s) are available from the declared "
                     f"descriptor groups - switch the swap source to reach them."
                     if n_group else "")
        if not n_pruned_total:
            record["nothing_to_swap_because"] = "nothing was pruned"
            record["note"] = (
                "Nothing to swap: no descriptor was pruned for correlating with "
                "another anywhere in this run, so there is no discarded twin to "
                "recover. A recipe that prunes nothing - 'Minimal' - and no "
                "unsupervised first pass leaves this search with no candidates. "
                "Use 'Standard' or 'Strict pruning', or turn the first pass on."
                + elsewhere)
        else:
            record["nothing_to_swap_because"] = "this model's descriptors have no twin"
            record["note"] = (
                f"Nothing to swap, but not because nothing was pruned: "
                f"{n_pruned_total} descriptor(s) were dropped as near-duplicates "
                f"and {n_keepers} of the survivors have a twin to put back. None "
                f"of this model's {len(features)} descriptor(s) is one of them - "
                f"they were never the survivor of a correlated pair, so there is "
                f"no reading of the same property to substitute. That is a "
                f"property of the descriptors this model chose, not of the "
                f"preprocessing recipe." + elsewhere)
    return chosen, record


def refine_model(result: dict, X_all: pd.DataFrame, ytr: np.ndarray,
                 train_idx: np.ndarray, test_idx: np.ndarray,
                 yte: np.ndarray | None, descriptor_groups: dict[str, list[str]],
                 n_folds: int = 5, seed: int = 0, max_rounds: int = 3,
                 min_gain: float | None = None, groups_cv=None, prepare=None,
                 swap_source: str = "correlated_twins",
                 twin_of: dict[str, str] | None = None,
                 n_repeats: int = 1, metric: str = "rmse",
                 swappable: dict[str, bool] | None = None) -> dict:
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

    # Which number a swap has to improve. The training rows are fixed throughout
    # this search, so SST and n are fixed, so RMSE and R2 are both monotone in
    # SSE and accept *exactly* the same swaps - verified. MAE does not. The
    # metric is threaded through anyway so the record names the criterion the run
    # asked for rather than one it happened to share an ordering with.
    metric = metric if metric in ("r2", "rmse", "mae") else "rmse"
    field = {"r2": "cv_r2", "rmse": "cv_rmse", "mae": "cv_mae"}[metric]
    lower_better = metric != "r2"

    Xtr_all = X_all.iloc[train_idx]
    best = result.get(field)
    if best is None:
        return {**result, "refinement": {
            "performed": False,
            "reason": f"no cross-validated {metric.upper()} to improve on"}}

    trials: list[dict] = []
    history: list[dict] = []
    A_full = Xtr_all.to_numpy(float)
    col_pos = {c: i for i, c in enumerate(Xtr_all.columns)}

    # Recomputed each round: after a swap the model holds a different descriptor,
    # whose own twins are a different set.
    blocked_features = {m for g, members in (descriptor_groups or {}).items()
                        if (swappable or {}).get(g) is False for m in members}

    def alternatives(features: list[str]) -> tuple[dict[str, list[str]], dict]:
        return swap_candidates(swap_source, features, descriptor_groups,
                               twin_of, list(X_all.columns), swappable)

    groups, source_record = alternatives(current)

    def cv_metric(cols: list[str]) -> float | None:
        """The swap criterion, on the same repeated protocol as the leaderboard.

        One fold assignment is not a usable criterion here: on 13 ligands its
        own noise is about 0.17 of R2, so a swap accepted for a gain of 0.005 was
        being accepted for nothing. Averaging over `n_repeats` assignments divides
        that noise by sqrt(n) and `min_gain` is set from the measured spread.
        """
        A = A_full[:, [col_pos[c] for c in cols]]
        rep = modeling.cv_scores(model_key, hp, A, ytr, n_folds, seed, groups_cv,
                                 None, n_repeats)
        v = rep.get(metric)
        return None if v is None else round(float(v), 4)

    # How noisy is the criterion? Measure it on the starting model, then require a
    # gain larger than that noise. A flat 0.005 was smaller than it by 30x.
    baseline = modeling.cv_scores(model_key, hp,
                                  A_full[:, [col_pos[c] for c in current]],
                                  ytr, n_folds, seed, groups_cv, None,
                                  max(3, n_repeats))
    noise = float(baseline.get(f"{metric}_std") or 0.0)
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
                v = cv_metric(trial)
                # `delta` is signed so that positive is always an improvement,
                # whichever direction the metric runs in.
                trials.append({"round": rnd + 1, "out": feat, "in": alt,
                               "score": v, "cv_r2": v if metric == "r2" else None,
                               "delta": None if v is None else round(
                                   (best - v) if lower_better else (v - best), 4)})
                gained = v is not None and (
                    v < best - min_gain if lower_better else v > best + min_gain)
                if gained:
                    history.append({"round": rnd + 1, "replaced": feat,
                                    "with": alt, "score_before": best,
                                    "score_after": v, "metric": metric})
                    current, best, improved = trial, v, True
                    break
            if improved:
                break
        if not improved:
            break

    refinement = {
        "performed": True,
        **source_record,
        "n_skipped_same_encoding_block": len(
            [f for f in result["features"] if f in blocked_features]),
        "n_trials": len(trials),
        "n_swaps_accepted": len(history),
        "swaps": history,
        "metric": metric,
        # Best first under whichever direction the metric runs.
        "trials": sorted([t for t in trials if t["score"] is not None],
                         key=lambda t: (t["score"] if lower_better
                                        else -t["score"]))[:50],
        "min_gain_required": round(float(min_gain), 4),
        "criterion_noise_std": round(noise, 4),
        "criterion_n_repeats": n_repeats,
        "min_gain_reason": (
            f"{min_gain:.4f} = the standard error of the {metric.upper()} over "
            f"{n_repeats} fold assignments (sd {noise:.3f}). A swap has to beat "
            f"the noise in its own measurement, and the old flat 0.005 did not."),
        "score_before": result.get(field),
        "score_after": best,
        # Kept under the old names too, because saved models and old run folders
        # read them; they are None when the run did not rank by R2.
        "cv_r2_before": result.get("cv_r2") if metric == "r2" else None,
        "cv_r2_after": best if metric == "r2" else None,
        "cv_r2_after_is_an_optimum": True,
        "caveat": f"score_after is the best of many descriptor combinations "
                  f"scored by cross-validated {metric.upper()}, so it is biased "
                  f"in the favourable direction. Use the hold-out and the "
                  f"y-randomisation p-value to judge this model.",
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
                              "cv_r2": result.get("cv_r2"),
                              "score": result.get(field), "metric": metric}
    return refined
