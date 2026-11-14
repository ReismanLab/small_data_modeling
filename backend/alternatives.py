"""What else could have stood in this descriptor's place.

A finished model names four or five descriptors. The question a chemist asks of
it next is not "is it significant" but **"what about the one measured at 3.0 Å
instead, or the NBO charge rather than the NPA one - would the model be worse?"**
Preprocessing has usually already thrown those away *for being near-duplicates*,
so they are invisible on the model card although they are the readings the
chemist can most easily act on.

`refine.py` searches exactly this space during a run, but it searches it
greedily, keeps only what improved, and reports the trials as a flat list of
deltas. This module answers the question directly and afterwards: for one kept
model, for each of its descriptors, the alternatives correlated with it, and the
model you would have if you swapped each one in.

Three things it does deliberately.

**Correlation is measured on the training rows of the matrix the model was
fitted on**, the same rows and the same preprocessing as `collinearity.py`, never
on `artifacts/descriptor_matrix.csv`. Pooling the hold-out rows into the
correlation is a different measurement, and the hold-out outcome must not
influence which alternatives are offered.

**Two sources, flagged per candidate rather than conflated.** A `pruned_twin` is
a descriptor this run's preprocessing dropped *because* it duplicated this one -
the substitution `refine.py` makes, and the one with a chain of custody. A
`correlated` candidate is any other column in the pool above `min_r`, which is
what the question literally asks and is a superset: a descriptor can correlate at
0.97 and still have survived pruning on its own account. Both are offered; which
it is, is on the row.

**Nothing is written back and nothing is chosen.** This is a read-only
exploration - it does not touch `results.json`, does not re-rank, and does not
declare a winner. The reason is the same winner's curse that makes
`refinement.cv_r2_after` an optimum rather than an estimate: scoring twenty swaps
and reporting the best of them is a search, and its maximum is biased upward by
construction. A swap worth adopting should be re-run as a model in its own right
and judged on the hold-out and the permutation test. `delta_beyond_noise` marks
the rows where the difference is even larger than the criterion's own spread
across fold assignments, which most of them are not.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import modeling, workflows

# Only descriptors at least this correlated with the one they would replace are
# offered. Below it the swap is not "another reading of the same property", it is
# a different descriptor - which is a different question, and the one feature
# selection already answered.
DEFAULT_MIN_R = 0.8

# Per descriptor. Each candidate costs a full cross-validation, and a random
# forest is ~620 ms a fit, so an uncapped list over five descriptors is minutes
# rather than seconds. The count omitted is reported.
DEFAULT_MAX_CANDIDATES = 10

_FIELD = {"r2": "cv_r2", "rmse": "cv_rmse", "mae": "cv_mae"}


def _correlations(pool: pd.DataFrame, target: str) -> dict[str, float]:
    """|r| of every pool column with `target`, over the rows given.

    A constant column has no correlation - not a correlation of zero - so it is
    left out rather than reported at 0.0 and ranked last, which would read as a
    measurement.
    """
    A = pool.to_numpy(float)
    sd = A.std(axis=0)
    ok = sd > 1e-12
    if not ok.any() or target not in pool.columns:
        return {}
    j = list(pool.columns).index(target)
    if not ok[j]:
        return {}
    Z = (A - A.mean(axis=0)) / np.where(ok, sd, 1.0)
    n = A.shape[0]
    r = (Z * Z[:, [j]]).sum(axis=0) / n
    return {c: float(r[i]) for i, c in enumerate(pool.columns) if ok[i]}


def candidates(pool_tr: pd.DataFrame, feats: list[str],
               twin_of: dict[str, str] | None = None,
               blocked: set[str] | None = None,
               min_r: float = DEFAULT_MIN_R,
               max_candidates: int = DEFAULT_MAX_CANDIDATES,
               only: str | None = None) -> list[dict]:
    """Per model descriptor, the alternatives correlated with it.

    Pure: `pool_tr` is already restricted to the training rows, so there is no
    way for a hold-out row to reach the correlation from here. Separated from
    `for_model` because the part worth testing is this one - which descriptors are
    offered, and under what label - and `for_model` needs a run folder on disk.
    """
    twin_of = twin_of or {}
    blocked = blocked or set()
    out = []
    for f in ([only] if only else feats):
        rs = _correlations(pool_tr, f)
        cands = []
        for c, r in rs.items():
            # A descriptor already in the model is not an alternative to another
            # of its own descriptors; a one-hot level's siblings sit at r = -1 and
            # would top this list, while swapping between them is a sign flip
            # rather than another reading of a property.
            if c == f or c in feats or c in blocked:
                continue
            if abs(r) < min_r:
                continue
            cands.append({
                "descriptor": c,
                "label": c.split("::")[-1],
                "r": round(r, 4),
                "abs_r": round(abs(r), 4),
                "r2": round(r * r, 4),
                # Why it is on the list. A pruned twin has a chain of custody -
                # this run threw it away on this descriptor's behalf - while a
                # merely correlated one survived pruning in its own right.
                "pruned_twin": twin_of.get(c) == f,
                "pruned_twin_of_another": c in twin_of and twin_of.get(c) != f,
            })
        cands.sort(key=lambda d: (not d["pruned_twin"], -d["abs_r"]))
        n_all = len(cands)
        kept = cands[:max_candidates]
        out.append({
            "descriptor": f,
            "label": f.split("::")[-1],
            "n_correlated": n_all,
            "n_pruned_twins": sum(1 for d in cands if d["pruned_twin"]),
            "n_omitted": n_all - len(kept),
            "omitted_note": (
                f"{n_all - len(kept)} further descriptor(s) correlate at "
                f"|r| >= {min_r} and are not shown; raise the limit to reach "
                f"them, at one cross-validation each."
                if n_all > len(kept) else None),
            "candidates": kept,
        })
    return out


def scoring_context(run_id: str, candidate_id: str) -> dict:
    """Everything needed to score a feature list exactly as this run scored it.

    Lifted out of `for_model` because three callers must agree to the last
    decimal: listing the one-at-a-time swaps, scoring a combination of several,
    and the adoption that turns a combination into a kept model. A second copy of
    "which folds, which seed, which rows" would not fail loudly - it would
    silently describe a different model from the one on the leaderboard, which is
    the failure `rebuild_model_matrix` exists to prevent.

    `fit(cols)` cross-validates on the training rows and scores the hold-out
    once, with `prepare=None`: the feature list is given, so there is no
    selection to nest inside the folds. That is the same protocol `refine.py`
    uses, which is what makes these numbers comparable with a refined model's.
    """
    from . import pipeline

    built = pipeline.rebuild_model_matrix(run_id, candidate_id)
    results, model, wf = built["results"], built["model"], built["workflow"]
    tr, te = built["train_index"], built["test_index"]
    feats = list(model["features"])

    # The pool is every column the run could have used, pruned twins included -
    # the same `Xp_aug` the permutation test searches. Restricted to the training
    # rows, for the correlation and for every fit below.
    pool = built["Xp_aug"]
    missing = [c for c in feats if c not in pool.columns]
    if missing:
        raise KeyError(
            f"Cannot rebuild {len(missing)} of this model's descriptors "
            f"({', '.join(c.split('::')[-1] for c in missing[:3])}), so the "
            f"alternatives would be measured against a different model from the "
            f"one that was scored.")
    pool_tr = pool.iloc[tr]

    # Which descriptors preprocessing dropped for duplicating which keeper. Both
    # maps, because whichever pass pruned at the tighter threshold is the one
    # holding the twins - the same merge `pipeline` does for refinement.
    twin_of = {**((results.get("prefilter") or {}).get("twin_of") or {}),
               **((wf.get("preprocessing") or {}).get("twin_of") or {})}

    # A one-hot level's siblings are not alternative readings of a property -
    # at two levels r = -1, so they would top this list while a "swap" between
    # them is a sign flip. Same rule, same source, as refinement's.
    prov = results.get("feature_provenance") or {}
    dgroups = prov.get("descriptor_groups") or {}
    swappable = prov.get("descriptor_groups_swappable") or {}
    blocked = {m for g, members in dgroups.items()
               if swappable.get(g) is False for m in members}

    spec = results.get("spec") or {}
    cv = results.get("cross_validation") or {}
    folds = int(cv.get("folds") or 5)
    repeats = max(1, int(cv.get("repeats") or 1))
    seed = int(spec.get("seed", 0))
    metric = str((results.get("keeping") or {}).get("metric")
                 or results.get("metric") or workflows.DEFAULT_METRIC)
    if metric not in _FIELD:
        metric = workflows.DEFAULT_METRIC
    field = _FIELD[metric]
    lower_better = metric != "r2"

    groups_cv = built["ligand_key"][tr]
    ytr = built["y"][tr]
    yte = built["y"][te] if len(te) else None

    def fit(cols: list[str]) -> dict:
        res = modeling.evaluate(
            model["model"], model["hyperparameters"],
            pool_tr[cols], ytr,
            pool.iloc[te][cols] if len(te) else None, yte,
            folds, seed, groups_cv, None, n_repeats=repeats)
        return {
            "cv_r2": res.get("cv_r2"), "cv_rmse": res.get("cv_rmse"),
            "cv_mae": res.get("cv_mae"),
            "score": res.get(field),
            "cv_r2_std": res.get("cv_r2_std"),
            "test_r2": res.get("test_r2"),
            "test_q2_external": ((res.get("test") or {}).get("q2_external")
                                 if res.get("test") else None),
            "coefficients": res.get("coefficients"),
        }

    def noise_for(cols: list[str]) -> tuple[float, float, str]:
        """How large a difference has to be before it is a difference at all.

        The same measurement refinement makes: the criterion's own spread over
        fold assignments, which on 13 ligands is about 0.17 of R2 - thirty times
        the 0.005 that used to count as an improvement.
        """
        rep = modeling.cv_scores(
            model["model"], model["hyperparameters"],
            pool_tr[cols].to_numpy(float), ytr, folds, seed, groups_cv, None,
            max(3, repeats))
        sd = float(rep.get(f"{metric}_std") or 0.0)
        gain = max(0.005, sd / max(1, repeats) ** 0.5)
        return sd, gain, (
            f"{gain:.4f} = the standard error of the {metric.upper()} over "
            f"{repeats} fold assignment(s) (sd {sd:.3f}). A difference smaller "
            f"than this is the noise in the measurement, not a better model.")

    return {
        "built": built, "results": results, "model": model, "workflow": wf,
        "features": feats, "pool": pool, "pool_tr": pool_tr,
        "train_index": tr, "test_index": te, "ytr": ytr, "yte": yte,
        "groups_cv": groups_cv, "twin_of": twin_of, "blocked": blocked,
        "spec": spec, "folds": folds, "repeats": repeats, "seed": seed,
        "metric": metric, "field": field, "lower_is_better": lower_better,
        "fit": fit, "noise_for": noise_for,
    }


def _resolve_replacements(ctx: dict, replacements: dict[str, str]) -> list[dict]:
    """Check a set of simultaneous substitutions and return them in model order.

    Every refusal names the cause and the fix, because the interface sends
    column keys and a typo here would otherwise surface as a KeyError from
    pandas three frames down.
    """
    feats, pool = ctx["features"], ctx["pool"]
    if not replacements:
        raise ValueError(
            "No replacement was given. Choose an alternative for at least one "
            "of this model's descriptors.")
    pairs = []
    for out_col, in_col in replacements.items():
        if out_col not in feats:
            raise KeyError(
                f"{out_col.split('::')[-1]} is not one of this model's "
                f"descriptors. It has "
                f"{', '.join(f.split('::')[-1] for f in feats)}.")
        if in_col not in pool.columns:
            raise KeyError(
                f"{in_col.split('::')[-1]} is not in this run's descriptor "
                f"pool, so the model cannot be rebuilt with it. Only the "
                f"{pool.shape[1]} columns this workflow kept, and the "
                f"near-duplicates it pruned, can be substituted in.")
        if in_col in feats and in_col not in replacements:
            raise ValueError(
                f"{in_col.split('::')[-1]} is already one of this model's "
                f"descriptors. Swapping it in for another would leave the model "
                f"with the same descriptor twice.")
        pairs.append({"out": out_col, "in": in_col,
                      "out_label": out_col.split("::")[-1],
                      "in_label": in_col.split("::")[-1]})
    new_feats = [replacements.get(f, f) for f in feats]
    if len(set(new_feats)) != len(new_feats):
        dupes = sorted({c.split("::")[-1] for c in new_feats
                        if new_feats.count(c) > 1})
        raise ValueError(
            f"These replacements would put the same descriptor in twice "
            f"({', '.join(dupes)}). Choose a different alternative for one of "
            f"them.")
    pairs.sort(key=lambda d: feats.index(d["out"]))
    return pairs


def combination(run_id: str, candidate_id: str,
                replacements: dict[str, str]) -> dict:
    """Score the model with several descriptors replaced *at once*.

    `for_model` moves one descriptor at a time, which answers "is this reading
    of that property better" and cannot answer "are these two better together".
    Two swaps that each look neutral alone can be worth having jointly, and two
    that each look like gains can overlap and be worth nothing - a one-at-a-time
    table cannot tell you which, because it never fits the combination.

    Nothing is written. This is the preview; `pipeline.adopt_descriptor_swap`
    is what turns a combination into a model of its own.
    """
    ctx = scoring_context(run_id, candidate_id)
    pairs = _resolve_replacements(ctx, replacements)
    feats = ctx["features"]
    new_feats = [replacements.get(f, f) for f in feats]
    metric, lower = ctx["metric"], ctx["lower_is_better"]

    base = ctx["fit"](feats)
    prop = ctx["fit"](new_feats)
    sd, min_gain, reason = ctx["noise_for"](feats)

    b, v = base["score"], prop["score"]
    delta = None if b is None or v is None else round(
        (b - v) if lower else (v - b), 4)

    # What each swap is worth on its own, on the same folds, so the joint figure
    # can be read against them. Two swaps worth +0.04 each that are worth +0.04
    # together are measuring the same thing twice, and that is only visible with
    # all three numbers side by side.
    for pr in pairs:
        one = ctx["fit"]([replacements[f] if f == pr["out"] else f
                          for f in feats])
        pr["cv_r2_alone"] = one["cv_r2"]
        pr["delta_alone"] = None if b is None or one["score"] is None else round(
            (b - one["score"]) if lower else (one["score"] - b), 4)

    return {
        "run_id": run_id,
        "candidate_id": candidate_id,
        "model": ctx["model"]["model"],
        "model_label": ctx["model"].get("model_label"),
        "metric": metric,
        "lower_is_better": lower,
        "replacements": pairs,
        "n_replaced": len(pairs),
        "features": feats,
        "proposed_features": new_feats,
        "current": {**base, "features": feats},
        "proposed": {**prop, "features": new_feats},
        "delta": delta,
        "better": bool(delta is not None and delta > 0),
        "criterion_noise_std": round(sd, 4),
        "min_gain_required": round(min_gain, 4),
        "min_gain_reason": reason,
        "delta_beyond_noise": bool(delta is not None and abs(delta) > min_gain),
        "n_train_rows": int(len(ctx["train_index"])),
        "n_test_rows": int(len(ctx["test_index"])),
        "caveat": (
            "Scored on the same folds, repeats and seed as the leaderboard, "
            "with the descriptors fixed - so this is the protocol a refined "
            "model is scored under, and the numbers are comparable with the "
            "table. It is a preview: nothing has been added to the run. If you "
            "chose this combination by reading the hold-out column of the "
            "alternatives table, the hold-out has already informed the choice "
            "and is no longer an independent check of it."),
    }


def for_model(run_id: str, candidate_id: str,
              descriptor: str | None = None,
              min_r: float = DEFAULT_MIN_R,
              max_candidates: int = DEFAULT_MAX_CANDIDATES,
              score: bool = True) -> dict:
    """The correlated alternatives to one kept model's descriptors, scored.

    `descriptor` restricts the work to one of the model's descriptors; with it
    absent every one is covered. `score=False` lists the candidates and their
    correlations without fitting anything, which is instant and is what the
    interface asks for first.
    """
    ctx = scoring_context(run_id, candidate_id)
    model, feats = ctx["model"], ctx["features"]
    pool, pool_tr = ctx["pool"], ctx["pool_tr"]
    metric, lower_better = ctx["metric"], ctx["lower_is_better"]

    if descriptor is not None and descriptor not in feats:
        raise KeyError(
            f"{descriptor.split('::')[-1]} is not one of this model's "
            f"descriptors. It has {', '.join(f.split('::')[-1] for f in feats)}.")

    out: dict = {
        "run_id": run_id,
        "candidate_id": candidate_id,
        "model": model["model"],
        "model_label": model.get("model_label"),
        "features": feats,
        "metric": metric,
        "lower_is_better": lower_better,
        "min_r": float(min_r),
        "max_candidates_per_descriptor": int(max_candidates),
        "n_pool_columns": int(pool.shape[1]),
        "n_train_rows": int(len(ctx["train_index"])),
        "scored": bool(score),
        "measured_on": ("the training rows of the matrix this model was fitted "
                        "on, after this workflow's preprocessing"),
    }

    # ---- the candidates, which costs nothing ------------------------------ #
    per_descriptor = candidates(pool_tr, feats, ctx["twin_of"], ctx["blocked"],
                                min_r, max_candidates, descriptor)
    out["descriptors"] = per_descriptor
    out["n_candidates_total"] = sum(len(d["candidates"]) for d in per_descriptor)
    _annotate_spread(run_id, per_descriptor)

    if not score or not out["n_candidates_total"]:
        if not out["n_candidates_total"]:
            out["note"] = (
                f"No other descriptor in the pool correlates with "
                f"{'this one' if descriptor else 'any of these'} at |r| >= "
                f"{min_r}. These descriptors have no near-duplicate to stand in "
                f"for them - lower the limit to see looser alternatives, which "
                f"are a different question: a swap below about 0.8 is a "
                f"different descriptor, not another reading of the same one.")
        return out

    # ---- the current model, on the same protocol --------------------------- #
    # Scored here rather than read off `results.json` so that the baseline and
    # every swap come from one set of fits. The stored figure was produced the
    # same way, but a comparison of two numbers computed by different routes is
    # how a difference of 0.005 becomes a finding.
    base = ctx["fit"](feats)
    best = base["score"]
    out["current"] = {**base, "features": feats}

    noise, min_gain, reason = ctx["noise_for"](feats)
    out["criterion_noise_std"] = round(noise, 4)
    out["min_gain_required"] = round(min_gain, 4)
    out["min_gain_reason"] = reason

    # ---- one fit per candidate --------------------------------------------- #
    for d in per_descriptor:
        pos = feats.index(d["descriptor"])
        for cand in d["candidates"]:
            cols = list(feats)
            cols[pos] = cand["descriptor"]
            try:
                res = ctx["fit"](cols)
            except Exception as exc:                      # noqa: BLE001
                cand["error"] = f"{type(exc).__name__}: {exc}"
                continue
            v = res["score"]
            cand.update(res)
            cand["delta"] = None if v is None or best is None else round(
                (best - v) if lower_better else (v - best), 4)
            cand["delta_test_r2"] = (
                None if res["test_r2"] is None or base["test_r2"] is None
                else round(res["test_r2"] - base["test_r2"], 4))
            cand["better"] = bool(cand["delta"] is not None and cand["delta"] > 0)
            cand["delta_beyond_noise"] = bool(
                cand["delta"] is not None and abs(cand["delta"]) > min_gain)
        d["candidates"].sort(
            key=lambda c: (c.get("delta") is None, -(c.get("delta") or 0.0)))

    scored = [c for d in per_descriptor for c in d["candidates"]
              if c.get("delta") is not None]
    better = [c for c in scored if c["better"]]
    beyond = [c for c in better if c["delta_beyond_noise"]]
    out["n_scored"] = len(scored)
    out["n_better"] = len(better)
    out["n_better_beyond_noise"] = len(beyond)
    out["caveat"] = (
        f"Each row is the model with one descriptor replaced, scored on the same "
        f"folds as the leaderboard. {len(scored)} swap(s) were scored and "
        f"{len(better)} improved the cross-validated {metric.upper()}, "
        f"{len(beyond)} of them by more than the criterion's own noise. Reading "
        f"the best of {len(scored)} is a search, and its maximum is biased "
        f"upward exactly as refinement's is - a swap worth adopting should be "
        f"re-run as a model in its own right and judged on the hold-out and the "
        f"permutation test.")
    return out


def _annotate_spread(run_id: str, per_descriptor: list[dict]) -> None:
    """Mark each descriptor and each alternative with its conformer-spread band.

    This is the column that decides a swap. Two descriptors correlated at 0.97
    are, by the correlation alone, interchangeable readings of one property -
    but if one is condensed from an ensemble whose conformers scatter further
    than the molecules do and the other is not, they are not interchangeable at
    all, and the cross-validated delta between them is a difference between a
    measurement and a coin. The band is shown beside |r| for exactly that
    reason.

    Mutates in place and never raises: most descriptor databases ship condensed
    values with no per-conformer table behind them, so "unavailable" is the
    ordinary case rather than a failure, and the alternatives table must not
    depend on a library having geometries connected.
    """
    from . import descriptor_spread as spread
    from .paths import RUNS_DIR
    names_wanted: list[str] = []
    for d in per_descriptor:
        names_wanted.append(d["descriptor"])
        names_wanted.extend(c["descriptor"] for c in d["candidates"])
    if not names_wanted:
        return
    try:
        mols = spread.molecules_of_run(RUNS_DIR / run_id)
        flags = spread.flags_for(sorted(set(names_wanted)), mols)
    except Exception:                                    # noqa: BLE001
        return
    for d in per_descriptor:
        d["spread"] = flags.get(d["descriptor"])
        for c in d["candidates"]:
            c["spread"] = flags.get(c["descriptor"])
