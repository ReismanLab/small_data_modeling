"""How long will this take? Measured, not guessed.

One real fit per selected model family on the real data, then multiplied by
the number of fits the chosen plan implies.
"""
from __future__ import annotations

import os
import time

import numpy as np

from . import modeling


def n_kept(spec: dict) -> int:
    """How many models are carried into refinement and validation.

    Per-workflow keeping multiplies this by the number of workflows, and
    refinement is by far the most expensive stage per model, so getting this
    wrong understates the whole run by that factor.
    """
    n_best = int(spec.get("n_best", 10))
    n_wf = max(1, len(spec.get("workflows") or []))
    if str(spec.get("n_best_scope") or "per_workflow") == "per_workflow":
        return n_best * n_wf
    return n_best


def swap_trials(spec: dict, descriptor_groups: dict | None,
                n_features_guess: int,
                twin_counts: list[int] | None = None) -> int:
    """Swap trials per refined model — counted, not guessed.

    `refine.refine_model` tries every other member of a descriptor's group in its
    place, for each descriptor in the model, for up to `refine_rounds` rounds. So
    the cost is set by the *size of the groups*, and BUNNY's are large: 348
    steric descriptors in one group means one steric descriptor in the model
    costs 347 cross-validations per round. The old estimate assumed a flat 25 and
    was therefore out by more than an order of magnitude — which is how a run
    advertised as minutes turned into hours.

    Greedy first-improvement means a round stops at its first accepted swap, so
    this is an upper bound; with few accepted swaps it is close to the truth.
    """
    rounds = max(1, int(spec.get("refine_rounds", 3)))
    source = str(spec.get("swap_source") or "correlated_twins")
    k = max(1, int(n_features_guess))

    # By pruned near-duplicate: the count is a property of the correlation
    # structure, not of the declared groups, so the caller measures it and passes
    # the per-keeper counts. Pessimistic in the same way - assume the model's
    # descriptors are the ones with the most discarded twins.
    by_twin = 0
    if twin_counts:
        top = sorted(twin_counts, reverse=True)
        by_twin = rounds * sum(top[min(i, len(top) - 1)] for i in range(k))

    by_group = 0
    if descriptor_groups:
        sizes = sorted((len(v) for g, v in descriptor_groups.items()
                        if str(g).split("::")[-1] != "ungrouped"), reverse=True)
        if sizes:
            # The model's descriptors are unknown before the run; assume they land
            # in the largest groups, which is what selection by correlation tends
            # to do when one group holds two thirds of the library.
            by_group = rounds * sum(max(0, sizes[min(i, len(sizes) - 1)] - 1)
                                    for i in range(k))
    elif not twin_counts:
        return int(spec.get("refine_trials_estimate", 25)) * rounds

    if source == "descriptor_group":
        return int(by_group)
    if source == "both":
        return int(by_twin + by_group)
    return int(by_twin)


def cobra_fits(spec: dict, n_train_guess: int, n_ligands: int | None,
               folds: int) -> tuple[int, int]:
    """(fits per model, number of models) for the COBRA battery.

    Worth counting rather than waving at, because the battery now runs on **every
    kept model** by default and each test refits many times:

        leave_one_out        one fit per ligand
        y_scrambling         one cross-validation per cycle, plus the observed one
        bootstrap            two fits per cycle (held-out prediction, and the
                             training refit it reports the spread of)
        extrapolate          one
        optimisation_cycles  n_bags fits per repeat

    At COBRA's own default of 200 cycles that is well over a thousand fits per
    model. On a random forest at 620 ms a fit, one model is minutes and every kept
    model of a 24-workflow run is hours - which is exactly the shape of the
    failure this project already had with descriptor swapping, where a flat guess
    understated the real cost by a factor of fifty. So it is counted here and
    reported as its own stage.
    """
    if not spec.get("cobra"):
        return 0, 0
    kept = n_kept(spec)
    raw = spec.get("n_cobra", None)
    n_models = kept if raw in (None, "", "all") else min(kept, max(0, int(raw)))
    if not n_models:
        return 0, 0
    cycles = int(spec.get("cobra_cycles", 200))
    repeats = int(spec.get("cobra_cycle_repeats", 50))
    n_bags = 3                                  # cobra.optimisation_cycles default
    per_model = ((n_ligands or n_train_guess)   # leave_one_out
                 + (cycles + 1) * folds         # y_scrambling
                 + 2 * cycles                   # bootstrap
                 + 1                            # extrapolate
                 + repeats * n_bags)            # optimisation_cycles
    return int(per_model), int(n_models)


def selection_calls(spec: dict, folds: int, repeats: int) -> dict:
    """How many times the descriptor selection runs, per method.

    For every selector but one this is not worth counting - forward-BIC costs 5 ms
    and the whole selection stage of a 24-workflow run was under a second. The
    bidirectional stepwise search is 86x that on the same data, because it scores
    thousands of candidate subsets by leave-one-out Q2, and it is called from two
    places that multiply:

        the nested cross-validation   once per fold per workflow (memoised, so
                                      once per fold and not once per candidate)
        y-randomisation               once per permutation per validated model,
                                      which is the whole point of that test

    Left unpriced, a run whose estimate said two seconds took minutes - the same
    failure this project already recorded for descriptor swapping, in the same
    place, for the same reason.
    """
    n_wf = max(1, len(spec.get("workflows") or []))
    per_fold = folds * repeats * n_wf
    perms = (int(spec.get("n_permutations", 50))
             * min(n_kept(spec), int(spec.get("n_validated", 5)))
             if spec.get("validate", True) else 0)
    methods = sorted({w.get("selection") for w in (spec.get("workflows") or [])
                      if w.get("selection")})
    return {"per_fold": per_fold, "for_permutations": perms,
            "total": per_fold + perms, "methods": methods}


def measure_selection_cost(methods: list[str], X, y) -> dict:
    """Seconds for one selection call of each method, timed on this data.

    Timed on the matrix as it will be *after* preprocessing where the caller can
    supply that, because the cost of the stepwise search grows with the square of
    the descriptor count - timing it on all 512 columns of BUNNY when the recipe
    keeps 90 would overstate it by more than an order of magnitude.
    """
    from . import workflows
    cost = {}
    for m in methods:
        try:
            workflows.select_features(m, {}, X, y)      # warm-up, not timed
            t0 = time.perf_counter()
            workflows.select_features(m, {}, X, y)
            cost[m] = max(time.perf_counter() - t0, 1e-6)
        except Exception:
            cost[m] = 0.01
    return cost


def count_fits(spec: dict, n_train_guess: int,
               descriptor_groups: dict | None = None,
               n_features_guess: int | None = None,
               twin_counts: list[int] | None = None,
               n_ligands: int | None = None) -> dict:
    # The protocol is resolved the same way the run resolves it, or the estimate
    # describes a different computation: leave-one-ligand-out on 13 ligands is 13
    # fits once, where 5-fold averaged over 5 assignments is 25.
    folds, repeats, cv_reason = modeling.choose_cv(
        n_ligands or n_train_guess, spec.get("cv_folds"))
    if spec.get("cv_repeats") not in (None, "", "auto"):
        repeats = max(1, int(spec["cv_repeats"]))
    per_cv = folds * repeats

    n_wf = max(1, len(spec.get("workflows") or []))
    per_model = {}
    for m in spec.get("models") or modeling.default_models():
        settings = len(modeling.grid_for(m, n_train_guess, None, folds))
        per_model[m] = settings * (per_cv + 1) * n_wf

    search = sum(per_model.values())
    kept = n_kept(spec)
    n_feat = n_features_guess or max(1, n_train_guess // 3)
    trials = swap_trials(spec, descriptor_groups, n_feat, twin_counts)
    refine = trials * per_cv * kept if spec.get("refine", True) else 0
    perms = int(spec.get("n_permutations", 50)) * per_cv * \
        min(kept, int(spec.get("n_validated", 5))) if spec.get("validate", True) else 0
    cobra_per_model, n_cobra_models = cobra_fits(spec, n_train_guess, n_ligands,
                                                 folds)
    cobra_total = cobra_per_model * n_cobra_models

    sel_calls = selection_calls(spec, folds, repeats)
    return {"search": search, "refinement": refine, "permutations": perms,
            "selection_calls": sel_calls,
            "cobra": cobra_total,
            "cobra_fits_per_model": cobra_per_model,
            "n_models_with_cobra": n_cobra_models,
            "total": search + refine + perms + cobra_total,
            "per_model": per_model,
            "n_workflows": n_wf, "cv_folds": folds, "cv_repeats": repeats,
            "fits_per_cross_validation": per_cv,
            "cv_reason": cv_reason,
            "leave_one_ligand_out": folds >= (n_ligands or n_train_guess),
            "n_models_kept": kept,
            "swap_trials_per_model": trials,
            "swap_source": str(spec.get("swap_source") or "correlated_twins"),
            "swap_trials_if_descriptor_group": swap_trials(
                {**spec, "swap_source": "descriptor_group"},
                descriptor_groups, n_feat, twin_counts),
            "n_descriptors_per_model_assumed": n_feat}


def measure_unit_cost(models: list[str], X: np.ndarray, y: np.ndarray,
                      n_folds: int = 5, repeats: int = 5) -> dict:
    """Seconds for one fit of each family, timed on this dataset.

    The first fit of the run pays for importing scikit-learn and scipy — around
    0.9 s on this machine — and whichever family happened to be measured first
    was charged the whole thing. OLS came out as the most expensive model in the
    app by a factor of three thousand, and since the refinement estimate is
    scaled by the slowest family, that alone inflated a whole run's estimate.
    So: one discarded fit to warm the imports, then the median of several.
    """
    cost = {}
    n_features = X.shape[1] if getattr(X, "ndim", 1) > 1 else 1
    for m in models:
        grid = modeling.grid_for(m, len(y), n_features, n_folds)
        hp = grid[len(grid) // 2]
        try:
            modeling.build(m, hp).fit(X, y)          # warm-up, not timed
            times = []
            for _ in range(max(1, repeats)):
                t0 = time.perf_counter()
                modeling.build(m, hp).fit(X, y)
                times.append(time.perf_counter() - t0)
            cost[m] = max(float(np.median(times)), 1e-5)
        except Exception:
            cost[m] = 0.05
    return cost


def estimate(spec: dict, X, y, descriptor_groups: dict | None = None,
             n_features_guess: int | None = None,
             twin_counts: list[int] | None = None,
             n_ligands: int | None = None,
             selection_matrix=None) -> dict:
    """Full estimate with a per-family breakdown."""
    models = spec.get("models") or modeling.default_models()
    A = np.asarray(X, float)
    counts = count_fits(spec, len(y), descriptor_groups, n_features_guess,
                        twin_counts, n_ligands)
    # Every fit in the run happens on the *selected* descriptors, not on the whole
    # library, so timing one on 512 columns overstates the tree and kernel
    # families badly. Time it on the width a model will actually have.
    n_feat = min(int(counts["n_descriptors_per_model_assumed"]), A.shape[1]) \
        if A.ndim > 1 and A.shape[1] else 1
    unit = measure_unit_cost(models, A[:, :n_feat] if A.ndim > 1 else A,
                             np.asarray(y, float), int(counts["cv_folds"]))

    avg_unit = float(np.mean(list(unit.values()))) if unit else 0.05
    search_s = sum(counts["per_model"].get(m, 0) * unit.get(m, avg_unit) for m in models)
    # Refinement and validation run on the *kept* models, and the slowest family
    # usually wins the leaderboard, so the average across families understates
    # them. The worst-case unit cost is the honest one to quote here.
    kept_unit = max(unit.values()) if unit else avg_unit
    refine_s = counts["refinement"] * kept_unit
    perm_s = counts["permutations"] * kept_unit
    cobra_s = counts.get("cobra", 0) * kept_unit

    # Descriptor selection, priced separately from the fits. For every selector
    # but the stepwise MVLR search this rounds to nothing; for that one it is
    # frequently the largest term, so it cannot be folded into the fit count.
    sel = counts["selection_calls"]
    sel_unit, sel_s = {}, 0.0
    if selection_matrix is not None and sel["methods"]:
        sel_unit = measure_selection_cost(sel["methods"], selection_matrix,
                                          np.asarray(y, float))
        slowest = max(sel_unit.values()) if sel_unit else 0.0
        sel_s = sel["total"] * slowest
    other_s = refine_s + perm_s + cobra_s + sel_s

    dominant = max((("model search", search_s), ("descriptor swapping", refine_s),
                    ("y-randomisation", perm_s), ("the COBRA battery", cobra_s),
                    ("descriptor selection", sel_s)),
                   key=lambda kv: kv[1])[0]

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
            "refinement_s": round(refine_s * parallel_factor, 1),
            "validation_s": round(perm_s * parallel_factor, 1),
            "cobra_s": round(cobra_s * parallel_factor, 1),
            "selection_s": round(sel_s * parallel_factor, 1),
            "refinement_and_validation_s": round(other_s * parallel_factor, 1),
        },
        "selection": {
            "calls": sel["total"],
            "per_fold": sel["per_fold"],
            "for_permutations": sel["for_permutations"],
            "seconds_per_call": {k: round(v, 4) for k, v in sel_unit.items()},
            "measured_on_descriptors": (int(selection_matrix.shape[1])
                                        if selection_matrix is not None else None),
            "note": "Timed after preprocessing, which is the width the selector "
                    "actually sees. Every selector here costs milliseconds except "
                    "the bidirectional stepwise search, whose cost grows with the "
                    "square of the descriptor count.",
        },
        "cobra": {
            "n_models": counts.get("n_models_with_cobra", 0),
            "fits_per_model": counts.get("cobra_fits_per_model", 0),
            "seconds_per_model": round(
                counts.get("cobra_fits_per_model", 0) * kept_unit
                * parallel_factor, 1),
            "note": "Every kept model by default. Set 'Models to characterise' to "
                    "0 to skip it during the run and start it per model from the "
                    "results table instead, which is where it earns its cost.",
        },
        "dominant_stage": dominant,
        "cpu_count": os.cpu_count(),
        "assumed_parallelism": min(workers, 4),
        "advice": advice(total, counts["total"], dominant),
        "note": f"Timed on this dataset with this machine, on {n_feat} descriptor(s) "
                f"— the width a selected model will have. Cluster execution is not "
                f"configured in this build; the estimate is for your laptop.",
    }


def human(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} seconds"
    if seconds < 5400:
        return f"{seconds / 60:.0f} minutes"
    return f"{seconds / 3600:.1f} hours"


def advice(seconds: float, n_fits: int, dominant: str = "") -> str:
    # Naming the dominant stage matters more than the number: the three stages
    # have completely different dials, and "fewer workflows" does nothing to a
    # run that is 99% descriptor swapping.
    lever = {
        "descriptor swapping": "Descriptor swapping dominates: it tries every "
            "other member of each descriptor's group, and BUNNY's steric group "
            "alone has 348 members. Keep fewer models, or turn refinement off.",
        "y-randomisation": "The permutation test dominates: it redoes the whole "
            "selection on a shuffled outcome, once per permutation. Fewer "
            "permutations, or fewer models tested, is the dial.",
        "model search": "The model search dominates: fewer workflows, or fewer "
            "model families, is the dial.",
        "descriptor selection": "Descriptor selection dominates, which only "
            "happens with the bidirectional stepwise search: it scores thousands "
            "of candidate subsets by leave-one-out Q2, once per fold and once per "
            "y-randomisation permutation. Prune the descriptor table with the "
            "first pass - the cost grows with the square of the descriptor count - "
            "or use fewer permutations.",
        "the COBRA battery": "The COBRA battery dominates: it runs on every kept "
            "model by default, and each one costs over a thousand fits at 200 "
            "cycles. Set the number of models to characterise to 0 and run the "
            "battery from the results table for just the models you are choosing "
            "between - or keep fewer models, or lower the cycle count.",
    }.get(dominant, "")
    if seconds < 60:
        return "Quick - run it now."
    if seconds < 900:
        return "A few minutes. Fine to run on this machine. " + lever
    if seconds < 3600:
        return "Under an hour, but keep the laptop awake. " + lever
    return (f"{n_fits:,} model fits is a lot for a laptop - consider running it "
            f"overnight. ") + lever
