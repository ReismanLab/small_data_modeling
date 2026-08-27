"""The orchestrator: descriptors -> workflows -> models -> refinement -> verdict.

Everything a run produces lands in data/runs/<run_id>/:

    manifest.json    every step, its parameters, its input and output hashes
    results.json     leaderboard, kept models, verdicts
    progress.json    live status while it runs
    artifacts/       the actual matrices and split indices, for later inspection

Because each stage is cached by content, re-running with one changed setting
recomputes only what actually changed.
"""
from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import (cache, cobra, features, modeling, prefilter, refine,
               validity, workflows)
from .paths import RUNS_DIR
from .provenance import (Manifest, content_hash, frame_hash, new_id,
                         to_jsonable, utc_now)

DEFAULT_SPEC = {
    "outcome": "ee",
    "feature_sets": [],
    "drop_incomplete": True,
    "workflows": None,          # None -> workflows.default_workflows()
    "models": None,             # None -> modeling.default_models()
    # None / "auto" lets modeling.choose_cv decide from the ligand count: below 26
    # ligands the fold assignment matters more than the signal, so it uses
    # leave-one-ligand-out, which is unique and has nothing to average over.
    "cv_folds": None,
    # The train/validation split is repeated over several fold assignments and
    # averaged. It is deliberately NOT tuned: choosing the assignment that scores
    # best is how an optimistic estimate is made, and on 13 ligands the choice was
    # worth 1.2 of R2. Repeats remove the arbitrary choice and report the spread.
    "cv_repeats": None,
    "seed": 0,
    "n_best": 10,
    # "per_workflow" keeps the best n of each split/preprocessing/selection
    # combination, so a good model cannot be crowded off the list by a whole
    # leaderboard from one lucky workflow. "overall" keeps the best n of the run.
    "n_best_scope": "per_workflow",
    "refine": True,
    # "correlated_twins" (default) swaps in only what preprocessing dropped for
    # duplicating this descriptor; "descriptor_group" is the old, much wider and
    # much slower search over the declared group; "both" is the union.
    "swap_source": "correlated_twins",
    "refine_rounds": 3,
    # None or {} = off. {"min_variance": 1e-4, "max_correlation": 0.95} to run it.
    "prefilter": None,
    # COBRA's battery on the validated models: extrapolation to the best few and
    # a simulated optimisation campaign, which no other test here covers.
    "cobra": True,
    "cobra_cycles": 200,
    "cobra_cycle_repeats": 50,
    "validate": True,
    "n_validated": 5,
    "n_permutations": 50,
    "thresholds": {},
    "use_cache": True,
}


def selection_pool(method: str, Xp: pd.DataFrame, Xp_aug: pd.DataFrame):
    """Which descriptors a selector may choose from.

    The chemist's choice is the one selector that sees the *augmented* matrix -
    the preprocessed columns plus the near-duplicates that were pruned. Every
    other selector must see only `Xp`: letting `correlation_top_k` rummage through
    the twins would simply undo the pruning, and on BUNNY would hand back the 323
    near-duplicates the recipe had just removed.

    An explicit pick of a discarded twin is a different thing entirely - it is the
    hypothesis "this other reading of the same property is the better variable",
    which is exactly what the descriptor picker invites. Refusing to serve it would
    make that offer a lie.
    """
    return Xp_aug if method == "manual" else Xp


def _score(candidate: dict) -> float:
    """Sort key: higher cross-validated R2 first, unscorable models last.

    Written out rather than `-(cv_r2 or -9)` because a genuine R2 of exactly
    zero is falsy, and would otherwise sort below every negative one.
    """
    r2 = candidate.get("cv_r2")
    return 9.0 if r2 is None else -float(r2)


def _match_selection_size(method: str, params: dict, n_features: int) -> dict:
    """Give the permutation test the same descriptor budget as the real model."""
    base = dict(params or {})
    allowed = workflows.SELECTORS[method]["params"]
    if "k" in allowed:
        base["k"] = n_features
    elif "max_features" in allowed:
        base["max_features"] = n_features
    return base


# --------------------------------------------------------------------------- #
def new_run_dir(run_id: str) -> Path:
    d = RUNS_DIR / run_id
    (d / "artifacts").mkdir(parents=True, exist_ok=True)
    return d


def write_progress(run_dir: Path, stage: str, done: int, total: int,
                   message: str = "", status: str = "running") -> None:
    (run_dir / "progress.json").write_text(json.dumps({
        "stage": stage, "done": done, "total": max(total, 1),
        "percent": min(100.0, round(100 * done / max(total, 1), 1)),
        "message": message, "status": status, "updated_utc": utc_now(),
    }))


# --------------------------------------------------------------------------- #
def run(table: pd.DataFrame, spec: dict, session_id: str | None = None,
        run_id: str | None = None,
        on_progress: Callable[[str, int, int, str], None] | None = None) -> dict:
    """Execute one pipeline run. Returns the results dictionary."""
    spec = {**DEFAULT_SPEC, **(spec or {})}
    spec["workflows"] = spec["workflows"] or workflows.default_workflows()
    spec["models"] = spec["models"] or modeling.default_models()
    outcome = spec["outcome"]

    run_id = run_id or new_id("run")
    run_dir = new_run_dir(run_id)
    man = Manifest(run_id, run_dir, kind="pipeline_run",
                   spec={**spec, "session_id": session_id})

    def prog(stage, done, total, msg=""):
        write_progress(run_dir, stage, done, total, msg)
        if on_progress:
            on_progress(stage, done, total, msg)

    try:
        results = _run_inner(table, spec, man, run_dir, run_id, session_id, prog)
        man.finish("completed")
        write_progress(run_dir, "done", 1, 1, "Finished", status="completed")
        return results
    except Exception as exc:
        man.finish("failed", error=f"{type(exc).__name__}: {exc}")
        (run_dir / "error.txt").write_text(traceback.format_exc())
        write_progress(run_dir, "failed", 1, 1, str(exc), status="failed")
        raise


def _run_inner(table, spec, man, run_dir, run_id, session_id, prog) -> dict:
    outcome = spec["outcome"]
    seed = int(spec["seed"])
    # folds and repeats are settled once the ligand count is known, a few lines
    # below - the choice depends on it and nothing else.
    folds, repeats, cv_reason = 5, 1, ""

    # ---- 1. descriptor matrix -------------------------------------------- #
    prog("features", 0, 1, "Assembling descriptors")
    ligands = table["ligand_smiles"].tolist()
    with man.step("build_feature_matrix", feature_sets=spec["feature_sets"],
                  drop_incomplete=spec["drop_incomplete"]) as st:
        st.inputs = {"table_hash": frame_hash(table), "n_ligands": len(ligands)}
        (X_raw, feat_record), st.cached, key = cache.memo(
            "build_feature_matrix",
            {"sets": spec["feature_sets"], "drop": spec["drop_incomplete"]},
            {"ligands": ligands},
            lambda: features.build_matrix(ligands, spec["feature_sets"],
                                          spec["drop_incomplete"]),
            spec["use_cache"])
        st.outputs = {"matrix_hash": feat_record["matrix_hash"],
                      "n_ligands": feat_record["n_ligands_out"],
                      "n_descriptors": len(feat_record["descriptor_columns"]),
                      "cache_key": key}
    man.set("feature_provenance", feat_record)

    # align the outcome to the surviving rows by position, so repeated ligands
    # (replicate policy "none") stay correctly matched to their own row
    sub = table.iloc[X_raw.index].reset_index(drop=True)
    X_raw = X_raw.reset_index(drop=True)
    if outcome not in sub.columns:
        raise ValueError(f"Outcome '{outcome}' is not in the prepared table")
    usable = sub[outcome].notna().to_numpy()
    sub, X_raw = sub[usable].reset_index(drop=True), X_raw[usable].reset_index(drop=True)
    y = sub[outcome].to_numpy(float)
    Xd = X_raw.drop(columns=["ligand_smiles"])

    # ---- 1b. first pass over the descriptor table ------------------------- #
    # Before any split, and deliberately so: this decides which *columns exist*,
    # and both filters are unsupervised, so neither can manufacture a
    # correlation. The per-fold preprocessing that follows is unchanged - it is
    # still fitted on each fold's training rows and applied to the rest.
    prefilter_record = None
    Xd_full = Xd
    if spec.get("prefilter"):
        cfg = spec["prefilter"] if isinstance(spec["prefilter"], dict) else {}
        with man.step("prefilter_descriptors",
                      min_variance=cfg.get("min_variance",
                                           prefilter.DEFAULT_MIN_VARIANCE),
                      max_correlation=cfg.get("max_correlation",
                                              prefilter.DEFAULT_MAX_CORRELATION)) as st:
            st.inputs = {"n_descriptors": int(Xd.shape[1])}
            Xd_full = Xd
            Xd, prefilter_record = prefilter.apply(
                Xd,
                min_variance=float(cfg.get("min_variance",
                                           prefilter.DEFAULT_MIN_VARIANCE)),
                max_correlation=(None if cfg.get("max_correlation") is None
                                 else float(cfg["max_correlation"])))
            st.outputs = {k: v for k, v in prefilter_record.items()
                          if k not in ("kept_columns", "dropped_correlated",
                                       "dropped_near_zero_variance", "twin_of",
                                       "twin_r", "variance_of_dropped")}
        man.set("prefilter", prefilter_record)

    if len(y) < 8:
        raise ValueError(f"Only {len(y)} ligands have both descriptors and a "
                         f"{outcome} value - not enough to model.")

    sub.to_csv(run_dir / "artifacts" / "modelling_table.csv", index=False)
    X_raw.to_csv(run_dir / "artifacts" / "descriptor_matrix.csv", index=False)
    man.set("dataset", {
        "outcome": outcome, "n_ligands": int(len(y)),
        "n_descriptors": int(Xd.shape[1]),
        "outcome_stats": {"mean": float(y.mean()), "std": float(y.std(ddof=1)),
                          "min": float(y.min()), "max": float(y.max())},
        "ligands": sub["ligand_smiles"].tolist(),
        "table_hash": frame_hash(sub), "matrix_hash": frame_hash(Xd),
    })

    # Refuse an unusable split before any model is fitted. `make_split` would
    # catch it too, but only after the descriptor matrix and the first workflow's
    # preprocessing had been built, so the failure arrived late and looked like a
    # crash rather than a setting that needs filling in.
    for wf in spec["workflows"]:
        if wf["split"] != "leave_group_out":
            continue
        col = (wf.get("split_params") or {}).get("group_column") or ""
        if col and col in sub.columns:
            n_groups = sub[col].astype(str).nunique()
            if n_groups < 2:
                raise ValueError(
                    f"Leave-one-group-out needs at least two groups, but "
                    f"'{col}' has the same value in every row. Choose a different "
                    f"column on the Workflows step.")
            continue
        usable = [c for c in sub.columns
                  if c not in ("ligand_smiles", "ligand_input", "source_row",
                               "n_replicates", outcome)
                  and not pd.api.types.is_float_dtype(sub[c])
                  and 2 <= sub[c].astype(str).nunique() < len(sub)]
        raise ValueError(
            (f"Leave-one-group-out needs a column to group by, and "
             f"{'none was chosen' if not col else f'this table has no column {col!r}'}. "
             ) + (f"Usable columns here: {', '.join(usable)}. Pick one on the "
                  f"Workflows step."
                  if usable else
                  "No column in this table can group the rows: it needs one such "
                  "as reaction, batch, paper or substrate, with at least two "
                  "values and more than one row per value. Add one to your file "
                  "and upload it again, or choose a different split."))

    groups = feat_record["descriptor_groups"]

    # Ligand identity per row, for grouping the *inner* cross-validation. With
    # replicates averaged this is one row per ligand and grouping changes
    # nothing; with replicates kept, or two reactions pooled, it is the
    # difference between a real cross-validated score and a partial memory test.
    ligand_key = sub["ligand_smiles"].astype(str).to_numpy()
    n_ligands = len(set(ligand_key))
    folds, repeats, cv_reason = modeling.choose_cv(
        n_ligands, spec.get("cv_folds"))
    if spec.get("cv_repeats") not in (None, "", "auto"):
        repeats = max(1, int(spec["cv_repeats"]))
    man.set("grouping", {
        "n_rows": int(len(ligand_key)),
        "n_ligands": int(len(set(ligand_key))),
        "inner_cv_grouped_by_ligand": True,
        "inner_cv_folds": folds,
        "inner_cv_repeats": repeats,
        "inner_cv_balanced_on_outcome": True,
        "inner_cv_leave_one_ligand_out": folds >= n_ligands,
        "inner_cv_reason": cv_reason,
        # The protocol is chosen once from the dataset size and then left alone.
        # Tuning it to maximise the score would make the score meaningless.
        "inner_cv_tuned": False,
        "note": "feature selection and preprocessing are refitted inside each "
                "cross-validation fold; the figure obtained by selecting once on "
                "the whole training set is reported as cv_r2_selection_outside",
    })

    # ---- 2. workflows ---------------------------------------------------- #
    total_units = sum(len(modeling.grid_for(m, len(y), None, folds))
                      for m in spec["models"]) * len(spec["workflows"])
    done = 0
    candidates: list[dict] = []
    wf_records: list[dict] = []
    xp_by_wf: dict[str, pd.DataFrame] = {}   # preprocessed matrix, reused later
    xp_aug_by_wf: dict[str, pd.DataFrame] = {}   # + the twins it dropped, for swaps
    twins_by_wf: dict[str, dict] = {}        # dropped column -> the keeper it copied
    groups_by_wf: dict[str, np.ndarray] = {}  # ligand key per training row

    for wi, wf in enumerate(spec["workflows"]):
        wf_id = f"wf{wi + 1}"
        label = (f"{workflows.SPLITS[wf['split']]['label']} / "
                 f"{workflows.PREPROCESSING[wf['preprocessing']]['label']} / "
                 f"{workflows.SELECTORS[wf['selection']]['label']}")
        prog("workflow", done, total_units, f"Workflow {wi + 1}: {label}")

        # split
        with man.step("split", workflow=wf_id, **{"strategy": wf["split"]}) as st:
            st.inputs = {"matrix_hash": frame_hash(Xd)}
            tr, te, split_rec = workflows.make_split(
                wf["split"], wf.get("split_params", {}), sub, Xd.to_numpy(float), y)
            st.outputs = {"n_train": split_rec["n_train"], "n_test": split_rec["n_test"]}

        # preprocess (fit on train only)
        with man.step("preprocess", workflow=wf_id, recipe=wf["preprocessing"]) as st:
            pre = workflows.Preprocessor(
                workflows.PREPROCESSING[wf["preprocessing"]]["steps"]).fit(
                    Xd.iloc[tr], scale_reference=Xd_full.iloc[tr])
            Xp = pre.transform(Xd)
            st.outputs = {"n_descriptors_kept": pre.record["n_out"],
                          "n_descriptors_in": pre.record["n_in"]}
        pre_record = pre.record
        xp_by_wf[wf_id] = Xp
        # Descriptor swapping puts back the near-duplicates this recipe threw
        # away, so they have to exist somewhere on the same scale as the ones it
        # kept. Scaled with the training-row statistics, exactly like the rest.
        # Two sources of discarded twins, and both count. When the first pass
        # prunes at a threshold at or below this recipe's own, the recipe finds
        # nothing left to drop and *its* twin map is empty - the twins are all in
        # the first pass's record by then. Merging them is what keeps refinement
        # working whichever way the thresholds are set. The recipe's own map wins
        # a clash, being the one fitted on training rows only.
        twin_map = {**((prefilter_record or {}).get("twin_of") or {}),
                    **pre_record.get("twin_of", {})}
        dropped_twins = sorted(set(twin_map) - set(Xp.columns))
        Xp_aug = (pd.concat([Xp, pre.transform_extra(Xd_full, dropped_twins)],
                            axis=1) if dropped_twins else Xp)
        xp_aug_by_wf[wf_id] = Xp_aug
        twins_by_wf[wf_id] = twin_map

        # feature selection (train only)
        #
        # The chemist's choice is the one selector that sees the *augmented*
        # matrix. Every other selector must not: offering it the near-duplicates
        # that were just pruned would undo the pruning. But an explicit pick of a
        # discarded twin is exactly what the picker now invites - "use this
        # alternative reading of the same property" - and refusing to serve it
        # would make that offer a lie.
        pool = selection_pool(wf["selection"], Xp, Xp_aug)
        with man.step("select_features", workflow=wf_id, method=wf["selection"],
                      params=wf.get("selection_params", {})) as st:
            # One cap for the whole run, so every model in the leaderboard is
            # comparable. None = the rows/3 default; see workflows.descriptor_cap.
            chosen, sel_record = workflows.select_features(
                wf["selection"], wf.get("selection_params", {}), pool.iloc[tr], y[tr],
                max_descriptors=spec.get("max_descriptors"))
            sel_record["pool_included_pruned_twins"] = pool is Xp_aug
            st.outputs = {"n_selected": len(chosen), "selected": chosen,
                          "max_descriptors": sel_record["max_descriptors"],
                          "max_descriptors_reason":
                              sel_record["max_descriptors_reason"]}

        wf_records.append({
            "workflow_id": wf_id, "label": label, "spec": wf,
            "split": split_rec, "preprocessing": pre_record, "selection": sel_record,
        })
        np.save(run_dir / "artifacts" / f"{wf_id}_train_idx.npy", tr)
        np.save(run_dir / "artifacts" / f"{wf_id}_test_idx.npy", te)

        Xtr, ytr = pool.iloc[tr][chosen], y[tr]
        Xte, yte = (pool.iloc[te][chosen], y[te]) if len(te) else (None, None)

        # ---- honest cross-validation ------------------------------------- #
        # `chosen` above was selected using every training row, so it must not be
        # the basis of the cross-validated score: the descriptors have already
        # seen the rows each fold then holds out. `fold_prepare` refits the
        # preprocessing *and* the selection on each fold's own training rows.
        #
        # Memoised on the fold, because the result depends only on the workflow
        # and the fold - not on the model or its hyperparameters. Without that it
        # would be recomputed for all 500-odd candidates instead of 5 times.
        cv_groups = ligand_key[tr]
        recipe = workflows.PREPROCESSING[wf["preprocessing"]]["steps"]
        sel_method, sel_params = wf["selection"], wf.get("selection_params", {})
        cap_req = spec.get("max_descriptors")
        fold_cache: dict[tuple, tuple] = {}

        wanted_manual = ([str(c) for c in (sel_params.get("features") or [])]
                         if sel_method == "manual" else [])

        def _widen(fpre, rows, Z, want):
            """`Z` plus any wanted column this fold's recipe pruned.

            Scaled with that fold's own training statistics, so a chemist's pick
            of a pruned twin is served inside the fold without the fold seeing
            anything it should not.
            """
            extra = [c for c in want if c not in Z.columns]
            if not extra:
                return Z
            return pd.concat([Z, fpre.transform_extra(Xd_full.iloc[rows], extra)],
                             axis=1)

        def fold_prepare(a, b, _tr=tr, _recipe=recipe, _m=sel_method, _p=sel_params,
                         _cap=cap_req, _cache=fold_cache, _want=wanted_manual):
            key = tuple(a)
            if key not in _cache:
                rows = _tr[a]
                fpre = workflows.Preprocessor(_recipe).fit(
                    Xd.iloc[rows], scale_reference=Xd_full.iloc[rows])
                Zt = _widen(fpre, rows, fpre.transform(Xd.iloc[rows]), _want)
                cols, _ = workflows.select_features(_m, _p, Zt, y[rows],
                                                   max_descriptors=_cap)
                _cache[key] = (fpre, cols)
            fpre, cols = _cache[key]
            ra, rb = _tr[a], _tr[b]
            return (_widen(fpre, ra, fpre.transform(Xd.iloc[ra]), cols)[cols]
                    .to_numpy(float),
                    _widen(fpre, rb, fpre.transform(Xd.iloc[rb]), cols)[cols]
                    .to_numpy(float))

        # Some estimators are bounded by the width of the matrix they are handed -
        # PLS refuses more components than descriptors. Each fold now selects its
        # own, and a fold can choose fewer than the outer selection did, so the
        # hyperparameter grid is trimmed to the narrowest fold rather than to
        # `chosen`. Probing the folds up front is cheap: fold_prepare is memoised.
        groups_by_wf[wf_id] = cv_groups
        fold_widths = [fold_prepare(a, b)[0].shape[1]
                       for a, b in modeling.cv_folds(len(ytr), folds, seed,
                                                     cv_groups, ytr)[0]]
        grid_width = min([len(chosen)] + fold_widths)

        # models
        for mkey in spec["models"]:
            for hp in modeling.grid_for(mkey, len(ytr), grid_width, folds):
                inputs = {"Xtr": frame_hash(Xtr), "ytr": content_hash(ytr.tolist()),
                          "Xte": frame_hash(Xte) if Xte is not None else None,
                          "yte": content_hash(yte.tolist()) if yte is not None else None}
                params = {"model": mkey, "hp": hp, "folds": folds, "seed": seed,
                          "repeats": repeats,
                          # part of the cache key: the same model on the same data
                          # scored under the old protocol is a different result
                          "cv": "nested-grouped-balanced-repeated-v3"}
                res, hit, key = cache.memo(
                    "evaluate_model", params, inputs,
                    lambda: modeling.evaluate(mkey, hp, Xtr, ytr, Xte, yte, folds,
                                              seed, cv_groups, fold_prepare,
                                              n_repeats=repeats),
                    spec["use_cache"])
                done += 1
                res = {**res, "workflow_id": wf_id, "workflow_label": label,
                       "workflow_spec": wf, "from_cache": hit, "cache_key": key,
                       "candidate_id": content_hash({**params, **inputs})}
                candidates.append(res)
                if done % 5 == 0 or done == total_units:
                    prog("workflow", done, total_units,
                         f"{label} - {mkey} ({done}/{total_units} fits)")

        man.record("model_search", {"workflow": wf_id, "models": spec["models"]},
                   {"n_train": int(len(ytr)), "features": chosen},
                   {"n_candidates": len([c for c in candidates if c["workflow_id"] == wf_id])},
                   0.0, notes="see results.json for per-candidate metrics")

    # ---- 3. leaderboard --------------------------------------------------- #
    ranked = sorted(candidates, key=lambda c: (c.get("cv_r2") is None,
                                               _score(c)))
    n_best = int(spec["n_best"])
    scope = str(spec.get("n_best_scope") or "per_workflow")
    if scope == "per_workflow":
        # One leaderboard per split/preprocessing/selection combination. A single
        # workflow that happens to score well can otherwise fill the whole list,
        # and the comparison between designs - which is the actual experiment -
        # never gets made. `ranked` is already in score order, so each slice is
        # that workflow's own best n.
        per_wf: dict[str, list[dict]] = {}
        for c in ranked:
            per_wf.setdefault(c["workflow_id"], []).append(c)
        kept = sorted([c for cs in per_wf.values() for c in cs[:n_best]],
                      key=lambda c: (c.get("cv_r2") is None, _score(c)))
        kept_note = (f"the best {n_best} of each of the {len(per_wf)} workflows, "
                     f"{len(kept)} models in all")
    else:
        kept = ranked[:n_best]
        kept_note = f"the best {n_best} of the whole run"
    keeping = {"n_best": n_best, "scope": scope, "criterion": "cv_r2",
               "n_kept": len(kept), "note": kept_note,
               "kept_per_workflow": {w: sum(1 for c in kept
                                            if c["workflow_id"] == w)
                                     for w in sorted({c["workflow_id"]
                                                      for c in kept})}}
    man.record("rank_candidates", {"n_best": n_best, "scope": scope,
                                   "criterion": "cv_r2"},
               {"n_candidates": len(candidates)},
               {"kept_candidate_ids": [c["candidate_id"] for c in kept],
                "n_kept": len(kept), "kept_per_workflow": keeping["kept_per_workflow"]},
               0.0, notes=kept_note)

    # ---- 4. refinement by descriptor swapping ----------------------------- #
    finals: list[dict] = []
    wf_by_id = {w["workflow_id"]: w for w in wf_records}
    for i, cand in enumerate(kept):
        prog("refine", i, len(kept), f"Refining model {i + 1} of {len(kept)}")
        wrec = wf_by_id[cand["workflow_id"]]
        tr = np.array(wrec["split"]["train_index"], dtype=int)
        te = np.array(wrec["split"]["test_index"], dtype=int)
        # The matrix this workflow used, *plus* the near-duplicates it pruned:
        # after a swap the model's feature list can name one of those, and every
        # step below indexes columns by that list. Indexing the un-augmented
        # matrix instead was a KeyError as soon as a swap was accepted.
        Xp = xp_aug_by_wf[cand["workflow_id"]]

        if spec["refine"]:
            with man.step("refine_descriptors", candidate=cand["candidate_id"]) as st:
                st.inputs = {"features": cand["features"], "cv_r2": cand.get("cv_r2"),
                             "swap_source": spec.get("swap_source")
                             or "correlated_twins"}
                # Grouped folds, but NOT the per-fold selection refit: once the
                # swap search has fixed a feature set using every training row,
                # nesting the selection inside the folds would describe a
                # different procedure. The refined score is therefore an optimum,
                # and the honest procedure-level estimate stays available as
                # cv_r2_nested_before_refinement.
                out = refine.refine_model(
                    cand, xp_aug_by_wf[cand["workflow_id"]], y[tr], tr, te,
                    y[te] if len(te) else None,
                    groups, folds, seed,
                    max_rounds=int(spec.get("refine_rounds", 3)),
                    groups_cv=groups_by_wf[cand["workflow_id"]],
                    n_repeats=repeats,
                    swap_source=str(spec.get("swap_source")
                                    or "correlated_twins"),
                    twin_of=twins_by_wf[cand["workflow_id"]])
                if out.get("refinement", {}).get("n_swaps_accepted"):
                    out["cv_r2_is_optimised"] = True
                    out["cv_r2_nested_before_refinement"] = cand.get("cv_r2")
                st.outputs = {"cv_r2": out.get("cv_r2"),
                              "n_trials": out["refinement"].get("n_trials", 0),
                              "n_swaps": out["refinement"].get("n_swaps_accepted", 0),
                              "features": out["features"]}
            out = {**cand, **out}
        else:
            out = {**cand, "refinement": {"performed": False, "reason": "disabled"}}

        # ---- 5. statistical validity -------------------------------------- #
        rand = None
        if spec["validate"] and i < int(spec["n_validated"]):
            prog("validate", i, int(spec["n_validated"]),
                 f"Permutation test {i + 1} of {spec['n_validated']}")
            sel_method = wrec["spec"]["selection"]
            sel_params = _match_selection_size(
                sel_method, wrec["spec"].get("selection_params", {}),
                len(out["features"]))
            with man.step("y_randomisation", candidate=cand["candidate_id"],
                          n_permutations=spec["n_permutations"],
                          selection=sel_method, selection_params=sel_params) as st:
                # The whole selection is redone on each shuffled outcome, using
                # the same number of descriptors the real model ended up with.
                rand = validity.y_randomisation(
                    out["model"], out["hyperparameters"], Xp.iloc[tr], y[tr],
                    sel_method, sel_params,
                    int(spec["n_permutations"]), folds, seed,
                    max_descriptors=spec.get("max_descriptors"),
                    groups=ligand_key[tr])
                st.outputs = {"p_value": rand["p_value"],
                              "null_mean": rand.get("null_mean"),
                              "n_permutations": rand.get("n_permutations"),
                              "n_failed": rand.get("n_failed")}
        out["y_randomisation"] = rand

        # ---- 5b. the COBRA battery ---------------------------------------- #
        # Only on the models that got a permutation test, because it costs about
        # as much and answers a different question: a random hold-out asks
        # whether the model interpolates among ligands like these, and these ask
        # whether it can point above its own training range and whether a
        # campaign driven by it would spend the budget well.
        out["cobra"] = None
        if spec.get("cobra") and i < int(spec["n_validated"]):
            with man.step("cobra_battery", candidate=cand["candidate_id"],
                          cycles=spec.get("cobra_cycles", 200)) as st:
                Xsel = Xp.iloc[tr][out["features"]]
                out["cobra"] = cobra.battery(
                    out["model"], out["hyperparameters"], Xsel, y[tr],
                    groups=ligand_key[tr], seed=seed,
                    n_cycles=int(spec.get("cobra_cycles", 200)),
                    cycle_repeats=int(spec.get("cobra_cycle_repeats", 50)))
                st.outputs = dict(out["cobra"]["pcs"])

        out["validity"] = validity.assess(out, spec["thresholds"], rand)
        out["rank"] = i + 1
        finals.append(out)

    # A model is never promoted just because nobody tested it: "untested" ranks
    # below "pass" even when its cross-validated score is higher.
    rank_of = {"pass": 0, "untested": 1, "borderline": 2, "fail": 3}
    finals.sort(key=lambda c: (rank_of.get(c["validity"]["verdict"], 4),
                               _score(c)))
    for i, f in enumerate(finals):
        f["rank"] = i + 1

    # ---- 6. write results ------------------------------------------------- #
    results = {
        "run_id": run_id,
        "cross_validation": {"folds": folds, "repeats": repeats,
                             "reason": cv_reason,
                             "leave_one_ligand_out": folds >= n_ligands,
                             "tuned": False},
        "session_id": session_id,
        "created_utc": utc_now(),
        "spec": spec,
        "outcome": outcome,
        "dataset": man.data["dataset"],
        # how the cross-validation was grouped, so the interface can warn when
        # rows outnumber ligands rather than leaving the reader to notice
        "grouping": man.data.get("grouping"),
        "prefilter": prefilter_record,
        # which models were carried forward, and on what basis
        "keeping": keeping,
        "feature_provenance": feat_record,
        "workflows": wf_records,
        "n_candidates": len(candidates),
        "leaderboard": [{
            "candidate_id": c["candidate_id"], "model": c["model"],
            "model_label": c["model_label"], "workflow_id": c["workflow_id"],
            "workflow_label": c["workflow_label"], "hyperparameters": c["hyperparameters"],
            "n_features": c["n_features"], "cv_r2": c.get("cv_r2"),
            "test_r2": c.get("test_r2"), "from_cache": c.get("from_cache"),
        } for c in ranked[:200]],
        "models": finals,
        "cache": cache.stats(),
    }
    (run_dir / "results.json").write_text(json.dumps(to_jsonable(results), indent=2))
    man.set("summary", {
        "n_candidates": len(candidates), "n_kept": len(finals),
        "best_cv_r2": finals[0].get("cv_r2") if finals else None,
        "best_verdict": finals[0]["validity"]["verdict"] if finals else None,
    })
    return results


# --------------------------------------------------------------------------- #
def load_results(run_id: str) -> dict:
    p = RUNS_DIR / run_id / "results.json"
    if not p.exists():
        raise FileNotFoundError(f"No results for run {run_id}")
    return json.loads(p.read_text())


def list_runs() -> list[dict]:
    out = []
    for d in sorted(RUNS_DIR.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        man_p, prog_p = d / "manifest.json", d / "progress.json"
        if not man_p.exists():
            continue
        try:
            man = json.loads(man_p.read_text())
        except Exception:
            continue
        prog = json.loads(prog_p.read_text()) if prog_p.exists() else {}
        summary = man.get("summary", {})
        out.append({
            "run_id": man.get("run_id", d.name),
            "created_utc": man.get("created_utc"),
            "status": man.get("status"),
            "outcome": (man.get("spec") or {}).get("outcome"),
            "feature_sets": (man.get("spec") or {}).get("feature_sets"),
            "n_steps": len(man.get("steps", [])),
            "progress": prog,
            **summary,
        })
    return out
