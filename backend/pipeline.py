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

from . import cache, features, modeling, refine, validity, workflows
from .paths import RUNS_DIR
from .provenance import (Manifest, content_hash, frame_hash, new_id,
                         to_jsonable, utc_now)

DEFAULT_SPEC = {
    "outcome": "ee",
    "feature_sets": [],
    "drop_incomplete": True,
    "workflows": None,          # None -> workflows.default_workflows()
    "models": None,             # None -> modeling.default_models()
    "cv_folds": 5,
    "seed": 0,
    "n_best": 10,
    "refine": True,
    "validate": True,
    "n_validated": 5,
    "n_permutations": 50,
    "thresholds": {},
    "use_cache": True,
}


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
    seed, folds = int(spec["seed"]), int(spec["cv_folds"])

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

    groups = feat_record["descriptor_groups"]

    # ---- 2. workflows ---------------------------------------------------- #
    total_units = sum(len(modeling.grid_for(m, len(y), None, folds))
                      for m in spec["models"]) * len(spec["workflows"])
    done = 0
    candidates: list[dict] = []
    wf_records: list[dict] = []
    xp_by_wf: dict[str, pd.DataFrame] = {}   # preprocessed matrix, reused later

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
                workflows.PREPROCESSING[wf["preprocessing"]]["steps"]).fit(Xd.iloc[tr])
            Xp = pre.transform(Xd)
            st.outputs = {"n_descriptors_kept": pre.record["n_out"],
                          "n_descriptors_in": pre.record["n_in"]}
        pre_record = pre.record
        xp_by_wf[wf_id] = Xp

        # feature selection (train only)
        with man.step("select_features", workflow=wf_id, method=wf["selection"],
                      params=wf.get("selection_params", {})) as st:
            chosen, sel_record = workflows.select_features(
                wf["selection"], wf.get("selection_params", {}), Xp.iloc[tr], y[tr])
            st.outputs = {"n_selected": len(chosen), "selected": chosen}

        wf_records.append({
            "workflow_id": wf_id, "label": label, "spec": wf,
            "split": split_rec, "preprocessing": pre_record, "selection": sel_record,
        })
        np.save(run_dir / "artifacts" / f"{wf_id}_train_idx.npy", tr)
        np.save(run_dir / "artifacts" / f"{wf_id}_test_idx.npy", te)

        Xtr, ytr = Xp.iloc[tr][chosen], y[tr]
        Xte, yte = (Xp.iloc[te][chosen], y[te]) if len(te) else (None, None)

        # models
        for mkey in spec["models"]:
            for hp in modeling.grid_for(mkey, len(ytr), len(chosen), folds):
                inputs = {"Xtr": frame_hash(Xtr), "ytr": content_hash(ytr.tolist()),
                          "Xte": frame_hash(Xte) if Xte is not None else None,
                          "yte": content_hash(yte.tolist()) if yte is not None else None}
                params = {"model": mkey, "hp": hp, "folds": folds, "seed": seed}
                res, hit, key = cache.memo(
                    "evaluate_model", params, inputs,
                    lambda: modeling.evaluate(mkey, hp, Xtr, ytr, Xte, yte, folds, seed),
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
    kept = ranked[:int(spec["n_best"])]
    man.record("rank_candidates", {"n_best": spec["n_best"], "criterion": "cv_r2"},
               {"n_candidates": len(candidates)},
               {"kept_candidate_ids": [c["candidate_id"] for c in kept]}, 0.0)

    # ---- 4. refinement by descriptor swapping ----------------------------- #
    finals: list[dict] = []
    wf_by_id = {w["workflow_id"]: w for w in wf_records}
    for i, cand in enumerate(kept):
        prog("refine", i, len(kept), f"Refining model {i + 1} of {len(kept)}")
        wrec = wf_by_id[cand["workflow_id"]]
        tr = np.array(wrec["split"]["train_index"], dtype=int)
        te = np.array(wrec["split"]["test_index"], dtype=int)
        Xp = xp_by_wf[cand["workflow_id"]]   # exactly the matrix that workflow used

        if spec["refine"]:
            with man.step("refine_descriptors", candidate=cand["candidate_id"]) as st:
                st.inputs = {"features": cand["features"], "cv_r2": cand.get("cv_r2")}
                out = refine.refine_model(
                    cand, Xp, y[tr], tr, te, y[te] if len(te) else None,
                    groups, folds, seed,
                    max_rounds=int(spec.get("refine_rounds", 3)))
                st.outputs = {"cv_r2": out.get("cv_r2"),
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
                    int(spec["n_permutations"]), folds, seed)
                st.outputs = {"p_value": rand["p_value"],
                              "null_mean": rand.get("null_mean"),
                              "n_permutations": rand.get("n_permutations"),
                              "n_failed": rand.get("n_failed")}
        out["y_randomisation"] = rand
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
        "session_id": session_id,
        "created_utc": utc_now(),
        "spec": spec,
        "outcome": outcome,
        "dataset": man.data["dataset"],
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
