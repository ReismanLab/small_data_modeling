"""End-to-end check with no browser involved.

    python selftest.py

Generates demo data if needed, then walks the whole pipeline: read the table,
detect columns, validate, build the descriptor matrix, run two workflows over
several model families, refine by descriptor swapping, run the permutation
test, save the best model, and screen the virtual space with it. Finally it
verifies that the provenance manifest and the cache behave as promised.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from backend import (cache, chem, features, pipeline, plots,  # noqa: E402
                     sessions, store)


def line(msg: str) -> None:
    print(f"\n=== {msg}")


def check(label: str, condition: bool, detail: str = "") -> None:
    print(f"  [{'ok ' if condition else 'FAIL'}] {label}{(' - ' + detail) if detail else ''}")
    if not condition:
        raise SystemExit(f"self-test failed at: {label}")


def main() -> None:
    demo = ROOT / "data" / "demo" / "demo_ligand_results.csv"
    if not demo.exists() or not (ROOT / "data" / "features" / "NiH2_demo").exists():
        line("generating demo data")
        import make_demo_data
        make_demo_data.main()

    line("environment")
    print(f"  RDKit available: {chem.rdkit_available()}")
    sets = [fs.key for fs in features.list_sets()]
    check("descriptor databases discovered", len(sets) >= 1, ", ".join(sets))

    line("reading and validating the table")
    state = sessions.create(demo, demo.name)
    det = state["detected"]
    check("ligand column suggested", det["ligand"] is not None, str(det["ligand"]))
    check("ee column suggested", det["ee"] is not None, str(det["ee"]))
    check("yield column suggested", det["yield"] is not None, str(det["yield"]))
    # Nothing is applied at upload: every column starts ignored, and the
    # suggestions are a separate list the chemist takes with one click.
    roles = state["mapping"]["columns"]
    check("every column starts ignored",
          all(a["role"] == "ignore" for a in roles.values()),
          f"{len(roles)} columns")
    sug = det["suggested_columns"]
    check("suggestions name the ligand as a structure input",
          sug[det["ligand"]] == {"role": "input", "kind": "catalyst",
                                 "identity": "smiles"}, str(sug[det["ligand"]]))

    state = sessions.set_mapping(state["session_id"], {"columns": sug}, "mean")
    codes = {i["code"] for i in state["issues"]}
    check("bad SMILES reported", "INVALID_SMILES" in codes, str(sorted(codes)))
    check("non-numeric outcome reported", "OUTCOME_NON_NUMERIC" in codes)
    check("mapping accepted", state["can_proceed"])
    check("one structure column keys the row on its SMILES",
          state["clean"]["key"]["kind"] == "smiles", str(state["clean"]["key"]))
    check("tidy table built", state["clean"]["rows_out"] > 30,
          f"{state['clean']['rows_out']} ligands")

    line("descriptor coverage")
    use = [k for k in sets if k.endswith("_demo")] or sets[:2]
    cov = features.coverage(state["clean"]["ligands"], use)
    print(f"  {cov['n_complete']}/{cov['n_ligands']} ligands complete across {use}")
    check("coverage computed", cov["n_complete"] > 20)
    if cov["n_incomplete"]:
        req = features.request_calculation(cov["incomplete_ligands"], use[-1],
                                          "selftest", "missing descriptors")
        check("calculation request written", Path(req["path"]).exists(), req["path"])

    line("running the pipeline")
    spec = {
        "outcome": "ee", "feature_sets": use, "drop_incomplete": True,
        "workflows": [
            {"split": "random", "preprocessing": "standard", "selection": "forward_bic"},
            {"split": "stratified_outcome", "preprocessing": "standard",
             "selection": "correlation_top_k"},
            # "raw" here was scoring ridge, LASSO, PLS and the Gaussian process
            # on unscaled descriptors, which is a different model from the one
            # named - the run now refuses it, and the refusal is checked below.
            # "minimal" scales but keeps the correlated pairs, so this workflow
            # still differs from the two above it.
            {"split": "scaffold", "preprocessing": "minimal", "selection": "random_forest"},
        ],
        "models": ["ols", "ridge", "lasso", "random_forest", "gaussian_process", "pls"],
        "cv_folds": 5, "n_best": 4, "n_best_scope": "per_workflow",
        "refine": True, "validate": True,
        "n_validated": 2, "n_permutations": 12, "use_cache": True,
    }
    # The guard, on purpose: a penalty or a kernel fitted on raw descriptor
    # values is not the model that was asked for, so the run must refuse rather
    # than rank it.
    try:
        pipeline.run(sessions.clean_table(state["session_id"]),
                     {**spec, "workflows": [{"split": "random",
                                             "preprocessing": "raw",
                                             "selection": "correlation_top_k"}],
                      "models": ["ridge"], "refine": False, "validate": False,
                      "cobra": False},
                     session_id=state["session_id"])
        check("unscaled ridge is refused", False, "the run went ahead")
    except ValueError as exc:
        check("unscaled ridge is refused", "unscaled descriptors" in str(exc),
              str(exc)[:80])

    t0 = time.perf_counter()
    res = pipeline.run(sessions.clean_table(state["session_id"]), spec,
                      session_id=state["session_id"])
    took = time.perf_counter() - t0
    print(f"  {res['n_candidates']} candidates in {took:.1f}s")
    check("candidates evaluated", res["n_candidates"] > 20)
    # The default keeps the best n of *each* workflow, so that comparing designs
    # is possible at all: one workflow used to be able to fill the whole list.
    check("models kept per workflow", len(res["models"]) == 4 * 3,
          f"{len(res['models'])} kept, expected 4 x 3 workflows")
    check("keeping is recorded", res["keeping"]["scope"] == "per_workflow"
          and res["keeping"]["n_kept"] == len(res["models"]),
          str(res["keeping"]))
    check("every workflow is represented",
          set(res["keeping"]["kept_per_workflow"]) == {"wf1", "wf2", "wf3"},
          str(res["keeping"]["kept_per_workflow"]))
    best = res["models"][0]
    print(f"  best: {best['model_label']} cv R2={best['cv_r2']} "
          f"test R2={(best.get('test') or {}).get('r2')} "
          f"verdict={best['validity']['verdict']}")
    check("best model has a real score", best["cv_r2"] is not None and best["cv_r2"] > 0.2,
          f"cv_r2={best['cv_r2']}")
    check("refinement ran", best["refinement"]["performed"])
    check("permutation test ran on the models it was asked for",
          sum(m["y_randomisation"] is not None for m in res["models"]) == 2)
    check("verdict assigned",
          best["validity"]["verdict"] in ("pass", "untested", "borderline", "fail"))
    check("untested models never outrank tested ones",
          all(res["models"][i]["validity"]["verdict"] != "untested"
              or res["models"][j]["validity"]["verdict"] != "pass"
              for i in range(len(res["models"]))
              for j in range(i + 1, len(res["models"]))))
    check("planted signal recovered",
          any("buried_volume" in f for f in best["features"]),
          "selected: " + ", ".join(f.split("::")[-1] for f in best["features"]))

    line("provenance")
    man = json.loads((pipeline.RUNS_DIR / res["run_id"] / "manifest.json").read_text(encoding="utf-8"))
    steps = [s["step"] for s in man["steps"]]
    for needed in ("build_feature_matrix", "split", "preprocess", "select_features",
                   "rank_candidates", "refine_descriptors", "y_randomisation"):
        check(f"manifest records '{needed}'", needed in steps)
    check("code version recorded", bool(man["code_version"]["source_hash"]))
    check("database fingerprints recorded",
          all(f.get("data_file_sha256_16") or (f.get("store") or {}).get("version_hash")
              for f in man["feature_provenance"]["feature_sets"]))
    check("environment recorded", man["environment"]["packages"]["sklearn"] is not None)

    line("plots")
    for kind in ("outcome_distribution", "split_composition", "selection_scores",
                 "leaderboard", "parity", "residuals", "permutation_null",
                 "descriptor_correlation", "refinement_trials"):
        p = plots.render(res["run_id"], kind, best["candidate_id"], "wf1")
        check(f"{kind} rendered", p.exists() and p.stat().st_size > 1000)

    line("saving and reusing the model")
    saved = store.save(res["run_id"], best["candidate_id"], "selftest-model",
                       "written by selftest.py")
    meta = saved["metadata"]
    check("estimator stored", (Path(saved["path"]) / "model.joblib").exists())
    check("metadata names the run", meta["run_id"] == res["run_id"])
    check("metadata names the databases",
          len(meta["feature_provenance"]["feature_sets"]) == len(use))
    check("metadata carries the verdict", meta["validity"]["verdict"] == best["validity"]["verdict"])

    vs = features.virtual_space(use, exclude=state["clean"]["ligands"])
    print(f"  virtual space: {vs['n_candidates']} ligands")
    if vs["n_candidates"]:
        pred = store.predict(saved["folder"], vs["candidates"])
        top = pred["predictions"][0]["prediction"] if pred["predictions"] else "none"
        check("virtual screening produced predictions", pred["n_predicted"] > 0,
              f"top = {top}")
        check("extrapolation flagged",
              all("within_training_range" in r for r in pred["predictions"]))

    line("cache")
    before = cache.stats()["entries"]
    t0 = time.perf_counter()
    res2 = pipeline.run(sessions.clean_table(state["session_id"]), spec,
                        session_id=state["session_id"])
    second = time.perf_counter() - t0
    print(f"  first run {took:.1f}s, identical re-run {second:.1f}s, "
          f"{cache.stats()['entries']} cache entries (was {before})")
    check("cache was used", any(c.get("from_cache") for c in res2["leaderboard"]))
    check("re-run was faster", second < took)
    check("re-run reproduced the score",
          res2["models"][0]["cv_r2"] == res["models"][0]["cv_r2"],
          f"{res2['models'][0]['cv_r2']} vs {res['models'][0]['cv_r2']}")

    line("all checks passed")
    print(f"  run folder: data/runs/{res['run_id']}")
    print(f"  saved model: data/saved_models/{saved['folder']}")


if __name__ == "__main__":
    main()
