"""Saving a chosen model, and using it again later.

A saved model is a folder holding the fitted estimator, the fitted
preprocessing, and a metadata file that names the exact run, dataset, feature
database versions and code version behind it. Nothing about it is guesswork
later on.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import features, featurestore
from .paths import SAVED_MODELS_DIR
from .provenance import code_version, environment, to_jsonable, utc_now


def _slug(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "-", name.strip()).strip("-")
    return s or "model"


def _fit_for_prediction(model: dict, Xp, y, tr, te, seed: int):
    """Fit the estimator that will actually predict: on train **and** hold-out.

    The scores describing this model were measured on the training split; the
    model you screen with should use every measurement you have, which is standard
    practice and normally better. But the two are then different fits, and that has
    to be said rather than hidden:

    - the coefficients change, so `equation`/`importances` must be recomputed here
      or they would contradict the estimator in the same file;
    - `performance.test` becomes an in-sample statistic for this fit, so it keeps
      its label naming the split it was measured on;
    - nothing is left over to check this fit against, which is the price.

    Returns (estimator, record). `fitted_on` travels with the model all the way to
    the screening table, so a refitted model is never ranked against a train-only
    one on numbers that mean different things.
    """
    from . import modeling
    feats = model["features"]
    rows = np.concatenate([tr, te]) if te is not None and len(te) else tr
    est = modeling.build(model["model"], model["hyperparameters"], seed)
    est.fit(Xp.iloc[rows][feats].to_numpy(float), y[rows])
    record = {
        "fitted_on": "train+test" if len(rows) > len(tr) else "train",
        "n_fitted_rows": int(len(rows)),
        "n_train_rows": int(len(tr)),
        "n_holdout_rows": int(len(te)) if te is not None else 0,
        "note": (
            "Fitted on every measured row, training split and hold-out together. "
            "The performance figures in this file were measured on the training "
            "split alone - they estimate how well the procedure generalises, not "
            "how well this exact fit does, and this fit has no hold-out left to "
            "check it against."
            if len(rows) > len(tr) else
            "There was no hold-out, so this is the same fit the scores describe."),
    }
    return est, record


def save(run_id: str, candidate_id: str, name: str, note: str = "") -> dict:
    """Refit the chosen model from the run's own artifacts and store it."""
    import joblib

    from . import pipeline

    # Rebuilding the matrix the run scored this model on is subtle enough - first
    # pass, then the recipe fitted on this workflow's training rows, then the
    # pruned near-duplicates put back on the same scale - that it lives in one
    # place. It is shared with the on-demand COBRA battery; two copies would drift
    # and a saved model would quietly stop being the model that was scored.
    built = pipeline.rebuild_model_matrix(run_id, candidate_id)
    results, model, wf = built["results"], built["model"], built["workflow"]
    Xp, Xd_full, pre = built["Xp"], built["Xd_full"], built["preprocessor"]
    y, tr = built["y"], built["train_index"]

    from . import modeling
    te = built["test_index"]
    est, fit_record = _fit_for_prediction(
        model, Xp, y, tr, te, int(results["spec"]["seed"]))

    slug = _slug(name)
    d = SAVED_MODELS_DIR / slug
    n = 2
    while d.exists():
        d = SAVED_MODELS_DIR / f"{slug}-{n}"
        n += 1
    d.mkdir(parents=True)

    # The *full* column set, not the prefiltered one: predicting with this model
    # may need a descriptor the recipe pruned but refinement swapped back in, and
    # transform_extra can only find it if the column survives the reindex.
    joblib.dump({"estimator": est, "preprocessor": pre,
                 "features": model["features"],
                 "descriptor_columns": list(Xd_full.columns)}, d / "model.joblib")

    meta = {
        "name": name,
        "folder": d.name,
        "saved_utc": utc_now(),
        "note": note,
        "outcome": results["outcome"],
        "model": model["model"],
        "model_label": model["model_label"],
        "hyperparameters": model["hyperparameters"],
        "features": model["features"],
        "n_features": model["n_features"],
        # Recomputed from the estimator in this file, not copied from the run:
        # the run's coefficients belong to the train-only fit and would contradict
        # the model that predicts. The train-only pair is kept beside them, since
        # comparing the two is the honest way to see what the extra rows did.
        "equation": modeling.coefficients(est, model["features"]),
        "importances": modeling.importances(est, model["features"]),
        "equation_train_only": model.get("coefficients"),
        "importances_train_only": model.get("importances"),
        "fit": fit_record,
        "fitted_on": fit_record["fitted_on"],
        "performance": {"cv": model.get("cv"), "train": model.get("train"),
                        "test": model.get("test"), "cv_r2": model.get("cv_r2")},
        "validity": model.get("validity"),
        "y_randomisation": {k: v for k, v in (model.get("y_randomisation") or {}).items()
                            if k != "null_distribution"},
        "refinement": {k: v for k, v in (model.get("refinement") or {}).items()
                       if k not in ("trials", "groups_used")},
        "workflow": {"label": wf["label"], "spec": wf["spec"],
                     "split": {k: v for k, v in wf["split"].items()
                               if k not in ("train_index", "test_index")},
                     "preprocessing": wf["preprocessing"],
                     "selection": {k: v for k, v in wf["selection"].items()
                                   if k != "scores"}},
        "training_data": {
            "session_id": results.get("session_id"),
            "n_ligands_total": results["dataset"]["n_ligands"],
            "n_train": int(len(tr)),
            "table_hash": results["dataset"]["table_hash"],
            "outcome_stats": results["dataset"]["outcome_stats"],
            # The EVALUATION training split - what the scores were measured on.
            # Keeps its meaning even though the shipped estimator was fitted on
            # more, so nothing here starts describing a different fit.
            "train_ligands": [results["dataset"]["ligands"][i] for i in tr],
            # What the shipped estimator was actually fitted on. `in_training_set`
            # reads this: with a train+test refit, reporting a held-out molecule as
            # unseen would be false.
            "fitted_ligands": sorted({
                results["dataset"]["ligands"][i]
                for i in (list(tr) + list(te))}),
            "n_fitted": int(len(tr) + len(te)),
            # every ligand this model has already seen a measurement for,
            # including the hold-out split: those are not screening candidates
            "measured_ligands": results["dataset"]["ligands"],
        },
        "feature_provenance": results["feature_provenance"],
        "feature_sets": results["spec"]["feature_sets"],
        "run_id": run_id,
        "candidate_id": candidate_id,
        "code_version": code_version(),
        "environment": environment(),
        "reproduce": [
            f"Run manifest: data/runs/{run_id}/manifest.json",
            f"Descriptor matrix: data/runs/{run_id}/artifacts/descriptor_matrix.csv",
            "Feature database fingerprints are listed under feature_provenance; if "
            "a database has changed since, its hash will no longer match and the "
            "model must be rebuilt.",
        ],
    }
    (d / "metadata.json").write_text(json.dumps(to_jsonable(meta), indent=2), encoding="utf-8")
    return {"folder": d.name, "path": str(d), "metadata": meta}


def _folder(folder: str) -> Path:
    """Resolve a saved-model folder name, refusing anything path-like."""
    name = Path(str(folder)).name
    if name != folder or _slug(name) != name:
        raise KeyError(f"No saved model called '{folder}'")
    d = SAVED_MODELS_DIR / name
    if not (d / "metadata.json").exists():
        raise KeyError(f"No saved model called '{folder}'")
    return d


def list_saved() -> list[dict]:
    out = []
    for d in sorted(SAVED_MODELS_DIR.iterdir(), reverse=True):
        p = d / "metadata.json"
        if not p.exists():
            continue
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        # Widened: every one of these was already in metadata.json and was simply
        # dropped by the projection. Screening needs them to say which data a
        # model came from and how it was split, without opening each folder.
        perf = m.get("performance") or {}
        wf = m.get("workflow") or {}
        td = m.get("training_data") or {}
        out.append({k: m.get(k) for k in
                    ("name", "folder", "saved_utc", "outcome", "model_label",
                     "n_features", "run_id", "feature_sets", "note",
                     "candidate_id", "features", "model",
                     "hyperparameters", "fitted_on")} |
                   {"cv_r2": perf.get("cv_r2"),
                    "test": perf.get("test"),
                    "verdict": (m.get("validity") or {}).get("verdict"),
                    "session_id": td.get("session_id"),
                    "table_hash": td.get("table_hash"),
                    "n_train": td.get("n_train"),
                    "workflow_spec": wf.get("spec"),
                    "split": {k: (wf.get("split") or {}).get(k) for k in
                              ("strategy", "n_train", "n_test",
                               "requested_test_size", "achieved_test_fraction",
                               "grouped_by_ligand")},
                    "saved": True})
    return out


def get_saved(folder: str) -> dict:
    return json.loads((_folder(folder) / "metadata.json").read_text(encoding="utf-8"))


def bundle_from_run(run_id: str, candidate_id: str) -> tuple[dict, dict]:
    """(bundle, meta) for a kept model, without needing it saved to disk.

    Assembled from the same `rebuild_model_matrix` that `save` uses, so a
    prediction from an unsaved model is the *same* prediction a saved one would
    give. Every field `_predict_with` reads comes out of `results.json`, which is
    already on disk - nothing here is invented.
    """
    from . import modeling, pipeline
    built = pipeline.rebuild_model_matrix(run_id, candidate_id)
    results, model, wf = built["results"], built["model"], built["workflow"]
    Xp, tr, y = built["Xp"], built["train_index"], built["y"]
    te = built["test_index"]
    # The same refit `save` does, so an unsaved model and a saved copy still give
    # identical predictions - which is the invariant that lets the screening table
    # offer both.
    est, fit_record = _fit_for_prediction(
        model, Xp, y, tr, te, int((results.get("spec") or {}).get("seed", 0)))
    bundle = {"estimator": est, "preprocessor": built["preprocessor"],
              "features": model["features"],
              "descriptor_columns": list(built["Xd_full"].columns)}
    ligands_all = results["dataset"]["ligands"]
    meta = {
        # A label a chemist can read in a column heading. The run id stays in
        # `run_id` for provenance; "ridge from run-20260827-200411-c95745" as a
        # table header is 40 characters of hash nobody is reading.
        "name": (f"#{model.get('rank')} {model['model_label']}"
                 if model.get("rank") else model["model_label"]),
        "outcome": results["outcome"],
        "model_label": model["model_label"],
        "feature_sets": (results.get("spec") or {}).get("feature_sets") or [],
        "feature_provenance": results["feature_provenance"],
        "performance": {"cv_r2": model.get("cv_r2"),
                        "test": model.get("test")},
        "validity": model.get("validity"),
        "training_data": {
            "session_id": results.get("session_id"),
            "table_hash": results["dataset"]["table_hash"],
            "outcome_stats": results["dataset"]["outcome_stats"],
            "train_ligands": [ligands_all[i] for i in tr],
            "fitted_ligands": sorted({ligands_all[i]
                                      for i in (list(tr) + list(te))}),
            "n_fitted": int(len(tr) + len(te)),
            "measured_ligands": ligands_all,
        },
        "equation": modeling.coefficients(est, model["features"]),
        "equation_train_only": model.get("coefficients"),
        "fit": fit_record,
        "fitted_on": fit_record["fitted_on"],
        "run_id": run_id, "candidate_id": candidate_id,
        "workflow": {"spec": wf.get("spec")},
        "saved": False,
    }
    return bundle, meta


def predict_from_run(run_id: str, candidate_id: str,
                     ligands: list[str]) -> dict:
    """Screen with a kept model that was never saved."""
    bundle, meta = bundle_from_run(run_id, candidate_id)
    out = _predict_with(bundle, meta, ligands)
    out["model"]["run_id"] = run_id
    out["model"]["candidate_id"] = candidate_id
    out["model"]["saved"] = False
    return out


def predict(folder: str, ligands: list[str]) -> dict:
    """Apply a saved model to new ligands, refusing quietly-wrong answers.

    Descriptors are rebuilt from the same feature databases. If a database has
    changed since the model was saved, that is reported rather than ignored.
    """
    import joblib

    d = _folder(folder)
    meta = get_saved(folder)
    bundle = joblib.load(d / "model.joblib")
    return _predict_with(bundle, meta, ligands, folder=folder)


def _predict_with(bundle: dict, meta: dict, ligands: list[str],
                  folder: str | None = None) -> dict:
    """Predict with an already-loaded estimator, from disk or rebuilt in memory.

    Split out of `predict` so a **kept model that was never saved** can be
    screened: `pipeline.rebuild_model_matrix` reconstructs the exact matrix the run
    scored, and refitting the estimator on it is four lines. Everything below - the
    database-drift check, the pruned-twin `transform_extra` fallback,
    `within_training_range`, `already_measured` - is the same either way, and it was
    the only reason screening was limited to saved models.
    """
    # Pinned to the columns this model was fitted on, which is not the same as
    # "every column the database has". It matters twice: the model must never be
    # handed a descriptor it never saw, and a candidate whose only gaps are in
    # columns this model does not use should still be predictable - with the
    # unpinned build it was discarded for a gap that could not affect it.
    X, record = features.build_matrix(
        ligands, meta["feature_sets"], drop_incomplete=True,
        keep_columns=bundle.get("descriptor_columns"))
    drift = []
    saved_fps = {f["feature_set"]: f for f in meta["feature_provenance"]["feature_sets"]}
    for fp in record["feature_sets"]:
        old = saved_fps.get(fp["feature_set"])
        if not old:
            continue
        if fp.get("layout") == "append-only-batches" and old.get("store"):
            # An append-only store can say precisely what changed, so growth is
            # reported as growth rather than as an unexplained mismatch.
            diff = featurestore.compare(old["store"], fp["store"])
            if diff:
                drift.append({"feature_set": fp["feature_set"],
                              "saved_version": old["store"].get("version"),
                              "current_version": fp["store"].get("version"),
                              "provenance_intact": diff["provenance_intact"],
                              **diff})
        elif old.get("data_file_sha256_16") != fp.get("data_file_sha256_16"):
            drift.append({"feature_set": fp["feature_set"],
                          "saved_version": old.get("version"),
                          "current_version": fp.get("version"),
                          "provenance_intact": False,
                          "message": "This feature database has changed since the "
                                     "model was saved, and a single-file database "
                                     "cannot say how. Predictions may not be "
                                     "comparable with the reported performance."})

    kept = X["ligand_smiles"].tolist()
    if not kept:
        return {
            "model": {"name": meta["name"], "folder": folder,
                      "outcome": meta["outcome"], "model_label": meta["model_label"],
                      "cv_r2": (meta.get("performance") or {}).get("cv_r2")},
            "n_requested": len(ligands), "n_predicted": 0,
            "n_skipped_no_descriptors": len(ligands),
            "skipped": list(ligands[:100]), "database_drift": drift,
            "predictions": [], "generated_utc": utc_now(),
            "message": "None of these ligands have descriptors in "
                       f"{', '.join(meta['feature_sets'])}, so nothing could be "
                       "predicted. Request the calculations first.",
        }

    Xd = X.drop(columns=["ligand_smiles"]).reindex(columns=bundle["descriptor_columns"])
    Xp = bundle["preprocessor"].transform(Xd)
    # A refined model can use a descriptor the recipe pruned; the saved
    # preprocessor carries the statistics to put it back on the same scale.
    extra = [c for c in bundle["features"] if c not in Xp.columns]
    if extra:
        Xp = pd.concat([Xp, bundle["preprocessor"].transform_extra(Xd, extra)],
                       axis=1)
    A = Xp[bundle["features"]].to_numpy(float)

    est = bundle["estimator"]
    pred = np.asarray(est.predict(A), float).ravel()
    sigma = None
    try:
        _, s = est.predict(A, return_std=True)   # Gaussian process only
        sigma = np.asarray(s, float).ravel()
    except Exception:
        pass

    stats = meta["training_data"]["outcome_stats"]
    inside = (pred >= stats["min"] - 2 * stats["std"]) & \
             (pred <= stats["max"] + 2 * stats["std"])
    td = meta["training_data"]
    # What the estimator was fitted on, which with a train+test refit is more than
    # the evaluation training split. Older bundles have no `fitted_ligands`, so
    # they fall back to the split - correct for them, since they were train-only.
    train_set = set(td.get("fitted_ligands") or td["train_ligands"])
    # older bundles have no "measured_ligands"; fall back to the train split
    measured = set(td.get("measured_ligands") or train_set)

    rows = [{
        "ligand_smiles": lg,
        "prediction": round(float(pred[i]), 3),
        "uncertainty": round(float(sigma[i]), 3) if sigma is not None else None,
        "in_training_set": lg in train_set,
        "already_measured": lg in measured,
        "within_training_range": bool(inside[i]),
    } for i, lg in enumerate(kept)]

    return {
        "model": {"name": meta["name"], "folder": folder,
                  "outcome": meta["outcome"], "model_label": meta["model_label"],
                  "cv_r2": (meta.get("performance") or {}).get("cv_r2")},
        "n_requested": len(ligands),
        "n_predicted": len(rows),
        "n_skipped_no_descriptors": len(ligands) - len(rows),
        "skipped": [lg for lg in ligands if lg not in set(kept)][:100],
        "database_drift": drift,
        "predictions": sorted(rows, key=lambda r: -r["prediction"]),
        "generated_utc": utc_now(),
    }
