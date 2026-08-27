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

from . import features, featurestore, workflows
from .paths import RUNS_DIR, SAVED_MODELS_DIR
from .provenance import code_version, environment, to_jsonable, utc_now


def _slug(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "-", name.strip()).strip("-")
    return s or "model"


def save(run_id: str, candidate_id: str, name: str, note: str = "") -> dict:
    """Refit the chosen model from the run's own artifacts and store it."""
    import joblib

    run_dir = RUNS_DIR / run_id
    results = json.loads((run_dir / "results.json").read_text())
    model = next((m for m in results["models"] if m["candidate_id"] == candidate_id), None)
    if model is None:
        raise KeyError(f"Model {candidate_id} is not among the kept models of {run_id}")

    wf = next(w for w in results["workflows"] if w["workflow_id"] == model["workflow_id"])
    X = pd.read_csv(run_dir / "artifacts" / "descriptor_matrix.csv")
    table = pd.read_csv(run_dir / "artifacts" / "modelling_table.csv")
    y = table[results["outcome"]].to_numpy(float)
    Xd = X.drop(columns=["ligand_smiles"])
    tr = np.array(wf["split"]["train_index"], int)

    # Rebuild the matrix exactly as the run did, in the same order: the first pass
    # over the whole table, then the recipe fitted on this workflow's training
    # rows, then the pruned near-duplicates put back on the same scale. A refined
    # model's feature list can name one of those, and it has to resolve here or
    # the saved model is not the model that was scored.
    Xd_full = Xd
    pf = results.get("prefilter")
    if pf and pf.get("kept_columns"):
        Xd = Xd[[c for c in pf["kept_columns"] if c in Xd.columns]]
    pre = workflows.Preprocessor(
        workflows.PREPROCESSING[wf["spec"]["preprocessing"]]["steps"]).fit(
            Xd.iloc[tr], scale_reference=Xd_full.iloc[tr])
    Xp = pre.transform(Xd)
    extra = [c for c in model["features"] if c not in Xp.columns]
    if extra:
        Xp = pd.concat([Xp, pre.transform_extra(Xd_full, extra)], axis=1)
    missing = [c for c in model["features"] if c not in Xp.columns]
    if missing:
        raise KeyError(
            f"Cannot rebuild this model: {len(missing)} of its descriptors are "
            f"not reconstructible from the run's descriptor matrix - "
            f"{', '.join(c.split('::')[-1] for c in missing[:3])}. The run's "
            f"artifacts may be from an older version.")

    from . import modeling
    est = modeling.build(model["model"], model["hyperparameters"],
                        int(results["spec"]["seed"]))
    est.fit(Xp.iloc[tr][model["features"]].to_numpy(float), y[tr])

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
        "equation": model.get("coefficients"),
        "importances": model.get("importances"),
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
            "train_ligands": [results["dataset"]["ligands"][i] for i in tr],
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
    (d / "metadata.json").write_text(json.dumps(to_jsonable(meta), indent=2))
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
            m = json.loads(p.read_text())
        except Exception:
            continue
        out.append({k: m.get(k) for k in
                    ("name", "folder", "saved_utc", "outcome", "model_label",
                     "n_features", "run_id", "feature_sets", "note")} |
                   {"cv_r2": (m.get("performance") or {}).get("cv_r2"),
                    "verdict": (m.get("validity") or {}).get("verdict")})
    return out


def get_saved(folder: str) -> dict:
    return json.loads((_folder(folder) / "metadata.json").read_text())


def predict(folder: str, ligands: list[str]) -> dict:
    """Apply a saved model to new ligands, refusing quietly-wrong answers.

    Descriptors are rebuilt from the same feature databases. If a database has
    changed since the model was saved, that is reported rather than ignored.
    """
    import joblib

    d = _folder(folder)
    meta = get_saved(folder)
    bundle = joblib.load(d / "model.joblib")

    X, record = features.build_matrix(ligands, meta["feature_sets"],
                                      drop_incomplete=True)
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
    train_set = set(meta["training_data"]["train_ligands"])
    # older bundles have no "measured_ligands"; fall back to the train split
    measured = set(meta["training_data"].get("measured_ligands") or train_set)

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
