"""Which models exist, and which data each one came from.

Screening starts from a question the app could not answer: *given this file and
these descriptor databases, what has been modelled on it?* Runs and saved models
were listed separately, neither carried the identity of the data, and the only
grouping on offer was the project name.

**The project name is not an identity.** It is free text, editable after the fact,
and `sessions.py` says so outright - two projects may share one. `session_id` is
immutable and exact but too narrow: re-uploading the same file mints a new session,
and one physical file was measured here across **four** sessions, two of them under
different project names. So an origin is keyed on the **file's own hash**
(`file.sha256_16`), and runs are joined to it through `spec.session_id`.

Within an origin, the run's `dataset.table_hash` is the badge that says whether two
models are *comparable*: it is the hash of the modelling subset, so it collapses
across re-uploads and differs when the outcome or the row filter differ. Two runs
on one file with different outcomes are not comparable even though the origin is
the same, which is why `outcome` is part of the filter rather than a column.

A run whose session directory has been deleted keeps its `session_id` but can no
longer be resolved to a file. Those are collected under an "origin unknown" bucket
rather than dropped.
"""
from __future__ import annotations

from . import pipeline, sessions, store

UNKNOWN = "unknown"


def hyperparameter_label(hp) -> str:
    """`alpha=10.0`, `n_neighbors=2, weights=distance`, or "" for a model with none.

    Rendered because its absence was the single reason models looked identical.
    Measured on real runs: ridge α over {0.01 … 100} spans CV R² 0.076 → 0.430 with
    the same descriptors, the same split and the same folds, and kNN's
    `n_neighbors`/`weights` spans 0.594 → 0.663. Four columns said "the same" while
    one unshown field said otherwise.
    """
    if not hp:
        return ""
    return ", ".join(f"{k}={v}" for k, v in sorted(hp.items()))


def replicate_fact(run: dict) -> str:
    """How the outcome column was preprocessed, from the run's OWN record.

    `replicate_policy` lives only in mutable session state - a later re-confirm of
    the mapping overwrites it - so reading it there would let a run's label change
    after the fact. `n_rows` vs `n_ligands` is in the manifest and cannot: if they
    differ, every row was kept; if they match, repeats were collapsed (or there
    were none). That is less specific than "mean" versus "median" and it is
    faithful, which matters more.
    """
    rows, mols = run.get("n_rows"), run.get("n_ligands")
    if not rows or not mols:
        return "unknown (older run)"
    if rows > mols:
        return f"all rows kept ({rows} for {mols} molecules)"
    return f"one row per molecule ({mols})"


def origin_key(session: dict) -> str:
    """Which data origin a session belongs to.

    The **file's own hash**, never the project name and never the session id.
    A project name is free text, editable after upload, and `sessions.py` states
    outright that two projects may share one - so grouping on it silently merges
    two datasets that happen to be named alike, and splits one that was renamed.
    A session id is exact but too narrow: each upload of the same file mints a new
    one, and a single file here spans dozens.
    """
    return session.get("file_sha256_16") or UNKNOWN


def origins() -> dict:
    """One entry per physical file, with the sessions and runs that belong to it."""
    ses = sessions.list_sessions()
    by_session = {s["session_id"]: s for s in ses}

    groups: dict[str, dict] = {}
    for s in ses:
        key = origin_key(s)
        g = groups.setdefault(key, {
            "file_sha256_16": key, "files": [], "sessions": [],
            "project_names": [], "runs": [], "outcomes": [], "feature_sets": [],
        })
        if s.get("file") and s["file"] not in g["files"]:
            g["files"].append(s["file"])
        if s.get("project_name") and s["project_name"] not in g["project_names"]:
            g["project_names"].append(s["project_name"])
        g["sessions"].append(s["session_id"])

    for r in pipeline.list_runs():
        s = by_session.get(r.get("session_id") or "")
        key = origin_key(s or {})
        g = groups.setdefault(key, {
            "file_sha256_16": key, "files": [], "sessions": [],
            "project_names": [], "runs": [], "outcomes": [], "feature_sets": [],
        })
        g["runs"].append(r)
        if r.get("outcome") and r["outcome"] not in g["outcomes"]:
            g["outcomes"].append(r["outcome"])
        for fs in (r.get("feature_sets") or []):
            if fs not in g["feature_sets"]:
                g["feature_sets"].append(fs)

    out = []
    for key, g in groups.items():
        completed = [r for r in g["runs"] if r.get("status") == "completed"]
        if not completed:
            continue          # nothing to screen from
        out.append({
            "file_sha256_16": key,
            # The label a chemist recognises: the project name if there is one,
            # else the filename. Shown, never matched on.
            "label": (g["project_names"][0] if g["project_names"]
                      else (g["files"][0] if g["files"] else key)),
            "files": g["files"],
            "project_names": g["project_names"],
            "n_sessions": len(g["sessions"]),
            "sessions": g["sessions"],
            "n_runs": len(completed),
            "outcomes": sorted(g["outcomes"]),
            "feature_sets": sorted(g["feature_sets"]),
            "table_hashes": sorted({r.get("table_hash") for r in completed
                                    if r.get("table_hash")}),
            "latest_run_utc": max((r.get("created_utc") or "") for r in completed),
        })
    out.sort(key=lambda o: o["latest_run_utc"], reverse=True)
    return {"origins": out, "n_origins": len(out)}


def _split_of(wf: dict) -> dict:
    sp = (wf or {}).get("split") or {}
    return {k: sp.get(k) for k in
            ("strategy", "n_train", "n_test", "requested_test_size",
             "achieved_test_fraction", "honours_test_size", "grouped_by_ligand",
             "test_size_reason")}


# Everything that can make two otherwise-alike models score differently. Grouping
# on all of it means a "repeat" is a genuine re-run of one configuration and
# nothing else - measured on real data, the near-duplicates differ by
# hyperparameters (ridge alpha spanning CV R2 0.076 to 0.430), by split strategy,
# by fold count, or by the code that produced them.
REPEAT_KEYS = ("outcome", "model", "hyperparameters_label", "selection",
               "preprocessing", "n_features", "split_strategy", "cv_folds",
               "table_hash", "code")


def _repeat_key(m: dict) -> tuple:
    return tuple(str(m.get(k)) for k in REPEAT_KEYS) + (
        tuple(m.get("features") or []),)


def collapse_repeats(models: list[dict]) -> dict:
    """Merge rows identical in every field that could explain a score difference.

    Deliberately strict. The complaint that prompted this was rows that *looked*
    identical, and they were not: the table simply was not showing the
    hyperparameters. Grouping on the visible columns alone would average a
    barely-penalised ridge with a heavily-penalised one and report a number
    describing neither.
    """
    groups: dict[tuple, list[dict]] = {}
    for m in models:
        groups.setdefault(_repeat_key(m), []).append(m)

    out = []
    for members in groups.values():
        if len(members) == 1:
            out.append({**members[0], "n_repeats": 1})
            continue
        rep = dict(max(members, key=lambda m: m.get("created_utc") or ""))
        for field in ("cv_r2", "test_q2", "test_r2", "cv_rmse", "p_value"):
            vals = [m[field] for m in members
                    if m.get(field) is not None]
            rep[field] = round(sum(vals) / len(vals), 4) if vals else None
            rep[f"{field}_spread"] = (round(max(vals) - min(vals), 4)
                                      if len(vals) > 1 else None)
        rep["n_repeats"] = len(members)
        rep["repeat_runs"] = sorted({m["run_id"] for m in members if m.get("run_id")})
        # Any of them saved is enough to screen with, and it is the reproducible
        # one, so prefer it.
        saved = next((m for m in members if m.get("saved")), None)
        rep["saved"] = bool(saved)
        rep["saved_folder"] = (saved or {}).get("saved_folder")
        rep["saved_name"] = (saved or {}).get("saved_name")
        rep["note"] = (
            f"{len(members)} runs of the identical configuration, averaged. They "
            f"agree on the model, its hyperparameters, the selection, the "
            f"preprocessing, the descriptors, the split, the folds, the modelling "
            f"table and the code that produced them - so a difference between them "
            f"is run-to-run variation, not a different model.")
        out.append(rep)
    merged = sum(1 for g in groups.values() if len(g) > 1)
    return {"models": out, "n_models": len(out),
            "n_groups_merged": merged,
            "n_rows_merged": sum(len(g) for g in groups.values() if len(g) > 1),
            "grouped_on": list(REPEAT_KEYS) + ["features"]}


def models_for(file_hash: str | None = None,
               feature_sets: list[str] | None = None,
               outcome: str | None = None,
               collapse: bool = False) -> dict:
    """Every kept model of every matching run, plus every saved model.

    Exhaustive by design - no top-N. The interface sorts it; truncating here would
    make "ranked by CV R2" a claim about a sample rather than about the runs.
    """
    want_fs = set(feature_sets or [])
    idx = origins()["origins"]
    chosen = [o for o in idx
              if file_hash in (None, "", o["file_sha256_16"])]
    session_ids = {sid for o in chosen for sid in o["sessions"]}

    saved_by_cid = {}
    for m in store.list_saved():
        if m.get("candidate_id"):
            saved_by_cid.setdefault(m["candidate_id"], m)

    rows: list[dict] = []
    skipped: list[dict] = []
    # `origins()` does not carry the raw run dicts through, so read them again
    for run in pipeline.list_runs():
        if run.get("status") != "completed":
            continue
        if session_ids and run.get("session_id") not in session_ids:
            continue
        if outcome and run.get("outcome") != outcome:
            continue
        run_fs = set(run.get("feature_sets") or [])
        if want_fs and not want_fs.issubset(run_fs):
            skipped.append({"run_id": run["run_id"],
                            "reason": "does not use every descriptor database asked "
                                      "for",
                            "feature_sets": sorted(run_fs)})
            continue
        try:
            res = pipeline.load_results(run["run_id"])
        except Exception as exc:
            skipped.append({"run_id": run["run_id"], "reason": str(exc)})
            continue
        wfs = {w["workflow_id"]: w for w in res.get("workflows") or []}
        for m in res.get("models") or []:
            wf = wfs.get(m.get("workflow_id")) or {}
            saved = saved_by_cid.get(m.get("candidate_id"))
            rows.append({
                "key": f"{run['run_id']}:{m['candidate_id']}",
                "run_id": run["run_id"],
                "candidate_id": m["candidate_id"],
                "project_name": run.get("project_name"),
                "created_utc": run.get("created_utc"),
                "table_hash": run.get("table_hash"),
                "outcome": res.get("outcome"),
                "feature_sets": sorted(run_fs),
                "rank_in_run": m.get("rank"),
                "model": m.get("model"),
                "model_label": m.get("model_label"),
                "hyperparameters": m.get("hyperparameters"),
                "hyperparameters_label": hyperparameter_label(m.get("hyperparameters")),
                # Two runs can differ only in the code that produced them: a lasso
                # model's CV R2 stepped 0.8401 -> 0.8355 -> 0.7831 -> 0.7794 across
                # 39 runs while its hold-out numbers never moved, and the first of
                # those steps happened under the SAME git commit. Only the per-file
                # hashes catch an uncommitted edit.
                "code": (run.get("code_version") or {}).get("source_hash"),
                "git_commit": (run.get("code_version") or {}).get("git_commit"),
                "labels": replicate_fact(run),
                # What the estimator that PREDICTS was fitted on, which is not the
                # split the scores were measured on. Carried so the table never
                # ranks a refitted model against a train-only one on numbers that
                # mean different things.
                "fitted_on": ("train+test"
                              if (wf.get("split") or {}).get("n_test") else "train"),
                "n_rows": run.get("n_rows"),
                "n_molecules": run.get("n_ligands"),
                "selection": (wf.get("selection") or {}).get("method")
                             or (wf.get("spec") or {}).get("selection"),
                "preprocessing": (wf.get("spec") or {}).get("preprocessing"),
                "features": m.get("features"),
                "n_features": m.get("n_features"),
                "cv_r2": m.get("cv_r2"),
                "cv_r2_before_refinement": m.get("cv_r2_nested_before_refinement"),
                "cv_r2_is_optimised": bool(m.get("cv_r2_is_optimised")),
                "cv_rmse": (m.get("cv") or {}).get("rmse"),
                "cv_folds": (m.get("cv") or {}).get("folds"),
                "test_q2": (m.get("test") or {}).get("q2_external"),
                "test_r2": (m.get("test") or {}).get("r2"),
                "p_value": (m.get("y_randomisation") or {}).get("p_value"),
                "verdict": (m.get("validity") or {}).get("verdict"),
                "pcs": (m.get("cobra") or {}).get("pcs") or {},
                "split": _split_of(wf),
                # Flattened copies, because the table sorts on a flat key. Sorting
                # would otherwise silently do nothing for these three columns.
                "split_strategy": _split_of(wf).get("strategy"),
                "split_n_train": _split_of(wf).get("n_train"),
                "split_achieved": _split_of(wf).get("achieved_test_fraction"),
                "n_train": m.get("n_train"),
                # Saved or not: an unsaved model is still screenable, because the
                # estimator is refitted from the run. The marker is here so a
                # prediction can be made reproducible on request.
                "saved": bool(saved),
                "saved_folder": (saved or {}).get("folder"),
                "saved_name": (saved or {}).get("name"),
            })

    # Saved models whose run has gone, or which came from a run this filter
    # excluded: still offered, since the estimator is on disk.
    seen = {r["candidate_id"] for r in rows}
    for m in store.list_saved():
        if m.get("candidate_id") in seen:
            continue
        if outcome and m.get("outcome") != outcome:
            continue
        msf = set(m.get("feature_sets") or [])
        if want_fs and not want_fs.issubset(msf):
            continue
        if session_ids and m.get("session_id") not in session_ids:
            continue
        rows.append({
            "key": f"saved:{m['folder']}",
            "run_id": m.get("run_id"), "candidate_id": m.get("candidate_id"),
            "project_name": None, "created_utc": m.get("saved_utc"),
            "table_hash": m.get("table_hash"), "outcome": m.get("outcome"),
            "feature_sets": sorted(msf),
            "rank_in_run": None,
            "model": m.get("model"), "model_label": m.get("model_label"),
            "hyperparameters": m.get("hyperparameters"),
            "hyperparameters_label": hyperparameter_label(m.get("hyperparameters")),
            "code": None, "git_commit": None,
            "labels": "unknown (saved model)",
            "fitted_on": m.get("fitted_on") or "train (saved before 2026-09)",
            "n_rows": None, "n_molecules": None,
            "selection": (m.get("workflow_spec") or {}).get("selection"),
            "preprocessing": (m.get("workflow_spec") or {}).get("preprocessing"),
            "features": m.get("features"), "n_features": m.get("n_features"),
            "cv_r2": m.get("cv_r2"), "cv_r2_before_refinement": None,
            "cv_r2_is_optimised": False, "cv_rmse": None, "cv_folds": None,
            "test_q2": (m.get("test") or {}).get("q2_external"),
            "test_r2": (m.get("test") or {}).get("r2"),
            "p_value": None, "verdict": m.get("verdict"), "pcs": {},
            "split": m.get("split") or {},
            "split_strategy": (m.get("split") or {}).get("strategy"),
            "split_n_train": (m.get("split") or {}).get("n_train"),
            "split_achieved": (m.get("split") or {}).get("achieved_test_fraction"),
            "n_train": m.get("n_train"),
            "saved": True, "saved_folder": m.get("folder"),
            "saved_name": m.get("name"),
            "note": "saved model; its run is not in this selection",
        })

    collapsed = collapse_repeats(rows) if collapse else None
    if collapsed:
        rows = collapsed["models"]
    outcomes = sorted({r["outcome"] for r in rows if r.get("outcome")})
    return {
        "models": rows,
        "n_models": len(rows),
        "collapsed": collapsed and {k: v for k, v in collapsed.items()
                                    if k != "models"},
        "n_saved": sum(1 for r in rows if r["saved"]),
        "outcomes": outcomes,
        # Said explicitly, because CV R2 is not comparable across outcomes and the
        # table is ranked by it. The interface filters rather than mixing.
        "mixed_outcomes": len(outcomes) > 1,
        "table_hashes": sorted({r["table_hash"] for r in rows if r.get("table_hash")}),
        "skipped_runs": skipped,
        "filter": {"file_sha256_16": file_hash,
                   "feature_sets": sorted(want_fs), "outcome": outcome},
        "note": "Exhaustive: every kept model of every matching run, plus every "
                "saved model. Nothing is truncated, so a sort is a statement "
                "about all of them.",
    }
