"""HTTP layer. Thin on purpose: every endpoint delegates to one module."""
from __future__ import annotations

import json
import re
import tempfile
import threading
import traceback
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import (cache, chem, depict, export, features, featurestore, ingest,
               interactive, modeling, pipeline, plots, prefilter, runtime,
               sessions, store, validity, workflows)
from .paths import FRONTEND_DIR, RUNS_DIR
from .provenance import to_jsonable

app = FastAPI(title="Ligand correlation workbench")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
_RUNNING: dict[str, dict] = {}


def ok(payload) -> JSONResponse:
    return JSONResponse(to_jsonable(payload))


def _as_400(exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=400, content={
        "error": str(exc) or type(exc).__name__,
        "detail": traceback.format_exc().splitlines()[-4:],
    })


# Handlers are registered for the specific things that go wrong in normal use.
# A genuine bug still surfaces as a 500 with a traceback in the terminal, which
# is what you want while developing.
@app.exception_handler(ValueError)
async def on_value_error(request, exc):
    return _as_400(exc)


@app.exception_handler(KeyError)
async def on_key_error(request, exc):
    return JSONResponse(status_code=404, content={"error": f"Not found: {exc}"})


@app.exception_handler(FileNotFoundError)
async def on_missing_file(request, exc):
    return JSONResponse(status_code=409, content={"error": str(exc)})


@app.exception_handler(OSError)
async def on_os_error(request, exc):
    # A folder that exists but cannot be read - a permission prompt not yet
    # answered, or a cloud path macOS is refusing - is the user's problem to
    # fix, not a crash.
    return JSONResponse(status_code=409, content={
        "error": f"Could not read from disk: {exc}"})


@app.exception_handler(ImportError)
async def on_import_error(request, exc):
    return JSONResponse(status_code=409, content={
        "error": f"A required package is missing: {exc}"})


SAFE_ID = re.compile(r"[A-Za-z0-9_.-]+")


def _safe_id(name: str, value: str) -> str:
    """Anything that becomes part of a file path is checked first."""
    s = str(value)
    if not SAFE_ID.fullmatch(s) or ".." in s or len(s) > 128 or s == ".":
        raise HTTPException(400, f"'{s[:60]}' is not a valid {name}")
    return s


def _clean(session_id: str) -> dict:
    """The tidy table's summary, or a clear message that mapping is unconfirmed."""
    state = sessions.get(session_id)
    if not state.get("clean"):
        raise HTTPException(409, "Confirm the column mapping for this file first.")
    return state["clean"]


# --------------------------------------------------------------------------- #
# frontend
# --------------------------------------------------------------------------- #
@app.get("/")
def index():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/status")
def status():
    return ok({
        "rdkit": chem.rdkit_available(),
        "cache": cache.stats(),
        "n_feature_sets": len(features.list_sets()),
        "n_sessions": len(sessions.list_sessions()),
        "n_runs": len(pipeline.list_runs()),
    })


# --------------------------------------------------------------------------- #
# 1. upload and column mapping
# --------------------------------------------------------------------------- #
@app.post("/api/upload")
async def upload(file: UploadFile = File(...), sheet: str | None = Form(None),
                 header_row: int | None = Form(None)):
    """Read an uploaded table. `sheet` and `header_row` are usually left alone.

    Both can be corrected afterwards through /reread, which is the same code
    path — no need to re-upload the file to try a different sheet.
    """
    suffix = Path(file.filename or "data.csv").suffix or ".csv"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)
    try:
        state = sessions.create(tmp_path, file.filename or f"data{suffix}",
                                sheet or None, header_row)
    finally:
        tmp_path.unlink(missing_ok=True)
    return ok(state)


@app.post("/api/sessions/{session_id}/reread")
def reread_session(session_id: str, body: dict):
    """Re-read the stored file from another sheet, or another header row."""
    row = body.get("header_row")
    return ok(sessions.reread(session_id, body.get("sheet") or None,
                              None if row in (None, "") else int(row)))


@app.post("/api/sessions/{session_id}/mapping")
def set_mapping(session_id: str, body: dict):
    policy = body.pop("replicate_policy", "mean")
    return ok(sessions.set_mapping(session_id, body, policy))


@app.get("/api/sessions")
def list_sessions():
    return ok(sessions.list_sessions())


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str):
    return ok(sessions.get(session_id))


# --------------------------------------------------------------------------- #
# 2. feature databases
# --------------------------------------------------------------------------- #
@app.get("/api/depict")
def depict_one(smiles: str, width: int = 260, height: int = 200,
               highlight: str | None = None):
    """One ligand as SVG. Always 200: an unreadable structure draws a note."""
    return Response(depict.svg(smiles, width, height, highlight),
                    media_type="image/svg+xml",
                    headers={"Cache-Control": "public, max-age=86400"})


def _labels(series) -> list[str | None]:
    """A column as strings, with blanks kept blank rather than becoming "nan"."""
    return [None if pd.isna(v) else str(v) for v in series.tolist()]


@app.get("/api/sessions/{session_id}/structures")
def session_structures(session_id: str, width: int = 210, height: int = 165,
                       limit: int = 400, column: str | None = None):
    """Structures for the ligands in an uploaded table, in table order.

    A table of SMILES cannot be checked by eye; a page of structures can. This
    is where a stripped stereocentre, a wrong header row or a pasted-in wrong
    ligand shows up — all of which are reasons to look *before* confirming the
    mapping, so this deliberately does not require a confirmed one. Pass
    `column` to draw whichever column is selected in the interface right now.
    """
    state = sessions.get(session_id)
    clean = state.get("clean")
    mapping = state.get("mapping") or {}
    col = column or mapping.get("ligand")

    if clean and not column:
        table = sessions.clean_table(session_id)
        ligands = table["ligand_smiles"].tolist()
        names = (_labels(table["ligand_name"])
                 if "ligand_name" in table.columns else [None] * len(ligands))
        source = "the confirmed table, one row per ligand"
    elif col:
        table = sessions.raw_table(session_id)
        if col not in table.columns:
            raise HTTPException(400, (
                f"'{col}' is not a column in this file, which has "
                f"{len(table.columns)} columns. Choose the one holding the "
                f"ligand SMILES."))
        ligands = _labels(table[col])
        name_col = mapping.get("ligand_name")
        names = (_labels(table[name_col]) if name_col in table.columns
                 else [None] * len(ligands))
        source = f"column '{col}' of the file as uploaded, one row per experiment"
    else:
        raise HTTPException(400, (
            "No ligand column has been chosen yet, so there is nothing to draw. "
            "Pick the column of ligand SMILES under 'Which column is which'."))

    return ok({**depict.gallery(ligands, names, width, height, limit),
               "column": col, "source": source,
               "confirmed_mapping": bool(clean)})


@app.get("/api/sessions/{session_id}/group-columns")
def session_group_columns(session_id: str):
    """Columns usable for leave-one-group-out, with their values.

    Without this the interface had no way to name the column, so choosing that
    split sent an empty one and the run died partway through.
    """
    _clean(session_id)                     # 409 if the mapping is unconfirmed
    return ok(sessions.group_column_candidates(session_id))


@app.get("/api/features")
def feature_catalog():
    return ok({"feature_sets": features.catalog(),
               "calculation_requests": features.list_requests()})


@app.get("/api/features/descriptor-names")
def descriptor_names(feature_sets: str = "", q: str = "", limit: int = 4000):
    """Every descriptor in the chosen databases, with its group and axes.

    Feeds the "chemist's choice" selection: the names here are the prefixed
    matrix column names, so what is ticked is exactly what `select_features`
    receives. Anything else would be matched by text and silently miss.
    """
    keys = [k for k in (feature_sets or "").split(",") if k.strip()]
    needle = q.strip().lower()
    items, groups = [], {}
    for key in keys:
        fs = features.get_set(_safe_id("descriptor database", key.strip()))
        for group, cols in fs.groups().items():
            for c in cols:
                name = f"{fs.key}::{c}"
                if needle and needle not in c.lower():
                    continue
                items.append({"name": name, "descriptor": c,
                              "set": fs.key, "group": group})
        groups[fs.key] = sorted(fs.groups())
    return ok({"items": items[:int(limit)], "n_total": len(items),
               "truncated": len(items) > int(limit),
               "groups_by_set": groups})


@app.get("/api/features/{key}")
def feature_detail(key: str):
    fs = features.get_set(key)
    return ok({**fs.summary(), "metadata": fs.meta,
               "descriptor_groups": fs.groups(),
               "fingerprint": fs.fingerprint()})


@app.post("/api/features/connect")
def connect_features(body: dict):
    """Point a database name at a folder elsewhere on this machine."""
    return ok(features.connect(body["key"], body["path"], body.get("note", "")))


@app.post("/api/features/{key}/disconnect")
def disconnect_features(key: str):
    return ok(features.disconnect(key))


@app.get("/api/features/{key}/verify")
def verify_features(key: str):
    """Re-hash every batch. Slow, and meant to be: run it when in doubt."""
    fs = features.get_set(key)
    if fs.layout != "append-only-batches":
        raise HTTPException(400, f"'{key}' is a single-file database; there are "
                                 f"no batches to verify.")
    return ok(featurestore.verify(fs.root))


@app.get("/api/features/{key}/columns")
def feature_columns(key: str):
    """Which descriptor columns exist in which batches."""
    fs = features.get_set(key)
    if fs.layout != "append-only-batches":
        raise HTTPException(400, f"'{key}' is a single-file database.")
    return ok(featurestore.column_coverage(fs.root))


@app.post("/api/features/{key}/add-batch")
async def add_batch(key: str, file: UploadFile = File(...), note: str = "",
                    added_by: str = ""):
    """Append a table of new or corrected descriptor rows as one batch."""
    suffix = Path(file.filename or "rows.csv").suffix or ".csv"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)
    try:
        table, _info = ingest.read_table(tmp_path)
        return ok(features.add_descriptors(
            key, table, note or f"from {Path(file.filename or '').name}",
            added_by, source=Path(file.filename or "").name))
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/sessions/{session_id}/descriptor-choices")
def descriptor_choices(session_id: str, body: dict):
    """Descriptors a chemist may pick, and the alternatives to each one.

    Two things the plain catalogue could not tell you, both of which depend on
    *this* dataset rather than on the library:

    - **Which descriptors survive the pruning.** Offering a descriptor that the
      first pass has already removed is offering something the model cannot use.
      So the list is the survivors, computed with the pruning the run will
      actually apply.
    - **Which descriptors were discarded as duplicates of each survivor.** That is
      the alternative worth offering: a descriptor pruned for correlating with
      this one measures the same property, so swapping it in asks "which reading
      of this fits better" rather than "does anything else fit better". The
      pipeline serves such a pick through `Preprocessor.transform_extra`, so
      choosing one is not a dead end.

    Which threshold is used, and how binding it is, depends on the plan and is
    reported in `threshold_source`: the first pass runs once over every row and is
    exact, while a preprocessing recipe is refitted inside each fold, so a
    recipe-derived list is a close approximation rather than a promise.
    """
    if not body.get("feature_sets"):
        raise HTTPException(400, "Pick at least one descriptor database first.")
    ligands = _clean(session_id)["ligands"]
    X, rec = features.build_matrix(ligands, body["feature_sets"],
                                   bool(body.get("drop_incomplete", True)))
    Xd = X.drop(columns=["ligand_smiles"]).astype(float)
    n_in = int(Xd.shape[1])

    pf = body.get("prefilter") or None
    recipes = [r for r in (body.get("preprocessing") or []) if r]

    # the correlation threshold that will prune first, and where it comes from
    thr, source = None, "nothing prunes"
    if isinstance(pf, dict) and pf.get("max_correlation") is not None:
        thr, source = float(pf["max_correlation"]), "the first pass"
    recipe_thrs = [float(st.get("threshold", 0.95))
                   for r in recipes
                   for st in workflows.PREPROCESSING.get(r, {}).get("steps", [])
                   if st.get("op") == "drop_correlated"]
    if thr is None and recipe_thrs:
        thr, source = min(recipe_thrs), "the preprocessing recipe"

    dropped_variance: list[str] = []
    if isinstance(pf, dict):
        kept_df, pf_rec = prefilter.apply(
            Xd, float(pf.get("min_variance", prefilter.DEFAULT_MIN_VARIANCE)),
            None)
        dropped_variance = pf_rec["dropped_near_zero_variance"]
        Xd = kept_df

    twin_of: dict[str, tuple[str, float]] = {}
    survivors = list(Xd.columns)
    if thr is not None and len(survivors) > 1:
        corr = prefilter._abs_corr(Xd[survivors])
        dropped, twin_of = prefilter._greedy_correlated(corr, survivors, thr)
        survivors = [c for c in survivors if c not in set(dropped)]

    alternatives: dict[str, list[dict]] = {}
    for dropped_col, (keeper, r) in twin_of.items():
        alternatives.setdefault(keeper, []).append(
            {"name": dropped_col, "descriptor": dropped_col.split("::")[-1],
             "r": round(float(r), 4)})
    for v in alternatives.values():
        v.sort(key=lambda d: -d["r"])

    group_of = {}
    for key in body["feature_sets"]:
        fs = features.get_set(_safe_id("descriptor database", key))
        for g, cols in fs.groups().items():
            for c in cols:
                group_of[f"{fs.key}::{c}"] = g

    items = [{"name": c, "descriptor": c.split("::")[-1],
              "set": c.split("::")[0], "group": group_of.get(c, "ungrouped"),
              "n_alternatives": len(alternatives.get(c, []))}
             for c in survivors]
    return ok({
        "n_in": n_in,
        "n_available": len(items),
        "n_dropped_near_zero_variance": len(dropped_variance),
        "n_dropped_correlated": len(twin_of),
        "correlation_threshold": thr,
        "threshold_source": source,
        "threshold_is_exact": source == "the first pass",
        "first_pass_on": isinstance(pf, dict),
        "items": items,
        "alternatives": alternatives,
        "n_with_alternatives": sum(1 for i in items if i["n_alternatives"]),
    })


@app.post("/api/sessions/{session_id}/prefilter")
def prefilter_preview(session_id: str, body: dict):
    """How many descriptors the first pass would keep, at every threshold.

    Runs before any model, so it is cheap (0.03 s over 512 descriptors) and can
    be re-run as the user drags the threshold. Returns the curve plus the Bokeh
    fragment for it, and the counts at the currently chosen setting.
    """
    if not body.get("feature_sets"):
        raise HTTPException(400, "Pick at least one descriptor database first.")
    ligands = _clean(session_id)["ligands"]
    X, _rec = features.build_matrix(ligands, body["feature_sets"],
                                    bool(body.get("drop_incomplete", True)))
    Xd = X.drop(columns=["ligand_smiles"])
    min_var = float(body.get("min_variance", prefilter.DEFAULT_MIN_VARIANCE))
    max_corr = body.get("max_correlation", prefilter.DEFAULT_MAX_CORRELATION)
    curve = prefilter.curve(Xd, min_variance=min_var)
    at_setting = None
    if max_corr is not None:
        _kept, rec = prefilter.apply(Xd, min_var, float(max_corr))
        at_setting = {k: v for k, v in rec.items()
                      if k not in ("kept_columns", "dropped_correlated",
                                   "dropped_near_zero_variance", "twin_of",
                                   "twin_r", "variance_of_dropped")}
    return ok({**interactive.prefilter_curve(
                   curve, None if max_corr is None else float(max_corr)),
               "variance_curve": prefilter.variance_curve(Xd),
               "at_setting": at_setting})


@app.post("/api/sessions/{session_id}/coverage")
def coverage(session_id: str, body: dict):
    if not body.get("feature_sets"):
        raise HTTPException(400, "Pick at least one descriptor database.")
    cov = features.coverage(_clean(session_id)["ligands"], body["feature_sets"])
    sessions.note(session_id, "coverage_check",
                  {"feature_sets": body.get("feature_sets", []),
                   "n_complete": cov["n_complete"], "n_incomplete": cov["n_incomplete"]})
    return ok(cov)


@app.post("/api/features/virtual-space")
def virtual(body: dict):
    exclude = body.get("exclude") or []
    if body.get("session_id"):
        exclude = _clean(body["session_id"])["ligands"]
    return ok(features.virtual_space(body.get("feature_sets", []), exclude))


@app.post("/api/features/request-calculation")
def request_calc(body: dict):
    """Write a job spec for the ligands this database is missing.

    The missing list is recomputed here rather than taken from the client, so a
    request always covers every gap even when the coverage report shown in the
    interface was truncated for display.
    """
    ligands = body.get("ligands") or []
    columns = body.get("columns") or None
    if body.get("session_id"):
        fs = features.get_set(body["feature_set"])
        c = fs.coverage_for(_clean(body["session_id"])["ligands"])
        ligands = c["absent"] + list(c["partial"])
        if not c["absent"] and c["partial"]:
            # nothing to compute from scratch: only the late-added descriptors
            columns = sorted({col for cols in c["partial"].values() for col in cols})
    res = features.request_calculation(
        ligands, body["feature_set"],
        body.get("requested_by", ""), body.get("note", ""), columns)
    if body.get("session_id"):
        sessions.note(body["session_id"], "calculation_requested", res)
    return ok(res)


# --------------------------------------------------------------------------- #
# 3. workflow catalog
# --------------------------------------------------------------------------- #
@app.get("/api/workflows")
def workflow_catalog():
    return ok({**workflows.catalog(),
               "models": modeling.catalog(),
               "default_workflows": workflows.default_workflows(),
               "default_models": modeling.default_models(),
               "default_thresholds": validity.DEFAULT_THRESHOLDS,
               "plot_kinds": plots.PLOT_KINDS})


# --------------------------------------------------------------------------- #
# 4. estimate and run
# --------------------------------------------------------------------------- #
def _prepare(session_id: str, spec: dict):
    """Shared setup: tidy table, descriptor matrix, aligned outcome."""
    table = sessions.clean_table(session_id)
    X, record = features.build_matrix(table["ligand_smiles"].tolist(),
                                     spec.get("feature_sets", []),
                                     spec.get("drop_incomplete", True))
    sub = table.iloc[X.index].reset_index(drop=True)
    X = X.reset_index(drop=True)
    outcome = spec.get("outcome", "ee")
    if outcome not in sub.columns:
        raise ValueError(f"'{outcome}' is not one of the outcomes in this table")
    mask = sub[outcome].notna().to_numpy()
    return table, X[mask].reset_index(drop=True), sub[mask].reset_index(drop=True), record


def _twin_counts(Xd, spec: dict) -> list[int]:
    """How many near-duplicates each retained descriptor would have discarded.

    Measured at the tightest correlation threshold the plan uses, first pass or
    recipe, since that is the one that decides how many twins exist. Returns one
    count per keeper, so the estimate can be pessimistic about which descriptors
    the model ends up with.
    """
    thresholds = []
    pf = spec.get("prefilter")
    if isinstance(pf, dict) and pf.get("max_correlation") is not None:
        thresholds.append(float(pf["max_correlation"]))
    for wf in spec.get("workflows") or []:
        for step in workflows.PREPROCESSING.get(wf.get("preprocessing"),
                                                {}).get("steps", []):
            if step.get("op") == "drop_correlated":
                thresholds.append(float(step.get("threshold", 0.95)))
    if not thresholds:
        return []
    corr = prefilter._abs_corr(Xd.astype(float))
    cols = list(Xd.columns)
    _drop, twin = prefilter._greedy_correlated(corr, cols, min(thresholds))
    per_keeper: dict[str, int] = {}
    for _d, (keeper, _r) in twin.items():
        per_keeper[keeper] = per_keeper.get(keeper, 0) + 1
    return sorted(per_keeper.values(), reverse=True)


@app.post("/api/sessions/{session_id}/estimate")
def estimate(session_id: str, body: dict):
    spec = {**pipeline.DEFAULT_SPEC, **body}
    spec["workflows"] = spec["workflows"] or workflows.default_workflows()
    spec["models"] = spec["models"] or modeling.default_models()
    _, X, sub, record = _prepare(session_id, spec)
    y = sub[spec["outcome"]].to_numpy(float)
    Xd = X.drop(columns=["ligand_smiles"]).fillna(0.0).to_numpy(float)
    # What sets the refinement cost depends on where the swaps come from. By
    # declared group it is the group sizes; by pruned near-duplicate it is the
    # correlation structure, which has to be measured - cheaply, 0.03 s over 512
    # descriptors, and worth it: the two differ by a factor of thirty here.
    n_feat = workflows.descriptor_cap(len(y), spec.get("max_descriptors"))[0]
    twin_counts = _twin_counts(X.drop(columns=["ligand_smiles"]), spec)
    est = runtime.estimate(spec, Xd, y, record.get("descriptor_groups"),
                           n_feat, twin_counts,
                           n_ligands=int(sub["ligand_smiles"].nunique()))
    dropping = spec.get("drop_incomplete", True)
    return ok({**est, "n_ligands_used": int(len(y)),
               "n_descriptors": int(Xd.shape[1]),
               "n_ligands_dropped": record["n_incomplete"] if dropping else 0,
               "n_ligands_imputed": 0 if dropping else record["n_incomplete"]})


def _background(session_id: str, spec: dict, run_id: str):
    try:
        table = sessions.clean_table(session_id)
        pipeline.run(table, spec, session_id=session_id, run_id=run_id)
        _RUNNING[run_id] = {"status": "completed"}
    except Exception as exc:
        _RUNNING[run_id] = {"status": "failed", "error": str(exc)}


@app.post("/api/sessions/{session_id}/run")
def start_run(session_id: str, body: dict):
    from .provenance import new_id
    spec = {**pipeline.DEFAULT_SPEC, **body}
    run_id = new_id("run")
    pipeline.new_run_dir(run_id)
    pipeline.write_progress(RUNS_DIR / run_id, "queued", 0, 1, "Starting")
    _RUNNING[run_id] = {"status": "running"}
    sessions.note(session_id, "run_started", {"run_id": run_id, "spec": spec})
    threading.Thread(target=_background, args=(session_id, spec, run_id),
                     daemon=True).start()
    return ok({"run_id": run_id, "status": "running"})


@app.get("/api/runs")
def list_runs():
    return ok(pipeline.list_runs())


@app.get("/api/runs/{run_id}/progress")
def progress(run_id: str):
    p = RUNS_DIR / _safe_id("run id", run_id) / "progress.json"
    if not p.exists():
        raise HTTPException(404, f"No run {run_id}")
    live = dict(_RUNNING.get(run_id, {}))
    # deliberately not called "error": the client treats a top-level "error"
    # key as a failed request, which a failed *run* is not
    if "error" in live:
        live["run_error"] = live.pop("error")
    return ok({**json.loads(p.read_text()), **live})


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    return ok(pipeline.load_results(_safe_id("run id", run_id)))


@app.get("/api/runs/{run_id}/manifest")
def get_manifest(run_id: str):
    p = RUNS_DIR / _safe_id("run id", run_id) / "manifest.json"
    if not p.exists():
        raise HTTPException(404, f"No run {run_id}")
    return ok(json.loads(p.read_text()))


@app.get("/api/runs/{run_id}/plots")
def plot_list(run_id: str):
    return ok(plots.available(pipeline.load_results(_safe_id("run id", run_id))))


@app.get("/api/runs/{run_id}/plot")
def plot(run_id: str, kind: str, candidate_id: str | None = None,
         workflow_id: str | None = None, refresh: bool = False):
    path = plots.render(run_id, kind, candidate_id, workflow_id, refresh)
    return FileResponse(path, media_type="image/png")


@app.get("/api/runs/{run_id}/interactive")
def interactive_parity(run_id: str, candidate_id: str | None = None):
    """Predicted vs measured, with the ligand on hover. See interactive.py."""
    return ok(interactive.parity(RUNS_DIR / _safe_id("run", run_id), candidate_id))


@app.get("/api/runs/{run_id}/table")
def run_table(run_id: str, which: str = "modelling_table"):
    if which not in ("modelling_table", "descriptor_matrix"):
        raise HTTPException(400, "which must be modelling_table or descriptor_matrix")
    p = RUNS_DIR / _safe_id("run id", run_id) / "artifacts" / f"{which}.csv"
    if not p.exists():
        raise HTTPException(404, f"No artifact {which}")
    return FileResponse(p, media_type="text/csv", filename=f"{run_id}-{which}.csv")


# --------------------------------------------------------------------------- #
# 5. saving and reusing models
# --------------------------------------------------------------------------- #
@app.post("/api/runs/{run_id}/save-model")
def save_model(run_id: str, body: dict):
    run_id = _safe_id("run id", run_id)
    return ok(store.save(run_id, _safe_id("model id", body["candidate_id"]),
                         body.get("name") or f"{run_id}-best", body.get("note", "")))


@app.get("/api/models")
def saved_models():
    return ok(store.list_saved())


@app.get("/api/models/{folder}")
def saved_model(folder: str):
    return ok(store.get_saved(folder))


@app.post("/api/models/{folder}/predict")
def predict(folder: str, body: dict):
    ligands = body.get("ligands") or []
    if body.get("use_virtual_space"):
        meta = store.get_saved(folder)
        # exclude the ligands the model was trained on by default: screening
        # your own training set is not screening
        exclude = body.get("exclude")
        if exclude is None:
            exclude = (meta["training_data"].get("measured_ligands")
                       or meta["training_data"]["train_ligands"])
        vs = features.virtual_space(meta["feature_sets"], exclude)
        ligands = vs["candidates"]
    if body.get("session_id") and not ligands:
        ligands = _clean(body["session_id"])["ligands"]
    if not ligands:
        raise HTTPException(400, "No ligands to predict for.")
    canon = [c for c in (chem.canonical_smiles(s) for s in ligands) if c]
    return ok(store.predict(folder, canon))


# --------------------------------------------------------------------------- #
# 6. cache
# --------------------------------------------------------------------------- #
@app.post("/api/models/{folder}/predict-export")
def predict_export(folder: str, body: dict):
    """The same prediction as /predict, as an .xlsx that explains itself."""
    result = predict(folder, body)
    # `ok()` returns the payload as the whole body, not nested under a key.
    payload = json.loads(result.body) if hasattr(result, "body") else result
    meta = store.get_saved(folder)
    blob = export.predictions_workbook(
        meta, payload, with_structures=bool(body.get("with_structures", True)))
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{folder}_predictions") + ".xlsx"
    return Response(
        blob,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.post("/api/models/{folder}/projection")
def model_projection(folder: str, body: dict):
    """Ligand space in 2D: measured as opaque squares, candidates as circles.

    Uses only the descriptors the model actually selected, so the picture is the
    space the model sees rather than the whole library.
    """

    meta = store.get_saved(folder)
    feats = meta["features"]
    measured_ligands = (meta["training_data"].get("measured_ligands")
                        or meta["training_data"]["train_ligands"])
    candidates = body.get("ligands")
    if not candidates:
        candidates = features.virtual_space(meta["feature_sets"],
                                           measured_ligands)["candidates"]
    Xm, _ = features.build_matrix(measured_ligands, meta["feature_sets"],
                                  drop_incomplete=False)
    Xc, _ = features.build_matrix(candidates, meta["feature_sets"],
                                  drop_incomplete=False)
    return ok(interactive.projection(Xm, Xc, feats,
                                     outcome_label=meta.get("outcome", "outcome")))


@app.get("/api/cache")
def cache_stats():
    return ok(cache.stats())


@app.delete("/api/cache")
def cache_clear():
    return ok(cache.clear())
