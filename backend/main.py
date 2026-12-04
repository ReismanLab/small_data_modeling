"""HTTP layer. Thin on purpose: every endpoint delegates to one module."""
from __future__ import annotations

from functools import lru_cache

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

from . import (alternatives, cache, chem, conformers, depict, descriptor_map, descriptor_spread, export, features, featurestore, ingest,
               catalogue, collinearity, interactive, modeling, pipeline, plots,
               prefilter, runtime, schematics,
               sessions, store, thermo, validity, workflows,
               identity, names, orca_pipeline, remote_libraries, ord_import,
               cluster_sync)
from .paths import FRONTEND_DIR, RUNS_DIR
from .provenance import to_jsonable, utc_now

app = FastAPI(title="Reaction correlation workbench")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.middleware("http")
async def never_cache_the_interface(request, call_next):
    """The interface is compiled in the browser from source on every load.

    Without this, an edit to app.jsx is invisible until a hard reload: the browser
    revalidates lazily and happily serves yesterday's interface against today's
    backend. That makes a fixed bug look unfixed and a new control look missing,
    and there is no benefit to caching a local file served from localhost.
    """
    response = await call_next(request)
    if request.url.path.startswith("/static/") or request.url.path == "/":
        response.headers["Cache-Control"] = "no-store, must-revalidate"
    return response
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
    """The page, with app.jsx and app.css stamped with their modification time.

    A `Cache-Control: no-store` header is not enough on its own: babel-standalone
    fetches app.jsx itself, through a cache entry the header on our own fetches
    does not govern, so an edited interface kept rendering the previous version
    against the current backend. Stamping the URL makes an edited file a
    *different* URL, which no cache can get wrong - and that is the difference
    between `./run.sh` reliably showing your changes and appearing to ignore them.
    """
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    for asset in ("app.jsx", "app.css"):
        path = FRONTEND_DIR / asset
        if path.exists():
            html = html.replace(f"/static/{asset}",
                                f"/static/{asset}?v={int(path.stat().st_mtime)}")
    return Response(html, media_type="text/html")


@app.get("/api/status")
def status():
    """What the environment can do right now.

    The RDKit line is the one that matters and the reason this is in the header at
    all: without RDKit, ligands are matched as *text*, so `c1ccncc1` and
    `C1=CC=CN=C1` stop being the same pyridine and the failure presents as
    "missing from the library" rather than as a broken tool. The version is
    included because RDKit's canonical output has changed between releases.
    """
    version = None
    if chem.rdkit_available():
        try:
            import rdkit
            version = rdkit.__version__
        except Exception:
            version = "unknown version"
    return ok({
        "rdkit": chem.rdkit_available(),
        "rdkit_version": version,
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
                 header_row: int | None = Form(None),
                 project_name: str | None = Form(None)):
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
                                sheet or None, header_row, project_name)
    finally:
        tmp_path.unlink(missing_ok=True)
    return ok(state)


# Live ORD imports, by dataset id. Same reason as the library installs: some of
# these datasets are large, and decoding a protobuf per reaction takes a while.
_ORD_IMPORTS: dict[str, dict] = {}


def ord_columns(report: dict, df: pd.DataFrame) -> dict[str, dict]:
    """Every column of a flattened ORD table, annotated from the flatten report.

    Pure, so it is testable without a download. ORD's own roles map onto the
    input kinds: REACTANT -> reactant, CATALYST -> catalyst, anything else
    REAGENT; the pooled solvent column -> solvent; the product -> product; the
    conditions -> condition; `measured_yield`/`measured_ee` -> that label and
    every other `measured_*` -> a label under its own name. `reaction_id` is the
    identifier. Everything else - `reaction_type` - stays ignored and still
    reaches clean.csv for leave-one-group-out.

    A role column's identity is decided by its VALUES: the no-catalyst control
    wells are recorded by NAME ("none") with no structure, so a column can be
    mostly SMILES and partly names, and the fraction decides. The report's
    `values_not_structures` already tells the chemist which values those are.
    """
    def ident(col):
        return "smiles" if chem.smiles_fraction(df[col].tolist()) > 0.5 else "name"

    cols: dict[str, dict] = {c: dict(ingest.DEFAULT_ANNOTATION) for c in df.columns}
    if "reaction_id" in cols:
        cols["reaction_id"] = {"role": "id"}
    for key, kinds in (report.get("role_kinds") or {}).items():
        if key not in cols:
            continue
        kind = ("reactant" if "REACTANT" in kinds
                else "catalyst" if "CATALYST" in kinds else "reagent")
        cols[key] = {"role": "input", "kind": kind, "identity": ident(key)}
    solvent = (report.get("solvent") or {}).get("column")
    if solvent in cols:
        cols[solvent] = {"role": "input", "kind": "solvent", "identity": ident(solvent)}
    if "product_smiles" in cols:
        cols["product_smiles"] = {"role": "input", "kind": "product",
                                  "identity": ident("product_smiles")}
    for c in report.get("conditions") or []:
        if c in cols:
            cols[c] = {"role": "input", "kind": "condition", "identity": "numeric"}
    for c in cols:
        if c.startswith("measured_"):
            kind = ("yield" if c == "measured_yield"
                    else "ee" if c == "measured_ee" else "other")
            cols[c] = {"role": "label", "kind": kind}
    return cols


def _ord_worker(did: str, project_name: str | None, max_reactions: int | None) -> None:
    st = _ORD_IMPORTS[did]

    def prog(done: int, total: int | None) -> None:
        st["bytes_done"] = int(done)
        st["bytes_total"] = int(total) if total else None
        st["message"] = f"Downloading {done / 1e6:.1f} MB"

    try:
        st["message"] = "Fetching the dataset"
        got = ord_import.fetch(did, progress=prog)
        st.update(message="Decoding the reactions", **{"fetch": got})
        df, report = ord_import.flatten(got["path"], max_reactions=max_reactions)
        if df.empty:
            raise ValueError(
                f"Dataset {did} decoded to no usable reactions. Its "
                f"{report['n_unparseable']} record(s) could not be parsed.")

        # Written to a CSV and pushed through the SAME `sessions.create` the
        # upload route uses. One session-creation path means the header-row
        # detection, the column mapping, the provenance chain and the file hash
        # all behave identically whether a table arrived from a spreadsheet or
        # from ORD.
        st["message"] = f"Preparing {len(df)} reactions"
        ord_import.ORD_DIR.mkdir(parents=True, exist_ok=True)
        csv_path = ord_import.ORD_DIR / f"ord_dataset-{did}.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8")
        state = sessions.create(csv_path, f"ord_dataset-{did}.csv", None, None,
                                project_name or f"ORD {did[:8]}")

        # Annotate every column from the flatten report, rather than leaving
        # detection to guess. Detection's defaults are wrong for a reaction
        # table in two ways that would quietly destroy it: it picks the first
        # SMILES-parsing column as the ligand - `metal and ligand`, 27 distinct
        # values over 750 reactions - and the default replicate policy then
        # averages the yields of 27 catalysts across every aryl halide and
        # amine, collapsing 750 reactions to 27 rows. A reaction row is
        # identified by the REACTION: `reaction_id` is the id, every role is an
        # input, replicates are kept.
        state = sessions.set_mapping(state["session_id"],
                                     {"columns": ord_columns(report, df)},
                                     replicate_policy="none")
        sessions.note(state["session_id"], "ord_import",
                      {"dataset_id": did, "url": got["url"],
                       "sha256_16": got["sha256_16"], "report": report,
                       "mapping_note": (
                           "reaction_id is the identity and replicates are kept: "
                           "a reaction row is not identified by any one molecule, "
                           "and keying on a reagent column would average "
                           "unrelated reactions together.")})
        st.update(status="done", session_id=state["session_id"],
                  report=report, suggested_outcome=ord_import.suggested_outcome(report),
                  message=(
                      f"Imported {report['n_reactions']} reactions, "
                      f"{len(report['role_keys'])} reaction roles"
                      + (f", solvent in '{report['solvent']['column']}'"
                         if report["solvent"]["column"] else "")))
    except Exception as exc:                                # noqa: BLE001
        st.update(status="failed", error=str(exc),
                  message=f"Could not import: {exc}")


@app.post("/api/sessions/from-ord")
def import_ord(body: dict):
    """Start importing an Open Reaction Database dataset as a new session."""
    did = ord_import.clean_dataset_id(body.get("dataset_id"))
    live = _ORD_IMPORTS.get(did)
    if live and live.get("status") == "running":
        raise ValueError(f"Dataset {did[:8]} is already importing "
                         f"({live.get('message', '')}). Wait for it to finish.")
    _ORD_IMPORTS[did] = {"status": "running", "dataset_id": did,
                         "bytes_done": 0, "bytes_total": None,
                         "message": "Queued", "started_utc": utc_now()}
    threading.Thread(
        target=_ord_worker,
        args=(did, body.get("project_name"), body.get("max_reactions")),
        daemon=True).start()
    return ok({"started": True, **_ORD_IMPORTS[did]})


@app.get("/api/sessions/from-ord/{dataset_id}")
def import_ord_status(dataset_id: str):
    """How the ORD import is going, or how it went."""
    st = _ORD_IMPORTS.get(ord_import.clean_dataset_id(dataset_id))
    return ok(dict(st) if st else {"status": "idle"})


@app.get("/api/ord/url/{dataset_id}")
def ord_url(dataset_id: str):
    """Where a dataset id resolves to. Useful when a download has to be done by
    hand, and it is the one piece of the rule worth being able to check."""
    did = ord_import.clean_dataset_id(dataset_id)
    return ok({"dataset_id": did, "url": ord_import.dataset_url(did),
               "note": "git-LFS: the media. host is required; "
                       "raw.githubusercontent.com serves a 131-byte pointer."})


@app.post("/api/sessions/{session_id}/reread")
def reread_session(session_id: str, body: dict):
    """Re-read the stored file from another sheet, or another header row."""
    row = body.get("header_row")
    return ok(sessions.reread(session_id, body.get("sheet") or None,
                              None if row in (None, "") else int(row)))


@app.post("/api/sessions/{session_id}/project-name")
def rename_project(session_id: str, body: dict):
    """Name or rename the project. Runs already recorded keep the old name."""
    return ok(sessions.set_project_name(session_id, body.get("project_name", "")))


@app.post("/api/sessions/{session_id}/mapping")
def set_mapping(session_id: str, body: dict):
    policy = body.pop("replicate_policy", "mean")
    temperature_k = body.pop("temperature_k", None)
    return ok(sessions.set_mapping(session_id, body, policy,
                                   temperature_k=temperature_k))


@app.get("/api/sessions")
def list_sessions():
    return ok(sessions.list_sessions())


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str):
    return ok(sessions.get(session_id))


@app.get("/api/recent-files")
def recent_files(limit: int = 12):
    """The files worked on before, for the data loader's "Recently used" tab."""
    return ok(sessions.recent_files(limit))


@app.post("/api/sessions/{session_id}/duplicate")
def duplicate_session(session_id: str, body: dict | None = None):
    """Start again on the file this session was created from."""
    return ok(sessions.duplicate(session_id, (body or {}).get("project_name")))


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
    annotations = mapping.get("columns") or {}
    # The columns that hold molecules. When the row is one structure this is the
    # key itself and the confirmed table is drawn; when it is a reaction of
    # several inputs there is no one molecule per row, so each structure column
    # is drawn from the file as uploaded, one column at a time.
    structure_columns = [c for c, a in annotations.items()
                         if a.get("role") == "input" and a.get("identity") == "smiles"]
    key_kind = ((clean or {}).get("key") or {}).get("kind", "smiles")
    col = column or (structure_columns[0] if structure_columns and key_kind != "smiles"
                     else mapping.get("ligand"))

    raw = sessions.raw_table(session_id)
    excluded = set(sessions.excluded_rows(session_id))
    if clean and not column and key_kind == "smiles":
        table = sessions.clean_table(session_id)
        ligands = table["ligand_smiles"].tolist()
        names = (_labels(table["ligand_name"])
                 if "ligand_name" in table.columns else [None] * len(ligands))
        source = "the confirmed table, one row per molecule"
        # One drawn molecule can stand for several rows of the file, so removing
        # it has to remove all of them - the rows are matched back by canonical
        # SMILES, which is the same key the tidy table was built on.
        rows = _rows_by_molecule(raw, col, ligands)
    elif col:
        table = raw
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
        rows = [[i] for i in range(len(table))]
    else:
        raise HTTPException(400, (
            "No structure column is annotated yet, so there is nothing to draw. "
            "Mark the column of SMILES as a reaction input under 'What each "
            "column is'."))

    gal = depict.gallery(ligands, names, width, height, limit)
    # Each drawn structure carries the rows of the uploaded file it stands for,
    # so the gallery can offer to remove it: the interface sends those row
    # numbers straight back and never has to guess the mapping itself.
    for i, it in enumerate(gal["items"]):
        it["rows"] = rows[i] if i < len(rows) else []
        it["excluded"] = bool(it["rows"]) and all(r in excluded for r in it["rows"])
    return ok({**gal,
               "column": col, "source": source,
               "structure_columns": structure_columns,
               "excluded_rows": sorted(excluded),
               "n_rows_in_file": int(len(raw)),
               "confirmed_mapping": bool(clean)})


def _rows_by_molecule(raw, col, ligands) -> list[list[int]]:
    """For each drawn molecule, the rows of the uploaded file holding it.

    Matched on the canonical SMILES rather than the text, for the reason every
    other join here is: `c1ccncc1` and `C1=CC=CN=C1` are one pyridine and a text
    comparison says otherwise - which would present as a molecule that cannot be
    removed rather than as a broken lookup.
    """
    if not col or col not in getattr(raw, "columns", []):
        return [[] for _ in ligands]
    where: dict[str, list[int]] = {}
    for i, v in enumerate(raw[col].tolist()):
        key = chem.canonical_smiles(v) if isinstance(v, str) else None
        if key is not None:
            where.setdefault(key, []).append(i)
    return [where.get(chem.canonical_smiles(s) or "", []) for s in ligands]


@app.post("/api/sessions/{session_id}/excluded-rows")
def set_excluded_rows(session_id: str, body: dict):
    """Remove rows of the uploaded file from the run, or put them back.

    The whole list is sent each time rather than a delta, so what the interface
    shows ticked and what the session holds cannot drift apart.
    """
    try:
        return ok(sessions.set_excluded_rows(session_id, body.get("rows") or []))
    except ValueError as e:
        raise HTTPException(400, str(e))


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


# --------------------------------------------------------------------------- #
# 2b. descriptor libraries that can be downloaded
# --------------------------------------------------------------------------- #
@app.get("/api/features/remote")
def remote_features():
    """The catalogue of libraries that can be fetched, and what is installed.

    `installed_as` is resolved here rather than in the interface, so one place
    decides whether a catalogue entry is already on disk.
    """
    # Matched on the SOURCE URL recorded in the installed metadata, not on the
    # key. A chemist may install under any name they like, and matching by key
    # then reports a library as not installed while it sits right there - which
    # is how you end up with two copies of the same 12,849 molecules.
    installed: dict[str, dict] = {}
    for fs in features.list_sets():
        src = ((fs.meta.get("provenance") or {}).get("source") or "").strip()
        if src:
            installed.setdefault(src, {
                "key": fs.key,
                "version": fs.meta.get("version"),
                "sha256_16": (fs.meta.get("provenance") or {})
                             .get("source_sha256_16"),
            })
    out = []
    for e in remote_libraries.catalogue():
        hit = installed.get(e["download_url"] or "")
        e["installed_as"] = hit["key"] if hit else None
        e["installed"] = hit
        out.append(e)
    return ok({"libraries": out,
               # What a name-keyed library cannot do, from the one capability
               # list, so the interface never restates it.
               "identity_cost": identity.describe("name")["unavailable"]})


# Live library installs, by catalogue key. In a background thread rather than in
# the request, because these files run to **113 MB** (`acids`) and a 113 MB xlsx
# also takes openpyxl a while to parse - the first version of this endpoint was
# synchronous on the strength of the BUNNY libraries being ~5 MB, which was the
# only size measured at the time.
_INSTALLS: dict[str, dict] = {}


def _install_worker(key: str, as_key: str, e: dict, note: str) -> None:
    st = _INSTALLS[key]

    def prog(done: int, total: int | None) -> None:
        st["bytes_done"] = int(done)
        st["bytes_total"] = int(total) if total else None
        st["message"] = (f"Downloading {done / 1e6:.1f} MB"
                         + (f" of {total / 1e6:.0f} MB" if total else ""))

    try:
        st["message"] = "Starting the download"
        r = features.install_from_url(
            as_key, e["download_url"],
            label=e["label"], description=e["description"],
            ligand_column=e["ligand_column"], identity_kind=e["identity_kind"],
            citation=e["citation"], licence=e["licence"],
            source_name=e.get("source", ""), note=note, progress=prog)
        st.update(status="done", result=r,
                  message=f"Installed {r['n_ligands']} molecules and "
                          f"{r['n_descriptors']} descriptors")
    except Exception as exc:                                # noqa: BLE001
        # The message is the product here: every refusal in `install_from_url`
        # names its cause and its fix, and swallowing it would leave a spinner.
        st.update(status="failed", error=str(exc),
                  message=f"Could not install: {exc}")


@app.post("/api/features/remote/{key}/install")
def install_remote_feature(key: str, body: dict | None = None):
    """Start downloading one catalogued library. Returns immediately.

    Poll `/api/features/remote/{key}/install` (GET) for progress. A second POST
    while one is running is refused rather than starting a competing download
    into the same folder.
    """
    e = remote_libraries.installable(key)
    live = _INSTALLS.get(key)
    if live and live.get("status") == "running":
        raise ValueError(f"{e['label']} is already downloading "
                         f"({live.get('message', '')}). Wait for it to finish.")
    as_key = (body or {}).get("as_key") or e["key"]
    _INSTALLS[key] = {"status": "running", "key": as_key, "label": e["label"],
                      "megabytes": e.get("megabytes"), "bytes_done": 0,
                      "bytes_total": None, "message": "Queued",
                      "started_utc": utc_now()}
    threading.Thread(target=_install_worker,
                     args=(key, as_key, e, (body or {}).get("note", "")),
                     daemon=True).start()
    return ok({"started": True, "key": as_key, **_INSTALLS[key]})


@app.get("/api/features/remote/{key}/install")
def install_remote_feature_status(key: str):
    """How the download is going, or how it went."""
    st = _INSTALLS.get(key)
    if not st:
        return ok({"status": "idle"})
    return ok(dict(st))


@app.get("/api/features/remote/drift")
def remote_feature_drift():
    """Has the publisher changed anything since the catalogue was written?

    Reports, never applies - see `remote_libraries.refresh`.
    """
    return ok(remote_libraries.refresh())


# NOTE ON ORDER: these must come BEFORE `/api/features/{key}`. FastAPI
# matches in declaration order, so with the parameterised route first,
# `/api/features/remote` resolves as key="remote" and returns
# "Unknown feature database 'remote'" - which is what happened.
@app.get("/api/features/pipelines")
def feature_pipelines():
    """The descriptor-pipeline repositories this app has been pointed at."""
    return ok({"roots": orca_pipeline.roots()})


@app.post("/api/features/pipelines/scan")
def scan_feature_pipeline(body: dict):
    """Every library an orca_descriptors repository describes.

    One path instead of three per library: the repo's own specs/*.yaml say
    where each library's table, numbering and geometries are. See
    `orca_pipeline.scan`."""
    found = orca_pipeline.scan(str(body.get("path") or ""))
    if found["ok"] and body.get("remember", True):
        orca_pipeline.remember(found["root"])
    return ok(found)


@app.post("/api/features/pipelines/forget")
def forget_feature_pipeline(body: dict):
    return ok({"roots": orca_pipeline.forget(str(body.get("path") or ""))})


@app.post("/api/features/pipelines/install")
def install_from_pipeline(body: dict):
    """Connect one library of a pipeline repository: table, generated metadata
    and geometries together. Nothing is written into the repository."""
    return ok(orca_pipeline.install(
        str(body.get("path") or ""), str(body.get("name") or ""),
        body.get("key") or None))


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


@app.get("/api/features/{key}/structures")
def feature_structures(key: str):
    """Whether this database's conformer geometries are connected, and what
    they cover. Absent is a warning, not an error: only the 3D view is lost."""
    return ok(conformers.available(features.get_set(key)))


@lru_cache(maxsize=256)
def _library_core(key: str, fingerprint: str) -> dict:
    fs = features.get_set(key)
    smiles = list(fs.df["_key"].dropna().astype(str).unique())
    return depict.library_core(smiles)


@app.get("/api/features/{key}/core")
def feature_core(key: str):
    """The fragment every molecule of this database shares, as an SVG - drawn
    beside the database on the Descriptors step. Cached on the database's
    fingerprint, so an edited or reconnected database is recomputed."""
    fs = features.get_set(key)
    if fs.identity_kind != "smiles":
        return ok({"svg": None, "note": "This database is keyed on names, so it "
                   "has no structures to compare."})
    return ok(_library_core(key, str(fs.fingerprint())))


@app.get("/api/features/{key}/spread")
def feature_spread(key: str, session_id: str | None = None):
    """Between-molecule against within-molecule spread, for every descriptor.

    The triage question before a run: does this descriptor separate MY molecules
    by more than its own conformers scatter? `session_id` restricts it to the
    dataset's molecules, which is the only form of the question worth asking -
    a spread measured over a 1,000-molecule library says nothing about whether a
    descriptor separates the 17 ligands in front of you.
    See `descriptor_spread`."""
    fs = features.get_set(key)
    mols = _clean(session_id)["ligands"] if session_id else None
    res = descriptor_spread.for_set(fs, mols)
    if res.get("ok"):
        res["summary"] = descriptor_spread.summary(res)
    return ok(res)


@app.get("/api/features/{key}/spread-plot")
def feature_spread_plot(key: str, name: str, condensation: str | None = None,
                        session_id: str | None = None):
    """One descriptor's conformer strips, molecule by molecule.

    The condensation decides which within-molecule spread the verdict beside the
    plot is judged against, so it has to arrive. It may be a suffix on `name` -
    how a model's column is written - or the explicit `condensation`, which is
    how the Descriptors step asks: there the names come from the per-conformer
    table and carry no suffix at all, and a stem on its own has no verdict."""
    fs = features.get_set(key)
    mols = _clean(session_id)["ligands"] if session_id else None
    col = str(name).split("::")[-1]
    stem = names.strip_condensation(col)
    cond = condensation or names.axes(col)["condensation"]
    detail = descriptor_spread.per_molecule(fs, stem, mols, condensation=cond)
    if not detail.get("ok"):
        return ok(detail)
    res = descriptor_spread.for_set(fs, mols, columns=[stem])
    prof = descriptor_spread.profile((res.get("records") or {}).get(stem), cond)
    return ok(interactive.conformer_spread(detail, prof))


@app.post("/api/features/{key}/structures/scan")
def feature_structures_scan(key: str, body: dict):
    """Look in a folder for the tables that locate this database's geometries.

    Matched against THIS database rather than taken on header shape alone: a
    calculation folder holds tables for several libraries. See
    `conformers.discover`."""
    fs = features.get_set(key)
    found = conformers.discover(fs, str(body.get("path") or ""))
    if found["ok"]:
        found["config"] = conformers.config_from(found, fs)
    return ok(found)


@app.post("/api/features/{key}/structures")
def set_feature_structures(key: str, body: dict):
    """Save (or, with an empty config, forget) where the geometries are."""
    fs = features.get_set(key)
    cfg = body.get("config")
    if cfg is not None and not isinstance(cfg, dict):
        raise HTTPException(400, "config must be an object, or null to forget it")
    return ok(conformers.save(fs, cfg or None))


@app.post("/api/features/{key}/disconnect")
def disconnect_features(key: str):
    return ok(features.disconnect(key))


@app.post("/api/features/{key}/remove")
def remove_features(key: str):
    """Take a descriptor database off the list (local ones are set aside, not deleted)."""
    return ok(features.remove(key))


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
    X, rec = features.build_matrix(
        ligands, body["feature_sets"],
        bool(body.get("drop_incomplete", True)),
        bool(body.get("drop_incomplete_columns", False)))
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
                                    bool(body.get("drop_incomplete", True)),
                                    bool(body.get("drop_incomplete_columns", False)))
    Xd = X.drop(columns=["ligand_smiles"])
    min_var = float(body.get("min_variance", prefilter.DEFAULT_MIN_VARIANCE))
    max_corr = body.get("max_correlation", prefilter.DEFAULT_MAX_CORRELATION)
    # One row per molecule: a molecule measured twice would otherwise count twice
    # toward every variance and every correlation, and its two descriptor rows are
    # identical, so the extra row carries no information about the descriptors -
    # only a reweighting toward whichever molecules happen to have been repeated.
    basis = prefilter.one_row_per_molecule(X["ligand_smiles"].tolist())
    curve = prefilter.curve(Xd, min_variance=min_var,
                            include=None if max_corr is None else float(max_corr),
                            fit_rows=basis)
    at_setting = None
    if max_corr is not None:
        _kept, rec = prefilter.apply(Xd, min_var, float(max_corr),
                                     fit_rows=basis)
        at_setting = {k: v for k, v in rec.items()
                      if k not in ("kept_columns", "dropped_correlated",
                                   "dropped_near_zero_variance", "twin_of",
                                   "twin_r", "variance_of_dropped")}
    return ok({**interactive.prefilter_curve(
                   curve, None if max_corr is None else float(max_corr)),
               "variance_curve": prefilter.variance_curve(Xd.iloc[basis]),
               "n_rows": int(len(Xd)),
               "n_molecules": len(basis),
               "at_setting": at_setting})


def _lookup_values(session_id: str, column: str | None = None) -> tuple[list, dict]:
    """The values a descriptor database is looked up on, and which column they are.

    When the row is one molecule that is the row key. When it is keyed on an id
    or on several inputs, the row key is not a SMILES - "32", or
    "CCO | DMSO | 80" - and looking THAT up reported every row unreadable and
    then crashed on the None it produced. The lookup is on the structure column.
    """
    from . import encoders as enc
    st = sessions.get(session_id)
    clean = _clean(session_id)
    key = clean.get("key") or {}
    cols = enc.structure_columns((st.get("mapping") or {}).get("columns") or {})
    if key.get("kind", "smiles") == "smiles" and not column:
        return clean["ligands"], {"column": key.get("columns", [None])[0] or "ligand_smiles",
                                  "structure_columns": cols, "on_row_key": True}
    if not cols:
        raise HTTPException(400, (
            "This table has no column annotated as a structure input, so there is "
            "nothing to look up in a descriptor database. On the Data step mark the "
            "SMILES column as a reaction input keyed by structure."))
    col = column or cols[0]
    if col not in cols:
        raise HTTPException(400, f"'{col}' is not a structure input column; "
                                 f"those are {', '.join(cols)}.")
    table = sessions.clean_table(session_id)
    if col not in table.columns:
        raise HTTPException(400, f"'{col}' is not in the tidy table.")
    return table[col].tolist(), {"column": col, "structure_columns": cols,
                                 "on_row_key": False}


@app.post("/api/sessions/{session_id}/coverage")
def coverage(session_id: str, body: dict):
    if not body.get("feature_sets"):
        raise HTTPException(400, "Pick at least one descriptor database.")
    values, where = _lookup_values(session_id, body.get("column"))
    cov = {**features.coverage(values, body["feature_sets"]), **where}
    # What Default mode would do about the gaps, computed here rather than in
    # the interface so it is one tested function and the screen can only state it.
    cov["default_gap_policy"] = workflows.choose_gap_policy(cov)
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
# cluster sync: pull a library's geometries, extract, connect
#
# Under /api/cluster-sync rather than /api/features/..., so none of these can be
# swallowed by `/api/features/{key}` - the route-order trap this file has walked
# into twice.
# --------------------------------------------------------------------------- #
def _sync(fn, *a, **kw):
    try:
        return ok(fn(*a, **kw))
    except cluster_sync.SyncError as exc:
        raise HTTPException(400, str(exc))


@app.get("/api/cluster-sync/environment")
def cluster_environment(repo: str = ""):
    """What this machine offers the form: ssh host names, the gp_env python, the
    repositories already connected, and - for a chosen one - its specs and
    library configs. Read-only."""
    repos = orca_pipeline.roots()
    out = {"hosts": cluster_sync.ssh_hosts(),
           "python": cluster_sync.find_env_python(),
           "repos": repos, "remembered": cluster_sync.load_settings()}
    if repo:
        out["specs"] = cluster_sync.list_specs(repo)
        out["configs"] = cluster_sync.list_configs(repo)
    return ok(out)


# Signing in. The answers to the cluster's questions pass through these routes
# to ssh and nowhere else: the answer route returns nothing that contains the
# value, and uvicorn logs request lines, never bodies.
@app.post("/api/cluster-sync/connect")
def cluster_connect(body: dict):
    host = body.get("host") or ""
    if cluster_sync.check_host(host) and cluster_sync.is_connected(host):
        return ok({"status": "connected", "host": host})
    return _sync(lambda: cluster_sync.AuthSession(host).state())


@app.get("/api/cluster-sync/connect/{auth_id}")
def cluster_connect_state(auth_id: str):
    return _sync(lambda: cluster_sync.AuthSession.get(_safe_id("sign-in id", auth_id)).state())


@app.post("/api/cluster-sync/connect/{auth_id}/answer")
def cluster_connect_answer(auth_id: str, body: dict):
    try:
        sess = cluster_sync.AuthSession.get(_safe_id("sign-in id", auth_id))
        sess.answer(int(body.get("n", -1)), str(body.get("answer", "")))
    except cluster_sync.SyncError as exc:
        raise HTTPException(400, str(exc))
    return ok({"sent": True})


@app.post("/api/cluster-sync/connect/{auth_id}/cancel")
def cluster_connect_cancel(auth_id: str):
    return _sync(lambda: (cluster_sync.AuthSession.get(_safe_id("sign-in id", auth_id)).cancel(),
                          {"cancelled": True})[1])


@app.get("/api/cluster-sync/connected")
def cluster_connected(host: str = ""):
    return _sync(lambda: {"host": host, "connected": bool(cluster_sync.check_host(host))
                          and cluster_sync.is_connected(host)})


@app.post("/api/cluster-sync/disconnect")
def cluster_disconnect(body: dict):
    return _sync(lambda: {"connected": not cluster_sync.disconnect(body.get("host") or "")})


@app.post("/api/cluster-sync/plan")
def cluster_plan(body: dict):
    """A dry run: how many files and bytes the pull would move, and the exact
    commands. Nothing is written."""
    return _sync(cluster_sync.plan, body)


@app.post("/api/cluster-sync/start")
def cluster_start(body: dict):
    return _sync(cluster_sync.start, body, bool(body.get("connect", True)))


@app.get("/api/cluster-sync/jobs/{job_id}")
def cluster_job(job_id: str):
    return _sync(cluster_sync.status, job_id)


def _row_names(session_id: str, column: str | None) -> dict[str, str]:
    """canonical SMILES -> the chemist's own label for it, if the table has one.

    The gaps window writes a SMILES list for the cluster, and a list of bare
    SMILES is unreadable to the person who has to check it; the name column the
    chemist annotated (role "name" or "id") is the caption they already use.
    """
    st = sessions.get(session_id)
    cols = (st.get("mapping") or {}).get("columns") or {}
    name_col = next((c for c, a in cols.items()
                     if (a or {}).get("role") == "name"), None) or \
        next((c for c, a in cols.items() if (a or {}).get("role") == "id"), None)
    if not name_col:
        return {}
    table = sessions.clean_table(session_id)
    key = column if column and column in table.columns else "ligand_smiles"
    # The tidy table carries a caption column under the legacy name
    # `ligand_name`, not under its own, so look for both.
    if name_col not in table.columns:
        name_col = "ligand_name" if "ligand_name" in table.columns else None
    if not name_col or key not in table.columns:
        return {}
    out = {}
    for smi, name in zip(table[key], table[name_col]):
        k = chem.canonical_smiles(smi) if isinstance(smi, str) else None
        if k and k not in out and isinstance(name, (str, int, float)):
            out[k] = str(name)
    return out


@app.post("/api/sessions/{session_id}/gaps/{key}")
def gaps(session_id: str, key: str, body: dict | None = None):
    """What one library is missing for this table, and what can be done about it.

    Two different gaps with two different remedies: a molecule with no row has
    to be computed on the cluster (only if it is genuinely absent - one found as
    a mirror image, tautomer or salt is already there); a molecule with a row but
    blank descriptors usually has its reason in the pipeline's own
    conformers_to_check table, and a re-extraction may fill it.
    """
    body = body or {}
    values, where = _lookup_values(session_id, body.get("column"))
    cov = features.coverage(values, [key])
    ps = cov["per_set"][key]
    diag = features.diagnose_absent(values, key)
    by_cause = diag.get("by_cause") or {}
    absent_items = [i for items in by_cause.values() for i in items]
    names_map = _row_names(session_id, where.get("column"))
    lines = cluster_sync.smiles_file_lines(absent_items, names_map)
    # Where the library came from, if a pipeline: needed to say which files to
    # edit and to offer "Sync and re-extract" with the settings used last time.
    src_path = features.FEATURES_DIR / key / "source.json"
    src = json.loads(src_path.read_text(encoding="utf-8")) if src_path.exists() else {}
    pipe = src.get("pipeline") or {}
    library = pipe.get("library")
    remembered = cluster_sync.load_settings().get(library or key) if (library or key) else None
    problems = {}
    partial = ps.get("partial_ligands") or {}
    if pipe.get("root") and library and partial:
        fs = features.get_set(key)
        kcol = next((c for c in ("inchikey", "inchi", "InChIKey") if c in fs.df.columns), None)
        ik = {}
        if kcol:
            sub = fs.df[fs.df["_key"].isin(list(partial))]
            ik = dict(zip(sub["_key"], sub[kcol].astype(str)))
        got = cluster_sync.conformer_problems(pipe["root"], library, set(ik.values()))
        problems = {"table": got.get("table"),
                    "by_molecule": {lg: got.get("by_molecule", {}).get(ik.get(lg), [])
                                    for lg in partial}}
    return ok({"feature_set": key, "column": where.get("column"),
               "absent": {"n": ps.get("n_absent", 0), "by_cause": by_cause,
                          "counts": diag.get("counts", {}),
                          "n_genuinely_absent": diag.get("n_genuinely_absent", 0),
                          "smiles_lines": lines, "names": names_map},
               "partial": {"n": ps.get("n_partial", 0), "molecules": partial,
                           "n_blank_columns": ps.get("n_blank_columns", 0),
                           "pipeline_reasons": problems},
               "pipeline": pipe, "remembered": remembered,
               "can_reextract": bool(remembered and remembered.get("repo"))})


# --------------------------------------------------------------------------- #
# 3. workflow catalog
# --------------------------------------------------------------------------- #
@app.get("/api/workflows")
def workflow_catalog():
    from . import encoders as enc
    return ok({**workflows.catalog(),
               # The per-column encoder registry, so the Data step can offer
               # them without restating their labels.
               "encoders": enc.catalog(),
    # The vocabulary of the Data step, served rather than duplicated in the
    # interface: a role list written twice drifts, exactly as the LOO threshold
    # did when it was a literal 25 in two places.
    "column_roles": {"roles": list(ingest.ROLES),
                     "input_kinds": list(ingest.INPUT_KINDS),
                     "label_kinds": list(ingest.LABEL_KINDS),
                     "identities": list(ingest.COLUMN_IDENTITY)},
    "reaction_backends": _reaction_backends(),
               # Served rather than written into `app.jsx`, so the screening
               # view's ee <-> ddG display switch cannot drift from the constants
               # the modelling actually used. The paper truncated R to 0.001987;
               # ours is the SI-exact value over the thermochemical calorie, and
               # a hard-coded copy in the interface would be a third version.
               "thermo": {"r_kcal": thermo.R_KCAL,
                          "temperature_k": thermo.DEFAULT_TEMPERATURE_K,
                          "ee_refuse": thermo.EE_REFUSE},
               "models": modeling.catalog(),
               "default_workflows": workflows.default_workflows(),
               "default_models": modeling.default_models(),
               "default_thresholds": validity.DEFAULT_THRESHOLDS,
               "plot_kinds": plots.PLOT_KINDS})


# --------------------------------------------------------------------------- #
# 4. estimate and run
# --------------------------------------------------------------------------- #
def _reaction_backends() -> list[dict]:
    """The whole-reaction fingerprint backends, with availability."""
    from . import rxn_fingerprints as rf
    return [{"key": b["key"], "label": b["label"], "available": b["available"],
             "why_not": b["why_not"], "deterministic": b["deterministic"]}
            for b in rf.catalog()]


def _session_identity(session_id: str, spec: dict) -> dict:
    """Fill the identity fields from the SESSION, not from the client.

    Same argument as `project_name` just below: how a ligand is identified, which
    columns hold its descriptors and which file the data came from are facts
    about the upload. A client that sent `identity_kind: "smiles"` for a
    name-keyed table would get every ligand reported unreadable, and one that
    sent the wrong descriptor columns would model different numbers than the
    Data step showed.
    """
    st = sessions.get(session_id)
    spec = dict(spec)
    spec["identity_kind"] = identity.clean_kind(st.get("identity_kind"))
    if not spec.get("descriptor_columns"):
        spec["descriptor_columns"] = list(
            (st.get("mapping") or {}).get("descriptor_columns") or [])
    if not spec.get("column_encoders"):
        spec["column_encoders"] = dict(
            (st.get("mapping") or {}).get("column_encoders") or {})
    # What each column is to the reaction. Derived from the old keys for a
    # session confirmed before annotations existed.
    mapping = st.get("mapping") or {}
    spec["columns"] = dict(mapping.get("columns") or ingest.columns_from_legacy(
        mapping, spec["identity_kind"]))
    # The session stores it under "file", not "file_info" - reading the wrong key
    # left `source_file_sha256_16` as None on a real run, and that hash is the
    # ONLY provenance an in-file run has: with no database to fingerprint, it is
    # what makes an edited spreadsheet a visibly different run.
    spec["file_sha256_16"] = ((st.get("file") or {}).get("sha256_16")
                              or st.get("file_sha256_16"))
    spec["temperature_k"] = st.get("temperature_k")
    return spec


def _prepare(session_id: str, spec: dict):
    """Shared setup: tidy table, descriptor matrix, aligned outcome.

    Mirrors `pipeline._run_inner`'s branch: descriptors come either from a
    curated database or from the columns of the uploaded spreadsheet. The two
    must stay in step, because this is what prices the run - an estimate computed
    over a library matrix for a run that will use file columns would be an
    estimate of a different run.
    """
    from . import encoders as enc

    table = sessions.clean_table(session_id)
    plan = enc.clean_plan(spec.get("column_encoders") or {}, list(table.columns))
    in_file = list(spec.get("descriptor_columns") or [])
    annotations = spec.get("columns") or {}
    key_kind = ingest.describe_key(annotations)["kind"] if annotations else None
    if not plan and not in_file and spec.get("feature_sets") and key_kind not in (None, "smiles"):
        plan = enc.plan_for_ticked_databases(annotations, spec["feature_sets"])
    if plan:
        # Same rule as `pipeline._run_inner`: the ticked databases are the pool
        # for library columns, and one ticked database fills an empty one.
        plan, _filled = enc.fill_library_defaults(plan, spec.get("feature_sets") or [])
        merged = enc.clean_plan(in_file, list(table.columns))
        merged.update(plan)
        X, record = features.matrix_from_encoders(
            table, merged,
            spec.get("drop_incomplete", True),
            spec.get("drop_incomplete_columns", False),
            file_sha256_16=spec.get("file_sha256_16"),
            identity_kind=spec.get("identity_kind", "smiles"),
            structure_columns=({c for c, a in annotations.items()
                                if a.get("role") == "input"
                                and a.get("identity") == "smiles"}
                               if annotations else None))
    elif in_file:
        X, record = features.matrix_from_table(
            table, in_file,
            spec.get("drop_incomplete", True),
            spec.get("drop_incomplete_columns", False),
            file_sha256_16=spec.get("file_sha256_16"),
            identity_kind=spec.get("identity_kind", "smiles"))
    else:
        X, record = features.build_matrix(
            table["ligand_smiles"].tolist(), spec.get("feature_sets", []),
            spec.get("drop_incomplete", True),
            spec.get("drop_incomplete_columns", False))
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


def _selection_width(X: pd.DataFrame, spec: dict):
    """The matrix a selector will actually be handed, for timing it honestly.

    Applying the first pass and the widest recipe once - a fraction of a second -
    is worth it: the stepwise selector's cost grows with the square of the
    descriptor count, so timing it on all 512 columns of BUNNY when the recipe
    keeps 90 would overstate that stage by more than thirtyfold. Returns None if
    anything about the plan makes this unanswerable, and the estimate then omits
    the selection stage rather than inventing it.
    """
    try:
        Xd = X.drop(columns=["ligand_smiles"]).astype(float)
        pf = spec.get("prefilter")
        if isinstance(pf, dict):
            Xd, _rec = prefilter.apply(
                Xd, float(pf.get("min_variance", prefilter.DEFAULT_MIN_VARIANCE)),
                (None if pf.get("max_correlation") is None
                 else float(pf["max_correlation"])))
        recipes = [w.get("preprocessing") for w in (spec.get("workflows") or [])]
        # The widest recipe, since that is the slowest case for the selector.
        best = None
        for r in recipes:
            steps = workflows.PREPROCESSING.get(r, {}).get("steps")
            if steps is None:
                continue
            Z = workflows.Preprocessor(steps).fit(Xd, scale_reference=Xd).transform(Xd)
            if best is None or Z.shape[1] > best.shape[1]:
                best = Z
        return best if best is not None else Xd
    except Exception:
        return None


@app.post("/api/sessions/{session_id}/estimate")
def estimate(session_id: str, body: dict):
    spec = _session_identity(session_id, {**pipeline.DEFAULT_SPEC, **body})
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
                           n_ligands=int(sub["ligand_smiles"].nunique()),
                           selection_matrix=_selection_width(X, spec))
    dropping = spec.get("drop_incomplete", True)
    # Molecules and rows, each named. These were all row counts under `n_ligands*`
    # names, so the estimate screen said "30 ligands used" for 17 molecules.
    n_mol = int(sub["ligand_smiles"].nunique())
    dropped_mol = len({lg for lg in (record.get("dropped_ligands") or [])})
    absent = record.get("absent_ligands") or []
    return ok({**est,
               # Set aside under the drop-descriptors policy: request these.
               "absent_molecules": absent,
               "n_molecules_absent": len(absent),
               "n_molecules_used": n_mol,
               "n_rows_used": int(len(y)),
               "n_molecules_dropped": dropped_mol if dropping else 0,
               "n_molecules_imputed": 0 if dropping else dropped_mol,
               "rows_exceed_molecules": bool(len(y) > n_mol),
               # kept under their old names so nothing reading them breaks
               "n_ligands_used": int(len(y)),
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
    spec = _session_identity(session_id, {**pipeline.DEFAULT_SPEC, **body})
    # Read from the session rather than trusted from the client, so the name in
    # the manifest is the name the data was uploaded under and cannot drift.
    spec["project_name"] = sessions.get(session_id).get("project_name") or ""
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
    return ok({**json.loads(p.read_text(encoding="utf-8")), **live})


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    return ok(pipeline.load_results(_safe_id("run id", run_id)))


@app.get("/api/runs/{run_id}/manifest")
def get_manifest(run_id: str):
    p = RUNS_DIR / _safe_id("run id", run_id) / "manifest.json"
    if not p.exists():
        raise HTTPException(404, f"No run {run_id}")
    return ok(json.loads(p.read_text(encoding="utf-8")))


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


@app.get("/api/runs/{run_id}/interactive-split")
def interactive_split(run_id: str, workflow_id: str | None = None):
    """Train vs test, with the molecule and its structure on hover.

    The static version answered "is my hold-out spread reasonably" and could not
    answer "which molecules did it take", which on 17 molecules is the question.
    """
    return ok(interactive.split_composition(
        RUNS_DIR / _safe_id("run", run_id), workflow_id))


@app.get("/api/runs/{run_id}/descriptor")
def run_descriptor(run_id: str, name: str):
    """One descriptor across the run's molecules, with its structure on hover and
    where its numbers came from. See `interactive.descriptor_distribution`."""
    return ok(interactive.descriptor_distribution(
        RUNS_DIR / _safe_id("run", run_id), name))


@app.get("/api/runs/{run_id}/descriptor-spread")
def run_descriptor_spread(run_id: str, name: str, plot: bool = True):
    """How much of this descriptor's variation across the run's molecules is
    real, and how much is which conformer the search happened to find.

    The model card's companion to the distribution plot. The distribution shows
    where each molecule sits along the descriptor; this shows how far that
    molecule's own conformers would have moved it. Restricted to the molecules
    of the run, because that is the set the coefficient was fitted on.
    See `descriptor_spread`."""
    run_dir = RUNS_DIR / _safe_id("run", run_id)
    lib = descriptor_spread._library_of(name)
    if lib is None:
        return ok({"ok": False, "descriptor": name, "reason": (
            "This is not a descriptor-database column - a column read off your "
            "own file, a one-hot level or a fingerprint bit has no conformer "
            "ensemble behind it, so there is no within-molecule spread to "
            "compare with.")})
    X = pd.read_csv(run_dir / "artifacts" / "descriptor_matrix.csv",
                    encoding="utf-8")
    mols = [str(x) for x in X["ligand_smiles"].dropna().unique()] \
        if "ligand_smiles" in X.columns else None
    fs = features.get_set(lib)
    col = str(name).split("::")[-1]
    stem = names.strip_condensation(col)
    cond = names.axes(col)["condensation"]
    res = descriptor_spread.for_set(fs, mols, columns=[stem])
    if not res.get("ok"):
        return ok({"ok": False, "descriptor": name, "library": lib,
                   "reason": res.get("reason")})
    prof = descriptor_spread.profile((res.get("records") or {}).get(stem), cond)
    out = {"ok": True, "descriptor": name, "library": lib,
           "profile": prof, "restricted": res.get("restricted"),
           "n_molecules": res.get("n_molecules"),
           "n_conformers": res.get("n_conformers"),
           "thresholds": {"resolved": descriptor_spread.RESOLVED,
                          "marginal": descriptor_spread.MARGINAL}}
    if plot:
        detail = descriptor_spread.per_molecule(fs, stem, mols,
                                                condensation=cond)
        out["plot"] = (interactive.conformer_spread(detail, prof)
                       if detail.get("ok") else detail)
    return ok(out)


@app.get("/api/runs/{run_id}/descriptor-map")
def run_descriptor_map(run_id: str, name: str, candidate_id: str | None = None):
    """One descriptor drawn: a schematic of the quantity, the molecules' common
    core, and every train and hold-out molecule with the site marked.
    See `descriptor_map.descriptor_map`."""
    return ok(descriptor_map.descriptor_map(
        RUNS_DIR / _safe_id("run", run_id), name, candidate_id))


@app.get("/api/schematics/{name}")
def schematic(name: str):
    """One descriptor-family schematic as SVG. Served as a file and shown in an
    `<img>`, so a vendored third-party SVG cannot execute script on our page."""
    return Response(schematics.read(name), media_type="image/svg+xml",
                    headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/runs/{run_id}/conformer")
def run_conformer(run_id: str, name: str, smiles: str):
    """The 3D structure behind one condensed descriptor value of one molecule.

    `_lowE` and `_min`/`_max` name a real conformer; a `_boltz` or `_avg` value
    is an ensemble average and no conformer carries it, so the lowest-energy one
    comes back marked as a placeholder with the weight it holds. See
    `conformers.for_descriptor`."""
    from . import names as _names
    _safe_id("run", run_id)                 # the id is checked even though the
    col = str(name).split("::")[-1]         # geometry does not live in the run
    ax = _names.axes(col)
    set_key = str(name).partition("::")[0]
    lib = set_key.split(".", 1)[1] if "." in set_key else set_key
    fs = features.get_set(lib)
    key, matched_by = conformers.molecule_match(fs, smiles)
    if not key:
        return ok({"status": "not_found", "reason": (
            f"'{lib}' has no row for this structure, so its conformers cannot "
            f"be located.")})
    stem = _names.strip_condensation(col)
    # `axes` knows one site; the drawing needs every atom the quantity is
    # measured on, which is what `measurement` parses.
    measure = _names.measurement(col, conformers.site_labels(fs))
    out = conformers.for_descriptor(fs, key, stem, ax["condensation"],
                                    ax["site"], measure)
    out["measurement"] = measure
    out["descriptor"] = name
    out["molecule_key"] = key
    out["matched_by"] = matched_by
    # Said whenever the join was not exact, since the structure on screen is
    # then the library's record of the molecule rather than the sheet's.
    out["match_note"] = {
        "inchikey": (f"Found in '{lib}' by InChIKey, not by SMILES: the "
                     f"library writes this molecule differently (here, often "
                     f"with a stereocentre your sheet does not specify)."),
        "smiles_noH": f"Found in '{lib}' through its smiles_noH column.",
        "mirror": (f"'{lib}' holds the other enantiomer, so this is the mirror "
                   f"image of the molecule in your sheet. Handedness-independent "
                   f"values are identical; the 3D arrangement is reflected."),
    }.get(matched_by)
    return ok(out)


@app.get("/api/runs/{run_id}/orbitals")
def run_orbitals(run_id: str, name: str, smiles: str, which: str = "frontier"):
    """HOMO and LUMO (`which=frontier`), or the NBO an `nbo_*` descriptor is
    about (`which=nbo`), of the conformer the 3D view shows for this
    descriptor, as cube files. The same conformer as `run_conformer` picks, so
    the surface sits on the structure under it. See `orbitals.frontier` and
    `orbitals.nbo`, which refuse an orbital that fails the overlap check rather
    than drawing it."""
    from . import orbitals
    from . import names as _names
    if which not in ("frontier", "nbo"):
        raise HTTPException(400, "which must be frontier or nbo")
    d = json.loads(run_conformer(run_id, name, smiles).body)
    if d.get("status") != "ok" or not d.get("folder"):
        return ok({"ok": False, "reason": d.get("reason") or
                   "The conformer behind this value could not be located."})
    set_key = str(name).partition("::")[0]
    lib = set_key.split(".", 1)[1] if "." in set_key else set_key
    cfg, _ = conformers.source(features.get_set(lib))
    folder = Path(cfg.get("root") or ".").expanduser() / d["folder"]
    if which == "nbo":
        stem = _names.strip_condensation(str(name).split("::")[-1])
        out = orbitals.nbo(folder, stem, d.get("site_atoms") or [])
    else:
        out = orbitals.frontier(folder)
    out["conformer"] = d.get("conformer")
    return ok(out)


@app.get("/api/runs/{run_id}/table")
def run_table(run_id: str, which: str = "modelling_table"):
    if which not in ("modelling_table", "descriptor_matrix"):
        raise HTTPException(400, "which must be modelling_table or descriptor_matrix")
    p = RUNS_DIR / _safe_id("run id", run_id) / "artifacts" / f"{which}.csv"
    if not p.exists():
        raise HTTPException(404, f"No artifact {which}")
    return FileResponse(p, media_type="text/csv", filename=f"{run_id}-{which}.csv")


@app.get("/api/runs/{run_id}/model-table")
def run_model_table(run_id: str, candidate_id: str):
    """One kept model's own table: name, SMILES, outcome, its descriptors.

    The whole descriptor matrix is 500 columns of which the model uses a
    handful, and the modelling table has no descriptors at all - so neither
    artifact is what you hand to another ML tool to check this model. This is:
    the same rows, the model's own descriptors, raw values, ASCII-safe headers.
    """
    rid = _safe_id("run id", run_id)
    run_dir = RUNS_DIR / rid
    results = pipeline.load_results(rid)
    model = next((m for m in results["models"]
                  if m["candidate_id"] == candidate_id), None)
    if model is None:
        raise HTTPException(404, f"Model {candidate_id} is not among the kept "
                                 f"models of {rid}")
    art = run_dir / "artifacts"
    table = pd.read_csv(art / "modelling_table.csv", encoding="utf-8")
    X_raw = pd.read_csv(art / "descriptor_matrix.csv", encoding="utf-8")
    frame, _record = export.model_table(model, results["outcome"], table, X_raw)
    return Response(
        content=frame.to_csv(index=False, encoding="utf-8").encode("utf-8"),
        media_type="text/csv",
        headers={"Content-Disposition":
                 f'attachment; filename="{rid}-{candidate_id}-checkml.csv"'})


@app.post("/api/runs/{run_id}/cobra")
def run_cobra(run_id: str, body: dict):
    """Run the COBRA battery for one kept model, after the run has finished.

    The battery earns its cost when you are choosing between two or three
    finalists, not when characterising every model a 24-workflow run kept - so it
    is available here rather than only as an all-or-nothing setting before the
    run. The result is written back into the run's results and appended to its
    manifest, so it is as traceable as anything computed during the run itself.
    """
    run_id = _safe_id("run id", run_id)
    cid = _safe_id("model id", body.get("candidate_id", ""))
    cycles = body.get("cycles")
    repeats = body.get("cycle_repeats")
    return ok(pipeline.cobra_on_demand(
        run_id, cid,
        None if cycles in (None, "") else int(cycles),
        None if repeats in (None, "") else int(repeats)))


# --------------------------------------------------------------------------- #
# 5. saving and reusing models
# --------------------------------------------------------------------------- #
@app.post("/api/runs/{run_id}/validate")
def run_validate(run_id: str, body: dict):
    """Run the y-randomisation test for one kept model, after the run.

    `n_validated` tests only the first few, so most kept models carry the verdict
    `untested` - deliberately ranked below `pass`, because nobody testing it is not
    the same as it passing. This settles one of them. A p-value changes the verdict
    and therefore the ranking of every row, so the response carries the new ranks.
    """
    run_id = _safe_id("run id", run_id)
    cid = _safe_id("model id", body.get("candidate_id", ""))
    n = body.get("n_permutations")
    if n not in (None, ""):
        n = int(n)
        if not (10 <= n <= 2000):
            raise HTTPException(400, (
                f"{n} permutations is outside the usable range. Below 10 the "
                f"p-value has no resolution - the smallest it can report is "
                f"1/(n+1) - and above 2000 the test costs more than the run did."))
    return ok(pipeline.validate_on_demand(
        run_id, cid, None if n in (None, "") else int(n)))


@app.get("/api/runs/{run_id}/collinearity")
def model_collinearity(run_id: str, candidate_id: str):
    """Pairwise R2 and VIF among one model's own descriptors.

    Computed on the training rows of the matrix the model was fitted on, not on
    the raw all-rows descriptor table the heatmap used to read.
    """
    return ok(collinearity.for_model(_safe_id("run id", run_id),
                                     _safe_id("model id", candidate_id)))


@app.get("/api/runs/{run_id}/alternatives")
def model_alternatives(run_id: str, candidate_id: str, descriptor: str = "",
                       min_r: float = alternatives.DEFAULT_MIN_R,
                       max_candidates: int = alternatives.DEFAULT_MAX_CANDIDATES,
                       score: bool = True):
    """What else could have stood in each of this model's descriptors' place.

    The descriptors correlated with the ones the model chose - the near-duplicates
    preprocessing pruned above all - and, for each, the model you would have if
    you swapped it in, scored on the same folds as the leaderboard. Read-only:
    nothing is written back and no swap is adopted, because picking the best of
    twenty scored swaps is a search and its maximum is biased upward.
    """
    if not (0.0 <= min_r <= 1.0):
        raise HTTPException(400, (
            f"min_r must be between 0 and 1; {min_r} is not a correlation. "
            f"Below about 0.8 a swap is a different descriptor rather than "
            f"another reading of the same one."))
    if not (1 <= max_candidates <= 100):
        raise HTTPException(400, (
            f"max_candidates must be between 1 and 100; each one costs a full "
            f"cross-validation, which is seconds with a random forest."))
    try:
        return ok(alternatives.for_model(
            _safe_id("run id", run_id), _safe_id("model id", candidate_id),
            descriptor or None, float(min_r), int(max_candidates), bool(score)))
    except KeyError as exc:
        raise HTTPException(404, str(exc).strip('"'))


def _replacements(body: dict) -> dict[str, str]:
    """The {descriptor out: descriptor in} map, checked for shape.

    Accepts the mapping directly or as a list of {out, in} pairs, because the
    interface builds it one row at a time and a JSON object with descriptor
    names as keys is awkward to assemble there.
    """
    raw = body.get("replacements")
    if isinstance(raw, list):
        try:
            raw = {str(d["out"]): str(d["in"]) for d in raw}
        except (KeyError, TypeError) as exc:
            raise HTTPException(400, (
                "Each replacement must be an object with an 'out' descriptor "
                "and an 'in' one.")) from exc
    if not isinstance(raw, dict) or not raw:
        raise HTTPException(400, (
            "No replacement was given. Send 'replacements' as a mapping from "
            "each descriptor being replaced to the one replacing it."))
    return {str(k): str(v) for k, v in raw.items()}


@app.post("/api/runs/{run_id}/alternatives/combination")
def alternatives_combination(run_id: str, body: dict):
    """Score the model with several descriptors replaced at once, writing nothing.

    The one-at-a-time table cannot answer "are these two better together": two
    swaps that each look neutral can be worth having jointly, and two that each
    look like gains can be measuring the same thing twice. This fits the
    combination, on the leaderboard's own folds, and reports it beside each
    swap's value alone.
    """
    try:
        return ok(alternatives.combination(
            _safe_id("run id", run_id),
            _safe_id("model id", body.get("candidate_id", "")),
            _replacements(body)))
    except KeyError as exc:
        raise HTTPException(404, str(exc).strip('"'))
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/runs/{run_id}/alternatives/adopt")
def alternatives_adopt(run_id: str, body: dict):
    """Add the swapped model to this run, re-fitted and re-tested as its own model.

    Not a promotion of the preview's number: the model is cross-validated on the
    run's protocol, given its own permutation test with the descriptors held
    fixed, assessed and reranked. What cannot be undone is that the combination
    was chosen by reading cross-validated scores, so the new model carries an
    `adopted_swap` record saying so.
    """
    n_perm = body.get("n_permutations")
    if n_perm is not None and not (0 < int(n_perm) <= 10000):
        raise HTTPException(400, (
            f"n_permutations must be between 1 and 10000; {n_perm} is not a "
            f"null distribution."))
    try:
        return ok(pipeline.adopt_descriptor_swap(
            _safe_id("run id", run_id),
            _safe_id("model id", body.get("candidate_id", "")),
            _replacements(body),
            None if n_perm is None else int(n_perm),
            body.get("n_combinations_scored")))
    except KeyError as exc:
        raise HTTPException(404, str(exc).strip('"'))
    except ValueError as exc:
        raise HTTPException(400, str(exc))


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


@app.get("/api/screening/origins")
def screening_origins():
    """Every physical data file that has completed runs, with its sessions.

    Keyed on the file's own hash, not on the project name (free text, editable) or
    the session id (a new one per upload of the same file).
    """
    return ok(catalogue.origins())


@app.post("/api/screening/models")
def screening_models(body: dict):
    """Every kept model and every saved model matching a data origin and databases.

    Exhaustive - nothing truncated - because the interface ranks it, and a ranking
    over a truncated list is a claim about a sample rather than about the runs.
    """
    return ok(catalogue.models_for(
        body.get("file_sha256_16") or None,
        body.get("feature_sets") or None,
        body.get("outcome") or None,
        collapse=bool(body.get("collapse"))))


@app.post("/api/screening")
def screening(body: dict):
    """Predict for a set of ligands with several models at once.

    A model is named either by a saved `folder` or by `{run_id, candidate_id}` -
    a kept model that was never saved is screenable, because the estimator is
    refitted from the run's own artifacts (`store.bundle_from_run`) and gives the
    same prediction a saved copy would.
    """
    picks = []
    for f in (body.get("folders") or []):
        picks.append({"kind": "saved", "folder": _safe_id("folder", str(f))})
    for m in (body.get("models") or []):
        if m.get("folder"):
            picks.append({"kind": "saved",
                          "folder": _safe_id("folder", str(m["folder"]))})
        else:
            picks.append({"kind": "run",
                          "run_id": _safe_id("run id", str(m.get("run_id", ""))),
                          "candidate_id": _safe_id("model id",
                                                   str(m.get("candidate_id", "")))})
    if not picks:
        raise HTTPException(400, "Choose at least one model to screen with.")

    loaded = []
    for p in picks:
        if p["kind"] == "saved":
            import joblib
            d = store._folder(p["folder"])
            meta = store.get_saved(p["folder"])
            bundle = joblib.load(d / "model.joblib")
            key = p["folder"]
        else:
            bundle, meta = store.bundle_from_run(p["run_id"], p["candidate_id"])
            key = f"{p['run_id']}:{p['candidate_id']}"
        loaded.append({"key": key, "bundle": bundle, "meta": meta, **p})

    metas = [x["meta"] for x in loaded]
    outcomes = sorted({m.get("outcome") for m in metas})
    if len(outcomes) > 1:
        which = ", ".join("{} predicts {}".format(m.get("name"), m.get("outcome"))
                          for m in metas)
        raise HTTPException(400, (
            f"These models do not predict the same thing: {which}. A single table "
            f"of predictions would put {' and '.join(str(o) for o in outcomes)} "
            f"under one heading, which cannot be compared. Screen one outcome at "
            f"a time."))
    outcome = outcomes[0]

    # the virtual space of the first model, excluding everything it has already
    # seen a measurement for - screening your own training set is not screening.
    ligands = [str(l) for l in (body.get("ligands") or [])]
    source = "the list given"
    if not ligands and body.get("session_id"):
        ligands = _clean(body["session_id"])["ligands"]
        source = "the ligands in this session's table"
    if not ligands:
        measured = set()
        for m in metas:
            td = m.get("training_data") or {}
            measured |= set(td.get("measured_ligands") or td.get("train_ligands") or [])
        feature_sets = sorted({fs for m in metas for fs in (m.get("feature_sets") or [])})
        ligands = features.virtual_space(feature_sets, sorted(measured))["candidates"]
        source = ("every ligand in the descriptor databases that none of these "
                  "models has a measurement for")
    if not ligands:
        raise HTTPException(400, "No ligands to predict for.")
    canon = [c for c in (chem.canonical_smiles(s) for s in ligands) if c]

    per_model, rows = [], {}
    for x in loaded:
        meta, key = x["meta"], x["key"]
        res = store._predict_with(x["bundle"], meta, canon,
                                  folder=x.get("folder"))
        per_model.append({
            "key": key,
            "fitted_on": (meta.get("fit") or {}).get("fitted_on")
                         or meta.get("fitted_on") or "train",
            "n_fitted": (meta.get("training_data") or {}).get("n_fitted"),
            "folder": x.get("folder"),
            "run_id": meta.get("run_id"), "candidate_id": meta.get("candidate_id"),
            "saved": x["kind"] == "saved",
            "name": meta["name"], "outcome": meta["outcome"],
            "model_label": meta["model_label"],
            "cv_r2": (meta.get("performance") or {}).get("cv_r2"),
            "verdict": (meta.get("validity") or {}).get("verdict"),
            "n_features": meta.get("n_features") or len(x["bundle"]["features"]),
            "n_predicted": res["n_predicted"],
            "n_skipped_no_descriptors": res["n_skipped_no_descriptors"],
            "database_drift": res["database_drift"],
            "message": res.get("message"),
        })
        for r in res["predictions"]:
            row = rows.setdefault(r["ligand_smiles"], {
                "ligand_smiles": r["ligand_smiles"], "predictions": {},
                "already_measured": False, "in_training_set": False})
            row["predictions"][key] = {
                "value": r["prediction"], "uncertainty": r["uncertainty"],
                "within_training_range": r["within_training_range"]}
            # True if *any* model has seen it: for a screening decision what
            # matters is whether the ligand is still a candidate at all.
            row["already_measured"] |= bool(r["already_measured"])
            row["in_training_set"] |= bool(r["in_training_set"])

    out = list(rows.values())
    for row in out:
        vals = [d["value"] for d in row["predictions"].values()
                if d["value"] is not None]
        row["n_models"] = len(vals)
        row["mean_prediction"] = round(sum(vals) / len(vals), 3) if vals else None
        # The spread across models is the honest uncertainty for a screening
        # decision made from several of them, and it is not the same thing as any
        # one model's own uncertainty.
        row["spread_across_models"] = (round(max(vals) - min(vals), 3)
                                       if len(vals) > 1 else None)
    out.sort(key=lambda r: (r["mean_prediction"] is None,
                            -(r["mean_prediction"] or 0.0)))
    return ok({
        "outcome": outcome,
        "models": per_model,
        "candidate_source": source,
        "n_requested": len(canon),
        "n_predicted": len(out),
        "ligands": out,
        "note": ("Models are listed in the order you chose them. 'spread across "
                 "models' is the disagreement between them for that ligand - a "
                 "large spread on a high mean is a ligand worth measuring "
                 "precisely because the models cannot agree about it."),
        # Said once, here, rather than left for the reader to work out: the model
        # that predicts is not the fit the scores describe.
        "fit_note": (
            "These predictions come from models refitted on every measured row - "
            "training split and hold-out together - because a screening decision "
            "should use every measurement you have. The scores beside each model "
            "were measured on its training split alone: they estimate how well "
            "that procedure generalises, not how well this exact fit does, and "
            "this fit has no hold-out left to check it against."
            if any(m.get("fitted_on") == "train+test" for m in per_model) else
            "These models had no hold-out, so the fit that predicts is the same "
            "fit the scores describe."),
        "generated_utc": store.utc_now(),
    })


@app.post("/api/screening/projection")
def screening_projection(body: dict):
    """One 2D map over the descriptors of SEVERAL chosen models, plus their
    prediction distribution.

    `interactive.projection` needed no change for this - it takes the descriptor
    list as an opaque argument - so the work here is reconciling several models:
    the union of their descriptors, the union of their descriptor databases, and
    one colour scale. Three things are reported rather than swallowed, because each
    would otherwise be a silent misreading:

    - a model whose descriptors are not in the union matrix (the projection's own
      `f in columns` filter would drop it without a word)
    - a wider descriptor set means PC1 and PC2 explain less of the spread; the axis
      labels carry the percentages and the caller should read them
    - models fitted on different modelling tables are being drawn over a measured
      set none of them saw on its own
    """
    picks = body.get("models") or []
    if not picks:
        raise HTTPException(400, "Choose at least one model to project.")

    loaded, sets, feats, tables, measured = [], set(), [], set(), set()
    for m in picks:
        if m.get("folder"):
            import joblib
            folder = _safe_id("folder", str(m["folder"]))
            meta = store.get_saved(folder)
            bundle = joblib.load(store._folder(folder) / "model.joblib")
            key = folder
        else:
            bundle, meta = store.bundle_from_run(
                _safe_id("run id", str(m.get("run_id", ""))),
                _safe_id("model id", str(m.get("candidate_id", ""))))
            key = f"{m.get('run_id')}:{m.get('candidate_id')}"
        loaded.append({"key": key, "bundle": bundle, "meta": meta,
                       "folder": m.get("folder")})
        sets |= set(meta.get("feature_sets") or [])
        for f in bundle["features"]:
            if f not in feats:
                feats.append(f)
        td = meta.get("training_data") or {}
        if td.get("table_hash"):
            tables.add(td["table_hash"])
        measured |= set(td.get("measured_ligands") or td.get("train_ligands") or [])

    outcomes = sorted({x["meta"].get("outcome") for x in loaded})
    if len(outcomes) > 1:
        raise HTTPException(400, (
            f"These models predict {' and '.join(str(o) for o in outcomes)}. One "
            f"colour scale cannot hold both, so the map would be meaningless. "
            f"Project one outcome at a time."))

    sets = sorted(sets)
    candidates = body.get("ligands") or features.virtual_space(
        sets, sorted(measured))["candidates"]
    Xm, _ = features.build_matrix(sorted(measured), sets, drop_incomplete=False)
    Xc, _ = features.build_matrix(candidates, sets, drop_incomplete=False)

    placed = [f for f in feats if f in Xm.columns and f in Xc.columns]
    dropped = [f for f in feats if f not in placed]
    unplaceable = [x["key"] for x in loaded
                   if not all(f in placed for f in x["bundle"]["features"])]
    if len(placed) < 2:
        raise HTTPException(400, (
            f"Only {len(placed)} of the {len(feats)} descriptors these models use "
            f"could be rebuilt from {', '.join(sets)}, and a 2D projection needs "
            f"two. The models may have been fitted on databases that are no longer "
            f"available."))

    # One prediction per candidate, averaged over the chosen models, on the same
    # scale the map colours by.
    canon = [c for c in Xc["ligand_smiles"]]
    per_lig: dict[str, list[float]] = {}
    for x in loaded:
        res = store._predict_with(x["bundle"], x["meta"], canon,
                                  folder=x.get("folder"))
        for r in res["predictions"]:
            per_lig.setdefault(r["ligand_smiles"], []).append(r["prediction"])
    predictions = {k: round(sum(v) / len(v), 4) for k, v in per_lig.items() if v}

    # Computed once: it comes back as a numpy array, and `array or []` is
    # ambiguous rather than falsy.
    meas_vals = _measured_outcomes(loaded[0]["meta"], list(Xm["ligand_smiles"]))
    proj = interactive.projection(
        Xm, Xc, placed,
        outcome=meas_vals,
        outcome_label=outcomes[0] or "outcome",
        predictions=predictions,
        max_candidates=int(body.get("max_candidates",
                                    interactive.DEFAULT_MAX_CANDIDATES)),
        # ee and ΔΔG‡ are signed: the candidates worth drawing are the largest in
        # magnitude, not the most positive.
        objective=ingest.objective_for(outcomes[0]))
    # The correlation among the descriptors the map is drawn over, on the same
    # measured molecules the projection is fitted on. Asked for alongside the map
    # because "these two axes explain 80%" and "these two descriptors say the same
    # thing" are different questions, and a PCA answers only the first.
    corr = None
    if body.get("with_correlation", True):
        try:
            corr = interactive.correlation_map(
                Xm.loc[Xm[placed].notna().all(axis=1), placed],
                title=f"Correlation among the {len(placed)} descriptors on this map")
        except ValueError as exc:
            corr = {"error": str(exc)}
    return ok({
        **proj,
        "correlation": corr,
        "n_models": len(loaded),
        "descriptors": placed,
        "descriptors_by_model": [
            {"key": x["key"], "name": x["meta"].get("name"),
             "features": list(x["bundle"]["features"])} for x in loaded],
        "n_descriptors": len(placed),
        "descriptors_dropped": dropped,
        "models_not_fully_placed": unplaceable,
        "feature_sets": sets,
        "table_hashes": sorted(tables),
        "prediction_summary": _spread(list(predictions.values())),
        "measured_summary": _spread(
            [] if meas_vals is None
            else [v for v in list(meas_vals) if v is not None]),
        "note": (
            f"Projected over the {len(placed)} descriptors these {len(loaded)} "
            f"model(s) use between them, fitted on the measured molecules only. A "
            f"wider descriptor set means PC1 and PC2 carry less of the spread - "
            f"read the percentages on the axes."
            + (f" {len(dropped)} descriptor(s) could not be rebuilt and are left "
               f"out of the projection." if dropped else "")
            + (f" These models were fitted on {len(tables)} different modelling "
               f"tables, so this measured set is not the one any single model saw."
               if len(tables) > 1 else "")),
    })


def _spread(values: list[float]) -> dict | None:
    """min / median / max of a list, for a distribution caption."""
    import numpy as _np
    v = [float(x) for x in values if x is not None]
    if not v:
        return None
    a = _np.asarray(v, float)
    return {"n": int(a.size), "min": round(float(a.min()), 3),
            "median": round(float(_np.median(a)), 3),
            "max": round(float(a.max()), 3),
            "mean": round(float(a.mean()), 3),
            "sd": round(float(a.std(ddof=1)), 3) if a.size > 1 else None}


@app.post("/api/models/{folder}/projection")
def model_projection(folder: str, body: dict):
    """Ligand space in 2D, coloured by the predicted outcome.

    Uses only the descriptors the model actually selected, so the picture is the
    space the model sees rather than the whole library. With
    `colour_by: "prediction"` the candidates are predicted here rather than being
    passed in, so the map and the screening table cannot disagree about a number;
    the measured ligands are shown at their *measured* value on the same scale,
    which is the only way the two sets are comparable.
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

    predictions, measured_values = None, None
    if body.get("colour_by") == "prediction":
        pred = store.predict(folder, list(Xc["ligand_smiles"]))
        predictions = {r["ligand_smiles"]: r["prediction"]
                       for r in pred["predictions"]}
        # The measured ligands' own outcome, so both sets sit on one colour scale.
        # Recovered from the run this model was saved from; if that run's table is
        # gone the map still draws, uncoloured for those points rather than
        # coloured with a guess.
        measured_values = _measured_outcomes(meta, list(Xm["ligand_smiles"]))

    return ok(interactive.projection(
        Xm, Xc, feats, outcome=measured_values,
        outcome_label=meta.get("outcome", "outcome"),
        predictions=predictions,
        max_candidates=int(body.get("max_candidates",
                                    interactive.DEFAULT_MAX_CANDIDATES)),
        # ee and ddg are ranked by |prediction|: the strongly (S,S)-selective
        # candidates are as interesting as the (R,R) ones. The union route
        # passed this from the start; this one kept ranking by the signed value.
        objective=ingest.objective_for(meta.get("outcome", "outcome"))))


def _measured_outcomes(meta: dict, ligands: list[str]):
    """The measured outcome per ligand, from the run this model came from."""
    import numpy as np
    path = (RUNS_DIR / str(meta.get("run_id", "")) / "artifacts"
            / "modelling_table.csv")
    if not path.exists():
        return None
    table = pd.read_csv(path, encoding="utf-8")
    if "ligand_smiles" not in table.columns or meta["outcome"] not in table.columns:
        return None
    by_ligand = (table.groupby("ligand_smiles")[meta["outcome"]].mean().to_dict())
    return np.array([by_ligand.get(lg, float("nan")) for lg in ligands], float)


@app.get("/api/cache")
def cache_stats():
    return ok(cache.stats())


@app.delete("/api/cache")
def cache_clear():
    return ok(cache.clear())
