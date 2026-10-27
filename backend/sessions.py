"""A session = one uploaded table and everything decided about it.

Kept on disk so the interface can be closed and reopened, and so the record of
"which file, which columns, which corrections" survives with the run.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pandas as pd

from . import identity, ingest
from .paths import SESSIONS_DIR
from .provenance import (content_hash, file_hash, frame_hash, new_id,
                         to_jsonable, utc_now)


def _dir(session_id: str) -> Path:
    name = Path(str(session_id)).name
    if name != session_id or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or ".." in name:
        raise KeyError(f"Unknown session '{session_id}'")
    d = SESSIONS_DIR / name
    if not (d / "session.json").exists():
        raise KeyError(f"Unknown session '{session_id}'")
    return d


def _read_and_detect(d: Path, stored: Path, sheet: str | None,
                     header_row: int | None) -> dict:
    """Read the stored upload, detect the columns, and write raw.csv.

    Shared by `create` and `reread` so that changing the sheet or the header row
    goes through exactly the same detection as the first read.
    """
    df, info = ingest.read_table(
        stored, sheet, header="auto" if header_row is None else int(header_row))
    detected = ingest.detect_columns(df)
    # EVERY column starts ignored. Detection's guesses are in
    # `detected["suggested_columns"]` for the interface to offer; applying them
    # here would decide, for the chemist, that the first SMILES column is the
    # ligand and the first numeric column called `yield` is the target - which
    # on a reaction table averaged 27 catalysts over every substrate.
    columns = {c: dict(ingest.DEFAULT_ANNOTATION) for c in df.columns}
    legacy, id_kind = ingest.legacy_from_columns(columns)
    mapping = {**legacy, "columns": columns,
               # A DICT, not a list - see the merge below for why that matters.
               "column_encoders": {}}
    issues, summary = ingest.validate(df, mapping, id_kind)
    df.to_csv(d / "raw.csv", index=False, encoding="utf-8")
    return {
        "file_info": info,
        "table_hash": frame_hash(df),
        "detected": detected,
        "mapping": mapping,
        "mapping_source": "nothing annotated yet",
        # How a row is identified follows from the annotations - one structure
        # column is a molecule, several inputs are a reaction - and nothing is
        # annotated yet, so this is the default until the chemist confirms.
        "identity_kind": id_kind,
        "identity": identity.describe(id_kind),
        "issues": [i.dict() for i in issues],
        "summary": summary,
        "preview": _preview(df),
    }


# A project name is a label, not an identifier: two projects may share one, and
# the session id remains the key. Bounded so it cannot become a wall of text in a
# table cell, and stripped of control characters.
MAX_PROJECT_NAME = 120


def clean_project_name(name: str | None, fallback: str = "") -> str:
    """A display name: collapsed whitespace, bounded, never a path component."""
    text = re.sub(r"\s+", " ", str(name or "")).strip()
    text = "".join(c for c in text if c.isprintable())
    if not text:
        text = re.sub(r"\s+", " ", str(fallback or "")).strip()
    return text[:MAX_PROJECT_NAME]


def create(upload_path: Path, original_name: str, sheet: str | None = None,
           header_row: int | None = None, project_name: str | None = None) -> dict:
    sid = new_id("ds")
    d = SESSIONS_DIR / sid
    (d / "upload").mkdir(parents=True, exist_ok=True)
    # never trust a filename from a browser: strip any directory part
    original_name = Path(str(original_name)).name or "uploaded_table.csv"
    stored = d / "upload" / original_name
    shutil.copy2(upload_path, stored)

    read = _read_and_detect(d, stored, sheet, header_row)
    info = read.pop("file_info")
    state = {
        "session_id": sid,
        # Falls back to the filename stem rather than being left blank: an unnamed
        # project in the library reads as a run id again, which is the thing this
        # is here to fix.
        "project_name": clean_project_name(project_name, Path(original_name).stem),
        "created_utc": utc_now(),
        "file": {**info, "original_name": original_name,
                 "stored_at": str(stored), "sha256_16": file_hash(stored)},
        **read,
        "history": [{"utc": utc_now(), "action": "upload",
                     "detail": {"file": original_name, "rows": info["n_rows"],
                                "header_row": info["header_row"],
                                "sheet": info.get("sheet_used"),
                                "project_name": clean_project_name(
                                    project_name, Path(original_name).stem)}}],
    }
    _write(d, state)
    return state


def reread(session_id: str, sheet: str | None = None,
           header_row: int | None = None) -> dict:
    """Read the same file again from a different sheet or header row.

    Header detection can be wrong, and a workbook with twelve sheets rarely wants
    the first one. Everything downstream of the read is discarded rather than
    kept: a confirmed mapping names columns that may no longer exist, and a tidy
    table built from the wrong header row is worse than none.
    """
    d = _dir(session_id)
    state = get(session_id)
    stored = Path(state["file"]["stored_at"])
    if not stored.exists():
        raise FileNotFoundError(
            f"The uploaded copy of '{state['file']['original_name']}' is no "
            f"longer on disk. Upload the file again.")

    read = _read_and_detect(d, stored, sheet, header_row)
    info = read.pop("file_info")
    state["file"] = {**state["file"], **info}
    state.update(**read)
    for key in ("clean", "blocking_issues", "can_proceed", "mode",
                "replicate_policy", "excluded_rows"):
        state.pop(key, None)
    (d / "clean.csv").unlink(missing_ok=True)
    state["history"].append({"utc": utc_now(), "action": "reread", "detail": {
        "sheet": info.get("sheet_used"), "header_row": info["header_row"],
        "header_row_source": info["header_row_source"],
        "rows": info["n_rows"], "columns": info["n_columns"]}})
    _write(d, state)
    return state


def _preview(df: pd.DataFrame, n: int = 12) -> dict:
    head = df.head(n)
    # cast to object first: a float64 column cannot hold None, so blanks would
    # survive as NaN and NaN is not valid JSON
    head = head.astype(object).where(pd.notna(head), None)
    return {"columns": list(df.columns),
            "rows": head.to_dict("records"),
            "n_rows": int(len(df))}


def _write(d: Path, state: dict) -> None:
    (d / "session.json").write_text(json.dumps(to_jsonable(state), indent=2), encoding="utf-8")


def get(session_id: str) -> dict:
    return json.loads((_dir(session_id) / "session.json").read_text(encoding="utf-8"))


def raw_table(session_id: str) -> pd.DataFrame:
    return pd.read_csv(_dir(session_id) / "raw.csv", encoding="utf-8")


def excluded_rows(session_id: str) -> list[int]:
    """The rows of the uploaded file the chemist has removed, 0-based."""
    return list(get(session_id).get("excluded_rows") or [])


def modelling_table(session_id: str) -> pd.DataFrame:
    """The uploaded table with the removed rows dropped, original index kept.

    The index is deliberately not reset: `source_row` is derived from it, so a
    message about row 14 still names row 14 of the sheet after row 9 is removed.
    """
    df = raw_table(session_id)
    drop = [i for i in excluded_rows(session_id) if 0 <= i < len(df)]
    return df.drop(index=df.index[drop]) if drop else df


def set_excluded_rows(session_id: str, rows) -> dict:
    """Remove rows of the uploaded file from everything downstream.

    A gallery of structures is where a wrong ligand shows itself, so it is also
    where it should be possible to drop it. The file on disk is never touched -
    the exclusion is a session decision, recorded in the history and reversible -
    and the tidy table is rebuilt here rather than later, so the row count the
    chemist is shown is the one the run will use.
    """
    d = _dir(session_id)
    state = get(session_id)
    n = len(raw_table(session_id))
    clean_rows = sorted({int(r) for r in (rows or [])})
    bad = [r for r in clean_rows if not (0 <= r < n)]
    if bad:
        raise ValueError(
            f"Row {bad[0] + 1} is not in this file, which has {n} rows. The rows "
            f"to remove are given as 0-based positions in the uploaded table.")
    if len(clean_rows) >= n:
        raise ValueError(
            f"That would remove all {n} rows and leave nothing to model. Keep at "
            f"least one row, or upload a different file.")
    state["excluded_rows"] = clean_rows
    _write(d, state)
    state["history"].append({"utc": utc_now(), "action": "set_excluded_rows",
                             "detail": {"n_excluded": len(clean_rows),
                                        "rows": clean_rows[:50]}})
    _write(d, state)
    # A confirmed mapping names a tidy table built from the old row set, so it is
    # rebuilt under the same choices rather than left to disagree with the file.
    if state.get("mapping_source") == "user-confirmed":
        return set_mapping(session_id, dict(state["mapping"]),
                           state.get("replicate_policy", "mean"),
                           state.get("identity_kind"),
                           state.get("temperature_k"))
    return get(session_id)


def clean_table(session_id: str) -> pd.DataFrame:
    p = _dir(session_id) / "clean.csv"
    if not p.exists():
        raise FileNotFoundError("Confirm the column mapping first")
    return pd.read_csv(p, encoding="utf-8")


# Bookkeeping columns the pipeline adds or consumes; never a grouping variable.
_NOT_A_GROUP = {"ligand_smiles", "ligand_input", "source_row", "n_replicates"}


def group_column_candidates(session_id: str) -> dict:
    """Columns that could serve as the group for leave-one-group-out.

    A usable group column has at least two distinct values and fewer than one per
    row - a column with a unique value per row holds out a single row, and a
    constant column holds out everything. Returns the values too, so the
    interface can offer them instead of asking the user to type one.
    """
    table = clean_table(session_id)
    outcomes = set(get(session_id).get("clean", {}).get("available_outcomes") or [])
    candidates = []
    for col in table.columns:
        if col in _NOT_A_GROUP or col in outcomes:
            continue
        # A float column is a measurement, not a label: `yield` has two dozen
        # distinct values and grouping by them means nothing.
        if pd.api.types.is_float_dtype(table[col]):
            continue
        vals = table[col].dropna()
        counts = vals.astype(str).value_counts()
        if not (2 <= len(counts) < len(table)):
            continue
        candidates.append({
            "column": col,
            "n_groups": int(len(counts)),
            "values": [{"value": str(v), "n_rows": int(c)}
                       for v, c in counts.items()][:50],
            "largest_value": str(counts.index[0]),
        })
    candidates.sort(key=lambda c: c["n_groups"])
    return {
        "candidates": candidates,
        "n_rows": int(len(table)),
        "columns_examined": [c for c in table.columns if c not in _NOT_A_GROUP],
        "advice": ("" if candidates else
                   "No column in this table can group the rows. Leave-one-group-out "
                   "needs a column such as reaction, batch, paper or substrate, with "
                   "at least two values and more than one row per value. Add one to "
                   "your file and upload it again - columns that are neither the "
                   "ligand nor an outcome are carried through untouched."),
    }


def set_mapping(session_id: str, mapping: dict,
                replicate_policy: str = "mean",
                identity_kind: str | None = None,
                temperature_k: float | None = None) -> dict:
    """Apply a user-corrected mapping, re-validate, and build the tidy table.

    `identity_kind` says whether the ligand column holds structures (the default)
    or identifiers. It is stored on the session because everything downstream -
    the descriptor join, the scaffold split, structure drawing, the stereo checks
    - has to know, and because a table of identifiers read as SMILES reports
    every ligand as unreadable while a table of SMILES read as identifiers splits
    one ligand written two ways into two.
    """
    d = _dir(session_id)
    state = get(session_id)
    # The removed rows are gone from here on: the tidy table, the validation
    # issues and every count the interface shows are about the rows being kept.
    df = modelling_table(session_id)

    # Merge on key presence, not on truthiness: sending ligand_name=None means
    # "there is no such column", and must be able to clear a wrong detection.
    merged = dict(state["mapping"])
    # Two shapes arrive here. The interface sends `columns` - one annotation per
    # column - and the old keys are DERIVED from it, in this one place, so the
    # two cannot drift. A caller sending only the old keys (a saved spec, a
    # test, an older client) gets its annotations derived the other way. Both
    # are dicts, so neither can go in the list loop below: `list(mapping[key])`
    # would store a bare list of column names and lose every choice - the same
    # silent drop that hit `group` twice, arriving by a new route.
    if "columns" in mapping and mapping["columns"] is not None:
        merged["columns"] = {c: ingest.clean_annotation(a, c)
                             for c, a in dict(mapping["columns"]).items()}
        legacy, id_kind = ingest.legacy_from_columns(merged["columns"])
        merged.update(legacy)
    else:
        for key in ("ligand", "ee", "yield", "ligand_name",
                    ingest.GENERIC_OUTCOME):
            if key in mapping:
                merged[key] = mapping[key] or None
        for key in ("reference", "notes", "keep_numeric", "group",
                    "descriptor_columns"):
            if key in mapping and mapping[key] is not None:
                merged[key] = list(mapping[key])
            merged.setdefault(key, [])
        id_kind = identity.clean_kind(
            identity_kind if identity_kind is not None
            else state.get("identity_kind"))
        if id_kind not in ("smiles", "name"):
            id_kind = identity.DEFAULT_KIND
        merged["columns"] = ingest.columns_from_legacy(
            merged, id_kind, list(df.columns))
        # `descriptor_columns` and `column_encoders` may also arrive with the
        # old keys; they are folded into the annotations above, and the id kind
        # is what the annotations say.
        id_kind = ingest.describe_key(merged["columns"])["identity_kind"]
    if "column_encoders" in mapping and mapping["column_encoders"] is not None:
        merged["column_encoders"] = dict(mapping["column_encoders"])
    merged.setdefault("column_encoders", {})
    for key in ("reference", "notes", "keep_numeric", "group",
                "descriptor_columns"):
        merged.setdefault(key, [])

    # The temperature ΔΔG‡ is derived at. Kept on the session so a later confirm
    # does not silently fall back to the default, and bounded because a typo
    # (2981 K) would give plausible-looking free energies ten times too large.
    if temperature_k is not None:
        t = float(temperature_k)
        if not (150.0 <= t <= 600.0):
            raise ValueError(
                f"A temperature of {t:g} K is outside 150-600 K. ΔΔG‡ = RT·ln(...) "
                f"scales with it, so a typo here rescales every free energy in the "
                f"run. Enter the reaction temperature in kelvin (298.15 K is 25 °C).")
        state["temperature_k"] = t
    temperature = state.get("temperature_k")
    issues, summary = ingest.validate(df, merged, id_kind)
    state.update(mapping=merged, mapping_source="user-confirmed",
                 issues=[i.dict() for i in issues], summary=summary,
                 replicate_policy=replicate_policy)

    blocking = [i for i in state["issues"] if i["severity"] == "error"]
    state["blocking_issues"] = blocking
    state["can_proceed"] = not blocking

    state["identity_kind"] = id_kind
    state["identity"] = identity.describe(id_kind)

    if not blocking:
        clean, report = ingest.build_clean_table(df, merged, replicate_policy,
                                                identity_kind=id_kind,
                                                temperature_k=temperature)
        clean.to_csv(d / "clean.csv", index=False, encoding="utf-8")
        state["clean"] = {
            **report,
            "columns": list(clean.columns),
            "table_hash": frame_hash(clean),
            "ligands": clean["ligand_smiles"].tolist(),
            # `ligands` is one entry per ROW. The distinct count is what gets
            # split, folded and held out, so the interface needs it separately -
            # without it the protocol preview counted rows and could promise
            # 5-fold where the run does leave-one-molecule-out.
            "n_rows": int(len(clean)),
            "n_molecules": int(clean["ligand_smiles"].astype(str).nunique()),
            "replicate_policy": replicate_policy,
            # MODELLABLE_OUTCOMES, not OUTCOME_KINDS: ΔΔG‡ is derived rather
            # than mapped, and it is the target this literature models.
            # How the row is keyed and how often it repeats - the two facts a
            # chemist needs before choosing the replicate policy.
            "key": report["key"],
            "replicates": report["replicates"],
            "label_columns": report["label_columns"],
            # ee, yield and the derived ΔΔG‡ first, then every other label under
            # its own name. One is modelled per run, chosen on the Workflows step.
            "available_outcomes": (
                [k for k in ("ee", "yield", "ddg")
                 if k in clean.columns and clean[k].notna().any()]
                + [k for k in report["label_columns"]
                   if k not in ingest.OUTCOME_KINDS and k in clean.columns
                   and clean[k].notna().any()]),
            # Built by exclusion, so a new outcome or descriptor column would
            # otherwise be offered as something to group by. `ddg_in_file` and
            # the chosen descriptor columns are excluded for the same reason:
            # they are data about the row, not a label for which experiment it
            # belongs to.
            "group_columns": [
                c for c in clean.columns
                if c not in {"ligand_smiles", "ligand_input", "source_row",
                             "n_replicates", "ddg", "ddg_in_file",
                             *ingest.MODELLABLE_OUTCOMES,
                             *report["label_columns"]}
                and c not in set(merged.get("descriptor_columns") or [])
                # A numeric input or descriptor is a measurement of the row, not
                # a label for which experiment it belongs to.
                and not ((merged.get("columns") or {}).get(c, {}).get("role")
                         in ("input", "descriptor")
                         and (merged.get("columns") or {}).get(c, {})
                         .get("identity") == "numeric")
                # Only the NUMERIC-encoded columns are excluded. A one-hot
                # `solvent` is still a legitimate leave-one-group-out column -
                # though doing both at once is refused, because the indicator
                # for the held-out group is constant on the training rows and
                # dropped, leaving the reported model one descriptor short of
                # the one that was scored.
                and (merged.get("column_encoders") or {}).get(c, {})
                    .get("encoder") not in ("numeric",)],
        }
        state["mode"] = "train" if state["clean"]["available_outcomes"] \
            else "virtual_screening"
    state["history"].append({"utc": utc_now(), "action": "set_mapping",
                             "detail": {"mapping": merged,
                                        "replicate_policy": replicate_policy,
                                        "blocking": len(blocking)}})
    _write(d, state)
    return state


def set_project_name(session_id: str, name: str) -> dict:
    """Rename the project. Recorded in the history, like every other decision."""
    d = _dir(session_id)
    state = get(session_id)
    old = state.get("project_name", "")
    new = clean_project_name(
        name, Path(state["file"].get("original_name", "project")).stem)
    if not new:
        raise ValueError("A project name cannot be empty.")
    state["project_name"] = new
    state["history"].append({"utc": utc_now(), "action": "renamed_project",
                             "detail": {"from": old, "to": new}})
    _write(d, state)
    return state


def note(session_id: str, action: str, detail: dict) -> None:
    d = _dir(session_id)
    state = get(session_id)
    state["history"].append({"utc": utc_now(), "action": action, "detail": detail})
    _write(d, state)


def list_sessions() -> list[dict]:
    out = []
    for d in sorted(SESSIONS_DIR.iterdir(), reverse=True):
        p = d / "session.json"
        if not p.exists():
            continue
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        out.append({
            "session_id": s["session_id"], "created_utc": s["created_utc"],
            "project_name": s.get("project_name"),
            "file": s["file"].get("original_name"),
            "n_rows": s["file"].get("n_rows"),
            "mode": s.get("mode"),
            "outcomes": (s.get("clean") or {}).get("available_outcomes", []),
            # `rows_out` is a ROW count and was published under `n_ligands`.
            # Both, named, and the old key kept so nothing reading it breaks.
            "n_rows": (s.get("clean") or {}).get("rows_out"),
            "n_molecules": len({str(l) for l in
                                ((s.get("clean") or {}).get("ligands") or [])}) or None,
            "n_ligands": (s.get("clean") or {}).get("rows_out"),
            # The identity of the *file*, which is what a chemist means by "the
            # data". `project_name` is free text and editable, and `session_id`
            # fragments one file across re-uploads - measured: four sessions
            # sharing one sha256_16, two of them under different project names.
            "file_sha256_16": (s.get("file") or {}).get("sha256_16"),
            "table_hash": s.get("table_hash"),
            "clean_table_hash": (s.get("clean") or {}).get("table_hash"),
            "feature_sets_seen": sorted({
                fs for h in (s.get("history") or [])
                for fs in ((h.get("detail") or {}).get("feature_sets") or [])}),
        })
    return out


def recent_files(limit: int = 12) -> list[dict]:
    """The files worked on before, newest first, one entry per file.

    Grouped on the file's own sha256 rather than on the session id or the
    project name, for the reason `list_sessions` already records: one file
    fragments across re-uploads (measured: four sessions sharing one
    `sha256_16`, two of them under different project names), so a list keyed on
    the session would offer the same spreadsheet four times. The newest session
    of a file is the one offered to reopen; the others are counted.

    `stored` says whether the uploaded copy is still on disk. Without it the
    interface would offer "load it again" for a file it cannot read, and the
    refusal would arrive after the click.
    """
    # By the creation time, not by the directory order `list_sessions` uses: the
    # session id carries a random suffix, so two sessions made in the same
    # second sort by that suffix and the most recent file is not first.
    seen: dict[str, dict] = {}
    for s in sorted(list_sessions(), key=lambda s: s.get("created_utc") or "",
                    reverse=True):
        sid = s["session_id"]
        try:
            full = get(sid)
        except Exception:                         # noqa: BLE001 - a half-written session
            continue
        key = s.get("file_sha256_16") or sid
        stored = Path((full.get("file") or {}).get("stored_at") or "")
        entry = seen.get(key)
        if entry is None:
            if len(seen) >= max(0, int(limit)):
                continue
            seen[key] = {
                "file_sha256_16": s.get("file_sha256_16"),
                "file": s.get("file"),
                "project_name": s.get("project_name"),
                "session_id": sid,
                "created_utc": s.get("created_utc"),
                "n_rows": (full.get("file") or {}).get("n_rows"),
                "n_columns": (full.get("file") or {}).get("n_columns"),
                "sheet_used": (full.get("file") or {}).get("sheet_used"),
                "confirmed": bool(full.get("clean")),
                "outcomes": s.get("outcomes") or [],
                "stored": stored.is_file(),
                "n_sessions": 1,
            }
        else:
            entry["n_sessions"] += 1
    return list(seen.values())


def duplicate(session_id: str, project_name: str | None = None) -> dict:
    """A fresh session on the same file, read the same way.

    Not a copy of the session: the mapping is deliberately left to be made
    again, because the point of starting over is usually that something about
    it should change. Reopening the old session keeps the mapping instead.
    """
    state = get(session_id)
    stored = Path(state["file"]["stored_at"])
    if not stored.is_file():
        raise FileNotFoundError(
            f"The uploaded copy of '{state['file']['original_name']}' is no "
            f"longer on disk. Upload the file again.")
    return create(stored, state["file"]["original_name"],
                  state["file"].get("sheet_used"),
                  state["file"].get("header_row"),
                  project_name or state.get("project_name"))
