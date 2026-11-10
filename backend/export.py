"""Excel export of a prediction run, with the provenance travelling beside it.

A spreadsheet of predicted numbers is the artifact most likely to outlive this
app: it gets emailed, pasted into a slide, and read six months later by someone
who was not there. So the workbook carries its own explanation - which model,
which descriptor databases at which version, which split, what the hold-out
statistics were, and what was deliberately excluded. A prediction whose origin
cannot be reconstructed is not a result.

Sheets:
    predictions    the ranked candidates, with the structure drawn beside each
    how_it_was_made  key/value provenance, readable without this codebase
    model          the fitted equation or the descriptors and their importances
    descriptors    the descriptor values the predictions were computed from
"""
from __future__ import annotations

import io
import json
from datetime import datetime, timezone

import pandas as pd

from . import chem, depict

IMAGE_ROW_LIMIT = 200          # embedding 1000+ PNGs makes an unusable file
IMAGE_PX = (150, 115)


def _rows(meta: dict, result: dict) -> list[tuple[str, str]]:
    """The provenance sheet, as label/value pairs in reading order."""
    perf = meta.get("performance") or {}
    test = perf.get("test") or {}
    wf = meta.get("workflow") or {}
    sel = wf.get("selection") or {}
    split = wf.get("split") or {}
    train = meta.get("training_data") or {}
    q2 = test.get("q2_external")

    def j(v):
        if v is None:
            return ""
        if isinstance(v, (dict, list)):
            return json.dumps(v, default=str)[:2000]
        return str(v)

    rows = [
        ("WHAT THIS FILE IS", ""),
        ("", "Predictions from a saved model in the LigandLab app, applied to "
             "ligands it was not trained on."),
        ("Generated (UTC)", datetime.now(timezone.utc).isoformat(timespec="seconds")),
        ("Predicted quantity", j(meta.get("outcome"))),
        ("Candidates predicted", j(result.get("n_predicted"))),
        ("Candidates requested", j(result.get("n_requested"))),
        ("Skipped: no descriptors", j(result.get("n_skipped_no_descriptors"))),
        ("", ""),
        ("THE MODEL", ""),
        ("Name", j(meta.get("name"))),
        ("Saved (UTC)", j(meta.get("saved_utc"))),
        ("Kind", j(meta.get("model_label"))),
        ("Descriptors used", j(meta.get("n_features"))),
        ("Descriptor names", j(meta.get("features"))),
        ("Hyperparameters", j(meta.get("hyperparameters"))),
        ("", ""),
        ("HOW WELL IT DOES - read these before trusting a number", ""),
        ("Cross-validated R2 (training set)", j(perf.get("cv_r2"))),
        ("Hold-out Q2 (vs TRAINING mean)", j(q2)),
        ("Hold-out R2 (vs test-set mean)", j(test.get("r2"))),
        ("", "Those last two are different statistics and legitimately differ. "
             "Q2 against the training mean is the honest external measure and "
             "the one the app's verdict uses; it can go negative, which means "
             "the model does worse than predicting the training average."),
        ("Hold-out MAE", j(test.get("mae"))),
        ("Hold-out n", j(test.get("n"))),
        ("y-randomisation p", j((meta.get("y_randomisation") or {}).get("p_value"))),
        ("Verdict", j((meta.get("validity") or {}).get("verdict"))),
        ("", ""),
        ("HOW IT WAS BUILT", ""),
        ("Workflow", j(wf.get("label"))),
        ("Split", j(split.get("method") or split.get("label"))),
        ("Split note", j(split.get("note"))),
        ("Preprocessing", j((wf.get("preprocessing") or {}).get("recipe")
                            or (wf.get("preprocessing") or {}).get("steps"))),
        ("Descriptor selection", j(sel.get("method"))),
        ("Descriptor limit applied", j(sel.get("max_descriptors"))),
        ("Why that limit", j(sel.get("max_descriptors_reason"))),
        ("Training ligands", j(train.get("n_train"))),
        ("Ligands with a measurement", j(train.get("n_ligands_total"))),
        ("Experimental table hash", j(train.get("table_hash"))),
        ("", ""),
        ("DESCRIPTOR DATABASES", ""),
    ]
    for fp in (meta.get("feature_provenance") or {}).get("feature_sets", []):
        rows.append((f"  {fp.get('feature_set')}",
                     f"version {fp.get('version')}, "
                     f"sha256:{fp.get('data_file_sha256_16')}"))
    for d in result.get("database_drift") or []:
        rows.append(("  DRIFT WARNING",
                     f"{d.get('feature_set')}: saved {d.get('saved_version')} vs "
                     f"current {d.get('current_version')} - "
                     f"{d.get('message', 'the database changed since saving')}"))
    if not (result.get("database_drift") or []):
        rows.append(("  Drift check", "no database changed since the model was saved"))

    rows += [
        ("", ""),
        ("CHEMISTRY CONVENTIONS", ""),
        ("Ligand identity", "RDKit canonical SMILES; " + j(chem.fingerprint())),
        ("Enantiomers", "A ligand absent from a database is served by its mirror "
                        "image where one exists, which is exact for descriptors "
                        "invariant under reflection. Octant and quadrant "
                        "descriptors are NOT invariant and are withheld in that "
                        "case, so such a ligand is dropped if the model uses one."),
        ("Excluded from screening", "every ligand with a measurement, including "
                                    "the hold-out split - screening your own "
                                    "training set is not screening"),
    ]
    return rows


def predictions_workbook(meta: dict, result: dict,
                         with_structures: bool = True) -> bytes:
    """The whole workbook as bytes, ready to stream to a browser."""
    preds = pd.DataFrame(result.get("predictions") or [])
    if not preds.empty:
        lead = [c for c in ("rank", "ligand_smiles", "ligand", "prediction",
                            "predicted", "uncertainty", "within_training_range",
                            "already_measured") if c in preds.columns]
        preds = preds[lead + [c for c in preds.columns if c not in lead]]

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xl:
        (preds if not preds.empty
         else pd.DataFrame({"note": ["no candidate could be predicted"]})
         ).to_excel(xl, sheet_name="predictions", index=False,
                    startcol=2 if (with_structures and not preds.empty) else 0)

        pd.DataFrame(_rows(meta, result), columns=["item", "value"]).to_excel(
            xl, sheet_name="how_it_was_made", index=False)

        eq = meta.get("equation") or meta.get("importances")
        pd.DataFrame(
            list(eq.items()) if isinstance(eq, dict)
            else [(str(i), str(v)) for i, v in enumerate(eq or [])],
            columns=["term", "value"]).to_excel(xl, sheet_name="model", index=False)

        if not preds.empty:
            num = preds.select_dtypes("number")
            (num if not num.empty else preds).to_excel(
                xl, sheet_name="descriptors", index=False)

        if with_structures and not preds.empty:
            _embed_structures(xl.book["predictions"], preds)

    return buf.getvalue()


def _embed_structures(ws, preds: pd.DataFrame) -> None:
    """Draw each candidate in column A, so the sheet is readable as chemistry."""
    try:
        from openpyxl.drawing.image import Image as XLImage
        from openpyxl.utils import get_column_letter
    except Exception:                                     # pragma: no cover
        return
    col = ("ligand_smiles" if "ligand_smiles" in preds.columns
           else "ligand" if "ligand" in preds.columns else None)
    if col is None:
        return
    ws["A1"] = "structure"
    ws["B1"] = "SMILES"
    ws.column_dimensions[get_column_letter(1)].width = IMAGE_PX[0] / 7.0
    ws.column_dimensions[get_column_letter(2)].width = 42
    n = 0
    for i, smi in enumerate(preds[col].tolist()[:IMAGE_ROW_LIMIT]):
        row = i + 2
        ws.cell(row=row, column=2, value=str(smi))
        png = _png_bytes(smi)
        if png is None:
            continue
        img = XLImage(io.BytesIO(png))
        img.width, img.height = IMAGE_PX
        ws.add_image(img, f"A{row}")
        ws.row_dimensions[row].height = IMAGE_PX[1] * 0.78
        n += 1
    if len(preds) > IMAGE_ROW_LIMIT:
        ws.cell(row=IMAGE_ROW_LIMIT + 3, column=1,
                value=f"structures drawn for the first {IMAGE_ROW_LIMIT} of "
                      f"{len(preds)} rows; the SMILES column is complete")


def _png_bytes(smiles: str) -> bytes | None:
    uri = depict.png_data_uri(smiles, IMAGE_PX[0], IMAGE_PX[1])
    if not uri:
        return None
    import base64
    return base64.b64decode(uri.split(",", 1)[1])


# --------------------------------------------------------------------------- #
# one model's own table, ready for another ML tool
# --------------------------------------------------------------------------- #
CHECKML_NAME_COLUMN = "name"
CHECKML_SMILES_COLUMN = "SMILES"


def model_table(model: dict, outcome: str, table: "pd.DataFrame",
                X_raw: "pd.DataFrame") -> tuple["pd.DataFrame", dict]:
    """The rows this model was built on, as a CSV another ML tool can read.

    Columns in reading order: a name, the SMILES, the outcome, then the
    descriptors the model actually uses. That is the shape ROBERT and its
    CheckML module expect (`--names name --y <outcome>`, the structure column
    ignored), and it is the shape of the handoff `robert_io.prepare` writes.

    Two deliberate choices:

    * **The descriptor values are raw**, as they came out of the database - not
      this run's per-fold preprocessing. A tool asked to check the model does
      its own curation and scaling, and handing it already-standardised columns
      would make it scale them twice and describe a different matrix.
    * **Names are sanitised** through `NameMap`, for the reason `names.py`
      exists: a real descriptor is called `%Vbur_Ni_octant_-,+,-_min`, and a
      comma in a CSV header is an invitation to silent corruption downstream.

    `table` and `X_raw` are the run's two artifacts and are row-aligned, so no
    join is needed or attempted.
    """
    from .names import NameMap

    features = list(model.get("features") or [])
    missing = [c for c in features if c not in X_raw.columns]
    if missing:
        raise KeyError(
            f"{len(missing)} of this model's descriptors are not in the run's "
            f"descriptor matrix - "
            f"{', '.join(c.split('::')[-1] for c in missing[:3])}. The run's "
            f"artifacts may be from an older version of the app.")

    if "ligand_name" in table.columns:
        names = table["ligand_name"].astype(str)
        name_source = "the name column of your table"
    else:
        names = pd.Series([f"row_{i + 1}" for i in range(len(table))])
        name_source = ("no name column was annotated, so the rows are numbered "
                       "row_1, row_2, ...")

    name_map = NameMap.build(features)
    out = pd.DataFrame({
        CHECKML_NAME_COLUMN: names.to_numpy(),
        CHECKML_SMILES_COLUMN: table["ligand_smiles"].astype(str).to_numpy(),
        outcome: table[outcome].to_numpy(),
    })
    for col in features:
        out[name_map.safe(col)] = X_raw[col].to_numpy()

    record = {
        "n_rows": int(len(out)),
        "n_descriptors": len(features),
        "name_column": CHECKML_NAME_COLUMN,
        "structure_column": CHECKML_SMILES_COLUMN,
        "target_column": outcome,
        "name_source": name_source,
        "descriptor_names": {name_map.safe(c): c for c in features},
        "values": "raw descriptor values, before this run's preprocessing",
    }
    return out, record
