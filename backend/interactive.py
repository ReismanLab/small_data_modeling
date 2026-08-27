"""Interactive versions of the two plots where "which point is that?" matters.

The static PNGs in `plots.py` answer "is the model any good". They cannot answer
"which ligand is the outlier", which is the question a chemist actually asks of a
parity plot - and the answer changes what gets made next. Bokeh gives a hover
tooltip carrying the ligand's name, its SMILES and its structure.

Three plots:

    parity           measured vs predicted, one glyph per row, hover -> the ligand
    projection       the descriptor space of the selected model in 2D, with the
                     ligands already measured drawn as opaque squares and the
                     library candidates as lighter circles
    prefilter_curve  how many descriptors survive at each correlation threshold,
                     which is the only way to choose that threshold honestly

Both are emitted as self-contained HTML fragments (`bokeh.embed.components`), so
the frontend drops them into a div without a build step.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from bokeh.embed import components
from bokeh.models import ColumnDataSource, HoverTool, Span
from bokeh.plotting import figure
from bokeh.resources import CDN

from . import depict

# One glyph style per prediction set, matching the static plots' colours.
SETS = {
    "train":   {"label": "train fit",       "colour": "#b8c4d4", "marker": "circle"},
    "cv":      {"label": "cross-validated", "colour": "#4a6fa5", "marker": "circle"},
    "holdout": {"label": "hold-out",        "colour": "#c0392b", "marker": "triangle"},
}

TOOLS = "pan,box_zoom,wheel_zoom,reset,save,tap"


def resources() -> dict:
    """The Bokeh JS/CSS the fragment needs, so the page can load it once."""
    return {"js": CDN.js_files, "css": CDN.css_files, "version": CDN.version}


def _model(results: dict, candidate_id: str | None) -> dict:
    models = results["models"]
    if isinstance(models, dict):
        models = list(models.values())
    if candidate_id:
        for m in models:
            if m["candidate_id"] == candidate_id:
                return m
        raise KeyError(f"no candidate '{candidate_id}' in this run")
    return sorted(models, key=lambda m: m.get("rank", 1e9))[0]


def _ligands_for(run_dir: Path, model: dict) -> tuple[list[str], list[str]]:
    """(train ligands, hold-out ligands) in prediction order.

    Recovered by indexing the modelling table with the split this workflow saved,
    because predictions are stored as bare arrays. If anything does not line up
    the labels are left blank rather than guessed - a tooltip naming the wrong
    ligand is worse than one naming none.
    """
    table = pd.read_csv(run_dir / "artifacts" / "modelling_table.csv")
    col = "ligand_smiles" if "ligand_smiles" in table.columns else table.columns[0]
    wf = model.get("workflow_id", "wf1")
    out = []
    for which, n in (("train", len(model["predictions"]["train"]["y"])),
                     ("test", len((model["predictions"].get("test") or {}).get("y", [])))):
        path = run_dir / "artifacts" / f"{wf}_{which}_idx.npy"
        if n and path.exists():
            idx = np.load(path)
            out.append(list(table[col].iloc[idx]) if len(idx) == n else [""] * n)
        else:
            out.append([""] * n)
    return out[0], out[1]


def _source(y, pred, ligands, kind: str, outcome: str) -> ColumnDataSource:
    y = np.asarray(y, float)
    pred = np.asarray(pred, float)
    return ColumnDataSource(dict(
        measured=y, predicted=pred, residual=pred - y,
        ligand=[(s or "-") for s in ligands],
        structure=[depict.png_data_uri(s) or "" for s in ligands],
        setname=[SETS[kind]["label"]] * len(y),
        outcome=[outcome] * len(y),
    ))


def parity(run_dir: Path, candidate_id: str | None = None) -> dict:
    """Interactive predicted-vs-measured. Returns {script, div, ...}."""
    run_dir = Path(run_dir)
    results = json.loads((run_dir / "results.json").read_text())
    m = _model(results, candidate_id)
    p = m["predictions"]
    outcome = results.get("outcome", "outcome")
    train_lig, test_lig = _ligands_for(run_dir, m)

    fig = figure(width=560, height=520, tools=TOOLS,
                 title=f"{m['model_label']} - {m['n_features']} descriptors",
                 x_axis_label=f"measured {outcome}",
                 y_axis_label=f"predicted {outcome}")

    blocks = [("train", p["train"]["y"], p["train"]["fitted"], train_lig),
              ("cv", p["train"]["y"], p["train"]["cv"], train_lig)]
    if p.get("test"):
        blocks.append(("holdout", p["test"]["y"], p["test"]["predicted"], test_lig))

    for kind, y, pred, ligs in blocks:
        style = SETS[kind]
        src = _source(y, pred, ligs, kind, outcome)
        # Q2_ext for the hold-out, the same statistic as the model card and the
        # verdict; see plots.py for why the other one is not used.
        stat = ""
        if kind == "holdout":
            t = m.get("test") or {}
            q2 = t.get("q2_external")
            stat = f" (Q2ext {q2})" if q2 is not None else f" (R2 {t.get('r2')})"
        elif kind == "cv":
            stat = f" (R2 {m.get('cv_r2')})"
        elif kind == "train":
            stat = f" (R2 {(m.get('train') or {}).get('r2')})"
        fig.scatter("measured", "predicted", source=src,
                    marker=style["marker"], size=11 if kind != "train" else 9,
                    color=style["colour"], alpha=0.85 if kind != "train" else 0.5,
                    legend_label=style["label"] + stat)

    allv = np.concatenate([np.asarray(b[1], float) for b in blocks] +
                          [np.asarray(b[2], float) for b in blocks])
    lo, hi = float(np.nanmin(allv)), float(np.nanmax(allv))
    pad = 0.05 * (hi - lo or 1.0)
    fig.line([lo - pad, hi + pad], [lo - pad, hi + pad],
             line_dash="dashed", color="#555", line_width=1)

    fig.add_tools(HoverTool(tooltips="""
      <div style="max-width:280px;font-family:sans-serif;font-size:11px">
        <img src="@structure" style="display:block;margin-bottom:4px"/>
        <div><b>@setname</b></div>
        <div>measured @outcome: <b>@measured{0.000}</b></div>
        <div>predicted: <b>@predicted{0.000}</b> (residual @residual{+0.000})</div>
        <div style="word-break:break-all;color:#667">@ligand</div>
      </div>"""))
    fig.legend.location = "top_left"
    fig.legend.label_text_font_size = "9pt"
    fig.legend.click_policy = "hide"

    script, div = components(fig)
    return {"script": script, "div": div, "candidate_id": m["candidate_id"],
            "n_points": int(len(allv) // 2), "resources": resources()}


def projection(measured: pd.DataFrame, candidates: pd.DataFrame,
               features: list[str], ligand_column: str = "ligand_smiles",
               outcome: np.ndarray | None = None,
               outcome_label: str = "outcome") -> dict:
    """The selected model's descriptor space in 2D.

    Measured ligands are opaque squares, library candidates lighter circles, so
    the eye reads "what we know" against "what we could ask for next" without a
    legend. Where a candidate sits far outside the measured cloud, the model is
    extrapolating - which is exactly what this plot is for.

    The projection is fitted on the **measured** ligands only and the candidates
    are pushed through it. Fitting on the union would rotate the axes to suit
    ligands nobody has measured, and the distances that matter are distances from
    what is known.
    """
    feats = [f for f in features if f in measured.columns and f in candidates.columns]
    if len(feats) < 2:
        raise ValueError(
            f"a 2D projection needs at least 2 descriptors present in both the "
            f"measured set and the library; found {len(feats)} of "
            f"{len(features)} ({', '.join(features[:4])}). "
            f"Fix: choose a model with 2 or more descriptors, or a library that "
            f"carries them.")

    M = measured[feats].to_numpy(float)
    C = candidates[feats].to_numpy(float)
    keep = ~np.isnan(C).any(axis=1)
    C, cand_lig = C[keep], list(candidates[ligand_column][keep])

    mu, sd = M.mean(axis=0), M.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Ms, Cs = (M - mu) / sd, (C - mu) / sd
    # PCA by SVD of the measured block; no sklearn needed and the maths is visible.
    U, S, Vt = np.linalg.svd(Ms - Ms.mean(axis=0), full_matrices=False)
    axes = Vt[:2].T
    var = (S ** 2) / max(1.0, (S ** 2).sum()) * 100.0
    Mp, Cp = Ms @ axes, Cs @ axes

    fig = figure(width=620, height=540, tools=TOOLS,
                 title=f"Ligand space of the selected model ({len(feats)} descriptors)",
                 x_axis_label=f"PC1 ({var[0]:.0f}% of the measured spread)",
                 y_axis_label=f"PC2 ({var[1]:.0f}%)" if len(var) > 1 else "PC2")

    cand_src = ColumnDataSource(dict(
        x=Cp[:, 0], y=Cp[:, 1], ligand=cand_lig,
        structure=[""] * len(cand_lig),          # filled lazily; 1000+ is too many
        status=["could be measured"] * len(cand_lig)))
    fig.scatter("x", "y", source=cand_src, marker="circle", size=7,
                color="#7f9bc4", alpha=0.7, legend_label=f"library ({len(cand_lig)})")

    meas_lig = list(measured[ligand_column])
    meas_src = ColumnDataSource(dict(
        x=Mp[:, 0], y=Mp[:, 1], ligand=meas_lig,
        structure=[depict.png_data_uri(s) or "" for s in meas_lig],
        status=["measured"] * len(meas_lig),
        value=(np.asarray(outcome, float) if outcome is not None
               else np.full(len(meas_lig), np.nan))))
    fig.scatter("x", "y", source=meas_src, marker="square", size=11,
                color="#c0392b", alpha=1.0, line_color="#7d2418",
                legend_label=f"measured ({len(meas_lig)})")

    for dim, loc in (("width", 0), ("height", 0)):
        fig.add_layout(Span(location=loc, dimension=dim, line_color="#dfe3e8"))

    fig.add_tools(HoverTool(tooltips=f"""
      <div style="max-width:280px;font-family:sans-serif;font-size:11px">
        <img src="@structure" style="display:block;margin-bottom:4px"/>
        <div><b>@status</b></div>
        <div style="word-break:break-all;color:#667">@ligand</div>
      </div>"""))
    fig.legend.location = "top_left"
    fig.legend.click_policy = "hide"

    script, div = components(fig)
    return {"script": script, "div": div, "descriptors": feats,
            "n_measured": len(meas_lig), "n_candidates": len(cand_lig),
            "variance_explained": [round(float(v), 1) for v in var[:2]],
            "fitted_on": "measured ligands only",
            "resources": resources()}


def prefilter_curve(curve: dict, chosen: float | None = None) -> dict:
    """Descriptors kept against how much independence each one is required to have.

    The x axis is 1 - threshold, as asked: at the left a descriptor may be almost
    a copy of one already kept, at the right it must be nearly its own variable.
    The curve is the only honest way to pick that number - on BUNNY it falls from
    512 to 125 to 38 over a span of 0.2, so a threshold chosen by convention is
    choosing a descriptor count without knowing it.
    """
    pts = curve["points"]
    src = ColumnDataSource(dict(
        independence=[p["independence"] for p in pts],
        threshold=[p["threshold"] for p in pts],
        n_kept=[p["n_kept"] for p in pts],
        n_dropped=[p["n_dropped"] for p in pts],
    ))
    fig = figure(height=300, sizing_mode="stretch_width", tools=TOOLS,
                 x_axis_label="independence required  (1 - |r| threshold)",
                 y_axis_label="descriptors kept",
                 title=f"{curve['n_in']} descriptors over {curve['n_rows']} ligands")
    fig.line("independence", "n_kept", source=src, line_width=2, color="#4a6fa5")
    fig.scatter("independence", "n_kept", source=src, size=8, color="#4a6fa5",
                fill_alpha=0.9)
    fig.add_tools(HoverTool(tooltips="""
        <div style="font:12px system-ui">
          <div><b>@n_kept</b> descriptors kept</div>
          <div>|r| threshold @threshold{0.000}</div>
          <div>@n_dropped dropped as duplicates</div>
        </div>"""))
    if chosen is not None:
        fig.add_layout(Span(location=1.0 - float(chosen), dimension="height",
                            line_color="#c0392b", line_dash="dashed",
                            line_width=2))
    fig.toolbar.logo = None
    script, div = components(fig)
    return {"script": script, "div": div, "curve": curve,
            "resources": resources()}
