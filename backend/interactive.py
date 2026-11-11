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
from bokeh.models import (ColorBar, ColumnDataSource, CustomJS, HoverTool, Span,
                          LinearColorMapper)
from bokeh.transform import linear_cmap
from bokeh.plotting import figure
from bokeh.transform import dodge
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
    table = pd.read_csv(run_dir / "artifacts" / "modelling_table.csv", encoding="utf-8")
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
    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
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

    points = []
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
        points.append(fig.scatter(
            "measured", "predicted", source=src,
            marker=style["marker"], size=11 if kind != "train" else 9,
            color=style["colour"], alpha=0.85 if kind != "train" else 0.5,
            legend_label=style["label"] + stat))

    allv = np.concatenate([np.asarray(b[1], float) for b in blocks] +
                          [np.asarray(b[2], float) for b in blocks])
    lo, hi = float(np.nanmin(allv)), float(np.nanmax(allv))
    pad = 0.05 * (hi - lo or 1.0)
    # Drawn from plain lists, so its source carries only x and y. Excluded from
    # the hover below rather than given a source: there is nothing to say about a
    # point on the 1:1 line, and a hover that attaches to it shows "???".
    fig.line([lo - pad, hi + pad], [lo - pad, hi + pad],
             line_dash="dashed", color="#555", line_width=1)

    fig.add_tools(HoverTool(renderers=points, tooltips="""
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


# Structures are PNG data URIs embedded in the page, so a thousand of them is a
# multi-megabyte document that the browser then has to hold. The map is capped
# instead - and the cap is reported, because a silently truncated screening map
# reads as "these are all the candidates" when it is not.
DEFAULT_MAX_CANDIDATES = 500


def split_composition(run_dir: Path, workflow_id: str | None = None) -> dict:
    """Which molecules landed in train and which in test, hoverable.

    The static version showed the two distributions and nothing else, so "is my
    hold-out reasonable" could be answered but "*which* molecules did it take" could
    not - and on 17 molecules that is the question. Each point carries its ligand
    and its structure.

    Replicates are drawn as they are, one point per row, with the row count on the
    hover: a molecule measured twice really is two rows in the split, and hiding
    that would misrepresent what the model was fitted on.
    """
    run_dir = Path(run_dir)
    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    table = pd.read_csv(run_dir / "artifacts" / "modelling_table.csv", encoding="utf-8")
    outcome = results.get("outcome", "outcome")
    y = table[outcome].to_numpy(float)
    ligands = table["ligand_smiles"].astype(str).tolist()

    wf = next((w for w in results["workflows"]
               if workflow_id in (None, w["workflow_id"])), results["workflows"][0])
    tr = np.array(wf["split"]["train_index"], int)
    te = np.array(wf["split"]["test_index"], int)

    counts: dict[str, int] = {}
    for lg in ligands:
        counts[lg] = counts.get(lg, 0) + 1

    rng = np.random.default_rng(0)
    blocks, renderers = [], []
    fig = figure(width=620, height=520, tools=TOOLS,
                 x_range=["train"] + (["test"] if len(te) else []),
                 title=f"{wf['label']}",
                 x_axis_label="", y_axis_label=outcome)

    for name, idx, colour in (("train", tr, "#4a6fa5"),
                              ("test", te, "#c0392b")):
        if not len(idx):
            continue
        # jitter only across the category, never the value
        src = ColumnDataSource(dict(
            side=[name] * len(idx),
            jitter=rng.normal(0, 0.06, len(idx)),
            value=y[idx],
            ligand=[ligands[i] for i in idx],
            n_rows=[counts[ligands[i]] for i in idx],
            structure=[depict.png_data_uri(ligands[i]) or "" for i in idx],
            outcome=[outcome] * len(idx),
        ))
        renderers.append(fig.scatter(
            x=dodge("side", 0.0, range=fig.x_range), y="value", source=src,
            marker="circle", size=11, color=colour, alpha=0.8,
            legend_label=f"{name} ({len(idx)} rows, "
                         f"{len({ligands[i] for i in idx})} molecules)"))
        blocks.append((name, y[idx]))

    # The median of each side, as a line, so the two are comparable at a glance -
    # the question the static box plot answered and this must keep answering.
    for i, (name, vals) in enumerate(blocks):
        med = float(np.median(vals))
        fig.line(x=[i - 0.35, i + 0.35], y=[med, med],
                 line_color="#e67e22", line_width=3)

    fig.add_tools(HoverTool(renderers=renderers, tooltips="""
      <div style="max-width:280px;font-family:sans-serif;font-size:11px">
        <img src="@structure" style="display:block;margin-bottom:4px"/>
        <div><b>@side</b></div>
        <div>@outcome: <b>@value{0.000}</b></div>
        <div>@n_rows measurement(s) of this molecule</div>
        <div style="word-break:break-all;color:#667">@ligand</div>
      </div>"""))
    fig.legend.location = "top_right"
    fig.legend.label_text_font_size = "9pt"
    fig.legend.click_policy = "hide"
    fig.toolbar.logo = None
    script, div = components(fig)
    return {"script": script, "div": div, "resources": resources(),
            "workflow": wf["label"],
            "n_train": int(len(tr)), "n_test": int(len(te)),
            "n_train_molecules": len({ligands[i] for i in tr}),
            "n_test_molecules": len({ligands[i] for i in te}),
            "medians": {name: round(float(np.median(v)), 4)
                        for name, v in blocks},
            "outcome": outcome}


def correlation_map(X: pd.DataFrame, title: str = "Descriptor correlation") -> dict:
    """Signed Pearson r between descriptors, as a hoverable heat map with the
    numbers in the cells.

    Numbers as well as colour, because the colour answers "quite correlated" and
    only the figure answers "is this pair over the R2 limit the search enforces",
    which is the decision a reader makes from it.
    """
    cols = list(X.columns)
    A = X.to_numpy(float)
    keep = ~np.isnan(A).any(axis=0)
    cols = [c for c, k in zip(cols, keep) if k]
    A = A[:, keep]
    if len(cols) < 2:
        raise ValueError(
            f"A correlation map needs at least two descriptors with values for "
            f"every molecule; {len(cols)} of {X.shape[1]} qualify.")
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.nan_to_num(np.atleast_2d(np.corrcoef(A, rowvar=False)))

    short = [c.split("::")[-1] for c in cols]
    xs, ys, rs, r2s, labels = [], [], [], [], []
    for i, a in enumerate(short):
        for j, b in enumerate(short):
            xs.append(b)
            ys.append(a)
            rs.append(round(float(C[i, j]), 4))
            r2s.append(round(float(C[i, j]) ** 2, 4))
            labels.append(f"{C[i, j]:.2f}")
    src = ColumnDataSource(dict(x=xs, y=ys, r=rs, r2=r2s, label=labels))

    mapper = LinearColorMapper(palette="RdBu11", low=-1.0, high=1.0)
    fig = figure(width=max(420, 60 * len(cols) + 220),
                 height=max(380, 60 * len(cols) + 180),
                 tools=TOOLS, title=title,
                 x_range=list(reversed(short)), y_range=short,
                 x_axis_location="above")
    rects = fig.rect(x="x", y="y", width=1, height=1, source=src,
                     fill_color={"field": "r", "transform": mapper},
                     line_color="white")
    # White on the dark ends of the diverging palette, dark in the middle.
    fig.text(x="x", y="y", text="label", source=src,
             text_align="center", text_baseline="middle", text_font_size="9pt",
             text_color=linear_cmap("r", ["#222222", "#ffffff"], 0.55, 1.0,
                                    low_color="#222222", high_color="#ffffff"))
    fig.add_layout(ColorBar(color_mapper=mapper, title="Pearson r",
                            label_standoff=8), "right")
    fig.add_tools(HoverTool(renderers=[rects], tooltips="""
      <div style="font:12px system-ui">
        <div><b>@y</b></div><div><b>@x</b></div>
        <div>r = @r{0.000}, R&sup2; = @r2{0.000}</div>
      </div>"""))
    fig.xaxis.major_label_orientation = 0.9
    fig.grid.visible = False
    fig.toolbar.logo = None
    script, div = components(fig)
    pairs = [{"a": short[i], "b": short[j], "r": round(float(C[i, j]), 4),
              "r2": round(float(C[i, j]) ** 2, 4)}
             for i in range(len(cols)) for j in range(i + 1, len(cols))]
    pairs.sort(key=lambda p: -p["r2"])
    return {"script": script, "div": div, "resources": resources(),
            "descriptors": cols, "n_descriptors": len(cols),
            "worst_pair": pairs[0] if pairs else None,
            "pairs": pairs[:40], "n_rows": int(A.shape[0])}


def projection(measured: pd.DataFrame, candidates: pd.DataFrame,
               features: list[str], ligand_column: str = "ligand_smiles",
               outcome: np.ndarray | None = None,
               outcome_label: str = "outcome",
               predictions: dict[str, float] | None = None,
               max_candidates: int = DEFAULT_MAX_CANDIDATES,
               objective: str = "higher") -> dict:
    """The selected model's descriptor space in 2D, coloured by the prediction.

    Measured ligands are squares with a dark outline, library candidates lighter
    circles, so the eye reads "what we know" against "what we could ask for next".
    Where a candidate sits far outside the measured cloud, the model is
    extrapolating - which is exactly what this plot is for.

    When `predictions` is given the colour becomes the predicted outcome on a
    single scale shared with the measured values, so a bright candidate in an
    empty region is the thing to make next and can be seen without reading a
    table. Measured points keep their *measured* value on that same scale, which
    is the only way the two are comparable; they are drawn last so they sit on
    top of the candidates rather than under them.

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

    # The measured block needs the same filter. Only the candidates were being
    # checked, which was safe while `feats` always came from one model over its own
    # databases - but a projection over the union of several models' descriptors
    # can ask for a column one molecule has no row in, and `np.linalg.svd` on a
    # matrix with a NaN raises "SVD did not converge", which says nothing useful.
    meas_ok = ~np.isnan(M).any(axis=1)
    n_meas_dropped = int((~meas_ok).sum())
    if meas_ok.sum() < 3:
        raise ValueError(
            f"Only {int(meas_ok.sum())} of the {len(M)} measured molecules have "
            f"all {len(feats)} of these descriptors, and a projection needs at "
            f"least 3. The models were probably fitted on different descriptor "
            f"databases, so no molecule carries every column they use between "
            f"them.")
    M = M[meas_ok]
    measured = measured[meas_ok]
    if outcome is not None:
        outcome = np.asarray(outcome, float)[meas_ok]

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

    cand_val = np.array([float(predictions.get(lg, np.nan)) for lg in cand_lig]
                        if predictions else [np.nan] * len(cand_lig))

    # The cap: keep the candidates the user would act on, and say how many were
    # left out. Which ones those are depends on the outcome, and this used to
    # assume "most positive" for everything: ee and ΔΔG‡ are **signed**, so the
    # most selective candidates are the largest in magnitude, and ranking by the
    # signed value threw away the strongly (S,S)-selective predictions first -
    # exactly the ones a chemist would want to see. `ingest.OUTCOME_OBJECTIVE` is
    # the same table COBRA's "best few" uses.
    merit = (np.abs(cand_val) if objective == "magnitude" else cand_val)
    n_omitted = 0
    if len(cand_lig) > int(max_candidates):
        if predictions:
            order = np.argsort(np.where(np.isnan(merit), -np.inf, merit))[::-1]
        else:
            order = np.arange(len(cand_lig))
        keep_idx = np.sort(order[:int(max_candidates)])
        n_omitted = len(cand_lig) - len(keep_idx)
        Cp, cand_val = Cp[keep_idx], cand_val[keep_idx]
        cand_lig = [cand_lig[i] for i in keep_idx]

    meas_lig = list(measured[ligand_column])
    meas_val = (np.asarray(outcome, float) if outcome is not None
                else np.full(len(meas_lig), np.nan))

    # One colour scale over both sets, or the two are not comparable and the
    # picture is misleading rather than merely plain.
    both = np.concatenate([cand_val, meas_val])
    finite = both[np.isfinite(both)]
    mapper = None
    if predictions and finite.size:
        mapper = LinearColorMapper(palette="Viridis256",
                                   low=float(finite.min()),
                                   high=float(finite.max()),
                                   nan_color="#d8dee6")

    cand_src = ColumnDataSource(dict(
        x=Cp[:, 0], y=Cp[:, 1], ligand=cand_lig,
        structure=[depict.png_data_uri(s) or "" for s in cand_lig],
        value=cand_val, kind=["predicted"] * len(cand_lig),
        status=["could be measured"] * len(cand_lig)))
    fig.scatter("x", "y", source=cand_src, marker="circle", size=9,
                fill_color=({"field": "value", "transform": mapper} if mapper
                            else "#7f9bc4"),
                line_color="#8f9cb0", line_width=0.5, alpha=0.85,
                legend_label=f"library ({len(cand_lig)})")

    meas_src = ColumnDataSource(dict(
        x=Mp[:, 0], y=Mp[:, 1], ligand=meas_lig,
        structure=[depict.png_data_uri(s) or "" for s in meas_lig],
        value=meas_val, kind=["measured"] * len(meas_lig),
        status=["measured"] * len(meas_lig)))
    # Drawn after the candidates and outlined heavily: the ligands you already
    # have are the reference the rest of the map is read against, so they must not
    # disappear underneath a thousand circles.
    fig.scatter("x", "y", source=meas_src, marker="square", size=13,
                fill_color=({"field": "value", "transform": mapper} if mapper
                            else "#c0392b"),
                line_color="#1d2733", line_width=2.0, alpha=1.0,
                legend_label=f"measured ({len(meas_lig)})")

    if mapper is not None:
        fig.add_layout(ColorBar(color_mapper=mapper, title=outcome_label,
                                width=12, padding=8), "right")

    for dim, loc in (("width", 0), ("height", 0)):
        fig.add_layout(Span(location=loc, dimension=dim, line_color="#dfe3e8"))

    fig.add_tools(HoverTool(tooltips=f"""
      <div style="max-width:280px;font-family:sans-serif;font-size:11px">
        <img src="@structure" style="display:block;margin-bottom:4px"/>
        <div><b>@status</b></div>
        <div>@kind {outcome_label}: <b>@value{{0.000}}</b></div>
        <div style="word-break:break-all;color:#667">@ligand</div>
      </div>"""))
    fig.legend.location = "top_left"
    fig.legend.click_policy = "hide"

    script, div = components(fig)
    return {"script": script, "div": div, "descriptors": feats,
            "n_measured": len(meas_lig), "n_candidates": len(cand_lig),
            # Never silent: a molecule left out of the projection for a missing
            # descriptor is not on the map at all.
            "n_measured_omitted": n_meas_dropped,
            "measured_omitted_note": (
                f"{n_meas_dropped} measured molecule(s) are not on this map: they "
                f"lack at least one of the {len(feats)} descriptors it projects "
                f"over. That happens when the models use different descriptor "
                f"databases." if n_meas_dropped else None),
            "n_candidates_omitted": int(n_omitted),
            "max_candidates": int(max_candidates),
            "coloured_by": outcome_label if mapper is not None else None,
            "colour_range": ([round(float(finite.min()), 3),
                              round(float(finite.max()), 3)]
                             if mapper is not None else None),
            "objective": objective,
            "ranked_by": ("|prediction|" if objective == "magnitude"
                          else "prediction"),
            "omitted_note": (
                f"Showing "
                + ((f"the {len(cand_lig)} most selective of "
                    if objective == "magnitude"
                    else f"the {len(cand_lig)} highest-predicted of ")
                   if predictions else f"the first {len(cand_lig)} of ")
                + f"{len(cand_lig) + n_omitted} library candidates. The other "
                f"{n_omitted} are in the table and the Excel download; each point "
                f"carries its structure as an embedded image, so drawing them all "
                f"would make a document too large for the browser to hold."
                + (" Ranked by |prediction|, because ee and \u0394\u0394G\u2021 are "
                   "signed and the most selective candidates are the largest in "
                   "either direction." if objective == "magnitude" else "")
                if n_omitted else ""),
            "variance_explained": [round(float(v), 1) for v in var[:2]],
            "fitted_on": "measured ligands only",
            "resources": resources()}


def prefilter_curve(curve: dict, chosen: float | None = None) -> dict:
    """Descriptors kept against the |r| threshold, on the same axis as the control.

    The x axis used to be `1 - threshold` ("independence required") while the
    slider beside it read the threshold itself, so raising the slider moved the
    marker *left* and the plot looked as though it disagreed with the number. It
    now plots |r| directly - one number, in one direction, in three places (the
    slider, the box and the axis) - and keeps the independence figure in the
    hover, where it explains the threshold rather than replacing it.

    The curve is the only honest way to pick the number: on BUNNY the count falls
    512 -> 125 -> 38 over a span of 0.2, so a threshold chosen by convention is
    choosing a descriptor count without knowing it.

    Clicking the plot is the same act as moving the slider: a tap dispatches
    `prefilter-threshold` on `window` with the x coordinate, which the interface
    listens for. Bokeh is embedded as a script fragment, so there is no Python
    callback to hook - the event is the only channel back.
    """
    pts = curve["points"]
    src = ColumnDataSource(dict(
        threshold=[p["threshold"] for p in pts],
        independence=[p["independence"] for p in pts],
        n_kept=[p["n_kept"] for p in pts],
        n_dropped=[p["n_dropped"] for p in pts],
    ))
    fig = figure(height=300, sizing_mode="stretch_width", tools=TOOLS,
                 x_axis_label="drop above |r|  (click to choose)",
                 y_axis_label="descriptors kept",
                 title=(f"{curve['n_in']} descriptors over "
                        f"{curve.get('n_rows_used', curve['n_rows'])} molecules"
                        + (f" ({curve['n_rows']} rows)"
                           if curve.get("n_rows_used", curve["n_rows"])
                           < curve["n_rows"] else "")))
    line = fig.line("threshold", "n_kept", source=src, line_width=2,
                    color="#4a6fa5")
    dots = fig.scatter("threshold", "n_kept", source=src, size=8, color="#4a6fa5",
                       fill_alpha=0.9)
    tooltip = """
        <div style="font:12px system-ui">
          <div><b>@n_kept</b> descriptors kept</div>
          <div>|r| threshold @threshold{0.000}</div>
          <div>each one at least @independence{0.000} its own variable</div>
          <div>@n_dropped dropped as duplicates</div>
        </div>"""
    marked = []
    if chosen is not None:
        # `curve()` is asked for the chosen threshold exactly, so this marker sits
        # *on* the curve. It used to fall between two grid points 0.025 apart
        # while the count in the box beside it was computed at the exact
        # threshold, which is the second half of the same disagreement.
        at = min(pts, key=lambda p: abs(p["threshold"] - float(chosen)))
        fig.add_layout(Span(location=float(chosen), dimension="height",
                            line_color="#c0392b", line_dash="dashed",
                            line_width=2))
        # Its own ColumnDataSource carrying the same four columns. Drawn from
        # plain lists it got a private source holding only x and y, and since the
        # hover below attaches to every renderer by default, every @field in the
        # tooltip resolved to "???" on the one glyph a reader is most likely to
        # hover - the marker at the threshold they just chose.
        mark = ColumnDataSource(dict(
            threshold=[float(chosen)], independence=[at["independence"]],
            n_kept=[at["n_kept"]], n_dropped=[at["n_dropped"]]))
        marked = [fig.scatter("threshold", "n_kept", source=mark, size=14,
                              color="#c0392b", fill_alpha=0.25, line_width=2)]
    # Named renderers, not "auto": a hover with no `renderers` attaches to every
    # glyph on the figure, and any glyph whose source lacks the tooltip's fields
    # renders them as "???".
    fig.add_tools(HoverTool(renderers=[line, dots] + marked, tooltips=tooltip))
    fig.js_on_event("tap", CustomJS(code="""
        const x = cb_obj.x;
        if (x === null || x === undefined) return;
        window.dispatchEvent(new CustomEvent("prefilter-threshold",
                                             {detail: x}));
    """))
    fig.toolbar.logo = None
    script, div = components(fig)
    return {"script": script, "div": div, "curve": curve,
            "chosen": None if chosen is None else float(chosen),
            "resources": resources()}


def descriptor_distribution(run_dir: Path, name: str) -> dict:
    """Where every molecule of the run sits along ONE descriptor, with its structure.

    A model card names its descriptors; the question a chemist asks next is
    "which of my ligands is at the high end of this, and does that make sense".
    One row per molecule (replicates carry identical descriptors), the value on
    the x axis, coloured by the outcome, the structure on hover. The static
    coefficient told you the slope; this shows what the slope was fitted on.
    """
    run_dir = Path(run_dir)
    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    X = pd.read_csv(run_dir / "artifacts" / "descriptor_matrix.csv", encoding="utf-8")
    table = pd.read_csv(run_dir / "artifacts" / "modelling_table.csv", encoding="utf-8")
    outcome = results.get("outcome", "outcome")
    if name not in X.columns:
        near = [c for c in X.columns if c.split("::")[-1] == name.split("::")[-1]]
        raise ValueError(
            f"'{name}' is not a column of this run's descriptor matrix"
            + (f"; did you mean {near[0]}?" if near else
               f". It has {X.shape[1] - 1} descriptors."))

    # one row per molecule; the outcome is its mean over replicate rows
    y_by = table.groupby("ligand_smiles")[outcome].mean() if outcome in table.columns else None
    d = X[["ligand_smiles", name]].drop_duplicates("ligand_smiles")
    d = d.assign(outcome=[float(y_by.get(l, np.nan)) if y_by is not None else np.nan
                          for l in d["ligand_smiles"]])
    missing = int(d[name].isna().sum())
    d = d.dropna(subset=[name]).reset_index(drop=True)
    vals = d[name].to_numpy(float)

    rng = np.random.default_rng(0)
    src = ColumnDataSource(dict(
        value=vals,
        jitter=rng.uniform(-0.3, 0.3, len(d)),
        rug=[-0.95] * len(d),
        outcome=d["outcome"].to_numpy(float),
        ligand=d["ligand_smiles"].tolist(),
        structure=[depict.png_data_uri(l) or "" for l in d["ligand_smiles"]],
    ))
    short = name.split("::")[-1]
    fig = figure(width=720, height=260, tools=TOOLS, title=short,
                 x_axis_label=short, y_axis_label="", y_range=(-1, 1))
    fig.yaxis.visible = False
    fig.ygrid.visible = False
    has_y = bool(np.isfinite(d["outcome"].to_numpy(float)).any())
    if has_y:
        lo, hi = np.nanmin(d["outcome"]), np.nanmax(d["outcome"])
        cmap = linear_cmap("outcome", "Viridis256", float(lo), float(hi))
        r = fig.scatter(x="value", y="jitter", source=src, size=12, alpha=0.85,
                        color=cmap, line_color="#333")
        fig.add_layout(ColorBar(color_mapper=cmap["transform"], title=outcome,
                                width=8), "right")
    else:
        r = fig.scatter(x="value", y="jitter", source=src, size=12, alpha=0.85,
                        color="#4a6fa5", line_color="#333")
    # a rug along the axis, so density reads even where points overlap
    fig.scatter(x="value", y="rug", source=src, marker="dash",
                size=10, angle=1.5708, color="#667", alpha=0.6)
    fig.add_tools(HoverTool(renderers=[r], tooltips="""
      <div style="max-width:280px;font-family:sans-serif;font-size:11px">
        <img src="@structure" style="display:block;margin-bottom:4px"/>
        <div>""" + short + """: <b>@value{0.000}</b></div>
        <div>""" + outcome + """: <b>@outcome{0.000}</b></div>
        <div style="word-break:break-all;color:#667">@ligand</div>
      </div>"""))
    fig.toolbar.logo = None
    script, div = components(fig)
    from . import features as _features
    return {"script": script, "div": div, "resources": resources(),
            "descriptor": name, "outcome": outcome,
            "stats": {"n": int(len(d)), "n_missing": missing,
                      "min": float(vals.min()) if len(vals) else None,
                      "max": float(vals.max()) if len(vals) else None,
                      "mean": float(vals.mean()) if len(vals) else None,
                      "sd": float(vals.std(ddof=1)) if len(vals) > 1 else None},
            "extremes": {
                "lowest": d.nsmallest(3, name)["ligand_smiles"].tolist(),
                "highest": d.nlargest(3, name)["ligand_smiles"].tolist()},
            "about": _features.describe_descriptor(name)}


def conformer_spread(detail: dict, prof: dict | None = None) -> dict:
    """One descriptor's conformer strips, molecule by molecule.

    The companion to `descriptor_distribution`, which draws the spread ACROSS
    molecules and cannot show what is inside each point. Here each molecule is a
    row: a line from its lowest to its highest conformer value, one dot per
    conformer sized by Boltzmann weight, and the condensed value the library
    actually ships marked on top of them.

    Read it the way the ICC is computed. If the lines barely overlap, the
    between-molecule spread dominates and the descriptor is a property of the
    ligand. If each line is longer than the staircase the marks climb, the
    condensed value is mostly a statement about which conformers the search
    found. The number is in `prof`; this is what the number is about.
    """
    rows = detail["rows"]
    cond = detail["condensation"]
    stem = detail["stem"]

    xs, ys, ws, es, keys = [], [], [], [], []
    for i, r in enumerate(rows):
        for v, w, de in zip(r["values"], r["weights"],
                            r["relative_energy_kcal"]):
            if v is None:
                continue
            xs.append(v)
            ys.append(i)
            ws.append(0.0 if w is None else w)
            es.append(de)
            keys.append(r["key"])
    # Area with the weight, floored so a 0%-populated conformer is still a
    # visible dot: those are exactly the ones a _min or _max comes from, and
    # hiding them would hide the thing the plot exists to show.
    sizes = [4.0 + 12.0 * float(w) ** 0.5 for w in ws]

    pts = ColumnDataSource(dict(x=xs, y=ys, size=sizes, key=keys,
                                weight=[100.0 * w for w in ws], dE=es))
    segs = ColumnDataSource(dict(
        y=list(range(len(rows))),
        x0=[r["min"] for r in rows], x1=[r["max"] for r in rows],
        key=[r["key"] for r in rows], n=[r["n_conformers"] for r in rows],
        spread=[r["spread"] for r in rows],
        value=[r.get(cond) for r in rows],
        structure=[(depict.png_data_uri(r["smiles"]) or "") if r.get("smiles")
                   else "" for r in rows]))

    height = max(260, 24 * len(rows) + 90)
    fig = figure(width=760, height=height, tools=TOOLS,
                 title=f"{stem}: conformers within each molecule, "
                       f"against the _{cond} across molecules",
                 x_axis_label=stem, y_axis_label="molecule",
                 y_range=(-1, len(rows)))
    fig.yaxis.visible = False
    fig.ygrid.visible = False

    bars = fig.segment(x0="x0", x1="x1", y0="y", y1="y", source=segs,
                       line_width=3, color="#c8d2de")
    dots = fig.scatter(x="x", y="y", source=pts, size="size", color="#4a6fa5",
                       alpha=0.5, line_color=None)
    marks = fig.scatter(x="value", y="y", source=segs, marker="diamond",
                        size=13, color="#c0392b", line_color="#7b241c")

    fig.add_tools(HoverTool(renderers=[marks, bars], tooltips="""
      <div style="max-width:300px;font-family:sans-serif;font-size:11px">
        <img src="@structure" style="display:block;margin-bottom:4px"/>
        <div>_""" + cond + """: <b>@value{0.000}</b></div>
        <div>conformers: <b>@n</b>, spanning <b>@spread{0.000}</b></div>
        <div style="word-break:break-all;color:#667">@key</div>
      </div>"""))
    fig.add_tools(HoverTool(renderers=[dots], tooltips="""
      <div style="font-family:sans-serif;font-size:11px">
        <div>one conformer: <b>@x{0.000}</b></div>
        <div>Boltzmann weight: <b>@weight{0.0}%</b></div>
        <div>+<b>@dE{0.00}</b> kcal/mol above the lowest</div>
      </div>"""))
    fig.toolbar.logo = None

    out = {"script": None, "div": None, "resources": resources(),
           "legend": {
               "bar": "the full range this molecule's conformers span",
               "dot": "one conformer, area by Boltzmann weight",
               "mark": f"the _{cond} value the database ships"},
           **{k: v for k, v in detail.items() if k != "rows"}}
    script, div = components(fig)
    out["script"], out["div"] = script, div
    if prof:
        out["profile"] = prof
    return out
