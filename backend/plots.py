"""Retrospective views of any stage of a finished run.

Plots are generated on demand from the artifacts a run left behind, then
cached as PNGs inside the run folder - so looking back at an old run costs
nothing and shows exactly what that run saw.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .paths import RUNS_DIR  # noqa: E402

PLOT_KINDS = {
    "outcome_distribution": "Distribution of the measured outcome",
    "descriptor_correlation": "Correlation among the descriptors of the best model",
    "split_composition": "Outcome distribution in train vs test",
    "selection_scores": "Descriptor scores from the selection step",
    "parity": "Predicted vs measured (training, cross-validation, hold-out)",
    "residuals": "Residuals vs measured",
    "permutation_null": "y-randomisation null distribution",
    "leaderboard": "Cross-validated R2 of every candidate model",
    "refinement_trials": "Effect of each attempted descriptor swap",
    "cobra_radar": "COBRA's twelve metrics on one normalised axis set",
}


# COBRA's radar puts twelve metrics on one picture, and they are not on one scale:
# R2-like values live in [0, 1] and higher is better, MAE and MAD are in the units
# of the outcome and lower is better, and the scaled-R2 null is a fraction where
# lower is better. Any radar therefore *has* to normalise, and a normalisation
# that is not stated is a picture that cannot be read. The rule, in full:
#
#   r2      value clipped to [0, 1]                       higher is better
#   error   1 - value/outcome_range, clipped to [0, 1]     lower is better
#   null    1 - value, clipped to [0, 1]                   lower is better
#   rate    value as-is (already a [0, 1] rate)            higher is better
#
# So on the plot, outward is always "better" - which is the only property a radar
# is actually good for. Raw values stay in the table beside it.
COBRA_AXES = [
    ("adjusted_r2", "adjusted R2\n(fit)", "r2"),
    ("q2_loo", "Q2\nleave-one-out", "r2"),
    ("mae_fit", "MAE\n(fit)", "error"),
    ("mae_loo", "MAE\nleave-one-out", "error"),
    ("mae_extrapolated", "MAE on the\nbest few", "error"),
    ("scaled_r2_max", "chance, best\nshuffle", "null"),
    ("scaled_r2_mean", "chance, mean\nshuffle", "null"),
    ("mad_bootstrap_predictions", "prediction\nstability", "error"),
    ("mad_bootstrap_coefficients", "coefficient\nstability", "error"),
    ("campaign_precision", "campaign\nprecision", "rate"),
    ("campaign_recall", "campaign\nrecall", "rate"),
    ("campaign_accuracy", "campaign\naccuracy", "rate"),
]


def cobra_axis_values(pcs: dict, outcome_range: float | None) -> list[dict]:
    """The twelve axes with raw value, normalised value, and direction.

    Shared with the interface so the table and the radar cannot disagree about
    what a metric means or which way is good.
    """
    rows = []
    for key, label, kind in COBRA_AXES:
        raw = (pcs or {}).get(key)
        norm = None
        if raw is not None:
            v = float(raw)
            if kind == "r2":
                norm = min(1.0, max(0.0, v))
            elif kind == "null":
                norm = min(1.0, max(0.0, 1.0 - v))
            elif kind == "rate":
                norm = min(1.0, max(0.0, v))
            elif kind == "error":
                if outcome_range and outcome_range > 1e-12:
                    norm = min(1.0, max(0.0, 1.0 - v / float(outcome_range)))
        rows.append({"key": key, "label": label.replace("\n", " "),
                     "metric_kind": kind, "raw": raw, "normalised": norm,
                     "better": "lower" if kind in ("error", "null") else "higher"})
    return rows

_STYLE = {"figure.dpi": 130, "font.size": 9, "axes.grid": True,
          "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False}


def _fig(w=5.2, h=3.6):
    plt.rcParams.update(_STYLE)
    return plt.subplots(figsize=(w, h))


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


SAFE_ID = re.compile(r"[A-Za-z0-9_.-]+")


def _safe(name: str, value: str | None) -> str | None:
    """Identifiers reach here from query strings, so they never touch a path
    until they have been checked against a plain character class."""
    if value in (None, ""):
        return None
    s = str(value)
    if not SAFE_ID.fullmatch(s) or ".." in s or len(s) > 128 or s == ".":
        raise ValueError(f"'{s[:60]}' is not a valid {name}")
    return s


def _model(results: dict, candidate_id: str | None):
    models = results.get("models") or []
    if not models:
        raise ValueError("This run kept no models")
    if not candidate_id:
        return models[0]
    for m in models:
        if m["candidate_id"] == candidate_id:
            return m
    # Never quietly draw a different model than the one asked for.
    raise KeyError(f"Model {candidate_id} is not among the kept models of "
                   f"{results.get('run_id')}")


def scored_trials(trials: list[dict]) -> tuple[list[dict], int]:
    """The swaps that have a cross-validated score, and how many did not.

    A swap whose cross-validation could not be scored is recorded with
    `cv_r2: None`. Handed to `barh` it raised a TypeError, so the plot route
    returned a 500 for any model with such a trial - one PyOx model's only
    trial was one. They are left off the bars and counted in the title, rather
    than drawn as zero, which would read as a measured R2 of 0.
    """
    scored = [x for x in trials if x.get("cv_r2") is not None]
    return scored, len(trials) - len(scored)


def render(run_id: str, kind: str, candidate_id: str | None = None,
           workflow_id: str | None = None, refresh: bool = False) -> Path:
    run_id = _safe("run id", run_id)
    candidate_id = _safe("model id", candidate_id)
    workflow_id = _safe("workflow id", workflow_id)
    if kind not in PLOT_KINDS:
        raise ValueError(f"Unknown plot '{kind}'")

    run_dir = RUNS_DIR / run_id
    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    tag = "-".join(filter(None, [kind, candidate_id, workflow_id]))
    out = run_dir / "plots" / f"{tag}.png"
    if out.exists() and not refresh:
        return out

    if kind == "outcome_distribution":
        table = pd.read_csv(run_dir / "artifacts" / "modelling_table.csv", encoding="utf-8")
        y = table[results["outcome"]].dropna().to_numpy(float)
        fig, ax = _fig()
        ax.hist(y, bins=min(20, max(5, len(y) // 3)), color="#4a6fa5",
                edgecolor="white")
        ax.axvline(y.mean(), color="#c0392b", ls="--",
                   label=f"mean {y.mean():.1f}")
        ax.set_xlabel(results["outcome"])
        ax.set_ylabel("ligands")
        ax.set_title(f"{results['outcome']} across {len(y)} ligands "
                     f"(sd {y.std(ddof=1):.1f})")
        ax.legend()

    elif kind == "split_composition":
        table = pd.read_csv(run_dir / "artifacts" / "modelling_table.csv", encoding="utf-8")
        y = table[results["outcome"]].to_numpy(float)
        wf = next((w for w in results["workflows"]
                   if workflow_id in (None, w["workflow_id"])), results["workflows"][0])
        tr = np.array(wf["split"]["train_index"], int)
        te = np.array(wf["split"]["test_index"], int)
        fig, ax = _fig()
        data = [y[tr]] + ([y[te]] if len(te) else [])
        names = ["train"] + (["test"] if len(te) else [])
        ax.boxplot(data, widths=0.5)          # tick labels set separately: the
        ax.set_xticks(range(1, len(names) + 1))   # boxplot keyword was renamed
        ax.set_xticklabels(names)                 # between matplotlib versions
        for i, arr in enumerate(data):
            ax.scatter(np.full(len(arr), i + 1) + np.random.default_rng(0)
                       .normal(0, 0.05, len(arr)), arr, s=14, alpha=0.6,
                       color="#4a6fa5")
        ax.set_ylabel(results["outcome"])
        ax.set_title(f"{wf['label']}\n{len(tr)} train / {len(te)} test")

    elif kind == "selection_scores":
        wf = next((w for w in results["workflows"]
                   if workflow_id in (None, w["workflow_id"])), results["workflows"][0])
        scores = wf["selection"].get("scores") or {}
        chosen = set(wf["selection"].get("selected") or [])
        items = list(scores.items())[:20][::-1]
        fig, ax = _fig(6.0, max(3.0, 0.28 * len(items) + 1))
        names = [k.split("::")[-1] for k, _ in items]
        vals = [v for _, v in items]
        ax.barh(names, vals,
                color=["#c0392b" if k in chosen else "#b8c4d4" for k, _ in items])
        ax.set_xlabel(f"score ({wf['selection']['method']})")
        ax.set_title(f"Descriptor scores - {wf['label']}\nred = retained")

    elif kind == "descriptor_correlation":
        m = _model(results, candidate_id)
        X = pd.read_csv(run_dir / "artifacts" / "descriptor_matrix.csv", encoding="utf-8")
        cols = [c for c in m["features"] if c in X.columns]
        C = np.corrcoef(X[cols].to_numpy(float), rowvar=False) if len(cols) > 1 \
            else np.array([[1.0]])
        fig, ax = _fig(4.8, 4.2)
        im = ax.imshow(C, vmin=-1, vmax=1, cmap="RdBu_r")
        short = [c.split("::")[-1][:18] for c in cols]
        ax.set_xticks(range(len(cols)), short, rotation=90)
        ax.set_yticks(range(len(cols)), short)
        ax.grid(False)
        # The number in the cell. A colour tells you "quite correlated"; only the
        # figure tells you whether a pair is over the 0.5 R2 limit the stepwise
        # search enforces, and that is the decision this plot exists to inform.
        for i in range(len(cols)):
            for j in range(len(cols)):
                v = float(C[i, j])
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.55 else "#222")
        fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
        ax.set_title("Descriptors in the selected model")

    elif kind == "parity":
        m = _model(results, candidate_id)
        p = m["predictions"]
        fig, ax = _fig(4.6, 4.4)
        ax.scatter(p["train"]["y"], p["train"]["fitted"], s=26, alpha=0.55,
                   label=f"train fit (R2 {m['train'].get('r2')})", color="#b8c4d4")
        ax.scatter(p["train"]["y"], p["train"]["cv"], s=30, alpha=0.85,
                   label=f"cross-validated (R2 {m.get('cv_r2')})", color="#4a6fa5")
        if p.get("test"):
            # Q2_ext, referenced to the TRAINING mean, is the statistic the model
            # card and the pass/fail verdict use (validity.py). The plot used to
            # show test["r2"] instead - referenced to the test set's own mean -
            # so the same hold-out appeared with two different R2 values in two
            # places. They diverge whenever the test mean differs from the
            # training mean, which on a grouped split of 20-ish ligands is
            # always, and only Q2_ext goes properly negative.
            t = m.get("test") or {}
            q2 = t.get("q2_external")
            shown = q2 if q2 is not None else t.get("r2")
            ax.scatter(p["test"]["y"], p["test"]["predicted"], s=48, marker="^",
                       label=(f"hold-out (Q2ext {shown})" if q2 is not None
                              else f"hold-out (R2 {shown})"),
                       color="#c0392b")
            if q2 is not None and t.get("r2") is not None and \
                    abs(q2 - t["r2"]) > 0.005:
                # Both are legitimate; showing only one invites the question of
                # why the numbers moved, so name the other rather than hide it.
                ax.plot([], [], " ",
                        label=f"  (vs test-mean R2 {t['r2']})")
        lo = min(min(p["train"]["y"]), min(p["train"]["cv"]))
        hi = max(max(p["train"]["y"]), max(p["train"]["cv"]))
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.set_xlabel(f"measured {results['outcome']}")
        ax.set_ylabel("predicted")
        ax.set_title(f"{m['model_label']} - {m['n_features']} descriptors")
        ax.legend(fontsize=7)

    elif kind == "residuals":
        m = _model(results, candidate_id)
        p = m["predictions"]
        y = np.array(p["train"]["y"], float)
        r = y - np.array(p["train"]["cv"], float)
        fig, ax = _fig()
        ax.axhline(0, color="k", lw=0.8)
        ax.scatter(y, r, s=30, color="#4a6fa5")
        band = 2 * float(np.std(r, ddof=1)) if len(r) > 1 else 0
        ax.axhspan(-band, band, color="#4a6fa5", alpha=0.1,
                   label="+/- 2 sd of residuals")
        ax.set_xlabel(f"measured {results['outcome']}")
        ax.set_ylabel("cross-validated residual")
        ax.set_title("Where the model is wrong")
        ax.legend(fontsize=7)

    elif kind == "permutation_null":
        m = _model(results, candidate_id)
        rnd = m.get("y_randomisation")
        fig, ax = _fig()
        if not rnd or not rnd.get("null_distribution"):
            ax.text(0.5, 0.5, (rnd or {}).get("note")
                    or "No permutation test was run for this model",
                    ha="center", va="center", wrap=True)
            ax.set_axis_off()
        else:
            p = rnd.get("p_value")
            ax.hist(rnd["null_distribution"], bins=20, color="#b8c4d4",
                    edgecolor="white", label="shuffled outcome")
            ax.axvline(rnd["observed_cv_r2"], color="#c0392b", lw=2,
                       label=f"real model ({rnd['observed_cv_r2']})")
            ax.set_xlabel("cross-validated R2")
            ax.set_ylabel("permutations")
            ax.set_title(f"y-randomisation, p = "
                         f"{'not computed' if p is None else format(p, '.3f')} "
                         f"({rnd['n_permutations']} shuffles)")
            ax.legend(fontsize=7)

    elif kind == "leaderboard":
        lb = [c for c in results["leaderboard"] if c.get("cv_r2") is not None][:40]
        fig, ax = _fig(6.0, max(3.0, 0.24 * len(lb) + 1))
        labels = [f"{c['model']} [{c['workflow_id']}] k={c['n_features']}" for c in lb][::-1]
        vals = [c["cv_r2"] for c in lb][::-1]
        ax.barh(labels, vals, color="#4a6fa5")
        ax.set_xlabel("cross-validated R2")
        ax.set_title(f"{results['n_candidates']} candidates evaluated - top {len(lb)}")

    elif kind == "refinement_trials":
        m = _model(results, candidate_id)
        trials = (m.get("refinement") or {}).get("trials") or []
        fig, ax = _fig(6.0, max(3.0, 0.24 * len(trials[:25]) + 1))
        scored, n_unscored = scored_trials(trials)
        if not scored:
            ax.text(0.5, 0.5, "No descriptor swaps were attempted" if not trials
                    else f"{n_unscored} swap(s) tried; none could be scored",
                    ha="center", va="center")
            ax.set_axis_off()
        else:
            t = scored[:25][::-1]
            labels = [f"{x['out'].split('::')[-1]} -> {x['in'].split('::')[-1]}"
                      for x in t]
            vals = [x["cv_r2"] for x in t]
            base = (m.get("refinement") or {}).get("cv_r2_before")
            ax.barh(labels, vals, color="#4a6fa5")
            if base is not None:
                ax.axvline(base, color="#c0392b", ls="--",
                           label=f"before refinement ({base})")
                ax.legend(fontsize=7)
            ax.set_xlabel("cross-validated R2 after the swap")
            ax.set_title("Descriptor swaps tried" + (
                f" ({n_unscored} could not be scored, not shown)" if n_unscored else ""))

    elif kind == "cobra_radar":
        m = _model(results, candidate_id)
        c = m.get("cobra") or {}
        pcs = c.get("pcs") or {}
        rng_y = (c.get("bootstrap") or {}).get("outcome_range")
        if rng_y is None:
            stats = (results.get("dataset") or {}).get("outcome_stats") or {}
            if stats.get("max") is not None and stats.get("min") is not None:
                rng_y = float(stats["max"]) - float(stats["min"])
        axes_rows = cobra_axis_values(pcs, rng_y)
        drawable = [r for r in axes_rows if r["normalised"] is not None]

        plt.rcParams.update(_STYLE)
        fig = plt.figure(figsize=(5.6, 5.6))
        ax = fig.add_subplot(111, polar=True)
        if len(drawable) < 3:
            ax.set_axis_off()
            ax.text(0.5, 0.5, "Not enough of the battery ran to draw a radar\n"
                              f"({len(drawable)} of 12 axes available).\n"
                              "Usually too few ligands for the bootstrap or the\n"
                              "campaign; the table lists which.",
                    ha="center", va="center", transform=ax.transAxes, fontsize=9)
        else:
            n = len(drawable)
            ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
            vals = [r["normalised"] for r in drawable]
            closed_a = np.concatenate([ang, ang[:1]])
            closed_v = vals + vals[:1]
            ax.plot(closed_a, closed_v, color="#4a6fa5", lw=1.8)
            ax.fill(closed_a, closed_v, color="#4a6fa5", alpha=0.22)
            ax.set_xticks(ang)
            wrapped = {k: l for k, l, _ in COBRA_AXES}   # two-line axis labels
            ax.set_xticklabels([wrapped[r["key"]] for r in drawable], fontsize=7)
            ax.set_ylim(0, 1)
            ax.set_yticks([0.25, 0.5, 0.75, 1.0])
            ax.set_yticklabels(["0.25", "0.50", "0.75", "1.0"], fontsize=6)
            ax.set_title(
                f"{m['model_label']} - {len(drawable)} of 12 COBRA metrics\n"
                f"outward is better on every axis; see the caption for the "
                f"normalisation", fontsize=8, pad=18)
            ax.grid(alpha=0.35)

    else:
        raise ValueError(f"Unknown plot '{kind}'")

    return _save(fig, out)


def available(results: dict) -> list[dict]:
    """Plot kinds this particular run can actually draw."""
    out = []
    for kind, label in PLOT_KINDS.items():
        needs_model = kind in ("parity", "residuals", "descriptor_correlation",
                               "refinement_trials", "permutation_null",
                               "cobra_radar")
        out.append({"kind": kind, "label": label, "per_model": needs_model,
                    "per_workflow": kind in ("split_composition", "selection_scores")})
    return out
