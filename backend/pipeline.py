"""The orchestrator: descriptors -> workflows -> models -> refinement -> verdict.

Everything a run produces lands in data/runs/<run_id>/:

    manifest.json    every step, its parameters, its input and output hashes
    results.json     leaderboard, kept models, verdicts
    progress.json    live status while it runs
    artifacts/       the actual matrices and split indices, for later inspection

Because each stage is cached by content, re-running with one changed setting
recomputes only what actually changed.
"""
from __future__ import annotations

import json
import threading
import traceback
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import (alternatives, cache, cobra, features, identity, ingest, modeling,
               prefilter, refine, validity, workflows)
from .paths import RUNS_DIR
from .provenance import (Manifest, content_hash, frame_hash, new_id,
                         to_jsonable, utc_now)

DEFAULT_SPEC = {
    "outcome": "ee",
    "feature_sets": [],
    "drop_incomplete": True,
    # Three exclusive states, not two booleans: drop the ligands with a gap (the
    # default), drop the *descriptors* with a gap and keep every ligand, or keep
    # everything and let the per-fold preprocessing median-fill. On BUNNY the
    # commonest gap is the 48 handed columns blanked for a mirror-resolved
    # ligand, so the second is often the right trade and there was no way to ask
    # for it.
    "drop_incomplete_columns": False,
    "workflows": None,          # None -> workflows.default_workflows()
    "models": None,             # None -> modeling.default_models()
    # None / "auto" lets modeling.choose_cv decide from the ligand count: below 26
    # ligands the fold assignment matters more than the signal, so it uses
    # leave-one-ligand-out, which is unique and has nothing to average over.
    "cv_folds": None,
    # Which number the train/validation loop *decides* by: which candidate is
    # ranked first, which descriptor swap is kept. RMSE by default, because it is
    # in the outcome's own units and so can be read against the experimental
    # noise floor - an RMSE of 0.30 kcal/mol means something an R2 of 0.62 does
    # not. R2 is computed and reported for every model whatever this is set to.
    #
    # Be clear about the scope of the choice: within one workflow the training
    # rows are fixed, so SST and n are fixed, so RMSE and R2 are both monotone in
    # SSE and select exactly the same descriptors. It reorders the leaderboard
    # *across* workflows (measured: 18% of random pairs disagree). "mae" is the
    # one option that reorders within a workflow too.
    "metric": workflows.DEFAULT_METRIC,
    # How a ligand is identified: "smiles" (the default, and the right answer
    # whenever structures are available) or "name" for a table that carries no
    # structure column - every ROBERT and Chem. Sci. benchmark set is one. Set
    # from the session, and refused if unknown, because reading identifiers as
    # SMILES reports every ligand as unreadable while reading SMILES as
    # identifiers splits one ligand written two ways into two.
    "identity_kind": identity.DEFAULT_KIND,
    # Descriptors that are already columns of the uploaded spreadsheet, instead
    # of a curated database. Mutually exclusive with `feature_sets`, refused up
    # front rather than mixed: a library column is looked up by ligand identity
    # while a file column is read off the row, so one matrix holding both would
    # carry two provenance chains with no way to tell which is which.
    "descriptor_columns": [],
    # Per-column encoders: {column: {"encoder": ..., "params": {...}}}. The
    # generalisation of `descriptor_columns`, which is still accepted and read
    # as "all of these, numeric". A reaction row needs this, because its
    # columns mean different things - a ligand looks up a database, a solvent is
    # a category, a temperature is a number.
    "column_encoders": {},
    # The temperature ΔΔG‡ was derived at, from the session (298.15 K unless the
    # chemist changed it). Recorded so a run's free energies can be traced to it.
    "temperature_k": None,
    # What each column of the file IS to the reaction (ingest.ROLES). Filled from
    # the session like `identity_kind`. Read here for two things: which columns
    # are structures, so a whole-reaction fingerprint may share the matrix with a
    # temperature but not with a descriptor on the ligand; and how the row is
    # keyed, so a whole-table database is refused on a reaction key up front
    # rather than reporting every row as an unreadable SMILES.
    "columns": {},
    # The upload's own hash, which is what provenance rests on when there is no
    # database version to fingerprint.
    "file_sha256_16": None,
    # The train/validation split is repeated over several fold assignments and
    # averaged. It is deliberately NOT tuned: choosing the assignment that scores
    # best is how an optimistic estimate is made, and on 13 ligands the choice was
    # worth 1.2 of R2. Repeats remove the arbitrary choice and report the spread.
    "cv_repeats": None,
    "seed": 0,
    # One hold-out fraction for the whole run, 80/20 by default, applied to every
    # split that can act on it. `workflows.apply_test_size` leaves the three that
    # cannot alone rather than recording a number they would ignore, and each
    # split's record says what fraction it actually achieved.
    "test_size": workflows.DEFAULT_TEST_SIZE,
    "n_best": 10,
    # "per_workflow" keeps the best n of each split/preprocessing/selection
    # combination, so a good model cannot be crowded off the list by a whole
    # leaderboard from one lucky workflow. "overall" keeps the best n of the run.
    "n_best_scope": "per_workflow",
    "refine": True,
    # "correlated_twins" (default) swaps in only what preprocessing dropped for
    # duplicating this descriptor; "descriptor_group" is the old, much wider and
    # much slower search over the declared group; "both" is the union.
    "swap_source": "correlated_twins",
    "refine_rounds": 3,
    # None or {} = off. {"min_variance": 1e-4, "max_correlation": 0.95} to run it.
    "prefilter": None,
    # COBRA's battery: extrapolation to the best few and a simulated optimisation
    # campaign, which no other test here covers.
    "cobra": True,
    # How many kept models get it. None = every one of them, which is the default
    # and can be expensive - a random forest at 620 ms/fit over 200 cycles is
    # minutes per model, so `runtime.estimate` prices this explicitly. 0 = none
    # eagerly, and the battery is then run on demand per model from the results
    # table, which is where it earns its cost: choosing between two or three
    # finalists rather than characterising all 480.
    "n_cobra": None,
    "cobra_cycles": 200,
    "cobra_cycle_repeats": 50,
    # Carried so the run can be found again by what it was for rather than by its
    # id. Set from the session by main.start_run; a label, never an identifier.
    "project_name": "",
    # "default" or "expert": which screen built this spec. Recorded, never read
    # by the modelling, so a manifest says whether the settings were chosen or
    # taken from `workflows.default_preset()`.
    "interface_mode": None,
    "validate": True,
    "n_validated": 5,
    "n_permutations": 50,
    "thresholds": {},
    "use_cache": True,
}



# Below this many distinct molecules a run is allowed but warned about.
SMALL_DATASET_BELOW = 10
SMALL_DATASET_WARNING = "you lazy you have less than 10 datapoints!"

def selection_pool(method: str, Xp: pd.DataFrame, Xp_aug: pd.DataFrame):
    """Which descriptors a selector may choose from.

    The chemist's choice is the one selector that sees the *augmented* matrix -
    the preprocessed columns plus the near-duplicates that were pruned. Every
    other selector must see only `Xp`: letting `correlation_top_k` rummage through
    the twins would simply undo the pruning, and on BUNNY would hand back the 323
    near-duplicates the recipe had just removed.

    An explicit pick of a discarded twin is a different thing entirely - it is the
    hypothesis "this other reading of the same property is the better variable",
    which is exactly what the descriptor picker invites. Refusing to serve it would
    make that offer a lie.
    """
    return Xp_aug if method == "manual" else Xp


# Verdict order, in one place. "untested" sits *second*, not last, on purpose:
# nobody having tested a model must not promote it above a tested pass, but it is
# also not a measured failure. The screening table sorts by the same rule, so the
# two views cannot disagree about which model is better.
VERDICT_ORDER = {"pass": 0, "untested": 1, "borderline": 2, "fail": 3}


# Where each metric's cross-validated value lives on a candidate.
_METRIC_FIELD = {"r2": "cv_r2", "rmse": "cv_rmse", "mae": "cv_mae"}


def _score(candidate: dict, metric: str = workflows.DEFAULT_METRIC) -> float:
    """Sort key for the leaderboard: ascending, so smaller is better.

    Written out rather than `-(cv_r2 or -9)` because a genuine R2 of exactly
    zero is falsy, and would otherwise sort below every negative one. An
    unscorable model sorts last under every metric.

    Note what changing the metric does and does not do. Within one workflow the
    training rows are fixed, so SST and n are fixed, so RMSE and R2 are both
    monotone in SSE and rank identically - this only reorders the leaderboard
    *across* workflows, where different hold-outs mean different SST and n
    (measured: they disagree on 18% of random pairs). MAE reorders both.
    """
    v = candidate.get(_METRIC_FIELD[metric])
    return workflows.sort_key(None if v is None else float(v), metric)


def _match_selection_size(method: str, params: dict, n_features: int) -> dict:
    """Give the permutation test the same descriptor budget as the real model."""
    base = dict(params or {})
    allowed = workflows.SELECTORS[method]["params"]
    if "k" in allowed:
        base["k"] = n_features
    elif "max_features" in allowed:
        base["max_features"] = n_features
    return base


# --------------------------------------------------------------------------- #
def new_run_dir(run_id: str) -> Path:
    d = RUNS_DIR / run_id
    (d / "artifacts").mkdir(parents=True, exist_ok=True)
    return d


def write_progress(run_dir: Path, stage: str, done: int, total: int,
                   message: str = "", status: str = "running") -> None:
    (run_dir / "progress.json").write_text(json.dumps({
        "stage": stage, "done": done, "total": max(total, 1),
        "percent": min(100.0, round(100 * done / max(total, 1), 1)),
        "message": message, "status": status, "updated_utc": utc_now(),
    }))


# --------------------------------------------------------------------------- #
def run(table: pd.DataFrame, spec: dict, session_id: str | None = None,
        run_id: str | None = None,
        on_progress: Callable[[str, int, int, str], None] | None = None) -> dict:
    """Execute one pipeline run. Returns the results dictionary."""
    spec = {**DEFAULT_SPEC, **(spec or {})}
    # Refused rather than defaulted: a criterion silently replaced would leave
    # the manifest naming a metric the run did not rank by.
    spec["metric"] = workflows.clean_metric(spec.get("metric"))
    spec["identity_kind"] = identity.clean_kind(spec.get("identity_kind"))
    # `models` is a list of registry KEYS. Given dicts instead, `grid_for` fails
    # deep inside with "unhashable type: 'dict'", the run folder is written with
    # a malformed spec, and every later reader of the run list - the screening
    # catalogue included - inherits the same crash. Refuse here, where the cause
    # is still visible.
    bad_models = [m for m in (spec.get("models") or []) if not isinstance(m, str)]
    if bad_models:
        raise ValueError(
            f"spec['models'] must be a list of model keys like "
            f"{modeling.default_models()[:2]}, but {len(bad_models)} entry(ies) "
            f"are {type(bad_models[0]).__name__}. Hyperparameters are not set "
            f"here - the whole grid is scored and then ranked.")
    spec["workflows"] = spec["workflows"] or workflows.default_workflows()
    spec["models"] = spec["models"] or modeling.default_models()
    spec["test_size"] = workflows.clean_test_size(spec.get("test_size"))
    outcome = spec["outcome"]

    run_id = run_id or new_id("run")
    run_dir = new_run_dir(run_id)
    man = Manifest(run_id, run_dir, kind="pipeline_run",
                   spec={**spec, "session_id": session_id})

    def prog(stage, done, total, msg=""):
        write_progress(run_dir, stage, done, total, msg)
        if on_progress:
            on_progress(stage, done, total, msg)

    try:
        results = _run_inner(table, spec, man, run_dir, run_id, session_id, prog)
        man.finish("completed")
        write_progress(run_dir, "done", 1, 1, "Finished", status="completed")
        return results
    except Exception as exc:
        man.finish("failed", error=f"{type(exc).__name__}: {exc}")
        (run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        write_progress(run_dir, "failed", 1, 1, str(exc), status="failed")
        raise


def refuse_whole_table_database_on_a_reaction_key(spec: dict) -> None:
    """A whole-table descriptor database looks every ROW up as one molecule.

    Under a reaction key - the joined inputs, or an id - that lookup would key
    "CCO | DMSO | 80" against a library and report every row as an unreadable
    SMILES, which names the wrong cause. Refused before any work, naming the
    fix: assign the database to the structure column, where the lookup keys on
    that column's own cells. A spec without annotations (older saved specs) is
    left alone, since its key is a single molecule by construction.
    """
    annotations = spec.get("columns") or {}
    if not annotations or not spec.get("feature_sets"):
        return
    desc = ingest.describe_key(annotations)
    if desc["kind"] in (None, "smiles"):
        return
    raise ValueError(
        f"A whole-table descriptor database looks every ROW up as one "
        f"molecule, and here a row is keyed as "
        f"{'a reaction of several inputs' if desc['kind'] == 'reaction' else 'an identifier'}"
        f" ({', '.join(desc['columns'][:4])}). Assign the database to the "
        f"structure column on the Data step instead - the lookup then keys on "
        f"that column's own values - or annotate a single structure column as "
        f"the only input.")


def collapse_same_descriptors(ranked: list[dict], metric: str) -> tuple[list[dict], int]:
    """One model per (workflow, family, descriptor set): the best-scoring one.

    A ridge model at alpha 0.1, 1 and 10 on the same three descriptors is one
    model three ways, not three models, and letting all three onto the board
    spent kept slots on a hyperparameter sweep that a model with DIFFERENT
    descriptors should have had. The losers are not discarded silently: their
    settings and scores are recorded on the winner as `hyperparameters_also_tried`,
    so "why alpha = 1" is answerable from the card.

    `ranked` must already be in score order, best first.
    """
    field = _METRIC_FIELD[metric]
    seen: dict[tuple, dict] = {}
    out: list[dict] = []
    n_collapsed = 0
    for c in ranked:
        key = (c["workflow_id"], c["model"], tuple(sorted(c["features"])))
        if key in seen:
            seen[key].setdefault("hyperparameters_also_tried", []).append({
                "hyperparameters": c.get("hyperparameters"),
                field: c.get(field), "cv_r2": c.get("cv_r2")})
            n_collapsed += 1
        else:
            seen[key] = c
            out.append(c)
    return out, n_collapsed


def _run_inner(table, spec, man, run_dir, run_id, session_id, prog) -> dict:
    outcome = spec["outcome"]
    seed = int(spec["seed"])
    # folds and repeats are settled once the ligand count is known, a few lines
    # below - the choice depends on it and nothing else.
    folds, repeats, cv_reason = 5, 1, ""

    # ---- 1. descriptor matrix -------------------------------------------- #
    prog("features", 0, 1, "Assembling descriptors")
    ligands = table["ligand_smiles"].tolist()
    from . import encoders as enc

    plan = enc.clean_plan(spec.get("column_encoders") or {}, list(table.columns))
    in_file = [c for c in (spec.get("descriptor_columns") or [])]
    if plan and in_file:
        # `descriptor_columns` IS a plan of all-numeric columns, so having both
        # means two plans. Merged rather than refused: the list is the legacy
        # shape, and an explicit encoder for the same column should win.
        merged = enc.clean_plan(in_file, list(table.columns))
        merged.update(plan)
        plan, in_file = merged, []
    # With a per-column plan, the databases ticked on the Descriptors step are the
    # POOL its library columns draw from, not a second, whole-table request. A
    # library column left without a database takes the one ticked database.
    library_filled: list[str] = []
    whole_table_sets = list(spec["feature_sets"])
    # No plan, databases ticked, and the row is not one molecule (an id or a
    # reaction key): the ticked database can only mean the one structure column,
    # so it is joined to that column rather than refused.
    key_kind = (ingest.describe_key(spec.get("columns") or {})["kind"]
                if spec.get("columns") else None)
    library_assigned: dict = {}
    if not plan and not in_file and spec["feature_sets"] and key_kind not in (None, "smiles"):
        plan = enc.plan_for_ticked_databases(spec.get("columns") or {}, spec["feature_sets"])
        library_assigned = {c: v["params"].get("feature_set") for c, v in plan.items()}
    if plan:
        plan, library_filled = enc.fill_library_defaults(plan, spec["feature_sets"])
        if any(s["encoder"] == "library" for s in enc.active(plan).values()):
            whole_table_sets = []
    if plan and whole_table_sets:
        raise ValueError(
            f"This run assigns descriptors per column ({len(plan)} column(s), none "
            f"of them a database lookup) and also ticks {len(whole_table_sets)} "
            f"whole-table database(s). A database joins to ONE structure column: "
            f"set that column's descriptors to 'look it up in a descriptor "
            f"database' on the Data step, or untick the databases.")
    if in_file and whole_table_sets:
        raise ValueError(
            f"This run asks for descriptors from BOTH the uploaded file "
            f"({len(in_file)} column(s)) and {len(spec['feature_sets'])} "
            f"descriptor database(s). Pick one: a library column is looked up by "
            f"ligand identity while a file column is read off the row, so mixing "
            f"them silently mixes two provenance chains in one matrix. Clear the "
            f"descriptor columns on the Data step, or untick the databases.")
    if not plan and not in_file and not whole_table_sets:
        raise ValueError(
            "No descriptors. Either tick a descriptor database on the "
            "Descriptors step, or - if your descriptors are already columns of "
            "your spreadsheet - choose them on the Data step.")
    annotations = spec.get("columns") or {}
    structure_columns = ({c for c, a in annotations.items()
                          if a.get("role") == "input"
                          and a.get("identity") == "smiles"}
                         if annotations else None)
    if not plan:
        refuse_whole_table_database_on_a_reaction_key(spec)

    with man.step("build_feature_matrix", feature_sets=spec["feature_sets"],
                  descriptor_columns=in_file,
                  column_encoders={c: v["encoder"] for c, v in plan.items()},
                  library_filled_from_ticked_databases=library_filled,
                  library_assigned_to_structure_column=library_assigned,
                  drop_incomplete=spec["drop_incomplete"],
                  drop_incomplete_columns=spec["drop_incomplete_columns"]) as st:
        st.inputs = {"table_hash": frame_hash(table), "n_ligands": len(ligands)}
        if plan:
            # Not cached, for the reason below: a correct key would have to
            # carry every value from the table.
            X_raw, feat_record = features.matrix_from_encoders(
                table, plan, spec["drop_incomplete"],
                spec["drop_incomplete_columns"],
                file_sha256_16=spec.get("file_sha256_16"),
                identity_kind=spec["identity_kind"],
                structure_columns=structure_columns)
            st.cached, key = False, None
        elif in_file:
            # Descriptors already in the spreadsheet. Not cached through
            # `cache.memo`: the key would have to carry every descriptor VALUE
            # to be correct - they come from the table, not from a versioned
            # database - and hashing the table to look up a matrix built from
            # that same table saves nothing.
            X_raw, feat_record = features.matrix_from_table(
                table, in_file, spec["drop_incomplete"],
                spec["drop_incomplete_columns"],
                file_sha256_16=spec.get("file_sha256_16"),
                identity_kind=spec["identity_kind"])
            st.cached, key = False, None
        else:
            (X_raw, feat_record), st.cached, key = cache.memo(
                "build_feature_matrix",
                # `drop_cols` is part of the key: the two policies produce
                # genuinely different matrices from the same ligands, and a cache
                # that could not tell them apart would hand back the wrong one.
                {"sets": spec["feature_sets"], "drop": spec["drop_incomplete"],
                 "drop_cols": spec["drop_incomplete_columns"]},
                {"ligands": ligands},
                lambda: features.build_matrix(ligands, spec["feature_sets"],
                                              spec["drop_incomplete"],
                                              spec["drop_incomplete_columns"]),
                spec["use_cache"])
        st.outputs = {"matrix_hash": feat_record["matrix_hash"],
                      "n_ligands": feat_record["n_ligands_out"],
                      "n_descriptors": len(feat_record["descriptor_columns"]),
                      "cache_key": key}
    man.set("feature_provenance", feat_record)

    # align the outcome to the surviving rows by position, so repeated ligands
    # (replicate policy "none") stay correctly matched to their own row
    sub = table.iloc[X_raw.index].reset_index(drop=True)
    X_raw = X_raw.reset_index(drop=True)
    if outcome not in sub.columns:
        raise ValueError(f"Outcome '{outcome}' is not in the prepared table")
    usable = sub[outcome].notna().to_numpy()
    sub, X_raw = sub[usable].reset_index(drop=True), X_raw[usable].reset_index(drop=True)
    y = sub[outcome].to_numpy(float)
    Xd = X_raw.drop(columns=["ligand_smiles"])

    # ---- 1b. first pass over the descriptor table ------------------------- #
    # Before any split, and deliberately so: this decides which *columns exist*,
    # and both filters are unsupervised, so neither can manufacture a
    # correlation. The per-fold preprocessing that follows is unchanged - it is
    # still fitted on each fold's training rows and applied to the rest.
    prefilter_record = None
    Xd_full = Xd
    if spec.get("prefilter"):
        cfg = spec["prefilter"] if isinstance(spec["prefilter"], dict) else {}
        with man.step("prefilter_descriptors",
                      min_variance=cfg.get("min_variance",
                                           prefilter.DEFAULT_MIN_VARIANCE),
                      max_correlation=cfg.get("max_correlation",
                                              prefilter.DEFAULT_MAX_CORRELATION)) as st:
            st.inputs = {"n_descriptors": int(Xd.shape[1])}
            Xd_full = Xd
            # One row per molecule for the statistics. Both filters are estimates
            # over rows, and a molecule's replicate rows carry *identical*
            # descriptors - so keeping them reweights every variance and every
            # correlation toward whichever molecules were repeated, and inflates
            # the sample size the |r| is judged against, without adding one bit of
            # information about the descriptors.
            basis = prefilter.one_row_per_molecule(
                sub["ligand_smiles"].astype(str).tolist())
            Xd, prefilter_record = prefilter.apply(
                Xd,
                min_variance=float(cfg.get("min_variance",
                                           prefilter.DEFAULT_MIN_VARIANCE)),
                max_correlation=(None if cfg.get("max_correlation") is None
                                 else float(cfg["max_correlation"])),
                fit_rows=basis)
            st.outputs = {k: v for k, v in prefilter_record.items()
                          if k not in ("kept_columns", "dropped_correlated",
                                       "dropped_near_zero_variance", "twin_of",
                                       "twin_r", "variance_of_dropped")}
        man.set("prefilter", prefilter_record)

    # No minimum beyond "something to fit": a small set is the chemist's call,
    # so it is warned about (SMALL_DATASET_WARNING) rather than refused.
    if len(y) < 2:
        raise ValueError(f"Only {len(y)} ligands have both descriptors and a "
                         f"{outcome} value - there is nothing to model.")

    sub.to_csv(run_dir / "artifacts" / "modelling_table.csv", index=False, encoding="utf-8")
    X_raw.to_csv(run_dir / "artifacts" / "descriptor_matrix.csv", index=False, encoding="utf-8")
    man.set("dataset", {
        # `n_ligands` was `len(y)` - the ROW count, which is not the ligand count
        # whenever replicates are kept. On a real run it read 30 for 17 ligands,
        # and the true figure appeared only inside `grouping`. Both are reported
        # now, each under its own name.
        "outcome": outcome,
        "n_rows": int(len(y)),
        "n_ligands": int(sub["ligand_smiles"].astype(str).nunique()),
        "n_descriptors": int(Xd.shape[1]),
        "small_dataset_warning": (
            SMALL_DATASET_WARNING
            if sub["ligand_smiles"].astype(str).nunique() < SMALL_DATASET_BELOW
            else None),
        "outcome_stats": {"mean": float(y.mean()), "std": float(y.std(ddof=1)),
                          "min": float(y.min()), "max": float(y.max())},
        "ligands": sub["ligand_smiles"].tolist(),
        # What composes the row key - one structure, an id, or the joined
        # inputs of a reaction - so a reader of the manifest knows what
        # "ligand" means in the counts above.
        "key": ingest.describe_key(annotations) if annotations else None,
        "temperature_k": spec.get("temperature_k") if outcome == "ddg" else None,
        "table_hash": frame_hash(sub), "matrix_hash": frame_hash(Xd),
    })

    # Refuse an unusable split before any model is fitted. `make_split` would
    # catch it too, but only after the descriptor matrix and the first workflow's
    # preprocessing had been built, so the failure arrived late and looked like a
    # crash rather than a setting that needs filling in.
    for wf in spec["workflows"]:
        if wf["split"] != "leave_group_out":
            continue
        col = (wf.get("split_params") or {}).get("group_column") or ""
        if col and col in sub.columns:
            n_groups = sub[col].astype(str).nunique()
            if n_groups < 2:
                raise ValueError(
                    f"Leave-one-group-out needs at least two groups, but "
                    f"'{col}' has the same value in every row. Choose a different "
                    f"column on the Workflows step.")
            continue
        usable = [c for c in sub.columns
                  if c not in ("ligand_smiles", "ligand_input", "source_row",
                               "n_replicates", outcome)
                  and not pd.api.types.is_float_dtype(sub[c])
                  and 2 <= sub[c].astype(str).nunique() < len(sub)]
        raise ValueError(
            (f"Leave-one-group-out needs a column to group by, and "
             f"{'none was chosen' if not col else f'this table has no column {col!r}'}. "
             ) + (f"Usable columns here: {', '.join(usable)}. Pick one on the "
                  f"Workflows step."
                  if usable else
                  "No column in this table can group the rows: it needs one such "
                  "as reaction, batch, paper or substrate, with at least two "
                  "values and more than one row per value. Add one to your file "
                  "and upload it again, or choose a different split."))

    # A model whose penalty, distance or kernel is computed on the descriptor
    # values as they stand is a different model from the one the chemist ticked -
    # ridge on descriptors spanning six orders of magnitude penalises the largest
    # of them essentially not at all. Every recipe here scales except "No
    # preprocessing", so this is one combination, and it is refused rather than
    # scored: the alternative is a leaderboard entry that looks like a result.
    clashes = workflows.unscaled_combinations(
        {wf["preprocessing"] for wf in spec["workflows"]}, spec["models"])
    if clashes:
        pairs = ", ".join(f"{c['model_label']} with {c['preprocessing_label']}"
                          for c in clashes)
        raise ValueError(
            f"These model/preprocessing combinations would fit on unscaled "
            f"descriptors: {pairs}. A penalty, a distance or a kernel computed on "
            f"raw descriptor values is not the model you chose - the descriptor "
            f"measured in the largest units decides the answer. Either pick a "
            f"preprocessing recipe that scales (Standard, Minimal, Strict pruning "
            f"or Robust), or restrict 'No preprocessing' to the tree models, "
            f"which are unaffected by scaling.")

    groups = feat_record["descriptor_groups"]

    # Ligand identity per row, for grouping the *inner* cross-validation. With
    # replicates averaged this is one row per ligand and grouping changes
    # nothing; with replicates kept, or two reactions pooled, it is the
    # difference between a real cross-validated score and a partial memory test.
    ligand_key = sub["ligand_smiles"].astype(str).to_numpy()
    n_ligands = len(set(ligand_key))
    folds, repeats, cv_reason = modeling.choose_cv(
        n_ligands, spec.get("cv_folds"))
    if spec.get("cv_repeats") not in (None, "", "auto"):
        repeats = max(1, int(spec["cv_repeats"]))
    # Whether the inner folds are grouped is *asked of the fold builder*, not
    # asserted here. It used to be the literal `True`, which made the interface's
    # own "not grouped by ligand" warning structurally unreachable: it fires on
    # `False`, and nothing could ever produce one.
    _probe_folds, _probe_k, inner_grouped = modeling.cv_folds(
        len(ligand_key), folds, spec["seed"], ligand_key, y)
    man.set("grouping", {
        "n_rows": int(len(ligand_key)),
        "n_ligands": int(n_ligands),
        "rows_exceed_ligands": bool(len(ligand_key) > n_ligands),
        "inner_cv_grouped_by_ligand": bool(inner_grouped),
        "inner_cv_folds": folds,
        "inner_cv_repeats": repeats,
        "inner_cv_balanced_on_outcome": True,
        "inner_cv_leave_one_ligand_out": folds >= n_ligands,
        "inner_cv_reason": cv_reason,
        # The protocol is chosen once from the dataset size and then left alone.
        # Tuning it to maximise the score would make the score meaningless.
        "inner_cv_tuned": False,
        "note": "feature selection and preprocessing are refitted inside each "
                "cross-validation fold; the figure obtained by selecting once on "
                "the whole training set is reported as cv_r2_selection_outside",
    })

    # The bidirectional stepwise search ranks subsets by `sparse_mlr.press_r2`,
    # which is leave-one-out Q² computed in closed form from the hat matrix. That
    # closed form is **row-wise by construction** - leverage has no notion of a
    # group - so with replicates kept it leaves out one row of a ligand while
    # fitting on its twin, whose descriptors are identical. Every ranked q2_loo is
    # then inflated, and the search picks descriptors by an inflated number.
    #
    # Refused rather than silently substituted: a criterion that quietly means
    # something different from what it is named is worse than one that stops.

    # Replicates kept means grouping is load-bearing for the whole run, so say so
    # once, up front, rather than only inside one model's card.
    if len(ligand_key) > n_ligands:
        prog("grouping", 0, 1,
             f"{len(ligand_key)} rows for {n_ligands} ligands - replicates are "
             f"kept, so every split and every fold moves whole ligands")

    # ---- 2. workflows ---------------------------------------------------- #
    total_units = sum(len(modeling.grid_for(m, len(y), None, folds))
                      for m in spec["models"]) * len(spec["workflows"])
    done = 0
    candidates: list[dict] = []
    wf_records: list[dict] = []
    xp_by_wf: dict[str, pd.DataFrame] = {}   # preprocessed matrix, reused later
    xp_aug_by_wf: dict[str, pd.DataFrame] = {}   # + the twins it dropped, for swaps
    twins_by_wf: dict[str, dict] = {}        # dropped column -> the keeper it copied
    groups_by_wf: dict[str, np.ndarray] = {}  # ligand key per training row

    for wi, wf in enumerate(spec["workflows"]):
        wf_id = f"wf{wi + 1}"
        label = (f"{workflows.SPLITS[wf['split']]['label']} / "
                 f"{workflows.PREPROCESSING[wf['preprocessing']]['label']} / "
                 f"{workflows.SELECTORS[wf['selection']]['label']}")
        prog("workflow", done, total_units, f"Workflow {wi + 1}: {label}")

        # split
        with man.step("split", workflow=wf_id, **{"strategy": wf["split"]}) as st:
            st.inputs = {"matrix_hash": frame_hash(Xd)}
            # The run-level fraction is injected here rather than trusted to the
            # caller: `split_params` arriving empty from the browser is a mistake
            # this code has already been bitten by twice (the group column, the
            # chemist's descriptor list), and an unset fraction silently means
            # whatever the registry default happens to be.
            tr, te, split_rec = workflows.make_split(
                wf["split"],
                workflows.apply_test_size(wf["split"], wf.get("split_params", {}),
                                          spec.get("test_size")),
                sub, Xd.to_numpy(float), y,
                identity_kind=spec["identity_kind"])
            st.outputs = {"n_train": split_rec["n_train"], "n_test": split_rec["n_test"]}

        # The fold count that will actually run, resolved *here* rather than once
        # from the dataset. `choose_cv` was asked about every ligand in the table,
        # but `cv_folds` clamps k to the ligands in this workflow's *training*
        # split - so a 17-ligand dataset with 3 held out ran 14 folds while the
        # banner said 17. One number, one place.
        n_train_ligands = len(set(ligand_key[tr].tolist()))
        _f, wf_folds, wf_grouped = modeling.cv_folds(
            len(tr), folds, seed, ligand_key[tr], y[tr])

        # preprocess (fit on train only)
        with man.step("preprocess", workflow=wf_id, recipe=wf["preprocessing"]) as st:
            pre = workflows.Preprocessor(
                workflows.PREPROCESSING[wf["preprocessing"]]["steps"]).fit(
                    Xd.iloc[tr], scale_reference=Xd_full.iloc[tr])
            Xp = pre.transform(Xd)
            st.outputs = {"n_descriptors_kept": pre.record["n_out"],
                          "n_descriptors_in": pre.record["n_in"]}
        pre_record = pre.record
        xp_by_wf[wf_id] = Xp
        # Descriptor swapping puts back the near-duplicates this recipe threw
        # away, so they have to exist somewhere on the same scale as the ones it
        # kept. Scaled with the training-row statistics, exactly like the rest.
        # Two sources of discarded twins, and both count. When the first pass
        # prunes at a threshold at or below this recipe's own, the recipe finds
        # nothing left to drop and *its* twin map is empty - the twins are all in
        # the first pass's record by then. Merging them is what keeps refinement
        # working whichever way the thresholds are set. The recipe's own map wins
        # a clash, being the one fitted on training rows only.
        twin_map = {**((prefilter_record or {}).get("twin_of") or {}),
                    **pre_record.get("twin_of", {})}
        dropped_twins = sorted(set(twin_map) - set(Xp.columns))
        Xp_aug = (pd.concat([Xp, pre.transform_extra(Xd_full, dropped_twins)],
                            axis=1) if dropped_twins else Xp)
        xp_aug_by_wf[wf_id] = Xp_aug
        twins_by_wf[wf_id] = twin_map

        # feature selection (train only)
        #
        # The chemist's choice is the one selector that sees the *augmented*
        # matrix. Every other selector must not: offering it the near-duplicates
        # that were just pruned would undo the pruning. But an explicit pick of a
        # discarded twin is exactly what the picker now invites - "use this
        # alternative reading of the same property" - and refusing to serve it
        # would make that offer a lie.
        pool = selection_pool(wf["selection"], Xp, Xp_aug)
        with man.step("select_features", workflow=wf_id, method=wf["selection"],
                      params=wf.get("selection_params", {})) as st:
            # One cap for the whole run, so every model in the leaderboard is
            # comparable. None = the rows/3 default; see workflows.descriptor_cap.
            chosen, sel_record = workflows.select_features(
                wf["selection"], wf.get("selection_params", {}), pool.iloc[tr], y[tr],
                max_descriptors=spec.get("max_descriptors"),
                groups=ligand_key[tr])
            sel_record["pool_included_pruned_twins"] = pool is Xp_aug
            st.outputs = {"n_selected": len(chosen), "selected": chosen,
                          "max_descriptors": sel_record["max_descriptors"],
                          "max_descriptors_reason":
                              sel_record["max_descriptors_reason"]}

        wf_records.append({
            "workflow_id": wf_id, "label": label, "spec": wf,
            "split": split_rec, "preprocessing": pre_record, "selection": sel_record,
            # what the inner loop really did for this workflow
            "cross_validation": {
                "folds": int(wf_folds),
                "repeats": int(repeats),
                "n_train_ligands": int(n_train_ligands),
                "grouped_by_ligand": bool(wf_grouped),
                "leave_one_ligand_out": int(wf_folds) >= n_train_ligands,
                "requested_folds": folds,
                "note": (f"{folds} folds were chosen from the {n_ligands} ligands "
                         f"in the table, but this workflow trains on "
                         f"{n_train_ligands}, so the inner loop ran "
                         f"{wf_folds}.") if wf_folds != folds else None,
            },
        })
        np.save(run_dir / "artifacts" / f"{wf_id}_train_idx.npy", tr)
        np.save(run_dir / "artifacts" / f"{wf_id}_test_idx.npy", te)

        Xtr, ytr = pool.iloc[tr][chosen], y[tr]
        Xte, yte = (pool.iloc[te][chosen], y[te]) if len(te) else (None, None)

        # ---- honest cross-validation ------------------------------------- #
        # `chosen` above was selected using every training row, so it must not be
        # the basis of the cross-validated score: the descriptors have already
        # seen the rows each fold then holds out. `fold_prepare` refits the
        # preprocessing *and* the selection on each fold's own training rows.
        #
        # Memoised on the fold, because the result depends only on the workflow
        # and the fold - not on the model or its hyperparameters. Without that it
        # would be recomputed for all 500-odd candidates instead of 5 times.
        cv_groups = ligand_key[tr]
        recipe = workflows.PREPROCESSING[wf["preprocessing"]]["steps"]
        sel_method, sel_params = wf["selection"], wf.get("selection_params", {})
        cap_req = spec.get("max_descriptors")
        fold_cache: dict[tuple, tuple] = {}

        wanted_manual = ([str(c) for c in (sel_params.get("features") or [])]
                         if sel_method == "manual" else [])

        def _widen(fpre, rows, Z, want):
            """`Z` plus any wanted column this fold's recipe pruned.

            Scaled with that fold's own training statistics, so a chemist's pick
            of a pruned twin is served inside the fold without the fold seeing
            anything it should not.
            """
            extra = [c for c in want if c not in Z.columns]
            if not extra:
                return Z
            return pd.concat([Z, fpre.transform_extra(Xd_full.iloc[rows], extra)],
                             axis=1)

        def fold_prepare(a, b, _tr=tr, _recipe=recipe, _m=sel_method, _p=sel_params,
                         _cap=cap_req, _cache=fold_cache, _want=wanted_manual):
            key = tuple(a)
            if key not in _cache:
                rows = _tr[a]
                fpre = workflows.Preprocessor(_recipe).fit(
                    Xd.iloc[rows], scale_reference=Xd_full.iloc[rows])
                Zt = _widen(fpre, rows, fpre.transform(Xd.iloc[rows]), _want)
                cols, _ = workflows.select_features(_m, _p, Zt, y[rows],
                                                   max_descriptors=_cap,
                                                   groups=ligand_key[rows])
                _cache[key] = (fpre, cols)
            fpre, cols = _cache[key]
            ra, rb = _tr[a], _tr[b]
            return (_widen(fpre, ra, fpre.transform(Xd.iloc[ra]), cols)[cols]
                    .to_numpy(float),
                    _widen(fpre, rb, fpre.transform(Xd.iloc[rb]), cols)[cols]
                    .to_numpy(float))

        # Some estimators are bounded by the width of the matrix they are handed -
        # PLS refuses more components than descriptors. Each fold now selects its
        # own, and a fold can choose fewer than the outer selection did, so the
        # hyperparameter grid is trimmed to the narrowest fold rather than to
        # `chosen`. Probing the folds up front is cheap: fold_prepare is memoised.
        groups_by_wf[wf_id] = cv_groups
        fold_widths = [fold_prepare(a, b)[0].shape[1]
                       for a, b in modeling.cv_folds(len(ytr), folds, seed,
                                                     cv_groups, ytr)[0]]
        grid_width = min([len(chosen)] + fold_widths)

        # models
        for mkey in spec["models"]:
            for hp in modeling.grid_for(mkey, len(ytr), grid_width, folds):
                inputs = {"Xtr": frame_hash(Xtr), "ytr": content_hash(ytr.tolist()),
                          "Xte": frame_hash(Xte) if Xte is not None else None,
                          "yte": content_hash(yte.tolist()) if yte is not None else None}
                params = {"model": mkey, "hp": hp, "folds": folds, "seed": seed,
                          "repeats": repeats,
                          # part of the cache key: the same model on the same data
                          # scored under the old protocol is a different result
                          "cv": "nested-grouped-balanced-repeated-v3"}
                res, hit, key = cache.memo(
                    "evaluate_model", params, inputs,
                    lambda: modeling.evaluate(mkey, hp, Xtr, ytr, Xte, yte, folds,
                                              seed, cv_groups, fold_prepare,
                                              n_repeats=repeats),
                    spec["use_cache"])
                done += 1
                res = {**res, "workflow_id": wf_id, "workflow_label": label,
                       "workflow_spec": wf, "from_cache": hit, "cache_key": key,
                       "candidate_id": content_hash({**params, **inputs})}
                candidates.append(res)
                if done % 5 == 0 or done == total_units:
                    prog("workflow", done, total_units,
                         f"{label} - {mkey} ({done}/{total_units} fits)")

        man.record("model_search", {"workflow": wf_id, "models": spec["models"]},
                   {"n_train": int(len(ytr)), "features": chosen},
                   {"n_candidates": len([c for c in candidates if c["workflow_id"] == wf_id])},
                   0.0, notes="see results.json for per-candidate metrics")

    # ---- 3. leaderboard --------------------------------------------------- #
    metric = str(spec.get("metric") or workflows.DEFAULT_METRIC)
    ranked = sorted(candidates, key=lambda c: _score(c, metric))
    ranked, n_collapsed = collapse_same_descriptors(ranked, metric)
    n_best = int(spec["n_best"])
    scope = str(spec.get("n_best_scope") or "per_workflow")
    if scope == "per_workflow":
        # One leaderboard per split/preprocessing/selection combination. A single
        # workflow that happens to score well can otherwise fill the whole list,
        # and the comparison between designs - which is the actual experiment -
        # never gets made. `ranked` is already in score order, so each slice is
        # that workflow's own best n.
        per_wf: dict[str, list[dict]] = {}
        for c in ranked:
            per_wf.setdefault(c["workflow_id"], []).append(c)
        kept = sorted([c for cs in per_wf.values() for c in cs[:n_best]],
                      key=lambda c: _score(c, metric))
        kept_note = (f"the best {n_best} of each of the {len(per_wf)} workflows, "
                     f"{len(kept)} models in all")
    else:
        kept = ranked[:n_best]
        kept_note = f"the best {n_best} of the whole run"
    if n_collapsed:
        kept_note += (f"; {n_collapsed} candidate(s) that repeated another's "
                      f"family and descriptors with other hyperparameters were "
                      f"folded into the better one")
    keeping = {"n_best": n_best, "scope": scope,
               "criterion": _METRIC_FIELD[metric], "metric": metric,
               "n_kept": len(kept), "note": kept_note,
               "n_collapsed_same_descriptors": int(n_collapsed),
               "kept_per_workflow": {w: sum(1 for c in kept
                                            if c["workflow_id"] == w)
                                     for w in sorted({c["workflow_id"]
                                                      for c in kept})}}
    man.record("rank_candidates", {"n_best": n_best, "scope": scope,
                                   "criterion": _METRIC_FIELD[metric],
                                   "metric": metric},
               {"n_candidates": len(candidates)},
               {"kept_candidate_ids": [c["candidate_id"] for c in kept],
                "n_kept": len(kept), "kept_per_workflow": keeping["kept_per_workflow"]},
               0.0, notes=kept_note)

    # ---- 4. refinement by descriptor swapping ----------------------------- #
    # How many kept models the battery covers, settled once so the loop and the
    # record cannot disagree.
    raw_n_cobra = spec.get("n_cobra", None)
    n_cobra = None if raw_n_cobra in (None, "", "all") else max(0, int(raw_n_cobra))
    finals: list[dict] = []
    wf_by_id = {w["workflow_id"]: w for w in wf_records}
    for i, cand in enumerate(kept):
        prog("refine", i, len(kept), f"Refining model {i + 1} of {len(kept)}")
        wrec = wf_by_id[cand["workflow_id"]]
        tr = np.array(wrec["split"]["train_index"], dtype=int)
        te = np.array(wrec["split"]["test_index"], dtype=int)
        # The matrix this workflow used, *plus* the near-duplicates it pruned:
        # after a swap the model's feature list can name one of those, and every
        # step below indexes columns by that list. Indexing the un-augmented
        # matrix instead was a KeyError as soon as a swap was accepted.
        Xp = xp_aug_by_wf[cand["workflow_id"]]

        if spec["refine"]:
            with man.step("refine_descriptors", candidate=cand["candidate_id"]) as st:
                st.inputs = {"features": cand["features"], "cv_r2": cand.get("cv_r2"),
                             "swap_source": spec.get("swap_source")
                             or "correlated_twins"}
                # Grouped folds, but NOT the per-fold selection refit: once the
                # swap search has fixed a feature set using every training row,
                # nesting the selection inside the folds would describe a
                # different procedure. The refined score is therefore an optimum,
                # and the honest procedure-level estimate stays available as
                # cv_r2_nested_before_refinement.
                out = refine.refine_model(
                    cand, xp_aug_by_wf[cand["workflow_id"]], y[tr], tr, te,
                    y[te] if len(te) else None,
                    groups, folds, seed,
                    max_rounds=int(spec.get("refine_rounds", 3)),
                    groups_cv=groups_by_wf[cand["workflow_id"]],
                    n_repeats=repeats,
                    swap_source=str(spec.get("swap_source")
                                    or "correlated_twins"),
                    twin_of=twins_by_wf[cand["workflow_id"]],
                    metric=metric,
                    swappable=(feat_record.get("descriptor_groups_swappable")
                               or None))
                if out.get("refinement", {}).get("n_swaps_accepted"):
                    out["cv_r2_is_optimised"] = True
                    out["cv_r2_nested_before_refinement"] = cand.get("cv_r2")
                st.outputs = {"cv_r2": out.get("cv_r2"),
                              "n_trials": out["refinement"].get("n_trials", 0),
                              "n_swaps": out["refinement"].get("n_swaps_accepted", 0),
                              "features": out["features"]}
            out = {**cand, **out}
        else:
            out = {**cand, "refinement": {"performed": False, "reason": "disabled"}}

        # ---- 5. statistical validity -------------------------------------- #
        rand = None
        if spec["validate"] and i < int(spec["n_validated"]):
            prog("validate", i, int(spec["n_validated"]),
                 f"Permutation test {i + 1} of {spec['n_validated']}")
            sel_method = wrec["spec"]["selection"]
            sel_params = _match_selection_size(
                sel_method, wrec["spec"].get("selection_params", {}),
                len(out["features"]))
            with man.step("y_randomisation", candidate=cand["candidate_id"],
                          n_permutations=spec["n_permutations"],
                          selection=sel_method, selection_params=sel_params) as st:
                # The whole selection is redone on each shuffled outcome, using
                # the same number of descriptors the real model ended up with.
                rand = validity.y_randomisation(
                    out["model"], out["hyperparameters"], Xp.iloc[tr], y[tr],
                    sel_method, sel_params,
                    int(spec["n_permutations"]), folds, seed,
                    max_descriptors=spec.get("max_descriptors"),
                    groups=ligand_key[tr])
                st.outputs = {"p_value": rand["p_value"],
                              "null_mean": rand.get("null_mean"),
                              "n_permutations": rand.get("n_permutations"),
                              "n_failed": rand.get("n_failed")}
        out["y_randomisation"] = rand

        # ---- 5b. the COBRA battery ---------------------------------------- #
        # It answers a different question from everything above it: a random
        # hold-out asks whether the model interpolates among ligands like these,
        # and these ask whether it can point above its own training range and
        # whether a campaign driven by it would spend the budget well.
        #
        # It used to share the permutation test's budget (`i < n_validated`),
        # which meant it silently covered 5 of a possible several hundred kept
        # models. It now has its own limit, defaulting to all of them, and
        # whichever way it is set the count and the reason are recorded.
        out["cobra"] = None
        if spec.get("cobra") and (n_cobra is None or i < n_cobra):
            with man.step("cobra_battery", candidate=cand["candidate_id"],
                          cycles=spec.get("cobra_cycles", 200)) as st:
                Xsel = Xp.iloc[tr][out["features"]]
                out["cobra"] = cobra.battery(
                    out["model"], out["hyperparameters"], Xsel, y[tr],
                    groups=ligand_key[tr], seed=seed,
                    n_cycles=int(spec.get("cobra_cycles", 200)),
                    cycle_repeats=int(spec.get("cobra_cycle_repeats", 50)),
                    # ee and ΔΔG‡ are signed, so "the best few ligands" is the
                    # largest |outcome|, not the most positive one.
                    objective=ingest.objective_for(outcome))
                out["cobra"]["ran_on"] = "the run"
                st.outputs = dict(out["cobra"]["pcs"])

        out["validity"] = validity.assess(out, spec["thresholds"], rand)
        out["rank"] = i + 1
        finals.append(out)

    # A model is never promoted just because nobody tested it: "untested" ranks
    # below "pass" even when its cross-validated score is higher.
    finals.sort(key=lambda c: (VERDICT_ORDER.get(c["validity"]["verdict"], 4),
                               _score(c, metric)))
    for i, f in enumerate(finals):
        f["rank"] = i + 1

    # ---- 6. write results ------------------------------------------------- #
    results = {
        "run_id": run_id,
        # The criterion this run ranked and refined by, recorded at the top level
        # so `rerank` and the interface read it rather than assuming the default -
        # a table sorted by a metric the run never used would be a silent lie.
        "metric": metric,
        "identity": identity.describe(spec["identity_kind"]),
        "metric_label": workflows.METRICS[metric]["label"],
        "metric_lower_is_better": workflows.METRICS[metric]["lower_is_better"],
        "metric_note": (
            "R2 is reported for every model whatever this is. Within one "
            "workflow the training rows are fixed, so RMSE and R2 rank "
            "identically and select the same descriptors; this criterion "
            "reorders the leaderboard across workflows, and MAE also reorders "
            "within one."),
        "cross_validation": {
            # `folds` is what was chosen from the whole table; each workflow
            # trains on fewer ligands once the hold-out is taken, and
            # `cv_folds` clamps to that, so the count that *ran* is per workflow.
            "folds": folds,
            "requested_folds": spec.get("cv_folds"),
            "repeats": repeats,
            "reason": cv_reason,
            "leave_one_ligand_out": folds >= n_ligands,
            "tuned": False,
            "per_workflow": [{
                "workflow_id": w["workflow_id"],
                "folds": (w.get("cross_validation") or {}).get("folds"),
                "n_train_ligands": (w.get("cross_validation") or {}).get("n_train_ligands"),
                "note": (w.get("cross_validation") or {}).get("note"),
            } for w in wf_records],
            "folds_that_ran": sorted({(w.get("cross_validation") or {}).get("folds")
                                      for w in wf_records} - {None}),
        },
        "session_id": session_id,
        "created_utc": utc_now(),
        "spec": spec,
        "outcome": outcome,
        "dataset": man.data["dataset"],
        # how the cross-validation was grouped, so the interface can warn when
        # rows outnumber ligands rather than leaving the reader to notice
        "grouping": man.data.get("grouping"),
        "prefilter": prefilter_record,
        # What was asked for, split by split, against what came out. Three
        # strategies cannot act on a fraction at all, and the two group-based ones
        # can only aim at it, so a run configured at 80/20 has to be able to show
        # where it actually landed.
        "hold_out": {
            "requested_test_size": spec["test_size"],
            "requested_label": f"{round(100 * (1 - spec['test_size']))}/"
                               f"{round(100 * spec['test_size'])} train/test",
            "per_split": [{
                "workflow_id": w["workflow_id"],
                "strategy": w["split"]["strategy"],
                # the label, not the registry key: "all_train" told a chemist
                # nothing that "No hold-out (cross-validation only)" does not
                "label": workflows.SPLITS[w["split"]["strategy"]]["label"],
                "honours_test_size": w["split"].get("honours_test_size"),
                "requested": w["split"].get("requested_test_size"),
                "achieved": w["split"].get("achieved_test_fraction"),
                "n_train": w["split"].get("n_train"),
                "n_test": w["split"].get("n_test"),
                "note": w["split"].get("test_size_note"),
                "reason": w["split"].get("test_size_reason"),
                "reason": w["split"].get("test_size_reason"),
                "reason": w["split"].get("test_size_reason"),
                "reason": w["split"].get("test_size_reason"),
            } for w in wf_records],
        },
        # Every recipe here scales except "No preprocessing", and the run refuses
        # to pair that one with a model whose penalty, distance or kernel would be
        # computed on raw values. Recorded so a reader need not infer it.
        "scaling": {
            "recipes": {k: workflows.recipe_scales(k)
                        for k in sorted({w["preprocessing"] for w in spec["workflows"]})},
            "models_needing_it": modeling.unscaled_models(spec["models"]),
            "note": "Scaling is fitted on each fold's training rows only, never on "
                    "the whole table.",
        },
        # which models were carried forward, and on what basis
        "keeping": keeping,
        "cobra_scope": {
            "enabled": bool(spec.get("cobra")),
            "n_requested": raw_n_cobra,
            "n_kept": len(finals),
            "n_run": sum(1 for f in finals if f.get("cobra")),
            "cycles": int(spec.get("cobra_cycles", 200)),
            "reason": (
                "off for this run" if not spec.get("cobra")
                else f"every one of the {len(finals)} kept models"
                if n_cobra is None
                else "none eagerly - run it per model from the results table, "
                     "which is where it earns its cost"
                if n_cobra == 0
                else f"the best {n_cobra} of {len(finals)} kept models, as asked"),
            "on_demand": "POST /api/runs/{run_id}/cobra",
        },
        "validation_scope": {
            "enabled": bool(spec.get("validate")),
            "n_requested": int(spec.get("n_validated", 5)),
            "n_kept": len(finals),
            "n_tested": sum(1 for f in finals if f.get("y_randomisation")),
            "n_tested_on_demand": 0,
            "n_permutations": int(spec.get("n_permutations", 50)),
            "reason": ("off for this run" if not spec.get("validate")
                       else f"the best {min(len(finals), int(spec.get('n_validated', 5)))} "
                            f"of {len(finals)} kept models; the rest are 'untested', "
                            f"which is not the same as passing"),
            "on_demand": "POST /api/runs/{run_id}/validate",
        },
        "feature_provenance": feat_record,
        "workflows": wf_records,
        "n_candidates": len(candidates),
        "leaderboard": [{
            "candidate_id": c["candidate_id"], "model": c["model"],
            "model_label": c["model_label"], "workflow_id": c["workflow_id"],
            "workflow_label": c["workflow_label"], "hyperparameters": c["hyperparameters"],
            "n_features": c["n_features"], "cv_r2": c.get("cv_r2"),
            "test_r2": c.get("test_r2"), "from_cache": c.get("from_cache"),
        } for c in ranked[:200]],
        "models": finals,
        "cache": cache.stats(),
    }
    (run_dir / "results.json").write_text(json.dumps(to_jsonable(results), indent=2), encoding="utf-8")
    man.set("summary", {
        "n_candidates": len(candidates), "n_kept": len(finals),
        "best_cv_r2": finals[0].get("cv_r2") if finals else None,
        "best_verdict": finals[0]["validity"]["verdict"] if finals else None,
    })
    return results


# --------------------------------------------------------------------------- #
# rebuilding a scored model from a finished run
# --------------------------------------------------------------------------- #
def rebuild_model_matrix(run_id: str, candidate_id: str) -> dict:
    """Reconstruct the exact matrix one kept model was scored on.

    Needed by two callers - saving a model, and running the COBRA battery on
    demand afterwards - and it has to be the *same* reconstruction for both, in
    the same order the run used:

        1. the first pass over the whole descriptor table, if the run used one
        2. the recipe, fitted on **this workflow's training rows only**
        3. the near-duplicates the recipe pruned, put back on the training-row
           scale via `transform_extra`

    Step 3 is not optional: a refined model's feature list can name a descriptor
    that refinement swapped back in, and indexing the un-augmented matrix by that
    list is a KeyError. Getting any of this wrong does not fail loudly - it
    silently produces a *different* model from the one the leaderboard scored,
    which is why it lives in one place rather than two.
    """
    run_dir = RUNS_DIR / run_id
    results = load_results(run_id)
    model = next((m for m in results["models"]
                  if m["candidate_id"] == candidate_id), None)
    if model is None:
        raise KeyError(f"Model {candidate_id} is not among the kept models "
                       f"of {run_id}")
    wf = next(w for w in results["workflows"]
              if w["workflow_id"] == model["workflow_id"])

    X = pd.read_csv(run_dir / "artifacts" / "descriptor_matrix.csv", encoding="utf-8")
    table = pd.read_csv(run_dir / "artifacts" / "modelling_table.csv", encoding="utf-8")
    y = table[results["outcome"]].to_numpy(float)
    Xd_full = X.drop(columns=["ligand_smiles"])
    tr = np.array(wf["split"]["train_index"], int)
    te = np.array(wf["split"]["test_index"], int)

    Xd = Xd_full
    pf = results.get("prefilter")
    if pf and pf.get("kept_columns"):
        Xd = Xd_full[[c for c in pf["kept_columns"] if c in Xd_full.columns]]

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

    # `Xp` above carries only the twins *this model's* feature list names, which is
    # right for anything that indexes by that list (COBRA, saving). It is wrong for
    # the permutation test, which re-runs the whole selector over the full column
    # space on every shuffle: a narrower pool than the observed model had gives the
    # null less room and so an optimistically small p-value. `Xp_aug` is the pool
    # the eager run used - every pruned twin - rebuilt from the twin maps that are
    # persisted in results.json.
    twin_map = {**((results.get("prefilter") or {}).get("twin_of") or {}),
                **((wf.get("preprocessing") or {}).get("twin_of") or {})}
    dropped_twins = sorted(set(twin_map) - set(Xp.columns))
    dropped_twins = [c for c in dropped_twins if c in Xd_full.columns]
    Xp_aug = (pd.concat([Xp, pre.transform_extra(Xd_full, dropped_twins)], axis=1)
              if dropped_twins else Xp)

    return {"results": results, "model": model, "workflow": wf,
            "Xp": Xp, "Xp_aug": Xp_aug, "Xd_full": Xd_full, "preprocessor": pre,
            "y": y, "train_index": tr, "test_index": te,
            "ligand_key": table["ligand_smiles"].astype(str).to_numpy(),
            "outcome": results["outcome"]}


# Both on-demand paths read `results.json`, change one model, and write the whole
# file back. Two overlapping requests would lose one result, and the validation
# path is worse because it also rewrites `rank` on every row. One lock per run,
# which is enough for a single-process server and honest about the assumption.
_RUN_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _run_lock(run_id: str) -> threading.Lock:
    with _LOCKS_GUARD:
        return _RUN_LOCKS.setdefault(run_id, threading.Lock())


def rerank(results: dict) -> list[dict]:
    """Re-sort the kept models and reassign `rank`, exactly as the run did.

    `rank` is verdict first, cross-validated R2 second, so one model gaining a
    p-value can move every other row - an "untested" model becoming a "pass" is
    promoted above every pass with a lower score. Re-running the run's own key is
    the only way the numbering stays meaningful afterwards.
    """
    models = results.get("models") or []
    # The run's own metric, read back off the results rather than assumed: an
    # on-demand validation must not re-sort the table by a criterion the run
    # never ranked with.
    metric = str((results.get("keeping") or {}).get("metric")
                 or results.get("metric") or workflows.DEFAULT_METRIC)
    if metric not in _METRIC_FIELD:
        metric = workflows.DEFAULT_METRIC
    models.sort(key=lambda c: (
        VERDICT_ORDER.get((c.get("validity") or {}).get("verdict"), 4),
        _score(c, metric)))
    for i, m in enumerate(models):
        m["rank"] = i + 1
    return models


def cobra_on_demand(run_id: str, candidate_id: str, cycles: int | None = None,
                    cycle_repeats: int | None = None) -> dict:
    """Run the COBRA battery for one kept model after the run has finished.

    Written back into `results.json` so it survives a page reload and so the
    number can be found again later, and recorded in the manifest as its own step:
    a statistic that appears in the interface with no trace of how it was produced
    is exactly what this project's provenance rules exist to prevent.
    """
    built = rebuild_model_matrix(run_id, candidate_id)
    results, model = built["results"], built["model"]
    spec = results.get("spec") or {}
    tr = built["train_index"]
    n_cycles = int(cycles if cycles is not None else spec.get("cobra_cycles", 200))
    repeats = int(cycle_repeats if cycle_repeats is not None
                  else spec.get("cobra_cycle_repeats", 50))

    run_dir = RUNS_DIR / run_id
    # Appended to the run's own manifest, not written to a new one: this is the
    # same run being asked a further question, and the manifest is append-only by
    # design. `finish` is deliberately not called again - the run finished when it
    # finished, and re-stamping that time would misdate it.
    man = Manifest.load(run_dir)
    with man.step("cobra_battery_on_demand", candidate=candidate_id,
                  cycles=n_cycles, cycle_repeats=repeats,
                  requested_utc=utc_now()) as st:
        battery = cobra.battery(
            model["model"], model["hyperparameters"],
            built["Xp"].iloc[tr][model["features"]], built["y"][tr],
            groups=built["ligand_key"][tr], seed=int(spec.get("seed", 0)),
            n_cycles=n_cycles, cycle_repeats=repeats,
            objective=ingest.objective_for(built["outcome"]))
        battery["ran_on"] = "demand"
        battery["requested_utc"] = utc_now()
        st.outputs = dict(battery["pcs"])

    with _run_lock(run_id):
        # re-read under the lock, so a concurrent validation's rank changes are
        # not overwritten by the copy this call loaded before it started
        results = load_results(run_id)
        for m in results["models"]:
            if m["candidate_id"] == candidate_id:
                m["cobra"] = battery
        scope = results.setdefault("cobra_scope", {})
        scope["n_run"] = sum(1 for m in results["models"] if m.get("cobra"))
        scope["n_run_on_demand"] = sum(
            1 for m in results["models"]
            if (m.get("cobra") or {}).get("ran_on") == "demand")
        (run_dir / "results.json").write_text(
            json.dumps(to_jsonable(results), indent=2))
    return battery


def adopt_descriptor_swap(run_id: str, candidate_id: str,
                          replacements: dict[str, str],
                          n_permutations: int | None = None,
                          n_combinations_scored: int | None = None) -> dict:
    """Re-run one kept model with several descriptors replaced, as a model of
    its own, and add it to the run's leaderboard.

    This is the escape hatch `alternatives.py` points at. That module scores
    swaps and deliberately adopts none of them, because reading the best of
    twenty scored swaps is a search and its maximum is biased upward. Its own
    advice is that **a swap worth adopting should be re-run as a model in its
    own right and judged on the hold-out and the permutation test** - which is
    what this does, rather than copying the exploratory score onto the board.

    What makes the new row a real model and not a promoted table cell:

    * it is cross-validated on the run's own folds, repeats and seed, with the
      descriptors fixed (`prepare=None`) - the protocol a refined model is
      scored under, so the number sits beside the others meaningfully;
    * it gets its own y-randomisation, run with the `manual` selector, so the
      null holds the feature set fixed and measures *this model* rather than a
      search that did not happen;
    * it is assessed by `validity.assess` and reranked with everything else.

    What it cannot undo, and therefore records instead: the descriptors were
    chosen by looking at cross-validated scores, so **this model's own CV figure
    is post-selection** in exactly the way `refinement.cv_r2_after` is. The
    permutation test above is the right test for a fixed hypothesis and is not a
    test of the choosing. `adopted_swap` carries that on the model, the card
    states it, and `cv_r2_is_optimised` makes the leaderboard mark it.
    """
    ctx = alternatives.scoring_context(run_id, candidate_id)
    pairs = alternatives._resolve_replacements(ctx, replacements)
    results, model, wf = ctx["results"], ctx["model"], ctx["workflow"]
    feats = ctx["features"]
    new_feats = [replacements.get(f, f) for f in feats]
    spec = ctx["spec"]
    tr, te = ctx["train_index"], ctx["test_index"]
    pool, pool_tr = ctx["pool"], ctx["pool_tr"]

    # The same descriptors, model and settings already on the board are the same
    # model - adding it twice would put two identical rows in the table and make
    # the second look like corroboration of the first.
    twin = next((m for m in results["models"]
                 if m["workflow_id"] == model["workflow_id"]
                 and m["model"] == model["model"]
                 and (m.get("hyperparameters") or {}) == (model.get("hyperparameters") or {})
                 and list(m.get("features") or []) == new_feats), None)
    if twin is not None:
        raise ValueError(
            f"This combination is already model #{twin.get('rank')} of this run "
            f"({twin['candidate_id']}), with the same settings and the same "
            f"descriptors. There is nothing to add.")

    n_perm = int(n_permutations if n_permutations is not None
                 else spec.get("n_permutations", 50))
    run_dir = RUNS_DIR / run_id
    man = Manifest.load(run_dir)

    with man.step("adopt_descriptor_swap", parent_candidate=candidate_id,
                  replacements=[{"out": d["out"], "in": d["in"]} for d in pairs],
                  n_permutations=n_perm, requested_utc=utc_now()) as st:
        st.inputs = {"parent_features": feats, "features": new_feats}
        out = modeling.evaluate(
            model["model"], model["hyperparameters"],
            pool_tr[new_feats], ctx["ytr"],
            pool.iloc[te][new_feats] if len(te) else None, ctx["yte"],
            ctx["folds"], ctx["seed"], ctx["groups_cv"], None,
            n_repeats=ctx["repeats"])

        # `manual`: the descriptors are given, so selection returns them whatever
        # the shuffled outcome is and the null measures the fixed model. Redoing
        # a selection this model never performed would compare it with a search
        # that did not happen, and quietly make the p-value mean something else.
        rand = validity.y_randomisation(
            model["model"], model["hyperparameters"], pool_tr, ctx["ytr"],
            "manual", {"features": new_feats}, n_perm, ctx["folds"], ctx["seed"],
            max_descriptors=spec.get("max_descriptors"),
            groups=ctx["groups_cv"])
        rand["ran_on"] = "demand"
        rand["requested_utc"] = utc_now()
        rand["selection_redone_each_cycle"] = False
        rand["note"] = (
            "The descriptors were fixed by hand, so the null holds them fixed "
            "too and measures this model rather than a selection search. It "
            "does not test the choosing: the combination was picked by reading "
            "cross-validated scores, and no permutation test can give that back.")
        st.outputs = {"cv_r2": out.get("cv_r2"), "test_r2": out.get("test_r2"),
                      "p_value": rand.get("p_value")}

    out.update({
        "workflow_id": model["workflow_id"],
        "workflow_label": model.get("workflow_label"),
        "workflow_spec": model.get("workflow_spec"),
        "from_cache": False,
        "cache_key": None,
        "candidate_id": content_hash({"adopted_from": candidate_id,
                                      "features": new_feats,
                                      "model": model["model"],
                                      "hp": model.get("hyperparameters") or {}}),
        # There was no swap search for this model - its descriptors arrived
        # already chosen - so saying refinement was "disabled" would be the
        # wrong reason for the right value.
        "refinement": {"performed": False,
                       "reason": "the descriptors were set by hand after the run"},
        # The leaderboard's `*`: this CV figure is the value of a combination
        # that was chosen by its cross-validated score, which is the same
        # winner's curse the refined models carry.
        "cv_r2_is_optimised": True,
        "y_randomisation": rand,
        "cobra": None,
        "adopted_swap": {
            "parent_candidate_id": candidate_id,
            "parent_rank": model.get("rank"),
            "parent_cv_r2": model.get("cv_r2"),
            "parent_features": feats,
            "replacements": pairs,
            "n_replaced": len(pairs),
            "n_combinations_scored": n_combinations_scored,
            "adopted_utc": utc_now(),
            "how": ("chosen by hand from the alternatives table after the run "
                    "finished, then re-fitted and re-tested as a model of its own"),
            "caveat": (
                "This model's descriptors were picked by reading cross-validated "
                "scores, so its own cross-validated figure is post-selection and "
                "is biased upward in the way a refined model's is. The hold-out "
                "is an independent check of it only if the hold-out column was "
                "not what you chose by."),
        },
    })
    out["validity"] = validity.assess(out, spec.get("thresholds") or {}, rand)

    with _run_lock(run_id):
        results = load_results(run_id)
        results["models"].append(out)
        models = rerank(results)
        scope = results.setdefault("adopted_swaps", {})
        scope["n_adopted"] = sum(1 for m in models if m.get("adopted_swap"))
        scope["on_demand"] = "POST /api/runs/{run_id}/alternatives/adopt"
        vscope = results.setdefault("validation_scope", {})
        vscope.update({
            "n_kept": len(models),
            "n_tested": sum(1 for m in models if m.get("y_randomisation")),
        })
        (run_dir / "results.json").write_text(
            json.dumps(to_jsonable(results), indent=2))
        man.set("summary", {**(man.data.get("summary") or {}),
                            "n_models": len(models),
                            "best_cv_r2": models[0].get("cv_r2") if models else None,
                            "best_verdict": (models[0]["validity"]["verdict"]
                                             if models else None)})
    return {"model": out, "rank": out["rank"],
            "ranks": [{"candidate_id": m["candidate_id"], "rank": m["rank"],
                       "verdict": (m.get("validity") or {}).get("verdict")}
                      for m in models],
            "n_models": len(models)}


def validate_on_demand(run_id: str, candidate_id: str,
                       n_permutations: int | None = None) -> dict:
    """Run the y-randomisation test for one kept model after the run finished.

    `spec["n_validated"]` tests only the first few kept models, so most carry the
    verdict `untested` - which is deliberately not the same as "passed", and is
    ranked below it. This is how to settle one of them without re-running anything.

    Three things here are *not* a mirror of `cobra_on_demand`:

    1. The null searches `Xp_aug`, the full column pool, because the test redoes
       the whole descriptor selection on every shuffle. Handing it `Xp` - which
       carries only the twins this model happens to name - would give the null a
       narrower search than the observed model had, and so an optimistically small
       p-value.
    2. A p-value changes the *verdict*, and `rank` is verdict-first, so every row
       may move. `rerank` re-applies the run's own ordering.
    3. The null can collapse: if every permutation fails, `p_value` is None and the
       verdict stays `untested`. That result is still written, with its note,
       because "ran and could not be scored" is a different fact from "not run".
    """
    built = rebuild_model_matrix(run_id, candidate_id)
    results, model, wf = built["results"], built["model"], built["workflow"]
    spec = results.get("spec") or {}
    tr = built["train_index"]
    n_perm = int(n_permutations if n_permutations is not None
                 else spec.get("n_permutations", 50))
    cv = results.get("cross_validation") or {}
    folds = int(cv.get("folds") or 5)
    seed = int(spec.get("seed", 0))
    # A model adopted from the alternatives table did not perform its
    # workflow's selection - its descriptors were given. Redoing fBIC (or
    # whatever the parent used) on each shuffle would measure a search this
    # model never ran, and would hand back a different p-value from the one it
    # was given when it was adopted.
    if model.get("adopted_swap"):
        sel_method = "manual"
        sel_params = {"features": list(model["features"])}
    else:
        sel_method = wf["spec"]["selection"]
        sel_params = _match_selection_size(
            sel_method, wf["spec"].get("selection_params", {}),
            len(model["features"]))

    run_dir = RUNS_DIR / run_id
    man = Manifest.load(run_dir)
    with man.step("y_randomisation_on_demand", candidate=candidate_id,
                  n_permutations=n_perm, selection=sel_method,
                  selection_params=sel_params, requested_utc=utc_now()) as st:
        rand = validity.y_randomisation(
            model["model"], model["hyperparameters"],
            built["Xp_aug"].iloc[tr], built["y"][tr],
            sel_method, sel_params, n_perm, folds, seed,
            max_descriptors=spec.get("max_descriptors"),
            groups=built["ligand_key"][tr])
        rand["ran_on"] = "demand"
        rand["requested_utc"] = utc_now()
        rand["n_columns_searched"] = int(built["Xp_aug"].shape[1])
        st.outputs = {"p_value": rand.get("p_value"),
                      "null_mean": rand.get("null_mean"),
                      "n_permutations": rand.get("n_permutations"),
                      "n_failed": rand.get("n_failed")}

    with _run_lock(run_id):
        results = load_results(run_id)
        target = next(m for m in results["models"]
                      if m["candidate_id"] == candidate_id)
        target["y_randomisation"] = rand
        target["validity"] = validity.assess(target, spec.get("thresholds") or {},
                                             rand)
        models = rerank(results)
        scope = results.setdefault("validation_scope", {})
        scope.update({
            "n_kept": len(models),
            "n_tested": sum(1 for m in models if m.get("y_randomisation")),
            "n_tested_on_demand": sum(
                1 for m in models
                if (m.get("y_randomisation") or {}).get("ran_on") == "demand"),
            "n_permutations": n_perm,
            "on_demand": "POST /api/runs/{run_id}/validate",
        })
        (run_dir / "results.json").write_text(
            json.dumps(to_jsonable(results), indent=2))
        man.set("summary", {**(man.data.get("summary") or {}),
                            "best_cv_r2": models[0].get("cv_r2") if models else None,
                            "best_verdict": (models[0]["validity"]["verdict"]
                                             if models else None)})
    return {"y_randomisation": rand, "validity": target["validity"],
            "rank": target["rank"],
            "ranks": [{"candidate_id": m["candidate_id"], "rank": m["rank"],
                       "verdict": (m.get("validity") or {}).get("verdict")}
                      for m in models],
            "validation_scope": results["validation_scope"]}


# --------------------------------------------------------------------------- #
def load_results(run_id: str) -> dict:
    p = RUNS_DIR / run_id / "results.json"
    if not p.exists():
        raise FileNotFoundError(f"No results for run {run_id}")
    return json.loads(p.read_text(encoding="utf-8"))


def _labels_for(keys, registry: dict) -> list[str]:
    """Registry keys as the labels the interface shows, de-duplicated, in order.

    The library used to list a run by its id and its outcome, which said nothing
    about what was actually tried. Reading the design back out of the spec is what
    makes two runs comparable at a glance - and it has to go through the same
    registries the Workflows step reads, or the table and the picker will disagree
    about what a strategy is called.
    """
    out: list[str] = []
    for k in keys:
        label = (registry.get(k) or {}).get("label", k)
        if label not in out:
            out.append(label)
    return out


def design_summary(spec: dict) -> dict:
    """What a finished run actually tried, in the words the interface uses."""
    wfs = spec.get("workflows") or []
    cap = spec.get("max_descriptors")
    return {
        "splitting": _labels_for([w.get("split") for w in wfs], workflows.SPLITS),
        "preprocessing": _labels_for([w.get("preprocessing") for w in wfs],
                                     workflows.PREPROCESSING),
        "selection": _labels_for([w.get("selection") for w in wfs],
                                 workflows.SELECTORS),
        "models": _labels_for(spec.get("models") or [], modeling.MODELS),
        "n_workflows": len(wfs),
        # "auto" rather than a number, because that is what it means: one
        # descriptor per three training rows, decided from the data.
        "max_descriptors": ("auto" if cap in (None, "")
                            else str(int(cap))),
        "hold_out": _hold_out_label(spec.get("test_size")),
    }


def _hold_out_label(test_size) -> str:
    """"80/20", as a chemist would say it, from the fraction held out."""
    frac = workflows.clean_test_size(test_size)
    if frac == 0:
        return "100/0 (no hold-out)"
    return f"{round(100 * (1 - frac))}/{round(100 * frac)}"


def list_runs() -> list[dict]:
    out = []
    for d in sorted(RUNS_DIR.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        man_p, prog_p = d / "manifest.json", d / "progress.json"
        if not man_p.exists():
            continue
        try:
            man = json.loads(man_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        prog = json.loads(prog_p.read_text(encoding="utf-8")) if prog_p.exists() else {}
        summary = man.get("summary", {})
        spec = man.get("spec") or {}
        out.append({
            "run_id": man.get("run_id", d.name),
            # Runs from before naming existed have none; the interface falls back
            # to the id rather than showing an empty cell.
            "project_name": spec.get("project_name") or None,
            "created_utc": man.get("created_utc"),
            "status": man.get("status"),
            "outcome": spec.get("outcome"),
            "feature_sets": spec.get("feature_sets"),
            "design": design_summary(spec),
            "n_steps": len(man.get("steps", [])),
            "progress": prog,
            # Which data this run came from. `session_id` was already in the
            # manifest's spec and simply not surfaced; `table_hash` is the hash of
            # the *modelling subset*, so it collapses across re-uploads of one file
            # and differs when the outcome or the row filter differ - which is the
            # honest marker of "these models are mutually comparable".
            "session_id": spec.get("session_id"),
            # The code that produced it. `git_commit` alone is not enough: two
            # runs under one commit can differ by an uncommitted edit, and the
            # per-file hashes in `source_hash` are what catch that.
            "code_version": {
                "source_hash": (man.get("code_version") or {}).get("source_hash"),
                "git_commit": (man.get("code_version") or {}).get("git_commit"),
            },
            "table_hash": (man.get("dataset") or {}).get("table_hash"),
            "n_rows": (man.get("dataset") or {}).get("n_rows"),
            "n_ligands": (man.get("dataset") or {}).get("n_ligands"),
            **summary,
        })
    return out
