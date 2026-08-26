"""Train/test splits, all of them grouped by ligand.

Every split here partitions *ligands*, never rows. If one ligand occupies
several rows — two pooled reactions, or replicate measurements — those rows move
together. Splitting rows instead puts a ligand's descriptors on both sides, and
the test score then measures interpolation among ligands the model has already
seen rather than prediction for new ones. The BUNNY SI avoids this by splitting
70/30 on ligands for Case Study II; this module makes that the only option.

Strategies, and what each one asks:

    y_equidistant   the paper's default: spread the hold-out evenly over the
                    outcome range, so low, middle and high are all tested
    kennard_stone   maximally spread in descriptor space
    random          the baseline everyone reports
    leave_one_ligand_out   one ligand at a time; n folds
    leave_one_class_out    a whole chelate family held out — can the model
                    reach BiOx from PyOx?
    leave_one_substituent_out   a whole substituent class held out

The last three return several folds, because pooling predictions across all
held-out sets is how the SI computes an honest Q².
"""
from __future__ import annotations

import numpy as np

STRATEGIES = {
    "y_equidistant": {
        "label": "Spread evenly over the outcome range",
        "description": "The BUNNY default. Ligands are ordered by outcome and "
                       "the hold-out taken at even intervals, so the test set "
                       "covers low, middle and high selectivity.",
        "folds": 1, "default": True,
    },
    "kennard_stone": {
        "label": "Kennard-Stone (spread in descriptor space)",
        "description": "Training set chosen to be maximally spread in "
                       "descriptor space; the remainder is held out.",
        "folds": 1, "default": True,
    },
    "random": {
        "label": "Random hold-out",
        "description": "The usual baseline. Report it alongside the others, "
                       "since agreement between splits is itself evidence.",
        "folds": 1, "default": True,
    },
    "leave_one_ligand_out": {
        "label": "Leave one ligand out",
        "description": "Every ligand is predicted once by a model that never "
                       "saw it. Pool the predictions for an honest Q².",
        "folds": None, "default": False,
    },
    "leave_one_class_out": {
        "label": "Leave one ligand class out",
        "description": "Hold out an entire chelate family (BiOx, PyOx, bpy…). "
                       "The extrapolation question a chemist actually asks, and "
                       "the one Bemis-Murcko scaffolds cannot pose for these "
                       "ligands.",
        "folds": None, "default": False, "needs": "class",
    },
    "leave_one_substituent_out": {
        "label": "Leave one substituent class out",
        "description": "Hold out every ligand bearing a given substituent α to "
                       "the nitrogen of the chiral moiety (Ph, iPr, Cy, Me, Bn).",
        "folds": None, "default": False, "needs": "substituent",
    },
}


def _ligand_order(groups: list[str]) -> list[str]:
    return list(dict.fromkeys(groups))


def _group_values(groups: list[str], y: np.ndarray) -> dict[str, float]:
    """One outcome per ligand, averaged over its rows."""
    out = {}
    for g in _ligand_order(groups):
        vals = [y[i] for i, gg in enumerate(groups) if gg == g and np.isfinite(y[i])]
        out[g] = float(np.mean(vals)) if vals else float("nan")
    return out


def _rows_for(groups: list[str], chosen: set[str]) -> np.ndarray:
    return np.array([i for i, g in enumerate(groups) if g in chosen], dtype=int)


def _fold(groups, train_ligands, test_ligands, strategy, extra=None) -> dict:
    tr = _rows_for(groups, set(train_ligands))
    te = _rows_for(groups, set(test_ligands))
    overlap = set(train_ligands) & set(test_ligands)
    if overlap:                                   # must never happen
        raise AssertionError(f"ligand(s) in both sides of the split: {overlap}")
    return {
        "strategy": strategy,
        "train_index": tr.tolist(), "test_index": te.tolist(),
        "train_ligands": sorted(train_ligands), "test_ligands": sorted(test_ligands),
        "n_train_rows": int(len(tr)), "n_test_rows": int(len(te)),
        "n_train_ligands": len(set(train_ligands)),
        "n_test_ligands": len(set(test_ligands)),
        **(extra or {}),
    }


# --------------------------------------------------------------------------- #
def y_equidistant(groups, y, test_size=0.3, **_) -> list[dict]:
    """Order ligands by outcome, take every k-th one for the hold-out."""
    vals = _group_values(groups, np.asarray(y, float))
    ligs = [g for g in sorted(vals, key=lambda g: vals[g]) if np.isfinite(vals[g])]
    n_test = max(1, int(round(test_size * len(ligs))))
    step = len(ligs) / n_test
    # offset by half a step so the extremes are not always held out
    picks = {ligs[min(len(ligs) - 1, int(round(i * step + step / 2)))]
             for i in range(n_test)}
    return [_fold(groups, [g for g in ligs if g not in picks], picks,
                  "y_equidistant", {"requested_test_size": test_size})]


def kennard_stone(groups, y, X=None, test_size=0.3, **_) -> list[dict]:
    """Greedily grow the training set to be maximally spread, hold out the rest."""
    ligs = _ligand_order(groups)
    if X is None:
        return random_split(groups, y, test_size=test_size)
    A = np.asarray(X, float)
    # one row per ligand, averaged, then standardised
    M = np.vstack([np.nanmean(A[[i for i, g in enumerate(groups) if g == lg]], axis=0)
                   for lg in ligs])
    M = np.nan_to_num(M)
    sd = M.std(0)
    M = (M - M.mean(0)) / np.where(sd < 1e-12, 1.0, sd)

    n_train = max(2, len(ligs) - max(1, int(round(test_size * len(ligs)))))
    d = ((M[:, None, :] - M[None, :, :]) ** 2).sum(-1)
    i, j = np.unravel_index(np.argmax(d), d.shape)
    chosen = [i, j]
    while len(chosen) < n_train:
        rest = [k for k in range(len(ligs)) if k not in chosen]
        # pick the candidate whose nearest chosen neighbour is furthest away
        chosen.append(max(rest, key=lambda k: d[k, chosen].min()))
    train = {ligs[k] for k in chosen}
    return [_fold(groups, train, [g for g in ligs if g not in train],
                  "kennard_stone", {"requested_test_size": test_size})]


def random_split(groups, y=None, test_size=0.3, seed=0, **_) -> list[dict]:
    ligs = _ligand_order(groups)
    rng = np.random.default_rng(seed)
    # back to plain str: numpy scalar types leak into the manifest otherwise
    perm = [str(g) for g in rng.permutation(ligs)]
    cut = max(1, int(round(test_size * len(ligs))))
    return [_fold(groups, perm[cut:], perm[:cut], "random",
                  {"seed": seed, "requested_test_size": test_size})]


def leave_one_ligand_out(groups, y=None, **_) -> list[dict]:
    ligs = _ligand_order(groups)
    return [_fold(groups, [g for g in ligs if g != held], [held],
                  "leave_one_ligand_out", {"held_out": held}) for held in ligs]


def _leave_one_label_out(groups, labels: dict, strategy: str) -> list[dict]:
    """Shared by class- and substituent-based hold-out."""
    ligs = _ligand_order(groups)
    missing = [g for g in ligs if not labels.get(g)]
    if missing:
        raise ValueError(
            f"{len(missing)} ligand(s) have no {strategy.split('_')[2]} label, "
            f"so this split cannot be built: {missing[:6]}")
    folds = []
    for label in sorted({labels[g] for g in ligs}):
        held = [g for g in ligs if labels[g] == label]
        train = [g for g in ligs if labels[g] != label]
        if not train:
            continue          # a single label covers everything: nothing to learn from
        folds.append(_fold(groups, train, held, strategy,
                           {"held_out_label": label,
                            "n_labels": len({labels[g] for g in ligs})}))
    return folds


def leave_one_class_out(groups, y=None, classes=None, **_) -> list[dict]:
    return _leave_one_label_out(groups, classes or {}, "leave_one_class_out")


def leave_one_substituent_out(groups, y=None, substituents=None, **_) -> list[dict]:
    return _leave_one_label_out(groups, substituents or {},
                                "leave_one_substituent_out")


BUILDERS = {
    "y_equidistant": y_equidistant,
    "kennard_stone": kennard_stone,
    "random": random_split,
    "leave_one_ligand_out": leave_one_ligand_out,
    "leave_one_class_out": leave_one_class_out,
    "leave_one_substituent_out": leave_one_substituent_out,
}


def build(strategy: str, groups, y, **kwargs) -> list[dict]:
    """One or more folds for the named strategy. Always grouped by ligand."""
    if strategy not in BUILDERS:
        raise ValueError(f"unknown split '{strategy}'; "
                         f"available: {', '.join(sorted(BUILDERS))}")
    folds = BUILDERS[strategy](groups, y, **kwargs)
    for f in folds:                       # the invariant this module exists for
        assert not (set(f["train_ligands"]) & set(f["test_ligands"]))
    return folds


def pooled_predictions(folds: list[dict], predict_fold) -> dict:
    """Q² over every held-out row, the way SI §6.4 computes it.

    `predict_fold(fold)` should return (row_indices, y_true, y_pred) for that
    fold's test set. Pooling across folds — rather than averaging per-fold R² —
    is what makes leave-one-out style splits comparable with a single hold-out.
    """
    idx, truth, pred = [], [], []
    for f in folds:
        i, t, p = predict_fold(f)
        idx += list(i)
        truth += list(t)
        pred += list(p)
    t = np.asarray(truth, float)
    p = np.asarray(pred, float)
    ok = np.isfinite(t) & np.isfinite(p)
    t, p = t[ok], p[ok]
    if len(t) < 2:
        return {"n": int(len(t)), "q2": None, "mae": None}
    sse = float(((t - p) ** 2).sum())
    sst = float(((t - t.mean()) ** 2).sum())
    return {
        "n": int(len(t)),
        "n_folds": len(folds),
        "q2": round(1.0 - sse / sst, 4) if sst > 1e-12 else None,
        "mae": round(float(np.abs(t - p).mean()), 4),
        "rmse": round(float(np.sqrt(sse / len(t))), 4),
        "note": "pooled over every held-out row, not averaged per fold",
    }


def catalog() -> list[dict]:
    return [{"key": k, **v} for k, v in STRATEGIES.items()]
