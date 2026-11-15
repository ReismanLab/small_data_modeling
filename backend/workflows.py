"""The three user-facing choices: how to split, how to preprocess, how to select.

Each choice is an entry in a registry dict. The GUI reads the registry and
draws itself, so adding a new strategy here makes it appear in the interface
with no front-end change.

Everything is fit on training data only and returns a record of what it did,
so a fitted workflow can be replayed exactly.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import identity, chem

# =========================================================================== #
# 1. splitting
# =========================================================================== #
SPLITS: dict[str, dict] = {
    "random": {
        "label": "Random hold-out",
        "description": "Shuffle and keep a fraction aside. The usual baseline.",
        "default": True,
        "honours_test_size": True,
        "params": {"test_size": 0.2, "seed": 0},
    },
    "y_equidistant": {
        "label": "Spread evenly over the outcome range (y-equidistant)",
        "description": "The BUNNY default (SI 6.1.2). Rows are ordered by "
                       "outcome and every k-th one held out, so the test set "
                       "covers low, middle and high selectivity exactly evenly. "
                       "Deterministic - the seed only shifts where the count "
                       "starts.",
        "default": True,
        "honours_test_size": True,
        "params": {"test_size": 0.2, "seed": 0},
    },
    # Kept because past runs name it, and because it is a reasonable split - but
    # it is *not* the paper's. It bins ligands and then picks at random inside
    # each bin, so coverage of the range is approximate and the result moves with
    # the seed. y_equidistant orders and counts, which is exact.
    "stratified_outcome": {
        "label": "Binned by outcome, random within each bin",
        "description": "Bins rows by outcome and samples inside each bin, so "
                       "low and high performers appear in both sets - but not at "
                       "even intervals. Prefer y-equidistant, which is the "
                       "published procedure.",
        "default": False,
        "honours_test_size": True,
        "params": {"test_size": 0.2, "seed": 0, "n_bins": 4},
    },
    "scaffold": {
        # Needs a structure; refused under a name key rather than silently
        # degenerating into one group per ligand.
        "needs_identity": "smiles",
        "label": "Scaffold split (hardest)",
        "description": "Test molecules share no Bemis-Murcko scaffold with training "
                       "ligands. Measures extrapolation to new ligand families.",
        "default": False,
        # Whole scaffolds move together, so the fraction is a target the group
        # sizes may not hit; the record reports what was achieved.
        "honours_test_size": "approximate",
        "test_size_note": "whole scaffolds move together",
        "params": {"test_size": 0.2, "seed": 0},
    },
    "kennard_stone": {
        "label": "Kennard-Stone (training set maximally spread)",
        "description": "Grow the training set by always adding the molecule "
                       "furthest from everything already in it, and hold out the "
                       "rest. The training set then covers the descriptor space as "
                       "evenly as the data allow, and the hold-out sits *inside* "
                       "it - so this measures interpolation among the ligands you "
                       "have, not extrapolation to new families. Deterministic: "
                       "there is no seed, and it gives the same split every time.",
        "default": False,
        # It picks a target number of molecules, and their row counts follow, so
        # the fraction is honoured in molecules and approximated in rows.
        "honours_test_size": "approximate",
        "test_size_note": ("it picks a target number of molecules, and their "
                           "measurement counts follow"),
        "params": {"test_size": 0.2},
    },
    "cluster": {
        "label": "Descriptor-space clusters",
        "description": "Cluster rows on descriptors, hold out whole clusters.",
        "default": False,
        "honours_test_size": "approximate",
        "test_size_note": "whole clusters move together",
        "params": {"test_size": 0.2, "seed": 0, "n_clusters": 5},
    },
    "leave_group_out": {
        "label": "Leave a group out",
        "description": "Hold out all rows sharing a value of a chosen column "
                       "(e.g. experiment batch or paper).",
        "default": False,
        # The held-out value decides the size. Asking for 20% here would be a
        # request the split has no way to honour, so it is not offered one.
        "honours_test_size": False,
        "test_size_note": "the held-out group decides the size",
        "params": {"group_column": "", "held_out_value": ""},
    },
    "all_train": {
        "label": "No hold-out (cross-validation only)",
        "description": "Use every row for training and judge by cross-validation. "
                       "For very small datasets.",
        "default": False,
        "honours_test_size": False,
        "test_size_note": "there is no hold-out at all",
        "params": {},
    },
}


# The hold-out fraction is one decision, taken once, and applied to every split
# that can act on it. Three of them cannot: `leave_group_out` has its size decided
# by the held-out group, `all_train` has no hold-out, and the two group-based
# splits move whole scaffolds or clusters and so can only aim at the fraction.
# Every one of those cases has to be *recorded*, because a run configured at 80/20
# that quietly held out 35% is a run whose test score is not the one you asked for.
DEFAULT_TEST_SIZE = 0.2
MIN_TEST_SIZE = 0.05
MAX_TEST_SIZE = 0.5


def honours_test_size(strategy: str) -> bool | str:
    """True, "approximate", or False - see the note above."""
    return SPLITS[strategy].get("honours_test_size", True)


def apply_test_size(strategy: str, params: dict, test_size: float | None) -> dict:
    """Put the run's hold-out fraction into one split's parameters.

    A split that cannot follow it is left alone rather than given a number it
    would ignore: a parameter recorded but not acted on is worse than an absent
    one, because the manifest then says 0.2 for a split that held out a third.
    """
    out = dict(params or {})
    if test_size is None or honours_test_size(strategy) is False:
        return out
    out.setdefault("test_size", float(test_size))
    return out


NO_HOLD_OUT = 0.0


def clean_test_size(value, fallback: float = DEFAULT_TEST_SIZE) -> float:
    """Read a hold-out fraction, refusing sizes that make a test meaningless.

    **Zero is legal and means exactly zero** - 100/0, every molecule used for
    training and the judgement left to cross-validation. It used to fall outside
    the bounds and be silently rewritten to 0.2, so a request for no hold-out
    became an 80/20 one with no record of the substitution.

    Anything else outside 0.05-0.5 still falls back: a hold-out of 90% leaves two
    training rows, and one of 1% holds out nothing but rounds up to a single
    molecule, which is a Q² over one point.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return float(fallback)
    if v == 0:
        return NO_HOLD_OUT
    if not (MIN_TEST_SIZE <= v <= MAX_TEST_SIZE):
        return float(fallback)
    return round(v, 4)


def _bin_labels(y: np.ndarray, n_bins: int) -> np.ndarray:
    qs = np.quantile(y, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.searchsorted(qs, y, side="right")


def ligand_groups(table: pd.DataFrame) -> dict[str, list[int]]:
    """Row indices per ligand, keyed on the identity column.

    Invariant 1 - a ligand moves as a unit - can only be honoured if every split
    knows which rows belong to the same ligand. When replicates are averaged this
    is one row per group and grouping is a no-op; when they are kept separately,
    or two reactions are pooled, it is the difference between a real score and an
    inflated one.
    """
    col = ("ligand_smiles" if "ligand_smiles" in table.columns
           else "ligand_input" if "ligand_input" in table.columns
           else table.columns[0])
    out: dict[str, list[int]] = {}
    for i, key in enumerate(table[col].astype(str)):
        out.setdefault(key, []).append(i)
    return out


def check_grouping(train_idx, test_idx, table: pd.DataFrame) -> dict:
    """Did this split actually keep every ligand on one side?

    Invariant 1 used to be *asserted* rather than checked: five of the seven
    strategies wrote `grouped_by_ligand = True` as a literal, so the flag said
    what the code intended rather than what it did, and the interface's own
    warning - which fires on `grouped_by_ligand is False` - could never appear.
    A ligand on both sides means the hold-out is partly a memory test, since the
    two rows carry identical descriptors, and it inflates the score invisibly.
    This computes the intersection and reports it.
    """
    by_ligand = ligand_groups(table)
    tr, te = set(int(i) for i in train_idx), set(int(i) for i in test_idx)
    shared = sorted(k for k, rows in by_ligand.items()
                    if tr.intersection(rows) and te.intersection(rows))
    return {"grouped_by_ligand": not shared,
            "n_ligands": len(by_ligand),
            "ligands_on_both_sides": shared,
            "n_ligands_on_both_sides": len(shared)}


def kennard_stone_order(M: np.ndarray) -> list[int]:
    """Molecules ordered by Kennard-Stone: the maximin greedy walk.

    Start from the two furthest-apart molecules, then repeatedly add the one whose
    *nearest* already-chosen neighbour is *furthest* away. The prefix of any length
    is therefore a maximally spread subset, which is what makes one function serve
    every hold-out fraction.

    `M` must already be standardised. Kennard-Stone is a Euclidean-distance method,
    so on raw descriptors the column measured in the largest units decides the
    answer on its own - the same reason ridge, kNN and a Gaussian process are marked
    `needs_scaling` in `modeling.MODELS`. Here the standardisation is part of the
    algorithm rather than a preprocessing choice, so it happens inside.

    Deterministic. No seed, no tie-breaking randomness: `np.argmax` takes the first
    maximum, so the same matrix always gives the same order.
    """
    n = len(M)
    if n < 2:
        return list(range(n))
    # squared Euclidean is monotone in Euclidean, so maximin is unchanged and the
    # square root is a waste on an n x n matrix
    d = ((M[:, None, :] - M[None, :, :]) ** 2).sum(-1)
    i, j = np.unravel_index(int(np.argmax(d)), d.shape)
    order = [int(i), int(j)]
    remaining = set(range(n)) - set(order)
    while remaining:
        nxt = max(remaining, key=lambda k: (float(d[k, order].min()), -k))
        order.append(int(nxt))
        remaining.discard(nxt)
    return order


def _standardised_by_molecule(X: np.ndarray, by_ligand: dict) -> tuple[np.ndarray, list]:
    """One standardised descriptor row per molecule, in first-seen order.

    A molecule's replicate rows carry identical descriptors, so the mean over them
    *is* that row; `nanmean` is used only so a partly-missing column does not poison
    the whole molecule. A remaining NaN becomes 0 after standardising, i.e. the
    column mean, which is the least-informative value it could take rather than a
    number that drags the molecule to an edge of the space.
    """
    keys = list(by_ligand)
    # `nanmean` of an all-NaN column warns; the NaN it returns is exactly what the
    # mean-substitution below wants, so the warning is noise rather than a signal.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        M = np.vstack([np.nanmean(np.atleast_2d(X[by_ligand[k]]), axis=0)
                       for k in keys])
        mu = np.nanmean(M, axis=0)
        sd = np.nanstd(M, axis=0)
    mu = np.where(np.isnan(mu), 0.0, mu)      # a wholly-absent column contributes
    sd = np.where(np.isnan(sd), 0.0, sd)      # nothing to the distance
    M = np.where(np.isnan(M), mu, M)
    M = (M - mu) / np.where(sd < 1e-12, 1.0, sd)
    return np.nan_to_num(M), keys


def make_split(strategy: str, params: dict, table: pd.DataFrame,
               X: np.ndarray, y: np.ndarray,
               identity_kind: str = identity.DEFAULT_KIND
               ) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (train_idx, test_idx, record).

    `identity_kind` is an explicit parameter rather than something read off the
    table, because the only place to hang it on a DataFrame is `.attrs`, which
    pandas does not carry reliably through slicing and concatenation - a split
    would then read `"smiles"` for a name-keyed table and quietly do the wrong
    thing, which is precisely the failure this guard exists to prevent.
    """
    cfg = {**SPLITS[strategy]["params"], **(params or {})}
    identity_kind = identity.clean_kind(identity_kind)
    n = len(y)
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    idx = np.arange(n)
    record: dict = {"strategy": strategy, "params": cfg, "n_total": n,
                    "identity_kind": identity_kind}

    # A hold-out of exactly zero means zero, for every strategy. Each of the
    # fraction-honouring branches below computes `max(1, round(f * n))`, so a zero
    # would have held out one whole molecule - and for `y_equidistant` that is the
    # single most extreme one, whose Q² is a statistic over one point.
    if strategy == "all_train" or float(cfg.get("test_size", -1)) == 0:
        train, test = idx, np.array([], dtype=int)
        if strategy != "all_train":
            record["no_hold_out"] = True
            record["note"] = (
                f"'{strategy}' was asked for a 100/0 split, so there is no "
                f"hold-out and the strategy has nothing to do. Every molecule is "
                f"in the training set and the only evidence is the "
                f"cross-validation and the y-randomisation p-value; the external "
                f"check is skipped rather than passed.")

    elif strategy == "random":
        # By ligand, not by row. Row-wise sampling puts the same ligand - with
        # identical descriptors - on both sides whenever replicates are kept or
        # two reactions are pooled, and inflates the hold-out score invisibly.
        by_ligand = ligand_groups(table)
        keys = list(rng.permutation(list(by_ligand)))
        target = max(1, int(round(cfg["test_size"] * n)))
        picked: list[int] = []
        for k in keys:
            if len(picked) >= target or n - len(picked) - len(by_ligand[k]) < 5:
                continue
            picked.extend(by_ligand[k])
        test = np.array(sorted(picked), dtype=int)
        train = np.setdiff1d(idx, test)
        record["n_ligands"] = len(by_ligand)

    elif strategy == "y_equidistant":
        # BUNNY SI 6.1.2, on ligands rather than rows: order by outcome, then
        # take every k-th. This is the paper's procedure and it is *not* the same
        # as binning and sampling - ordering and counting gives exactly even
        # coverage of the range, where binning gives approximately even coverage
        # and a different answer for every seed.
        by_ligand = ligand_groups(table)
        keys = list(by_ligand)
        means = np.array([float(np.mean(y[by_ligand[k]])) for k in keys])
        order = [keys[i] for i in np.argsort(means, kind="stable")]
        target = max(1, int(round(cfg["test_size"] * n)))
        n_test_ligands = max(1, int(round(cfg["test_size"] * len(order))))
        step = max(1, len(order) // n_test_ligands)
        # the seed shifts the starting offset only; the spacing is fixed
        start = int(np.random.default_rng(int(cfg.get("seed", 0)))
                    .integers(step)) if step > 1 else 0
        picked: list[int] = []
        taken: list[str] = []
        for lig in order[start::step]:
            rows = by_ligand[lig]
            if len(picked) >= target or n - len(picked) - len(rows) < 5:
                continue
            picked.extend(rows)
            taken.append(lig)
        test = np.array(sorted(picked), dtype=int)
        train = np.setdiff1d(idx, test)
        record["step"] = step
        record["start_offset"] = start
        record["n_test_ligands"] = len(taken)
        record["requested_test_size"] = cfg["test_size"]
        record["n_ligands"] = len(by_ligand)
        held = np.array([float(np.mean(y[by_ligand[l]])) for l in taken])
        if len(held):
            record["held_out_outcome_range"] = [round(float(held.min()), 4),
                                                round(float(held.max()), 4)]
            record["full_outcome_range"] = [round(float(means.min()), 4),
                                            round(float(means.max()), 4)]

    elif strategy == "stratified_outcome":
        # Bin *ligands* by their mean outcome, then hold out whole ligands, so the
        # hold-out still spans the range without splitting a ligand across it.
        by_ligand = ligand_groups(table)
        keys = list(by_ligand)
        means = np.array([float(np.mean(y[by_ligand[k]])) for k in keys])
        labels = _bin_labels(means, int(cfg["n_bins"]))
        target = max(1, int(round(cfg["test_size"] * n)))
        picked: list[int] = []
        # one ligand from each bin first, so every part of the range is
        # represented, then round-robin until the requested size is reached
        queues = [list(rng.permutation(np.where(labels == lab)[0]))
                  for lab in np.unique(labels)]
        while len(picked) < target and any(queues):
            for q in queues:
                if not q or len(picked) >= target:
                    continue
                rows = by_ligand[keys[q.pop()]]
                if n - len(picked) - len(rows) >= 5:
                    picked.extend(rows)
        test = np.array(sorted(picked), dtype=int)
        train = np.setdiff1d(idx, test)
        record["bins"] = {int(l): int((labels == l).sum()) for l in np.unique(labels)}
        record["requested_test_size"] = cfg["test_size"]
        record["n_ligands"] = len(by_ligand)

    elif strategy == "kennard_stone":
        # Molecules, not rows: replicate rows of one molecule sit at distance zero
        # from each other, so a row-wise walk would spend its first picks on
        # duplicates and then be refused by the grouping check at the end.
        by_ligand = ligand_groups(table)
        M, keys = _standardised_by_molecule(X, by_ligand)
        order = kennard_stone_order(M)
        n_train_ligands = max(2, len(keys) - max(
            1, int(round(cfg["test_size"] * len(keys)))))
        chosen = order[:n_train_ligands]
        train = np.array(sorted(i for k in chosen for i in by_ligand[keys[k]]),
                         dtype=int)
        test = np.setdiff1d(idx, train)
        record["n_train_ligands"] = len(chosen)
        record["n_test_ligands"] = len(keys) - len(chosen)
        record["deterministic"] = True
        record["standardised"] = True
        record["note"] = (
            "The training set is maximally spread in descriptor space and the "
            "hold-out lies inside it, so this measures interpolation among the "
            "ligands you have - not extrapolation to new families, which is what "
            "the scaffold split asks. Descriptors are standardised first, because "
            "Kennard-Stone is a Euclidean-distance method and on raw values the "
            "descriptor in the largest units would decide the split alone. It sees "
            "the descriptor values of the molecules it holds out - that is inherent "
            "to a design-space method - but never the outcome, so it cannot "
            "manufacture a correlation.")

    elif strategy == "scaffold":
        # A Bemis-Murcko scaffold comes from a structure. Under a name key the
        # "scaffolds" would be the identifiers themselves, giving one group per
        # ligand and a split that is random while claiming to be the hardest one
        # available - a plausible-looking wrong answer, which is the case this
        # repo refuses rather than warns about.
        identity.require(identity_kind, "scaffold_split", "The scaffold split")
        scaffolds = [chem.murcko_scaffold(s) for s in table["ligand_smiles"]]
        groups: dict[str, list[int]] = {}
        for i, sc in enumerate(scaffolds):
            groups.setdefault(sc, []).append(i)
        by_ligand = ligand_groups(table)
        train, test, note = _group_holdout(groups, n, float(cfg["test_size"]), rng,
                                          by_ligand)
        record["n_ligands"] = len(by_ligand)
        record["n_scaffolds"] = len(groups)
        record["rdkit_used"] = chem.rdkit_available()
        record["largest_scaffold_share"] = round(
            max(len(v) for v in groups.values()) / n, 3)
        if note:
            record["fallback"] = note

    elif strategy == "cluster":
        # Cluster *ligands* on their mean descriptor vector, not rows. Clustering
        # rows lets two rows of one ligand fall in different clusters, and the
        # ligand then appears on both sides of the split - the descriptors are
        # identical, so the hold-out is partly a memory test.
        by_ligand = ligand_groups(table)
        keys = list(by_ligand)
        centres = np.vstack([X[by_ligand[k]].mean(axis=0) for k in keys])
        labels = _kmeans(centres, int(cfg["n_clusters"]), rng)
        groups = {str(c): [i for j, k in enumerate(keys) if labels[j] == c
                           for i in by_ligand[k]]
                  for c in np.unique(labels)}
        train, test, note = _group_holdout(groups, n, float(cfg["test_size"]), rng,
                                          by_ligand)
        record["cluster_sizes"] = {k: len(v) for k, v in groups.items()}
        record["n_ligands"] = len(by_ligand)
        if note:
            record["fallback"] = note

    elif strategy == "leave_group_out":
        col = cfg.get("group_column")
        if not col or col not in table.columns:
            raise ValueError(f"leave_group_out needs an existing group_column "
                             f"(got {col!r}); available: {list(table.columns)}")
        vals = table[col].astype(str).to_numpy()
        held = str(cfg.get("held_out_value") or "")
        if not held:
            held = max(set(vals), key=list(vals).count)
        test = idx[vals == held]
        train = idx[vals != held]
        record["group_column"], record["held_out_value"] = col, held
        # The overlap is computed for every strategy below; this is the one where
        # it is *expected*, so the warning is written rather than raised.
        shared = check_grouping(train, test, table)["ligands_on_both_sides"]
        if shared:
            # Deliberate for leave-one-reaction-out - the question is whether one
            # reaction predicts another for the *same* ligand - but it is still a
            # ligand seen in training, so it must not pass unremarked.
            record["warning"] = (
                f"{len(shared)} key(s) appear in both train and test because "
                f"'{col}' varies within one. That is the intended question "
                f"for leave-one-reaction-out, but the hold-out is then not a test "
                f"on unseen molecules or reactions and its score is not comparable with the "
                f"other splits.")

    else:
        raise ValueError(f"Unknown split strategy '{strategy}'")

    record.update(n_train=int(len(train)), n_test=int(len(test)),
                  train_index=train.tolist(), test_index=test.tolist())

    # Invariant 1, verified rather than asserted. Five strategies used to write
    # `grouped_by_ligand = True` as a literal - correct in the happy path, but it
    # meant nothing checked, the interface's own warning could never fire, and
    # `_group_holdout`'s row-wise last resort would have contradicted it in
    # silence. A ligand on both sides is a bug everywhere except
    # `leave_group_out`, where it is the question being asked, so everywhere else
    # refuses rather than recording it.
    record.update(check_grouping(train, test, table))
    if record["ligands_on_both_sides"] and strategy != "leave_group_out":
        names = record["ligands_on_both_sides"]
        raise ValueError(
            f"Split '{strategy}' put {len(names)} key(s) on both sides of the "
            f"hold-out: {', '.join(names[:3])}"
            f"{' and others' if len(names) > 3 else ''}. Those rows carry "
            f"identical descriptors, so the hold-out score would be partly a "
            f"memory test. This is a bug in the split, not in your data - please "
            f"report it with the run id.")

    # What was asked for against what came out. A fraction is a request, and three
    # of these strategies cannot act on it at all; saying so here is the only place
    # the difference is visible after the fact.
    follows = honours_test_size(strategy)
    got = len(test) / n
    record["honours_test_size"] = follows
    record["achieved_test_fraction"] = round(got, 4)
    if follows is False:
        why = SPLITS[strategy].get("test_size_note", "its size is not a fraction")
        record["requested_test_size"] = None
        # the bare reason as well as the whole sentence: the interface already
        # shows the split's label beside it, and repeating it reads as a stutter
        record["test_size_reason"] = why
        record["test_size_note"] = (
            f"{SPLITS[strategy]['label']} ignores the hold-out fraction because "
            f"{why}. It held out {len(test)} of {n} rows ({100 * got:.0f}%).")
    else:
        asked = float(cfg["test_size"])
        record["requested_test_size"] = asked
        if abs(got - asked) > 0.02:
            record["test_size_reason"] = (
                "whole scaffolds or clusters move together"
                if follows == "approximate"
                else "whole ligands move together and the training set is never "
                     "left below 5 rows")
            # From the registry, not guessed from the category: with more than
            # one "approximate" strategy, a hard-coded reason is wrong for all
            # but the one it was written for.
            because = SPLITS[strategy].get("test_size_note") or (
                "whole molecules move together"
                if follows == "approximate"
                else "whole molecules move together and the training set is "
                     "never left below 5 rows")
            record["test_size_note"] = (
                f"Asked for {100 * asked:.0f}% held out, got {100 * got:.0f}% "
                f"({len(test)} of {n} rows): {because}, so the fraction is a "
                f"target rather than a guarantee.")

    if len(train) < 5:
        raise ValueError(f"Split '{strategy}' leaves only {len(train)} training rows")
    return train, test, record


def _group_holdout(groups: dict[str, list[int]], n: int, test_size: float,
                   rng, by_ligand: dict[str, list[int]] | None = None
                   ) -> tuple[np.ndarray, np.ndarray, str | None]:
    """Hold out whole groups, smallest first, without emptying the training set.

    If the groups cannot give a usable split - one scaffold covering everything,
    or RDKit missing so every ligand looks identical - fall back and say so,
    rather than failing or returning something nonsensical. The fallback is
    **still grouped by ligand** when `by_ligand` is given: it used to be a
    row-wise permutation, which quietly reintroduced the leak this function
    exists to prevent, in exactly the case where grouping had already failed.
    """
    idx = np.arange(n)
    target = max(1, int(round(test_size * n)))
    floor = max(5, int(0.5 * n))          # never leave fewer than this in train
    chosen: list[int] = []

    for members in sorted(groups.values(), key=len):
        if len(chosen) >= target:
            break
        if len(chosen) and len(chosen) + len(members) > 1.5 * target:
            continue
        if n - (len(chosen) + len(members)) < floor:
            continue
        chosen += members

    test = np.array(sorted(chosen), dtype=int)
    train = np.setdiff1d(idx, test)
    if len(test) == 0 or len(train) < floor:
        if by_ligand:
            keys = list(rng.permutation(list(by_ligand)))
            picked: list[int] = []
            for k in keys:
                rows = by_ligand[k]
                if len(picked) >= target or n - len(picked) - len(rows) < floor:
                    continue
                picked += rows
            if picked:
                held = np.array(sorted(picked), dtype=int)
                return (np.setdiff1d(idx, held), held,
                        f"only {len(groups)} usable group(s) for {n} rows, so a "
                        f"random split *by ligand* was used instead")
        perm = rng.permutation(idx)
        return (perm[target:], perm[:target],
                f"only {len(groups)} usable group(s) for {n} rows, and no ligand "
                f"grouping was available, so a row-wise random split was used - "
                f"a ligand may appear on both sides")
    return train, test, None


def _kmeans(X: np.ndarray, k: int, rng, iters: int = 60) -> np.ndarray:
    """Small k-means on standardised descriptors. Kept local to avoid surprises."""
    Z = np.nan_to_num(X.astype(float))
    Z = (Z - Z.mean(0)) / np.where(Z.std(0) < 1e-12, 1.0, Z.std(0))
    k = max(2, min(k, len(Z) - 1))
    centres = Z[rng.choice(len(Z), k, replace=False)]
    labels = np.zeros(len(Z), dtype=int)
    for _ in range(iters):
        d = ((Z[:, None, :] - centres[None, :, :]) ** 2).sum(-1)
        new = d.argmin(1)
        if (new == labels).all():
            break
        labels = new
        for c in range(k):
            if (labels == c).any():
                centres[c] = Z[labels == c].mean(0)
    return labels


# =========================================================================== #
# 2. preprocessing
# =========================================================================== #
PREPROCESSING: dict[str, dict] = {
    "standard": {
        "label": "Standard (recommended)",
        "description": "Drop constant descriptors, drop one of each pair correlated "
                       "above 0.95, then z-score.",
        "default": True, "scales": True,
        "steps": [{"op": "drop_constant"},
                  {"op": "drop_correlated", "threshold": 0.95},
                  {"op": "scale", "method": "zscore"}],
    },
    "minimal": {
        "label": "Minimal",
        "description": "Drop constant descriptors and z-score. Keeps correlated pairs.",
        "default": False, "scales": True,
        "steps": [{"op": "drop_constant"}, {"op": "scale", "method": "zscore"}],
    },
    "strict_pruning": {
        "label": "Strict pruning",
        "description": "Also drop pairs correlated above 0.85. Fewer, less redundant "
                       "descriptors - better for interpretable linear models.",
        "default": False, "scales": True,
        "steps": [{"op": "drop_constant"},
                  {"op": "drop_correlated", "threshold": 0.85},
                  {"op": "scale", "method": "zscore"}],
    },
    "robust": {
        "label": "Robust to outliers",
        "description": "Median / interquartile scaling instead of mean / std.",
        "default": False, "scales": True,
        "steps": [{"op": "drop_constant"},
                  {"op": "drop_correlated", "threshold": 0.95},
                  {"op": "scale", "method": "robust"}],
    },
    "raw": {
        "label": "No preprocessing",
        "description": "Pass descriptors through untouched. Only for tree models: a "
                       "penalty, a distance or a kernel computed on unscaled "
                       "descriptors is a different model, so pairing this with "
                       "ridge, LASSO, PLS, kNN, SVR or a Gaussian process is "
                       "refused rather than scored.",
        "default": False, "scales": False,
        "steps": [{"op": "drop_constant"}],
    },
}


def recipe_scales(key: str) -> bool:
    """Does this recipe put every descriptor on one scale?

    Read from the steps rather than from a flag where possible, so a recipe added
    later cannot claim to scale without a scaling step. The flag is the label.
    """
    steps = PREPROCESSING[key].get("steps") or []
    return any(st.get("op") == "scale" for st in steps)


def unscaled_combinations(preprocessing_keys, model_keys) -> list[dict]:
    """Recipe/model pairs where the model needs scaling and the recipe gives none.

    Returned rather than raised, so the caller decides: the interface warns while
    the boxes are still being ticked, and `pipeline.run` refuses, because by then
    the only alternative is a number that looks like a model score and is not one.
    """
    from . import modeling
    out = []
    for pk in preprocessing_keys:
        if pk not in PREPROCESSING or recipe_scales(pk):
            continue
        for mk in modeling.unscaled_models(model_keys):
            out.append({"preprocessing": pk, "model": mk,
                        "preprocessing_label": PREPROCESSING[pk]["label"],
                        "model_label": modeling.MODELS[mk]["label"]})
    return out


class Preprocessor:
    """Fit on train, apply to anything. Records every column it removed and why."""

    def __init__(self, steps: list[dict]):
        self.steps = steps
        self.keep: list[str] = []
        self.centre: np.ndarray | None = None
        self.spread: np.ndarray | None = None
        self.centre_all: pd.Series | None = None
        self.spread_all: pd.Series | None = None
        self.scale_method: str | None = None
        self.record: dict = {"steps": [], "removed": {}, "twin_of": {}, "twin_r": {}}

    def fit(self, df: pd.DataFrame,
            scale_reference: pd.DataFrame | None = None) -> "Preprocessor":
        """`scale_reference` is a *wider* frame over the same rows.

        Columns removed by an earlier pass - `prefilter` - are not in `df`, so
        their centre and spread would be unknown and they could never be swapped
        back in during refinement. Passing the unfiltered matrix here computes
        those statistics too, still from these rows only.
        """
        cols = list(df.columns)
        work = df.copy()
        # impute with the training median so a stray gap cannot break a fit
        self.medians = work.median(numeric_only=True)
        work = work.fillna(self.medians).fillna(0.0)
        wide = df if scale_reference is None else scale_reference
        wide = wide.fillna(wide.median(numeric_only=True)).fillna(0.0)
        if scale_reference is not None:
            self.medians = wide.median(numeric_only=True)

        for step in self.steps:
            op = step["op"]
            if op == "drop_constant":
                std = work[cols].std(ddof=0)
                drop = [c for c in cols if not np.isfinite(std[c]) or std[c] < 1e-10]
                cols = [c for c in cols if c not in drop]
                self.record["steps"].append({"op": op, "dropped": len(drop)})
                self.record["removed"]["constant"] = drop

            elif op == "drop_correlated":
                thr = float(step.get("threshold", 0.95))
                drop, twin_of = self._correlated(work[cols], thr)
                cols = [c for c in cols if c not in drop]
                self.record["steps"].append({"op": op, "threshold": thr, "dropped": len(drop)})
                self.record["removed"][f"correlated_gt_{thr}"] = drop
                # Which keeper each dropped column duplicated, and how closely.
                # This is what makes a chemically meaningful swap possible: the
                # twin that was discarded *for being a twin* is the alternative
                # reading of the same physical property, and there are a handful
                # of them rather than the 348 members of BUNNY's steric group.
                self.record["twin_of"] = {d: k for d, (k, _r) in twin_of.items()}
                self.record["twin_r"] = {d: round(r, 4) for d, (_k, r) in twin_of.items()}

            elif op == "scale":
                method = step.get("method", "zscore")
                sub = work[cols]
                if method == "robust":
                    self.centre = sub.median().to_numpy(float)
                    q = sub.quantile([0.25, 0.75]).to_numpy(float)
                    self.spread = q[1] - q[0]
                else:
                    self.centre = sub.mean().to_numpy(float)
                    self.spread = sub.std(ddof=0).to_numpy(float)
                self.spread = np.where(np.abs(self.spread) < 1e-10, 1.0, self.spread)
                # The same statistics for *every* input column, still from the
                # training rows only. Refinement swaps in descriptors that this
                # recipe dropped, and they have to arrive on the same scale as the
                # ones that survived or the coefficients are not comparable.
                self.scale_method = method
                if method == "robust":
                    c_all = wide.median()
                    q_all = wide.quantile([0.25, 0.75])
                    s_all = q_all.iloc[1] - q_all.iloc[0]
                else:
                    c_all = wide.mean()
                    s_all = wide.std(ddof=0)
                self.centre_all = c_all
                self.spread_all = s_all.where(s_all.abs() >= 1e-10, 1.0)
                self.record["steps"].append({"op": op, "method": method})

        self.keep = cols
        self.record["n_in"] = int(df.shape[1])
        self.record["n_out"] = len(cols)
        self.record["kept_columns"] = cols
        return self

    @staticmethod
    def _correlated(df: pd.DataFrame, thr: float
                    ) -> tuple[list[str], dict[str, tuple[str, float]]]:
        """Greedy: walk columns in order, drop any that duplicates an earlier keeper.

        Also returns, for each dropped column, *which* keeper it duplicated and at
        what |r| - the closest one, when several are above the threshold. Without
        that mapping the information is lost, and a dropped descriptor can only be
        recovered by searching its whole declared group.
        """
        if df.shape[1] < 2:
            return [], {}
        corr = np.nan_to_num(np.abs(np.corrcoef(df.to_numpy(float), rowvar=False)))
        cols = list(df.columns)
        keep_pos: list[int] = []
        drop: list[str] = []
        twin_of: dict[str, tuple[str, float]] = {}
        for j, c in enumerate(cols):
            above = [k for k in keep_pos if corr[j, k] > thr]
            if above:
                best = max(above, key=lambda k: corr[j, k])
                drop.append(c)
                twin_of[c] = (cols[best], float(corr[j, best]))
            else:
                keep_pos.append(j)
        return drop, twin_of

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.reindex(columns=self.keep)
        out = out.fillna(self.medians.reindex(self.keep)).fillna(0.0)
        if self.centre is not None:
            out = (out - self.centre) / self.spread
        return out.astype(float)

    def transform_extra(self, df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        """Columns this recipe *dropped*, on the same scale as the ones it kept.

        For putting a discarded near-duplicate back into a model during
        refinement. Uses the statistics fitted on the training rows, so this adds
        no information from the hold-out.
        """
        cols = [c for c in cols if c in df.columns]
        out = df.reindex(columns=cols)
        out = out.fillna(self.medians.reindex(cols)).fillna(0.0)
        if self.centre_all is not None:
            out = ((out - self.centre_all.reindex(cols))
                   / self.spread_all.reindex(cols))
        return out.astype(float)


# =========================================================================== #
# 3. feature selection
# =========================================================================== #
SELECTORS: dict[str, dict] = {
    "none": {
        "label": "Use all descriptors",
        "description": "No selection. Fine for tree and kernel models.",
        "default": False,
        "kind": "none", "supervised": False,
        "params": {},
    },
    # A *filter*: it ranks descriptors one at a time and cuts, without consulting
    # the model. That makes it look like preprocessing, and it is not, because it
    # looks at the outcome - which is exactly what decides where it has to live.
    # An unsupervised step can be fitted once over the whole table (`prefilter`)
    # because it cannot manufacture a correlation; this one can, so it is refitted
    # inside every fold like every other selector. Ranking on all the rows and
    # then cross-validating was worth a median CV R2 of +0.66 on a *shuffled*
    # outcome, against -3.59 nested.
    "correlation_top_k": {
        "label": "Top-k by correlation with the outcome",
        "description": "Rank descriptors by |correlation| with the outcome and keep "
                       "the best k. A filter, not preprocessing: it uses your ee or "
                       "yield, so it is refitted inside every cross-validation fold "
                       "and the k it keeps can differ from fold to fold. Univariate, "
                       "so it cannot see a descriptor that only matters in "
                       "combination with another.",
        "default": True,
        "kind": "filter", "supervised": True,
        "params": {"k": 8},
    },
    "forward_bic": {
        "label": "Forward stepwise (BIC)",
        "description": "Add descriptors one at a time while the Bayesian information "
                       "criterion improves. Yields small, defensible linear models.",
        "default": True,
        "kind": "wrapper", "supervised": True,
        "params": {"max_features": 6},
    },
    "lasso": {
        "label": "LASSO selection",
        "description": "Keep descriptors with non-zero LASSO coefficients "
                       "(penalty chosen by cross-validation).",
        "default": False,
        # Embedded, not a search: one penalised fit ranks every descriptor at
        # once. It sees them jointly, unlike a univariate filter, but it does not
        # try subsets the way forward-BIC and the stepwise search do.
        "kind": "embedded", "supervised": True,
        "params": {"max_features": 12},
    },
    "random_forest": {
        "label": "Random-forest importance",
        "description": "Keep the k most important descriptors according to a forest. "
                       "Catches non-linear relevance.",
        "default": False,
        "kind": "embedded", "supervised": True,
        "params": {"k": 10},
    },
    "mutual_info": {
        "label": "Mutual information",
        "description": "Rank by mutual information with the outcome; captures "
                       "monotone and non-monotone dependence.",
        "default": False,
        "kind": "filter", "supervised": True,
        "params": {"k": 10},
    },
    # The protocol this literature publishes, and the only selector here that
    # returns an *ensemble* of comparable models rather than one list.
    "stepwise_bidirectional": {
        "label": "Bidirectional stepwise MVLR, Sigman-style",
        "description": "Search small linear models by adding and removing terms, "
                       "scored by leave-one-out Q2, refusing any model whose own "
                       "descriptors are collinear beyond R2 = 0.5. Reports the top "
                       "ten comparable models, because a descriptor appearing in "
                       "most of them is a finding and one appearing in a single "
                       "model is a coincidence. Slower than the other selectors - "
                       "prune the descriptor table with the first pass first.",
        "default": False,
        "kind": "wrapper", "supervised": True,
        "params": {"max_terms": 3, "n_candidates": 30,
                   "collinearity_limit": 0.5, "prescreen_to": 120},
    },
    # The chemist's own hypothesis, stated in advance. Not a search, so nothing
    # here can overfit by selection: whatever the p-value comes out as, it is
    # about the model, not about how hard we looked for it.
    "manual": {
        "label": "Chemist's choice",
        "description": "You pick the descriptors. Nothing is searched, so no "
                       "selection optimism enters the score - this is the one "
                       "mode where the cross-validated number means what it says. "
                       "Use it to test a hypothesis you had before seeing the fit.",
        "default": False,
        "kind": "manual", "supervised": False,
        "params": {"features": []},
    },
}


# One descriptor per three training rows, the usual rule of thumb against fitting
# noise. It used to live inside `_forward_bic`'s loop condition, where it silently
# overrode every selector's own limit: with 17 training ligands the cap is 5, so
# forward-BIC's max_features=6 and LASSO's 12 both became 5 and every model
# looked like it had independently chosen 5 descriptors.
ROWS_PER_DESCRIPTOR = 3


def descriptor_cap(n_train: int, requested: int | None = None) -> tuple[int, str]:
    """How many descriptors a model may use, and why - so the UI can say so.

    `requested` overrides the rule of thumb. Overriding upwards is allowed
    because on a wide, well-behaved dataset the rule is conservative, but it is
    recorded and reported rather than applied quietly.
    """
    guard = max(1, n_train // ROWS_PER_DESCRIPTOR)
    if requested is None:
        return guard, (f"{guard} = {n_train} training rows / {ROWS_PER_DESCRIPTOR}, "
                       f"the default guard against fitting noise")
    requested = max(1, int(requested))
    if requested <= guard:
        return requested, f"{requested}, as requested (guard would allow {guard})"
    return requested, (f"{requested}, as requested - ABOVE the {guard} that "
                       f"{n_train} training rows would normally support, so treat "
                       f"the fit statistics with suspicion")


def select_features(method: str, params: dict, Xtr: pd.DataFrame,
                    ytr: np.ndarray,
                    max_descriptors: int | None = None,
                    groups=None) -> tuple[list[str], dict]:
    """Return (chosen columns, record with the score of every candidate).

    `groups` is the molecule identity of each training row. Only
    `stepwise_bidirectional` uses it, and it needs it: its criterion is a
    closed-form leave-one-out from the hat matrix, which is row-wise by
    construction, so with replicates kept it would fit on a molecule's twin while
    predicting it. Given the groups it collapses to one row per molecule with the
    mean outcome and weight = the row count, which makes the same closed form
    exactly leave-one-molecule-out. Every other selector is unaffected: they are
    refitted inside folds that are already grouped by molecule.
    """
    cfg = {**SELECTORS[method]["params"], **(params or {})}
    cols = list(Xtr.columns)
    A = Xtr.to_numpy(float)
    cap, cap_reason = descriptor_cap(len(ytr), max_descriptors)
    record: dict = {"method": method, "params": cfg, "n_candidates": len(cols),
                    "max_descriptors": cap, "max_descriptors_reason": cap_reason,
                    "max_descriptors_requested": max_descriptors}

    if method == "none":
        chosen, scores = cols, {}

    elif method == "correlation_top_k":
        scores = {c: abs(_pearson(A[:, j], ytr)) for j, c in enumerate(cols)}
        k = min(int(cfg["k"]), len(cols))
        chosen = sorted(cols, key=lambda c: -scores[c])[:k]

    elif method == "forward_bic":
        chosen, scores, record["path"] = _forward_bic(
            A, ytr, cols, min(int(cfg["max_features"]), cap))

    elif method == "lasso":
        from sklearn.linear_model import LassoCV
        m = LassoCV(cv=min(5, max(2, len(ytr) // 4)), n_alphas=60,
                    max_iter=20000, random_state=0).fit(A, ytr)
        scores = {c: float(abs(w)) for c, w in zip(cols, m.coef_)}
        nz = [c for c in cols if scores[c] > 1e-12]
        chosen = sorted(nz, key=lambda c: -scores[c])[:int(cfg["max_features"])] or \
            sorted(cols, key=lambda c: -scores[c])[:3]
        record["alpha"] = float(m.alpha_)

    elif method == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        m = RandomForestRegressor(n_estimators=300, random_state=0,
                                  n_jobs=-1).fit(A, ytr)
        scores = {c: float(v) for c, v in zip(cols, m.feature_importances_)}
        chosen = sorted(cols, key=lambda c: -scores[c])[:min(int(cfg["k"]), len(cols))]

    elif method == "mutual_info":
        from sklearn.feature_selection import mutual_info_regression
        mi = mutual_info_regression(A, ytr, random_state=0)
        scores = {c: float(v) for c, v in zip(cols, mi)}
        chosen = sorted(cols, key=lambda c: -scores[c])[:min(int(cfg["k"]), len(cols))]

    elif method == "stepwise_bidirectional":
        from . import sparse_mlr
        r_all = {c: abs(_pearson(A[:, j], ytr)) for j, c in enumerate(cols)}
        pool = cols
        prescreen = cfg.get("prescreen_to")
        if prescreen and len(cols) > int(prescreen):
            # A count, not a threshold on |r|, and deliberately so: the surviving
            # count from a threshold depends on the dataset, so it would bound the
            # runtime not at all - and this selector's cost is quadratic in the
            # pool. What the threshold *looks* like it means is also not what it
            # means on 13 rows, which is why the null value is reported beside it.
            pool = sorted(cols, key=lambda c: -r_all[c])[:int(prescreen)]
            record["prescreened_to"] = len(pool)
            record["prescreen_r_at_the_cut"] = round(r_all[pool[-1]], 4)
            record["prescreen_r_null_95"] = _null_r_95(len(ytr))
            record["prescreen_note"] = (
                f"The pool of {len(cols)} exceeded {int(prescreen)}, so the search "
                f"saw the {len(pool)} descriptors best correlated with the outcome "
                f"on these training rows. |r| at the cut was "
                f"{record['prescreen_r_at_the_cut']}, against "
                f"{record['prescreen_r_null_95']} expected by chance alone at the "
                f"95th percentile on {len(ytr)} rows - so descriptors near the cut "
                f"are not distinguishable from noise, and any that matter only in "
                f"combination with another were discarded regardless. Prune the "
                f"descriptor table with the unsupervised first pass instead and "
                f"this never fires.")
        idx = [cols.index(c) for c in pool]
        A_sel, y_sel, w_sel = A[:, idx], ytr, None
        if groups is not None and len(set(np.asarray(groups).tolist())) < len(ytr):
            A_sel, y_sel, w_sel, collapse = sparse_mlr.collapse_replicates(
                A[:, idx], ytr, groups)
            record["collapsed_replicates"] = collapse
        res = sparse_mlr.search(
            A_sel, y_sel, feature_names=pool,
            max_terms=min(int(cfg["max_terms"]), cap, len(pool)),
            collinearity_limit=float(cfg["collinearity_limit"]),
            criterion="press", n_candidates=int(cfg["n_candidates"]),
            top_n=10, weights=w_sel)
        if not res["models"]:
            raise ValueError(
                f"Bidirectional stepwise found no usable model among "
                f"{len(pool)} descriptors on {len(y_sel)} training "
                f"{'molecules' if w_sel is not None else 'rows'}: "
                f"{res['n_blocked_by_collinearity']} candidate models were "
                f"refused for internal collinearity above R2 "
                f"{cfg['collinearity_limit']} and "
                f"{res.get('n_discarded_as_degenerate', 0)} were degenerate. "
                f"Raise the collinearity limit, or use a preprocessing recipe "
                f"that prunes near-duplicates.")
        chosen = list(res["models"][0]["features"])
        scores = {c: r_all[c] for c in pool}
        # The ensemble, not just the winner: this is the whole reason to use this
        # selector rather than forward-BIC.
        record["ensemble"] = [
            {"rank": m["rank"], "features": m["features"],
             "equation": m["equation"], "q2_loo": m.get("q2_loo"),
             "r2_train": m.get("r2_train")} for m in res["models"]]
        record["descriptor_frequency"] = res["descriptor_frequency"]
        record["n_blocked_by_collinearity"] = res["n_blocked_by_collinearity"]
        record["n_candidates_evaluated"] = res["n_candidates_evaluated"]
        record["criterion"] = res["criterion"]
        record["beam_width"] = res["beam_width"]
        # True on this path always - `criterion="press"` and no validation block -
        # but it was not written down anywhere a reader could check.
        record["gap_penalty_applied"] = res["gap_penalty_applied"]
        record["weighted"] = res["weighted"]
        record["protocol"] = res["protocol"]

    elif method == "manual":
        asked = [str(c) for c in (cfg.get("features") or [])]
        chosen = [c for c in asked if c in set(cols)]
        record["requested"] = asked
        record["not_available"] = [c for c in asked if c not in set(cols)]
        if not asked:
            raise ValueError(
                "Chemist's choice was selected but no descriptors were ticked. "
                "Choose them on the Workflows step, or pick a different "
                "selection method.")
        if not chosen:
            raise ValueError(
                f"None of the {len(asked)} descriptors you chose are in this "
                f"matrix. They may belong to a descriptor database that is not "
                f"ticked, or have been dropped as constant or collinear during "
                f"preprocessing. First one asked for: {asked[0]!r}.")
        # Reported, not silently accepted: a descriptor dropped by preprocessing
        # is not the model the chemist described. Measured on Case Study I, the
        # "standard" recipe's collinearity pruning keeps 189 of BUNNY's 512 and
        # removes three of the four descriptors in the published equation - so
        # this is the normal case, not an edge one, and it needs to be loud.
        if record["not_available"]:
            record["warning"] = (
                f"{len(record['not_available'])} of the {len(asked)} descriptors "
                f"you chose are not in this matrix, so this model is not the one "
                f"you described: "
                f"{', '.join(c.split('::')[-1] for c in record['not_available'][:6])}"
                f"{'...' if len(record['not_available']) > 6 else ''}. The usual "
                f"cause is the preprocessing recipe - 'Standard' drops collinear "
                f"descriptors, and two members of your list may well be "
                f"correlated. Choose 'Minimal' preprocessing to keep your list "
                f"exactly as ticked.")
        scores = {c: abs(_pearson(A[:, cols.index(c)], ytr)) for c in chosen}

    else:
        raise ValueError(f"Unknown selection method '{method}'")

    # The one exception to the cap, and it is deliberate: an explicit list is the
    # chemist's hypothesis, and quietly deleting half of it would test a
    # different model than the one they described. The excess is reported instead,
    # in the same field the interface already shows.
    if method == "manual" and len(chosen) > cap:
        record["exceeds_guard_by"] = len(chosen) - cap
        record["max_descriptors"] = len(chosen)
        record["max_descriptors_reason"] = (
            f"{len(chosen)}, every descriptor you chose - {len(chosen) - cap} more "
            f"than the {cap} that {len(ytr)} training rows would normally support. "
            f"Kept as asked, because an explicit choice is a hypothesis; treat the "
            f"fit statistics with suspicion.")
        cap = len(chosen)

    # Uniformly, so the number in the interface means the same thing whichever
    # selector produced it. Previously only forward-BIC was capped.
    if len(chosen) > cap:
        ordered = sorted(chosen, key=lambda c: -abs(scores.get(c, 0.0)))
        record["dropped_to_respect_cap"] = ordered[cap:]
        chosen = ordered[:cap]
    record["n_selected"] = len(chosen)
    record["scores"] = {c: round(float(v), 6) for c, v in
                        sorted(scores.items(), key=lambda kv: -abs(kv[1]))[:200]}
    record["selected"] = chosen
    record["n_selected"] = len(chosen)
    record["excluded"] = [c for c in cols if c not in set(chosen)]
    return chosen, record


def _null_r_95(n_rows: int) -> float | None:
    """The |r| a descriptor reaches by chance alone, 95th percentile.

    Reported next to any supervised |r| cut, because the number people expect a
    correlation threshold to mean is not what it means on a small table: with 13
    rows, chance alone clears |r| = 0.55, so a cut at 0.3 admits noise wholesale
    and a cut at 0.55 still admits one descriptor in twenty.
    """
    if n_rows < 4:
        return None
    try:
        from scipy import stats
    except ImportError:
        return None
    t = float(stats.t.ppf(0.975, n_rows - 2))
    return round((t ** 2 / (t ** 2 + n_rows - 2)) ** 0.5, 3)


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    sx, sy = x.std(), y.std()
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _ols_sse(A: np.ndarray, y: np.ndarray) -> float:
    M = np.column_stack([np.ones(len(A)), A])
    beta, *_ = np.linalg.lstsq(M, y, rcond=None)
    r = y - M @ beta
    return float(r @ r)


def _bic(sse: float, n: int, k: int) -> float:
    sse = max(sse, 1e-12)
    return n * np.log(sse / n) + (k + 2) * np.log(n)


def _forward_bic(A: np.ndarray, y: np.ndarray, cols: list[str],
                 max_features: int) -> tuple[list[str], dict, list[dict]]:
    """`max_features` is already capped by `descriptor_cap` - do not re-apply it
    here, or the limit becomes invisible to the caller again."""
    n = len(y)
    chosen: list[int] = []
    best_bic = _bic(float(((y - y.mean()) ** 2).sum()), n, 0)
    path = [{"step": 0, "added": None, "bic": round(best_bic, 3), "n_features": 0}]
    scores: dict[str, float] = {}
    remaining = list(range(len(cols)))

    while len(chosen) < min(max_features, len(cols)):
        trials = []
        for j in remaining:
            sse = _ols_sse(A[:, chosen + [j]], y)
            trials.append((_bic(sse, n, len(chosen) + 1), j))
        if not trials:
            break
        cand_bic, j = min(trials)
        for b, jj in trials:
            scores.setdefault(cols[jj], round(best_bic - b, 6))
        if cand_bic >= best_bic - 1e-9:
            break
        best_bic = cand_bic
        chosen.append(j)
        remaining.remove(j)
        path.append({"step": len(chosen), "added": cols[j],
                     "bic": round(best_bic, 3), "n_features": len(chosen)})

    if not chosen:  # never return an empty model
        j = max(range(len(cols)), key=lambda jj: abs(_pearson(A[:, jj], y)))
        chosen = [j]
        path.append({"step": 1, "added": cols[j], "bic": None, "n_features": 1,
                     "note": "BIC preferred the empty model; kept the single best "
                             "correlated descriptor so a model exists"})
    return [cols[j] for j in chosen], scores, path


# =========================================================================== #
# catalog for the GUI
# =========================================================================== #
# =========================================================================== #
# 3b. the criterion the train/validation loop optimises
# =========================================================================== #
#
# Which number decides things: which candidate model is ranked first, which
# descriptor a swap keeps, which subset a selector prefers. R2 is still computed
# and reported for every model either way - this only chooses the *decision*
# variable.
#
# One property of this registry is worth stating because it is easy to expect
# otherwise. **Within one training set, RMSE and R2 rank identically.**
# R2 = 1 - SSE/SST and RMSE = sqrt(SSE/n), and SST and n are fixed once the rows
# are fixed, so both are monotone in SSE and every candidate ordering agrees -
# verified over 25 candidates on the same 40 rows. So choosing `rmse` over `r2`
# does *not* change which descriptors are selected or which swaps are kept inside
# a workflow. What it changes is real but narrower:
#
#   - the leaderboard *across* workflows, where different hold-outs mean different
#     SST and n. Measured over 400 random pairs of 30-row subsets, R2 and RMSE
#     disagree about which model is better in 18% of them.
#   - what the number means to read. RMSE is in the outcome's own units, so an
#     RMSE of 0.30 kcal/mol can be compared with the experimental noise floor;
#     an R2 of 0.62 cannot.
#
# `mae` is a genuinely different loss and reorders candidates on the *same* rows
# too (verified). It is the robust choice when one ligand is an outlier you do not
# want dominating the fit statistic, since RMSE squares that residual.
METRICS: dict[str, dict] = {
    "rmse": {
        "label": "RMSE (root mean squared error)",
        "description": "Default. In the outcome's own units, so it can be read "
                       "against your experimental error. Squares each residual, "
                       "so one badly predicted ligand weighs heavily. Within a "
                       "single workflow this ranks candidates identically to R2; "
                       "across workflows with different hold-outs it does not.",
        "lower_is_better": True,
        "units": "outcome",
        "default": True,
    },
    "mae": {
        "label": "MAE (mean absolute error)",
        "description": "Also in the outcome's own units, but does not square the "
                       "residuals, so a single outlying ligand does not dominate. "
                       "This is the one option that reorders candidates within a "
                       "workflow as well as across them.",
        "lower_is_better": True,
        "units": "outcome",
        "default": False,
    },
    "r2": {
        "label": "R2 (coefficient of determination)",
        "description": "Unit-free and familiar, and what a published R2_CV is. "
                       "Referenced to the variance of the rows being scored, so "
                       "it rewards a model on a wide-ranging set over the same "
                       "model on a narrow one.",
        "lower_is_better": False,
        "units": None,
        "default": False,
    },
}

DEFAULT_METRIC = "rmse"


def clean_metric(value) -> str:
    """The run's decision metric, refusing an unknown name rather than defaulting.

    A metric silently replaced by the default is the same trap as a hold-out
    fraction recorded but never applied: the manifest would name a criterion the
    run did not use.
    """
    if value in (None, "", "auto"):
        return DEFAULT_METRIC
    key = str(value).strip().lower()
    if key not in METRICS:
        raise ValueError(
            f"Unknown ranking metric '{value}'. Choose one of "
            f"{', '.join(METRICS)}.")
    return key


def metric_value(cv: dict, metric: str) -> float | None:
    """Pull one metric out of a `modeling.cv_scores` result.

    `cv_scores` computes all three over the same repeats, so this is a read and
    never a recomputation - which is what keeps the reported R2 and the ranking
    criterion describing the same fits.
    """
    v = cv.get({"r2": "r2", "rmse": "rmse", "mae": "mae"}[metric])
    return None if v is None else float(v)


def better(a: float | None, b: float | None, metric: str) -> bool:
    """Is `a` a better score than `b` under `metric`? `None` is never better."""
    if a is None:
        return False
    if b is None:
        return True
    return a < b if METRICS[metric]["lower_is_better"] else a > b


def sort_key(value: float | None, metric: str) -> float:
    """A sort key that is always ascending-is-better, with `None` last.

    Written as a plain number rather than a tuple so it composes with the
    verdict-first ordering the results table already uses.
    """
    if value is None:
        return float("inf")
    return value if METRICS[metric]["lower_is_better"] else -value


def catalog() -> dict:
    def pack(reg: dict) -> list[dict]:
        return [{"key": k, "label": v["label"], "description": v["description"],
                 "default": v.get("default", False),
                 "params": v.get("params", {}),
                 # The interface has to say which splits can follow the run's
                 # hold-out fraction, or the box asking for 80/20 is a promise
                 # three of these strategies do not keep.
                 "honours_test_size": v.get("honours_test_size", True),
                 "test_size_note": v.get("test_size_note"),
                 "needs_scaling": v.get("needs_scaling"),
                 "scales": v.get("scales"),
                 # Filter (rank then cut) or wrapper (search using the model), and
                 # whether it sees the outcome. The second decides where the step
                 # has to live: supervised means inside every fold.
                 "kind": v.get("kind"),
                 "supervised": v.get("supervised"),
                 # Which identity mode a strategy needs, so the interface can
                 # disable it rather than let a run die mid-way.
                 "needs_identity": v.get("needs_identity"),
                 "steps": v.get("steps")} for k, v in reg.items()]

    from .modeling import LOO_MAX_LIGANDS

    return {"splits": pack(SPLITS),
            "preprocessing": pack(PREPROCESSING),
            "selection": pack(SELECTORS),
            "test_size": {"default": DEFAULT_TEST_SIZE,
                          "min": MIN_TEST_SIZE, "max": MAX_TEST_SIZE},
            # The metric the inner loop optimises, and the molecule count below
            # which it uses leave-one-out. Both were duplicated as literals in
            # `app.jsx` - the same drift the split notes had, where the interface
            # states a threshold the backend no longer uses.
            "metrics": [{"key": k, **{kk: vv for kk, vv in v.items()}}
                        for k, v in METRICS.items()],
            "metric_default": DEFAULT_METRIC,
            "loo_max_molecules": int(LOO_MAX_LIGANDS),
            "default_preset": default_preset()}


# --------------------------------------------------------------------------- #
# Default mode
#
# The interface has two modes. Expert is every control, as before. Default is
# for someone who has a table and wants models: the screens hide everything
# below, and the run uses this preset. It is defined HERE and served in
# `catalog()` because a preset written into `app.jsx` is a second copy of the
# defaults, and the two copies we already had - `defaultsFrom` crossing every
# `default` flag into four workflows and `default_workflows()` below listing two
# - had already drifted apart.
#
# The choices are the chemist's, not inferred:
#   - one split, y-equidistant (BUNNY SI 6.1.2), so the hold-out covers the
#     outcome range evenly and every selector is compared on the same partition;
#   - four selectors, two filters and two wrappers, because which one finds a
#     model on 20-40 ligands is the actual question;
#   - MVLR, ridge and kNN - one unpenalised linear model whose equation can be
#     read, one shrunk, one non-linear - all on `standard`, which scales, as
#     ridge and kNN need;
#   - a first pass at |r| 0.95, so near-duplicate readings of one property do not
#     each take a slot in the stepwise search;
#   - every kept model tested against a shuffled outcome, so no row in Default
#     mode reads "untested";
#   - COBRA left to the model card (n_cobra 0): at ~3,000 fits a model it is what
#     turns minutes into hours, and it earns its cost on two or three finalists.
# --------------------------------------------------------------------------- #
DEFAULT_MODE_MAX_DESCRIPTORS = 2


def default_preset() -> dict:
    """The run settings Default mode uses, with the interface's wording."""
    selection = ["forward_bic", "stepwise_bidirectional", "correlation_top_k",
                 "mutual_info"]
    n_best = 5
    return {
        "splits": ["y_equidistant"],
        "preprocessing": ["standard"],
        "selection": selection,
        "models": ["ols", "ridge", "knn"],
        "test_size": DEFAULT_TEST_SIZE,
        "prefilter": {"min_variance": 1e-4, "max_correlation": 0.95},
        # Asked on the Workflows screen, pre-filled. Two descriptors is a model a
        # chemist can read and argue with; the one-per-three-training-rows guard
        # still reports when the request goes above it.
        "max_descriptors": DEFAULT_MODE_MAX_DESCRIPTORS,
        "n_best": n_best,
        "n_best_scope": "per_workflow",
        "refine": True,
        "swap_source": "correlated_twins",
        "refine_rounds": 3,
        "validate": True,
        "n_permutations": 50,
        # One splitting x one recipe x len(selection) workflows, n_best each.
        "n_validated": n_best * len(selection),
        "cobra": True,
        "n_cobra": 0,
        "metric": DEFAULT_METRIC,
        "cv_folds": None,
    }


def choose_gap_policy(cov: dict) -> dict:
    """Default mode's answer to "a descriptor is missing for some molecules".

    Of the two policies that never invent a value - drop the molecules with a
    gap, or drop the descriptors with a gap - take the one that keeps more
    MOLECULES. A molecule is the thing a dataset of 20-40 ligands is short of; a
    descriptor library is not short of columns. Ties go to dropping molecules,
    which leaves the descriptor set as the library shipped it.

    Measured on the PyOx example: every one of 38 ligands has a blank in some
    sparse NBO lone-pair column, so dropping molecules keeps NONE while dropping
    the 204 incomplete columns keeps all 38 with 3,084 descriptors. A fixed
    "drop the molecules" default would have stopped the run with nothing to
    model and a message about the user's spreadsheet.

    Counted in molecules rather than rows, because replicate rows of one ligand
    are one molecule; `features.coverage` reports both.
    """
    by_mol = cov.get("n_molecules_if_dropping_ligands")
    by_col = cov.get("n_molecules_if_dropping_columns")
    if by_mol is None or by_col is None:
        return {"gaps": "ligands", "reason": "coverage did not report both counts"}
    n_cols = cov.get("n_incomplete_columns") or 0
    if by_col > by_mol:
        return {"gaps": "columns",
                "reason": (f"dropping the {n_cols} descriptor(s) with a gap keeps "
                           f"{by_col} molecules; dropping the molecules with a gap "
                           f"would keep {by_mol}")}
    return {"gaps": "ligands",
            "reason": (f"dropping the molecules with a gap keeps {by_mol}, as many "
                       f"as dropping the {n_cols} incomplete descriptor(s) would "
                       f"({by_col}), and leaves every descriptor in")}


def default_workflows() -> list[dict]:
    """The combinations pre-ticked in the interface."""
    return [
        {"split": "random", "split_params": {}, "preprocessing": "standard",
         "selection": "forward_bic", "selection_params": {}},
        {"split": "y_equidistant", "split_params": {}, "preprocessing": "standard",
         "selection": "correlation_top_k", "selection_params": {}},
    ]
