"""The three user-facing choices: how to split, how to preprocess, how to select.

Each choice is an entry in a registry dict. The GUI reads the registry and
draws itself, so adding a new strategy here makes it appear in the interface
with no front-end change.

Everything is fit on training data only and returns a record of what it did,
so a fitted workflow can be replayed exactly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import chem

# =========================================================================== #
# 1. splitting
# =========================================================================== #
SPLITS: dict[str, dict] = {
    "random": {
        "label": "Random hold-out",
        "description": "Shuffle and keep a fraction aside. The usual baseline.",
        "default": True,
        "params": {"test_size": 0.2, "seed": 0},
    },
    "y_equidistant": {
        "label": "Spread evenly over the outcome range (y-equidistant)",
        "description": "The BUNNY default (SI 6.1.2). Ligands are ordered by "
                       "outcome and every k-th one held out, so the test set "
                       "covers low, middle and high selectivity exactly evenly. "
                       "Deterministic - the seed only shifts where the count "
                       "starts.",
        "default": True,
        "params": {"test_size": 0.2, "seed": 0},
    },
    # Kept because past runs name it, and because it is a reasonable split - but
    # it is *not* the paper's. It bins ligands and then picks at random inside
    # each bin, so coverage of the range is approximate and the result moves with
    # the seed. y_equidistant orders and counts, which is exact.
    "stratified_outcome": {
        "label": "Binned by outcome, random within each bin",
        "description": "Bins ligands by outcome and samples inside each bin, so "
                       "low and high performers appear in both sets - but not at "
                       "even intervals. Prefer y-equidistant, which is the "
                       "published procedure.",
        "default": False,
        "params": {"test_size": 0.2, "seed": 0, "n_bins": 4},
    },
    "scaffold": {
        "label": "Scaffold split (hardest)",
        "description": "Test ligands share no Bemis-Murcko scaffold with training "
                       "ligands. Measures extrapolation to new ligand families.",
        "default": False,
        "params": {"test_size": 0.2, "seed": 0},
    },
    "cluster": {
        "label": "Descriptor-space clusters",
        "description": "Cluster ligands on descriptors, hold out whole clusters.",
        "default": False,
        "params": {"test_size": 0.2, "seed": 0, "n_clusters": 5},
    },
    "leave_group_out": {
        "label": "Leave a group out",
        "description": "Hold out all rows sharing a value of a chosen column "
                       "(e.g. experiment batch or paper).",
        "default": False,
        "params": {"group_column": "", "held_out_value": ""},
    },
    "all_train": {
        "label": "No hold-out (cross-validation only)",
        "description": "Use every ligand for training and judge by cross-validation. "
                       "For very small datasets.",
        "default": False,
        "params": {},
    },
}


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


def make_split(strategy: str, params: dict, table: pd.DataFrame,
               X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (train_idx, test_idx, record)."""
    cfg = {**SPLITS[strategy]["params"], **(params or {})}
    n = len(y)
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    idx = np.arange(n)
    record: dict = {"strategy": strategy, "params": cfg, "n_total": n}

    if strategy == "all_train":
        train, test = idx, np.array([], dtype=int)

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
        record["grouped_by_ligand"] = True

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
        record["grouped_by_ligand"] = True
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
        record["grouped_by_ligand"] = True

    elif strategy == "scaffold":
        scaffolds = [chem.murcko_scaffold(s) for s in table["ligand_smiles"]]
        groups: dict[str, list[int]] = {}
        for i, sc in enumerate(scaffolds):
            groups.setdefault(sc, []).append(i)
        by_ligand = ligand_groups(table)
        train, test, note = _group_holdout(groups, n, float(cfg["test_size"]), rng,
                                          by_ligand)
        record["n_ligands"] = len(by_ligand)
        record["grouped_by_ligand"] = True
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
        record["grouped_by_ligand"] = True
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
        by_ligand = ligand_groups(table)
        shared = sorted(k for k, rows in by_ligand.items()
                        if set(rows) & set(test.tolist()) and set(rows) & set(train.tolist()))
        record["grouped_by_ligand"] = not shared
        record["ligands_on_both_sides"] = shared
        if shared:
            # Deliberate for leave-one-reaction-out - the question is whether one
            # reaction predicts another for the *same* ligand - but it is still a
            # ligand seen in training, so it must not pass unremarked.
            record["warning"] = (
                f"{len(shared)} ligand(s) appear in both train and test because "
                f"'{col}' varies within a ligand. That is the intended question "
                f"for leave-one-reaction-out, but the hold-out is then not a test "
                f"on unseen ligands and its score is not comparable with the "
                f"other splits.")

    else:
        raise ValueError(f"Unknown split strategy '{strategy}'")

    record.update(n_train=int(len(train)), n_test=int(len(test)),
                  train_index=train.tolist(), test_index=test.tolist())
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
        "default": True,
        "steps": [{"op": "drop_constant"},
                  {"op": "drop_correlated", "threshold": 0.95},
                  {"op": "scale", "method": "zscore"}],
    },
    "minimal": {
        "label": "Minimal",
        "description": "Drop constant descriptors and z-score. Keeps correlated pairs.",
        "default": False,
        "steps": [{"op": "drop_constant"}, {"op": "scale", "method": "zscore"}],
    },
    "strict_pruning": {
        "label": "Strict pruning",
        "description": "Also drop pairs correlated above 0.85. Fewer, less redundant "
                       "descriptors - better for interpretable linear models.",
        "default": False,
        "steps": [{"op": "drop_constant"},
                  {"op": "drop_correlated", "threshold": 0.85},
                  {"op": "scale", "method": "zscore"}],
    },
    "robust": {
        "label": "Robust to outliers",
        "description": "Median / interquartile scaling instead of mean / std.",
        "default": False,
        "steps": [{"op": "drop_constant"},
                  {"op": "drop_correlated", "threshold": 0.95},
                  {"op": "scale", "method": "robust"}],
    },
    "raw": {
        "label": "No preprocessing",
        "description": "Pass descriptors through untouched (tree models do not need scaling).",
        "default": False,
        "steps": [{"op": "drop_constant"}],
    },
}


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
            out = (out - self.centre_all.reindex(cols)) / self.spread_all.reindex(cols)
        return out.astype(float)


# =========================================================================== #
# 3. feature selection
# =========================================================================== #
SELECTORS: dict[str, dict] = {
    "none": {
        "label": "Use all descriptors",
        "description": "No selection. Fine for tree and kernel models.",
        "default": False,
        "params": {},
    },
    "correlation_top_k": {
        "label": "Top-k by correlation",
        "description": "Rank descriptors by |correlation| with the outcome and keep the best k.",
        "default": True,
        "params": {"k": 8},
    },
    "forward_bic": {
        "label": "Forward stepwise (BIC)",
        "description": "Add descriptors one at a time while the Bayesian information "
                       "criterion improves. Yields small, defensible linear models.",
        "default": True,
        "params": {"max_features": 6},
    },
    "lasso": {
        "label": "LASSO selection",
        "description": "Keep descriptors with non-zero LASSO coefficients "
                       "(penalty chosen by cross-validation).",
        "default": False,
        "params": {"max_features": 12},
    },
    "random_forest": {
        "label": "Random-forest importance",
        "description": "Keep the k most important descriptors according to a forest. "
                       "Catches non-linear relevance.",
        "default": False,
        "params": {"k": 10},
    },
    "mutual_info": {
        "label": "Mutual information",
        "description": "Rank by mutual information with the outcome; captures "
                       "monotone and non-monotone dependence.",
        "default": False,
        "params": {"k": 10},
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
                    max_descriptors: int | None = None) -> tuple[list[str], dict]:
    """Return (chosen columns, record with the score of every candidate)."""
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
def catalog() -> dict:
    def pack(reg: dict) -> list[dict]:
        return [{"key": k, "label": v["label"], "description": v["description"],
                 "default": v.get("default", False),
                 "params": v.get("params", {}),
                 "steps": v.get("steps")} for k, v in reg.items()]

    return {"splits": pack(SPLITS),
            "preprocessing": pack(PREPROCESSING),
            "selection": pack(SELECTORS)}


def default_workflows() -> list[dict]:
    """The combinations pre-ticked in the interface."""
    return [
        {"split": "random", "split_params": {}, "preprocessing": "standard",
         "selection": "forward_bic", "selection_params": {}},
        {"split": "y_equidistant", "split_params": {}, "preprocessing": "standard",
         "selection": "correlation_top_k", "selection_params": {}},
    ]
