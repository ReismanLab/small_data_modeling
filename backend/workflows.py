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
    "stratified_outcome": {
        "label": "Stratified by outcome",
        "description": "Hold-out matched on the outcome distribution, so low and "
                       "high performers appear in both sets.",
        "default": True,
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
        perm = rng.permutation(idx)
        cut = max(1, int(round(cfg["test_size"] * n)))
        test, train = perm[:cut], perm[cut:]

    elif strategy == "stratified_outcome":
        labels = _bin_labels(y, int(cfg["n_bins"]))
        target = max(1, int(round(cfg["test_size"] * n)))
        picked: list[int] = []
        # one from each bin first, so every part of the range is represented,
        # then round-robin until the requested hold-out size is reached
        queues = [list(rng.permutation(idx[labels == lab])) for lab in np.unique(labels)]
        while len(picked) < target and any(queues):
            for q in queues:
                if q and len(picked) < target:
                    picked.append(q.pop())
        test = np.array(sorted(picked), dtype=int)
        train = np.setdiff1d(idx, test)
        record["bins"] = {int(l): int((labels == l).sum()) for l in np.unique(labels)}
        record["requested_test_size"] = cfg["test_size"]

    elif strategy == "scaffold":
        scaffolds = [chem.murcko_scaffold(s) for s in table["ligand_smiles"]]
        groups: dict[str, list[int]] = {}
        for i, sc in enumerate(scaffolds):
            groups.setdefault(sc, []).append(i)
        train, test, note = _group_holdout(groups, n, float(cfg["test_size"]), rng)
        record["n_scaffolds"] = len(groups)
        record["rdkit_used"] = chem.rdkit_available()
        record["largest_scaffold_share"] = round(
            max(len(v) for v in groups.values()) / n, 3)
        if note:
            record["fallback"] = note

    elif strategy == "cluster":
        labels = _kmeans(X, int(cfg["n_clusters"]), rng)
        groups = {str(c): idx[labels == c].tolist() for c in np.unique(labels)}
        train, test, note = _group_holdout(groups, n, float(cfg["test_size"]), rng)
        record["cluster_sizes"] = {k: len(v) for k, v in groups.items()}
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

    else:
        raise ValueError(f"Unknown split strategy '{strategy}'")

    record.update(n_train=int(len(train)), n_test=int(len(test)),
                  train_index=train.tolist(), test_index=test.tolist())
    if len(train) < 5:
        raise ValueError(f"Split '{strategy}' leaves only {len(train)} training rows")
    return train, test, record


def _group_holdout(groups: dict[str, list[int]], n: int, test_size: float,
                   rng) -> tuple[np.ndarray, np.ndarray, str | None]:
    """Hold out whole groups, smallest first, without emptying the training set.

    If the groups cannot give a usable split - one scaffold covering everything,
    or RDKit missing so every ligand looks identical - fall back to a random
    split and say so, rather than failing or returning something nonsensical.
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
        perm = rng.permutation(idx)
        return (perm[target:], perm[:target],
                f"only {len(groups)} usable group(s) for {n} ligands, so a random "
                f"split was used instead")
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
        self.record: dict = {"steps": [], "removed": {}}

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        cols = list(df.columns)
        work = df.copy()
        # impute with the training median so a stray gap cannot break a fit
        self.medians = work.median(numeric_only=True)
        work = work.fillna(self.medians).fillna(0.0)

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
                drop = self._correlated(work[cols], thr)
                cols = [c for c in cols if c not in drop]
                self.record["steps"].append({"op": op, "threshold": thr, "dropped": len(drop)})
                self.record["removed"][f"correlated_gt_{thr}"] = drop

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
                self.record["steps"].append({"op": op, "method": method})

        self.keep = cols
        self.record["n_in"] = int(df.shape[1])
        self.record["n_out"] = len(cols)
        self.record["kept_columns"] = cols
        return self

    @staticmethod
    def _correlated(df: pd.DataFrame, thr: float) -> list[str]:
        """Greedy: walk columns in order, drop any that duplicates an earlier keeper."""
        if df.shape[1] < 2:
            return []
        corr = np.nan_to_num(np.abs(np.corrcoef(df.to_numpy(float), rowvar=False)))
        cols = list(df.columns)
        keep_pos: list[int] = []
        drop: list[str] = []
        for j, c in enumerate(cols):
            if any(corr[j, k] > thr for k in keep_pos):
                drop.append(c)
            else:
                keep_pos.append(j)
        return drop

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.reindex(columns=self.keep)
        out = out.fillna(self.medians.reindex(self.keep)).fillna(0.0)
        if self.centre is not None:
            out = (out - self.centre) / self.spread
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
}


def select_features(method: str, params: dict, Xtr: pd.DataFrame,
                    ytr: np.ndarray) -> tuple[list[str], dict]:
    """Return (chosen columns, record with the score of every candidate)."""
    cfg = {**SELECTORS[method]["params"], **(params or {})}
    cols = list(Xtr.columns)
    A = Xtr.to_numpy(float)
    record: dict = {"method": method, "params": cfg, "n_candidates": len(cols)}

    if method == "none":
        chosen, scores = cols, {}

    elif method == "correlation_top_k":
        scores = {c: abs(_pearson(A[:, j], ytr)) for j, c in enumerate(cols)}
        k = min(int(cfg["k"]), len(cols))
        chosen = sorted(cols, key=lambda c: -scores[c])[:k]

    elif method == "forward_bic":
        chosen, scores, record["path"] = _forward_bic(A, ytr, cols,
                                                     int(cfg["max_features"]))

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

    else:
        raise ValueError(f"Unknown selection method '{method}'")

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
    n = len(y)
    chosen: list[int] = []
    best_bic = _bic(float(((y - y.mean()) ** 2).sum()), n, 0)
    path = [{"step": 0, "added": None, "bic": round(best_bic, 3), "n_features": 0}]
    scores: dict[str, float] = {}
    remaining = list(range(len(cols)))

    while len(chosen) < min(max_features, len(cols), max(1, n // 3)):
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
        {"split": "stratified_outcome", "split_params": {}, "preprocessing": "standard",
         "selection": "correlation_top_k", "selection_params": {}},
    ]
