# %% [markdown]
# # 4. Sparse MLR and the baselines
#
# This is the module I would most expect to differ from your published
# protocol — compare it against
# `SigmanGroup/BNNY/modeling/linear_modeling_oos_validations_cs1.ipynb`.
#
# Three things to interrogate:
# 1. Does it recover a model you planted, when you know the answer?
# 2. Is the intra-model collinearity limit doing what SI §6.1.2 describes?
# 3. Is the train–validation gap penalty helping or hurting? (On synthetic data
#    it demoted the *correct* model from rank 1 to rank 11.)

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == "notebooks"
                       else Path.cwd()))

import numpy as np
from backend import baselines, splits, sparse_mlr

rng = np.random.default_rng(7)

# %% [markdown]
# ## A dataset where you know the answer
#
# 30 ligands, 12 descriptors. Only `d0` and `d5` matter. `d3` is a deliberate
# near-copy of `d0` (R² ≈ 0.86) — the situation your descriptor swap groups
# exist for, and the situation where "which descriptor did the model pick?" has
# no single right answer.

# %%
N, P = 30, 12
X = rng.normal(0, 1, (N, P))
X[:, 3] = 0.95 * X[:, 0] + 0.3 * rng.normal(0, 1, N)
TRUE = {"d0": 0.42, "d5": 0.24}
y = 0.45 + TRUE["d0"] * X[:, 0] + TRUE["d5"] * X[:, 5] + rng.normal(0, 0.15, N)
names = [f"d{i}" for i in range(P)]

print("planted:  ddG = 0.45 + 0.42*d0 + 0.24*d5 + noise(σ=0.15)")
print(f"R²(d0, d3) = {np.corrcoef(X[:, 0], X[:, 3])[0, 1] ** 2:.3f}"
      "  -> above the 0.5 intra-model limit, so they may never co-occur")

# %% [markdown]
# ## The search
#
# 70/30 train/validation, standard-scaled on training rows only.

# %%
ligands = [f"L{i:02d}" for i in range(N)]
fold = splits.build("y_equidistant", ligands, y, test_size=0.3)[0]
tr = np.array(fold["train_index"])
va = np.array(fold["test_index"])

sc = sparse_mlr.Scaler().fit(X[tr])
A = sc.transform(X)

res = sparse_mlr.search(A[tr], y[tr], A[va], y[va], feature_names=names,
                        max_terms=3, top_n=15)

print(f"{res['n_candidates_evaluated']} candidates, "
      f"{res['n_blocked_by_collinearity']} blocked by the collinearity limit "
      f"(R² ≤ {res['collinearity_limit_r2']})")
print(f"\n{'rank':>4} {'no-pen':>7} {'score':>7} {'R²tr':>6} {'R²va':>6}  equation")
for m in res["models"][:8]:
    print(f"{m['rank']:>4} {m['rank_without_gap_penalty']:>7} "
          f"{m['score']:>7.3f} {m['r2_train']:>6.3f} "
          f"{m['r2_validation']:>6.3f}  {m['equation']}")

# %% [markdown]
# ## Did the collinearity limit hold?

# %%
violations = [m for m in res["models"] if {"d0", "d3"} <= set(m["features"])]
print("models containing both d0 and d3:", len(violations), "(must be 0)")

# %% [markdown]
# ## Where did the true model land?
#
# Note the two rank columns. `rank` uses the gap penalty; `rank_without_gap_penalty`
# does not. If they disagree strongly, the penalty weight is doing real work and
# needs calibrating against your CS I data rather than left at my invented 0.5.

# %%
truth = [m for m in res["models"] if set(m["features"]) == {"d0", "d5"}]
proxy = [m for m in res["models"] if set(m["features"]) == {"d3", "d5"}]
for label, ms in (("true model d0+d5", truth), ("proxy model d3+d5", proxy)):
    if ms:
        m = ms[0]
        print(f"  {label:<20} rank {m['rank']:>2} with penalty, "
              f"{m['rank_without_gap_penalty']:>2} without   "
              f"(R²va {m['r2_validation']:.3f}, gap {m.get('gap', 0):.3f})")
    else:
        print(f"  {label:<20} not in the top {len(res['models'])}")

# %% [markdown]
# ## The ensemble is more informative than the winner
#
# Which descriptors keep reappearing across comparable models? A descriptor in
# most of the top models is a robust finding; one in a single model is a
# coincidence. Your SI makes the same point when it declines to ensemble
# "non-unique models".

# %%
for name, count in res["descriptor_frequency"].items():
    bar = "#" * count
    print(f"  {name:<6} {count:>3}  {bar}")

# %% [markdown]
# ## Sensitivity to the penalty
#
# Sweep it. If the top model changes character across this range, the weight is
# not a detail.

# %%
for penalty in (0.0, 0.25, 0.5, 1.0, 2.0):
    r = sparse_mlr.search(A[tr], y[tr], A[va], y[va], feature_names=names,
                          max_terms=3, gap_penalty=penalty, top_n=1)
    m = r["models"][0]
    print(f"  penalty {penalty:>4}  ->  {m['equation']}"
          f"   (R²tr {m['r2_train']:.2f}, R²va {m['r2_validation']:.2f})")

# %% [markdown]
# ## Baselines
#
# The check from SI §6.4: do the descriptors beat "which class of ligand is
# it?" and Morgan fingerprints? In your paper `type_pyox` alone reached
# Q²_test = 0.663, competitive with the best descriptor model — so this is not
# a formality.

# %%
CLASSES = ["biox", "pyox", "bpy", "phen"]
classes = [CLASSES[i % 4] for i in range(N)]

folds = splits.build("leave_one_ligand_out", ligands, y)

def ols(A_tr, y_tr, A_te):
    return sparse_mlr.predict(sparse_mlr.fit(A_tr, y_tr), A_te)

blocks = {
    "descriptors": (A[:, [0, 5]], ["d0", "d5"]),
    "ligand_class": baselines.onehot_features(classes),
    "mean": baselines.mean_features(N),
}
results = baselines.evaluate(y, folds, blocks, ols)
for label, r in results.items():
    print(f"  {label:<14} Q² {r['q2']:>7}  MAE {r['mae']:.3f}  "
          f"({r['n_features']} features)")

print()
print(baselines.compare(results)["message"])

# %% [markdown]
# ## Make the descriptors lose
#
# Give the class label real predictive power and watch the verdict flip. This is
# the message you want to see when computed descriptors are not earning their
# DFT time.

# %%
class_effect = {"biox": 0.0, "pyox": 0.9, "bpy": -0.6, "phen": 0.3}
y_class = np.array([1.0 + class_effect[c] + rng.normal(0, 0.1)
                    for c in classes])

blocks_c = {
    "descriptors": (A[:, [0, 5]], ["d0", "d5"]),
    "ligand_class": baselines.onehot_features(classes),
    "mean": baselines.mean_features(N),
}
res_c = baselines.evaluate(y_class, folds, blocks_c, ols)
for label, r in res_c.items():
    print(f"  {label:<14} Q² {r['q2']:>7}")
print()
print(baselines.compare(res_c)["message"])

# %% [markdown]
# ## Morgan fingerprints
#
# Needs RDKit and real SMILES. Substitute your screening set.

# %%
try:
    SMILES = ["CC(C)[C@H]1COC(=N1)C1=N[C@@H](C(C)C)CO1"] * (N // 2) + \
             ["c1ccnc(-c2ccccn2)c1"] * (N - N // 2)
    A_fp, fp_names = baselines.morgan_features(SMILES)
    print(f"  {A_fp.shape[1]} non-constant bits from {len(SMILES)} ligands")
    print("  (with 30 ligands almost every bit is constant; that is expected)")
except Exception as exc:
    print("  Morgan features unavailable:", exc)
