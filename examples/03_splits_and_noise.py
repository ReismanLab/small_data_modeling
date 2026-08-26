# %% [markdown]
# # 3. Splits and the noise floor
#
# Two claims to test here, both of which change what a reported R² means.
#
# 1. **Row-wise splitting flatters a model** when one ligand occupies several
#    rows — which is your CS II shape, two reactions pooled with a `rxn`
#    indicator. This notebook measures how much.
# 2. **Replicates put a ceiling on model quality.** Below that ceiling, a better
#    R² is noise, not progress.

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == "notebooks"
                       else Path.cwd()))

import numpy as np
from backend import replicates, splits, sparse_mlr

rng = np.random.default_rng(11)

# %% [markdown]
# ## A dataset with the CS II shape
#
# 20 ligands, each measured in two reactions, plus 3 replicates of each
# measurement. Descriptors depend on the ligand only — which is the whole
# reason row-wise splitting leaks.

# %%
N_LIG, N_RXN, N_REP = 20, 2, 3
SIGMA = 0.12                      # experimental noise, kcal/mol

ligands = [f"L{i:02d}" for i in range(N_LIG)]
D = {lg: rng.normal(0, 1, 6) for lg in ligands}          # descriptors per ligand
true_effect = np.array([0.55, -0.30, 0.0, 0.0, 0.0, 0.0])

rows = []
for lg in ligands:
    for rxn in range(N_RXN):
        truth = 1.0 + D[lg] @ true_effect + 0.15 * rxn
        for _ in range(N_REP):
            rows.append((lg, rxn, truth + rng.normal(0, SIGMA)))

groups = [r[0] for r in rows]
X = np.array([np.append(D[r[0]], r[1]) for r in rows])   # last column = rxn
y = np.array([r[2] for r in rows])
print(f"{len(rows)} rows, {N_LIG} ligands, {X.shape[1]} columns "
      f"(5 noise descriptors + 1 real pair + rxn)")

# %% [markdown]
# ## How much does a row-wise split flatter you?
#
# Same data, same model. The only difference is whether the split respects
# ligands. A row-wise split puts some of a ligand's replicates in training and
# the rest in test — so the model is asked to predict a number it has already
# seen twice.

# %%
def fit_and_score(train_idx, test_idx):
    sc = sparse_mlr.Scaler().fit(X[train_idx])
    A = sc.transform(X)
    beta = sparse_mlr.fit(A[train_idx], y[train_idx])
    pred = sparse_mlr.predict(beta, A[test_idx])
    return sparse_mlr.r2(y[test_idx], pred)

# grouped: our splits module
grouped = splits.build("random", groups, y, test_size=0.3, seed=0)[0]
grouped_r2 = fit_and_score(np.array(grouped["train_index"]),
                           np.array(grouped["test_index"]))

# row-wise: what a naive implementation does
perm = rng.permutation(len(y))
cut = int(0.3 * len(y))
rowwise_r2 = fit_and_score(perm[cut:], perm[:cut])

print(f"  grouped by ligand   test R² = {grouped_r2:.3f}")
print(f"  split by row        test R² = {rowwise_r2:.3f}")
print(f"\n  the row-wise number is inflated by "
      f"{rowwise_r2 - grouped_r2:+.3f} R², for free")

# %% [markdown]
# Run that a few times with different seeds. The gap is not always large, but it
# is always in the same direction, and it is invisible unless you look for it.
# This is R9 in `PLAN.md`.

# %%
gaps = []
for seed in range(10):
    g = splits.build("random", groups, y, test_size=0.3, seed=seed)[0]
    gr = fit_and_score(np.array(g["train_index"]), np.array(g["test_index"]))
    p = np.random.default_rng(seed).permutation(len(y))
    rw = fit_and_score(p[cut:], p[:cut])
    gaps.append(rw - gr)
print("inflation over 10 seeds:", np.round(gaps, 3))
print(f"mean {np.mean(gaps):+.3f}, and positive in "
      f"{sum(1 for g in gaps if g > 0)}/10 draws")

# %% [markdown]
# ## The invariant
#
# Every split in the module is grouped. Confirm no ligand ever appears on both
# sides, for every strategy — including the leave-one-out family.

# %%
classes = {lg: ["biox", "pyox", "bpy", "phen"][i % 4]
           for i, lg in enumerate(ligands)}
subs = {lg: ["Ph", "iPr", "Cy"][i % 3] for i, lg in enumerate(ligands)}

for strategy, kw in (("y_equidistant", {}), ("kennard_stone", {"X": X}),
                     ("random", {}), ("leave_one_ligand_out", {}),
                     ("leave_one_class_out", {"classes": classes}),
                     ("leave_one_substituent_out", {"substituents": subs})):
    folds = splits.build(strategy, groups, y, **kw)
    clean = all(not (set(f["train_ligands"]) & set(f["test_ligands"]))
                for f in folds)
    print(f"  {strategy:<27} {len(folds):>2} fold(s)   no overlap: {clean}")

# %% [markdown]
# ## Pooled Q², the way SI §6.4 computes it
#
# Pooling predictions across held-out folds, rather than averaging per-fold R²,
# is what makes leave-one-out comparable with a single hold-out. Note how much
# harder leave-one-class-out is than a random split — that is the extrapolation
# question, and it is the one worth reporting.

# %%
def predict_fold(f):
    tr, te = np.array(f["train_index"]), np.array(f["test_index"])
    sc = sparse_mlr.Scaler().fit(X[tr])
    A = sc.transform(X)
    beta = sparse_mlr.fit(A[tr], y[tr])
    return te, y[te], sparse_mlr.predict(beta, A[te])

for strategy, kw in (("leave_one_ligand_out", {}),
                     ("leave_one_class_out", {"classes": classes}),
                     ("leave_one_substituent_out", {"substituents": subs})):
    folds = splits.build(strategy, groups, y, **kw)
    pooled = splits.pooled_predictions(folds, predict_fold)
    print(f"  {strategy:<27} Q² {pooled['q2']:>7}  MAE {pooled['mae']:.3f}  "
          f"over {pooled['n']} held-out rows in {pooled['n_folds']} folds")

# %% [markdown]
# ## The noise floor
#
# Now the ceiling. Replicate groups are (ligand, reaction) pairs — the thing
# actually repeated. σ should come back near the planted 0.12.

# %%
rep_groups = [f"{r[0]}|rxn{r[1]}" for r in rows]
noise = replicates.summarise(rep_groups, y)

print(f"  planted σ           {SIGMA}")
print(f"  recovered σ         {noise['sigma']}  "
      f"95% CI {noise['sigma_ci95']}  (df = {noise['df']})")
print(f"  MAE floor           {noise['mae_floor']}")
print(f"  R²_max              {noise['r2_max']}  CI {noise['r2_max_ci95']}")
print(f"\n  {noise['message']}")

# %% [markdown]
# **The number that matters.** R²_max says what the best possible model would
# score on this data. Compare your model against that, not against 1.0.

# %%
folds = splits.build("leave_one_ligand_out", rep_groups, y)
pooled = splits.pooled_predictions(folds, predict_fold)
v = replicates.verdict(pooled["mae"], pooled["q2"], noise)
for k in ("mae", "mae_floor", "r2", "r2_max", "at_noise_floor",
          "mae_over_floor"):
    print(f"  {k:<16} {v[k]}")
print("\n ", v["message"])

# %% [markdown]
# ## Suppression when replication is thin
#
# σ from two measurements is not an estimate. Below 5 degrees of freedom the
# module reports nothing and says why, rather than printing a confident-looking
# ceiling built on one number.

# %%
thin = replicates.summarise(["A", "A", "B", "C", "D"], [1.0, 1.1, 2.0, 3.0, 4.0])
print("usable:", thin["usable"], "| df:", thin["df"], "| r2_max:", thin["r2_max"])
print(thin["message"])

# %% [markdown]
# ## Things to try
#
# - Set `N_REP = 1` and confirm the noise floor disappears entirely.
# - Set `SIGMA = 0.4` and watch R²_max collapse — at some point no model can
#   be good, and the tool should say so rather than blaming the descriptors.
# - Set `SIGMA = 0.4` and watch R²_max collapse — at some point no model can
#   be good, and the tool should say so rather than blaming the descriptors.
#
# ## The null test
#
# Break the relationship between X and y entirely, and every split should
# report Q² at or below zero. A split that finds signal in noise is leaking.
#
# **Be careful constructing the null.** My first attempt at this cell kept a
# `rxn` offset in `y` while `rxn` was still a column of `X` — so the model could
# legitimately predict part of `y`, Q² came back at +0.12, and it looked like a
# leak. It was a badly built null. The outcome has to be independent of *every*
# column you hand the model.

# %%
y_backup = y.copy()
y_null = rng.normal(1.0, 0.5, len(rows))     # independent of X, including rxn

results = {}
try:
    y = y_null
    for strategy, kw in (("random", {}), ("leave_one_ligand_out", {}),
                         ("leave_one_class_out", {"classes": classes}),
                         ("leave_one_substituent_out", {"substituents": subs})):
        folds = splits.build(strategy, groups, y, **kw)
        results[strategy] = splits.pooled_predictions(folds, predict_fold)["q2"]
finally:
    y = y_backup

for strategy, q2 in results.items():
    flag = "" if q2 is None or q2 <= 0.05 else "   <-- INVESTIGATE"
    print(f"  {strategy:<27} Q² on a true null: {q2:>7}{flag}")

print("\nAll at or below zero is the expected result: 12 descriptors fitted to "
      "\n20 ligands of noise should predict nothing out of sample.")

# %% [markdown]
# Note that this is *not* the y-randomisation test the pipeline needs. This
# checks the splits. The real test — shuffle the outcomes, run the entire
# workflow search including feature selection, and confirm nothing earns a
# passing verdict — is milestone M2 and is not implemented yet. Until it is,
# treat any "pass" as provisional.
