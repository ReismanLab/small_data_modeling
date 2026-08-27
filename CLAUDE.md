# CLAUDE.md

Context for working on this repository. Read `PLAN.md` for milestones and
`VERIFY.md` for how to distrust the code; this file is the things you should not
have to rediscover.

## What this is for

A pipeline a non-programmer can drive from a browser, correlating **N,N-bidentate
ligand** descriptors with enantioselectivity and yield, with a provenance chain
good enough that any number can be traced back to the data and code that made it.

**"NN" means N,N-bidentate ligands, not neural networks.** The folder name has
misled before. Model families are chosen for 25–60 ligand datasets: sparse
linear, trees, Gaussian processes.

Machine learning is **delegated to ROBERT** (`pip install robert`,
Dalmau & Alegre-Requena, *WIREs Comput. Mol. Sci.* 2024, 14, e1733). What lives
here is what has no equivalent elsewhere: descriptor-library management, ΔΔG‡
handling, stereochemical integrity, chemically meaningful splits, experimental
noise as a ceiling on model quality, and the provenance chain over all of it.

Validation target is the **BUNNY paper** — the user's own:
Gutiérrez-Valencia, Schleinitz, Wild et al., *ACS Catal.* 2026,
[10.1021/acscatal.6c02585](https://doi.org/10.1021/acscatal.6c02585); dataset
[10.5281/zenodo.19224101](https://doi.org/10.5281/zenodo.19224101). Its SI is
the source for every convention below. Full attribution in `REFERENCES.md`.

## Standing instruction

**Keep the code as simple as possible.** This is a tool for chemists, not a
framework. Prefer a readable function over a clever one. Comments should explain
*why* a guard exists, because the guards are the point — most of them exist
because a specific silent failure was found and fixed.

## Domain facts that cost time to rediscover

**ΔΔG‡ is the modelling target**, ee shown alongside:

```
ΔΔG‡ = R·T·ln[(100 + ee) / (100 − ee)]      R = 1.987204259e-3 kcal/mol/K
                                             T = 298.15 K
```

Verified against SI Table S15: +71% ee → 1.04, −79% → −1.26 kcal/mol. **Sign
convention: positive is the enantiomer obtained with an (R,R) ligand.** The
transform diverges at 100% ee, which is refused outright — a measurement of
exactly 100% is a detection limit, not a number.

`R_KCAL` is written as `8.314462618 / 4184` — the SI-exact gas constant over the
thermochemical calorie — so its digits cannot drift from their source. **The
paper truncated R to 0.001987**, so its own `ddg` column runs 1.03e-4 lower in
relative terms (≤1.6e-4 kcal/mol over Case Study I). Chemically irrelevant, but
larger than a float tolerance, so **M1c's coefficient comparison must allow for
it**. Table S15 quotes two decimals and cannot tell the constants apart;
`test_ddg_agrees_with_the_papers_own_ddg_column` can, by checking that rescaling
with their R reconciles the two columns exactly. That test reads
`data/incoming/hydride_...xlsx` and skips when it is absent.

**Ligand identity is the RDKit canonical SMILES.** Everything keys on it:
descriptor lookup, coverage, replicate grouping, split grouping, enantiomer
detection. There is deliberately no text-matching fallback — `c1ccncc1` and
`C1=CC=CN=C1` are the same pyridine and text comparison says otherwise, which
presents as "ligand missing from the library" rather than as a broken tool.
Canonicalisation does **not** unify tautomers, protonation states or salts;
`backend/matching.py` diagnoses those.

**The three BUNNY libraries** (`data/features/bunny_{nih2,nif2,free_ligand}/`),
1068 rows each:

| | columns | condensations |
|---|---|---|
| `bunny_nih2` (square planar) | 515 | Boltz, min, max, low_E |
| `bunny_nif2` (tetrahedral) | 515 | Boltz, min, max, low_E |
| `bunny_free_ligand` | 252 | min, max, **avg** |

Ligand column is `SMILES`, names in `id`, classes in `ligand_class`. They ship
as `.xlsx` (~4.9 MB each), not CSV or parquet. The free
ligand uses an unweighted mean, not a Boltzmann average, so its descriptors are
**not** comparable with the complexes condensation-for-condensation. It is also
not a relaxed structure: single points on the complex geometry with the metal
deleted.

**BUNNY stores one enantiomer per constitution; the experimental sheets record
the one actually used.** Measured 2026-08-26 on `bunny_nih2`: of 440 chiral
entries, 436 (99.1%) have no mirror image in the library. Sensible — achiral
scalar descriptors are identical for both enantiomers, so storing both is
redundant. But the case-study sheets record the configuration that went in the
flask, so **descriptor lookup must fold enantiomers onto the library's stored
configuration or ligands simply vanish.** On `CS1_combined_ddg_yield_cut` this is
4 of 17 ligands: coverage reports 13/17 in all three libraries, and
`features.diagnose_absent` correctly names the cause as `stereochemistry` with
`n_genuinely_absent: 0` for every one.

**Descriptor lookup therefore folds enantiomers** — `FeatureSet.resolve` falls
back to the mirror image on a miss, on by default, `rows_for(...,
fold_enantiomers=False)` to switch off. For a descriptor that is invariant under
reflection this is *exact*, not an approximation.

**48 of the 512 descriptors are not invariant, and are not transferred.**
Reflection permutes the octant and quadrant labels: `%Vbur_Ni_octant_+,+,+` for
an (R,R) ligand is a different octant for the (S,S) one. Which permutation
depends on BUNNY's own axis convention, which cannot be recovered from a SMILES,
so `rows_for` blanks those 32 octant + 16 quadrant columns for a mirror-resolved
ligand and the ordinary missing-descriptor path takes over. Consequence on
`CS1_combined_ddg_yield_cut`:

| set | covered, all descriptors | mirror-resolved | note |
|---|---|---|---|
| `bunny_nih2` | 13/17 | 4 | the 4 are blank in 48 handed columns |
| `bunny_nif2` | 13/17 | 4 | same |
| `bunny_free_ligand` | **17/17** | 4 | has no octant/quadrant descriptors |

All four descriptors in the published Case Study I equations
(`NMR_shift_C2_min`, `%Vbur_Ni_3.5Å_min`, `SASA_surface_area(Å²)_max`,
`Sterimol_B5_N2_Ni(Å)_morfeus_min`) are handedness-invariant, so **M1c has all 17
ligands**. Folding is always recorded — `build_matrix`'s manifest names the
ligands served this way and the columns it cost them.

**The two complexes are not interchangeable.** SI §6.1.4: NiH₂ gave the best
Case Study I models (test MAE 0.10 kcal/mol vs 0.19 NiF₂, 0.17 free ligand),
while Case Study II's retained models all used NiF₂. Comparing descriptor sets
is a real experiment, not a formality.

**N1/N2 convention** (SI §4.3.1): N2 is the sterically bulkier position by
buried-volume hemispheres with Ni at the centre of a 5 Å sphere; C1/C2 follow
their nitrogens. **Exception:** for PyOx ligands N1 is the aromatic nitrogen and
N2 the aliphatic one.

**Descriptor names vary along four axes**, which `backend/names.py` parses to
build swap groups: conformer condensation, site (N1/N2/C1/C2/Ni), buried-volume
radius (2.0–4.0 Å), and model complex. **Groups overlap** — a descriptor is a
sibling along every axis at once, and refinement uses the union.

Column names contain commas, parentheses and non-ASCII (`%Vbur_Ni_octant_–,+,–_min`,
`SASA_surface_area(Å²)_max`). They are sanitised reversibly before anything else
sees them; never mangle them irreversibly.

**There are two hold-out statistics and they are not interchangeable.**
`metrics.score()["r2"]` references the held-out set's **own** mean - this is what
`sklearn.r2_score` reports, so it is the number comparable with a published
R²_test. `metrics.q2_external()` references the **training** mean, and is what
`validity.assess` uses for the verdict. On a real 17-ligand run they differed by
**0.63** (Q² 0.40 against R² −0.23: "explains 40% of the variance" versus "worse
than useless"). The model card used to show one and the parity plot the other,
both labelled "hold-out R2", which is how a gap that size went unnoticed. Both
are now shown side by side, and a gap over 0.1 raises a warning. A gap means the
held-out ligands are not centred like the training set - too few of them, or a
split that put the extremes on one side.

**The descriptor limit is one per three training rows** (`workflows.descriptor_cap`,
`ROWS_PER_DESCRIPTOR = 3`), applied to **every** selector and reported with its
reason. It used to live inside `_forward_bic`'s loop condition, where it silently
overrode each selector's own `max_features`: with 17 training ligands the cap is
5, so forward-BIC's 6 and LASSO's 12 both became 5 and every model looked as
though it had independently chosen 5 descriptors. It is overridable per run
(`spec["max_descriptors"]`, blank in the interface = the default), and raising it
above the guard is recorded and flagged rather than applied quietly.

**The hold-out split and the train/validation split are different objects, and
the second was the neglected one.** The hold-out is the outer split, configured
per workflow, grouped by ligand. The train/validation split is the *inner* loop:
it scores every candidate, picks the descriptors, and drives the swap search.
`GroupKFold(n_splits=k)` was constructed with **no `shuffle` and no
`random_state`**, so:

- the fold assignment fell out of the **row order of the spreadsheet**;
- the seed had no effect on it at all, which made the variability invisible as
  well as unaddressed;
- nothing balanced the outcome across folds, so a fold could hold only low-ee
  ligands and its model be fitted on a truncated range.

Measured on 13 real ligands with selection refitted per fold, CV R² ran from
**−0.53 to +0.69** over fold assignments — spread 1.22, sd 0.17, i.e. more than
the signal. Three things follow.

- **Balancing the folds on the outcome does not fix it.** Measured over 60
  assignments: unbalanced 0.487 ± **0.172**, balanced 0.468 ± **0.219** —
  marginally *worse*, about 3 standard errors, so not noise. Forcing an extreme
  ligand into every fold puts a hard case in every fold. Balancing is kept
  (`cv_folds` balances by default) because it makes each fold's score
  interpretable and stops a fold being fitted on a truncated range, **not**
  because it stabilises anything. Do not claim otherwise.
- **Averaging over repeats helps, sub-√n.** The repeats share the data, so the
  mean of 5 still varied by 0.155 sd over 40 independent tries against the 0.098
  that √5 would predict.
- **Leave-one-ligand-out has no arbitrary choice at all** — +0.5411 for every
  seed, exactly — and on 13 ligands costs 13 fits against 25 for five repeats of
  5-fold, so it is stabler *and* cheaper. `modeling.choose_cv` therefore selects
  it below `LOO_MAX_LIGANDS = 25`, records the reason, and 5-fold × 5 repeats
  above that.

**The inner protocol is chosen once from the ligand count and then left alone.**
It is deliberately not tunable, and `spec["cv_folds"]` is an override rather than
a knob to optimise: choosing the fold assignment that scores best is exactly how
an optimistic estimate is manufactured. `results["cross_validation"]` records
folds, repeats, the reason, and `tuned: false`.

**Consequence for refinement:** `min_gain` was a flat 0.005 while the criterion's
own sd across fold assignments was ~0.17 — thirty times larger — so swaps were
being accepted for nothing. It is now the standard error of the criterion over
`n_repeats` assignments, measured on the starting model and reported as
`criterion_noise_std` and `min_gain_reason`.

**`stratified_outcome` is not the paper's y-equidistant split, and both now
exist.** `y_equidistant` (default, BUNNY SI §6.1.2) orders ligands by outcome and
takes every k-th, so coverage of the range is exactly even and the seed only
shifts the starting offset. `stratified_outcome` bins ligands and samples at
random inside each bin: approximately even coverage, a different partition for
every seed. They were being conflated in conversation; the code now labels the
binned one "Binned by outcome, random within each bin" and points at the other.

**Cross-validation is nested, and it has to be.** Feature selection and
preprocessing are refitted inside every fold (`pipeline.fold_prepare` →
`modeling.cv_predictions(prepare=...)`), and the folds are grouped by ligand
(`modeling.cv_folds`). Selection used to run once on the whole training set,
outside the loop; measured on a real 13-row, 178-descriptor run that was worth
**+0.10** on the headline figure, and — the number that matters — it lifted the
CV R² of a **shuffled** outcome to a median of **+0.66** (best of 20: +0.87)
against **−3.59** for the nested protocol. So the old CV R² had a null near +0.66,
not 0, which is why 0.98 was not a predictive accuracy. Each model reports
`cv_r2_selection_outside` beside `cv_r2` so old runs stay interpretable and the
gap stays visible. `test_a_pure_noise_outcome_does_not_cross_validate_well` is
the guard.

**Every split is grouped by ligand — including the inner CV, and including the
fallbacks.** Three separate holes were found and closed: `make_split`'s `random`
and `stratified_outcome` were row-wise; `cluster` clustered *rows*, so one
ligand's rows could land in different clusters; and `_group_holdout`'s fallback
was a row-wise permutation, which reintroduced the leak precisely when grouping
had already failed. `leave_group_out` still puts a ligand on both sides when the
group column varies within a ligand — that is the point of
leave-one-reaction-out — but it now records `grouped_by_ligand: false` and warns
that the score is not comparable with the other splits.

**Descriptor swapping draws on the near-duplicates preprocessing pruned, not on
the declared group** (`spec["swap_source"]`, default `correlated_twins`). The
substitution that means something is the twin that was discarded *for being a
twin*: it measures the same property the model already found useful, so the
question is "which reading of this fits better", not "does any other descriptor
fit better". `Preprocessor.record["twin_of"]` maps each dropped column to the
keeper it duplicated most closely, and `prefilter` records the same thing;
`pipeline` merges both maps, since whichever pass prunes at the tighter threshold
is the one holding the twins. Measured on `CS1_combined_ddg_yield_cut`, four
descriptors selected by correlation:

| recipe | kept | candidates by group | by twin |
|---|---|---|---|
| `standard` (r > 0.95) | 189/512 | 84 | **38** |
| `strict_pruning` (r > 0.85) | 89/512 | 139 | **51** |
| `minimal` (no pruning) | 512/512 | 316 | **0** |

Once a real model settled it was **8 against 237** per round, a 30x cut, and the
twin search reached a *better* refined CV R² (0.611 against 0.538) in 2 trials
rather than 6. Note the last row and the trap it names: a recipe that prunes
nothing leaves no twin to recover, and with no first pass either the search
correctly finds nothing — `refine.swap_candidates` returns a `note` saying so
rather than looking like a model that could not be improved. A swapped-in twin is
not in the preprocessed matrix, so `pipeline` builds an augmented one via
`Preprocessor.transform_extra` (training-row statistics, so no leak) and
**everything downstream of refinement must index that matrix, not `Xp`** — the
COBRA battery, y-randomisation and `store.save` all take a refined feature list.
`store` also has to reapply the first pass and re-augment, or a saved model is not
the model that was scored.

**A first pass over the descriptor table** (`prefilter.py`, `spec["prefilter"]`,
off by default) runs before any split: near-zero variance, then correlation, both
unsupervised. Two things about it are easy to get wrong.

- **"Zero variance" and "close to zero variance" need different rules, and
  neither subsumes the other.** Variance on a *min-max scaled* column is the
  unit-free test (a z-score sets every variance to 1, so it could never drop
  anything; a raw variance drops a good charge descriptor in electrons and keeps a
  constant measured in thousands) — but min-max scaling **normalises flatness
  away**: 1e-9 of noise around 5000 stretches across the whole [0, 1] and comes
  out with variance 0.048, indistinguishable from a real descriptor. So the scaled
  variance detects a *spike* and says nothing about magnitude, and a separate
  relative-range rule detects magnitude and says nothing about shape. Both, or one
  of the two failures goes straight through. **The output is unscaled** — scaling
  belongs to the per-fold preprocessing, which is unchanged.
- **It is fitted on every row, which is a real if mild cost.** Neither filter sees
  the outcome, so neither can manufacture a correlation — the same argument that
  already licenses the unsupervised preprocessing inside
  `validity.y_randomisation`. But the descriptor values of the rows you will hold
  out do influence which columns exist. `prefilter.apply(fit_rows=...)` restricts
  it; every run records which rows it used.

The correlation threshold is worth choosing rather than inheriting: on BUNNY the
count falls **512 → 125 → 64 → 38 → 13** as |r| tightens from 1.0 to 0.5, so 0.95
"because that is the convention" is picking a descriptor count blind. The
interface plots that curve (`prefilter.curve`, 0.03 s over 512 descriptors) with
the current threshold marked.

**The COBRA battery** (`cobra.py`, `spec["cobra"]`, on by default for the
validated models; Cao & Cavallo, *Cell Rep. Phys. Sci.* 2024, 5, 102348, MIT,
reimplemented not vendored) adds five tests, two of which exist nowhere else here:

- **Extrapolation to the best few** — hold out the *top* ligands by measured
  outcome, not a random few. On a real Case Study I model with LOO Q² 0.65 this
  predicted the single best ligand at −0.1 against a measured 12.0, below its own
  training maximum of 3.5. A random hold-out cannot ask this question, and it is
  the question a catalyst optimisation asks.
- **Simulated optimisation campaign** — bags of three, predict, "measure", add to
  the training set, retrain; scored as a classifier against `cutoff × best
  measured so far`. Precision is the number a screening budget is spent on and it
  is not monotone in R²: that model reached precision 1.00 with recall 0.18
  against a 11% base rate.
- Plus leave-one-**ligand**-out Q², COBRA's **scaled** R² form of y-scrambling
  (null/observed, reported as max and mean rather than only a p-value), and
  bootstrap stability of predictions *and* of coefficients — the second can be
  large while the first is small, which is exactly when an equation should not be
  read as a physical claim.

COBRA also records the Pearson correlation between each shuffled outcome and the
real one, which is worth keeping: on 10–13 rows, one of 200 "shuffles" landed at
r = 0.90 with the real y. That draw is not evidence of anything, and without the
record it is invisible.

**Almost all of a run's time is descriptor swapping, and how much is set by where
the swaps come from.** `refine.refine_model` tries every *other* member of a descriptor's group
in its place, per descriptor, for up to `refine_rounds` (3) rounds. BUNNY's steric
group holds 348 of its 512 descriptors, so one steric descriptor in a model costs
347 cross-validations per round. Measured on a real run (24 workflows × 6 models,
`n_best` 20, `n_permutations` 1000): **286 s for the refinement of the *first*
model**, against 1.8 s for all 24 preprocessing steps, 0.3 s for all 24 selections
and 0.09 s for all 24 splits — 99.2% of the recorded time in one step.
Cross-validation costs, timed on 13 rows × 2 descriptors: ridge/lasso/PLS ~1 ms,
kNN 4 ms, **random forest 620 ms**, so the model family that wins the leaderboard
decides whether refinement takes minutes or hours. Second is y-randomisation:
~690 ms per permutation with a random forest, i.e. **11 min per model at
`n_permutations` = 1000**. The model search itself is noise by comparison.

`runtime.swap_trials` now counts this from the actual source — group sizes for
the wide search, the measured correlation structure for the default one, which
`main._twin_counts` measures in 0.03 s — instead of the flat guess of 25 it used
to make — the old estimate was out by a factor of ~50,
which is how a run advertised as minutes ran for hours. `measure_unit_cost` also
charged the first family measured for importing scikit-learn (~0.9 s), which made
OLS look three thousand times more expensive than ridge and scaled the whole
estimate by it; it now warms up before timing.

**`n_best` is per workflow by default** (`spec["n_best_scope"]`, `per_workflow` or
`overall`). One workflow whose scores happen to be high used to fill the whole
kept list, so the comparison between splitting and preprocessing designs — the
actual experiment — never got made. Note the cost: per-workflow keeping multiplies
the refined models by the number of workflows, and refinement is the dominant
stage, so `n_best` 20 over 24 workflows means 480 refinements. `results["keeping"]`
records the scope, the total and the count per workflow.

**"Chemist's choice" (`selection: "manual"`) is the one mode with no selection
optimism.** The descriptors are given in `selection_params["features"]` as the
prefixed matrix column names (`bunny_nih2::NMR_shift_C2_min`), so nothing is
searched: y-randomisation then measures the model rather than the search, and the
cross-validated number means what it says. Two deliberate departures from the
other selectors:

- **The rows/3 cap does not trim the list.** An explicit choice is a hypothesis,
  and silently deleting half of it tests a different model. The excess is reported
  in `exceeds_guard_by` and in the `max_descriptors_reason` the interface already
  shows.
- **Descriptors missing from the matrix are named, loudly.** This is the normal
  case, not an edge one: measured on `CS1_combined_ddg_yield_cut`, the `standard`
  preprocessing recipe keeps **189 of 512** and removes three of the four
  descriptors in the published Case Study I equation. Use `minimal` to keep an
  explicit list intact — with it, all four survive and ridge reaches CV R² 0.68 on
  10 training rows (`exceeds_guard_by: 1`).

**The picker offers survivors, and each survivor's pruned twins as alternatives**
(`POST /api/sessions/{id}/descriptor-choices`). Offering a descriptor the pruning
has already removed is offering something the model cannot use, so the list is the
survivors at whichever threshold prunes first — the first pass if it is on (exact,
one pass over every row) or the tightest recipe threshold otherwise (approximate,
since the recipe is refitted per fold; the interface says which). For each
survivor, the descriptors discarded *for duplicating it* are offered as
alternatives with their |r|, because those measure the same property: on
`bunny_nih2` at 0.95, `LUMO_Boltz` has 11 — `LUMO_low_E` and `LUMO_max` at r =
1.000, then the electrophilicity index ω. Picking one replaces the parent in place
and can be swapped back.

**A chosen twin has to actually reach the model, or the offer is a lie.**
`pipeline.selection_pool` gives the **manual selector alone** the augmented matrix
(preprocessed columns plus the pruned twins, scaled by `transform_extra` from
training-row statistics); every automatic selector still sees `Xp`, since letting
`correlation_top_k` rummage through the twins would simply undo the pruning and
hand back all 323. `fold_prepare` widens each fold the same way, with that fold's
own statistics, so nothing leaks. Verified on a real run: `ω_Boltz`, pruned as a
duplicate of `LUMO_Boltz`, was served with no `not_available` warning in a
workflow whose recipe kept 178 of 512 columns.

**`refinement.cv_r2_after` is an optimum, not an estimate.** `refine.py` searches
descriptor swaps *by* cross-validated R², so its winning value is the maximum of
many correlated estimates and is biased upward by construction — nesting cannot
fix a search that sits outside the loop. Judge a refined model on the hold-out
and the y-randomisation p-value.

**ROBERT is still not installed and has never been invoked.** All splitting,
preprocessing, selection, hyperparameter search and cross-validation is our own
`workflows.py` + `modeling.py`. Hyperparameters are not tuned in an inner loop:
the whole grid × model families × workflows is scored and then *ranked* by the
same CV R² it reports, so the leaderboard maximum carries a winner's curse on top
of everything else. On the run examined the kept leaderboard ran median 0.942 /
minimum 0.901, so the inflation there was systematic rather than
selection-of-the-maximum.

**A published negative control:** the Case Study II manuscript model reports
R²_test = −0.27 against validation R² = 0.80. If the verdict machinery ever
calls that a pass, the thresholds are wrong.

## Invariants — do not regress these

Each has a named test in `tests/test_layer.py`. Most exist because the failure
was found once and has no visible symptom.

1. **Every split is grouped by ligand.** A ligand in several rows (pooled
   reactions, replicates) moves as a unit. Row-wise splitting inflated test R²
   by ~0.02 in 8 of 10 seeds, invisibly.
2. **Scaling is fitted on training rows only.**
3. **No missing descriptor reaches ROBERT.** `robert_io.prepare` *refuses*
   rather than warns, and passes `auto_fill=False` — ROBERT would otherwise
   KNN-impute silently, making an imputed value indistinguishable from a measured
   one.
4. **Missing descriptors are dropped by default, never imputed silently.**
5. **100% ee is refused**; ≥99.5% is flagged.
6. **An enantiomer pair with the same-sign outcome blocks the run.** Their
   descriptors are identical, so as written they cancel.
7. **Noise-floor statistics are suppressed below df = 5.** A precise-looking
   ceiling from two measurements is worse than none.
8. **Cache keys include the RDKit version** (`chem.fingerprint()`). RDKit's
   canonical output has changed between releases; cached canonicalised keys would
   otherwise go stale silently.
9. **SMILES validity is checked in descriptor files as well as user input.** An
   unreadable library row used to vanish, and its ligand was then reported absent.

## Known limits — be honest about these

**Little has been run against real data.** As of 2026-08-26 the three BUNNY
libraries load and verify, and `thermo.py` is checked against the paper's own
`ddg` column for 23 real Case Study I rows. Everything else in the tests is
synthetic or taken from the paper's tables. No model has been fitted to real
data, and ROBERT has never been invoked.

- **`stereo.py` and `matching.py` RDKit paths have now executed** (RDKit
  2026.03.5), and the prediction that this was the most likely place to find a
  bug was right — two were found and fixed:
  1. `analyse` keyed its rows on the SMILES *as typed* while `mirror_smiles`
     returns a *canonical* one, so no enantiomer pair was ever found unless the
     user happened to type canonical SMILES. A same-sign pair passed silently and
     `fold` folded it — invariant 6 defeated with no symptom. It also split one
     ligand written two ways into two ligands, which would have broken replicate
     and split grouping.
  2. `BIARYL_SMARTS` tested only "is this a biaryl bond" — every aromatic ring
     atom has two aromatic neighbours — so plain 2,2'-bipyridine and even
     biphenyl came back `undecidable` instead of `achiral`, and the paper's
     achiral exclusion could not run over two of BUNNY's six classes. Replaced
     by an ortho-crowding test on both rings of the axis.

  Both have named regression tests on the real RDKit path, and both were
  confirmed to fail on reversion (VERIFY.md §2). `matching.py`'s tautomer and
  salt paths are exercised by `descriptors.py status --verify`.
- **`robert_io.run()` has never invoked ROBERT.** The handoff files are tested;
  the invocation is not.
- **The old engine is unverified and slated for deletion during M1:**
  `modeling.py`, `workflows.py`, `validity.py`, `plots.py`, `main.py`,
  `pipeline.py`, `refine.py`, `runtime.py`, `store.py`. Reviewed against a
  *stubbed* scikit-learn only. `sparse_mlr.py` replaces the linear part.
- **The y-randomisation null test is not implemented** (milestone M2). Until it
  is, any "pass" verdict is provisional.
- **`stereo.py` is not wired into the pipeline.** Nothing in `ingest.py`,
  `pipeline.py` or `main.py` calls `analyse`, `classify` or `fold` — only the
  tests and `examples/02`. So invariant 6 currently guards the *module*, not any
  run. Wiring it in at upload is milestone M3a. The *descriptor-lookup* half of
  the enantiomer problem is now solved in `features.resolve` and does not depend
  on it; what M3a still adds is the same-sign contradiction check and the
  pair-to-replicate folding of the outcome column.
- **Leave-one-group-out needed three separate fixes to be usable at all**, and
  the lesson generalises: a split that cannot be configured from the interface is
  not a feature. (1) `ingest.build_clean_table` carried through only
  reference/notes columns, so a `rxn` or `batch` column was dropped before the
  split could see it — detection now has a `group` category plus a content rule
  for unrecognised label columns. (2) `sessions` discarded the detected list
  twice, once in the upload whitelist and once in `set_mapping`'s merge.
  (3) `expandWorkflows` sent `split_params: {}` for every split, so the column
  was always empty and the run died mid-way; there is now a picker fed by
  `/api/sessions/{id}/group-columns`, the run button refuses to start without a
  column, and `pipeline.run` refuses up front naming the columns that would work.
- **The achiral exclusion is deliberately not implemented.** The paper removes
  achiral ligands before ee modelling; that is a filter the user applies to their
  own input table, and `stereo.classify` is there to tell them which ligands
  those are. Not worth an app step.
- **Baselines are not wired into the pipeline.** `baselines.py` works standalone;
  nothing calls it automatically. SI §6.4 found `type_pyox` alone reached
  Q²_test = 0.663, so this matters.
- **The gap-penalty weight of 0.5 in `sparse_mlr` is invented.** The SI describes
  the penalty but not its weight, and on synthetic data it demoted a correct
  model from rank 1 to rank 11. Each model reports `rank_without_gap_penalty` so
  the disagreement is visible. Needs calibrating against Case Study I.
- **`sparse_mlr.py` has not been diffed against
  `SigmanGroup/BNNY/modeling/linear_modeling_oos_validations_cs1.ipynb`.** It
  implements the documented protocol independently. Do not vendor their code —
  `SigmanGroup/python-modeling` carries **no licence file**.
- **BUNNY contains 6 conflicting duplicate structures** — same structure, two
  rows, different descriptor values, first row wins. Measured with RDKit
  2026.03.5 via `python descriptors.py status --verify`: 1068 rows → 1062 unique
  in each of the three libraries. (The figure of 4 recorded here previously was
  `freeligand_demo`, measured in degraded text-matching mode.)
- **The 48 handed descriptors are withheld from mirror-resolved ligands**, not
  relabelled: reflection permutes the octant and quadrant labels and the code has
  no way to know BUNNY's axis frame. Withholding is the safe direction — the
  ligand stays usable for the other 464 — and no published Case Study I model
  uses a handed descriptor, so nothing currently needs it.
- **Unresolved from the SI:** which parent complex the free-ligand geometry was
  extracted from. §4.3 says the metal was removed "from the complex" without
  saying which, and the two give different ligand conformations.
- **`LICENSE` is a placeholder.** MIT, unconfirmed. The repo is private; settle
  it before that changes. Caltech may have views.
- **`names.axes` takes the first site token it finds**, so a name mentioning two
  (`Sterimol_B5_N2_Ni`) is assigned one. Fine for grouping, possibly not what a
  chemist would call the site.

## Working conventions

- **Every refusal names the cause and the fix.** Bad data must produce an
  actionable message, never a plausible-looking number.
- **Tests name the failure mode they guard against**, in the docstring.
- **Provenance over convenience.** Runs write manifests hashing code,
  environment, inputs and outputs. If a step cannot be explained afterwards,
  it is not finished.
- **Notebooks are gitignored.** Sources live in `examples/*.py` (jupytext percent
  format, committed and diffable); `python make_notebooks.py` generates
  `notebooks/`. Notebook outputs make diffs unreadable and can carry unpublished
  data.
- **`data/incoming/` is gitignored** — third-party validation data lives there.
- Verify with `python tests/test_layer.py` (no pytest needed) or `pytest tests/ -q`.
  CI runs both plus the examples.

## First actions in a new session

Run these three; they take under a minute and are the cheapest way to find a
broken environment. All three were run on 2026-08-26 with the results noted.

1. `python tests/test_layer.py` — 58 tests, no pytest needed. Was 52; the six
   added are the regressions for the two `stereo.py` bugs and the real-data ΔΔG‡
   check.
2. `python examples/02_stereo_checks.py` — the RDKit stereo paths. It now
   asserts its own verdicts, so it fails rather than printing something wrong:
   bipyridine and phenanthroline `achiral`, biisoquinoline `undecidable`, the
   corrupted enantiomer pair blocking.
3. `python descriptors.py status --verify` — 6 conflicting duplicates per
   library, 1068 rows → 1062 unique, and confirmation the libraries load.

**Check the environment before trusting a modelling result.** `requirements.txt`
pins `scikit-learn==1.7.2` and `pandas<3` because M1c reproduces published
coefficients, and RFECV/SelectKBest defaults have moved between releases:

```
python -c "import sys, sklearn, pandas; print(sys.version.split()[0], sklearn.__version__, pandas.__version__)"
```

Then `PLAN.md` milestone M1a. Note before starting it: 392 of the case-study
column names are non-ASCII, some carry trailing whitespace, and each row has both
`experimental_smiles` and `computational_smiles` — reconciling those two is
deliberately **not** an app step, it is done externally, so the ligand column is
always named explicitly.

**The header row is detected, not assumed** (`ingest.detect_header_row`). Most of
the case-study sheets carry a numeric index row above the names, so a plain
`header=0` read gives columns called `0`…`15`, `x1`…, a first data row of the
names themselves, and no detectable ee column — the user is then left choosing
columns by number, which is how this was reported. The test is a property of the
*boundary*: how many columns hold a non-numeric name directly above a number.
Anything measured on the data below a candidate can only improve as the candidate
moves down, so it slides straight past the real header; this peaks at it. Ties go
to the earliest row, since every row skipped is a row of data lost. Verified over
all 22 sheets of the two case-study workbooks: row 1 wherever there is an index
row, row 0 for `univariate` and the two `CS2_*_yield` sheets that genuinely have
names in row 0. The choice, its reason and its source (`detected`/`given`) travel
in `info` and are shown in the interface with a number box to override them —
`POST /api/sessions/{id}/reread` re-reads the stored upload at another row or
sheet and discards the tidy table, because a mapping naming columns from the
wrong header row is worse than none.
