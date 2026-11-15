# The statistics, explained

Every number the app shows, where you meet it, what it is, and how to read it.
The definitions are the code's own; the file that computes each one is named, so
a number can be checked rather than taken on trust.

Three ideas run through everything below.

- **A model is judged on molecules it was not fitted on.** Fit statistics
  (how well the model reproduces its own training data) are shown, but never
  decide anything.
- **Every split keeps a molecule's rows together.** When a ligand was measured
  twice, both measurements sit on the same side of every split. Otherwise the
  model is tested on a molecule it has already seen, and on real data that
  inflated test R² invisibly.
- **Descriptor selection happens inside every fold.** Choosing descriptors on
  all the data and then cross-validating measures the search, not the model.
  On a real 13-ligand run, doing the selection outside the folds made a
  **shuffled** outcome score a median CV R² of +0.66. Done inside the folds,
  the same shuffled outcome scored −3.59.

R² throughout is 1 − SSE/SST: one minus the squared prediction errors, divided
by the spread of the measured values around a mean. *Which* mean is the
difference between Q² and R² below.

---

## The leaderboard

![The results leaderboard](images/stats/leaderboard.png)

One row per kept model, from `ResultsTable` in `frontend/app.jsx`.

### `#` — rank

Models are sorted by **verdict first**, in this order: pass, untested,
borderline, fail. Within a verdict they are sorted by the run's ranking metric
(RMSE by default). A model nobody tested against chance cannot rank above one
that passed. It is not counted as a failure either, which is why *untested*
comes second. (`pipeline.VERDICT_ORDER`)

### descriptors

The descriptors the model uses. A run allows at most **one descriptor per three
training molecules** (`workflows.descriptor_cap`) unless you set the number
yourself. In that case the run goes ahead and records the override.

### CV R² — cross-validated R²

The training molecules are split into folds. A model is fitted on all but one
fold and predicts the one left out, until every molecule has had an
out-of-fold prediction. Those predictions are pooled into **one** R² and are
never averaged fold by fold. This is then averaged over several random fold
assignments, because on 20–40 molecules the assignment alone moved CV R² from
−0.53 to +0.69 on real data. (`modeling.cv_scores`, `modeling.pooled_r2`)

- **Protocol.** Up to 15 molecules, it is leave-one-out: every molecule is its
  own fold. That has no arbitrary choice at all, so it gives the same number
  for every seed. Above 15 molecules it is 5-fold, averaged over 5 assignments.
  The protocol is chosen once from the molecule count, before the run, and is
  not tunable: choosing the assignment that scores best is how an optimistic
  estimate is made. (`modeling.choose_cv`, `LOO_MAX_LIGANDS = 15`)
- **Folds keep molecules whole** and are balanced across the outcome range.
  Balancing makes each fold interpretable. It does not make the estimate more
  stable — measured, it is marginally less stable — and the app does not claim
  it does.
- **Preprocessing and selection are refitted inside every fold.**
- **A `*`** means descriptor swaps were accepted after the search
  (*refinement*). The swaps were chosen by this same CV R², so the figure is
  the best of several tries and biased upward. The hold-out and the p-value
  are what settle a refined model.

### before swaps

CV R² before refinement, or *same* when no swap was accepted.

### The two hold-out statistics

**hold-out Q²** and **hold-out R²** both score the molecules kept aside from the start (the 20% hold-out). They use
the same predictions and differ only in which mean the spread SST is taken
around.

| | SST around | this is |
|---|---|---|
| **hold-out Q²** (`metrics.q2_external`) | the **training** set's mean | the external Q² of the QSAR literature, and what the verdict uses |
| **hold-out R²** (`metrics.score`) | the **held-out** set's own mean | what `sklearn.r2_score` reports, comparable with a published R²_test |

When the held-out molecules are centred like the training set, the two agree.
When they are not — too few of them, or a split that put the extremes on one
side — they diverge, and both are worth seeing. On a real 17-ligand run they
differed by **0.63**: Q² 0.40 ("explains 40% of the variance") against R²
−0.23 ("worse than predicting the mean"). The model card warns when they differ
by more than 0.1.

### CV RMSE and CV MAE

The root-mean-square error and the mean absolute error of the out-of-fold
predictions, in the outcome's own units (kcal/mol for ΔΔG‡). They are averaged
over the same fold assignments as CV R².

**Why RMSE ranks by default.** An RMSE of 0.30 kcal/mol can be read against
your experimental error; an R² of 0.62 cannot. Within one workflow the training
rows are fixed, so RMSE and R² rank candidates identically, and choosing RMSE
does not change which descriptors are selected. It changes the order **across**
workflows, where different hold-outs mean different SST (measured: R² and RMSE
disagree on 18% of pairs). MAE is the one choice that can also reorder within a
workflow. Change the metric on the Workflows step in Expert mode.

### p vs chance — y-randomisation

The outcome column is shuffled, and **the whole search is repeated** on the
shuffled data, with the same splits, the same selection and the same models.
This is done 50 times by default. The p-value is

  p = (1 + number of shuffles that scored at least as well) / (number of shuffles + 1)

so with 50 shuffles the smallest possible p is 1/51 ≈ 0.02. Below 0.05, the
search found something on the real outcome that it does not find on noise.
(`validity.y_randomisation`)

Repeating the search matters. A fixed set of descriptors tested on shuffled
outcomes asks only whether *those* descriptors fit by chance. The question
worth asking is whether *a search like this one* would find something in noise.

During a run only the top few models are tested: 5 in Expert mode, and every
kept model in Default mode. A model without a test shows **test it**, which
runs the test afterwards with the same settings.

### The COBRA columns

**LOO Q², chance, pred. wander, coef. wander, MAE best few, precision** are
from the COBRA battery, described [below](#the-cobra-battery).

### verdict

Four checks, with these default thresholds (`validity.DEFAULT_THRESHOLDS`):

| check | passes when | none (not counted) when |
|---|---|---|
| cross-validated R² | ≥ 0.4 | |
| hold-out (Q², or R² if Q² is missing) | ≥ 0.3 | there is no hold-out |
| molecules per descriptor | ≥ 5 | |
| p vs chance | ≤ 0.05 | it was not tested |

Two or more failures give **fail**. Exactly one gives **borderline**. None
failed but no p-value gives **untested**. Otherwise **pass**. In Expert mode,
the minimum CV R² and maximum p can be changed on the Workflows step.

**A published negative control:** the BUNNY paper's Case Study II manuscript
model has R²_test −0.27 against a validation R² of 0.80. A verdict machinery
that called that a pass would have the wrong thresholds.

---

## The model card

![The headline numbers on a model's page](images/stats/model_card_numbers.png)

| label | what it is |
|---|---|
| **cross-validated R² (nested)** | as above. *after swaps* when refinement changed it |
| **±x over N fold assignments** | the standard deviation of CV R² across the repeated assignments, shown for k-fold. Leave-one-out has one assignment, so no spread |
| **CV R² if selection sat outside** | the same folds with descriptors chosen once on all training rows, which is the known leak. Shown so the gap between the honest and the leaky figure stays visible |
| **hold-out Q² (vs training mean)**, **hold-out R² (vs test mean)** | as above |
| **molecules per descriptor** | distinct training **molecules** divided by descriptors. Replicate rows carry identical descriptors and add no information, so counting rows would inflate this by the replication factor. On a 30-row, 17-molecule table with 4 descriptors that is 7.5 (passes) against 4.25 (fails) |
| **equation** | coefficients on **standardised** descriptors (each scaled to mean 0, sd 1 on the training rows), so they can be compared with each other but not applied to raw values. Captioned by estimator: only MVLR's are least-squares estimates; ridge, LASSO, elastic net and PLS are shrunk and say so |
| **importances** | for tree models, the share of splits each descriptor accounts for |
| **Checks** | each verdict check with its threshold |
| **Descriptor swapping** | swaps tried and kept, and CV R² before and after. A swap is kept only if it beats the **criterion's own noise**: the standard error of CV R² over fold assignments, measured on the starting model (`refine.refine_model`) |
| **hyperparameters also tried** | the same model on the same descriptors at other settings (ridge's α, kNN's k), with their scores. They are one model three ways, so only the best takes a slot |

---

## Collinearity

![The collinearity check](images/stats/collinearity.png)

The **Descriptor correlation** section of a model's page asks whether the model's
descriptors carry separate information. It uses the training rows of the matrix
the model was fitted on. (`collinearity.py`)

| number | what it is | limit |
|---|---|---|
| **worst pair R²** | the largest squared correlation between two of the model's descriptors | 0.5, the limit the stepwise search enforces (`sparse_mlr.MAX_INTRA_MODEL_R2`) |
| **VIF** | 1/(1 − R²ⱼ), where R²ⱼ comes from predicting descriptor j from **all** the others together | warning above 5, severe above 10 |

They answer different questions. A model can have every pair below 0.35 and a
VIF of 84: one descriptor predicted by the others jointly. That is exactly when
the coefficients must not be read as separate physical effects. The verdict
names that case **inflated**; ordinary pairwise overlap is **collinear**.

---

## The COBRA battery

![The COBRA panel](images/stats/cobra_panel.png)

Five tests from Cao, Cavallo et al., *Cell Rep. Phys. Sci.* 2024, 5, 102348,
reimplemented here to group by molecule (`cobra.py`). In Default mode the
battery runs from a model's card; in Expert mode it runs on every kept model
unless you change that.

| test | metric(s) | better | what it asks |
|---|---|---|---|
| leave-one-out | **Q² LOO**, **MAE LOO** | higher Q², lower MAE | each molecule predicted by a model fitted on all the others |
| y-scrambling | **chance, best shuffle** and **mean shuffle**: null R² ÷ observed R² | lower | with the descriptors **fixed**, how close shuffled outcomes come. Not the same test as *p vs chance*, which repeats the search |
| bootstrap | **prediction wander**: mean absolute deviation of each molecule's prediction over refits. **coefficient wander**: the same for each coefficient | lower | how much the predictions and the equation move when 20% of molecules are left out at random. The equation can wander while the predictions do not — exactly when it should not be read as a physical claim |
| extrapolation | **MAE on the best few** | lower | hold out the **top 10%** of molecules and predict them. For ee and ΔΔG‡, "top" means the largest magnitude, so the most selective ligand in either direction. A random hold-out cannot ask this, and it is the question an optimisation asks |
| simulated campaign | **precision**, **recall**, **accuracy** | higher | start with 70% of molecules measured, predict the rest in bags of three, "measure" the best bag, retrain, repeat. A molecule is "good" if it reaches 80% of the best seen so far. Precision is what a screening budget is spent on, and it is not monotone in R² |
| fit | **adjusted R²**, **MAE (fit)** | higher / lower | on the training data |

A metric can be missing for two different reasons, and the panel says which:
the test **could not run** (too few molecules), or it ran and the metric is
**undefined**. For example, campaign precision is undefined when the model
never called any molecule good. That is a finding, not a missing test.

**The radar** draws all twelve on one picture, so each axis is normalised and
outward is always better:
- R²-like axes are clipped to 0–1;
- errors become 1 − error/outcome range;
- chance ratios become 1 − ratio.

The table beside it keeps the raw values. (`plots.cobra_axis_values`)

---

## Conformer spread (ICC)

On the Descriptors step (**Conformer spread**) and on a descriptor's
**Conformers** tab: is this descriptor a property of the molecule, or of which
conformer you happened to look at? (`descriptor_spread.py`)

  ICC = s²_between / (s²_between + s²_within)

- **s²_between** is the variance of the condensed value across molecules.
- **s²_within** is the average variance across one molecule's conformers. It is
  Boltzmann-weighted for `_boltz` and `_lowE`, which never saw the unpopulated
  conformers, and unweighted for `_min` and `_max`, which are reached in exactly
  such a conformer.

| ICC | badge |
|---|---|
| ≥ 0.8 | varies between molecules (*resolved*) |
| 0.5–0.8 | part conformer noise (*marginal*) |
| < 0.5 | conformer-dominated |

**It is a flag, never a filter.** A conformer-dominated descriptor that still
passes the permutation test is a finding. It is measured over **your**
molecules: on one real library, 27 of 241 descriptors were conformer-dominated
over all 113 molecules, against 109 over the 21 ligands of one session. Those
ligands are more alike than the library is.

The panel refuses, with the reason, when it has fewer than 5 molecules or fewer
than 3 with more than one conformer, or when the library ships no
per-conformer table.

---

## Alternative descriptors

**Alternative descriptors** on a model card lists, for each descriptor, the
others correlated with it above |r| 0.8 on the training rows. Each one is scored
by swapping it in, on the same folds as the leaderboard. (`alternatives.py`)

- **r**: the correlation with the descriptor it would replace.
- **CV RMSE** and **change**: the model with the swap, and the difference.
- **beyond noise**: whether the change exceeds the criterion's own standard
  error. Reading the best of twenty swaps is itself a search, biased upward
  exactly as refinement is.
- **hold-out R²**: shown, but choosing by it spends the hold-out.

Several swaps can be scored **together**, because two that help alone can
overlap. On a real model, two swaps worth −0.027 and −0.047 in RMSE alone were
worth −0.056 together, not −0.074. **Adopt** re-runs the combination as a new
model with its own permutation test, labelled *chosen by hand after the run*.

---

## Screening

| label | what it is |
|---|---|
| **CV R² (±spread)** | for identical re-runs of one configuration, the mean and the max − min |
| **held out** | the fraction of molecules the split actually held out |
| **mean / of / spread** | per candidate: the mean of the models' predictions, how many models gave one, and max − min |
| **↑** | the prediction is outside the training outcomes by more than 2 sd: an extrapolation |
| **≈ saturated** | in ee display, \|ee\| ≥ 99.95%. ΔΔG‡ has no ceiling, so a linear model can predict beyond it |

ΔΔG‡ can be shown as ee for reading. The mean is averaged in ΔΔG‡ and then
converted, and the spread stays in kcal/mol, because a difference has no single
ee value.

---

## Not shown yet

`backend/replicates.py` computes the **experimental noise floor** from
replicate measurements: the pooled σ, the MAE a perfect model would still
make, and the best R² the data can support (R²_max = 1 − σ²/Var(y)). It is
suppressed below 5 degrees of freedom. It is tested, but **not yet shown in
the interface**. Until it is, compare a model's CV RMSE with your own estimate
of the measurement error by hand: a model whose CV RMSE is below the noise is
fitting noise. `backend/baselines.py` (mean, ligand-class and Morgan
baselines) is in the same state.
