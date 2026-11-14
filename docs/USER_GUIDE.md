# User guide

This guide walks through one analysis from start to finish with the PyOx
example in [`examples/pyox`](../examples/pyox/README.md): 41 pyridine-oxazoline
ligands, ee and yield measured twice each, and a descriptor library computed for
them on the L-Ni(H)₂ complex.

The app has two modes, switched at the top right of every page:

| | |
|---|---|
| **Default** | You load the table, check what the app guessed about each column, tick a descriptor database, and say how many descriptors a model may use. Everything else is chosen for you, and the choices are listed before the run. Start here. |
| **Expert** | Every control: how the columns are encoded, which splits, recipes, selectors and model families, the first-pass threshold, refinement, the statistical tests and their thresholds. Everything Default mode does is still there, with the knobs showing. |

Switching to Expert keeps what you have chosen. Switching back to Default puts
the Default settings back, after asking.

Not installed yet? See [INSTALL.md](INSTALL.md). What every number means is in
[STATISTICS.md](STATISTICS.md), the plots are in
[VISUALIZATIONS.md](VISUALIZATIONS.md), and bringing your own orca_descriptors
library in is [ORCA_DESCRIPTORS.md](ORCA_DESCRIPTORS.md).

---

## Part 1 — Default mode

### 1. Load the table

Open <http://127.0.0.1:8000>. The app opens on **1. Data**, in Default mode.

![The Data step before a file is loaded](images/guide/01_landing.png)

- Give the project a name, or leave it blank and the file name is used. You can
  rename it later. The file's own fingerprint (a hash) identifies it underneath,
  so two projects can share a name safely.
- Drop `examples/pyox/experiment_data_ee_v2_duplicates.xlsx` on the box, or
  click it and choose the file. Excel and CSV both work, and the header row is
  found automatically.
- If you have been here before, **Recently used** lists the files you loaded,
  with their column choices kept.

**What your table needs:** one row per measurement; a column of SMILES (or of
names, if your descriptors are keyed by name); and the measured outcome, which
can be ee, yield or anything else under its own name. Replicates can be
separate rows: rows with the same molecule are recognised as one molecule
measured more than once.

### 2. Check what each column is

The app guesses what each column is and, in Default mode, applies its guess
for you. **Check it before you confirm.** A wrong guess here gives a wrong model
with nothing to show it is wrong.

![The column table with the guesses applied](images/guide/02_columns.png)

For the PyOx sheet:

| column | set it to | why |
|---|---|---|
| `SMILES` | reaction input, structure (SMILES) | the ligand. It identifies each row and is what descriptors are looked up by |
| `ee` | label, ee | the measurement. ΔΔG‡ will be derived from it |
| `yield` | label, yield | a second measurement. You choose which one to model later |
| `Ligand number` | **name or code (caption only)** | the app leaves it ignored. Set it to *name or code* so L9…L49 appear as captions, and so the list of molecules to compute (step 4) carries your labels |

The two runs of each ligand are **averaged**. Expert mode also offers the
median, the first row, or keeping every row.

### 3. Confirm the reaction temperature

Because the table has an ee column, Default mode models
**ΔΔG‡ = RT·ln[(100 + ee)/(100 − ee)]**, the free-energy difference between
the two transition states. Descriptors act on it roughly linearly, whereas ee
compresses exactly the region you care about (90% and 98% ee look close while
the selectivity differs five-fold).

The temperature enters every value, so the app asks for it before computing
anything. Confirm stays greyed out until you tick the box.

![The temperature check above the Confirm button](images/guide/03_temperature_and_confirm.png)

- 298.15 K is 25 °C. Change it if the reaction ran at another temperature.
  Values from 150 to 600 K are accepted, since a typo of 2981 K would rescale
  everything tenfold.
- Tick **this is the temperature the reaction was run at**, then **Confirm and
  continue**.
- The *Checks* box lists anything wrong with the table, with the spreadsheet
  rows involved. Red items stop the run; amber ones are warnings.
- A row at exactly 100% ee keeps its ee and gets no ΔΔG‡: 100% is a detection
  limit, not a number.

Under the checks, **Draw the structures** shows every molecule with its (R)/(S)
labels. The sign of ee depends on the configuration, so a stereocentre lost
while copying a SMILES changes the answer without breaking anything. Look at
them once.

### 4. Tick a descriptor database

**2. Descriptors** lists every descriptor database the app knows.

![The database list](images/guide/04_databases.png)

The PyOx library is not connected on a fresh install. To connect it:
1. Click **Connect a database stored elsewhere**.
2. Name it `pyox_example`.
3. Paste the full path to `examples/pyox/descriptors`.
4. Click **Connect**.

[ORCA_DESCRIPTORS.md](ORCA_DESCRIPTORS.md) covers your own libraries, including
pulling one from the cluster.

Tick **PyOx example**. Default mode checks your molecules against it straight
away:

![Coverage, and what Default mode decided about the gaps](images/guide/05_coverage_default.png)

What this says for PyOx:

- **38 of 41 ligands are found.** L40, L41 and L42 are imidazolines that were
  never computed. They are listed under *Which molecules are affected*, and in
  Expert mode the **Fill the gaps** window turns them into a SMILES list for the
  cluster.
- **Every one of the 38 is missing some descriptor.** 204 sparse NBO columns
  (a third lone pair on a hydride, for example) are blank for some ligands.
  Default mode compares the two choices that never invent a value and takes the
  one that keeps more molecules. Here that is dropping those 204 descriptors:
  38 molecules kept, against **0** if the incomplete molecules were dropped. It
  tells you which it chose and why.
- Enantiomers are folded onto the configuration the library stores, so an
  (S)-ligand finds its (R)-library entry. Most descriptors are identical for
  both; the 48 that are not (buried-volume octants and quadrants) are left
  blank for a folded ligand rather than mislabelled.

Below that, the **first pass** says how many descriptors remain after removing
near-constant ones and one of every pair correlated above |r| 0.95:

![The first pass in Default mode](images/guide/06_first_pass_default.png)

It never looks at your outcome, so it cannot create a correlation; it stops
two readings of one property from each taking a slot in the search. Then click
**Continue with 38 molecules**. At least 8 distinct molecules are needed.

### 5. How many descriptors may a model use?

**3. Workflows** in Default mode is one card listing what will be run, plus the
one question the app cannot answer for you.

![The Default-mode run summary](images/guide/07_workflows_default.png)

**How many descriptors may a model use?** Start with **2**. A two-descriptor
model is one you can read, draw and argue with. Raise it if nothing passes.

The app separately caps the count at one descriptor per three training
molecules. If your number is above that cap, the run goes ahead and its record
says so, because a model with more descriptors than the data supports fits
noise.

The rest is fixed in Default mode:

| | Default mode | why |
|---|---|---|
| outcome | ΔΔG‡ at the temperature you confirmed | the quantity descriptors act on |
| hold-out | 80/20, **y-equidistant**: molecules ordered by outcome, every fifth held out | the test set covers the whole range evenly, as in the BUNNY paper |
| train / validation | leave-one-out up to 15 molecules, otherwise 5-fold × 5 | chosen from the molecule count and stated before the run |
| first pass | near-constant descriptors and near-duplicates (\|r\| > 0.95) removed | as above |
| preprocessing | standard: drop constant columns, drop near-duplicates, scale | fitted on each fold's training molecules only |
| descriptor selection | forward stepwise (BIC); bidirectional stepwise MVLR (Sigman-style); top-k by correlation; mutual information | two filters and two searches. Which one finds a model is the question |
| models | MVLR (least squares), ridge, k-nearest neighbours | one model whose equation you can read, one shrunk, one non-linear |
| kept | the best 5 of each workflow | 4 workflows → up to 20 models |
| ranked by | cross-validated RMSE | in kcal/mol, so it can be read against your experimental error |
| checked | descriptor swaps among near-duplicates; **every kept model** against 50 shuffled outcomes | no model is left "untested" |
| COBRA battery | run per model, from its card | it is the expensive test, and it is worth running on two or three finalists |

Click **Estimate the time**.

### 6. Run

**4. Run** first prices the run on this machine, stage by stage, and says which
stage dominates:

![The run estimate](images/guide/08_estimate.png)

PyOx in Default mode takes about three minutes. Click **Run it now**. A progress
bar follows the run, and the app moves to the results when it finishes.

![A run in progress](images/guide/09_running.png)

Every step is cached. Running the same thing again, or changing one setting,
recomputes only what depends on the change.

### 7. Read the results

**5. Results** lists one row per kept model, best first:

![The results leaderboard](images/guide/10_results.png)

- The order is **verdict first** (*pass*, *untested*, *borderline*, *fail*),
  then cross-validated RMSE. A model never tested against chance cannot rank
  above one that passed.
- **CV R²** is how well the model predicts molecules it was not fitted on,
  with descriptor selection repeated inside every fold. A `*` means descriptor
  swaps were accepted, so the figure is a best case. *before swaps* is the
  figure without them.
- **hold-out Q²** and **hold-out R²** score the 20% of molecules kept aside
  from the start. They differ in what they compare against;
  [STATISTICS.md](STATISTICS.md#the-two-hold-out-statistics) explains why both are
  shown.
- **p vs chance** is the y-randomisation test: the whole search repeated on
  shuffled outcomes. Below 0.05, the model found something chance did not.
- **verdict** combines four checks (CV R² ≥ 0.4, hold-out ≥ 0.3, ≥ 5 molecules
  per descriptor, p ≤ 0.05). Two failures make *fail*; one makes *borderline*.

Click **detail ↗** on a model to open it on its own page:

![One model on its own page](images/guide/11_model_page.png)

The page shows:
- the **equation**, on standardised descriptors, captioned by estimator: only
  MVLR's coefficients are least-squares estimates;
- each **descriptor**, clickable, with its distribution across your molecules
  and, if the library records it, where on the molecule it is measured;
- the **checks**, with the threshold beside each value;
- the **plots** ([VISUALIZATIONS.md](VISUALIZATIONS.md));
- **COBRA battery**: run it here. It tests extrapolation to your best ligands
  and simulates an optimisation campaign;
- **Descriptor correlation**: whether the descriptors in the model are telling
  you separate things (pairwise R² and VIF);
- **Alternative descriptors**: what else could stand in for each one;
- **Save this model**, so it can be used for screening.

### 8. Screen new ligands

**Screening** starts from the data:
1. Choose the file the models were fitted on, the databases and the outcome.
2. Look at the table of every model ever kept on that data.
3. Tick some models and **score** the whole library.

You get a prediction per model, their mean and spread, a map of the molecule
space with your measured ligands drawn as squares, and an Excel export with the
provenance beside the predictions. A ↑ marks a prediction outside the range the
model was trained on.

---

## Part 2 — Expert mode

Switch with **Expert** at the top right. Expert mode is the same screens with
every control visible. Each control is described below in the order it
appears, with its default.

### Data

![The column table in Expert mode](images/guide/20_expert_columns.png)

**What each column is.** Every column starts *ignored*, and **use the N
suggestions** applies the detection's guesses. Each column takes one of these
roles:

| role | means |
|---|---|
| reaction input | describes the reaction and, with the other inputs, identifies the row. Has a *kind* (reactant, reagent, catalyst, solvent, product, condition) and is *keyed by* structure (SMILES), name, or number |
| label | something measured: ee, yield, or anything else under its own name (modelled as itself, nothing derived) |
| reaction id | a text key, for tables where no single molecule identifies a row |
| descriptor | a number already in the file that a model may use |
| name or code | a caption only |
| ignored | travels with the table, unused |

**The row key** is the id column if there is one, otherwise the combination of
the inputs. With a single structure column it is that molecule's canonical
SMILES, which is what a ligand table wants. Rows with identical inputs are
replicates.

**descriptors** (per input):

| setting | what the input becomes |
|---|---|
| *identifier only* | nothing; the input only identifies the row |
| *look it up in a descriptor database* | its computed descriptors, joined in from a database you choose |
| *one-hot* | one column per category. The commonest level is the reference, and levels seen fewer than N times are pooled |
| *ordinal* | an order you type, lowest first. The app never infers an order |
| *numeric* | the number as it is |

**How the reaction is represented** is either one encoder per input (the
default) or one **reaction fingerprint** (DRFP, or rxnfp if installed) built
from the structure columns, with conditions such as temperature kept as
numbers beside it.

**Repeated rows**: average (the default), median, first row, or keep every row.
Kept rows are grouped by molecule in every split, so no molecule sits on both
sides.

**ΔΔG‡** is not asked here in Expert mode; the Workflows step asks it, with the
temperature.

### Descriptors

![Coverage in Expert mode](images/guide/21_expert_coverage.png)

- **Check my molecules against these** runs coverage when you click it.
- Three exclusive choices for gaps:
  - drop the molecules;
  - drop the descriptors;
  - keep everything and **median-fill**, which invents values. The run records
    it, and the app warns.
- **Fill the gaps** opens the window that lists the molecules to compute and
  offers to re-extract a pipeline library
  ([ORCA_DESCRIPTORS.md](ORCA_DESCRIPTORS.md#the-fill-the-gaps-window)).
  **Request these calculations** writes a job file that restates the library's
  own protocol.
- **First pass over the descriptor table**: off by default in Expert mode.
  Switch it on to set the near-constant and |r| thresholds. **Show me the
  curve** draws how many descriptors survive as the threshold tightens; click
  the curve to set it.
- **Per database**:
  - *Structures* connects the conformer geometries for the 3D view;
  - *Conformer spread* asks whether a descriptor varies more between molecules
    than between one molecule's conformers;
  - *Add a batch* grows an append-only database;
  - *Remove from the list*.
- **Connect a descriptor pipeline**, **Get a library from the cluster** and the
  **MolSSI** downloadable libraries are here too.

### Workflows

![The Workflows step in Expert mode](images/guide/22_expert_workflows.png)

Every combination of ticked split × recipe × selector is one workflow, run with
every ticked model family across its hyperparameter grid.

| control | default | notes |
|---|---|---|
| outcome | ΔΔG‡ if ee exists, asked with the temperature | or ee, yield, or any label |
| train / test hold-out | 80/20 | 100/0 means no hold-out. Each split records the fraction it actually achieved |
| train / validation | chosen from the molecule count | leave-one-out up to 15 molecules, otherwise 5-fold × 5. Not tunable on purpose: picking the fold assignment that scores best is how an optimistic estimate is made |
| ranking metric | RMSE | MAE or R². R² is always reported |
| models to keep | 10, per workflow | or overall |
| seed | 0 | |
| splits | random, y-equidistant | also binned-by-outcome, scaffold, cluster, Kennard-Stone (interpolation), leave-one-group-out (needs a group column), no hold-out |
| preprocessing | standard | also minimal, strict pruning, robust, none. A model that needs scaling (ridge, LASSO, elastic net, PLS, kNN, SVR, GP) is refused with *none* |
| selection | top-k by correlation, forward BIC | also LASSO, random-forest importance, mutual information, bidirectional stepwise MVLR, and **chemist's choice** (name the descriptors yourself; the only mode with no search, so no selection optimism) |
| models | MVLR, ridge, LASSO, random forest, GP | also elastic net, PLS, gradient boosting, SVR, kNN |
| refinement | on: swap each descriptor for the near-duplicates pruned for duplicating it, 3 rounds | a swap must beat the criterion's own noise |
| y-randomisation | on, 50 permutations, top 5 models per workflow | the rest show *untested* and can be tested from the results table |
| COBRA | on, every kept model | expensive. The estimate prices it, and it can also be run per model afterwards |
| max descriptors | one per three training molecules | override, recorded |
| thresholds | CV R² ≥ 0.4, hold-out ≥ 0.3, p ≤ 0.05, ≥ 5 molecules per descriptor | |

**Estimate the time** is refused, with the reason, when nothing is ticked,
when a model needs scaling the recipe does not provide, when
leave-one-group-out has no column, or when *chemist's choice* has no
descriptors.

### Run, Results, Screening, Library

These are the same in both modes. **Library** lists past runs, saved models and
the cache.

---

## Where everything is written

Every run writes `data/runs/<run_id>/`:
- `manifest.json`: every step, with its parameters, the hashes of its inputs and
  outputs, the code version and the package versions. It also records which mode
  built the settings (`interface_mode`) and the temperature ΔΔG‡ was derived at.
- `results.json`: the leaderboard.
- `artifacts/`: the exact table and descriptor matrix that were modelled, and
  the split indices.
- `plots/`.

The README's [Traceability](../README.md#traceability) section has the rest.
