# N,N-ligand correlation workbench

> **Status: mid-refactor.** The modelling engine is being handed to
> [ROBERT](https://robert.readthedocs.io) while this project keeps what has no
> equivalent elsewhere — descriptor-library management, ΔΔG‡ handling,
> stereochemical integrity checks, chemically meaningful splits, and reporting
> experimental noise as a ceiling on model quality. See [PLAN.md](PLAN.md) for
> what is done and what is next, and [REFERENCES.md](REFERENCES.md) for
> everything this depends on and how to cite it.
>
> New modules (`thermo`, `stereo`, `names`, `replicates`, `splits`,
> `sparse_mlr`, `baselines`, `robert_io`) are tested: `python tests/test_layer.py`.
> The older engine (`modeling`, `workflows`, `validity`) still runs but is
> scheduled for deletion during milestone M1.


Drop a table of ligands with yields and ee values on a browser page, choose
which descriptor databases and workflows to use, and get back models you can
defend — each one carrying a complete record of how it was made.

## Running it

You need Python 3.11 or newer and nothing else. The first run builds a virtual
environment in `.venv/` and installs everything into it.

**Any platform — macOS, Linux, Windows:**

```bash
python run.py
```

**macOS and Linux** can also use the shell script, which does the same thing:

```bash
./run.sh
```

Then open <http://127.0.0.1:8000>. Stop it with Ctrl-C.

To reinstall dependencies after pulling changes, or to serve somewhere else:

```bash
python run.py --install
python run.py --port 8011
```

> On Windows, use `python run.py`. `run.sh` is a bash script and it hard-codes
> `.venv/bin/python`, which on Windows is `.venv\Scripts\python.exe` — `run.py`
> branches on the platform, so it is the one entry point that works everywhere.
> If `python` is not on your PATH, try `py run.py`.

### Running the other scripts

The commands below are written with the virtual environment's interpreter
spelled out, because the bare `python` on a machine with conda or several
Pythons installed is usually **not** the one `run.py` created — and this project
pins `scikit-learn` and `pandas` deliberately, so the wrong interpreter will not
reproduce a published coefficient.

| | macOS / Linux | Windows |
|---|---|---|
| the interpreter | `./.venv/bin/python` | `.venv\Scripts\python` |
| the test suite | `./.venv/bin/python tests/test_layer.py` | `.venv\Scripts\python tests\test_layer.py` |
| the self-test | `./.venv/bin/python selftest.py` | `.venv\Scripts\python selftest.py` |
| descriptor status | `./.venv/bin/python descriptors.py status --verify` | `.venv\Scripts\python descriptors.py status --verify` |

Everywhere else in this repository's documentation you will see
`./.venv/bin/python`; on Windows substitute `.venv\Scripts\python`. Forward
slashes work in the Python arguments themselves, so only the interpreter path
differs.

No descriptor databases yet? Generate synthetic ones and a messy demo table:

```bash
./.venv/bin/python make_demo_data.py   # writes data/features/*_demo and data/demo/
./.venv/bin/python selftest.py         # walks the whole pipeline without the browser
```

`selftest.py` is the fastest way to confirm an install is healthy. It checks
that a planted correlation is recovered, that the manifest records every step,
that plots render, that a saved model can screen new ligands, and that a
repeated run comes back from cache with identical numbers.

## What happens, in order

Seven tabs: **Data**, **Descriptors**, **Workflows**, **Run**, **Results**,
**Screening**, **Library**. The first five are the stages of a run; the last two
are places you come back to.

0. **Name the project.** Given at upload and carried into every run made from
   that file, so the library lists what a run was *for* rather than an id like
   `run-20260827-150641`. Renameable at any time; the id remains the key
   underneath, so two projects may safely share a name.
1. **Your table.** Excel or CSV. Column roles are detected by content, not just
   by name — the ligand column is the one whose values actually parse as
   structures. Anything wrong becomes a numbered warning with the spreadsheet
   rows involved and what to do about it. Errors block; warnings do not. A file
   with ligands and no outcomes is accepted and routed to virtual screening.
2. **Descriptors.** Pick one or more databases. They can live here or on a
   synced group folder — see [data/features/README.md](data/features/README.md)
   for the two layouts and how to connect one. Coverage is checked ligand by
   ligand, distinguishing ligands that are *absent* from the database (they need
   calculating) from ligands that are merely *missing a descriptor added later*
   (only that column needs computing). Either way you can drop them, or write a
   job specification that restates the exact protocol from the database's own
   metadata so newly computed rows stay comparable with the old ones.
3. **Workflows.** Choose splitting strategies, preprocessing recipes and
   descriptor-selection methods. Every combination you tick becomes a separate
   workflow, and all of them are compared. Defaults are pre-ticked.

   If your table has an ee column, ΔΔG‡ is derived from it and becomes the
   default outcome — with the question put explicitly, because it is a change to
   what you are modelling. ΔΔG‡ is the free-energy difference the descriptors act
   on and is roughly linear in them; ee is a bounded ratio that compresses
   exactly the interesting end. Selection methods include the Sigman-style
   **bidirectional stepwise MVLR** search, which reports the top ten comparable
   models rather than one: a descriptor appearing in most of them is a finding,
   one appearing in a single model is a coincidence.
4. **Search.** Each workflow is fitted with every chosen model family across its
   hyperparameter grid. Selection is made on cross-validation inside the
   training set; the hold-out set is scored once and never used to choose.
5. **Refinement.** The best models are fine-tuned by swapping each retained
   descriptor for other members of its group, keeping a swap only when
   cross-validation improves. This is where a statistically convenient
   descriptor gets replaced by the physically meaningful one.
6. **Statistical validity.** The outcome is shuffled and the whole descriptor
   search repeated, many times, giving a p-value that accounts for the search
   itself. That, the external R², and the ligands-per-descriptor ratio are
   checked against thresholds you can see and change. Models are labelled
   *pass*, *untested*, *borderline* or *fail*, and a model that nobody tested
   against chance is never ranked above one that was tested and passed.
6b. **The COBRA battery.** Twelve metrics that ask a different question from
   everything above: leave-one-ligand-out Q², COBRA's scaled form of
   y-scrambling, bootstrap stability of the predictions *and* of the
   coefficients, the error when the **best** few ligands are held out, and a
   simulated optimisation campaign scored by precision and recall. The last two
   are the ones a catalyst optimisation actually asks and a random hold-out
   cannot. It runs on every kept model by default and can be started per model
   from the results table afterwards, which is usually the better trade — the
   estimate screen prices it either way.
7. **Results.** A table, one row per kept model: the model, its selection and
   preprocessing, the descriptors chosen, cross-validated R², both hold-out
   statistics, CV RMSE, p vs chance, the verdict, and the COBRA metrics.
   **detail ↗** opens one model on its own page in a new tab — the equation, the
   checks, the plots, the descriptor swaps and the full battery — so the table
   stays open beside it. Any stage of any past run can also be replotted: the
   data as given, how it was split, which descriptors scored well, every
   candidate model, parity and residuals, the permutation null, the descriptor
   swaps, the COBRA radar.
8. **Keeping a model.** Saving writes the fitted estimator, the fitted
   preprocessing, and a metadata file naming the run, the dataset hash, the
   database file hashes, the code version and the environment. A saved model
   can then score the virtual space — every ligand in your databases that is
   not in your table — flagging any prediction that extrapolates beyond the
   training range, and warning you if a database has changed since.
9. **Screening.** Its own tab, and it starts from the data rather than from a
   list of saved models. Choose the file the models were fitted on — identified
   by its own contents, so the same spreadsheet uploaded twice under two project
   names is one origin — then the descriptor databases and the outcome. You get
   an exhaustive, sortable table of *every* model ever kept on that data, saved
   or not, with the columns from the results board plus the train/test split each
   one was judged on; click a heading to sort, click again to reverse. Tick the
   ones you want and screen the whole library with them: a prediction column per
   model, plus the mean, how many models produced a value, and the spread between
   them — a large spread on a high mean is a ligand worth measuring precisely
   because the models cannot agree about it. A model that was never saved is
   refitted from its run and gives the identical prediction. Models predicting
   different outcomes are refused rather than merged, and the outcome filter
   catches that before you have ticked anything. Every column sorts, including
   each model's own prediction column, the mean and the spread; the table shows
   the hyperparameters, the replicate policy and the code fingerprint of each run,
   because two rows that look identical in the other columns can score very
   differently on one of those. Alongside it, one 2D map over every descriptor the
   chosen models use between them, with the measured and predicted distributions
   beside it — which is how you notice a linear model predicting a selectivity no
   chemistry supports. Alongside it, an interactive 2D map of the ligand space
   coloured by the predicted outcome, with the ligands you have already measured
   drawn as outlined squares at their measured value on the same scale — so a
   bright point far from every square is both the most interesting candidate and
   the one the model is extrapolating hardest to. One map per model, because the
   axes are a projection of that model's own descriptors.

## A database that keeps growing

A descriptor database you keep adding to is stored as **append-only batches**:
files written once and never touched again, listed in an `index.json` that
records each one's hash. Adding descriptors only ever adds a file, so a synced
folder cannot produce a write conflict; a version is "batches 1..n", and a saved
model pins the batch hashes it used. Months later the app can still tell you
*"four batches were added since; this model's own data is intact"* rather than
just *"the file changed"*.

Manage it with buttons (**Descriptors → Connect a database stored elsewhere**,
then **Add new descriptors**) or from the command line:

```bash
python descriptors.py init ~/path/to/NiH2 --label "Ni(H)2 complex" --method DFT …
python descriptors.py connect NiH2 ~/path/to/NiH2
python descriptors.py add NiH2 new_rows.csv --note "September run"
python descriptors.py status NiH2 --verify
```

Full details, including the exact paths to paste for Google Drive, Box,
SharePoint and Dropbox — and the one sync setting you must change — are in
[data/features/README.md](data/features/README.md).

## Traceability

Every run writes `data/runs/<run_id>/`:

```
manifest.json     every step: parameters, input hashes, output hashes, timing,
                  code version (git commit or source hash), package versions
results.json      the leaderboard, the kept models, the verdicts
artifacts/        the exact table and descriptor matrix that were modelled,
                  and the split indices
plots/            whatever you asked to look at
```

Nothing is computed without a record, and nothing is recorded without its
inputs identified by hash. If two runs disagree, comparing their manifests tells
you why.

## Cache

Every step is keyed by the hash of its own name, the code version, its
parameters and its inputs. Change one setting and only what depends on it is
recomputed; re-run something unchanged and the stored result comes straight
back. Clearing the cache (Library tab) only ever costs time.

## Layout

```
backend/
  paths.py        every path in one place
  provenance.py   hashing, manifests, code and environment fingerprints
  cache.py        content-addressed step cache
  chem.py         SMILES canonicalisation and scaffolds (RDKit optional)
  ingest.py       reading tables, detecting columns, warnings
  thermo.py       ee to ΔΔG‡: temperature, sign convention, the 100% ee ceiling
  stereo.py       mirror-image test: achirality and enantiomer pairs
  names.py        reversible name sanitisation, and swap groups from BUNNY's axes
  replicates.py   pooled σ, the error floor, and R²_max
  splits.py       train/test splits, all grouped by ligand
  sparse_mlr.py   bidirectional stepwise MLR (the interpretable published kind)
  baselines.py    Morgan, ligand-class and mean baselines
  robert_io.py    handoff to and from ROBERT
  features.py     descriptor databases, coverage, calculation requests
  featurestore.py append-only batch stores, for a database that grows
  workflows.py    splitting / preprocessing / selection registries
  modeling.py     model zoo and single-candidate evaluation
  metrics.py      scoring, in numpy
  refine.py       descriptor swapping within groups
  validity.py     y-randomisation and the thresholds
  runtime.py      measured time estimates
  pipeline.py     the orchestrator
  plots.py        retrospective figures
  sessions.py     one uploaded table and its decisions
  store.py        saving models, and reusing them
  main.py         HTTP layer, thin
frontend/
  index.html      loads React from a CDN - no build step
  app.jsx         the whole interface
  app.css
data/
  features/       your descriptor databases, or pointers to them
                  (see data/features/README.md)
  sessions/       uploaded tables and their column decisions
  runs/           manifests, results, artifacts, plots
  saved_models/   kept models with full metadata
  cache/          content-addressed step cache
  calculation_requests/  job specs for missing descriptors
```

## Adding to it

A new split strategy, preprocessing recipe, selection method or model family is
one entry in the relevant registry dict plus a branch in its function. The
interface reads the registries and redraws itself, so nothing in the front end
needs touching.

## Notes and limits

- Everything runs on this machine. Cluster submission is deliberately not
  implemented; the time estimator is where it would plug in.
- RDKit is optional but strongly recommended — without it, ligands are matched
  as raw text rather than as canonical structures, and scaffold splitting stops
  working. The interface says so in its header when RDKit is missing.
- The front end fetches React from a CDN, so the very first page load needs
  internet. After that it is cached by the browser.
- Model families are chosen for datasets of tens to a few hundred ligands.
  With fewer than ~20 ligands, expect *borderline* and *fail* verdicts, and
  treat any model as a hypothesis rather than a predictor.
