# Reaction correlation workbench

Drop a table of reactions on a browser page - one row per reaction, with the
ligand, the substrate, the solvent, whatever was varied, and what was measured -
say what each column is, choose descriptor databases and workflows, and get back
models you can defend. Every number carries a complete record of how it was
made: the file hash, the database versions, the code version, every parameter of
every step.

It was built to validate and extend the **BUNNY** N,N-bidentate ligand descriptor
library (Gutiérrez-Valencia, Schleinitz, Wild et al., *ACS Catal.* **2026**,
[10.1021/acscatal.6c02585](https://doi.org/10.1021/acscatal.6c02585)), and it
stands on other people's work throughout: the **ROBERT** package for the
machine-learning protocol it follows, the **Sigman group's** modelling code for
the stepwise MLR search, the **COBRA** application for the few-entry benchmark
battery, the **Open Reaction Database**, and the reaction fingerprints of the
Reymond and Schwaller groups. All of them are listed, with what each was used
for, in [the references section below](#references-and-acknowledgements) and
in full in [REFERENCES.md](REFERENCES.md).

> **Status.** The modelling engine in use is this project's own
> (`workflows.py`, `modeling.py`, `sparse_mlr.py`, `validity.py`, `cobra.py`).
> The plan in [PLAN.md](PLAN.md) hands the generic parts to
> [ROBERT](https://robert.readthedocs.io); `backend/robert_io.py` writes ROBERT's
> input files and reads its output, but **ROBERT has not yet been invoked by the
> app**. What is tested is in `tests/test_layer.py` (214 tests, each one
> confirmed to fail when the fix it guards is reverted - see
> [VERIFY.md](VERIFY.md)). What is known to be unfinished is listed in
> [CLAUDE.md](CLAUDE.md) under *Known limits*.

## Installing it

You need **Python 3.11 or newer** and nothing else. Everything the app uses is
installed into a virtual environment inside the project folder, so nothing is
added to your system Python and uninstalling is deleting the folder.

If you have never used a terminal: on macOS open **Terminal** (⌘-space, type
"terminal"); on Windows open **PowerShell** (Start menu, type "powershell"); on
Linux open your usual one. Every command below is typed there, one line at a
time, pressing Return after each.

### 1. Check you have Python

```bash
python3 --version
```

On Windows use `python --version`. You want `3.11` or higher. If the command is
not found, or the number is lower, install Python from
[python.org/downloads](https://www.python.org/downloads/) - on Windows tick
**"Add python.exe to PATH"** on the first screen of the installer, which is the
one step that is easy to miss and the one that causes "python is not
recognized" later. Then close the terminal, open a new one, and check again.

### 2. Check you have git

git is what fetches the code and, later, updates it with one command. Most
machines that have never been used for programming do not have it.

```bash
git --version
```

Any version will do - if it prints a number, skip to the next step. If it is
not found, install it in the terminal:

**macOS.** Apple ships git with the command line developer tools, and asking
for git is enough to be offered them:

```bash
xcode-select --install
```

A dialog box appears; click **Install** and wait (a few minutes). If you have
[Homebrew](https://brew.sh), `brew install git` works too and gives you a newer
git than Apple's.

**Windows.** In PowerShell:

```powershell
winget install --id Git.Git -e
```

Then **close PowerShell and open a new one** - a newly installed program is not
on the PATH of a window that was already open, which is the usual reason
`git --version` still fails right after installing. If `winget` is not found
(Windows 10 without the App Installer), download the installer from
[git-scm.com/download/win](https://git-scm.com/download/win) and accept every
default.

**Linux.** Whichever matches your distribution:

```bash
sudo apt install git            # Debian, Ubuntu
sudo dnf install git            # Fedora, RHEL
sudo pacman -S git              # Arch
```

Check it took:

```bash
git --version
```

You do not need a GitHub account, and you do not need to configure a name or an
email: those are for *writing* commits, and installing the app only reads.

### 3. Get the code

```bash
git clone https://github.com/ReismanLab/modeling_app.git
cd modeling_app
```

That makes a `modeling_app` folder inside whatever folder your terminal is in -
your home folder, if you have not moved. `cd ~/Desktop` first if you would
rather have it on the Desktop.

If the clone asks for a username and password, or says *repository not found*,
the repository is private and your account needs access to it - ask whoever
sent you here rather than retyping the password, since GitHub stopped accepting
account passwords on the command line.

If you would rather not use git at all, download the ZIP from the repository's
green **Code** button, unzip it somewhere you will find again (not inside the
Downloads folder, where it is easy to delete by accident), and `cd` into the
unzipped folder. Everything works, except that updating means downloading a
fresh ZIP each time.

Everything from here on is run **from inside that folder**. If a command says
"no such file", you are probably somewhere else: `pwd` on macOS and Linux, `cd`
alone on Windows, tells you where you are.

### 4. Start it

```bash
python3 run.py
```

On Windows: `python run.py`, or `py run.py` if that is not found.

The first run creates `.venv/` and downloads the packages - several minutes and
a few hundred megabytes, with a lot of output. It is finished when it prints

```
  Open your browser at:  http://127.0.0.1:8000
```

Open that address in your browser and you have the app. Stop it with **Ctrl-C**
in the terminal (Ctrl, not ⌘, on macOS too). Later runs skip the install and
start in seconds.

> `./run.sh` does exactly the same thing on macOS and Linux. On Windows use
> `python run.py`: `run.sh` is a bash script and hard-codes `.venv/bin/python`,
> which is `.venv\Scripts\python.exe` there. `run.py` branches on the platform,
> so it is the one entry point that works everywhere.

### 5. Confirm the install is healthy

Optional, and the fastest way to find out that something is wrong before you
trust a number. In a second terminal, in the same folder:

```bash
./.venv/bin/python selftest.py
```

It walks the whole pipeline without the browser and should end by reporting
**CV R² 0.7794** - the same number every time, because it plants a correlation
and checks that it is recovered. On Windows the interpreter is
`.venv\Scripts\python`.

### Updating it

```bash
git pull
python3 run.py --install
```

The `--install` reinstalls the requirements, which is only needed when they
have changed; `python3 run.py` alone is enough otherwise.

### Optional extras

Two things are left out of the install because they are large, and the app runs
and says what is missing when you ask for them:

```bash
./.venv/bin/python -m pip install robert                      # the ROBERT handoff
./.venv/bin/python -m pip install torch transformers rxnfp    # the learned reaction fingerprint (~2.5 GB)
```

### If something goes wrong

| what you see | what it means |
|---|---|
| `python: command not found` | Python is not installed, or not on your PATH. Try `python3`, or `py` on Windows; otherwise reinstall from python.org with **Add to PATH** ticked. |
| `git: command not found`, or `git` opens a help page and nothing else | git is not installed, or you installed it in a window that was already open - close the terminal, open a new one, and check `git --version` again. See step 2. |
| `No module named venv`, or the virtual environment cannot be created | On Debian or Ubuntu: `sudo apt install python3-venv`. |
| The install fails part-way | Run `python3 run.py --install` again - a half-finished download is the usual cause. If it keeps failing, delete the `.venv` folder and start over. |
| `Address already in use` | The app is already running in another window, or something else has port 8000. Use `python3 run.py --port 8011` and open that port instead. |
| The page loads but is blank | The interface fetches React, Babel and Bokeh from CDNs, so the first load needs internet. |
| `python3 run.py` works but `./run.sh` says "permission denied" | `chmod +x run.sh`, or just use `python3 run.py`. |
| Numbers do not reproduce | You are probably running a different interpreter from the one `run.py` built - see the table in the next section. This project pins `scikit-learn` and `pandas` deliberately. |

## Running it

Once installed, every later start is:

```bash
python3 run.py
```

Then open <http://127.0.0.1:8000>. Stop it with Ctrl-C.

To reinstall dependencies after pulling changes, or to serve somewhere else:

```bash
python run.py --install
python run.py --port 8011
```

### Running the other scripts

The commands below spell out the virtual environment's interpreter, because the
bare `python` on a machine with conda or several Pythons installed is usually
**not** the one `run.py` created - and this project pins `scikit-learn` and
`pandas` deliberately, so the wrong interpreter will not reproduce a published
coefficient.

| | macOS / Linux | Windows |
|---|---|---|
| the interpreter | `./.venv/bin/python` | `.venv\Scripts\python` |
| the test suite | `./.venv/bin/python tests/test_layer.py` | `.venv\Scripts\python tests\test_layer.py` |
| the self-test | `./.venv/bin/python selftest.py` | `.venv\Scripts\python selftest.py` |
| descriptor status | `./.venv/bin/python descriptors.py status --verify` | `.venv\Scripts\python descriptors.py status --verify` |

Everywhere else in this repository's documentation you will see
`./.venv/bin/python`; on Windows substitute `.venv\Scripts\python`.

No descriptor databases yet? Generate synthetic ones and a messy demo table:

```bash
./.venv/bin/python make_demo_data.py   # writes data/features/*_demo and data/demo/
./.venv/bin/python selftest.py         # walks the whole pipeline without the browser
```

`selftest.py` is the fastest way to confirm an install is healthy. It checks
that a planted correlation is recovered (CV R² 0.7794, the same number every
time), that the manifest records every step, that plots render, that a saved
model can screen new molecules, and that a repeated run comes back from cache
with identical numbers.

## What happens, in order

Seven tabs: **Data**, **Descriptors**, **Workflows**, **Run**, **Results**,
**Screening**, **Library**. The first five are the stages of a run; the last two
are places you come back to.

1. **Name your project.** Leave it blank and the filename is used; rename it
   at any time. The name is what the library lists a run under; the file's own
   hash is the identity underneath, so two projects may safely share a name.

2. **Load the data.** Either upload an Excel or CSV table (the header row is
   detected, and can be overridden), or paste an **Open Reaction Database**
   dataset id and the app downloads it and flattens it into a table - one column
   per input role, the solvent pooled from every role, one column per
   measurement, with a report of every choice it made.

3. **Say what each column is.** Every column starts *ignored*; a one-click
   suggestion fills in what detection found, and you correct it. A column is a
   **label** (ee, yield, or anything else under its own name), the **reaction
   id**, a **reaction input** (reactant, reagent, catalyst, solvent, product,
   condition - each read as a structure, a name or a number), a **descriptor**
   already in the file, a **name or code** used only as a caption, or ignored.
   The row key follows: the id if you gave one, else the combination of the
   inputs - and with one structure column that is its canonical SMILES, so a
   ligand table behaves exactly as a ligand table should. Rows with identical
   inputs are replicates; the app tells you how many reactions were measured
   more than once and asks whether to average them or keep every row grouped.
   Anything wrong becomes a numbered warning with the spreadsheet rows involved
   and what to do about it. Errors block; warnings do not.

4. **Descriptors.** Pick one or more databases. They can live here, on a synced
   group folder (see [data/features/README.md](data/features/README.md)), or be
   **downloaded** from the MolSSI Descriptor Libraries, where seventeen
   published libraries are catalogued with their real download URLs. Coverage is
   checked molecule by molecule, distinguishing molecules *absent* from a
   database from those *missing one descriptor*; enantiomers are folded onto the
   library's stored configuration, and the 48 handedness-dependent descriptors
   are withheld rather than mislabelled. An optional **first pass** removes
   near-constant and near-duplicate descriptors before any modelling, with the
   descriptor-count curve drawn so the correlation threshold is a choice rather
   than a convention - click the curve to set it.

   How the reaction is represented follows the annotations: each input can have
   its own encoder (a database lookup by structure, one-hot or ordinal for a
   category, numeric for a condition), or the whole reaction can become a
   **DRFP** or **rxnfp** fingerprint built from the structure columns, with the
   conditions kept as numbers beside it.

5. **Workflows.** If your table has an ee column, ΔΔG‡ is derived from it at a
   temperature you can set and becomes the default outcome, with the question
   put explicitly. Then checklists, each with the reasoning behind an ⓘ:

   - **Train / test splitting** - random, y-equidistant (the BUNNY protocol),
     binned-by-outcome, scaffold, cluster, Kennard-Stone, leave-one-group-out,
     or no hold-out; one hold-out fraction for the run, with each split
     recording the fraction it actually achieved. Every split moves whole
     molecules or whole reactions together.
   - **Preprocessing** - five recipes; scaling is fitted on training rows only,
     and a model that needs scaling is refused with the one recipe that skips it.
   - **Descriptor selection** - top-k by correlation, forward BIC, LASSO,
     random-forest importance, mutual information, the Sigman-style
     **bidirectional stepwise MVLR** search (leave-one-out Q² in closed form,
     intra-model R² ≤ 0.5), or a **chemist's choice** of named descriptors with
     the pruned near-duplicates of each offered as alternatives. Selection is
     refitted inside every cross-validation fold, and the descriptor count is
     capped at one per three training rows.
   - **Model families** - MVLR, ridge, LASSO, elastic net, PLS, random forest,
     gradient boosting, Gaussian process, SVR, k-nearest neighbours.
   - **Refinement and validity** - swap each retained descriptor for the
     near-duplicate that preprocessing pruned, y-randomisation, the COBRA
     battery, and how many models to keep per workflow.

   The inner train/validation protocol is chosen from the molecule count
   (leave-one-out below 16, otherwise 5-fold repeated five times) and stated
   before the run. Every combination you tick becomes a separate workflow, all
   of them compared, and the estimate screen prices the run stage by stage.

6. **Run.** Each workflow is fitted with every chosen model family across its
   hyperparameter grid. Selection and preprocessing are refitted inside every
   fold; the hold-out set is scored once and never used to choose. The best
   models per workflow are refined by descriptor swapping, tested against a
   shuffled outcome with the whole search repeated, and put through the COBRA
   battery: leave-one-molecule-out Q², scaled y-scrambling, bootstrap stability
   of predictions and coefficients, the error when the *best* few are held out,
   and a simulated optimisation campaign scored by precision and recall.

7. **Results.** A leaderboard with one row per kept model - one per
   architecture and descriptor set, the other hyperparameters recorded on it -
   showing cross-validated R² and RMSE, both hold-out statistics, p against
   chance, the verdict (*pass*, *untested*, *borderline*, *fail*; an untested
   model never ranks above a tested pass) and the COBRA metrics. **detail ↗**
   opens one model on its own page: the equation, captioned by estimator so a
   ridge equation is not read as least squares; every descriptor clickable to
   its distribution across the molecules and the library's own record of how it
   was computed; collinearity as pairwise R² and VIF; the plots; the swaps; the
   battery. Tests that were skipped for cost can be run per model afterwards.
   The split is drawn once per distinct partition, molecule on hover.

8. **Keeping a model.** Saving writes the fitted estimator, the fitted
   preprocessing and a metadata file naming the run, the dataset hash, the
   database file hashes, the code version and the environment.

9. **Screening.** Starts from the data: choose the file the models were fitted
   on, the databases and the outcome, and get an exhaustive sortable table of
   *every* model ever kept on that data, saved or not. Tick some and screen the
   whole library: a prediction per model, the mean, the spread, an Excel export
   with the provenance beside it, and one 2D map of the molecule space per model
   with the measured molecules drawn as outlined squares on the same colour
   scale. Under ee or ΔΔG‡ the map keeps the most *selective* candidates in
   either direction, not the most positive.

## A database that keeps growing

A descriptor database you keep adding to is stored as **append-only batches**:
files written once and never touched again, listed in an `index.json` that
records each one's hash. Adding descriptors only ever adds a file, so a synced
folder cannot produce a write conflict; a version is "batches 1..n", and a saved
model pins the batch hashes it used.

```bash
python descriptors.py init ~/path/to/NiH2 --label "Ni(H)2 complex" --method DFT …
python descriptors.py connect NiH2 ~/path/to/NiH2
python descriptors.py add NiH2 new_rows.csv --note "September run"
python descriptors.py status NiH2 --verify
```

Full details, including the paths to paste for Google Drive, Box, SharePoint
and Dropbox, are in [data/features/README.md](data/features/README.md).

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
inputs identified by hash. Every step is also cached on the hash of its name,
code version, parameters and inputs, so re-running something unchanged comes
straight back and changing one setting recomputes only what depends on it.

## Benchmarks

`data/benchmarks/` holds a manifest of thirty published datasets from four
papers (Dalmau, Sigman & Alegre-Requena, *Chem. Sci.* 2025; Dalmau &
Alegre-Requena, *WIREs* 2024; Haas, Kalyani & Sigman, *Sci. Adv.* 2025; Dalmau,
García-Abellán & Alegre-Requena, *ACS Catal.* 2026), the models their authors
reported, and a reproduction plan comparing this app's protocol with theirs and
with ROBERT's. The Lau/Doyle *JACS* 2021 set reproduces: adjusted R² 0.74
published, 0.7435 here. See [data/benchmarks/REPRODUCTION.md](data/benchmarks/REPRODUCTION.md).

## Layout

```
backend/
  paths.py            every path in one place
  provenance.py       hashing, manifests, code and environment fingerprints
  cache.py            content-addressed step cache
  chem.py             SMILES canonicalisation, Bemis-Murcko scaffolds (RDKit)
  identity.py         how a row is keyed: structure, name, id or reaction
  ingest.py           reading tables, column annotation, the row key, warnings
  ord_import.py       Open Reaction Database datasets flattened into tables
  matching.py         why a molecule was not found: stereo, tautomer, salt
  stereo.py           mirror-image test: achirality and enantiomer pairs
  thermo.py           ee to ΔΔG‡: temperature, sign convention, the 100% ceiling
  names.py            reversible name sanitisation, swap groups from BUNNY's axes
  replicates.py       pooled σ, the error floor, and R²_max
  features.py         descriptor databases, coverage, enantiomer folding
  featurestore.py     append-only batch stores, for a database that grows
  remote_libraries.py the MolSSI descriptor libraries that can be downloaded
  encoders.py         per-column representation: numeric, library, one-hot, ordinal
  rxn_fingerprints.py whole-reaction fingerprints: DRFP and rxnfp
  prefilter.py        the unsupervised first pass and its descriptor-count curve
  workflows.py        splitting / preprocessing / selection registries
  splits.py           standalone splits: Kennard-Stone, leave-one-class-out
  modeling.py         model zoo, grouped inner cross-validation
  sparse_mlr.py       bidirectional stepwise MLR (Sigman protocol, reimplemented)
  metrics.py          scoring, in numpy
  refine.py           descriptor swapping among the pruned near-duplicates
  validity.py         y-randomisation and the verdict thresholds
  cobra.py            the COBRA battery (Cao & Cavallo, reimplemented)
  collinearity.py     pairwise R² and VIF inside a finished model
  baselines.py        Morgan, ligand-class and mean baselines
  robert_io.py        handoff files to and from ROBERT (not yet invoked)
  runtime.py          measured time estimates
  pipeline.py         the orchestrator
  plots.py            static figures
  interactive.py      Bokeh plots: parity, split, projection, descriptor, curve
  depict.py           structure drawings as SVG
  catalogue.py        which models exist, and which data each came from
  store.py            saving models, and reusing them for screening
  export.py           Excel export with provenance beside the predictions
  sessions.py         one uploaded table and its decisions
  main.py             HTTP layer
frontend/
  index.html          loads React and Babel from a CDN - no build step
  app.jsx             the whole interface
  app.css
data/
  features/           descriptor databases, or pointers to them
  sessions/           uploaded tables and their column decisions
  runs/               manifests, results, artifacts, plots
  saved_models/       kept models with full metadata
  benchmarks/         published datasets and the reproduction plan
  cache/              content-addressed step cache
```

A new split, recipe, selector, model family or encoder is one entry in the
relevant registry dict plus a branch in its function; the interface reads the
registries and redraws itself.

## Notes and limits

- Everything runs on this machine. Cluster submission is not implemented.
- RDKit is required for structures. Without it, molecules are matched as text
  and the scaffold split, enantiomer folding and drawings stop working; the
  header says so.
- The front end fetches React, Babel and Bokeh from CDNs, so the first page
  load needs internet.
- A model fitted on a **reaction** representation (several inputs, or a
  fingerprint) cannot yet be screened: screening candidates are the descriptor
  libraries' molecules. A molecule-keyed model screens as before.
- ROBERT is not invoked; the y-randomisation and COBRA tests are this project's
  own implementations of published procedures.
- Model families are chosen for datasets of tens of molecules. With fewer than
  ~20, expect *borderline* and *fail* verdicts and treat any model as a
  hypothesis.

## References and acknowledgements

This tool is a layer around other people's work. If you publish anything made
with it, cite the components you exercised. [REFERENCES.md](REFERENCES.md) has
the full list with where each is used in the code; these are the ones that
shaped the app.

**The chemistry and the data it was built for**

- **BUNNY** - Gutiérrez-Valencia, N. E.; Schleinitz, J.; Wild, T. H.; et al.
  *ACS Catal.* **2026**, [10.1021/acscatal.6c02585](https://doi.org/10.1021/acscatal.6c02585);
  descriptor files on Zenodo, [10.5281/zenodo.19224101](https://doi.org/10.5281/zenodo.19224101)
  (CC-BY-4.0). The libraries, the ΔΔG‡ conventions, the N1/N2 assignment, the
  descriptor naming axes that give swap groups, the y-equidistant split and the
  evaluation protocol of its SI.
- **Open Reaction Database** - Kearnes, S. M.; Maser, M. R.; Wleklinski, M.;
  et al. *J. Am. Chem. Soc.* **2021**, *143*, 18820,
  [10.1021/jacs.1c09820](https://doi.org/10.1021/jacs.1c09820); schema and data
  at [open-reaction-database.org](https://open-reaction-database.org)
  (`ord-schema`, Apache-2.0). Imported by `ord_import.py`.
- **MolSSI Descriptor Libraries** - [descriptor-libraries.molssi.org](https://descriptor-libraries.molssi.org),
  the C-CAS collection of published descriptor libraries (kraken, amines,
  acids, alkyl bromides, and thirteen more), downloadable from the Descriptors step. Each library
  carries its own citation on its page; cite the one you use.

**The modelling protocols followed**

- **ROBERT** - Dalmau, D.; Alegre-Requena, J. V. *ROBERT: Bridging the Gap
  between Machine Learning and Chemistry.* *WIREs Comput. Mol. Sci.* **2024**,
  *14*, e1733, [10.1002/wcms.1733](https://doi.org/10.1002/wcms.1733); code and
  docs at [robert.readthedocs.io](https://robert.readthedocs.io). Its
  CURATE → GENERATE → VERIFY protocol - nested selection, y-shuffling, the
  scoring of a model against chance - is what this app's own engine follows, and
  its published benchmarks are the targets in `data/benchmarks/`.
- **Sigman group modelling code** - [SigmanGroup/python-modeling](https://github.com/SigmanGroup/python-modeling)
  (bidirectional stepwise MLR, `mlr_utils.py`, by LeSueur, Peters, Kingston,
  Gensch and others), [SigmanGroup/BNNY](https://github.com/SigmanGroup/BNNY)
  (the notebooks behind BUNNY's published models) and
  [SigmanGroup/Multi-Threshold-Analysis-Public](https://github.com/SigmanGroup/Multi-Threshold-Analysis-Public).
  `sparse_mlr.py` reimplements their stepwise protocol - leave-one-out Q² as the
  criterion, a beam over candidate models, an intra-model R² limit of 0.5 -
  independently: **no code was copied**, because `python-modeling` carries no
  licence file.
- **COBRA** - Cao, Z.; Poater, A.; Cavallo, L.; et al. *COBRA web application
  to benchmark linear regression models for catalyst optimization with few-entry
  datasets.* *Cell Rep. Phys. Sci.* **2024**, *5*, 102348,
  [10.1016/j.xcrp.2024.102348](https://doi.org/10.1016/j.xcrp.2024.102348);
  code at [AOCD-lab/cobra](https://github.com/AOCD-lab/cobra) (MIT). `cobra.py`
  follows its five tests, reimplemented to run any estimator here and to group
  by molecule.
- **y-randomisation** - Rücker, C.; Rücker, G.; Meringer, M. *J. Chem. Inf.
  Model.* **2007**, *47*, 2345.
- **Kennard-Stone selection** - Kennard, R. W.; Stone, L. A. *Technometrics*
  **1969**, *11*, 137.
- **Bemis-Murcko scaffolds** - Bemis, G. W.; Murcko, M. A. *J. Med. Chem.*
  **1996**, *39*, 2887, via RDKit; the scaffold split.

**Reaction fingerprints**

- **DRFP** - Probst, D.; Schwaller, P.; Reymond, J.-L. *Digital Discovery*
  **2022**, *1*, 91, [10.1039/D1DD00006C](https://doi.org/10.1039/D1DD00006C)
  (MIT, `pip install drfp`).
- **rxnfp** - Schwaller, P.; Probst, D.; Vaucher, A. C.; et al. *Nat. Mach.
  Intell.* **2021**, *3*, 144,
  [10.1038/s42256-020-00284-w](https://doi.org/10.1038/s42256-020-00284-w).

**Benchmark sources** - Dalmau, Sigman & Alegre-Requena, *Chem. Sci.* **2025**,
*16*, 8555; Haas, Kalyani & Sigman, *Sci. Adv.* **2025**, *11*, eadt3013;
Dalmau, García-Abellán & Alegre-Requena, *ACS Catal.* **2026**, *16*, 1; and the
primary datasets they curate, listed in `data/benchmarks/sources.csv`.

**Software** - scikit-learn (Pedregosa et al., *JMLR* 2011), RDKit
([rdkit.org](https://www.rdkit.org)), NumPy, pandas, SciPy, matplotlib, Bokeh,
FastAPI, React. Full citations in [REFERENCES.md](REFERENCES.md).
