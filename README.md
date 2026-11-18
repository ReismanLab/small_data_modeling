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

## Getting started

**Install:** Python 3.11+, then

```bash
git clone https://github.com/ReismanLab/modeling_app.git
cd modeling_app
python3 run.py
```

and open <http://127.0.0.1:8000>. The first run takes a few minutes to set
itself up. Never used a terminal, don't have git or Python, or something went
wrong: [docs/INSTALL.md](docs/INSTALL.md) goes step by step, Windows included.

**First analysis:** [docs/USER_GUIDE.md](docs/USER_GUIDE.md) walks through the
PyOx example in [`examples/pyox`](examples/pyox/README.md) - 41 ligands, ee and
yield, and the descriptor library computed for them - from upload to a ranked
list of models, with screenshots of every screen.

**Your own descriptors from the cluster:** the
[quick start](docs/ORCA_DESCRIPTORS.md#quick-start-from-smiles-to-models) is
nine steps from a list of SMILES, through
[orca_descriptors](https://github.com/ReismanLab/orca_descriptors) on the
cluster, to a library ticked in the app and ready to model.

## Documentation

| | |
|---|---|
| [INSTALL.md](docs/INSTALL.md) | installing Python, git and the app; updating; the optional extras; what to do when something fails |
| [USER_GUIDE.md](docs/USER_GUIDE.md) | every screen, in **Default mode** (load the data, tick a database, get models) and **Expert mode** (every control and its default) |
| [STATISTICS.md](docs/STATISTICS.md) | every number the app shows - CV R², the two hold-out statistics, the permutation p-value, the verdict, VIF, the COBRA battery, the conformer ICC - what it is and how to read it |
| [VISUALIZATIONS.md](docs/VISUALIZATIONS.md) | every plot, from the parity plot to the 3D conformer view, and what to look for in each |
| [ORCA_DESCRIPTORS.md](docs/ORCA_DESCRIPTORS.md) | a nine-step quick start, then bringing in a library from [orca_descriptors](https://github.com/ReismanLab/orca_descriptors): pulling it from the cluster, connecting it, the 3D geometries, and what to do about missing molecules |

## Two modes

The switch at the top right of every page.

- **Default** - for a first look at a dataset. You load the table, check the
  column guesses, confirm the reaction temperature (ee becomes ΔΔG‡), tick a
  descriptor database and say how many descriptors a model may use. The app
  removes near-duplicate descriptors, picks whichever way of handling missing
  values keeps more molecules, holds out a y-equidistant 20%, searches with four
  selectors (forward BIC, Sigman-style stepwise MVLR, top-k, mutual
  information) and three model families (MVLR, ridge, kNN), and tests every kept
  model against shuffled outcomes. The settings come from one place,
  `workflows.default_preset()`, and are listed before the run.
- **Expert** - every control on every screen, as below.

A run records which mode built its settings.

## What happens, in order

Seven tabs: **Data**, **Descriptors**, **Workflows**, **Run**, **Results**,
**Screening**, **Library**. The first five are the stages of a run; the last two
are places you come back to. Briefly - the [user guide](docs/USER_GUIDE.md) has
the detail:

1. **Data.** Upload an Excel or CSV table, or import an **Open Reaction
   Database** dataset, and say what each column is: a reaction input (keyed by
   structure, name or number), a label (ee, yield, anything else), the id, a
   descriptor already in the file, a caption, or ignored. Rows with identical
   inputs are replicates. Problems become numbered warnings naming the
   spreadsheet rows.
2. **Descriptors.** Tick one or more descriptor databases - local, on a synced
   group folder, [pulled from the cluster](docs/ORCA_DESCRIPTORS.md), connected
   from an orca_descriptors repository, or downloaded from the MolSSI
   Descriptor Libraries. Coverage is checked molecule by molecule, enantiomers
   are folded onto the library's stored configuration, and an optional first
   pass removes near-constant and near-duplicate descriptors. Inputs can also be
   one-hot, ordinal or numeric, or the whole reaction a DRFP/rxnfp fingerprint.
3. **Workflows.** ΔΔG‡ derived from ee at your temperature; train/test splits
   (random, y-equidistant, binned, scaffold, cluster, Kennard-Stone,
   leave-one-group-out, none); preprocessing recipes; descriptor selection
   (top-k, forward BIC, LASSO, random-forest importance, mutual information,
   bidirectional stepwise MVLR, or your own list); model families; refinement
   and validity tests. Every combination is a separate workflow, all compared.
4. **Run.** Priced stage by stage before it starts. Selection and preprocessing
   are refitted inside every fold, every split keeps a molecule's rows
   together, and the hold-out is scored once and never used to choose.
5. **Results.** A leaderboard ranked verdict-first, each model on its own page:
   the equation, every descriptor clickable to its distribution and its site on
   the molecule (in 3D when the geometries are connected), collinearity, plots,
   alternative descriptors, the COBRA battery.
6. **Screening.** Every model ever kept on a dataset, saved or not; score a
   whole library, with the mean, the spread, a map of the molecule space and an
   Excel export carrying the provenance.
7. **Library.** Past runs, saved models, the cache.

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
  orca_pipeline.py    connecting an orca_descriptors repository, library by library
  cluster_sync.py     pulling a library from the cluster, extracting, connecting
  encoders.py         per-column representation: numeric, library, one-hot, ordinal
  rxn_fingerprints.py whole-reaction fingerprints: DRFP and rxnfp
  prefilter.py        the unsupervised first pass and its descriptor-count curve
  workflows.py        splitting / preprocessing / selection registries, Default-mode preset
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
docs/                 install, user guide, statistics, visualizations, orca_descriptors
  images/             screenshots, regenerated by scripts/capture_screenshots.py
examples/
  pyox/               the worked example: measurements and a descriptor library
  *.py                runnable examples (jupytext; make_notebooks.py builds notebooks)
scripts/
  capture_screenshots.py  re-takes every screenshot in docs/ from a running app
data/
  features/           descriptor databases, or pointers to them
  sessions/           uploaded tables and their column decisions
  runs/               manifests, results, artifacts, plots
  saved_models/       kept models with full metadata
  benchmarks/         published datasets and the reproduction plan
  cache/              content-addressed step cache
  cluster_sync/       one folder per cluster pull: commands, log, table hashes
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
