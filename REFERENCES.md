# References

Everything this pipeline depends on, uses, or reimplements, and where each is
used in the code. If you publish anything produced with this tool, cite the
components you actually exercised — most runs touch ROBERT, scikit-learn, RDKit
and BUNNY at minimum.

## The dataset and chemistry this is built for

**BUNNY descriptor library**
Gutiérrez-Valencia, N. E.; Schleinitz, J.; Wild, T. H.; et al. *BUNNY: An
N,N-Bidentate Nitrogen Ligand Descriptor Library — Development and Application
to Modeling of Ni-Catalyzed Asymmetric Cross-Electrophile Coupling Reactions.*
ACS Catal. **2026**. https://doi.org/10.1021/acscatal.6c02585

Schleinitz, J.; Gutierrez Valencia, N.; Williams, W.; Wild, T.; Mantin, D.;
Sigman, M.; Doyle, A.; Reisman, S. *Bidentate Unified N,N-Ligand Library (BUNNY)
Descriptor files.* Zenodo **2026**, CC-BY-4.0.
https://doi.org/10.5281/zenodo.19224101

*Used for:* the descriptor library itself; the ΔΔG‡ sign convention and
constants (`backend/thermo.py`, verified against SI Table S15); the N1/N2 donor
assignment convention; the ligand-class taxonomy behind
`leave_one_class_out` (`backend/splits.py`); the descriptor naming axes that
generate swap groups (`backend/names.py`); the honest-evaluation protocol of
SI §6.4 and the baseline comparison (`backend/baselines.py`).

## The machine learning engine

**ROBERT**
Dalmau, D.; Alegre-Requena, J. V. *ROBERT: Bridging the Gap between Machine
Learning and Chemistry.* WIREs Comput. Mol. Sci. **2024**, *14*, e1733.
https://robert.readthedocs.io

*Used for:* the protocol this app's own engine follows - nested descriptor
selection inside every fold, y-shuffling as a test against chance, a verdict on
each model - and the published benchmark numbers in `data/benchmarks/` that the
reproduction plan compares against. `backend/robert_io.py` writes ROBERT's input
CSVs and reads its output, so the handoff is in place, but **ROBERT itself has
not yet been invoked by the app**; the model search, y-randomisation and
verdicts you see today are this project's own implementations. Cite ROBERT for
the protocol either way.

**AQME** — not currently required, since BUNNY descriptors are precomputed.
Cite it if you use ROBERT's SMILES-to-descriptor path.
Alegre-Requena, J. V.; et al. *AQME: Automated Quantum Mechanical Environments
for Researchers and Educators.* WIREs Comput. Mol. Sci. **2023**, *13*, e1663.

## Modelling protocols reimplemented here

**Sigman lab linear modelling workflow**
https://github.com/SigmanGroup/python-modeling — bidirectional stepwise MLR,
feature curation and threshold analysis, by Austin LeSueur, Ellyn Peters, Cian
Kingston, Tobias Gensch and others.

`backend/sparse_mlr.py` reimplements the protocol of
`mlr_utils.bidirectional_stepwise_regression` independently; **no code was
copied**, and it must not be — that repository carries no licence file. Three
things about their implementation are worth recording, because each is easy to
guess wrong:

- `n_candidates` (default 30) is the **beam width over candidate models**
  (`n_candidates * step` subsets survive each step), not a descriptor budget.
  Their descriptor list is never truncated: step 1 is
  `todo = [(feature,) for feature in features]`.
- Subsets are scored by **leave-one-out Q²** (`calculate_q2`, `LeaveOneOut()`).
  Our `criterion="press"` is that statistic in closed form, not a substitute for
  it.
- The intra-model collinearity limit (`collinearity_cutoff`, 0.5) is a constraint
  *within* a candidate model, not a filter over the descriptor table.

Any pool bound in our version is ours, not theirs: they search once, while this
project refits selection inside every cross-validation fold of every workflow.

**Sigman lab multi-threshold analysis**
https://github.com/SigmanGroup/Multi-Threshold-Analysis-Public — used for the
yield classification model in BUNNY Case Study I.

**BNNY analysis scripts**
https://github.com/SigmanGroup/BNNY — ligand addition, filtering, property
collection and the notebooks that generate the published models, including
`modeling/linear_modeling_oos_validations_cs1.ipynb`.

*Used for:* `backend/sparse_mlr.py` implements the bidirectional stepwise MLR
protocol these repositories describe — standard scaling, small subsets, an
intra-model collinearity limit of R² ≤ 0.5, and selection penalised by the
train–validation gap. It is an independent implementation, **not** a copy:
`python-modeling` carries no licence file, so its code is not vendored here.
Numbers from `sparse_mlr` should be checked against those notebooks before being
trusted.

**COBRA — benchmarking regression models on few-entry catalysis datasets**
Cao, Z.; Cavallo, L. et al. *COBRA web application to benchmark linear regression
models for catalyst optimization with few-entry datasets.* *Cell Reports Physical
Science* **2024**, *5*, 102348.
DOI [10.1016/j.xcrp.2024.102348](https://doi.org/10.1016/j.xcrp.2024.102348).
Code: https://github.com/AOCD-lab/cobra — **MIT licensed**.

*Used for:* `backend/cobra.py` implements its five tests — leave-one-out Q²,
scaled-R² y-scrambling, bootstrap stability of predictions *and* of coefficients,
prediction of the top few systems held out by measured performance, and a
simulated optimisation campaign scored by precision / recall / accuracy. Their
implementation drives a Fortran best-subset MLR through matrix files on disk;
ours has to run any of this project's estimators on an in-memory dataframe and to
group by ligand, which their matrix format has no notion of. So the procedures
are followed and the code is not copied, even though the MIT licence would allow
it. The two tests that exist nowhere else in this project are the extrapolation
to the best few and the campaign simulation, and they are the point of the paper:
a random hold-out asks whether a model interpolates among the ligands you have,
and a catalyst optimisation asks whether it can point above them.

## Reaction data and reaction representations

**Open Reaction Database**
Kearnes, S. M.; Maser, M. R.; Wleklinski, M.; Flores, A.; Aldeghi, M.; Aspuru-
Guzik, A.; Doyle, A. G.; Jensen, K. F.; Coley, C. W. *The Open Reaction
Database.* J. Am. Chem. Soc. **2021**, *143*, 18820–18826.
https://doi.org/10.1021/jacs.1c09820 — schema and data at
https://open-reaction-database.org (`ord-schema`, Apache-2.0).

*Used for:* `backend/ord_import.py` downloads a dataset by id and flattens it
into a table - one column per input role under the submitter's own label, the
solvent pooled from every role, one column per measurement - with the
`reaction_role` deciding which component names a column. Datasets are parquet
holding serialized protobuf, so `ord-schema` is a dependency. If you model an
ORD dataset, cite the dataset's own publication as well; the id resolves to it
on the ORD site.

**DRFP — differential reaction fingerprint**
Probst, D.; Schwaller, P.; Reymond, J.-L. *Reaction classification and yield
prediction using the differential reaction fingerprint DRFP.* Digital Discovery
**2022**, *1*, 91–97. https://doi.org/10.1039/D1DD00006C — code
https://github.com/reymond-group/drfp (MIT).

**rxnfp — reaction transformer fingerprints**
Schwaller, P.; Probst, D.; Vaucher, A. C.; Nair, V. H.; Kreutter, D.; Laino, T.;
Reymond, J.-L. *Mapping the space of chemical reactions using attention-based
neural networks.* Nat. Mach. Intell. **2021**, *3*, 144–152.
https://doi.org/10.1038/s42256-020-00284-w — code https://github.com/rxn4chemistry/rxnfp.

*Used for:* `backend/rxn_fingerprints.py`, the whole-reaction alternative to
per-column descriptors. DRFP is deterministic and reproducible from its package
version; rxnfp downloads weights from the HuggingFace Hub and the run records
the model id **and revision**, since a fingerprint from an unpinned model cannot
be repeated. Neither package is vendored; both are called as published.

**MolSSI Descriptor Libraries**
https://descriptor-libraries.molssi.org — the C-CAS (Center for Computer
Assisted Synthesis) collection of published molecular descriptor libraries:
kraken (monodentate phosphines; Gensch, T.; et al. *J. Am. Chem. Soc.* **2022**,
*144*, 1205–1217), amines, acids, primary alkyl bromides, sulfonimidamides and others,
seventeen in all, plus BUNNY itself.

*Used for:* `backend/remote_libraries.py` catalogues them with verified download
URLs (found by reading the site's own bundle, since none are documented) and
`features.install_from_url` installs one as a name-keyed library. **Each library
has its own paper**, named on its page; cite the one you use, not only the
collection. Auto-QChem (Doyle lab, https://github.com/doyle-lab-ucla/auto-qchem,
GPL-3.0) is listed in the catalogue for completeness and is not downloadable
through the app.

## Libraries

| Library | Used for | Citation |
|---|---|---|
| **scikit-learn** | models, cross-validation, feature selection | Pedregosa, F.; et al. *J. Mach. Learn. Res.* **2011**, *12*, 2825–2830 |
| **RDKit** | SMILES parsing, canonicalisation, stereochemistry, Morgan fingerprints, scaffolds | Landrum, G.; et al. RDKit: Open-source cheminformatics. https://www.rdkit.org |
| **NumPy** | numerics throughout | Harris, C. R.; et al. *Nature* **2020**, *585*, 357–362 |
| **pandas** | tabular data | McKinney, W. *Proc. 9th Python in Science Conf.* **2010**, 56–61 |
| **SciPy** | χ² intervals for the noise floor (optional; a Wilson–Hilferty approximation is used when absent) | Virtanen, P.; et al. *Nat. Methods* **2020**, *17*, 261–272 |
| **matplotlib** | all figures | Hunter, J. D. *Comput. Sci. Eng.* **2007**, *9*, 90–95 |
| **Bokeh** | the interactive plots: parity, split composition, descriptor distribution, the first-pass curve, the screening map | Bokeh Development Team. https://bokeh.org |
| **ord-schema** | decoding Open Reaction Database datasets | Kearnes et al., as above (Apache-2.0) |
| **drfp** | the DRFP reaction fingerprint | Probst, Schwaller & Reymond, as above (MIT) |
| **SHAP** | feature attribution, via ROBERT (not yet exercised) | Lundberg, S. M.; et al. *Nat. Mach. Intell.* **2020**, *2*, 56–67 |
| **BayesianOptimization** | hyperparameter search, via ROBERT (not yet exercised) | Nogueira, F. **2014**. https://github.com/bayesian-optimization/BayesianOptimization |
| **FastAPI**, **uvicorn** | the web interface | https://fastapi.tiangolo.com |
| **React** | the browser interface | https://react.dev |
| **joblib** | model persistence | https://joblib.readthedocs.io |
| **pyarrow** | parquet descriptor batches | https://arrow.apache.org |
| **openpyxl** | reading Excel tables | https://openpyxl.readthedocs.io |

Descriptors in BUNNY were computed with **Gaussian 16**, **MORFEUS**, **NBO 7**,
**CREST/xTB**, **MacroModel/OPLS4** and **Open Babel** — see the BUNNY paper's SI
§4.3 for the full protocol and the citations belonging to it. This pipeline reads
those numbers; it does not compute them.

## Methods

| Method | Where | Source |
|---|---|---|
| ΔΔG‡ from ee, with error propagation | `thermo.py` | standard; constants checked against BUNNY SI Table S15 |
| Mirror-image test for achirality and enantiomer pairs | `stereo.py` | this project |
| Pooled within-group variance, χ² interval, R²_max ceiling | `replicates.py` | standard statistics; the application to descriptor modelling is this project's |
| y-equidistant split | `workflows.py` (wired in), `splits.py` (standalone) | BUNNY SI §6.1.2 |
| Outcome-balanced, molecule-grouped, repeated inner cross-validation; automatic leave-one-molecule-out below 16 molecules (`LOO_MAX_LIGANDS = 15`) | `modeling.py` | this project, from the measurements in CLAUDE.md |
| Bemis-Murcko scaffold split | `chem.py`, `workflows.py` | Bemis, G. W.; Murcko, M. A. *J. Med. Chem.* **1996**, *39*, 2887–2893; RDKit's `MurckoScaffold` |
| Kennard-Stone as a hold-out split, standardised, walking molecules not rows | `workflows.py` | Kennard & Stone, as below |
| Kennard–Stone selection | `splits.py` | Kennard, R. W.; Stone, L. A. *Technometrics* **1969**, *11*, 137–148 |
| Leave-one-class / leave-one-substituent out, grouped by ligand | `splits.py` | BUNNY SI §6.4 |
| Pooled Q² over held-out folds | `splits.py` | BUNNY SI §6.4 |
| Morgan fingerprints as a baseline | `baselines.py` | Rogers, D.; Hahn, M. *J. Chem. Inf. Model.* **2010**, *50*, 742–754 |
| Ligand-class one-hot baseline | `baselines.py` | BUNNY SI §6.4 |
| Bidirectional stepwise MLR with intra-model collinearity limit | `sparse_mlr.py` | Sigman lab workflow, as above |
| y-randomisation | `validity.py` | Rücker, C.; Rücker, G.; Meringer, M. *J. Chem. Inf. Model.* **2007**, *47*, 2345–2357 |
| Scaled-R² y-scrambling, bootstrap prediction/coefficient stability, extrapolation to the best few, simulated optimisation campaign | `cobra.py` | Cao & Cavallo, *Cell Rep. Phys. Sci.* **2024**, *5*, 102348 (MIT); reimplemented |
| Near-zero-variance and correlation prefilter, with the descriptor-count curve | `prefilter.py` | standard feature filtering (cf. caret's `nearZeroVar`); the two-rule form and the curve are this project's |
| Descriptor swapping among the near-duplicates preprocessing pruned | `refine.py` | this project |
| Content-addressed provenance and caching | `provenance.py`, `cache.py` | this project |
| Append-only descriptor stores | `featurestore.py` | this project |
| Per-column encoders (numeric, library, one-hot with most-frequent reference and rare-level pooling, ordinal by stated order) | `encoders.py` | standard; the measured design rules are this project's |
| Whole-reaction fingerprints | `rxn_fingerprints.py` | DRFP and rxnfp, as above; called, not reimplemented |
| Pairwise R² and variance inflation factor inside a model | `collinearity.py` | standard regression diagnostics; judged against the Sigman intra-model limit of 0.5 |
| Row key from annotated columns; enantiomer folding with the 48 handed descriptors withheld | `ingest.py`, `features.py` | this project |
| ORD flattening by `reaction_role`, solvent pooling by summed volume | `ord_import.py` | this project, over the ORD schema |

## Benchmark datasets

`data/benchmarks/` holds the manifest, the authors' reported models and the
reproduction plan for thirty published datasets drawn from four papers:

- Dalmau, D.; Sigman, M. S.; Alegre-Requena, J. V. *Chem. Sci.* **2025**, *16*,
  8555. https://doi.org/10.1039/D5SC00996K — eleven curated literature datasets.
- Dalmau, D.; Alegre-Requena, J. V. *WIREs Comput. Mol. Sci.* **2024**, *14*,
  e1733 — the ROBERT paper's own benchmark sets.
- Haas, B. C.; Kalyani, D.; Sigman, M. S. *Sci. Adv.* **2025**, *11*, eadt3013.
  https://doi.org/10.1126/sciadv.adt3013 — fourteen worked case studies.
- Dalmau, D.; García-Abellán, D.; Alegre-Requena, J. V. *ACS Catal.* **2026**,
  *16*, 1. https://doi.org/10.1021/acscatal.5c06439.

Every dataset is someone else's experiment; `sources.csv` names the primary
publication for each, and that is the one to cite. The reproduction verified so
far is Lau, Doyle et al., *J. Am. Chem. Soc.* **2021** (adjusted R² 0.74
published; 0.7435 here) — see `data/benchmarks/REPRODUCTION.md`.

## Attribution note

This tool is a layer around other people's work. The chemistry, the descriptors,
the reaction data and the modelling protocols are theirs; what is original here
is the descriptor library management, the column annotation and row key, the
provenance chain, the domain-specific data-integrity checks, and the reporting
of experimental noise as a ceiling on model quality. Where a published procedure
is reimplemented rather than called - the Sigman stepwise search, the COBRA
battery - the reimplementation is named as such, and its numbers should be
checked against the original before being trusted.
