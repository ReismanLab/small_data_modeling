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

*Used for:* data curation, Bayesian-optimised model screening, prediction,
feature analysis and the VERIFY predictive-ability tests. Invoked through
`backend/robert_io.py`. This project deliberately does not reimplement any of
it.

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

## Libraries

| Library | Used for | Citation |
|---|---|---|
| **scikit-learn** | models, cross-validation, feature selection | Pedregosa, F.; et al. *J. Mach. Learn. Res.* **2011**, *12*, 2825–2830 |
| **RDKit** | SMILES parsing, canonicalisation, stereochemistry, Morgan fingerprints, scaffolds | Landrum, G.; et al. RDKit: Open-source cheminformatics. https://www.rdkit.org |
| **NumPy** | numerics throughout | Harris, C. R.; et al. *Nature* **2020**, *585*, 357–362 |
| **pandas** | tabular data | McKinney, W. *Proc. 9th Python in Science Conf.* **2010**, 56–61 |
| **SciPy** | χ² intervals for the noise floor (optional; a Wilson–Hilferty approximation is used when absent) | Virtanen, P.; et al. *Nat. Methods* **2020**, *17*, 261–272 |
| **matplotlib** | all figures | Hunter, J. D. *Comput. Sci. Eng.* **2007**, *9*, 90–95 |
| **SHAP** | feature attribution, via ROBERT | Lundberg, S. M.; et al. *Nat. Mach. Intell.* **2020**, *2*, 56–67 |
| **BayesianOptimization** | hyperparameter search, via ROBERT | Nogueira, F. **2014**. https://github.com/bayesian-optimization/BayesianOptimization |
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
| Outcome-balanced, ligand-grouped, repeated inner cross-validation; automatic leave-one-ligand-out below 26 ligands | `modeling.py` | this project, from the measurements in CLAUDE.md |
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

## Attribution note

This tool is a layer around other people's work. The chemistry, the descriptors
and the modelling protocols are theirs; what is original here is the descriptor
library management, the provenance chain, the domain-specific data-integrity
checks, and the reporting of experimental noise as a ceiling on model quality.
