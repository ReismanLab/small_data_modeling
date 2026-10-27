I have enough verified material. Writing the report now.

---

# Feature Preprocessing and Dimensionality Reduction for Physical-Organic Descriptor Sets on Small Ligand Libraries

**Scope:** the n ≈ 20–40 molecule, p ≈ 150–200 descriptor regime — e.g. ~30 phosphines drawn from the Kraken organophosphorus(III) library, or a Sigman-style bespoke DFT parameter set.

**Retrieval caveat, stated up front:** the scite MCP account hit its monthly cap (25 calls) partway through this work. Papers marked **[FT]** were read as full text or indexed excerpts; papers marked **[MD]** had bibliographic metadata verified against Crossref/DataCite but their content was not read directly, so claims attributed to them are stated at paraphrase level and never in quotation marks. Nothing below is a guessed DOI.

---

## Part A — Annotated tool inventory

### A.1 Descriptor generation: conformer-ensemble physical-organic parameters

**Kraken** is the reference library for this problem. Gensch et al. (2022) [FT abstract] computed descriptors for 1,558 monodentate organophosphorus(III) ligands "based on representative conformer ensembles," then trained ML models to extrapolate to >300,000 more. Two independent verbatim statements pin the descriptor count: Kalikadien et al. (2024) [FT] state Kraken "contains a collection of 300,000 monodentate organophosphorus ligands, accompanied by 190 chemical descriptors that capture their conformational dependence"; Newman-Stonebraker et al. (2021) [FT] describe it as possessing "nearly 200 conformationally representative descriptors." Kalikadien et al. also confirm the data model: free-ligand *and* Ni-bound variants of each compound, at semiempirical QM, DFT, and ML levels.

Code provenance is split and worth getting right. The original JACS-2022 workflow lives at `github.com/the-matter-lab/kraken` (formerly `aspuru-guzik-group/kraken`), Python, **MIT**, last pushed January 2022. A 2024/2025 refactor lives at `github.com/SigmanGroup/kraken` — Python, actively maintained, but **no license file is declared**, so it is effectively all-rights-reserved until the authors add one. The web interface has moved: `kraken.cs.toronto.edu` now redirects to `descriptor-libraries.molssi.org/kraken/` (MolSSI-hosted "KRAKEN v2"). *The descriptor dataset license, as distinct from the code license, could not be confirmed anywhere.*

**morfeus** (Jorner, Jacot-Descombes & Turcani; Python, **MIT** per repo `LICENSE`, `github.com/digital-chemistry-laboratory/morfeus`) computes Sterimol parameters, buried volume, exact ligand cone angle, ligand solid angle, bite angle, SASA, dispersion descriptors, pyramidalization, local force constants, and xTB electronic descriptors — plus conformer tools. It has **no journal paper**; cite the Zenodo concept DOI `10.5281/zenodo.6685218`. Note the Zenodo record lists rights as "Other (Open)" while the repo LICENSE says MIT — cite the repo. Practically important: morfeus was started at AstraZeneca in collaboration with the Aspuru-Guzik, Sigman, and Gensch groups, so it shares authorship with Kraken and is the natural tool for recomputing or extending Kraken-style descriptors on ligands not in the library.

**DBSTEP** (Luchini, Patterson & Paton; Python ≥3.9, **MIT**, `github.com/patonlab/DBSTEP`) computes Sterimol (L, Bmin, Bmax) and %V<sub>bur</sub>, plus the distinctive **Sterimol2Vec / Vol2Vec** scans that measure sterics at a series of distances or radii rather than as a single scalar — a genuinely different shape encoding. It can measure from Gaussian `.cube` electron-density files and has a `--sambvca` compatibility mode. Cite as `10.5281/zenodo.4702097` (quoted from the maintainers' README; *DOI not independently resolved*). DBSTEP is **not** conformer-aware — ensemble handling must be layered on top, which is the key contrast with wSterimol.

**wSterimol** (Brethomé, Fletcher & Paton; Python **PyMOL plugin**, **MIT**, `github.com/patonlab/wSterimol`, archive DOI `10.5281/zenodo.1434439`) automates conformer generation → optimization → RMSD clustering → Boltzmann-weighted Sterimol (wL, wB1, wB5). Documented limitation: "Ring conformers are currently not sampled," and rotatable dihedrals are not auto-detected. The single-conformer CLI ancestor is a separate tool (`github.com/bobbypaton/Sterimol`, `10.5281/zenodo.1320767`), first reported in Piou et al. (2017).

**AQME** (Alegre-Requena et al., 2023) [FT] is the best free end-to-end option if you must generate descriptors yourself. Python, MIT per package metadata (*LICENSE file not directly read*), `github.com/jvalegre/aqme`. Its five modules are CSEARCH (RDKit/CREST conformers), CMIN (xTB/ANI refinement), QPREP (Gaussian/ORCA/PySCF inputs), QCORR (automated error handling), and — critically for this review — **QDESCP**, which "produces Boltzmann-weighted descriptors and properties." The paper states directly: "When comparing computed results with experimental observables, Boltzmann-weighted values are generally advisable for molecules with multiple conformers. This also applies to molecular descriptors, where the utility of approaches that derive an ensemble average for a particular descriptor, or directly use minimum/maximum values, has been demonstrated." Per-conformer xTB output includes charges, fractional occupation densities, Fukui indices, D3 dispersion coefficients, dipole, HOMO–LUMO gap, and polarizability.

**Auto-QChem** (Żurański, Wang, Shields & Doyle, 2022) [FT] is the Gaussian-centric counterpart. Python, **GPL-3.0** (LICENSE file directly verified — note the copyleft if you redistribute), `github.com/doyle-lab-ucla/auto-qchem`, public database at `autoqchem.org`, MongoDB backend with a Dash front end. It yields **NBO charges, Mulliken and APT/ESP-derived charges**, HOMO/LUMO, dipole, polarizability, NMR shielding tensors, plus %V<sub>bur</sub> and Sterimol-type parameters, organized into min/max atomic, substructure-atomic, common-core, and labeled-atomic blocks — the SMARTS-mapped "common core" scheme is what makes descriptors comparable across a congeneric ligand set.

The practical division of labour: **Auto-QChem** when you want Gaussian-quality NBO/ESP/NMR descriptors in a queryable shared database; **AQME** when you want cheap Boltzmann-averaged xTB descriptors over CREST ensembles at a fraction of the cost. **Get Properties** (Sigman group) is the third member of this family — Huang, Huang & Tsai (2026, arXiv preprint) [FT] state that "Automation of steps 1 and 2 has been reported by Doyle (Auto-QChem), Paton (AQME), and Sigman (Get Properties) groups," and their own DFTDescriptorPipeline extends this by folding MLR construction into the same workflow (uses morfeus for Sterimol).

Two adjacent tools worth naming. **SMARTpy** (Miller, Cammarota & Sigman, 2025) [FT] is a free open-source Python package for cavity steric descriptors (V<sub>CAVITY</sub>, entry surface area, contact surface area) obtained by conformational sampling of a generalized probe — built because "Sterimol descriptors are highly dependent upon the selection of the L-axis," which fails for systems with multiple bridging ligands or distinct axial binding sites. **SEQCROW** (Schaefer, Ingman & Wheeler, 2021) [FT] is a UCSF ChimeraX bundle that computes and *visualizes* %V<sub>bur</sub>, cone angles, and Sterimol parameters — useful for sanity-checking descriptor values against the actual 3D structure, which is a step most pipelines skip.

**NBO** itself (Glendening et al., 2019) is **commercial**: $100 individual / $400 site / $2,000 enterprise for binaries, $200/$800 for source, from `charge.wisc.edu`. It is a Gaussian/ORCA/Q-Chem post-processor and is the origin of the "NBO charge" descriptor that appears throughout the Sigman-style literature. *Implementation language (Fortran) not independently confirmed; pagination 40(25), 2234–2241 not verified.*

### A.2 Descriptor generation: general cheminformatics

These matter less for physical-organic work but belong in a complete inventory, mainly as the source of the "throw 1,800 descriptors at 30 molecules" antipattern.

**RDKit** — C++ core with Python/Java/C#/JS bindings, **BSD-3-Clause**, `rdkit.org`. ~200 2D descriptors, Morgan/ECFP fingerprints, ETKDG conformer generation, MMFF/UFF. **No canonical paper exists**; the project's own guidance is to cite the Zenodo concept DOI `10.5281/zenodo.591637` (or the version-specific DOI).

**Mordred** (Moriwaki et al., 2018) [FT] — Python on RDKit, **BSD-3**, >1,800 2D/3D descriptors. The paper's own framing is licensing-driven: "Mordred and all software used by it are licensed under the non-copyleft open-source license. This implies that it can be used in proprietary software." It benchmarks "at least twice as fast as the well-known PaDEL-Descriptor." Note the original repo is **unmaintained**; the live fork is `mordredcommunity` (JacksonBurns), also BSD-3, for Python ≥3.11.

**PaDEL-Descriptor** (Yap, 2011) [FT] — **Java**, 1,875 descriptors + 12 fingerprint types, built on CDK. The source is public domain, but the paper is explicit that CDK/AMBIT2/RapidMiner/Commons-CLI dependencies retain their own licenses (CDK is LGPL) — so it is not a clean single-license grant. Delivery via Java Web Start is now effectively obsolete; a source mirror exists at `github.com/cdk/PaDEL-Descriptor`.

**alvaDesc** (Mauri, 2020) — **commercial/proprietary**, Alvascience, `alvascience.com/alvadesc`. DRAGON's direct successor (same Todeschini/Consonni/Mauri descriptor definitions): ~5,500–6,000 descriptors in ~30 blocks (WHIM, GETAWAY, 3D-MoRSE, Burden eigenvalues, ETA, P_VSA), plus fingerprints and in-GUI descriptor filtering. Compiled binaries for Win/Linux/macOS with CLI, GUI, Python and KNIME bindings. *Implementation language not publicly stated.* The DRAGON ancestry paper (Mauri, Consonni, Pavan & Todeschini, 2006, *MATCH*) has **no DOI**.

**ISIDA / Fragmentor** (Ruggiu et al., 2010; Varnek et al., 2008) — Varnek group, Strasbourg. Fragment *counts* (sequences, augmented atoms, triplets) rather than binary fingerprints, with the property-labelled extension (IPLF) colouring atom vertices by pharmacophore type, partial charge, electronegativity, or logP contribution. **License not confirmed**: precompiled executables "available on request," source by email to Prof. Varnek. Treat as free-but-closed, academic-on-request. *Implementation language unknown.*

**Chemprop** (Yang et al., 2019; Heid et al., 2024) — Python/PyTorch, **MIT**. Belongs here as the *control condition*: a D-MPNN learns its representation end-to-end and therefore bypasses variance filtering, correlation cutoffs, PCA, and VIF triage entirely. It also accepts your DFT descriptors as global features via `--features-path`. But it is data-hungry and will generally lose to curated physical-organic descriptors plus MLR/PLS at n ≈ 30, while sacrificing the mechanistic interpretability that motivates parameterization in the first place. Cite it as the baseline you beat, not the method you use.

### A.3 Preprocessing and modelling software

**scikit-learn** (Pedregosa et al., 2011) — Python, **BSD-3**. JMLR publishes no DOIs; cite `jmlr.org/papers/v12/pedregosa11a.html`, optionally with arXiv:1201.0490. The relevant API surface:

- `feature_selection.VarianceThreshold` — drops features with variance ≤ threshold. **Scale-dependent**, so on raw DFT descriptors (a Sterimol L in Å, an NBO charge in e, a polarizability in au) it is not a meaningful near-zero-variance filter. Use it only at `threshold=0` to kill exactly-constant columns, or after scaling.
- `preprocessing.StandardScaler` — fit on train folds only.
- `decomposition.PCA` (`n_components` as a float = explained-variance fraction) and `KernelPCA`.
- `cross_decomposition.PLSRegression` — the workhorse for p ≫ n; handles collinearity without prior pruning.
- `feature_selection.SelectorMixin` — subclass this to write a custom correlation/VIF pruner that inherits `get_support()`, `transform()`, and `get_feature_names_out()`, and therefore survives `Pipeline` and cross-validation. This is the single most important API for doing small-n descriptor work honestly.
- `pipeline.Pipeline` — chains selector → scaler → model so every fitting step happens *inside* each CV fold.
- `model_selection.permutation_test_score` — y-randomization, built in.

**pandas** (McKinney, 2010; DOI `10.25080/Majora-92bf1922-00a`, plus Zenodo `10.5281/zenodo.3509134`) — BSD-3. `.corr()`, `.nunique()`, `.std()`, and groupby for conformer aggregation.

**feature-engine** (Galli, 2021) — Python, **BSD-3** (note: the JOSS *paper* is CC-BY; the software is BSD-3 — don't conflate). The most directly relevant package, because its selectors are exactly the operations chemists hand-roll: `DropConstantFeatures` (constant *and quasi-constant*, via `tol` = fraction of the dominant value — **scale-independent, unlike VarianceThreshold**), `DropCorrelatedFeatures`, and `SmartCorrelatedSelection`, which finds correlated *groups* and keeps the best member per group by a chosen criterion (model performance, variance, cardinality, or missing-data count) rather than arbitrary first-wins. That last one is the principled answer to "which of two collinear DFT descriptors do I keep?" Also ships `MRMR`, `ProbeFeatureSelection` (shadow-feature control), `DropDuplicateFeatures`, and `RecursiveFeatureElimination`.

**R caret** (Kuhn, 2008) — GPL ≥2. Notably, the paper's abstract advertises that "an example from computational chemistry is used to illustrate the functionality on a real data set." Two functions define the R-side canon:

- `nearZeroVar(x, freqCut = 95/5, uniqueCut = 10)` flags degenerate predictors using **two criteria jointly** — frequency ratio (most-common / second-most-common count) *and* percent unique values — and flags only when freqRatio > `freqCut` **and** percentUnique < `uniqueCut`. This two-criterion design is more defensible than a bare variance cutoff and is worth contrasting explicitly with sklearn's scale-dependent version.
- `findCorrelation(x, cutoff = 0.90)` takes a correlation matrix and, for each over-threshold pair, removes the column with the **larger mean absolute correlation to everything else** — a reasoned choice, not first-wins.
- `findLinearCombos()` uses QR decomposition to catch exact linear dependencies that pairwise correlation misses. On Kraken-style descriptor blocks with Boltz/min/max triplets this is likely to fire.

caret is now maintenance-only. The successor is **tidymodels/recipes**: `step_nzv()` ≡ `nearZeroVar`, `step_corr()` ≡ `findCorrelation`, `step_zv()`, `step_lincomb()`, `step_normalize()`, `step_pca()`, `step_kpca()`. The methodological advantage is structural: a recipe used via `workflows` + `rsample` is **re-estimated inside each resample**, making it the R analogue of sklearn's `Pipeline`. There is **no journal paper** for tidymodels or recipes — cite as software. *recipes MIT license not independently confirmed.*

**mRMR implementations** — five verified, no others:

| Package | Ecosystem | License | Note |
|---|---|---|---|
| `mrmr-selection` | PyPI / conda-forge | ⚠️ **inconsistent** — `LICENSE` says GPL-3.0, `setup.py` says MIT | `mrmr_classif()`, `mrmr_regression()`; pandas/Polars/Spark/BigQuery backends. No paper. |
| `pymrmre` | PyPI | not confirmed | mRMR *ensemble*, C++/OpenMP |
| `pymrmr` | PyPI | not confirmed | Cython wrapper over Peng's original C++; discrete inputs only |
| `praznik` | CRAN | **GPL-3** | Best-documented. `MRMR()`, `MIM()`, `CMIM()`, `JMI()`, `JMIM()`, `DISR()`. Cite Kursa (2021), *SoftwareX* — **not** "Software Impacts". |
| `mRMRe` | CRAN | **Artistic-2.0** | Ensemble variant: draws multiple non-overlapping solutions rather than one greedy path — genuinely useful when descriptors are highly collinear, i.e. exactly the DFT case. Cite De Jay et al. (2013). |

**umap-learn** (McInnes, Healy & Melville, 2018 arXiv:1802.03426 for the method; McInnes, Healy, Saul & Großberger, 2018 JOSS `10.21105/joss.00861` for the software) — Python/Numba, **BSD-3**. The author lists genuinely differ between the two papers; cite both, correctly.

**KNIME Analytics Platform** (Berthold et al., 2008 — use 2008, not 2007) — Java/Eclipse. License model is dual and worth stating precisely: the desktop platform is **GPLv3 with an added exception permitting proprietary extensions through the documented node API**, while the server tier (now KNIME Business Hub) is commercial. Relevant nodes: Low Variance Filter, Correlation Filter, Missing Value, Normalizer, PCA, Feature Selection Loop Start/End — plus RDKit and CDK cheminformatics nodes and the PaDEL plugin. *Third-party pricing figures circulating online are not vendor-confirmed; cite the model, not the numbers.*

**Orange3** (Demšar et al., 2013 — JMLR, **no DOI**; the ACM `10.5555/...` identifier is an internal placeholder, not a real DOI) — Python/Qt, **GPL-3.0+**, University of Ljubljana. Widgets: Rank (info gain, gain ratio, Gini, ANOVA, χ², ReliefF, FCBF), Correlations, PCA, t-SNE/MDS/Freeviz, Hierarchical Clustering. *Full 16-author list not individually verified.*

**DataWarrior** (Sander, Freyss, von Korff & Rufener, 2015) — Java on OpenChemLib, **GPL-3.0**, free binaries, `openmolecules.org/datawarrior`. Chemistry-aware interactive visualization with structures rendered in-plot, physicochemical property calculation, fingerprints (FragFp, PathFp, SphereFp, SkeletonSpheres, 3D pharmacophore), similarity/cluster/SOM analysis, activity-cliff and SAR-table generation, plus a novel unsupervised 2D "rubber-band" scaling projection. For a 30-ligand table it is the fastest way to eyeball descriptor–activity structure without writing code.

---

## Part B — Preprocessing methods

### B.1 Conformer ensemble handling: the step that dominates everything else

For Kraken-style data this is not one preprocessing choice among many — it is the choice with the largest effect on model quality, and it must be made before any pruning.

Brethomé, Fletcher & Paton (2019) [FT, CC-BY] pose the question exactly: "an important question arises regarding which set(s) of 3-D coordinates should be used to define these parameters: is it more appropriate to use the most stable conformation, a catalytically relevant conformation, or an ensemble (Boltzmann) average?" They lay out the three-way option that Kraken later implements: "One may choose to take the most favorable conformer and assume it describes the main steric interactions, or create different sets (maximum and minimum values for instance) in order to explore a range of Sterimol values." Boltzmann weighting "is indeed preferable for linear substituents which may have a flat potential energy surface, for which the different conformers lie very close in energy but may have completely different 3-D shape and, hence, Sterimol values," because "with many accessible conformations, the use of just a single conformer may give rise to potentially misleading steric parameters." They then generalize: "This observation can, of course, be extrapolated to any parameter that is structure-dependent, such as the Tolman's cone angle."

Their most transferable methodological contribution is treating the **conformer spread as an uncertainty estimate**: "the range of values from conformers within 3 kcal/mol of the most stable structure provides a visual way to capture a possible source of uncertainty arising in the resulting models." And the warning that follows is the one to quote in any small-n review:

> "In all cases, this approach enables the impact of conformational effects on model performance to be quickly diagnosed: in particular, these effects may be more significant than statistical model error such that selectivity prediction should be performed more cautiously."

> "The approach taken toward conformational sampling (or even the absence of such considerations) may introduce variations in steric parameters greater than the inherent noise of a statistical model."

Empirically, in their diethylzinc/phosphoramide case, Boltzmann-weighted descriptors gave training R² = 0.96 (RMSE 0.08) and LOOCV R² = 0.87, versus static Sterimol at R² = 0.80 (RMSE 0.18) and LOOCV R² = 0.46 — a collapse of LOO performance for the single-conformer version. For a rigid system (bisphenol desymmetrization) wSterimol was statistically indistinguishable from static (0.96 vs 0.97), which is the safety argument for using ensemble averaging by default. Honestly reported, one case (asymmetric Henry) was marginally *worse* with weighting (0.93 vs 0.95). Sensitivity notes: the RMSD clustering cutoff barely mattered (0.1–1.0 Å gave the same wSterimol values despite very different conformer counts; 0.3–0.5 Å recommended), but "the level of theory has the most critical influence on the final wSterimol values" because it sets the Boltzmann weights.

**Crucially, the min/max variants are not redundant noise.** Newman-Stonebraker et al. (2021) [FT] show that %V<sub>bur</sub>(min) — "a previously unexplored variant of the descriptor" that "quantifies the smallest %V<sub>bur</sub> among all of the ligand's energetically accessible conformers" — succeeds where the Boltzmann average fails:

> "The %V<sub>bur</sub> (min) descriptor revealed sharp cutoffs in reactivity, wherein nearly all ligands above 32% were found to be unreactive… The use of %V<sub>bur</sub> (min), but not %V<sub>bur</sub> (Boltz), allowed for various highly flexible scaffolds such as P(i-Bu)₃, PBn₃, and small (dialkyl)-ortho-biaryl (Buchwald-type) phosphines… to be successfully classified."

They ground this physically: for P(i-Bu)₃ the lowest-energy and Boltzmann-weighted %V<sub>bur</sub> values (38.7% and 39.5%) are both far above the L2Ni-forming range, while an X-ray structure gave 29.0% and 32.2% — "nearly matching that of %V<sub>bur</sub> (min) (31.1%)." The lesson for preprocessing is direct: **do not deduplicate a Boltz/min/max triplet on correlation grounds alone.** The min variant can be the mechanistically correct one, and the very flexibility that makes it differ from the Boltzmann average is what makes it informative.

### B.2 Missing values and reproducibility in Kraken specifically

The Sigman-group Kraken workflow README documents this explicitly. Verbatim: "The original code is designed to ignore descriptors that are assigned `None` as a result of xTB failure. This behavior is retained." So Kraken nulls are principally **per-conformer semiempirical (xTB) property failures** propagated as `None`, not random missingness — which means imputation is not innocuous, because a null carries information about which conformers failed.

Two further documented instabilities bear directly on preprocessing:

- "The conformer search produces slightly different conformers each run, so results vary slightly (around 1%) between runs."
- "For a small number of properties (typically **octant volumes**), the difference between the old and new values for a given monophosphine exceeds 75% of the original value. These differences likely arise from randomness in the conformer search."
- "Several descriptors vary substantially with xTB 6.7.0 or greater (**EA/IP descriptors, nucleophilicity**) because IPEA-xTB is not used for vertical IP/EA calculations."

Practical consequence for a 30 × 190 matrix: **octant-volume columns and xTB-derived EA/IP/nucleophilicity columns are simultaneously the most null-prone and the least run-to-run reproducible**, and are prime candidates for a reproducibility screen before any variance filter. Note also that Kraken outputs are split into `_Ni` (Ni-bound) and `_noNi` (free ligand) blocks; these are highly correlated with each other, and mixing both doubles your effective p for little gain unless the metal-bound geometry is mechanistically motivated.

### B.3 Variance and near-zero-variance filtering

Unsupervised, target-blind, and therefore leakage-free — which makes it the right first step. The caveat is scale dependence: sklearn's `VarianceThreshold` compares raw variances across descriptors in incommensurate units, so any nonzero threshold silently ranks descriptors by unit magnitude rather than informativeness. Two better options: caret's `nearZeroVar()`, which uses the scale-free frequency-ratio and percent-unique criteria jointly, or feature-engine's `DropConstantFeatures`, whose `tol` is a fraction of the dominant value. Lombardo et al. (2025) [FT] illustrate the naive workflow in practice: "In the first step, descriptors with missing values were removed. Therefore, low-variance descriptors were removed using the cutoff value 0.1" — reasonable for their large dataset, but at n = 30 a variance estimate is itself noisy, and a descriptor can pass the filter on the strength of one outlier ligand.

### B.4 Correlation and collinearity pruning, VIF, hierarchical clustering

Rácz, Bajusz & Héberger (2019) [FT] is the best methodological citation here, because it studies *what threshold to use* rather than asserting one. Verbatim:

> "In typical QSAR workflows, the starting pool of molecular descriptors is rationalized based on filtering out descriptors which are (i) constant throughout the whole dataset, or (ii) very strongly correlated to another descriptor. While the former is fairly straightforward, the latter involves a level of subjectivity when deciding what exactly is considered to be a strong correlation. Despite that, most QSAR modeling studies do not report on this step."

That last sentence is the justification for reporting your own threshold explicitly, with a sensitivity check. González et al. (2008) [MD] provides review-level framing: variable selection is "crucial," and "the subsequent design of a quantitative structure-activity relationship (QSAR) model (regression or discriminant) would lead to poor performance if little significant features are selected."

For *which* member of a correlated pair to drop, three defensible rules exist and should be stated rather than left implicit: caret's `findCorrelation` (drop the one with higher mean absolute correlation to the rest), feature-engine's `SmartCorrelatedSelection` (group-wise, keep the best by a declared criterion), or — preferable in physical-organic work — **mechanistic choice**: keep the descriptor with a defensible physical interpretation. Reid, Betinol & Kuang (2023) [FT] argue exactly this framing, that "the application of mechanistic generalizations is at the core of chemical reaction development," which makes domain knowledge a legitimate substitute for a statistical tie-break when n is too small to arbitrate.

**Hierarchical clustering of descriptors with one representative per cluster** is the natural generalization of pairwise correlation pruning, since it handles correlated *groups* rather than pairs — relevant because Kraken's Boltz/min/max triplets and its `_Ni`/`_noNi` duplication form obvious clusters. Li et al. (2021) [MD] implement exactly this: clustering-based preliminary screening with automatic selection of representative descriptors to reduce redundancy. (*Abstract not retrieved verbatim; treat this characterization as paraphrase.*)

**On VIF specifically: I could not find a citable methodological paper on VIF in QSAR descriptor selection.** Searches returned only supplemental materials, package docs, and applications using it in passing. My recommendation is to cite Rácz et al. (2019) for the correlation-filter argument and treat VIF as standard regression diagnostics rather than attributing it to a QSAR-specific source. Note also that at n = 30 with p = 190, VIF is not even computable on the full block — it requires regressing each descriptor on all others, which is rank-deficient until p < n. VIF is a *post-pruning* diagnostic here, not a pruning method.

### B.5 Scaling and standardization, and why it matters for regularized regression

Autoscaling is not cosmetic when a penalty term is involved. Ridge (Hoerl & Kennard, 1970) [MD], lasso (Tibshirani, 1996) [MD], and elastic net (Zou & Hastie, 2005) [MD] all penalize coefficient magnitude, so a descriptor measured in small units acquires a large coefficient and is preferentially shrunk — the penalty becomes a function of your unit choices. Hoerl & Kennard's title framing ("biased estimation for **nonorthogonal** problems") is itself the argument for penalization over deletion when descriptor blocks are collinear: shrinkage keeps the information in correlated groups rather than discarding it arbitrarily. Elastic net is the natural default for p ≫ n with *correlated groups*, which is precisely the Kraken regime. Schoepfer et al. (2024) [MD] provide the closest published precedent: reaction-agnostic featurization of bidentate phosphine-type ligands with **Bayesian ridge regression** — i.e. explicit shrinkage as the answer to p ≫ n on ligand descriptor blocks, rather than aggressive elimination.

For the empirical claim that the *choice* of pretreatment changes conclusions, van den Berg et al. (2006) [FT] is the strongest citation available. They compared centering, autoscaling, Pareto scaling, range scaling, vast scaling, log and power transformation on a real metabolomics dataset and found the methods "greatly affect the outcome of the data analysis and thus the rank of the, from a biological point of view, most important metabolites," concluding that "selecting a proper data pretreatment method is an essential step." Wold, Sjöström & Eriksson (2001) [MD] cover scaling within the PLS workflow. *I could not find a chemometrics-specific tutorial dedicated to autoscaling/mean-centering per se; van den Berg et al. is my recommended substitute.*

The operational rule: **scaling parameters must be estimated on training folds only.** Fitting a `StandardScaler` on all 30 ligands before splitting leaks test-set means and variances into the transform. With n = 30 this is not a rounding error — each held-out ligand is 3.3% of the data, and its influence on the global mean is material.

### B.6 PCA, kernel PCA, PLS, and the case against t-SNE/UMAP as model inputs

PCA is unsupervised and leakage-free with respect to y, and it decorrelates by construction — attractive when 190 descriptors contain obvious redundancy. Its cost is interpretability: a principal component loading over 190 physical-organic parameters is not a mechanistic statement, which forfeits the main reason for using physical-organic descriptors at all.

**PLS is usually the better answer.** Yamaguchi (2022) [FT] states the argument cleanly for this exact regime: "In such a case, the ordinary least squares method cannot be used to generate regression models, and thus, MFA typically employs PLS (partial least squares) regression. PLS regression analysis allows for the use of a large number of descriptors as PLS employs a set of linear combinations of variables, reducing the dimension of descriptors." PLS finds latent variables oriented toward y, so it needs fewer components than PCA to reach the same predictive power — but for that same reason **the number of PLS components is a supervised hyperparameter and must be selected inside cross-validation**, not once on the full dataset.

Kernel PCA extends the idea nonlinearly but adds a kernel and bandwidth to tune on 30 points, which is rarely justifiable.

**On t-SNE and UMAP: use them to look at your data, not to feed your model.** Orlov et al. (2025) [FT] is the closest chemistry-specific evaluation I could retrieve, comparing "Principal Component Analysis (PCA), t-Distributed Stochastic Neighbor Embedding (t-SNE), Uniform Manifold Approximation and Projection (UMAP), and Generative Topographic Mapping (GTM)… in terms of neighborhood preservation and visualization capability" on ChEMBL sets. (*Year ambiguity: online 2024-12-05, issue 44(1) is 2025; Wiley cites 2025.*) The UMAP authors' own hedging is itself the caution — UMAP "is competitive with t-SNE for visualization quality, and **arguably** preserves more of the global structure," while separately claiming it "has no computational restrictions on embedding dimension, making it viable as a general purpose dimension reduction technique for machine learning." That second claim is the one to push back on at n = 30: both methods optimize local neighborhood structure without preserving global metric relationships, both are stochastic and hyperparameter-sensitive (perplexity, `n_neighbors`, `min_dist`), and neither provides a stable out-of-sample transform of the kind a CV fold requires. Embedding coordinates are therefore not reproducible features.

**Flagging a genuine gap:** I could **not** retrieve a paper that explicitly warns against using t-SNE/UMAP coordinates as *model inputs* rather than for visualization. Orlov et al. frame everything as visualization. If that claim is load-bearing in your review, it needs another retrieval pass, or should be argued from first principles (no stable out-of-sample transform, no metric preservation) rather than cited.

### B.7 Unsupervised versus supervised pruning, and the leakage problem

This is the section where small-n work most often goes wrong, and the evidence is unambiguous.

Ambroise & McLachlan (2002) [FT] gave the canonical statement: "the test error or the leave-one-out cross-validated error is calculated without allowance for the selection bias… because the cross-validation of the rule is not external to the selection process; that is, gene selection is not performed in training the rule at each stage of the cross-validation process." Their demonstration is that "when correction is made for the selection bias, the cross-validated error is no longer zero for a subset of only a few genes." They recommend 10-fold over leave-one-out CV, plus the .632+ bootstrap — directly relevant guidance at n = 30.

Varma & Simon (2006) [FT] quantified it on **null** data with no real signal: "the CV error estimate for the Shrunken Centroid with the optimal parameters was less than 30% on 18.5% of simulated training data-sets. For SVM with optimal parameters the estimated error rate was less than 30% on 38% of 'null' data-sets. Performance of the optimized classifiers on the independent test set was no better than chance." Their prescription: "Proper use of CV… requires that all steps of the algorithm, including classifier parameter tuning, be repeated in each CV loop. A nested CV procedure provides an almost unbiased estimate of the true error."

Demircioğlu (2021) [FT] measured the effect size across ten real high-p/low-n datasets: "Applying the feature selection incorrectly prior to the cross-validation showed a bias of up to 0.15 in AUC-ROC, 0.29 in AUC-F1, and 0.17 in Accuracy." That is the magnitude of improvement people typically claim for a new method.

Baumann & Baumann (2014) [FT] is the chemistry-native version, and it studies CV *in combination with variable selection* — exactly this setting: "Double cross-validation reliably and unbiasedly estimates prediction errors under model uncertainty for regression models. As compared to a single test set, double cross-validation provided a more realistic picture of model quality and should be preferred over a single test set." Useful design detail: "the parameters for the inner loop of double cross-validation mainly influence bias and variance of the resulting models, while the parameters for the outer loop mainly influence the variability of the resulting prediction error estimate."

Cawley & Talbot (2010) — JMLR, **no DOI**, `jmlr.org/papers/v11/cawley10a.html` — adds that the *variance* of the model-selection criterion matters as much as its bias, because a noisy CV criterion can itself be overfitted during tuning. At n = 30 each fold is tiny and the criterion is very noisy, so this is not an abstract concern.

And the bluntest finding, from Kuncheva et al. (2020) [FT, **arXiv preprint 2008.12025 — not peer reviewed**], on exactly the n≈30/p≈190 shape: they "derive the required sample size for declaring two features different," illustrate "the heavy dependency between feature set and classifier, which poses a question to classifier-agnostic feature selection methods," and conclude that "it may be better to refrain from feature selection from very wide datasets rather than return misleading output to the user."

The operational split is therefore: **unsupervised steps** (null removal, constant/near-constant removal, correlation clustering, PCA, scaling — anything that never touches y) can in principle be done once, though doing them inside the CV loop is cheap and strictly safer. **Any step that consults y** — univariate filtering, mRMR, stepwise/forward selection, RFE, lasso path selection, PLS component count — must be refit inside every fold, or your reported error is not an error estimate.

This is also where the Sigman-style forward-stepwise workflow needs care. Sigman & Werth (2021) [FT] describe their procedure candidly: "Forward stepwise linear regression was used to identify model candidates which were evaluated based on common statistical metrics [R², leave-one-out (LOO), k-fold] as well as more qualitative metrics such as minimal number of parameters and the presence of cross-terms." Forward stepwise over ~190 candidates evaluated by LOO on 30 points is exactly the configuration Ambroise & McLachlan and Varma & Simon warn about, unless the *stepwise search itself* is nested inside the outer resampling. The qualitative criteria they add — few parameters, mechanistically sensible cross-terms — are a real mitigation, but they are not a substitute for nested validation.

### B.8 mRMR and redundancy-aware selection

Peng, Long & Ding (2005) [MD] is the primary citation for selecting features that are individually informative *and* mutually non-redundant — the formal justification for redundancy-aware selection over univariate filtering when descriptors are heavily intercorrelated, which they always are in a Kraken block. Two caveats at n = 30: mutual-information estimation on 30 continuous observations is very noisy and typically requires discretization, which imposes an arbitrary binning choice; and mRMR is a supervised method, so §B.7 applies in full. The ensemble variants (`mRMRe`, `pymrmre`) that return multiple non-overlapping solutions are arguably the more honest tool here, since they expose the instability of the selection rather than hiding it behind a single ranked list.

### B.9 Validation: what to report at n = 30

Golbraikh & Tropsha (2002) [MD] established that there is no reliable correlation between LOO-cross-validated q² on the training set and R² on an external test set, making high q² a necessary but not sufficient condition for predictive power. At n = 30 with p = 190, LOO-q² is precisely the statistic most likely to mislead. Tropsha (2010) [MD] and Tropsha, Gramatica & Gombar (2003) [MD] add the workflow: data curation, outlier detection, internal *and* external validation, and a declared **applicability domain** used whenever predicting new compounds.

Rücker, Rücker & Meringer (2007) [MD] is the dedicated **y-randomization** paper — the canonical citation for establishing that apparent fit exceeds what chance correlation delivers on a dataset of this shape. This is non-optional at p/n ≈ 6: with 190 descriptors and 30 observations, some subset of three will correlate well with any random response vector. `sklearn.model_selection.permutation_test_score` implements it directly, and the permutation must wrap the *entire* pipeline including selection.

Hawkins (2004) [MD] is the chemistry-specific overfitting classic, distinguishing models that are more flexible than necessary from models that include irrelevant predictors, and arguing that irrelevant predictors actively degrade prediction because coefficients fitted to them inject random variation. (*Abstract is not indexed in Crossref or PubMed and I did not retrieve full text — I am not quoting it.*)

Golbraikh et al. (2003) [MD] covers the complementary problem: how to split a small dataset into training/test sets *non-randomly*, so the test set genuinely lies inside the training set's descriptor space. At n = 30 a random hold-out is unstable enough that this matters more than the model class.

### B.10 Which 30 ligands? Set selection as the dominant design choice

For a fixed budget of 30 experiments, *which* 30 ligands you choose constrains the achievable model more than any preprocessing decision. This literature is directly transferable.

Gensch et al. (2022, ACS Catal.) [FT abstract] is the closest published analogue. Verbatim from the abstract: "A virtual library, kraken, which is representative of the monodentate P(III)-ligand chemical space, was utilized as the basis to represent the discrete ligands as continuous variables. **Using dimensionality reduction and clustering techniques**, we suggested a Phosphine Optimization Screening Set (PHOSS) of **32 commercially available ligands that samples this chemical space completely and evenly**." They further "demonstrate how proximity in ligand space can be a useful guide to further explore ligands when very few active catalysts are known."

**Flagging honestly: I could not verify *which* dimensionality reduction and *which* clustering algorithm PHOSS used.** The paper is paywalled and the ChemRxiv PDF, NSF PAR full text, and Semantic Scholar OA lookup all returned empty. Do not state "PCA + k-means" for PHOSS on this evidence. What *is* verified is the closely related method in Newman-Stonebraker et al. (2021) [FT], which cites the PHOSS preprint as its authority: "The ligand set was assembled from a combined Doyle and Merck Sharp & Dohme inventory to encompass 90 monodentate phosphines that are included in the kraken virtual library, with **k-means clustering applied to enable a selection of structures that broadly covered phosphine chemical space**." So k-means over Kraken descriptors is verifiably the Sigman/Doyle house method for picking a spanning subset. Getting the PHOSS PDF through institutional access to confirm the "Screening Set Design" section is the highest-value follow-up in this whole review.

On the general problem, three Denmark-group papers [all MD, full texts unread]: Zahrt et al. (2019, *Science*) introduced the "universal training set" — selecting a maximally diverse, scaffold-agnostic catalyst subset in descriptor space *before* running any experiments. Henle et al. (2020, *JACS*) is titled for the assignment: "Descriptor validation, subset selection, and training set analysis." Zahrt et al. (2021, *React. Chem. Eng.*) is the most on-point of the three for a 30-experiment budget — its scope is comparing "different methods for training set selection for library-based optimization problems, including algorithmic selection and selection informed by unsupervised learning methods," plus "an array of different metrics for assessment of prediction confidence." Its subtitle — guidelines for deciding which reactions to run first and which to run next — is exactly the question.

One useful terminological note, though I could **not** attribute it to a verified page: this literature appears to treat the greedy **MaxMin criterion and Kennard–Stone sampling as the same procedure**, framed as the maximum diversity problem. Worth stating if you can confirm it. **I found no paper applying D-optimal design to catalyst set selection** — that thread is unresolved.

---

## Part C — Practical recommendations and pitfalls for n ≈ 30, p ≈ 190

**The headline number.** p/n ≈ 6. Any linear model on the untransformed block is rank-deficient; OLS on all 190 descriptors interpolates the data exactly and means nothing. VIF is not computable until p < n. With 190 candidate descriptors and 30 observations, some triple will correlate strongly with any random response — so y-randomization is not a nicety, it is the minimum credible evidence that your model exists.

**A defensible pipeline, in order.**

1. **Decide the ensemble convention first, and keep the triplets.** Choose whether you are working with Boltzmann-averaged, min, max, or all three. Per Newman-Stonebraker et al., min variants can be the mechanistically correct ones and are *not* substitutable for the Boltzmann average — do not deduplicate a Boltz/min/max triplet on correlation grounds. Consider carrying (max − min) as an explicit per-ligand conformational-flexibility feature, following Brethomé et al.'s use of the 3 kcal/mol spread as an uncertainty measure.

2. **Choose one of `_Ni` or `_noNi`, not both**, unless the metal-bound geometry is specifically mechanistically motivated. Carrying both roughly doubles p for highly correlated information.

3. **Screen for nulls and reproducibility, not just variance.** Kraken nulls arise from xTB failures and are informative, not random — dropping the column is safer than imputing. Give octant-volume and xTB EA/IP/nucleophilicity columns extra scrutiny: the Kraken maintainers document them as both null-prone and unstable across conformer-search runs (>75% value swings for octant volumes; ~1% run-to-run variation overall). If you can, recompute a handful of ligands and drop columns that fail to reproduce.

4. **Remove constant and quasi-constant columns using a scale-free criterion** — caret `nearZeroVar()` or feature-engine `DropConstantFeatures` — not sklearn's `VarianceThreshold` at a nonzero threshold on unscaled data. At n = 30 a variance estimate is itself noisy; a descriptor can survive on one outlier ligand.

5. **Cluster correlated descriptors and keep one representative per cluster, choosing the representative mechanistically.** Report the threshold you used and show that conclusions survive a reasonable range of it — Rácz et al. document that most papers simply do not report this step. Run `findLinearCombos()` (or the QR equivalent) to catch exact dependencies that pairwise correlation misses; Boltz/min/max triplets are likely to trip it.

6. **Do everything supervised inside the CV loop.** Wrap selection, scaling, and hyperparameter choice in an sklearn `Pipeline` or a tidymodels `recipe` + `workflow`. Use nested/double CV for the reported error (Varma & Simon; Baumann & Baumann). Never fit a scaler or run a univariate filter on all 30 ligands before splitting.

7. **Prefer shrinkage to aggressive elimination.** Ridge, elastic net, Bayesian ridge, or PLS retain information in correlated descriptor groups instead of discarding it by coin-flip. Schoepfer et al. (2024) applied Bayesian ridge regression to exactly this problem class. If you use PLS, the component count is a supervised hyperparameter — select it inside the loop.

8. **Report y-randomization for the full pipeline** (`permutation_test_score`), an honest nested-CV error, and — if you make any prediction — a declared applicability domain (Tropsha, 2010).

9. **Use t-SNE and UMAP for figures only.** They have no stable out-of-sample transform, do not preserve global metric structure, and are hyperparameter-sensitive; embedding coordinates are not reproducible features. PCA or PLS if you need reduced coordinates that go into a model.

10. **Report the conformational uncertainty alongside the statistical one.** Brethomé et al.'s finding that conformer effects "may be more significant than statistical model error" means a confidence interval computed from residuals alone understates your true uncertainty. This is the most under-reported number in the field.

**Six specific pitfalls.**

- *Reporting LOO-q² as your headline.* Golbraikh & Tropsha showed q² does not track external R²; at n = 30 with p = 190 it is the statistic most likely to flatter you. Report nested CV, not LOO alone.
- *Forward stepwise over 190 descriptors, validated by LOO.* This is the configuration Ambroise & McLachlan and Varma & Simon designed their papers around. Demircioğlu measured the resulting optimism at up to 0.29 in AUC-F1 on real data. The Sigman-style qualitative criteria (few parameters, mechanistically sensible cross-terms) genuinely help but do not substitute for nesting the search.
- *`VarianceThreshold(0.01)` on raw descriptors.* Silently ranks by unit magnitude. Either scale first or use a scale-free filter.
- *Imputing Kraken nulls.* They mark xTB failures, not missing-at-random data.
- *Dropping min/max variants as "redundant."* The Newman-Stonebraker %V<sub>bur</sub>(min) result is the counterexample.
- *Treating set selection as settled.* Which 30 ligands you run constrains your model more than which regularizer you pick. PHOSS (Gensch et al., 2022) and the Denmark training-set papers are the relevant prior art, and if your 30 ligands were chosen by convenience rather than by spanning Kraken descriptor space, that limitation outranks every preprocessing choice discussed above.

**Where the literature is genuinely thin, and where I could not verify.** (i) No citable paper specifically warns against t-SNE/UMAP coordinates as model *inputs* — argue this from first principles or run another search. (ii) No VIF-in-QSAR methodology paper could be verified; a lead (Goodarzi et al., *QSAR Comb. Sci.* 2009, 28, 1487–1499) failed Crossref/PubMed verification and I give no DOI for it. (iii) The PHOSS dimensionality-reduction and clustering internals are unverified. (iv) No D-optimal-design-for-catalyst-selection paper was found. (v) A ChemRxiv preprint titled "Feature Selection in Multivariate Linear Regression Models for Data-Efficient Reaction Optimization" (Schoepfer, Laplaza, Waser, Corminboeuf; reportedly introducing "NaviCat ReaFS") is a bullseye for this topic, but the ChemRxiv ID and deposit date returned by Crossref were mutually inconsistent and no peer-reviewed version was found — **verify independently before citing.** (vi) The Kraken *dataset* license is unconfirmed, and the actively maintained `SigmanGroup/kraken` repo has no license file at all. (vii) KRAKEN v2 at `descriptor-libraries.molssi.org/kraken/` is a JavaScript SPA that could not be read programmatically; enumerating the exact ~190 descriptor names and their Boltz/min/max suffixes needs a browser session.

---

## References

Alegre-Requena, J. V., Sowndarya S. V., S., Pérez-Soto, R., Alturaifi, T. M., & Paton, R. S. (2023). AQME: Automated quantum mechanical environments for researchers and educators. *WIREs Computational Molecular Science, 13*(5), e1663. https://doi.org/10.1002/wcms.1663

Ambroise, C., & McLachlan, G. J. (2002). Selection bias in gene extraction on the basis of microarray gene-expression data. *Proceedings of the National Academy of Sciences, 99*(10), 6562–6566. https://doi.org/10.1073/pnas.102102699

Baumann, D., & Baumann, K. (2014). Reliable estimation of prediction errors for QSAR models under model uncertainty using double cross-validation. *Journal of Cheminformatics, 6*(1), 47. https://doi.org/10.1186/s13321-014-0047-1

Berthold, M. R., Cebron, N., Dill, F., Gabriel, T. R., Kötter, T., Meinl, T., Ohl, P., Sieb, C., Thiel, K., & Wiswedel, B. (2008). KNIME: The Konstanz Information Miner. In *Data analysis, machine learning and applications* (pp. 319–326). Springer. https://doi.org/10.1007/978-3-540-78246-9_38

Brethomé, A. V., Fletcher, S. P., & Paton, R. S. (2019). Conformational effects on physical-organic descriptors: The case of Sterimol steric parameters. *ACS Catalysis, 9*(3), 2313–2323. https://doi.org/10.1021/acscatal.8b04043

Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research, 11*, 2079–2107. https://www.jmlr.org/papers/v11/cawley10a.html (no DOI)

Crawford, J. M., Kingston, C., Toste, F. D., & Sigman, M. S. (2021). Data science meets physical organic chemistry. *Accounts of Chemical Research, 54*(16), 3136–3148. https://doi.org/10.1021/acs.accounts.1c00285

De Jay, N., Papillon-Cavanagh, S., Olsen, C., El-Hachem, N., Bontempi, G., & Haibe-Kains, B. (2013). mRMRe: An R package for parallelized mRMR ensemble feature selection. *Bioinformatics, 29*(18), 2365–2368. https://doi.org/10.1093/bioinformatics/btt383

Demircioğlu, A. (2021). Measuring the bias of incorrect application of feature selection when using cross-validation in radiomics. *Insights into Imaging, 12*(1), 172. https://doi.org/10.1186/s13244-021-01115-1

Demšar, J., Curk, T., Erjavec, A., Gorup, Č., Hočevar, T., Milutinovič, M., Možina, M., Polajnar, M., Toplak, M., Starič, A., Štajdohar, M., Umek, L., Žagar, L., Žbontar, J., Žitnik, M., & Zupan, B. (2013). Orange: Data mining toolbox in Python. *Journal of Machine Learning Research, 14*, 2349–2353. https://www.jmlr.org/papers/v14/demsar13a.html (no DOI)

Dotson, J. J., van Dijk, L., Timmerman, J. C., Grosslight, S., Walroth, R. C., Gosselin, F., Püntener, K., Mack, K. A., & Sigman, M. S. (2023). Data-driven multi-objective optimization tactics for catalytic asymmetric reactions using bisphosphine ligands. *Journal of the American Chemical Society, 145*(1), 110–121. https://doi.org/10.1021/jacs.2c08513

Dou, B., Zhu, Z., Merkurjev, E., Ke, L., Chen, L., Jiang, J., Zhu, Y., Liu, J., Zhang, B., & Wei, G.-W. (2023). Machine learning methods for small data challenges in molecular science. *Chemical Reviews, 123*(13), 8736–8780. https://doi.org/10.1021/acs.chemrev.3c00189

Galli, S. (2021). Feature-engine: A Python package for feature engineering for machine learning. *Journal of Open Source Software, 6*(65), 3642. https://doi.org/10.21105/joss.03642

Gensch, T., dos Passos Gomes, G., Friederich, P., Peters, E., Gaudin, T., Pollice, R., Jorner, K., Nigam, A. K., Lindner-D'Addario, M., Sigman, M. S., & Aspuru-Guzik, A. (2022). A comprehensive discovery platform for organophosphorus ligands for catalysis. *Journal of the American Chemical Society, 144*(3), 1205–1217. https://doi.org/10.1021/jacs.1c09718

Gensch, T., Smith, S. R., Colacot, T. J., Timsina, Y. N., Xu, G., Glasspoole, B. W., & Sigman, M. S. (2022). Design and application of a screening set for monophosphine ligands in cross-coupling. *ACS Catalysis, 12*(13), 7773–7780. https://doi.org/10.1021/acscatal.2c01970

Glendening, E. D., Landis, C. R., & Weinhold, F. (2019). NBO 7.0: New vistas in localized and delocalized chemical bonding theory. *Journal of Computational Chemistry, 40*(25), 2234–2241. https://doi.org/10.1002/jcc.25873 *(pagination not verified)*

Golbraikh, A., Shen, M., Xiao, Z., Xiao, Y.-D., Lee, K.-H., & Tropsha, A. (2003). Rational selection of training and test sets for the development of validated QSAR models. *Journal of Computer-Aided Molecular Design, 17*(2–4), 241–253. https://doi.org/10.1023/A:1025386326946

Golbraikh, A., & Tropsha, A. (2002). Beware of q2! *Journal of Molecular Graphics and Modelling, 20*(4), 269–276. https://doi.org/10.1016/S1093-3263(01)00123-1

González, M. P., Terán, C., Saíz-Urra, L., & Teijeira, M. (2008). Variable selection methods in QSAR: An overview. *Current Topics in Medicinal Chemistry, 8*(18), 1606–1627. https://doi.org/10.2174/156802608786786552

Harper, K. C., Bess, E. N., & Sigman, M. S. (2012). Multidimensional steric parameters in the analysis of asymmetric catalytic reactions. *Nature Chemistry, 4*(5), 366–374. https://doi.org/10.1038/nchem.1297

Hawkins, D. M. (2004). The problem of overfitting. *Journal of Chemical Information and Computer Sciences, 44*(1), 1–12. https://doi.org/10.1021/ci0342472

Heid, E., Greenman, K. P., Chung, Y., Li, S.-C., Graff, D. E., Vermeire, F. H., Wu, H., Green, W. H., & McGill, C. J. (2024). Chemprop: A machine learning package for chemical property prediction. *Journal of Chemical Information and Modeling, 64*(1), 9–17. https://doi.org/10.1021/acs.jcim.3c01250

Henle, J. J., Zahrt, A. F., Rose, B. T., Darrow, W. T., Wang, Y., & Denmark, S. E. (2020). Development of a computer-guided workflow for catalyst optimization. Descriptor validation, subset selection, and training set analysis. *Journal of the American Chemical Society, 142*(26), 11578–11592. https://doi.org/10.1021/jacs.0c04715

Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634

Huang, Y.-C., Huang, D. C.-Y., & Tsai, Y.-C. (2026). *Automated analysis of DFT output files for molecular descriptor extraction and reactivity modeling* (arXiv:2601.14203). arXiv. https://doi.org/10.48550/arxiv.2601.14203 *(preprint)*

Jorner, K., Jacot-Descombes, L., & Turcani, L. (2025). *morfeus* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.6685218

Kalikadien, A. V., Mirza, A. H., Hossaini, A. N., Sreenithya, A., & Pidko, E. A. (2024). Paving the road towards automated homogeneous catalyst design. *ChemPlusChem, 89*(7), e202300702. https://doi.org/10.1002/cplu.202300702

Kuhn, M. (2008). Building predictive models in R using the caret package. *Journal of Statistical Software, 28*(5), 1–26. https://doi.org/10.18637/jss.v028.i05

Kuncheva, L. I., Matthews, C. E., Arnaiz-González, Á., & Rodríguez, J. J. (2020). *Feature selection from high-dimensional data with very low sample size: A cautionary tale* (arXiv:2008.12025). arXiv. https://doi.org/10.48550/arXiv.2008.12025 *(preprint)*

Kursa, M. B. (2021). Praznik: High performance information-based feature selection. *SoftwareX, 16*, 100819. https://doi.org/10.1016/j.softx.2021.100819

Li, J., Luo, D., Wen, T., Liu, Q., & Mo, Z. (2021). Representative feature selection of molecular descriptors in QSAR modeling. *Journal of Molecular Structure, 1244*, 131249. https://doi.org/10.1016/j.molstruc.2021.131249

Li, J., & Reid, J. P. (2025). Connecting the complexity of stereoselective synthesis to the evolution of predictive tools. *Chemical Science, 16*(9), 3832–3851. https://doi.org/10.1039/d4sc07461k

Luchini, G., Patterson, T., & Paton, R. S. (2022). *DBSTEP: DFT based steric parameters* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.4702097 *(DOI quoted from repository README; not independently resolved)*

Mauri, A. (2020). alvaDesc: A tool to calculate and analyze molecular descriptors and fingerprints. In *Ecotoxicological QSARs* (Methods in Pharmacology and Toxicology, pp. 801–820). Springer. https://doi.org/10.1007/978-1-0716-0150-1_32

McInnes, L., Healy, J., & Melville, J. (2018). *UMAP: Uniform manifold approximation and projection for dimension reduction* (arXiv:1802.03426). arXiv. https://doi.org/10.48550/arXiv.1802.03426 *(preprint)*

McInnes, L., Healy, J., Saul, N., & Großberger, L. (2018). UMAP: Uniform manifold approximation and projection. *Journal of Open Source Software, 3*(29), 861. https://doi.org/10.21105/joss.00861

McKinney, W. (2010). Data structures for statistical computing in Python. In S. van der Walt & J. Millman (Eds.), *Proceedings of the 9th Python in Science Conference* (pp. 56–61). https://doi.org/10.25080/Majora-92bf1922-00a

Miller, B., Cammarota, R. C., & Sigman, M. S. (2025). SMARTpy: A Python package for the generation of cavity steric molecular descriptors and applications to diverse systems. *Digital Discovery, 4*(2), 451–463. https://doi.org/10.1039/d4dd00329b

Moriwaki, H., Tian, Y.-S., Kawashita, N., & Takagi, T. (2018). Mordred: A molecular descriptor calculator. *Journal of Cheminformatics, 10*(1), 4. https://doi.org/10.1186/s13321-018-0258-y

Newman-Stonebraker, S. H., Smith, S. R., Borowski, J. E., Peters, E., Gensch, T., Johnson, H. C., Sigman, M. S., & Doyle, A. G. (2021). Univariate classification of phosphine ligation state and reactivity in cross-coupling catalysis. *Science, 374*(6565), 301–308. https://doi.org/10.1126/science.abj4213

Orlov, A. A., Akhmetshin, T. N., Horvath, D., Marcou, G., & Varnek, A. (2025). From high dimensions to human insight: Exploring dimensionality reduction for chemical space visualization. *Molecular Informatics, 44*(1), e202400265. https://doi.org/10.1002/minf.202400265 *(online 2024-12-05)*

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html (no DOI; see also arXiv:1201.0490)

Peng, H., Long, F., & Ding, C. (2005). Feature selection based on mutual information: Criteria of max-dependency, max-relevance, and min-redundancy. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 27*(8), 1226–1238. https://doi.org/10.1109/TPAMI.2005.159

Piou, T., Romanov-Michailidis, F., Romanova-Michaelides, M., Jackson, K. E., Semakul, N., Taggart, T. D., Newell, B. S., Rithner, C. D., Paton, R. S., & Rovis, T. (2017). Correlating reactivity and selectivity to cyclopentadienyl ligand properties in Rh(III)-catalyzed C–H activation reactions. *Journal of the American Chemical Society, 139*(3), 1296–1310. https://doi.org/10.1021/jacs.6b11670 *(identified indirectly via the wSterimol SI; author list not fully verified)*

Rácz, A., Bajusz, D., & Héberger, K. (2019). Intercorrelation limits in molecular descriptor preselection for QSAR/QSPR. *Molecular Informatics, 38*(8–9), e1800154. https://doi.org/10.1002/minf.201800154

Reid, J. P., Betinol, I. O., & Kuang, Y. (2023). Mechanism to model: A physical organic chemistry approach to reaction prediction. *Chemical Communications, 59*(72), 10711–10721. https://doi.org/10.1039/d3cc03229a

Reid, J. P., & Sigman, M. S. (2019). Holistic prediction of enantioselectivity in asymmetric catalysis. *Nature, 571*(7765), 343–348. https://doi.org/10.1038/s41586-019-1384-z

Rücker, C., Rücker, G., & Meringer, M. (2007). y-Randomization and its variants in QSPR/QSAR. *Journal of Chemical Information and Modeling, 47*(6), 2345–2357. https://doi.org/10.1021/ci700157b

Ruggiu, F., Marcou, G., Varnek, A., & Horvath, D. (2010). ISIDA property-labelled fragment descriptors. *Molecular Informatics, 29*(12), 855–868. https://doi.org/10.1002/minf.201000099

Sander, T., Freyss, J., von Korff, M., & Rufener, C. (2015). DataWarrior: An open-source program for chemistry aware data visualization and analysis. *Journal of Chemical Information and Modeling, 55*(2), 460–473. https://doi.org/10.1021/ci500588j

Santiago, C. B., Guo, J.-Y., & Sigman, M. S. (2018). Predictive and mechanistic multivariate linear regression models for reaction development. *Chemical Science, 9*(9), 2398–2412. https://doi.org/10.1039/C7SC04679K

Schaefer, A. J., Ingman, V. M., & Wheeler, S. E. (2021). SEQCROW: A ChimeraX bundle to facilitate quantum chemical applications to complex molecular systems. *Journal of Computational Chemistry, 42*(24), 1750–1754. https://doi.org/10.1002/jcc.26700

Schoepfer, A. A., Laplaza, R., Wodrich, M. D., Waser, J., & Corminboeuf, C. (2024). Reaction-agnostic featurization of bidentate ligands for Bayesian ridge regression of enantioselectivity. *ACS Catalysis, 14*(12), 9302–9312. https://doi.org/10.1021/acscatal.4c02452

Sigman, M. S., Harper, K. C., Bess, E. N., & Milo, A. (2016). The development of multidimensional analysis tools for asymmetric catalysis and beyond. *Accounts of Chemical Research, 49*(6), 1292–1301. https://doi.org/10.1021/acs.accounts.6b00194

Sigman, M. S., & Werth, J. (2021). Linear regression model development for analysis of asymmetric copper-bisoxazoline catalysis. *ACS Catalysis, 11*(7), 3916–3922. https://doi.org/10.1021/acscatal.1c00531

Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society: Series B (Methodological), 58*(1), 267–288. https://doi.org/10.1111/j.2517-6161.1996.tb02080.x

Tropsha, A. (2010). Best practices for QSAR model development, validation, and exploitation. *Molecular Informatics, 29*(6–7), 476–488. https://doi.org/10.1002/minf.201000061

Tropsha, A., Gramatica, P., & Gombar, V. K. (2003). The importance of being earnest: Validation is the absolute essential for successful application and interpretation of QSPR models. *QSAR & Combinatorial Science, 22*(1), 69–77. https://doi.org/10.1002/qsar.200390007

van den Berg, R. A., Hoefsloot, H. C. J., Westerhuis, J. A., Smilde, A. K., & van der Werf, M. J. (2006). Centering, scaling, and transformations: Improving the biological information content of metabolomics data. *BMC Genomics, 7*, 142. https://doi.org/10.1186/1471-2164-7-142

van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning Research, 9*, 2579–2605. https://jmlr.org/papers/v9/vandermaaten08a.html (no DOI)

Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics, 7*, 91. https://doi.org/10.1186/1471-2105-7-91

Varnek, A., Fourches, D., Horvath, D., Klimchuk, O., Gaudin, C., Vayer, P., Solov'ev, V., Hoonakker, F., Tetko, I., & Marcou, G. (2008). ISIDA — Platform for virtual screening based on fragment and pharmacophoric descriptors. *Current Computer-Aided Drug Design, 4*(3), 191–198. https://doi.org/10.2174/157340908785747465

Wold, S., Sjöström, M., & Eriksson, L. (2001). PLS-regression: A basic tool of chemometrics. *Chemometrics and Intelligent Laboratory Systems, 58*(2), 109–130. https://doi.org/10.1016/S0169-7439(01)00155-1

Yamaguchi, S. (2022). Molecular field analysis for data-driven molecular design in asymmetric catalysis. *Organic & Biomolecular Chemistry, 20*(31), 6057–6071. https://doi.org/10.1039/d2ob00228k

Yang, K., Swanson, K., Jin, W., Coley, C., Eiden, P., Gao, H., Guzman-Perez, A., Hopper, T., Kelley, B., Mathea, M., Palmer, A., Settels, V., Jaakkola, T., Jensen, K., & Barzilay, R. (2019). Analyzing learned molecular representations for property prediction. *Journal of Chemical Information and Modeling, 59*(8), 3370–3388. https://doi.org/10.1021/acs.jcim.9b00237

Yap, C. W. (2011). PaDEL-descriptor: An open source software to calculate molecular descriptors and fingerprints. *Journal of Computational Chemistry, 32*(7), 1466–1474. https://doi.org/10.1002/jcc.21707

Zahrt, A. F., Athavale, S. V., & Denmark, S. E. (2020). Quantitative structure–selectivity relationships in enantioselective catalysis: Past, present, and future. *Chemical Reviews, 120*(3), 1620–1689. https://doi.org/10.1021/acs.chemrev.9b00425

Zahrt, A. F., Henle, J. J., Rose, B. T., Wang, Y., Darrow, W. T., & Denmark, S. E. (2019). Prediction of higher-selectivity catalysts by computer-driven workflow and machine learning. *Science, 363*(6424), Article eaau5631. https://doi.org/10.1126/science.aau5631

Zahrt, A. F., Rose, B. T., Darrow, W. T., Henle, J. J., & Denmark, S. E. (2021). Computational methods for training set selection and error assessment applied to catalyst design: Guidelines for deciding which reactions to run first and which to run next. *Reaction Chemistry & Engineering, 6*(4), 694–708. https://doi.org/10.1039/D1RE00013F

Zou, H., & Hastie, T. (2005). Regularization and variable selection via the elastic net. *Journal of the Royal Statistical Society: Series B (Statistical Methodology), 67*(2), 301–320. https://doi.org/10.1111/j.1467-9868.2005.00503.x

Żurański, A. M., Wang, J. Y., Shields, B. J., & Doyle, A. G. (2022). Auto-QChem: An automated workflow for the generation and storage of DFT calculations for organic molecules. *Reaction Chemistry & Engineering, 7*(6), 1276–1284. https://doi.org/10.1039/D2RE00030J

---

### Summary of what was delivered and what remains open

Delivered: an annotated inventory of 19 descriptor-generation and 10 preprocessing/modelling tools with verified languages, licenses, URLs and citations; a methods section covering conformer-ensemble handling, null/reproducibility screening, variance and correlation filtering, scaling under regularization, PCA/PLS/kernel PCA/t-SNE/UMAP, mRMR, and the leakage problem; ten ordered practical recommendations and six named pitfalls for n≈30/p≈190; and ~60 full APA references, all with real DOIs or explicit no-DOI notes.

Highest-value follow-ups: (1) get the PHOSS PDF through Caltech's ACS subscription to confirm its dimensionality-reduction and clustering method — this is the direct n≈32 precedent; (2) read the KRAKEN v2 web app in a browser session to enumerate the exact descriptor names and Boltz/min/max suffixes; (3) verify the NaviCat ReaFS preprint independently; (4) find or argue the t-SNE/UMAP-as-model-input caution, which no retrieved paper states directly. Note also that the scite MCP account is at its monthly cap until 2026-09-01, which limited full-text reading for roughly half the reference list — flagged inline as [MD].

agentId: a683e8239a20f3afa (use SendMessage with to: 'a683e8239a20f3afa', summary: '<5-10 word recap>' to continue this agent)
<usage>subagent_tokens: 196604
tool_uses: 13
duration_ms: 1159015</usage>