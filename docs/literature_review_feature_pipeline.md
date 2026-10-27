# Preprocessing, Feature Selection and Validation for Small Chemical Datasets

**A literature and tooling review for the n ≈ 30 ligand / p ≈ 190 descriptor regime**

Compiled August 2026 for the NN_workflow project. Motivating case: modelling ~30 organophosphorus ligands using descriptors drawn from the *kraken* database.

---

## Contents

- [0. The problem in one page](#0-the-problem-in-one-page)
- **Part I — Academic survey**
  - [1. Descriptor sources and the conformer question](#1-descriptor-sources-and-the-conformer-question)
  - [2. Feature preprocessing and dimensionality reduction](#2-feature-preprocessing-and-dimensionality-reduction)
  - [3. Feature selection](#3-feature-selection)
  - [4. Statistical validation](#4-statistical-validation)
- **Part II — Tools**
  - [5. Tool tables](#5-tool-tables)
- **Part III — Practice**
  - [6. Recommended pipeline for n ≈ 30](#6-recommended-pipeline-for-n--30)
  - [7. Notes for this codebase](#7-notes-for-this-codebase)
- [8. Verification status and open gaps](#8-verification-status-and-open-gaps)
- [9. References](#9-references)

---

## 0. The problem in one page

With 30 ligands and ~190 kraken descriptors you have **p/n ≈ 6.3**. Three consequences follow immediately and structure everything below.

1. **OLS on the full block is rank-deficient.** It interpolates the data exactly and means nothing. Variance inflation factors are not even computable until p < n; VIF is a *post-pruning* diagnostic here, not a pruning method.
2. **Some subset of three descriptors will correlate strongly with *any* response vector**, including a randomly permuted one. This is the chance-correlation problem identified by Topliss & Costello (1972) and Topliss & Edwards (1979). It means y-randomisation is not an optional extra — it is the minimum evidence that your model exists at all.
3. **The screened pool size, not the reported model size, is what determines your false-positive risk.** Topliss & Edwards put it directly: "a critical distinction must be made between the number of variables screened … and the number which actually appear in the regression equation." Reporting a 4-term model selected from 190 candidates is a *190-variable experiment*, and must be assessed as one.

The field-standard heuristic, stated verbatim by Santiago, Guo & Sigman (2018), is that "the number of descriptors should be limited (empirically less than 1/3 of the number of entries)" — at n = 30 that caps a *fitted* model at ~10 terms, and that is a ceiling, not a target. Most careful practice at this n stays at 3–4 terms.

---

# Part I — Academic survey

## 1. Descriptor sources and the conformer question

### 1.1 kraken and its relatives

**kraken** (Gensch et al., 2022a) computed conformer-ensemble physicochemical descriptors for 1,558 monodentate organophosphorus(III) ligands by DFT/xTB, then trained ML models to extrapolate to >300,000 more. Independent statements in the citing literature pin the descriptor count at **190 per ligand** (Kalikadien et al., 2024) or "nearly 200 conformationally representative descriptors" (Newman-Stonebraker et al., 2021). Each compound exists in free-ligand (`_noNi`) and Ni-bound (`_Ni`) variants at semiempirical, DFT and ML levels.

Code provenance is split and worth getting right for a tool you intend to ship:

| Location | Status | Licence |
|---|---|---|
| `github.com/the-matter-lab/kraken` (was `aspuru-guzik-group/kraken`) | Original JACS-2022 workflow, last pushed Jan 2022 | MIT |
| `github.com/SigmanGroup/kraken` | 2024/25 refactor, actively maintained | **No LICENSE file → all rights reserved** |
| `descriptor-libraries.molssi.org/kraken/` | "KRAKEN v2" web interface (replaces `kraken.cs.toronto.edu`) | Dataset licence unconfirmed |

Related descriptor generators are catalogued in §5.1. The two most important companions are **morfeus** (Sterimol, buried volume, cone/solid/bite angles, SASA, dispersion, pyramidalisation, xTB electronics; MIT; shares authorship with kraken) and **AQME** (Alegre-Requena et al., 2023), whose QDESCP module "produces Boltzmann-weighted descriptors and properties" from CREST/xTB ensembles at a fraction of DFT cost. **Auto-QChem** (Żurański et al., 2022; GPL-3.0) is the Gaussian-centric counterpart, giving NBO/APT/ESP charges and NMR shielding tensors organised into a SMARTS-mapped "common core" scheme that makes descriptors comparable across a congeneric series.

Durand & Fey (2019) is the standing review of computational ligand descriptors for catalyst design and is the right general citation for descriptor definitions and their history.

### 1.2 Conformer ensembles: the choice that dominates everything downstream

For kraken-style data this is not one preprocessing decision among many. Brethomé, Fletcher & Paton (2019) pose it exactly: "is it more appropriate to use the most stable conformation, a catalytically relevant conformation, or an ensemble (Boltzmann) average?" Their answer is that Boltzmann weighting "is indeed preferable for linear substituents which may have a flat potential energy surface, for which the different conformers lie very close in energy but may have completely different 3-D shape," because "with many accessible conformations, the use of just a single conformer may give rise to potentially misleading steric parameters" — and this "can, of course, be extrapolated to any parameter that is structure-dependent, such as the Tolman's cone angle."

Their empirical result: for a diethylzinc/phosphoramide dataset, Boltzmann-weighted descriptors gave training R² = 0.96 (RMSE 0.08) and LOOCV R² = 0.87, versus static Sterimol at R² = 0.80 (RMSE 0.18) and **LOOCV R² = 0.46** — i.e. the single-conformer model's cross-validated performance collapsed. For a rigid system (bisphenol desymmetrisation) the two were indistinguishable (0.96 vs 0.97), which is the safety argument for ensemble averaging by default. Honestly reported, one case (asymmetric Henry) was marginally worse with weighting. Sensitivity: RMSD clustering cutoff barely mattered (0.1–1.0 Å gave the same values; 0.3–0.5 Å recommended), but "the level of theory has the most critical influence on the final wSterimol values" because it sets the Boltzmann weights.

Two warnings from that paper deserve to be quoted in any small-n workflow:

> "The approach taken toward conformational sampling (or even the absence of such considerations) may introduce variations in steric parameters greater than the inherent noise of a statistical model."

> "these effects may be more significant than statistical model error such that selectivity prediction should be performed more cautiously."

They also propose treating the conformer spread — "the range of values from conformers within 3 kcal/mol of the most stable structure" — as an explicit uncertainty estimate. This is arguably the most under-reported number in the field.

### 1.3 Do not deduplicate Boltz/min/max triplets on correlation grounds

kraken supplies Boltzmann-averaged, minimum and maximum variants of most descriptors. These look redundant to a correlation filter. Newman-Stonebraker et al. (2021) show they are not. %V<sub>bur</sub>(min) — "a previously unexplored variant of the descriptor" that "quantifies the smallest %V<sub>bur</sub> among all of the ligand's energetically accessible conformers" — succeeds precisely where the Boltzmann average fails:

> "The use of %V<sub>bur</sub>(min), but not %V<sub>bur</sub>(Boltz), allowed for various highly flexible scaffolds such as P(i-Bu)₃, PBn₃, and small (dialkyl)-ortho-biaryl (Buchwald-type) phosphines … to be successfully classified."

For P(i-Bu)₃ the lowest-energy and Boltzmann-weighted values (38.7%, 39.5%) are both far above the L₂Ni-forming range, while an X-ray structure gave 29.0–32.2%, "nearly matching that of %V<sub>bur</sub>(min) (31.1%)." The flexibility that makes the min variant differ from the average is exactly what makes it informative.

**Practical corollary:** consider carrying `(max − min)` as an explicit per-ligand conformational-flexibility feature.

### 1.4 kraken-specific data hygiene

The Sigman-group kraken README documents three things that bear directly on preprocessing:

- Nulls are **xTB failures propagated as `None`**, not missing-at-random data: "The original code is designed to ignore descriptors that are assigned `None` as a result of xTB failure." Imputation is therefore not innocuous — a null carries information about which conformers failed. Dropping the column is safer.
- "The conformer search produces slightly different conformers each run, so results vary slightly (around 1%) between runs."
- "For a small number of properties (typically **octant volumes**), the difference between the old and new values for a given monophosphine exceeds 75% of the original value." And: "Several descriptors vary substantially with xTB 6.7.0 or greater (**EA/IP descriptors, nucleophilicity**) because IPEA-xTB is not used for vertical IP/EA calculations."

So octant-volume and xTB EA/IP/nucleophilicity columns are simultaneously the most null-prone and the least reproducible. Screen them before any variance filter.

### 1.5 Which 30 ligands? Set selection outranks everything else

For a fixed budget of 30 experiments, *which* 30 ligands you run constrains the achievable model more than any algorithmic choice downstream.

Gensch et al. (2022b) is the direct precedent: "Using dimensionality reduction and clustering techniques, we suggested a Phosphine Optimization Screening Set (**PHOSS**) of **32 commercially available ligands** that samples this chemical space completely and evenly." (Which reduction and which clustering algorithm are used is in the paywalled body — see §8.) The closely related and verifiable method is Newman-Stonebraker et al. (2021), who assembled 90 monodentate phosphines "with **k-means clustering** applied to enable a selection of structures that broadly covered phosphine chemical space."

The Denmark group's parallel line — Zahrt et al. (2019) "universal training set", Henle et al. (2020) on "descriptor validation, subset selection, and training set analysis", and Zahrt et al. (2021) on "guidelines for deciding which reactions to run first and which to run next" — is the general treatment. The core principle is: **select in descriptor space, before running anything, not by outcome.**

Villares, Saunders & Fey compared PCA/UMAP/t-SNE for exactly this on a 275-entry bidentate P,P-ligand database and concluded "the advantages of t-SNE were not realised with a database of 275 entries, and there is a degree of complementarity between PCA and UMAP" — PCA for interpretability, UMAP for ensuring a diverse subset.

---

## 2. Feature preprocessing and dimensionality reduction

### 2.1 Variance and near-zero-variance filtering

Unsupervised, target-blind, therefore leakage-free — the right first step. The trap is **scale dependence**: scikit-learn's `VarianceThreshold` compares raw variances across descriptors in incommensurate units (Sterimol L in Å, NBO charge in e, polarisability in au), so any nonzero threshold silently ranks descriptors by unit magnitude rather than informativeness. Use it only at `threshold=0` to kill exactly-constant columns.

Two scale-free alternatives:

- **caret `nearZeroVar(x, freqCut = 95/5, uniqueCut = 10)`** flags a predictor only when the frequency ratio (most-common count / second-most-common count) exceeds `freqCut` **and** the percent of unique values falls below `uniqueCut`. The two-criterion design is more defensible than a bare cutoff.
- **feature-engine `DropConstantFeatures`**, whose `tol` is a *fraction of the dominant value*.

At n = 30 a variance estimate is itself noisy: a descriptor can survive the filter on the strength of a single outlier ligand.

### 2.2 Correlation pruning, VIF and hierarchical clustering

Rácz, Bajusz & Héberger (2019) is the best methodological citation because it studies *what threshold to use* rather than asserting one:

> "In typical QSAR workflows, the starting pool of molecular descriptors is rationalized based on filtering out descriptors which are (i) constant throughout the whole dataset, or (ii) very strongly correlated to another descriptor. While the former is fairly straightforward, the latter involves a level of subjectivity when deciding what exactly is considered to be a strong correlation. **Despite that, most QSAR modeling studies do not report on this step.**"

That last sentence is the argument for reporting your own threshold explicitly and showing a sensitivity check.

For *which* member of a correlated pair to drop, three defensible rules exist — state one rather than leaving it implicit:

1. **caret `findCorrelation(cutoff)`** — drop the column with the larger mean absolute correlation to everything else.
2. **feature-engine `SmartCorrelatedSelection`** — find correlated *groups* and keep the best member per group by a declared criterion (model performance, variance, cardinality, missing-data count).
3. **Mechanistic choice** — keep the descriptor with a defensible physical interpretation. Reid, Betinol & Kuang (2023) argue that "the application of mechanistic generalizations is at the core of chemical reaction development," which makes domain knowledge a legitimate tie-break when n is too small to arbitrate statistically.

**Hierarchical clustering of descriptors with one representative per cluster** generalises pairwise pruning to groups, which is what kraken's Boltz/min/max triplets and `_Ni`/`_noNi` duplication actually form. Li et al. (2021) implement clustering-based preliminary screening with automatic representative selection.

Also run **`caret::findLinearCombos()`** (QR decomposition) to catch exact linear dependencies that pairwise correlation misses — Boltz/min/max triplets are likely to trip it.

> **On VIF:** no citable QSAR-specific methodology paper for VIF-based descriptor selection could be verified. Treat VIF as standard regression diagnostics, applied *after* pruning to p < n, and cite Rácz et al. (2019) for the correlation-filter argument instead.

### 2.3 Scaling, and why it matters more than it looks

Autoscaling is not cosmetic once a penalty term is involved. Ridge (Hoerl & Kennard, 1970), lasso (Tibshirani, 1996) and elastic net (Zou & Hastie, 2005) all penalise coefficient magnitude, so a descriptor measured in small units acquires a large coefficient and is preferentially shrunk — **the penalty becomes a function of your unit choices.**

Hoerl & Kennard's subtitle, "biased estimation for *nonorthogonal* problems", is itself the argument for shrinkage over deletion when descriptor blocks are collinear: it keeps the information in correlated groups rather than discarding it arbitrarily. Elastic net's grouping effect makes it the natural default for p ≫ n with correlated groups, which is precisely the kraken regime. Schoepfer et al. (2024) provide the closest published precedent — reaction-agnostic featurisation of bidentate phosphines with **Bayesian ridge regression**.

For the empirical claim that pretreatment choice changes conclusions, van den Berg et al. (2006) compared centering, autoscaling, Pareto, range, vast, log and power transforms and found the methods "greatly affect the outcome of the data analysis and thus the rank of the … most important metabolites," concluding that "selecting a proper data pretreatment method is an essential step."

**The operational rule:** scaling parameters must be estimated on training folds only. Santiago, Guo & Sigman (2018) state the same thing for this exact field: "the standard for parameter processing (means, standard deviations, and principal component directions) should all be established by the training set, with the validation set being processed accordingly." At n = 30 each held-out ligand is 3.3% of the data and its influence on the global mean is material.

### 2.4 PCA, PLS, kernel PCA — and why t-SNE/UMAP are figures, not features

**PCA** is unsupervised and leakage-free with respect to y, and decorrelates by construction. Its cost is interpretability: a loading over 190 physical-organic parameters is not a mechanistic statement, which forfeits the main reason for using physical-organic descriptors in the first place.

**PLS is usually the better answer.** Yamaguchi (2022) states the case for this exact regime: "the ordinary least squares method cannot be used to generate regression models, and thus [molecular field analysis] typically employs PLS … PLS regression analysis allows for the use of a large number of descriptors as PLS employs a set of linear combinations of variables, reducing the dimension of descriptors." Because PLS orients its latent variables toward y, it needs fewer components than PCA for the same predictive power — **and for that same reason the component count is a supervised hyperparameter that must be chosen inside cross-validation.** Wold, Sjöström & Eriksson (2001) is the standard PLS reference. Clark & Cramer measured chance-correlation frequency for PLS and found it markedly lower than for stepwise MLR.

**Kernel PCA** adds a kernel and a bandwidth to tune on 30 points; rarely justifiable.

**t-SNE and UMAP: use them to look at your data, not to feed your model.** Orlov et al. (2025) compare "PCA, t-SNE, UMAP and Generative Topographic Mapping … in terms of neighborhood preservation and visualization capability" on ChEMBL sets — but frame everything as visualisation. The first-principles argument against using embedding coordinates as model inputs is: neither method preserves global metric structure, both are stochastic and sensitive to hyperparameters (perplexity, `n_neighbors`, `min_dist`), and **neither provides a stable out-of-sample transform of the kind a CV fold requires**. Embedding coordinates are therefore not reproducible features. (No retrieved paper states this caution directly — see §8.)

### 2.5 The leakage boundary

The clean operational split, which Krstajic et al. (2014) explicitly license:

| Safe outside the CV loop (X only) | Must be inside every fold (touches y) |
|---|---|
| Null / reproducibility screening | Univariate filtering by correlation with y |
| Constant and near-constant removal | mRMR, ReliefF |
| Exact linear-combination removal | Stepwise / forward / backward selection |
| Correlation clustering, PCA, scaling* | RFE, lasso path selection, GA search |
| | PLS component count, any hyperparameter |

\* Scaling and PCA are y-blind and so do not leak the *response*, but fitting them on all 30 ligands does leak test-set means and variances. Doing them inside the loop is cheap and strictly safer.

---

## 3. Feature selection

### 3.1 Method families

**Filters** score descriptors independently of the downstream model.

- Univariate correlation / F-test / mutual information — cheapest, and the only family safe to apply unsupervised. (No primary methodological reference for univariate F-test screening in QSAR could be verified; cite the scikit-learn implementation.)
- **mRMR** (Peng, Long & Ding, 2005) proved that max-dependency decomposes into max-relevance + min-redundancy, giving a tractable first-order mutual-information criterion. This is the principled answer to kraken's massive descriptor collinearity. Two caveats at n = 30: mutual-information estimation on 30 continuous observations is very noisy and usually requires discretisation (an arbitrary binning choice); and mRMR is supervised, so §2.5 applies in full. The *ensemble* variants (`mRMRe`, `pymrmre`) that return multiple non-overlapping solutions are arguably more honest, since they expose selection instability rather than hiding it behind one ranked list.
- **ReliefF / RReliefF** (regression variant) detects **interaction effects that univariate filters miss** — relevant when steric and electronic terms only matter jointly.

**Wrappers** search subsets using the model's own CV score. This is where selection bias is born.

- Forward / backward / bidirectional **stepwise** is the field standard in physical-organic chemistry (§3.2). Hastie, Tibshirani & Tibshirani found forward stepwise tracks best-subset closely across SNR regimes, with lasso/relaxed lasso winning at **low SNR** — which is the n ≈ 30 regime.
- **RFE** originates with Guyon et al.'s SVM-RFE.
- **Exhaustive / best-subset** search is O(2^p): defensible only after pruning to p ≈ 20–25.
- **Stochastic search** — genetic algorithms (Rogers & Hopfinger's GFA; Leardi's GA-PLS), simulated annealing, ant-colony optimisation. All of these **increase the effective number of models fitted and therefore increase chance correlation**; Leardi pairs GA-PLS with randomisation tests for exactly this reason.

**Embedded / regularisation.** Lasso (Tibshirani, 1996), ridge (Hoerl & Kennard, 1970), elastic net (Zou & Hastie, 2005 — the grouping effect is the reason to prefer it over lasso for correlated descriptors), adaptive lasso (oracle property), LARS, group lasso (natural for "all conformer variants of %V<sub>bur</sub>" as one block), sparse PLS, Bayesian sparse regression (spike-and-slab, horseshoe — attractive at n ≈ 30 because they return **posterior inclusion probabilities** rather than a single subset, which honestly represents the fact that many subsets fit equally well), and exact L0 / best subset via mixed-integer optimisation (Bertsimas et al.; Hazimeh & Mazumder's `L0Learn`; Zhu et al.'s `abess`).

**Tree-based importance — and the impurity trap.** Do **not** use `feature_importances_` for descriptor selection. Strobl et al.: importance is "not reliable in situations where potential predictor variables vary in their scale of measurement or their number of categories." Nicodemus & Malley: "RF Gini VIMs are biased under correlation, dependent on predictor correlation strength/number and **over-trained to random fluctuations in data when tree terminal node size was small**" — i.e. worst exactly at n = 30. Permutation importance is not a clean fix either: Hooker, Mentch & Zhou show that marginal permutation of a correlated feature generates off-manifold inputs, so you evaluate the model where it was never trained. **Boruta** (Kursa & Rudnicki, 2010) races real features against permuted "shadow" features — conceptually a per-feature y-randomisation — and is part of the Sigman group's own released code.

**Model-selection criteria.** AIC, BIC, Mallows' Cp, adjusted R², cross-validated Q². The one that matters here is **AICc**:

> AICc = AIC + 2K(K+1)/(n − K − 1)

At n = 30 with K = 5 parameters the correction is 2·5·6/24 = **2.5 nats**, comparable to adding a whole extra parameter under plain AIC. Uncorrected AIC systematically over-selects at these n — and, as §5.2 notes, almost every tool defaults to uncorrected AIC.

Shao proved LOO/leave-*d*-out CV is **inconsistent for model selection** unless d/n → 1, which is the theoretical basis for preferring repeated k-fold with substantial held-out fractions over LOO. Ambroise & McLachlan independently recommend 10-fold over LOO ("more biased but less variable").

**Post-selection significance tests are simply wrong.** Livingstone & Salt: "these tests are not appropriate under these circumstances since the MLR models suffer from 'selection bias'. Experiments with regression using random numbers have generated critical values (F<sub>max</sub>) with which to assess significance." Kramer et al. tabulate critical stepwise F-values as a function of (n, model size, descriptor pool size) at the 90/95/99% levels, with a closed-form approximation reproducing simulations at R² > 0.995. **This is the single most actionable statistical reference for this exact setting and it is badly under-cited in the catalysis literature.**

### 3.2 Chemistry-specific practice

**The Sigman-group MLR workflow** is the de facto standard, and Santiago, Guo & Sigman (2018) is its methods paper. Its operative rules, verbatim:

- Selection: "Least-squares linear regression by forward feature selection … evaluates the change in statistics caused by addition/removal of each parameter, and incorporates the most consequential term at each step, until no significant improvement can be found."
- Complexity cap: "the number of descriptors should be limited (empirically less than 1/3 of the number of entries)."
- Validation: "Leave-one-out cross-validation … is the only type which would provide a constant result."
- Multicollinearity "should preferably be avoided … the coefficient values can be erroneous, which damages the reliability of the model."
- The interpretability constraint: "for mechanistically informative modelling, high statistical measures sometimes have to give way to simplicity and interpretability, in which case reasonably reliable models composed of a small number of parameters with clear physical meaning can be more preferable over complicated models."

Reid & Sigman (2019) is the largest-scale example (n = 367, a 6-term model, LOO + k-fold + 50:50 split + a novel **leave-one-reaction-out** protocol + prospective tests) and states its philosophy: "Potential models were refined through number of parameters, because this allows for a mechanistically informative interrogation."

**Note the tension.** Forward stepwise over ~190 candidates evaluated by LOO on 30 points is exactly the configuration Ambroise & McLachlan (2002) and Varma & Simon (2006) designed their papers around (§4.2). The qualitative criteria Sigman adds — few parameters, mechanistically sensible cross-terms — are a real mitigation, but they are not a substitute for nesting the search inside the outer resampling.

**Denmark: chiral phosphoric acids.** Zahrt et al. (2019) built conformer-ensemble **ASO** (average steric occupancy) grid descriptors plus ACSFs over >800 virtual CPAs, with a scaffold-agnostic universal training set chosen in descriptor space rather than by outcome (~32 training / ~11 test catalysts). Zahrt, Henle & Denmark (2020) name a failure mode worth quoting: "An often-overlooked problem in modeling studies using combinatorial datasets is the tendency to fit on patterns in the datasets (i.e., the presence or absence of a reactant or catalyst) rather than to identify meaningful trends between descriptors and the response variable."

**Doyle: HTE and adversarial controls.** Ahneman et al. (2018) is the canonical large-n RF-beats-MLR datapoint (4,608 reactions, ~120 DFT descriptors). It also generated the field's most important methodological control: Chuang & Keiser (2018b) showed "the experimental design is insufficient to distinguish models trained on chemical features from those trained solely on random-valued features in retrospective and prospective test scenarios, thus failing classical controls in machine learning"; Estrada et al. rebutted that "the chemical-feature model significantly outperforms these models in out-of-sample predictions." Read as a pair, they define the accepted protocol. Chuang & Keiser (2018a) generalise it: every descriptor-based chemistry model should be benchmarked against random / scrambled / degenerate control representations.

**Classification thresholds instead of regression.** Newman-Stonebraker et al. (2021) replaced multi-term regression with a **single descriptor, %V<sub>bur</sub>(min), used as a classification threshold** separating mono- from bis-ligated Pd and hence active from inactive ligands, validated across independent cross-coupling datasets. LeSueur, Tao & Doyle (2024) extended this to a two-descriptor "multi-threshold" classifier for Ni-catalysed Suzuki–Miyaura, finding %V<sub>bur</sub>(min) plus Boltzmann-averaged minimum electrostatic potential most effective, and showing that the resulting 2D threshold space separated active from inactive ligands better than PCA or UMAP representations of the kraken library. **The methodological lesson for n ≈ 30: a validated univariate classifier has one degree of freedom, is more falsifiable, and is far less prone to selection bias than a stepwise multi-term regression. If your response is bimodal (works / doesn't), this is the honest option.**

### 3.3 Does nonlinearity help at n ≈ 30?

The honest answer from the verified literature is: **rarely, and you usually cannot tell.**

- Singh et al. (2020) found RF superior to CNN, decision tree, XGBoost *and* stepwise linear regression for asymmetric hydrogenation — but at **n = 368**, an order of magnitude above this regime.
- Svetnik et al. (2003) is why people reach for RF: OOB error, built-in importance, reasonable behaviour when p > n — an argument *against* aggressive pre-selection for RF specifically.
- **Dalmau, Sigman & Alegre-Requena (2025)** is the most directly on-point verified paper: automated ML workflows benchmarked on **eight chemical datasets of n = 18–44**, with Bayesian hyperparameter tuning explicitly penalised for overfitting, comparing linear against nonlinear models. If you read one paper before choosing a model class, read this one.
- Tetko, van Deursen & Godin (2024) is the warning label on tuning: searching a large hyperparameter space overfits the *selection* criterion, HPO "did not always result in better models", and skipping it cut compute ~10,000×.
- Gallarati et al. showed **representation choice dominates model choice** for small enantioselectivity datasets — fix the descriptors, don't tune the kernel.
- Dou et al. (2023) is the small-data taxonomy: "The small data challenge is often compounded by issues, such as data diversity, imputation, noise, imbalance, and high-dimensionality."

> Do **not** assert "linear beats nonlinear at n = 30" as an established literature result. Assert it as the null hypothesis you must disprove with a control. No dedicated head-to-head benchmark of MLR vs RF/GBM/SVR/GP on a few dozen *catalysts* was found other than Dalmau et al. (2025).

---

## 4. Statistical validation

### 4.1 y-Randomisation done properly

**The two variants, and only one of them is valid here.** Roy et al. (2009) name them:

> "In case of **process randomization**, the values of the dependent variable are randomly scrambled and **variable selection is done freshly from the whole descriptor matrix**. In case of **model randomization**, the Y column entries are scrambled and new QSAR models are developed using same set of variables as present in the unrandomized model."

**Only process randomisation tests a feature-selected model.** Model randomisation freezes the selection that caused the overfitting, so it cannot detect selection-induced optimism. At p/n ≈ 6 it will return a reassuringly low random-R² and is essentially uninformative.

**Rücker, Rücker & Meringer (2007)** is the paper to build the protocol around. Its design is unambiguous: the comparison is "based on the original descriptor pool and the original model building procedure", in "multilinear regression (MLR) **with descriptor selection**", using "the same descriptor selection method". Its central finding is that **two** reference distributions exist:

> "For each combination of number of observations (compounds), number of descriptors in the final model, and number of descriptors in the pool to select from, computer experiments using the same descriptor selection method result in **two different mean highest random r² values. A lower one is produced by y-randomization or a variant likewise based on the original descriptors, while a higher one is obtained from variants that use random number pseudodescriptors. The difference is due to the intercorrelation of real descriptors in the pool.**"

**Note the direction, which is frequently mis-stated:** permuting y against the **real** descriptor matrix gives the **lower** baseline; **random pseudodescriptors** give the **higher** one. Real descriptors are intercorrelated, so the effective number of independent search directions is smaller than the nominal p, and the best chance fit found is correspondingly worse.

They propose a **double test** — "We propose to compare an original model's r² to both of these whenever possible" — with three outcomes: above both baselines → clean; above the real-descriptor baseline but below the pseudodescriptor one → ambiguous, discuss; below both → chance. They also note that the pseudodescriptor experiment is reproducible by a referee even without your descriptor matrix, and report that when they applied the test to published MLR QSAR equations, "**cases of failure were identified**."

**The Rp² metric, and its published correction.** Roy et al. (2009) define

> Rp² = R² × √(R² − R̄²r)

where R̄²r is the squared mean correlation coefficient of the randomised models, with a stipulated acceptance threshold Rp² > 0.5 ("**We have assumed** that the value of Rp² should be greater than 0.5" — i.e. a convention, not an error rate). **The 2010 correction matters and is widely missed:** the 2009 paper described Rp² as penalising R² for a "large difference" between the real and mean-randomised R², which is backwards relative to the formula. The correction changes three passages to read "**a small difference**". Eq. 5 itself is unchanged. The MDPI HTML abstract still carries the *uncorrected* wording, so anyone reading only the abstract gets it wrong. Cite the 2009 paper **and** the 2010 correction.

**How to report.** The weakest common practice is a single number ("y-scrambling gave R² = 0.12"). Report instead:

- The **null distribution itself** — histogram, or the Rücker-style plot of random r²/q² against the correlation of permuted y with true y. Give mean, SD, and **maximum**, since a subset search reports the *best* fit found and the relevant null quantity is the distribution of the maximum chance r².
- An **empirical p-value**, p = (C + 1)/(N + 1), where C is the number of permutations scoring ≥ the observed value. This fixes N: **N = 999 gives a minimum reportable p of 0.001**. scikit-learn's default `n_permutations=100` caps you at p = 0.01 and is too small for a publication claim.
- **Both baselines** (Rücker's double test).
- **Permute the CV statistic, not the fit statistic.** With n = 30 and p = 190 a subset search can drive R² near 1.0 on permuted y; the informative comparison is against the cross-validated Q² of the full nested pipeline.

**What y-randomisation does and does not prove:**

| Does prove | Does NOT prove |
|---|---|
| The observed statistic is unlikely under the sharp null of no descriptor–response association, **given your exact pipeline** | That the model is predictive — it can be non-chance and still have useless RMSEP |
| The selection procedure, at your n and p, does not by itself manufacture your effect size | That the selected descriptors are the *right* ones. Permutation tests are insensitive to which subset is chosen |
| A calibrated false-positive rate for "is there any signal at all?" | Anything about extrapolation or applicability domain |
| (Process randomisation only) that selection-induced optimism is accounted for | That the model transfers to a new chemical series — the null is exchangeability *within* your dataset |

### 4.2 Cross-validation and the selection-bias problem

**LOO-Q² is not predictivity.** Golbraikh & Tropsha (2002):

> "**No correlation between the values of q² for the training set and predictive ability for the test set was found for any of the datasets.** Thus, the high value of LOO q² appears to be the **necessary but not the sufficient condition** for the model to have a high predictive power."

Their widely quoted numeric acceptability criteria (involving q², R², regression slopes through the origin) are among the most frequently misquoted constants in the literature — read the paper before writing thresholds into a manuscript. And note **Alexander, Tropsha & Winkler (2015)**, a self-correction by one of the original authors: "shortcomings in these criteria are identified, and a clearer and simpler alternative method to characterize model predictivity is provided", encouraging "reporting the root-mean-square error or equivalent measures of dispersion, which are typically of more practical importance than R²." Their worked counterexample passes the standard criteria while having a true R² of **−1.28**.

**Selection bias, quantified.** Ambroise & McLachlan (2002) is the canonical demonstration. On colon-cancer data (n = 62, p = 2000) with forward selection, internal LOO CV error bottoms out at 6.5% for three genes while honest external 10-fold CV is ≈15%. On leukaemia (n = 72), internal LOO is **0%** for three genes vs ≈5% externally. Most damningly, **on label-permuted data with no signal whatsoever**, internal LOO CV error was near zero for a 128-gene subset, while properly bias-corrected estimates sat at 0.40–0.45, i.e. chance. Their rule:

> "an external cross-validation must be performed whereby at each stage of the validation process with the deletion of a subset of the observations for testing, **the rule must be trained on the retained subset of observations by performing the same feature-selection procedure**" … "the test set must play no role in the feature-selection process."

**The same applies to hyperparameters.** Varma & Simon (2006) ran ≥1,000 simulated **null** datasets (40 samples, 6,000 features, no signal by construction):

> "Even though the mean true error is 50% … the CV error estimate on the training set averages **37.8%** for the optimized Shrunken Centroid classifier and **41.7%** for the optimized SVM classifier. On more than one-fifth of the random training datasets, the bias is more than 20%."

Bias of −12.2% and −8.3% respectively. Critically, "the parameter selection bias … is **always negative**" — selection always makes reported error look better, never worse. Their prescription: "all steps of the algorithm, including classifier parameter tuning, be repeated in each CV loop. **A nested CV procedure provides an almost unbiased estimate of the true error.**"

Demircioğlu (2021) measured the effect size across ten real high-p/low-n datasets: "Applying the feature selection incorrectly prior to the cross-validation showed a bias of up to 0.15 in AUC-ROC, 0.29 in AUC-F1, and 0.17 in Accuracy." That is the magnitude of improvement people typically claim for a new method.

**The chemistry-native version.** Baumann & Baumann (2014) transplant this into QSAR *with variable selection* and give parameterisation guidance:

> "**Double cross-validation reliably and unbiasedly estimates prediction errors under model uncertainty for regression models. As compared to a single test set, double cross-validation provided a more realistic picture of model quality and should be preferred over a single test set.**"

Their operational detail: "the parameters for the **inner** loop … mainly influence bias and variance of the resulting models, the parameters for the **outer** loop mainly influence the **variability of the resulting prediction error estimate**"; "it is well known that leave-one-out cross-validation as an estimator of the prediction error shows high variance"; and "it is recommended to split the available data frequently."

Krstajic et al. (2014) name the four pitfalls verbatim: "Selection of variables prior to, and not within, cross-validation. Selection of model based on performance of a single cross-validation. Reporting a cross-validation error as an estimate of error. Reporting a single nested cross-validation error as an estimate of error." On one QSAR dataset their misclassification estimate "varied between approximately 0.13 and 0.23" purely from the fold split — hence repeated nested CV.

Tetko et al. (2008) is the QSAR paper whose title names the failure mode — "focusing on applicability domain and **overfitting by variable selection**" — and concludes that "incorrect validation of a model may result in the wrong estimation of its performance."

Cawley & Talbot (2010) add the subtler point that the *variance* of the model-selection criterion, not just its bias, drives overfitting at the second level of inference. At n = 30 each fold is tiny and the criterion is very noisy. *(This reference could not be verified with the tools available in this session — JMLR carries no DOIs. The substantive point is fully covered by Varma & Simon.)*

**The bluntest finding**, from Kuncheva et al. (2020) on exactly this data shape: "it may be better to refrain from feature selection from very wide datasets rather than return misleading output to the user." *(arXiv preprint, not peer reviewed.)*

### 4.3 External validation at n ≈ 30 — the field genuinely disagrees

**Against a holdout.** Hawkins, Basak & Mills (2003) answer the question head-on, and this is the most quotable line in the literature for an n ≈ 30 dataset:

> "We show by theoretical argument and empiric study of a large QSAR data set that **when the available sample size is small — in the dozens or scores rather than the hundreds, holding a portion of it back for testing is wasteful, and that it is much better to use cross-validation, but ensure that this is done properly.**"

At n = 30 a 20% holdout is 6 compounds; the standard error of an RMSEP from 6 points is enormous, and you have simultaneously degraded the model by discarding 20% of an already-tiny training set.

**For external validation.** Golbraikh & Tropsha (2002): "the external validation is the only way to establish a reliable QSAR model."

**The reconciliation that survives referees.** These positions answer different questions:

1. *Estimating* generalisation error at n = 30 → **nested/double CV**, not a single split.
2. *Establishing* that the model works → **prospective** prediction of genuinely new compounds. For a physical-organic paper this is the strongest possible move and is often cheap: freeze the model, predict 3–8 new substrates, then synthesise and measure them.

So: do not carve a random holdout out of 30 compounds and call it external validation. Do nested CV for the error estimate, and a small prospective test for the predictivity claim.

**Split strategies**, if you must split: Kennard–Stone (1969) maximin space-filling selection (guarantees the training set covers descriptor space, and is by construction optimistic since it puts the extremes in training); sphere exclusion; cluster-based; activity-stratified; design-based holdout; time/campaign split (Sheridan, 2013). Golbraikh et al. (2003) is the QSAR-specific treatment of rational splitting; Martin et al. (2012) empirically tested whether rational splitting helps.

### 4.4 Metrics

- **R²_pred / Q²_ext.** The definition is genuinely ambiguous and this is a real literature thread. Schüürmann et al. (2008) raised whether the denominator sum of squares should reference the test-set or training-set mean; Consonni, Ballabio & Todeschini (2009) evaluated three formulas — training-set mean (the OECD form), test-set mean, and mean deviations of observed values from the training-set mean over the training set. The community subsequently labelled these **Q²F1, Q²F2 and Q²F3**.
- **CCC** (Lin's concordance correlation coefficient), proposed for QSAR external validation by Chirico & Gramatica (2011) and compared against the Q²F family, r²m and Golbraikh–Tropsha in Chirico & Gramatica (2012). They found "Q²F1 and Q²F2 showed some problems in one of the possible biases (scale shift)" and r²m "could also accept not predictive models in two of the possible biases", and proposed recalibrated intercomparable thresholds. Their other conclusion is the practical one: "**the scatter plot of experimental vs predicted external data must always be evaluated** to support the statistical criteria values: in some cases high statistical parameter values could hide models with unacceptable predictions."
- **RMSEP / MAE in physical units** (kcal/mol ΔΔG‡, %ee, log units) — primary. Far more interpretable to a referee than any squared correlation, and not inflated by a wide y-range.
- **r²m** (Roy et al., 2009), with the caveat above.
- **Terminology hygiene:** Gramatica & Sangion (2016) exists precisely because R², r², q², Q², R²_pred and Q²_ext are used inconsistently across papers. Define yours.

**On thresholds generally:** q² > 0.5, R² > 0.6, r²m > 0.5, Rp² > 0.5 are conventions, not derived from any error-rate control. A referee-proof manuscript reports the numbers and the plots, treats thresholds as secondary, and gives an empirical permutation p-value — which *is* an error-rate-controlled quantity — as the primary "is this real?" statistic.

### 4.5 Applicability domain and uncertainty

- **Leverage / Williams plot.** Leverage hᵢ from the hat matrix, warning value h\* = 3(p+1)/n, plotted against standardised residuals. **At n = 30 with p = 3 descriptors, h\* = 3·4/30 = 0.40**, which is a very permissive bound — leverage-based AD is weak in small samples and should not be the only criterion.
- **Distance-to-model.** Tetko et al. (2008) benchmarked six distance-to-model metrics against ability to discriminate small from large prediction errors and found: "**The distances to model based on standard deviation of predicted toxicity calculated from the ensemble of models afforded the best results.**" That is, **ensemble disagreement beat leverage and beat similarity metrics.** For a small-n model, an ensemble from bootstrap resamples — or from the different subsets selected across CV folds — gives per-compound uncertainty essentially for free, and it is the best-performing AD metric in that benchmark.
- **Other AD definitions** — range, geometric, distance-based, probability-density: Sahigara et al. (2012) compare them systematically; Roy, Kar & Ambure (2015) propose a standardisation-based approach usable without the full training matrix.
- **Conformal prediction.** Norinder et al. (2014) introduced it to cheminformatics as "a transparent and flexible alternative to applicability domain determination": instead of a binary in/out verdict it returns a prediction interval with guaranteed marginal coverage under exchangeability. **At n = 30 the calibration set is the bottleneck** — split conformal needs a held-out calibration set you cannot afford, so use **cross-conformal / jackknife+ / CV+** variants (MAPIE, crepes). Finite-sample coverage resolves in steps of 1/(n_cal+1), so report "80% intervals", not "83.7% intervals".
- **GP predictive variance** gives an AD and an uncertainty in one object, and GPs are well-behaved at small n — but the variance is only as good as the kernel hyperparameters, themselves fit on 30 points. It is *not* calibrated by default; check it against conformal coverage before reporting it as such.
- Hirschfeld et al. (2020) benchmark UQ methods for molecular property prediction; no single method dominates.

**What AD does and does not prove.** AD tells you where *not* to trust the model; it says nothing about whether the model is right inside the domain. **A chance-correlated model has an applicability domain too.** AD is orthogonal to, not a substitute for, y-randomisation and nested CV.

### 4.6 Guidance documents worth citing

| Document | Why cite it |
|---|---|
| OECD (2014/2007), *Guidance Document on the Validation of (Q)SAR Models*, No. 69 | The five principles: defined endpoint; unambiguous algorithm; defined applicability domain; appropriate measures of goodness-of-fit, robustness and predictivity; mechanistic interpretation where possible |
| Tropsha (2010), "Best practices for QSAR model development, validation, and exploitation" | The canonical workflow statement |
| Cherkasov et al. (2014), "QSAR modeling: where have you been? where are you going to?" | 20-author community consensus |
| Muratov et al. (2020), "QSAR without borders" | The successor consensus review |
| Artrith et al. (2021), "Best practices in machine learning for chemistry" | *Nature Chemistry* comment; the short one to hand a collaborator |
| Bender et al. (2022), "Evaluation guidelines for machine learning tools in the chemical sciences" | Evaluation-specific |
| Kapoor & Narayanan (2023), "Leakage and the reproducibility crisis" | Cross-disciplinary leakage taxonomy, including "feature selection on the full dataset" |
| Kapoor et al. (2024), REFORMS | Consensus reporting checklist — good to cite when a referee asks for a standard |
| **Chuang & Keiser (2018a, 2018b)** | **The most relevant pair for a physical-organic audience**: they establish that adversarial controls (random/shuffled features and labels) are expected in *this* subfield, not just in QSAR |

---

# Part II — Tools

## 5. Tool tables

### 5.1 Descriptor generation

| Tool | What it gives | Language | Licence | GUI | Reference |
|---|---|---|---|---|---|
| **kraken** | 190 conformer-ensemble descriptors (Boltz/min/max) for 1,558 DFT + >300k ML-predicted monodentate P(III) ligands; `_Ni` and `_noNi` variants | Python / web | MIT (original repo); **SigmanGroup fork has no LICENSE**; dataset licence unconfirmed | Yes (web) | Gensch et al. (2022a) |
| **morfeus** | Sterimol, %V<sub>bur</sub>, exact cone angle, solid angle, bite angle, SASA, dispersion, pyramidalisation, local force constants, xTB electronics; conformer tools | Python (`morfeus-ml`) | MIT (repo LICENSE) | No | No paper — cite Zenodo `10.5281/zenodo.6685218` |
| **DBSTEP** | Sterimol (L, Bmin, Bmax), %V<sub>bur</sub>, plus **Sterimol2Vec / Vol2Vec** distance-resolved scans; can read Gaussian `.cube` files | Python ≥3.9 | MIT | No | Zenodo `10.5281/zenodo.4702097` *(not independently resolved)*. **Not conformer-aware** |
| **wSterimol** | Automated conformer generation → optimisation → RMSD clustering → Boltzmann-weighted Sterimol (wL, wB1, wB5) | Python (PyMOL plugin) | MIT | PyMOL | Brethomé et al. (2019). Documented limitation: ring conformers not sampled |
| **AQME** | CSEARCH / CMIN / QPREP / QCORR / **QDESCP** — Boltzmann-weighted xTB descriptors over CREST ensembles (charges, Fukui indices, D3 coefficients, dipole, gap, polarisability) | Python | MIT *(package metadata; LICENSE file not read)* | No | Alegre-Requena et al. (2023) |
| **Auto-QChem** | Gaussian automation → NBO/Mulliken/APT/ESP charges, HOMO/LUMO, dipole, polarisability, NMR tensors, %V<sub>bur</sub>, Sterimol; SMARTS-mapped "common core" blocks; MongoDB + Dash | Python | **GPL-3.0** (verified — note copyleft) | Yes (web) | Żurański et al. (2022) |
| **SMARTpy** | Cavity steric descriptors (V<sub>CAVITY</sub>, entry/contact surface area) via generalised-probe conformational sampling — built because "Sterimol descriptors are highly dependent upon the selection of the L-axis" | Python | Open source | No | Miller, Cammarota & Sigman (2025) |
| **molli** | Combinatorial 3D library generation from CDXML; grid-based conformer-dependent feature calculators (the ASO machinery) | Python | MIT | No | Shved et al. (2024) |
| **SEQCROW** | ChimeraX bundle: compute *and visualise* %V<sub>bur</sub>, cone angles, Sterimol — sanity-check descriptor values against 3D structure | Python | GPL-3 | Yes | Schaefer, Ingman & Wheeler (2021) |
| **RDKit** | ~200 2D descriptors, Morgan/ECFP fingerprints, ETKDG conformers, MMFF/UFF | C++ + bindings | BSD-3 | No | No canonical paper — cite Zenodo `10.5281/zenodo.591637` |
| **Mordred** | >1,800 2D/3D descriptors; "at least twice as fast as PaDEL" | Python on RDKit | BSD-3 | CLI | Moriwaki et al. (2018). **Original repo unmaintained — use `mordredcommunity`** |
| **PaDEL** | 1,875 descriptors + 12 fingerprint types on CDK | Java | Source public domain; CDK deps LGPL | Yes | Yap (2011). **Unmaintained since 2014; `padel.nus.edu.sg` is dead** |
| **alvaDesc** | ~5,500–6,000 descriptors in ~30 blocks (WHIM, GETAWAY, 3D-MoRSE, Burden, ETA, P_VSA) + fingerprints; DRAGON successor | Compiled binaries | Commercial | Yes + CLI + Python/KNIME | Mauri (2020) |
| **NBO 7** | The origin of the "NBO charge" descriptor; Gaussian/ORCA/Q-Chem post-processor | — | **Commercial** ($100 individual / $400 site / $2,000 enterprise; source $200/$800) | No | Glendening et al. (2019) |

### 5.2 Preprocessing, selection and modelling libraries

| Tool | Relevant capability | Language | Licence | GUI | Notes |
|---|---|---|---|---|---|
| **scikit-learn** | `VarianceThreshold`, `StandardScaler`, `PCA`/`KernelPCA`, `PLSRegression`, `SelectKBest`, `RFE`/`RFECV`, `SequentialFeatureSelector`, `SelectFromModel`, `Lasso(CV)`, `ElasticNetCV`, `LassoLarsIC`, `permutation_importance`, **`permutation_test_score`**, `Pipeline`, `KFold`/`RepeatedKFold`/`LeaveOneOut`, nested CV via `GridSearchCV` inside `cross_val_score` | Python | BSD-3 | No | Subclass `SelectorMixin` to write a custom correlation/VIF pruner that survives `Pipeline` — the single most important API for doing this honestly. JMLR paper has **no DOI** |
| **feature-engine** | `DropConstantFeatures` (**scale-independent**, unlike `VarianceThreshold`), `DropCorrelatedFeatures`, **`SmartCorrelatedSelection`** (group-wise, keep best member by declared criterion), `MRMR`, `ProbeFeatureSelection` (shadow-feature control), `DropDuplicateFeatures` | Python | BSD-3 | No | The package whose selectors are exactly what chemists hand-roll. Galli (2021) |
| **mlxtend** | `SequentialFeatureSelector` (SFS/SBS/SFFS/SBFS, `k_features="parsimonious"`, `.subsets_` traces), **`ExhaustiveFeatureSelector`**, `bootstrap_point632_score` | Python | BSD-3 | No | Raschka (2018) |
| **statsmodels** | OLS `.aic`/`.bic`/`.rsquared_adj`/`.condition_number`, `fit_regularized`, knockoff FDR | Python | BSD-3 | No | **No built-in stepwise** (confirmed) |
| **arfs** | Maintained Boruta alternative: `Leshy` (SHAP or native importances), `GrootCV`, MRMR, collinearity/variance thresholds — all sklearn selectors | Python | MIT | No | Use instead of the stale `boruta_py` |
| **abess** | Polynomial-time best subset via splicing; support size by **GIC/EBIC/BIC/AIC/CV**; group best-subset; SIS screening | C++/Python/R | GPL-3 | No | Zhu et al. (2020). GIC/EBIC is the better-behaved analogue of AICc for p ≫ n |
| **sparse-lm** | cvxpy/MIQP sklearn estimators: `BestSubsetSelection`, `RegularizedL0`, `L1L0`, `L2L0`, `GroupLasso`, `SparseGroupLasso`, `AdaptiveLasso`; **supports linear constraints on coefficients** | Python | BSD-3 | No | Barroso-Luque et al. (2023). Clean licence for a shipping product |
| **L0Learn** | `L0/L0L1/L0L2`, `algorithm="CDPSI"` | C++/R/Python | MIT | No | Hazimeh & Mazumder (2020). **Dormant** (R 2.1.0 frozen 2023) |
| **Optuna** | `suggest_categorical` include/exclude flags give **joint feature + hyperparameter search**; TPE/GP/CMA-ES/NSGA-II | Python | MIT | Dashboard | Replaces the **archived** scikit-optimize |
| **Sklearn-genetic-opt** | `GAFeatureSelectionCV`, `GASearchCV` (DEAP-backed, active) | Python | MIT | No | Prefer to hand-rolling DEAP |
| **MAPIE** | Conformal prediction intervals: split, cross-conformal, jackknife+, risk control | Python | BSD-3 | No | Now under `scikit-learn-contrib` |
| **crepes** | Conformal regressors and conformal *predictive systems* (full predictive distributions), Mondrian variants | Python | BSD-3 | No | |
| **mlchemad** | Applicability domain: bounding box, PCA bounding box, convex hull, TOPKAT OPS, leverage, Hotelling T², centroid distance, kNN, isolation forest, KDE | Python | MIT | No | The most complete AD package |
| **umap-learn** | UMAP embedding | Python/Numba | BSD-3 | No | Method: arXiv:1802.03426; software: JOSS `10.21105/joss.00861`. **Author lists genuinely differ — cite both** |
| **caret (R)** | **`nearZeroVar()`**, **`findCorrelation()`**, **`findLinearCombos()`**, `rfe()`, `sbf()`, `gafs()`/`safs()`, `train(trainControl(method="repeatedcv"))` | R | GPL ≥2 | No | Kuhn (2008) — whose abstract advertises "an example from computational chemistry". Maintenance-only; successor is tidymodels/recipes (`step_nzv`, `step_corr`, `step_lincomb`, `step_pca`), re-estimated inside each resample |
| **glmnet (R)** | lasso/elastic-net/ridge paths, `cv.glmnet` (`lambda.1se`), `relax=TRUE`, `penalty.factor` | R | GPL-2 | No | Friedman, Hastie & Tibshirani (2010) |
| **leaps (R)** | `regsubsets()` exhaustive best subset via leaps-and-bounds | R | GPL ≥2 | No | Furnival & Wilson (1974) |
| **MuMIn (R)** | `dredge()` all-subsets; **`AICc()` is the default ranking criterion**; Akaike weights, model averaging | R | GPL-2 | No | **The only tool here that defaults to AICc.** But `dredge` has **no CV at all** — severe multiplicity risk at n = 30 |
| **rms (R)** | `validate()` / `calibrate()` — bootstrap optimism correction (the Harrell approach) | R | GPL ≥2 | No | Harrell (2015) |
| **mlr3 / rsample (R)** | `AutoTuner` inside `resample()` gives nested CV; `rsample::nested_cv()` | R | LGPL-3 / MIT | No | Lang et al. (2019) |
| **spls / mixOmics (R)** | Sparse PLS; `tune.spls` selects `keepX` by M-fold or LOO; `perf()` for variable-selection stability | R | GPL | No | Chun & Keleş (2010); Rohart et al. (2017) |
| **praznik (R)** | `MRMR()`, `MIM()`, `CMIM()`, `JMI()`, `JMIM()`, `DISR()` — best-documented mRMR | R | GPL-3 | No | Kursa (2021), *SoftwareX* |
| **mRMRe (R)** | mRMR **ensemble** — multiple non-overlapping solutions rather than one greedy path. Genuinely useful when descriptors are highly collinear | R | Artistic-2.0 | No | De Jay et al. (2013) |

### 5.3 GUI / workflow tools (relevant to the NN_workflow goal)

| Tool | Feature selection | Validation features | Licence | GUI | Verdict for this project |
|---|---|---|---|---|---|
| **ROBERT + easyROB** | Filter + PFI-RFE feature reduction (not classical stepwise) | **Built-in y-shuffle / y-mean / one-hot VERIFY tests**; model screening across CV schemes; external test set; SHAP/PFI | **MIT** | **Yes** (easyROB) + CLI | **The closest existing thing to what you are building.** The only GUI that both fits models and ships y-randomisation. Explicitly benchmarked at n = 18–44 (Dalmau et al., 2025). Study it before reinventing |
| **QSARINS** | GA → OLS/MLR | Q²LOO, Q²LMO, Q²F1/F2/F3, CCC, **built-in y-scrambling plot** (K_xy vs R²/Q²LOO), Williams plot / leverage AD, QMRF reporting | *"Free for academics"* — **UNVERIFIED, vendor site unreachable** | Yes (Delphi/Windows) | The most validation-complete QSAR GUI in existence. **Cannot do nested CV.** Worth imitating in feature scope |
| **KNIME** | Feature Selection Loop with exactly four strategies: forward, backward, GA, random | X-Partitioner / X-Aggregator CV loops; RDKit/CDK/Vernalis chem nodes | GPL-3 + node-API exception; Business Hub commercial | Yes + CLI | **The Feature Selection Loop is NOT nested** — its in-loop score is optimistically biased by construction |
| **Orange3** | **Filter/ranking only** — Rank widget regression scorers are Univariate Regression and RReliefF. No GA/RFE/stepwise | Test & Score widget: k-fold, stratified, LOO | GPL-3+ | Yes | **No cheminformatics add-on exists** — descriptors must be imported |
| **alvaModel** | **GA only**, after constant/quasi-constant/correlated reduction | Train/test (random or venetian blinds), CV Q², **y-randomisation** *(listed in one source, absent from vendor page — UNVERIFIED)*, leverage/Williams AD | Commercial | Yes | GA fitness is CV-based and it reports that same CV Q² — an untouched external set is mandatory |
| **DataWarrior** | **None** | None (applicability check / missing-value prediction only) | GPL-3 | Yes | Fastest way to *eyeball* a 30-ligand table with structures rendered in-plot. Not a modelling tool |
| **Weka** | `CfsSubsetEval`, `WrapperSubsetEval`, `GreedyStepwise`, `BestFirst`, **`AttributeSelectedClassifier` meta-learner (correct nested CV)** | Full CV/Experimenter | GPL | Yes | The `AttributeSelectedClassifier` pattern is the right architecture to copy |
| **python-modeling (Sigman lab)** | **The actual Sigman workflow**: bidirectional stepwise MLR, automatic cross-term generation, Boruta, feature curation, threshold and multi-threshold analysis, train/validation/test splitting | LOO, k-fold | ⚠ **No LICENSE file = all rights reserved** | Jupyter | Read it for the method; **do not vendor the code** |
| **OCHEM** | Not specified | Validation, model analysis, applicability domain | Free web tier | Yes (web) + REST | Sushko et al. (2011) |

### 5.4 Three things the tables are really telling you

**1. AICc is almost absent from the tooling.** Only **MuMIn** makes the second-order correction its default. `MASS::stepAIC(k=2)`, `olsrr::ols_step_both_aic()`, `bestglm(IC="AIC")` and sklearn's `LassoLarsIC` are all **uncorrected AIC** and will over-select at n = 30. In Python you must compute AICc yourself — it is four lines.

**2. Nested-CV support is the real dividing line.**

- *Full support:* scikit-learn (`Pipeline` + `*SearchCV` inside `cross_val_score`), mlxtend, abess, sparse-lm, Sklearn-genetic-opt, caret, tidymodels (`nested_cv()`), mlr3 (`AutoTuner`), Weka (`AttributeSelectedClassifier`).
- *Manual outer loop required:* L0Learn, leaps, olsrr, `stepAIC`, bestglm, Optuna.
- *Cannot / actively dangerous:* **MuMIn `dredge`** (no CV at all), **KNIME Feature Selection Loop** (not nested), **QSARINS** (GA on training set; validation is external test + LOO/LMO).
- Note that `RFECV`, mlxtend's SFS/EFS, `LassoCV` and `ElasticNetCV` all use internal CV to pick k or α. **That internal CV score is not an unbiased performance estimate** — it is precisely what Ambroise & McLachlan and Varma & Simon warn about.

**3. There is no dedicated y-scrambling package.** Both `yscrambling` and `y-scrambling` return 404 on PyPI. The only verified, installable, named implementation is **`sklearn.model_selection.permutation_test_score`** — signature `(estimator, X, y, *, cv=None, n_permutations=100, ...)`, returning `score`, `permutation_scores` and `pvalue = (C+1)/(n_permutations+1)`. **Critical usage point:** pass a `Pipeline` whose first steps are the scaler and the selector, so that selection is refit inside every fold of every permutation. Passing a pre-selected `X` gives you "model randomisation" and is close to worthless at p/n ≈ 6. Rücker's random-pseudodescriptor baseline you write yourself in ~20 lines.

**Licence risk for a shipping tool:** the Sigman **python-modeling** and **SigmanGroup/kraken** repos have **no LICENSE file** (all rights reserved, not legally reusable in a distributed product); PyQSAR's licence is self-contradictory (AGPL-3 on GitHub vs Apache-2.0 in `setup.py`); Auto-QChem is **GPL-3** (copyleft). Clean dependencies: ROBERT (MIT), sparse-lm (BSD-3), scikit-learn (BSD-3), feature-engine (BSD-3), morfeus (MIT), mlchemad (MIT).

---

# Part III — Practice

## 6. Recommended pipeline for n ≈ 30

Every step below is tied to a source in Part I. This is what a methodologically literate referee will be looking for.

### Step 0 — Fix the design first, if you still can

Which 30 ligands you run constrains the achievable model more than any algorithm downstream. Select in **descriptor space** (k-means or maximin over kraken coordinates, per Newman-Stonebraker et al. 2021 and Gensch et al. 2022b), not by intuition or convenience. If your 30 ligands were already chosen by convenience, say so — that limitation outranks every preprocessing choice below.

### Step 1 — Decide the conformer convention, and keep the triplets

Choose Boltzmann / min / max / all three explicitly. **Do not deduplicate a Boltz/min/max triplet on correlation grounds** (§1.3). Consider carrying `(max − min)` as an explicit flexibility feature. Choose **one of `_Ni` or `_noNi`**, not both, unless the metal-bound geometry is mechanistically motivated — carrying both roughly doubles p for highly correlated information.

### Step 2 — Screen for nulls and reproducibility, not just variance

kraken nulls mark xTB failures and are informative; **drop the column rather than imputing**. Give octant-volume and xTB EA/IP/nucleophilicity columns extra scrutiny (§1.4). If you can, recompute a handful of ligands and drop columns that fail to reproduce.

### Step 3 — Unsupervised pruning, once, on X only

- Remove exactly-constant and quasi-constant columns with a **scale-free** criterion (`nearZeroVar` or `DropConstantFeatures`), not `VarianceThreshold(0.01)` on raw descriptors.
- Remove exact linear combinations (`findLinearCombos` / QR).
- Cluster |r| > 0.9–0.95 blocks and keep one **mechanistically preferred** representative per cluster. Report the threshold and show conclusions survive a range of it.

Expect p: 190 → 40–60. Krstajic et al. (2014) explicitly license doing this outside the CV loop *because it never touches y*. Say so in the manuscript.

### Step 4 — Cap model complexity, hard

With n = 30, **3 descriptors maximum**; 4 only with a strong argument. Report the n/k ratio explicitly. This is stricter than the Sigman n/3 heuristic (~10 terms) on purpose: n/3 is a ceiling on what is defensible, not a target.

**Do not add squared and cross terms before pruning.** 60 descriptors becomes ~1,900 candidates, and chance-correlation risk scales with the **pool**, not the model. Sigman's own framing is that cross and exponential terms are a *mechanistic hypothesis* to be added deliberately, not a search space to be swept.

### Step 5 — Fit three models, and require them to agree

| Path | Method | Rationale |
|---|---|---|
| Interpretable | Forward or bidirectional stepwise MLR, ≤ 4 terms, ranked by **AICc**, standardised with train-fold-only means/SDs | The field standard (Santiago et al., 2018), made honest by AICc and nesting |
| Shrinkage | `ElasticNetCV` or adaptive lasso, or Bayesian ridge | Zou & Hastie's grouping effect is right for collinear descriptors; at low SNR lasso-family beat best subset |
| Nonlinear control | RF or GP with **fixed, sensible hyperparameters and no tuning**, fed the 40–60 pruned descriptors (not a selected subset) | Svetnik et al.: RF tolerates p > n. Tetko et al. (2024): HPO at this n overfits the selection criterion |

**If the stepwise terms are not among the elastic-net survivors and the SHAP top-ranked features, you have found noise, not chemistry.**

### Step 6 — Everything supervised goes inside the CV loop

Wrap selection, cross-term generation, scaling and hyperparameter choice in a single `Pipeline`. Then:

- **Outer loop: 5-fold, repeated 20 times** (100 outer fits). Not LOO — Baumann & Baumann note LOO "shows high variance" as a prediction-error estimator, and 5-fold at n = 30 gives 6 test compounds per fold, the realistic minimum for a per-fold RMSEP. (Their retrieved recommendation of ~10% for the outer loop implies 10-fold; at n = 30 that is 3 compounds per fold, too few for a stable per-fold statistic. Report both if you can.)
- **Inner loop: 5-fold** (or LOO, cheap at n ≈ 24), used *only* to choose the subset and hyperparameters. **Never report inner-loop numbers as performance.**
- **Report the mean and SD (or 5th–95th percentile) of outer Q² and RMSEP across the 100 outer fits.** A single Q² at n = 30 is not credible; the spread *is* the honest result.
- **Also report the naive number** — the Q² you would have obtained by selecting on all 30 compounds and then cross-validating. **The gap between naive and nested Q² is your selection bias**, and quantifying it is the single most persuasive thing you can put in an SI. Varma & Simon measured this gap at −12.2% and −8.3% error in a comparable regime.

### Step 7 — y-Randomisation, the hard way

Two experiments, both wrapping the **entire** pipeline (process randomisation, §4.1):

**Experiment 1 — permuted y, real descriptors.** N = **999** permutations (this is set by p = (C+1)/(N+1): 999 gives a minimum reportable p of 0.001; sklearn's default of 100 caps you at 0.01). For each permutation refit the whole pipeline *including selection*, and record both fitted R² and nested/repeated-CV Q². Report the histogram, mean, SD, **maximum**, the observed value marked on it, and p.

**Experiment 2 — real y, random pseudodescriptors.** Replace the pool with p columns of random numbers, same n and same pool size, keep y unpermuted, run the same selection. N = 999. This gives Rücker's **higher** baseline.

**Interpret with the double test:** above both → clean; above the real-descriptor baseline but below the pseudodescriptor one → ambiguous, discuss; below both → chance.

Additionally run **Chuang & Keiser's adversarial control**: refit on random-valued descriptors of the same dimensionality. If the model cannot beat both, stop.

Report **Rp²** (Roy et al., 2009 + the 2010 correction), stating that you use the corrected interpretation — the penalty bites when the randomised models perform *close* to the real one.

> **Manuscript sentence:** "y-Randomization was performed as process randomization: for each of 999 permutations of the response, descriptor pretreatment, descriptor selection and model fitting were repeated in full, and the cross-validated Q² of the resulting model was recorded. The empirical p-value was computed as (C + 1)/(N + 1)."

### Step 8 — Fix your significance test, or don't report one

The p-values `statsmodels` gives you after stepwise selection are meaningless. Use **Kramer et al.'s critical F<sub>max</sub> approximation**, parameterised on your actual (n = 30, model size, pool size = 190). This has essentially never been done in a catalysis MLR paper and is the most defensible single improvement available.

### Step 9 — External validation: prospective, not a random holdout

Do **not** carve a random 20% out of 30 compounds and call it external validation (Hawkins et al., 2003; Baumann & Baumann, 2014). Instead: **freeze the model, predict 3–8 new substrates, then synthesise and measure them.** Report predicted vs measured in physical units with error bars. A handful of truly prospective points is worth more than any resampling scheme. If impossible, say so explicitly and lean on nested CV + y-randomisation.

If you do report an external set, report **Q²F1, Q²F2, Q²F3 and CCC together** — they disagree under location and scale shifts, and reporting only the most flattering one is a known abuse — and **always show the scatter plot** (Chirico & Gramatica, 2012).

### Step 10 — Report the complete metric set

1. **RMSEP and MAE in physical units** (kcal/mol, %ee, log units) — primary.
2. Nested-CV **Q²**, mean ± SD over 100 outer fits.
3. **Naive (non-nested) Q², for contrast**, with the gap named as selection bias.
4. Fitted R², adjusted R², and the n/k ratio.
5. y-randomisation: null histograms (**both** baselines), max random R²/Q², empirical p-value.
6. Rp² (2009 + 2010 correction).
7. If external/prospective: R²_pred, Q²F1/F2/F3, CCC, RMSEP, and the scatter plot.
8. Applicability domain: Williams plot (h\* = 3(p+1)/n) **plus** an ensemble-SD distance-to-model, which outperformed leverage in Tetko et al. (2008).
9. Per-prediction uncertainty: conformal intervals at a stated nominal coverage via cross-conformal/jackknife+ (MAPIE or crepes), noting resolution ~1/(n+1).
10. **Descriptor selection frequency across the 100 outer folds** — not a single "the" model.
11. Full descriptor pool, selection algorithm, stopping rule, random seed. **Deposit the code and the descriptor matrix** — that is what makes independent y-randomisation possible at all.
12. **The conformational uncertainty alongside the statistical one** (Brethomé et al., 2019). A confidence interval computed from residuals alone understates your true uncertainty.

### What you can and cannot claim

**Can:** the observed relationship is not attributable to chance correlation from descriptor selection at your n and p; your best estimate of out-of-sample error, accounting for selection, is X ± Y; predictions are trustworthy within a stated domain with stated intervals.

**Cannot:** mechanistic causality from descriptor identity (selection at p/n ≈ 6 is unstable — report selection frequency instead); extrapolation to other substrate classes; that a threshold-passing metric (q² > 0.5 etc.) means anything on its own.

### The nine specific pitfalls

1. **Selecting descriptors on the full dataset, then cross-validating.** The single most common fatal error. Ambroise & McLachlan got near-zero internal LOO error on **label-permuted data with no signal at all**.
2. **Reporting the CV score you used to choose the model.** Varma & Simon: on null data that practice gave <30% error on 18.5–38% of null training sets while true performance was chance.
3. **Reporting LOO-q² as your headline.** Golbraikh & Tropsha showed q² does not track external R²; at n = 30, p = 190 it is the statistic most likely to flatter you.
4. **`VarianceThreshold(0.01)` on raw descriptors.** Silently ranks by unit magnitude.
5. **Imputing kraken nulls.** They mark xTB failures, not missing-at-random data.
6. **Dropping min/max variants as "redundant."** The %V<sub>bur</sub>(min) result is the counterexample.
7. **Using `feature_importances_` (Gini/impurity) to select descriptors.** Biased by scale, cardinality and correlation, and "over-trained to random fluctuations … when tree terminal node size was small" — worst exactly at n = 30. Permutation importance is not a clean fix.
8. **Tuning nonlinear hyperparameters at n = 30.** Use defaults or ROBERT's overfit-penalised scheme.
9. **Claiming a mechanistic interpretation without checking stability.** If a term appears in 12 of 50 outer folds, it is not a mechanistic insight.

---

## 7. Notes for this codebase

An audit of `backend/` during this review found the following, which is worth recording here since it maps directly onto §6.

**What is right.** `backend/modeling.py` has the correct top-level architecture, and its docstring states the correct principle: *"Selection is always made on cross-validation inside the training set. The hold-out test set is scored once and never used to choose anything."* And `backend/pipeline.py` (`y_randomisation` step, lines 280–292) **redoes the entire selection on each shuffled outcome**, with a comment saying so: *"The whole selection is redone on each shuffled outcome, using the same number of descriptors the real model ended up with."* That is the correct Rücker **process-randomisation** protocol (§4.1) and is more rigorous than most published work.

**Nesting and repeats are already implemented.** *(This paragraph corrects an earlier draft of this section, which described the selection as running once outside the CV loop. That was read from a stale file state and is wrong — the current code is right.)* `pipeline.fold_prepare` (line 540) refits the preprocessing **and** the selection on each fold's own training rows, and it is passed into `modeling.evaluate(..., cv_groups, fold_prepare, n_repeats=repeats)` (lines 583–585), tagged `"cv": "nested-grouped-balanced-repeated-v3"`. `modeling.choose_cv` returns `(n_folds, n_repeats, reason)` and `cv_scores` loops over `seed + 1000*r`, reporting `r2_std`, `r2_min`, `r2_max` and `r2_per_repeat`. `evaluate` also computes the non-nested comparison (`leaky`, line 495) so the selection-bias gap of §6 step 6 is already available. Refinement gets the same repeated protocol, and `refine.refine_model` sets `min_gain` from the measured criterion spread rather than a flat constant.

The outer `select_features` on all training rows still exists, but it is only the basis of the **final fitted model and the hold-out score** — not of `cv_r2` — and the code comment at line 510 says exactly that. That is the correct arrangement.

**What is genuinely still missing.** Under the automatic protocol at n ≤ `LOO_MAX_LIGANDS` (25), `choose_cv` returns leave-one-ligand-out with `n_repeats = 1`. Leave-one-out has exactly one partition, so `refine.py`'s noise measurement (`max(3, n_repeats)` repeats, line 204) resamples nothing: `r2_std` comes back 0, and `min_gain` falls back to its `max(0.005, …)` floor — the flat 0.005 that `CLAUDE.md` records as having been ~30× too small. The `min_gain_reason` string then reads *"the standard error of the criterion over 1 fold assignments (sd 0.000)"*, which is misleading rather than false. **Repeats cannot fix this**, because there is no fold assignment to vary; it needs a different noise estimator under LOO (bootstrap over ligands, or the standard error of the LOO residuals). Until then, refinement gains at n ≤ 25 are being accepted against an unjustified threshold.

**Four additions suggested by this review**, in priority order:

1. **Give `min_gain` a noise estimate that works under leave-one-out** (see above). This is the one place where the current defaults are unsupported by their own measurement.
2. Add Rücker's **second null** (real y, random pseudodescriptors of the same dimensionality) to the existing y-randomisation code. ~20 lines, and it completes the double test.
3. Raise `n_permutations` from its current default of **50** to **999**, and report the empirical p-value as (C+1)/(N+1) — at N = 50 the best attainable p is 0.02. Also record the null distribution's **maximum**, not just `null_mean`.
4. Record **descriptor selection frequency across folds** rather than a single selected set — at p/n ≈ 6 the selection is unstable, and the frequency is the honest output (§6, step 10). `fold_prepare` already computes a per-fold selection, so this is a matter of retaining what it discards.

**On `LOO_MAX_LIGANDS = 25`.** At n = 30 ligands the automatic choice is 5-fold × 5 repeats = 25 fits, whereas leave-one-ligand-out would be 30 fits — barely more expensive, and with zero fold-assignment variance (`CLAUDE.md` records LOO giving "+0.5411 for every seed, exactly"). Since `sparse_mlr.press_r2` is already closed-form leave-one-out, the stepwise selector and the leaderboard currently use *different* criteria in the 26–50 ligand range. Raising the threshold to ~40 is a cheaper and better-supported change than increasing the repeat count.

Given the project brief ("as simple as possible", GUI for non-coders, full metadata traceability), **ROBERT/easyROB** (MIT, Python, easyROB GUI, built-in y-shuffle/y-mean/one-hot VERIFY tests, benchmarked at n = 18–44) is the closest existing system and worth studying before building further. Its `VERIFY` module is a working reference implementation of most of Step 7.

---

## 8. Verification status and open gaps

This review was assembled from tool-verified sources. Every DOI below was checked against Crossref, Europe PMC/PubMed, publisher pages, or the scite index. **Nothing here is a guessed DOI.** The following limitations apply.

### Content that could not be read (metadata verified only)

Numbers and thresholds from these papers are deliberately **not** reproduced here. Read them before writing specific values into a manuscript:

- **Rücker et al. (2007)** — abstract retrieved verbatim; body paywalled. Missing: the recommended number of permutation runs, and the **numeric tables of mean highest random r² as a function of (n, model size, pool size)**. Those tables would be directly usable as a lookup at n = 30 / p = 190 — getting the PDF is the highest-value follow-up in this whole review.
- **Golbraikh & Tropsha (2002)** — the numeric acceptability thresholds are in the paywalled body and are not stated here.
- **Chirico & Gramatica (2012)** — the recalibrated numeric thresholds are in the body and are not stated here.
- **Consonni et al. (2009)** — the abstract confirms three Q² formulas exist but does not state which is recommended; the Q²F1/F2/F3 labels do not appear in it.
- **Hawkins (2004)** — no abstract exists in PubMed's record and ACS elides it. No content claims are made from it.
- **Topliss & Costello (1972)**, **Topliss & Edwards (1979)** *(the quoted sentence comes from a secondary retrieval)*, **Livingstone & Salt (2005)**, **Kennard & Stone (1969)**, **Martin et al. (2012)**, **Esbensen & Geladi (2010)**, **Freedman (1983)** — metadata only.
- **OECD (2014)** — DOI and title verified; document text not retrieved. The five principles as summarised are standard but were not re-read.
- **Gensch et al. (2022b)** — which dimensionality reduction and which clustering algorithm PHOSS used is unverified. **Do not state "PCA + k-means" for PHOSS.** What *is* verified is k-means over kraken descriptors in Newman-Stonebraker et al. (2021).

### References mentioned but NOT verified — do not cite from this document

Cawley & Talbot (2010), *JMLR* 11, 2079–2107 (no DOI); Pedregosa et al. (2011), scikit-learn, *JMLR* 12 (no DOI); the MAPIE and crepes conference papers; DEAP; Walsh et al. (2021) DOME; Burnham & Anderson (2002) and therefore the "use AICc whenever n/K < 40" threshold; Guyon & Elisseeff (2003); the original Boruta paper in *Fundamenta Informaticae*; the exact OECD document citation string.

### DOI corrections found (all circulate widely and are wrong)

| Paper | Commonly cited (wrong) | Correct |
|---|---|---|
| Freedman (1983), "A Note on Screening Regression Equations" | `10.1080/00031305.1983.10483114` (resolves to a *different* article) | **`10.1080/00031305.1983.10482729`** |
| Shi et al., "QSAR Models Using a Large Diverse Set of Estrogens" | `10.1021/ci000056e` (not a registered DOI) | **`10.1021/ci000066d`** |
| Newman-Stonebraker et al., *Science* 2021 | `10.1126/science.abg5203` | **`10.1126/science.abj4213`** |
| Clark & Fox (2004) | — | **`10.1007/s10822-004-4077-z`** |
| Baumann (2003), *TrAC* | `10.1016/S0165-9936(03)00303-5` | **`10.1016/S0165-9936(03)00607-1`** |
| Topliss & Costello (1972) — as deposited in Rücker et al.'s own reference list | `10.1021/jm00280a018` (resolves to Fuller & Marsh) | **`10.1021/jm00280a017`** |

Crossref metadata typos to fix on import: Muratov et al. (2020) spells "Curtalolo" (correct: **Curtarolo, S.**) and "Alan Aspuru-Guzik"; Bender et al. (2022) splits family="Patrick Walters", given="W." (correct: **Walters, W. P.**); Harrell (2015) has a malformed family field; Ojha et al. (2011) drops the sub/superscript in "r_m² metrics".

### Genuine gaps in the literature

1. **No paper explicitly warns against using t-SNE/UMAP coordinates as model *inputs*** (as opposed to for visualisation). Argue it from first principles (no stable out-of-sample transform, no metric preservation) rather than citing.
2. **No verifiable VIF-in-QSAR methodology paper.** Treat VIF as generic regression diagnostics.
3. **No D-optimal-design-for-catalyst-selection paper** was found.
4. **No framing of this as model multiplicity / Rashomon sets in chemistry**, and no application of Bonferroni/FDR corrections to descriptor screening. Kramer et al. is the closest thing to a multiplicity correction that exists for this problem.
5. **No dedicated head-to-head benchmark of MLR vs RF/GBM/SVR/GP on a few dozen catalysts** other than Dalmau et al. (2025).
6. **QSARINS licensing and platform** — vendor site unreachable; "free for academics" and "Windows-only" are unverified.
7. **alvaModel y-scrambling** — absent from the vendor page; unverified.
8. A ChemRxiv preprint reportedly titled "Feature Selection in Multivariate Linear Regression Models for Data-Efficient Reaction Optimization" (Schoepfer, Laplaza, Waser, Corminboeuf; introducing "NaviCat ReaFS") is a bullseye for this topic, but its ChemRxiv ID and deposit date returned by Crossref were mutually inconsistent and no peer-reviewed version was found. **Verify independently before citing.**

### Tooling note

The scite MCP account reached its monthly cap (25 calls, resets 2026-09-01) and WebSearch its quota during this work, which limited full-text reading for roughly half the reference list. A second pass with working search would likely close gaps in Rücker, Golbraikh & Tropsha, Chirico & Gramatica and Consonni.

---

## 9. References

Ahneman, D. T., Estrada, J. G., Lin, S., Dreher, S. D., & Doyle, A. G. (2018). Predicting reaction performance in C–N cross-coupling using machine learning. *Science, 360*(6385), 186–190. https://doi.org/10.1126/science.aar5169

Alegre-Requena, J. V., Sowndarya S. V., S., Pérez-Soto, R., Alturaifi, T. M., & Paton, R. S. (2023). AQME: Automated quantum mechanical environments for researchers and educators. *WIREs Computational Molecular Science, 13*(5), e1663. https://doi.org/10.1002/wcms.1663

Alexander, D. L. J., Tropsha, A., & Winkler, D. A. (2015). Beware of R²: Simple, unambiguous assessment of the prediction accuracy of QSAR and QSPR models. *Journal of Chemical Information and Modeling, 55*(7), 1316–1322. https://doi.org/10.1021/acs.jcim.5b00206

Ambroise, C., & McLachlan, G. J. (2002). Selection bias in gene extraction on the basis of microarray gene-expression data. *PNAS, 99*(10), 6562–6566. https://doi.org/10.1073/pnas.102102699

Artrith, N., Butler, K. T., Coudert, F.-X., Han, S., Isayev, O., Jain, A., & Walsh, A. (2021). Best practices in machine learning for chemistry. *Nature Chemistry, 13*(6), 505–508. https://doi.org/10.1038/s41557-021-00716-z

Barroso-Luque, L., Zhong, P., Yang, J. H., Xie, F., Chen, T., Ouyang, B., & Ceder, G. (2023). sparse-lm: Sparse linear regression models in Python. *Journal of Open Source Software, 8*(92), 5867. https://doi.org/10.21105/joss.05867

Baumann, D., & Baumann, K. (2014). Reliable estimation of prediction errors for QSAR models under model uncertainty using double cross-validation. *Journal of Cheminformatics, 6*, 47. https://doi.org/10.1186/s13321-014-0047-1

Baumann, K., & Stiefl, N. (2004). Validation tools for variable subset regression. *Journal of Computer-Aided Molecular Design, 18*(7–9), 549–562. https://doi.org/10.1007/s10822-004-4071-5

Bender, A., Schneider, N., Segler, M., Walters, W. P., Engkvist, O., & Rodrigues, T. (2022). Evaluation guidelines for machine learning tools in the chemical sciences. *Nature Reviews Chemistry, 6*(6), 428–442. https://doi.org/10.1038/s41570-022-00391-9

Berthold, M. R., Cebron, N., Dill, F., Gabriel, T. R., Kötter, T., Meinl, T., Ohl, P., Thiel, K., & Wiswedel, B. (2009). KNIME — the Konstanz Information Miner. *ACM SIGKDD Explorations Newsletter, 11*(1), 26–31. https://doi.org/10.1145/1656274.1656280

Brethomé, A. V., Fletcher, S. P., & Paton, R. S. (2019). Conformational effects on physical-organic descriptors: The case of Sterimol steric parameters. *ACS Catalysis, 9*(3), 2313–2323. https://doi.org/10.1021/acscatal.8b04043

Cherkasov, A., Muratov, E. N., Fourches, D., Varnek, A., Baskin, I. I., Cronin, M., … Tropsha, A. (2014). QSAR modeling: Where have you been? Where are you going to? *Journal of Medicinal Chemistry, 57*(12), 4977–5010. https://doi.org/10.1021/jm4004285

Chirico, N., & Gramatica, P. (2011). Real external predictivity of QSAR models: How to evaluate it? *Journal of Chemical Information and Modeling, 51*(9), 2320–2335. https://doi.org/10.1021/ci200211n

Chirico, N., & Gramatica, P. (2012). Real external predictivity of QSAR models. Part 2. New intercomparable thresholds for different validation criteria and the need for scatter plot inspection. *Journal of Chemical Information and Modeling, 52*(8), 2044–2058. https://doi.org/10.1021/ci300084j

Chun, H., & Keleş, S. (2010). Sparse partial least squares regression for simultaneous dimension reduction and variable selection. *JRSS-B, 72*(1), 3–25. https://doi.org/10.1111/j.1467-9868.2009.00723.x

Chuang, K. V., & Keiser, M. J. (2018a). Adversarial controls for scientific machine learning. *ACS Chemical Biology, 13*(10), 2819–2821. https://doi.org/10.1021/acschembio.8b00881

Chuang, K. V., & Keiser, M. J. (2018b). Comment on "Predicting reaction performance in C–N cross-coupling using machine learning". *Science, 362*(6416), eaat8603. https://doi.org/10.1126/science.aat8603

Consonni, V., Ballabio, D., & Todeschini, R. (2009). Comments on the definition of the Q² parameter for QSAR validation. *Journal of Chemical Information and Modeling, 49*(7), 1669–1678. https://doi.org/10.1021/ci900115y

Consonni, V., Ballabio, D., & Todeschini, R. (2010). Evaluation of model predictive ability by external validation techniques. *Journal of Chemometrics, 24*(3–4), 194–201. https://doi.org/10.1002/cem.1290

Dalmau, D., & Alegre-Requena, J. V. (2024). ROBERT: Bridging the gap between machine learning and chemistry. *WIREs Computational Molecular Science, 14*(5), e1733. https://doi.org/10.1002/wcms.1733

Dalmau, D., Sigman, M. S., & Alegre-Requena, J. V. (2025). [Automated ML workflows benchmarked on eight chemical datasets of n = 18–44.] *Chemical Science, 16*(19), 8555–8560. https://doi.org/10.1039/d5sc00996k

De Jay, N., Papillon-Cavanagh, S., Olsen, C., El-Hachem, N., Bontempi, G., & Haibe-Kains, B. (2013). mRMRe: An R package for parallelized mRMR ensemble feature selection. *Bioinformatics, 29*(18), 2365–2368. https://doi.org/10.1093/bioinformatics/btt383

Demircioğlu, A. (2021). Measuring the bias of incorrect application of feature selection when using cross-validation in radiomics. *Insights into Imaging, 12*(1), 172. https://doi.org/10.1186/s13244-021-01115-1

Dou, B., Zhu, Z., Merkurjev, E., Ke, L., Chen, L., Jiang, J., … Wei, G.-W. (2023). Machine learning methods for small data challenges in molecular science. *Chemical Reviews, 123*(13), 8736–8780. https://doi.org/10.1021/acs.chemrev.3c00189

Durand, D. J., & Fey, N. (2019). Computational ligand descriptors for catalyst design. *Chemical Reviews, 119*(11), 6561–6594. https://doi.org/10.1021/acs.chemrev.8b00588

Esbensen, K. H., & Geladi, P. (2010). Principles of proper validation: Use and abuse of re-sampling for validation. *Journal of Chemometrics, 24*(3–4), 168–187. https://doi.org/10.1002/cem.1310

Freedman, D. A. (1983). A note on screening regression equations. *The American Statistician, 37*(2), 152–155. https://doi.org/10.1080/00031305.1983.10482729

Friedman, J., Hastie, T., & Tibshirani, R. (2010). Regularization paths for generalized linear models via coordinate descent. *Journal of Statistical Software, 33*(1), 1–22. https://doi.org/10.18637/jss.v033.i01

Furnival, G. M., & Wilson, R. W. (1974). Regressions by leaps and bounds. *Technometrics, 16*(4), 499–511. https://doi.org/10.1080/00401706.1974.10489231

Galli, S. (2021). Feature-engine: A Python package for feature engineering for machine learning. *Journal of Open Source Software, 6*(65), 3642. https://doi.org/10.21105/joss.03642

Gensch, T., dos Passos Gomes, G., Friederich, P., Peters, E., Gaudin, T., Pollice, R., Jorner, K., Nigam, A. K., Lindner-D'Addario, M., Sigman, M. S., & Aspuru-Guzik, A. (2022a). A comprehensive discovery platform for organophosphorus ligands for catalysis. *Journal of the American Chemical Society, 144*(3), 1205–1217. https://doi.org/10.1021/jacs.1c09718

Gensch, T., Smith, S. R., Colacot, T. J., Timsina, Y. N., Xu, G., Glasspoole, B. W., & Sigman, M. S. (2022b). Design and application of a screening set for monophosphine ligands in cross-coupling. *ACS Catalysis, 12*(13), 7773–7780. https://doi.org/10.1021/acscatal.2c01970

Glendening, E. D., Landis, C. R., & Weinhold, F. (2019). NBO 7.0: New vistas in localized and delocalized chemical bonding theory. *Journal of Computational Chemistry, 40*(25), 2234–2241. https://doi.org/10.1002/jcc.25873

Golbraikh, A., Shen, M., Xiao, Z., Xiao, Y.-D., Lee, K.-H., & Tropsha, A. (2003). Rational selection of training and test sets for the development of validated QSAR models. *Journal of Computer-Aided Molecular Design, 17*(2–4), 241–253. https://doi.org/10.1023/A:1025386326946

Golbraikh, A., & Tropsha, A. (2002). Beware of q²! *Journal of Molecular Graphics and Modelling, 20*(4), 269–276. https://doi.org/10.1016/S1093-3263(01)00123-1

Gramatica, P., Chirico, N., Papa, E., Cassani, S., & Kovarich, S. (2013). QSARINS: A new software for the development, analysis, and validation of QSAR MLR models. *Journal of Computational Chemistry, 34*(24), 2121–2132. https://doi.org/10.1002/jcc.23361

Gramatica, P., Cassani, S., & Chirico, N. (2014). QSARINS-chem: Insubria datasets and new QSAR/QSPR models for environmental pollutants in QSARINS. *Journal of Computational Chemistry, 35*(13), 1036–1044. https://doi.org/10.1002/jcc.23576

Gramatica, P., & Sangion, A. (2016). A historical excursus on the statistical validation parameters for QSAR models. *Journal of Chemical Information and Modeling, 56*(6), 1127–1131. https://doi.org/10.1021/acs.jcim.6b00088

Harrell, F. E., Jr. (2015). *Regression modeling strategies* (2nd ed.). Springer. https://doi.org/10.1007/978-3-319-19425-7

Hawkins, D. M. (2004). The problem of overfitting. *Journal of Chemical Information and Computer Sciences, 44*(1), 1–12. https://doi.org/10.1021/ci0342472 *(metadata verified only)*

Hawkins, D. M., Basak, S. C., & Mills, D. (2003). Assessing model fit by cross-validation. *Journal of Chemical Information and Computer Sciences, 43*(2), 579–586. https://doi.org/10.1021/ci025626i

Hazimeh, H., & Mazumder, R. (2020). Fast best subset selection: Coordinate descent and local combinatorial optimization algorithms. *Operations Research, 68*(5), 1517–1537. https://doi.org/10.1287/opre.2019.1919

Henle, J. J., Zahrt, A. F., Rose, B. T., Darrow, W. T., Wang, Y., & Denmark, S. E. (2020). Development of a computer-guided workflow for catalyst optimization: Descriptor validation, subset selection, and training set analysis. *Journal of the American Chemical Society, 142*(26), 11578–11592. https://doi.org/10.1021/jacs.0c04715

Hirschfeld, L., Swanson, K., Yang, K., Barzilay, R., & Coley, C. W. (2020). Uncertainty quantification using neural networks for molecular property prediction. *Journal of Chemical Information and Modeling, 60*(8), 3770–3780. https://doi.org/10.1021/acs.jcim.0c00502

Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634

Kalikadien, A. V., Mirza, A. H., Hossaini, A. N., Sreenithya, A., & Pidko, E. A. (2024). Paving the road towards automated homogeneous catalyst design. *ChemPlusChem, 89*(7), e202300702. https://doi.org/10.1002/cplu.202300702

Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), 100804. https://doi.org/10.1016/j.patter.2023.100804

Kapoor, S., Cantrell, E. M., Peng, K., Pham, T. H., Bail, C. A., Gundersen, O. E., … Narayanan, A. (2024). REFORMS: Consensus-based recommendations for machine-learning-based science. *Science Advances, 10*(18), eadk3452. https://doi.org/10.1126/sciadv.adk3452

Kennard, R. W., & Stone, L. A. (1969). Computer aided design of experiments. *Technometrics, 11*(1), 137–148. https://doi.org/10.1080/00401706.1969.10490666

Krstajic, D., Buturovic, L. J., Leahy, D. E., & Thomas, S. (2014). Cross-validation pitfalls when selecting and assessing regression and classification models. *Journal of Cheminformatics, 6*, 10. https://doi.org/10.1186/1758-2946-6-10

Kuhn, M. (2008). Building predictive models in R using the caret package. *Journal of Statistical Software, 28*(5), 1–26. https://doi.org/10.18637/jss.v028.i05

Kuncheva, L. I., Matthews, C. E., Arnaiz-González, Á., & Rodríguez, J. J. (2020). *Feature selection from high-dimensional data with very low sample size: A cautionary tale* (arXiv:2008.12025). https://doi.org/10.48550/arXiv.2008.12025 *(preprint)*

Kursa, M. B. (2021). Praznik: High performance information-based feature selection. *SoftwareX, 16*, 100819. https://doi.org/10.1016/j.softx.2021.100819

Kursa, M. B., & Rudnicki, W. R. (2010). Feature selection with the Boruta package. *Journal of Statistical Software, 36*(11), 1–13. https://doi.org/10.18637/jss.v036.i11

Lang, M., Binder, M., Richter, J., Schratz, P., Pfisterer, F., Coors, S., … Bischl, B. (2019). mlr3: A modern object-oriented machine learning framework in R. *Journal of Open Source Software, 4*(44), 1903. https://doi.org/10.21105/joss.01903

LeSueur, A., Tao, N., & Doyle, A. G. (2024). Multi-threshold analysis for chemical space mapping of Ni-catalyzed Suzuki-Miyaura couplings. *European Journal of Organic Chemistry, 27*(36), e202400428. https://doi.org/10.1002/ejoc.202400428

Li, J., Luo, D., Wen, T., Liu, Q., & Mo, Z. (2021). Representative feature selection of molecular descriptors in QSAR modeling. *Journal of Molecular Structure, 1244*, 131249. https://doi.org/10.1016/j.molstruc.2021.131249

Livingstone, D. J., & Salt, D. W. (2005). Judging the significance of multiple linear regression models. *Journal of Medicinal Chemistry, 48*(3), 661–663. https://doi.org/10.1021/jm049111p *(metadata verified only)*

Martin, T. M., Harten, P., Young, D. M., Muratov, E. N., Golbraikh, A., Zhu, H., & Tropsha, A. (2012). Does rational selection of training and test sets improve the outcome of QSAR modeling? *Journal of Chemical Information and Modeling, 52*(10), 2570–2578. https://doi.org/10.1021/ci300338w *(metadata verified only)*

Mauri, A. (2020). alvaDesc: A tool to calculate and analyze molecular descriptors and fingerprints. In *Ecotoxicological QSARs* (pp. 801–820). Springer. https://doi.org/10.1007/978-1-0716-0150-1_32

Mauri, A., & Bertola, M. (2022). Alvascience: A new software suite for the QSAR workflow applied to the blood–brain barrier permeability. *International Journal of Molecular Sciences, 23*(21), 12882. https://doi.org/10.3390/ijms232112882

Miller, B., Cammarota, R. C., & Sigman, M. S. (2025). SMARTpy: A Python package for the generation of cavity steric molecular descriptors. *Digital Discovery, 4*(2), 451–463. https://doi.org/10.1039/d4dd00329b

Moriwaki, H., Tian, Y.-S., Kawashita, N., & Takagi, T. (2018). Mordred: A molecular descriptor calculator. *Journal of Cheminformatics, 10*(1), 4. https://doi.org/10.1186/s13321-018-0258-y

Muratov, E. N., Bajorath, J., Sheridan, R. P., Tetko, I. V., Filimonov, D., Poroikov, V., … Tropsha, A. (2020). QSAR without borders. *Chemical Society Reviews, 49*(11), 3525–3564. https://doi.org/10.1039/D0CS00098A

Newman-Stonebraker, S. H., Smith, S. R., Borowski, J. E., Peters, E., Gensch, T., Johnson, H. C., Sigman, M. S., & Doyle, A. G. (2021). Univariate classification of phosphine ligation state and reactivity in cross-coupling catalysis. *Science, 374*(6565), 301–308. https://doi.org/10.1126/science.abj4213

Norinder, U., Carlsson, L., Boyer, S., & Eklund, M. (2014). Introducing conformal prediction in predictive modeling: A transparent and flexible alternative to applicability domain determination. *Journal of Chemical Information and Modeling, 54*(6), 1596–1603. https://doi.org/10.1021/ci5001168

OECD. (2014). *Guidance document on the validation of (quantitative) structure-activity relationship [(Q)SAR] models* (OECD Series on Testing and Assessment No. 69). OECD Publishing. https://doi.org/10.1787/9789264085442-en *(originally ENV/JM/MONO(2007)2)*

Ojha, P. K., Mitra, I., Das, R. N., & Roy, K. (2011). Further exploring r²m metrics for validation of QSPR models. *Chemometrics and Intelligent Laboratory Systems, 107*(1), 194–205. https://doi.org/10.1016/j.chemolab.2011.03.011

Orlov, A. A., Akhmetshin, T. N., Horvath, D., Marcou, G., & Varnek, A. (2025). From high dimensions to human insight: Exploring dimensionality reduction for chemical space visualization. *Molecular Informatics, 44*(1), e202400265. https://doi.org/10.1002/minf.202400265

Peng, H., Long, F., & Ding, C. (2005). Feature selection based on mutual information: Criteria of max-dependency, max-relevance, and min-redundancy. *IEEE TPAMI, 27*(8), 1226–1238. https://doi.org/10.1109/TPAMI.2005.159

Rácz, A., Bajusz, D., & Héberger, K. (2015). Consistency of QSAR models: Correct split of training and test sets, ranking of models and performance parameters. *SAR and QSAR in Environmental Research, 26*(7–9), 683–700. https://doi.org/10.1080/1062936X.2015.1084647

Rácz, A., Bajusz, D., & Héberger, K. (2019). Intercorrelation limits in molecular descriptor preselection for QSAR/QSPR. *Molecular Informatics, 38*(8–9), e1800154. https://doi.org/10.1002/minf.201800154

Raschka, S. (2018). MLxtend: Providing machine learning and data science utilities. *Journal of Open Source Software, 3*(24), 638. https://doi.org/10.21105/joss.00638

Reid, J. P., Betinol, I. O., & Kuang, Y. (2023). Mechanism to model: A physical organic chemistry approach to reaction prediction. *Chemical Communications, 59*(72), 10711–10721. https://doi.org/10.1039/d3cc03229a

Reid, J. P., & Sigman, M. S. (2019). Holistic prediction of enantioselectivity in asymmetric catalysis. *Nature, 571*(7765), 343–348. https://doi.org/10.1038/s41586-019-1384-z

Rohart, F., Gautier, B., Singh, A., & Lê Cao, K.-A. (2017). mixOmics: An R package for 'omics feature selection and multiple data integration. *PLOS Computational Biology, 13*(11), e1005752. https://doi.org/10.1371/journal.pcbi.1005752

Roy, K., Kar, S., & Ambure, P. (2015). On a simple approach for determining applicability domain of QSAR models. *Chemometrics and Intelligent Laboratory Systems, 145*, 22–29. https://doi.org/10.1016/j.chemolab.2015.04.013

Roy, K., Mitra, I., Kar, S., Ojha, P. K., Das, R. N., & Kabir, H. (2012). Comparative studies on some metrics for external validation of QSPR models. *Journal of Chemical Information and Modeling, 52*(2), 396–408. https://doi.org/10.1021/ci200520g

Roy, P. P., Paul, S., Mitra, I., & Roy, K. (2009). On two novel parameters for validation of predictive QSAR models. *Molecules, 14*(5), 1660–1701. https://doi.org/10.3390/molecules14051660

Roy, P. P., Paul, S., Mitra, I., & Roy, K. (2010). Correction: On two novel parameters for validation of predictive QSAR models. *Molecules, 15*(1), 604–605. https://doi.org/10.3390/molecules15010604

Rücker, C., Rücker, G., & Meringer, M. (2007). y-Randomization and its variants in QSPR/QSAR. *Journal of Chemical Information and Modeling, 47*(6), 2345–2357. https://doi.org/10.1021/ci700157b

Sahigara, F., Mansouri, K., Ballabio, D., Mauri, A., Consonni, V., & Todeschini, R. (2012). Comparison of different approaches to define the applicability domain of QSAR models. *Molecules, 17*(5), 4791–4810. https://doi.org/10.3390/molecules17054791

Sander, T., Freyss, J., von Korff, M., & Rufener, C. (2015). DataWarrior: An open-source program for chemistry aware data visualization and analysis. *Journal of Chemical Information and Modeling, 55*(2), 460–473. https://doi.org/10.1021/ci500588j

Santiago, C. B., Guo, J.-Y., & Sigman, M. S. (2018). Predictive and mechanistic multivariate linear regression models for reaction development. *Chemical Science, 9*(9), 2398–2412. https://doi.org/10.1039/C7SC04679K

Schaefer, A. J., Ingman, V. M., & Wheeler, S. E. (2021). SEQCROW: A ChimeraX bundle to facilitate quantum chemical applications to complex molecular systems. *Journal of Computational Chemistry, 42*(24), 1750–1754. https://doi.org/10.1002/jcc.26700

Schoepfer, A. A., Laplaza, R., Wodrich, M. D., Waser, J., & Corminboeuf, C. (2024). Reaction-agnostic featurization of bidentate ligands for Bayesian ridge regression of enantioselectivity. *ACS Catalysis, 14*(12), 9302–9312. https://doi.org/10.1021/acscatal.4c02452

Schüürmann, G., Ebert, R.-U., Chen, J., Wang, B., & Kühne, R. (2008). External validation and prediction employing the predictive squared correlation coefficient. *Journal of Chemical Information and Modeling, 48*(11), 2140–2145. https://doi.org/10.1021/ci800253u

Sheridan, R. P. (2013). Time-split cross-validation as a method for estimating the goodness of prospective prediction. *Journal of Chemical Information and Modeling, 53*(4), 783–790. https://doi.org/10.1021/ci400084k

Shved, A. S., Ocampo, B. E., Burlingame, E. A., Alexandrova, T., Tyler, C. A., & Denmark, S. E. (2024). molli: A general purpose Python toolkit for combinatorial small molecule library generation, manipulation, and feature extraction. *Journal of Chemical Information and Modeling, 64*(21), 8083–8090. https://doi.org/10.1021/acs.jcim.4c00424

Sigman, M. S., Harper, K. C., Bess, E. N., & Milo, A. (2016). The development of multidimensional analysis tools for asymmetric catalysis and beyond. *Accounts of Chemical Research, 49*(6), 1292–1301. https://doi.org/10.1021/acs.accounts.6b00194

Sushko, I., Novotarskyi, S., Körner, R., Pandey, A. K., Rupp, M., Teetz, W., … Tetko, I. V. (2011). Online chemical modeling environment (OCHEM). *Journal of Computer-Aided Molecular Design, 25*(6), 533–554. https://doi.org/10.1007/s10822-011-9440-2

Tetko, I. V., Sushko, I., Pandey, A. K., Zhu, H., Tropsha, A., Papa, E., … Varnek, A. (2008). Critical assessment of QSAR models of environmental toxicity against *Tetrahymena pyriformis*: Focusing on applicability domain and overfitting by variable selection. *Journal of Chemical Information and Modeling, 48*(9), 1733–1746. https://doi.org/10.1021/ci800151m

Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *JRSS-B, 58*(1), 267–288. https://doi.org/10.1111/j.2517-6161.1996.tb02080.x

Topliss, J. G., & Costello, R. J. (1972). Chance correlations in structure-activity studies using multiple regression analysis. *Journal of Medicinal Chemistry, 15*(10), 1066–1068. https://doi.org/10.1021/jm00280a017

Topliss, J. G., & Edwards, R. P. (1979). Chance factors in studies of quantitative structure-activity relationships. *Journal of Medicinal Chemistry, 22*(10), 1238–1244. https://doi.org/10.1021/jm00196a017

Tropsha, A. (2010). Best practices for QSAR model development, validation, and exploitation. *Molecular Informatics, 29*(6–7), 476–488. https://doi.org/10.1002/minf.201000061

Tropsha, A., Gramatica, P., & Gombar, V. K. (2003). The importance of being earnest: Validation is the absolute essential for successful application and interpretation of QSPR models. *QSAR & Combinatorial Science, 22*(1), 69–77. https://doi.org/10.1002/qsar.200390007

van den Berg, R. A., Hoefsloot, H. C. J., Westerhuis, J. A., Smilde, A. K., & van der Werf, M. J. (2006). Centering, scaling, and transformations: Improving the biological information content of metabolomics data. *BMC Genomics, 7*, 142. https://doi.org/10.1186/1471-2164-7-142

Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics, 7*, 91. https://doi.org/10.1186/1471-2105-7-91

Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic learning in a random world*. Springer. https://doi.org/10.1007/b106715

Wold, S., Sjöström, M., & Eriksson, L. (2001). PLS-regression: A basic tool of chemometrics. *Chemometrics and Intelligent Laboratory Systems, 58*(2), 109–130. https://doi.org/10.1016/S0169-7439(01)00155-1

Yamaguchi, S. (2022). Molecular field analysis for data-driven molecular design in asymmetric catalysis. *Organic & Biomolecular Chemistry, 20*(31), 6057–6071. https://doi.org/10.1039/d2ob00228k

Yap, C. W. (2011). PaDEL-descriptor: An open source software to calculate molecular descriptors and fingerprints. *Journal of Computational Chemistry, 32*(7), 1466–1474. https://doi.org/10.1002/jcc.21707

Zahrt, A. F., Athavale, S. V., & Denmark, S. E. (2020). Quantitative structure–selectivity relationships in enantioselective catalysis: Past, present, and future. *Chemical Reviews, 120*(3), 1620–1689. https://doi.org/10.1021/acs.chemrev.9b00425

Zahrt, A. F., Henle, J. J., Rose, B. T., Wang, Y., Darrow, W. T., & Denmark, S. E. (2019). Prediction of higher-selectivity catalysts by computer-driven workflow and machine learning. *Science, 363*(6424), eaau5631. https://doi.org/10.1126/science.aau5631

Zahrt, A. F., Rose, B. T., Darrow, W. T., Henle, J. J., & Denmark, S. E. (2021). Computational methods for training set selection and error assessment applied to catalyst design. *Reaction Chemistry & Engineering, 6*(4), 694–708. https://doi.org/10.1039/D1RE00013F

Zhu, J., Wen, C., Zhu, J., Zhang, H., & Wang, X. (2020). A polynomial algorithm for best-subset selection problem. *PNAS, 117*(52), 33117–33123. https://doi.org/10.1073/pnas.2014241117

Zou, H., & Hastie, T. (2005). Regularization and variable selection via the elastic net. *JRSS-B, 67*(2), 301–320. https://doi.org/10.1111/j.1467-9868.2005.00503.x

Żurański, A. M., Wang, J. Y., Shields, B. J., & Doyle, A. G. (2022). Auto-QChem: An automated workflow for the generation and storage of DFT calculations for organic molecules. *Reaction Chemistry & Engineering, 7*(6), 1276–1284. https://doi.org/10.1039/D2RE00030J
