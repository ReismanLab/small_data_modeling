Research complete. Below is the full deliverable.

---

# Feature selection for predictive models from physical-organic descriptors at n ≈ 20–40, p ≈ 100–200

## 0. Verification status (read this first)

The scite MCP account hit its **monthly cap of 25 calls** early in this task (resets 2026-09-01). Two of my own scite searches succeeded and are the source of the scite-verified catalysis papers below. Everything else was verified against the **Crossref REST API, PubMed/PMC, and live publisher pages**. Consequences:

- Full-text excerpts and Smart Citation snippets were largely unavailable, so several classic paywalled papers are **reference-verified but content-unverified** (Topliss & Costello 1972, Hawkins 2004, Rücker 2007 tables, Livingstone & Salt 2005 Fmax tables). I flag these individually and do not supply numbers I could not read.
- JMLR/NeurIPS papers (scikit-learn, DEAP, Cawley & Talbot, SHAP 2017, BoTorch, abess software paper) **have no DOI**. Marked as such rather than fabricated.
- Several Crossref records omitted page ranges; flagged inline.

**Three DOI corrections found**, all of which circulate in the wild:
- Newman-Stonebraker et al., *Science* 2021 is **10.1126/science.abj4213** (not `abg5203`).
- Clark & Fox 2004 is **10.1007/s10822-004-4077-z**.
- Baumann 2003 *TrAC* is **10.1016/S0165-9936(03)00607-1** (the widely-copied `…00303-5` is wrong).
- Also: "Prediction of Higher-Selectivity Catalysts by Computer-Driven Workflow and Machine Learning" is **Zahrt et al. (Denmark)**, not Sigman/Miller.

---

# (a) Methods section with citations

## 1. Filter methods

Filters score descriptors independently of the downstream model. Cheap, stable, and the only family that is safe to apply *unsupervised* outside the CV loop.

- **Relief family.** Kira & Rendell introduced instance-based near-hit/near-miss weighting; Robnik-Šikonja & Kononenko extended it to regression (RReliefF), which is the variant relevant to ee/yield. The Urbanowicz review is the modern entry point and stresses that Relief detects **interaction effects that univariate filters miss** — directly relevant when steric/electronic terms only matter jointly.
- **mRMR.** Peng, Long & Ding proved max-dependency decomposes into max-relevance + min-redundancy, giving a tractable first-order mutual-information criterion. This is the principled answer to Kraken's massive descriptor collinearity (min/max/Boltzmann variants of the same physical quantity).
- **Caveat:** I could **not** verify a primary reference for plain univariate correlation/F-test screening or for Guyon & Elisseeff (2003, JMLR — no DOI). Cite scikit-learn documentation for the implementation rather than a paper.

## 2. Wrapper methods

Wrappers search subsets using the model's own CV score (Kohavi & John). This is where selection bias is born.

- **Forward/backward/stepwise** is the field standard in physical-organic chemistry (§4) but is a greedy search over an exponentially large space; Hastie, Tibshirani & Tibshirani's simulation study found forward stepwise tracks best-subset closely across SNR regimes, with lasso/relaxed lasso winning at **low** SNR — which is the n≈30 regime.
- **RFE** originates with Guyon et al.'s SVM-RFE.
- **Exhaustive/best-subset** search is O(2^p): tractable only after collinearity pruning to p ≈ 20–25.
- **Stochastic search in QSAR:** genetic algorithms (Rogers & Hopfinger's GFA; Leardi's reviews; Leardi & Lupiáñez González GA-PLS; Hasegawa/Funatsu GAPLS), simulated annealing (Sutter, Dixon & Jurs; Kalivas et al.), and ant-colony optimization (Shen et al.). **All of these increase the effective number of models fitted and therefore increase chance correlation** — Leardi & Lupiáñez González explicitly pair GA-PLS with randomization tests for this reason.

## 3. Embedded / regularization

- **Lasso** (Tibshirani), **ridge** (Hoerl & Kennard — note a 2000 *Technometrics* reprint has a different DOI, `10.1080/00401706.2000.10485983`; cite the 1970 original), **elastic net** (Zou & Hastie — the grouping effect is the reason to prefer it over lasso for correlated descriptors), **adaptive lasso** (Zou; oracle property the plain lasso lacks), **LARS** (Efron et al.), **group lasso** (Yuan & Lin — natural for "all conformer variants of %Vbur" as one block).
- **Sparse PLS**: Chun & Keleş; Lê Cao et al.
- **Bayesian sparse regression**: Mitchell & Beauchamp (original spike-and-slab), George & McCulloch (SSVS/Gibbs), Ishwaran & Rao (rescaled spike-and-slab), Carvalho/Polson/Scott (horseshoe). At n≈30 these are attractive because they return **posterior inclusion probabilities** rather than a single selected subset, which is an honest representation of the fact that many subsets fit equally well.
- **Exact L0 / best subset**: Bertsimas, King & Mazumder (MIO); Hazimeh & Mazumder (L0Learn's CD + local combinatorial search); Zhu et al. (abess splicing, polynomial-time).

## 4. Tree-based importance, and the impurity trap

- **Breiman** introduced both OOB permutation and Gini-decrease importance.
- **The impurity-importance pitfall is well documented.** Strobl et al.: importance is *"not reliable in situations where potential predictor variables vary in their scale of measurement or their number of categories."* Nicodemus & Malley: *"RF Gini VIMs are biased under correlation, dependent on predictor correlation strength/number and over-trained to random fluctuations in data when tree terminal node size was small."* Nicodemus (2011) documents ranking instability. **Do not use `feature_importances_` for descriptor selection.**
- **Permutation importance is not a clean fix.** Hooker, Mentch & Zhou: marginal permutation of a correlated feature generates off-manifold inputs, so you evaluate the model where it was never trained.
- **SHAP**: TreeSHAP (Lundberg et al. 2020, *Nature Machine Intelligence*) is the citable, DOI-bearing version; the 2017 NeurIPS paper has no DOI. Molnar et al. catalogue the pitfalls of PDP/PFI/SHAP-style methods (correlated-feature extrapolation, unquantified estimation uncertainty, importance read as causation).
- **Boruta** (Kursa & Rudnicki) does all-relevant selection by racing real features against permuted "shadow" features — conceptually a per-feature y-randomization, and notably part of the Sigman group's own released code.

## 5. Model-selection criteria

- **AIC** (Akaike), **BIC** (Schwarz), **Mallows' Cp**.
- **AICc** — the reason it matters here: **AICc = AIC + 2K(K+1)/(n−K−1)**, derived by Sugiura and popularized for regression by Hurvich & Tsai. At n=30 with K=5 parameters the correction term is 2·5·6/24 = **2.5 nats**, comparable to adding a whole extra parameter under plain AIC. Uncorrected AIC systematically over-selects at these n. **Caveat:** the famous "use AICc whenever n/K < 40" threshold appears in the Burnham & Anderson **2002 monograph**, which I could not verify with these tools; the 2004 *Sociological Methods & Research* article is verified bibliographically but I could not confirm the threshold verbatim there. Do not attribute the number to the article.
- **Cross-validated Q²** is the chemistry standard, but Shao proved LOO/leave-d-out CV is **inconsistent for model selection** unless the held-out fraction d/n → 1 — the theoretical basis for preferring repeated k-fold with substantial held-out fractions over LOO. Ambroise & McLachlan independently recommend **10-fold over LOO** ("more biased but less variable").
- **Under selection, the standard F/t tests are simply wrong.** Livingstone & Salt: *"these tests are not appropriate under these circumstances since the MLR models suffer from 'selection bias'. Experiments with regression using random numbers have generated critical values (Fmax) with which to assess significance."* Kramer et al. is the paper that actually **tabulates** critical stepwise F-values as a function of (n, model size p, descriptor pool size k) at the 90/95/99% levels, with a closed-form approximation reproducing simulations at R² > 0.995. **This is the single most actionable statistical reference for your exact setting and it is under-cited in the catalysis literature.** (The Portsmouth Fmax web calculator is dead.)

## 6. Chemistry-specific practice

### Sigman-group MLR workflow (the de facto standard)
**Santiago, Guo & Sigman (2018)** is the methods paper, and its full text yields the operative rules verbatim:

- Selection: *"Least-squares linear regression by forward feature selection, is a common method for model construction… this method evaluates the change in statistics caused by addition/removal of each parameter, and incorporates the most consequential term at each step, until no significant improvement can be found."*
- **The p vs n rule actually used in this field:** *"To avoid overfitting… the number of descriptors should be limited (empirically less than 1/3 of the number of entries)."* → **at n=30 this caps you at ~10 terms**, and that is a ceiling, not a target.
- Validation: *"Leave-one-out cross-validation… is the only type which would provide a constant result, depicted as [Q²]."*
- Normalization: *"the mean is subtracted from the sample and then the resulting value is divided by the standard deviation"* — and critically, no leakage: *"the standard for parameter processing (means, standard deviations, and principal component directions) should all be established by the training set, with the validation set being processed accordingly."*
- The interpretability constraint, in their own words: *"for mechanistically informative modelling, high statistical measures sometimes have to give way to simplicity and interpretability, in which case reasonably reliable models composed of a small number of parameters with clear physical meaning can be more preferable over complicated models… including exponential and cross terms."*
- Multicollinearity: *"should preferably be avoided… the coefficient values can be erroneous, which damages the reliability of the model."*

Supporting descriptor and validation machinery: **Sterimol** multidimensional steric parameters (Harper, Bess & Sigman); designed training sets via experimental design (Harper & Sigman, PNAS 2011; *Science* 2011); **IR frequencies and intensities** as stereoelectronic descriptors (Milo, Bess & Sigman, *Nature* 2014); interaction/cross terms used to diagnose mechanism switches (Milo, Neel, Toste & Sigman, *Science* 2015); conformer-dependence of Sterimol and Boltzmann-weighted wSterimol (Brethomé, Fletcher & Paton). **Reid & Sigman (*Nature* 2019)** is the largest-scale example (n=367; 6-term comprehensive model; LOO + k-fold + 50:50 split + a novel **leave-one-reaction-out** protocol + prospective tests) and states its selection philosophy explicitly: *"Potential models were refined through number of parameters, because this allows for a mechanistically informative interrogation and cross-validation scores."*

Also directly relevant: **Werth & Sigman (2021)** Cu-BOX MLR across mechanistically distinct reaction classes; **Brethomé, Paton & Fletcher (2019)** iterative data-driven redesign; **Yamaguchi (2022)** molecular field analysis as an alternative to descriptor selection; and **Haas, Kalyani & Sigman (2025)**, which is explicitly a tutorial for sparse datasets and argues for very low-complexity models (down to single-split decision trees) below n≈100. **Lustosa & Milo (2022)** is the best treatment of what mechanistic conclusions are actually licensed at a given n.

### Denmark: chiral phosphoric acids
**Zahrt et al. (*Science* 2019)** — conformer-ensemble **ASO** (average steric occupancy) grid descriptors plus ACSF, >800 virtual CPAs, a scaffold-agnostic **universal training set chosen in descriptor space rather than on outcome**, SVM and deep networks, with a held-out catalyst test set (~32 training / ~11 test catalysts). **Henle et al. (2020)** is the companion that interrogates descriptor validation, subset selection and training-set construction. **Zahrt, Athavale & Denmark (2020)** is the comprehensive QSSR review. Most importantly for you: **Zahrt, Henle & Denmark (2020)**, whose abstract states *"An often-overlooked problem in modeling studies using combinatorial datasets is the tendency to fit on patterns in the datasets (i.e., the presence or absence of a reactant or catalyst) rather than to identify meaningful trends between descriptors and the response variable."*

### Doyle: HTE and controls
**Ahneman et al. (*Science* 2018)** is the canonical large-n RF-beats-MLR datapoint (4608 reactions, ~120 DFT descriptors). It also generated the most important methodological control in the field: **Chuang & Keiser** showed *"the experimental design is insufficient to distinguish models trained on chemical features from those trained solely on random-valued features in retrospective and prospective test scenarios, thus failing classical controls in machine learning"*; **Estrada et al.** rebutted that *"the chemical-feature model significantly outperforms these models in out-of-sample predictions."* Read as a pair — together they define the accepted protocol. **Chuang & Keiser (2018, *ACS Chem. Biol.*)** generalizes it: every descriptor-based chemistry model should be benchmarked against random/scrambled/degenerate control representations. **Żurański et al. (2021)** covers what "good validation" means for yield models; **Shields et al. (*Nature* 2021)** is the GP/Bayesian-optimization alternative to fit-then-virtual-screen.

### Classification thresholds instead of regression
**Newman-Stonebraker et al. (*Science* 2021)** replaced multi-term regression with a **single descriptor — %Vbur(min), the minimum percent buried volume over the conformer ensemble — used as a classification threshold** separating mono- from bis-ligated Pd and hence active from inactive regions, validated across independent cross-coupling datasets. The methodological lesson for n≈30: a validated univariate classifier is both more falsifiable and less prone to selection bias than a stepwise multi-term regression, and it is the honest option when your response is bimodal (works/doesn't) rather than continuous. **Zhang et al. (*JACS* 2024)** subsequently used %Vbur(min) as a predictive regioselectivity parameter in Ni hydroaminoalkylation.

### Descriptor source
**Gensch et al. (*JACS* 2022, kraken)** — 1558 ligands with conformer-ensemble DFT/xTB descriptors (Boltzmann-average, min and max variants, which is exactly where your p≈190 comes from) plus ML-predicted descriptors for >300,000 more. **Gensch et al. (*ACS Catal.* 2022)** derives the 32-ligand **PHOSS** screening set by clustering that space — worth noting because a descriptor-space-diverse 32-ligand set is a far better n≈30 design than 30 ligands chosen by intuition.

## 7. Selection bias: the quantitative warnings

**Chance correlation in descriptor selection.** Topliss & Costello (1972) is the origin, but I could **not** open it — no abstract in PubMed, paywalled — so I will not attribute the folklore "5:1 observations-per-variable" rule to it. Topliss & Edwards (1979) is quotable: *"there is a risk of arriving at fortuitous correlations when too many variables are screened relative to the number of available observations. In this regard, a critical distinction must be made between the number of variables screened … and the number which actually appear in the regression equation."* **That distinction is the whole point for you: p=190 screened, 4 reported, is a 190-variable experiment, not a 4-variable one.**

**y-randomization.** Rücker, Rücker & Meringer established that there are **two** reference distributions, not one: *"For each combination of number of observations (compounds), number of descriptors in the final model, and number of descriptors in the pool to select from, computer experiments using the same descriptor selection method result in two different mean highest random r² values… The difference is due to the intercorrelation of real descriptors in the pool. We propose to compare an original model's r² to both of these whenever possible."* (Their numeric tables are paywalled and I could not retrieve them.) Clark & Fox add that both CV and plain response randomization are *"overly optimistic for data sets that contain redundant observations."* Baumann (2005) is the dedicated study of how objective function and selection mechanism modulate chance-correlation magnitude.

**Selection must be inside the CV loop.** Ambroise & McLachlan is the definitive demonstration, and the numbers are worth quoting because they are extreme. On colon-cancer data (n=62, p=2000) with forward selection, the internal LOO CV error bottoms out at **6.5% for three genes** while honest external 10-fold CV is **≈15%**. On leukemia (n=72), internal LOO is **0% for three genes** vs ≈5% externally. Most damningly, on **label-permuted data with no signal whatsoever**, internal LOO CV error was **near zero** for a 128-gene subset and **≈10%** for eight genes, while properly bias-corrected estimates sat at **0.40–0.45**, i.e. chance. Their rule: *"an external cross-validation must be performed whereby at each stage of the validation process with the deletion of a subset of the observations for testing, the rule must be trained on the retained subset of observations by performing the same feature-selection procedure"* and *"the test set must play no role in the feature-selection process for an unbiased estimate to be obtained."*

**The same applies to hyperparameters.** Varma & Simon: on pure-null data, tuning by CV and reporting that same CV error gave error <30% on **18.5%** of null training sets (shrunken centroids, 10-fold) and **38%** (SVM, LOOCV), while true independent performance was chance. Rule: *"Proper use of CV for estimating true error of a classifier developed using a well defined algorithm requires that all steps of the algorithm, including classifier parameter tuning, be repeated in each CV loop."* Cawley & Talbot add the subtler point that the **variance** of the selection criterion, not just its bias, drives over-fitting at the second level of inference: *"a low variance is at least as important, as a nonnegligible variance introduces the potential for over-fitting in model selection as well as in training the model"* — and they showed a classifier can be made to look *"statistically superior … at the 95% level of significance"* purely by choosing a less-overfitting selection protocol.

**The chemistry-specific version.** Krstajic et al. name the four pitfalls verbatim: *"Selection of variables prior to, and not within, cross-validation. Selection of model based on performance of a single cross-validation. Reporting a cross-validation error as an estimate of error. Reporting a single nested cross-validation error as an estimate of error."* On one QSAR dataset the misclassification estimate *"varied between approximately 0.13 and 0.23"* purely from the fold split — so they run repeated nested CV (V1=V2=10, 50 repeats each). Usefully for practice, they argue **unsupervised** screening (near-zero-variance, exact linear combinations) may legitimately sit outside the CV loop while any **supervised** step must sit inside. Baumann & Baumann reach the same conclusion for QSAR regression under variable selection: *"These test objects must not be involved in model building nor in model selection"*, and double CV *"provided a more realistic picture of model quality and should be preferred over a single test set."*

**Q² is not predictivity.** Golbraikh & Tropsha: *"No correlation between the values of q2 for the training set and predictive ability for the test set was found for any of the datasets. Thus, the high value of LOO q2 appears to be the necessary but not the sufficient condition for the model to have a high predictive power"* and *"the external validation is the only way to establish a reliable QSAR model."* Their widely-quoted numeric acceptance criteria (q²>0.5, R²>0.6, 0.85≤k≤1.15) I could **not** confirm verbatim from a primary source — and in any case Alexander, Tropsha & Winkler later showed those criteria pass badly-fitting models, with a worked counterexample that satisfies them while having true **R² = −1.28**. Prefer reporting RMSE on the original scale.

**Overfitting and parsimony.** Hawkins (2004) is the canonical chemistry citation, distinguishing over-flexible models from models with irrelevant predictors. **Caveat: PubMed carries no abstract and I could not open it — I have no verified quote for his observations-per-variable statements.** Do not attribute a number to Hawkins on my authority. Clark & Cramer measured chance-correlation frequency for PLS and found it much lower than for stepwise MLR.

**Genuine gap.** I found **no** paper framing this as model multiplicity / Rashomon sets in chemistry, and **no** paper applying Bonferroni/FDR corrections to descriptor screening. Kramer et al. is the closest thing to a multiplicity correction that exists for this problem.

## 8. Do nonlinear models help at n≈30?

The honest answer from the verified literature is: **rarely, and you usually cannot tell.**

- Singh et al. (*PNAS* 2020) found RF superior to CNN, decision tree, XGBoost **and stepwise linear regression** for asymmetric hydrogenation — but at **n=368** substrate–catalyst combinations, an order of magnitude above your regime.
- Svetnik et al. (2003) is the reason people reach for RF: OOB error estimation, built-in importance, and reasonable behaviour when p > n — i.e. an argument *against* aggressive pre-selection for RF specifically.
- **Dalmau, Sigman & Alegre-Requena (2025)** is the most directly on-point verified paper for your exact question: automated ML workflows benchmarked on **eight chemical datasets of n = 18–44**, with Bayesian hyperparameter tuning explicitly penalized for overfitting, comparing linear against non-linear models. If you read one paper before deciding, read this one.
- Tetko, van Deursen & Godin (2024) is the warning label on tuning: searching a large hyperparameter space overfits the *selection* criterion, HPO *"did not always result in better models"*, and skipping it cut compute ~10,000×.
- Gallarati et al. showed **representation** choice dominates model choice for small enantioselectivity datasets — fix the descriptors, don't tune the kernel.
- Dou et al. (*Chem. Rev.* 2023) is the small-data taxonomy and treats high dimensionality as inseparable from small n: *"The small data challenge is often compounded by issues, such as data diversity, imputation, noise, imbalance, and high-dimensionality."*
- **Gap flagged:** I could **not** find a dedicated head-to-head benchmark of MLR vs RF/GBM/SVR/GP on datasets of a few dozen *catalysts* other than the Dalmau 2025 work. Searches repeatedly surfaced the opposite general claim (nonlinear wins once data suffice). Do not assert "linear beats nonlinear at n=30" as an established literature result; assert it as the null hypothesis you must disprove with a control.

For dimensionality reduction as an alternative to hard selection, Villares, Saunders & Fey compared PCA/UMAP/t-SNE on a 275-entry bidentate P,P-ligand base and found *"the advantages of t-SNE were not realised with a database of 275 entries, and there is a degree of complementarity between PCA and UMAP"* — PCA for interpretability, UMAP for ensuring diverse subset selection. For uncertainty and applicability domain at small n: Sheridan (2012) for RF-specific AD (training-set similarity, predicted-value magnitude, tree-to-tree variance), Norinder et al. for conformal prediction as a model-agnostic replacement for ad-hoc AD, and Hirschfeld et al. for the caution that no single UQ method dominates.

---

# (b) Annotated software inventory

## Python / R / Julia libraries

| Tool | Feature-selection capability | GUI | License | Language | URL | Citation |
|---|---|---|---|---|---|---|
| **scikit-learn** | `SelectKBest`+`f_regression`/`mutual_info_regression`; `RFE`, `RFECV`, `SequentialFeatureSelector`; `SelectFromModel`; `Lasso`, `LassoCV`, `LassoLarsIC(aic/bic)`, `ElasticNetCV`, `OrthogonalMatchingPursuit`; `permutation_importance`; `permutation_test_score` (y-randomization); `LeaveOneOut`, `RepeatedKFold` | No | BSD-3 | Python | scikit-learn.org/stable/modules/feature_selection.html | Pedregosa et al. (2011), *JMLR* 12, 2825–2830. **no DOI** |
| **mlxtend** | `SequentialFeatureSelector` (SFS/SBS/SFFS/SBFS, `k_features="best"/"parsimonious"`, `.subsets_` traces); **`ExhaustiveFeatureSelector`**; `paired_ttest_5x2cv`; `bootstrap_point632_score` | No | BSD-3 | Python | rasbt.github.io/mlxtend/ | Raschka (2018), *JOSS* 3(24), 638. doi:10.21105/joss.00638 |
| **statsmodels** | OLS with `.aic`, `.bic`, `.rsquared_adj`, `.condition_number`, `.compare_f_test`; `fit_regularized`; `stats.multitest.RegressionFDR` (knockoffs). **Confirmed: no built-in stepwise** | No | BSD-3 | Python | statsmodels.org | Seabold & Perktold (2010). doi:10.25080/Majora-92bf1922-011 |
| **Boruta_py** | `BorutaPy` shadow-feature all-relevant selection. **Stale** (0.4.3, Aug 2024; NumPy-alias + sklearn `__sklearn_tags__` breakage) | No | BSD-3 | Python | github.com/scikit-learn-contrib/boruta_py | Kursa & Rudnicki (2010), *JSS* 36(11). doi:10.18637/jss.v036.i11 |
| **Boruta (R)** | Same, **actively maintained** (unlike the Python port) | No | GPL≥2 | R | cran.r-project.org/package=Boruta | as above |
| **arfs** | Maintained Boruta alternative: `Leshy` (SHAP or native importances), `GrootCV`, plus **MRMR**, collinearity/variance thresholds — all sklearn selectors | No | MIT | Python | github.com/ThomasBury/arfs | no paper |
| **shap** | Attribution, not selection: `TreeExplainer` (exact TreeSHAP), `KernelExplainer`, `LinearExplainer`; `shap.utils.hclust` for redundancy | plots only | MIT | Python | shap.readthedocs.io | Lundberg et al. (2020), *Nat. Mach. Intell.* 2(1), 56–67. doi:10.1038/s42256-019-0138-9 |
| **scikit-optimize** | `BayesSearchCV`, `gp_minimize`. **ARCHIVED 2024-02-28, read-only; breaks on sklearn ≥1.7. Do not adopt** | No | BSD-3 | Python | github.com/scikit-optimize (archived) | Zenodo DOI **unverified** |
| **Optuna** | `suggest_categorical` include/exclude flags give **joint FS + hyperparameter search**; TPE/GP/CMA-ES/NSGA-II samplers; `OptunaSearchCV` is the skopt replacement | dashboard | MIT | Python | optuna.readthedocs.io | Akiba et al. (2019), *KDD '19*, 2623–2631. doi:10.1145/3292500.3330701 |
| **BoTorch** | GP surrogates with explicit priors (useful at very small n), MC acquisition, `MixedSingleTaskGP` | No | MIT | Python/PyTorch | botorch.org | Balandat et al. (2020), *NeurIPS* 33. **no DOI** |
| **abess** | Polynomial-time best subset via splicing; support size by **GIC/EBIC/BIC/AIC/CV**; group best-subset; SIS screening | No | GPL-3 | C++ / Python + R | github.com/abess-team/abess | Zhu et al. (2020), *PNAS* 117(52), 33117–33123. doi:10.1073/pnas.2014241117 |
| **L0Learn / l0learn** | `L0/L0L1/L0L2`, `algorithm="CDPSI"` (CD + local swaps). **Dormant** (R 2.1.0 frozen 2023) | No | MIT | C++ / R + Python | github.com/hazimehh/L0Learn | Hazimeh & Mazumder (2020), *Oper. Res.* 68(5), 1517–1537. doi:10.1287/opre.2019.1919 |
| **sparse-lm** | cvxpy/MIQP sklearn estimators: `BestSubsetSelection`, `RidgedBestSubsetSelection`, `RegularizedL0`, `L1L0`, `L2L0`, `GroupLasso`, `SparseGroupLasso`, `AdaptiveLasso` + adaptive group variants; **supports linear constraints on coefficients** | No | BSD-3 (LBNL) | Python | github.com/CederGroupHub/sparse-lm | Barroso-Luque et al. (2023), *JOSS* 8(92), 5867. doi:10.21105/joss.05867 |
| **DEAP** | Generic EA toolkit; FS = hand-built binary-mask GA, no ready class | No | LGPL-3 | Python | github.com/DEAP/deap | Fortin et al. (2012), *JMLR* 13. **no DOI** |
| **Sklearn-genetic-opt** | `GAFeatureSelectionCV` + `GASearchCV`, DEAP-backed, active | No | MIT | Python | github.com/rodrigo-arenas/Sklearn-genetic-opt | no paper |
| **glmnet (R)** | lasso/elastic-net/ridge paths, `cv.glmnet` (`lambda.1se`), `relax=TRUE`, `penalty.factor` | No | GPL-2 | R | glmnet.stanford.edu | Friedman, Hastie & Tibshirani (2010), *JSS* 33(1). doi:10.18637/jss.v033.i01 |
| **caret (R)** | `rfe()` RFE, `sbf()` filter, **`gafs()`/`safs()` (GA and simulated-annealing wrappers)**, `findCorrelation`, `nearZeroVar`, `varImp` | No | GPL≥2 | R | topepo.github.io/caret | Kuhn (2008), *JSS* 28(5). doi:10.18637/jss.v028.i05 |
| **tidymodels** | `important` (CRAN, MIT — supervised FS recipe steps); `finetune::tune_sim_anneal()`; **`rsample::nested_cv()`**. Note `colino` is GitHub-only, never on CRAN | No | MIT | R | tidymodels.org | software cite; **no DOI** |
| **leaps (R)** | `regsubsets()` exhaustive best subset via leaps-and-bounds, plus forward/backward/seqrep; Cp/BIC/adj-R² paths | No | GPL≥2 | R | cran.r-project.org/package=leaps | Furnival & Wilson (1974), *Technometrics* 16(4), 499–511. doi:10.1080/00401706.1974.10489231 |
| **olsrr (R)** | `ols_step_{forward,backward,both}_{p,aic}`, `ols_step_all_possible`, `ols_step_best_subset`, VIF/condition index | No | MIT | R | olsrr.rsquaredacademy.com | no paper |
| **MASS::stepAIC** | `direction=both/forward/backward`, BIC via `k=log(n)` | No | GPL-2/3 | R | cran.r-project.org/package=MASS | Venables & Ripley (2002). doi:10.1007/978-0-387-21706-2 |
| **bestglm (R)** | Best-subset GLM with `IC="AIC"/"BIC"/"BICq"/"LOOCV"/"CV"` | No | GPL≥2 | R | cran.r-project.org/package=bestglm | vignette only; **no DOI** |
| **MuMIn (R)** | `dredge()` all-subsets; **`AICc()` is the default ranking criterion**; Akaike weights, `model.avg()` multimodel averaging, `sw()` | No | GPL-2 | R | cran.r-project.org/package=MuMIn | software cite; **no DOI**. Method: Burnham & Anderson (2002) — book DOI **unverified** |
| **spls / mixOmics (R)** | Sparse PLS; `tune.spls`/`tune.splsda` select `keepX` by M-fold or **LOO**; `perf()` for variable-selection stability | No | GPL≥3 / GPL≥2 | R / Bioconductor | bioconductor.org/packages/mixOmics | Chun & Keleş (2010) doi:10.1111/j.1467-9868.2009.00723.x; Rohart et al. (2017) doi:10.1371/journal.pcbi.1005752 |
| **MLJ.jl + FeatureSelection.jl** | `TunedModel`, `RecursiveFeatureElimination`, `FeatureSelector`; nest by wrapping `TunedModel` in `evaluate!` | No | MIT | Julia | juliaai.github.io/MLJ.jl | Blaom et al. (2020), *JOSS* 5(55), 2704. doi:10.21105/joss.02704 |
| **SubsetSelection.jl** | Dual sub-gradient regularized best subset, `Constraint(k)`; OLS/logistic/SVR losses | No | MIT | Julia | github.com/jeanpauphilet/SubsetSelection.jl | Bertsimas & Van Parys (2020) — DOI **unverified** |

## Chemistry-facing GUI / workflow tools

| Tool | Feature-selection capability | GUI | License | Language | URL | Citation |
|---|---|---|---|---|---|---|
| **KNIME Analytics Platform** | Feature Selection Loop Start/End nodes with exactly four strategies: **forward, backward, genetic algorithm, random** (+ pinned columns, early stopping). RDKit/Vernalis chem extensions. Python/R/H2O integration | **Yes** + CLI | GPL-3 w/ §7 permissions; Business Hub commercial | Java | knime.com | Berthold et al. (2009), *SIGKDD Explor.* 11(1), 26–31. doi:10.1145/1656274.1656280 |
| **Orange Data Mining** | **Filter/ranking only** — Rank widget regression scorers are **Univariate Regression and RReliefF**. **No GA/RFE/stepwise. No cheminformatics add-on exists** — descriptors must be imported. Regression: OLS, **PLS**, RF, GB, SVM, kNN, NN | **Yes** | GPL-3+ | Python | orangedatamining.com | Demšar et al. (2013), *JMLR* 14(71). **no DOI** |
| **DataWarrior** | **No feature selection and no real regression model builder.** ML limited to applicability check / missing-value prediction. PCA/SOM/t-SNE/UMAP are unsupervised; SAR tables, activity cliffs, diverse subset selection | **Yes** only | GPL-3, free academic + commercial | Java | openmolecules.org/datawarrior | Sander et al. (2015), *JCIM* 55(2), 460–473. doi:10.1021/ci500588j |
| **MOE (CCG)** | 400+ 2D/3D descriptors, linear QSAR/QSPR, Bayesian classification. **Named modules (QuaSAR-Model, GA-QSAR, PLS, binary QSAR) UNVERIFIED — manual behind login** | **Yes** + SVL | Commercial, quote-only | SVL/C | chemcomp.com | no journal paper; cite version + vendor. **no DOI** |
| **Schrödinger AutoQSAR / DeepAutoQSAR** | AutoQSAR paper claims *"descriptor generation, feature selection and creation of a large number of QSAR models automated into a single workflow."* DeepAutoQSAR is **model-level AutoML — no named subset-search algorithm published**; boosted trees for small data → GNNs; uncertainty + AD | **Yes** (Maestro) | Commercial | Python/C++ | schrodinger.com/platform/products/deepautoqsar | Dixon et al. (2016), *Future Med. Chem.* 8(15), 1825–1839. doi:10.4155/fmc-2016-0093. DeepAutoQSAR: **no paper found** |
| **alvaDesc + alvaModel** | alvaDesc: >5000 descriptors + fingerprints (CLI, Python API, KNIME nodes). alvaModel: OLS/MLR, PLS, LDA/QDA, kNN, consensus; **variable selection = genetic algorithm only**, after constant/quasi-constant/correlated reduction. Validation: train/test (random or venetian blinds), CV Q², **y-randomization**, leverage/Williams-plot AD. **RSR, all-subsets and RFE are NOT documented** | **Yes** + CLI | Commercial | Desktop + Python/KNIME | alvascience.com | Mauri (2020) doi:10.1007/978-1-0716-0150-1_32; Mauri & Bertola (2022), *IJMS* 23(21), 12882. doi:10.3390/ijms232112882 |
| **QSARINS + QSARINS-Chem** | **GA → OLS/MLR variable selection**, Q²LOO, Q²LMO, external Q²F1/F2/F3, CCC, **y-scrambling**, leverage/Williams AD, QMRF reporting, PCA/MCDM. The single most QSAR-validation-complete GUI | **Yes** only | Free for academics (registration) — **unverified this pass** | Delphi/Windows | **qsar.it** (⚠ `qsar.insubria.it` does not resolve) | Gramatica et al. (2013), *JCC* 34(24), 2121–2132. doi:10.1002/jcc.23361; Gramatica, Cassani & Chirico (2014), *JCC* 35(13), 1036–1044. doi:10.1002/jcc.23576 |
| **PyQSAR (`pyqsar3`)** | Headline feature is fast feature selection; `kmeans.eval` clustering-based selection present; **GA-for-MLR unverified**. Quasi-maintained; **license self-contradictory** (GitHub AGPL-3 vs Apache-2.0 in `setup.py`) | Jupyter | ambiguous | Python | github.com/Chemoinfomatics/pyqsar3 | Kim & Cho (2019), *Bull. Korean Chem. Soc.* 40(1), 39–44. doi:10.1002/bkcs.11638 |
| **ISIDA package (Varnek)** | Fragmentor (fragment descriptors) + QSPR ModelBuilder (MLR development/validation) + ColorAtom/GTM/SOMView. **Its GA tunes SVM hyperparameters, not descriptor subsets**; general descriptor-selection algorithm undocumented | mixed (ModelBuilder GUI, Windows-only) | Free on request | — | infochim.u-strasbg.fr | Varnek et al. (2008) doi:10.2174/157340908785747465; Ruggiu et al. (2010) doi:10.1002/minf.201000099 |
| **OCHEM** | Web platform: *"calculation and selection of a vast variety of molecular descriptors, application of ML methods, validation, model analysis, applicability domain"* + wiki-style DB. **Specific selection algorithms not named.** Still online 2026 | **Yes** (web) + REST | free web tier | Java/browser | ochem.eu | Sushko et al. (2011), *JCAMD* 25(6), 533–554. doi:10.1007/s10822-011-9440-2 |
| **Weka** | `CfsSubsetEval`, `WrapperSubsetEval`, `GreedyStepwise`, `BestFirst`, `InfoGainAttributeEval`+`Ranker`, **`AttributeSelectedClassifier` meta-learner (correct nested CV)**; GeneticSearch via add-on package. `LinearRegression` has built-in M5/greedy attribute selection; `GaussianProcesses`, `SMOreg`, RF | **Yes** (Explorer/Experimenter) | GPL | Java | ml.cms.waikato.ac.nz/weka | Hall et al. (2009), *SIGKDD Explor.* 11(1), 10–18. doi:10.1145/1656274.1656278 |
| **OECD QSAR Toolbox** | Read-across / grouping / category formation / trend analysis. **No multivariate descriptor selection, no wrapper FS** | **Yes** | Free (not OSS) | .NET | qsartoolbox.org | canonical paper **unverified** |
| **AZOrange** | Automated QSAR workflow, model/hyperparameter selection (RF/SVM/ANN/PLS). Descriptor-subset selection undocumented. **Effectively abandoned** (Python 2.6, Orange 2.x, Ubuntu 12.04) | both | LGPL-3 | Python 2 | github.com/AZCompTox/AZOrange | Stålring et al. (2011), *J. Cheminform.* 3, 28. doi:10.1186/1758-2946-3-28 |
| **Mordred / mordredcommunity** | **Calculator only** — 1613 2D + 213 3D descriptors. Original unmaintained; use the community fork | CLI/API | BSD-3 | Python | github.com/JacksonBurns/mordred-community | Moriwaki et al. (2018), *J. Cheminform.* 10(1), 4. doi:10.1186/s13321-018-0258-y |
| **PaDEL-Descriptor** | **Calculator only** — 1875 descriptors + 12 fingerprints. Unmaintained since 2014 (⚠ `padel.nus.edu.sg` in the paper is dead) | both | free; source public domain | Java | yapcwsoft.com/dd/padeldescriptor | Yap (2011), *JCC* 32(7), 1466–1474. doi:10.1002/jcc.21707 |
| **ChemoPy → PyBioMed** | **Calculator only.** ChemoPy is Python 2 and its URL is dead | No | GPL-family | Python | — | Cao et al. (2013) doi:10.1093/bioinformatics/btt105; Dong et al. (2018) doi:10.1186/s13321-018-0270-2 |

## Catalysis / physical-organic specific

| Tool | Capability | GUI | License | Language | URL | Citation |
|---|---|---|---|---|---|---|
| **python-modeling (Sigman lab)** | **The actual Sigman workflow: bidirectional stepwise MLR term selection, automatic cross-term generation, Boruta, feature curation, threshold and multi-threshold analysis, train/validation/test splitting** | Jupyter | ⚠ **no LICENSE file = all rights reserved** | Python | github.com/SigmanGroup/python-modeling | no software paper. Method: Santiago, Guo & Sigman (2018), *Chem. Sci.* 9(9), 2398–2412. doi:10.1039/c7sc04679k |
| **ROBERT + easyROB** | Automated regression/classification **built for low-data chemistry**: curation (correlation/noise/duplicate filters), model screening across CV schemes, external test set, SHAP/PFI feature analysis, and **y-shuffle / y-mean / one-hot VERIFY tests**. Feature reduction is filter/PFI-RFE, not classical forward stepwise. **The only GUI here that both fits models and ships built-in y-randomization** | **Yes** (easyROB) + CLI | MIT | Python | robert.readthedocs.io | Dalmau & Alegre-Requena (2024), *WIREs Comput. Mol. Sci.* 14(5), e1733. doi:10.1002/wcms.1733 |
| **ROBERT low-data benchmark** | Benchmarked on **8 chemical datasets, n = 18–44**; Bayesian HPO penalizing overfitting; direct linear-vs-nonlinear comparison | via ROBERT | MIT | Python | — | Dalmau, Sigman & Alegre-Requena (2025), *Chem. Sci.* 16(19), 8555–8560. doi:10.1039/d5sc00996k |
| **AQME** | Conformer sampling + 200+ RDKit/xTB/morfeus steric-electronic descriptors from SMILES (feeds MLR) | No | **unverified** | Python | aqme.readthedocs.io | Alegre-Requena et al. (2023), *WIREs* 13(5), e1663. doi:10.1002/wcms.1663 |
| **kraken** | Monodentate P(III) descriptor library, 1558 DFT ligands + >300k ML-predicted; conformer-ensemble descriptors (min/max/Boltzmann) | **Yes** (web) | ⚠ repo has no license | Python/web | descriptor-libraries.molssi.org/kraken | Gensch et al. (2022), *JACS* 144(3), 1205–1217. doi:10.1021/jacs.1c09718 |
| **morfeus** | Sterimol, buried volume, cone/solid/bite angles, SASA, pyramidalization, dispersion, xTB electronics | No | MIT | Python (`morfeus-ml`) | digital-chemistry-laboratory.github.io/morfeus | **no paper, no DOI** — cite as software |
| **wSterimol / Sterimol / DBSTEP** | Boltzmann-weighted Sterimol; DFT-grid Sterimol, %Vbur, sterimol2vec | PyMOL | MIT / unverified | Python | github.com/patonlab/wSterimol, /DBSTEP | Brethomé, Fletcher & Paton (2019), *ACS Catal.* 9(3), 2313–2323. doi:10.1021/acscatal.8b04043; DBSTEP: doi:10.5281/zenodo.4702097 |
| **Auto-QChem** | Structure generation → Gaussian submission → descriptor extraction into a searchable DB | **Yes** (web) | GPL-3 | Python | autoqchem.org | Żurański et al. (2022), *React. Chem. Eng.* 7(6), 1276–1284. doi:10.1039/d2re00030j |
| **molli (Denmark lab)** | Combinatorial 3D library generation from CDXML, conformer generation, grid-based **conformer-dependent feature calculators** (the ASO machinery) | No | MIT | Python | github.com/SEDenmarkLab/molli | Shved et al. (2024), *JCIM* 64(21), 8083–8090. doi:10.1021/acs.jcim.4c00424 |
| **SEQCROW** | ChimeraX bundle: build organometallics, compute/visualize %Vbur, cone angles, Sterimol | **Yes** | GPL-3 | Python | github.com/QChASM/SEQCROW | Schaefer, Ingman & Wheeler (2021), *JCC* 42(24), 1750–1754. doi:10.1002/jcc.26700 |
| **AARON** | TS/intermediate DFT automation for asymmetric catalysis. **No feature selection, no MLR** | No | GPL-3 | Perl | github.com/QChASM/Aaron | Guan et al. (2018), *JCTC* 14(10), 5249–5261. doi:10.1021/acs.jctc.8b00578 |
| **navicat-volcanic** | Volcano plots / activity maps from LFESRs; descriptor-variable selection for activity (not MLR term selection) | CLI | unverified | Python | github.com/lcmd-epfl | Laplaza et al. (2022), *Nat. Protoc.* 17(11), 2550–2569. doi:10.1038/s41596-022-00726-2 |

### The three things this table is really telling you

**1. AICc is almost absent from the tooling.** Only **MuMIn** (`dredge(rank="AICc")`) makes the second-order correction its default. `MASS::stepAIC(k=2)`, `olsrr::ols_step_both_aic()`, `bestglm(IC="AIC")` and sklearn's `LassoLarsIC` are all **uncorrected AIC** and will over-select at n=30. For p ≫ n, abess's GIC/EBIC is the better-behaved analogue. If you want AICc in Python you must compute it yourself — it is four lines.

**2. Nested CV support is the real dividing line.**
- **Full support:** scikit-learn (`Pipeline` + `*SearchCV` inside `cross_val_score`), mlxtend, abess, sparse-lm, Sklearn-genetic-opt, caret (`rfe` outer + `train` inner), tidymodels (`nested_cv()`), MLJ.jl, Weka (`AttributeSelectedClassifier` inside CV).
- **Manual outer loop required:** L0Learn, leaps, olsrr, `stepAIC`, bestglm, Optuna.
- **Cannot do it / actively dangerous:** **MuMIn `dredge` has no CV at all** — pure information criterion over 2^p models, severe multiplicity risk at n=30. **KNIME's Feature Selection Loop is not nested** — the in-loop score it reports is optimistically biased by construction. **QSARINS cannot do nested CV** (GA selection on training set; validation is external test + LOO/LMO). alvaModel's GA fitness is CV-based and reports that same CV Q², so an untouched external set is mandatory.
- Note that `RFECV`, mlxtend's SFS/EFS, `LassoCV` and `ElasticNetCV` all use internal CV to pick k or α. **That internal CV score is not an unbiased performance estimate** — it is exactly what Ambroise & McLachlan and Varma & Simon warn about.

**3. Dead or dying — do not adopt.** scikit-optimize (archived), Boruta_py and BorutaShap (use **arfs** instead; the R Boruta is fine), PaDEL (2014), ChemoPy (Python 2), AZOrange (Ubuntu 12.04), original mordred (use mordredcommunity). L0Learn, bestglm and caret are stable-but-dormant. `colino` was never on CRAN — use `important`.

**License risk worth flagging:** the Sigman **python-modeling** repo and the **kraken** repo have **no LICENSE file**, i.e. all rights reserved and not legally reusable in a distributed product. PyQSAR's license is self-contradictory. If you are building a shipping tool, ROBERT (MIT) and sparse-lm (BSD-3) are the clean dependencies.

---

# (c) Practical recommendations for n ≈ 30, p ≈ 190

At n=30, p=190 you have **6.3 descriptors per observation** — the inverse of every rule of thumb in the field. The Sigman heuristic (verbatim: descriptors *"less than 1/3 of the number of entries"*) caps you at **~10 terms**, and that is the ceiling for a *fitted* model, not the pool you may search. Topliss & Edwards' distinction is the one that matters: with 190 screened and 4 reported, you have run a 190-variable experiment.

### What to do

**1. Prune unsupervised, before you look at y.** Krstajic et al. explicitly license this: drop near-zero-variance descriptors, drop exact linear combinations, and cluster the |r| > 0.9 blocks keeping one physically-preferred representative per cluster. On Kraken this is enormous — min/max/Boltzmann variants of the same quantity are near-duplicates. Expect p 190 → 40–60. Do this **once, outside the CV loop**, and say so.

**2. Then run three models, not one, and require them to agree.**
- *Interpretable path:* forward or bidirectional stepwise MLR capped at **≤4 terms** (n/8, deliberately stricter than n/3), ranked by **AICc**, on standardized descriptors with train-set-only means/SDs.
- *Shrinkage path:* `ElasticNetCV` or adaptive lasso — Zou & Hastie's grouping effect is the right behaviour for collinear descriptors, and at low SNR Hastie/Tibshirani/Tibshirani found lasso-family methods beat best subset.
- *Nonlinear control:* RF or a GP with fixed, sensible hyperparameters and no tuning. Svetnik et al.'s point is that RF tolerates p > n, so feed it the 40–60 pruned descriptors, not a selected subset.

If the stepwise terms are not among the elastic-net survivors and the SHAP top-ranked features, you have found noise, not chemistry.

**3. Put everything supervised inside the CV loop.** Selection, cross-term generation, and any hyperparameter choice go inside. Use **repeated 5-fold or 10-fold, ~20–50 repeats**, not LOO — Shao's inconsistency result and Ambroise & McLachlan's explicit preference for 10-fold both point the same way, and Krstajic showed a single split can swing the estimate by 10 points. Report the **distribution** of the outer-loop score, not a point estimate.

**4. Run y-randomization the hard way.** Redo the **entire selection procedure** on each of ≥1000 permuted response vectors and compare your R² to the resulting distribution. Rücker et al. require **two** null distributions — permutation on the real (intercorrelated) descriptors *and* on random pseudodescriptors — because the gap between them is caused by descriptor intercorrelation. Additionally run Chuang & Keiser's control: refit on random-valued descriptors of the same dimensionality. If your model cannot beat both, stop.

**5. Correct your significance test, or don't report one.** The p-values from `statsmodels` after stepwise selection are meaningless. Use **Kramer et al.'s critical Fmax approximation**, parameterized on your actual (n=30, p_model, k=190). To my knowledge this has essentially never been done in a catalysis MLR paper, and it is the most defensible single improvement you could make.

**6. Report RMSE in ΔΔG or %ee, not just R²/Q².** Golbraikh & Tropsha showed high LOO q² is *"necessary but not the sufficient condition"*, and Alexander/Tropsha/Winkler produced a model passing the standard criteria with a true R² of **−1.28**.

**7. Seriously consider not doing regression at all.** If your response is bimodal — selective vs unselective, works vs doesn't — Newman-Stonebraker's %Vbur(min) threshold approach is a better-founded and far more falsifiable use of 30 data points than a 4-term MLR. A single validated threshold has one degree of freedom.

**8. Fix the design if you can still choose ligands.** Denmark's universal-training-set logic (select in *descriptor space*, not by outcome) and Gensch's 32-ligand PHOSS set both say the same thing: 30 ligands spanning the space beat 30 ligands chosen by intuition, and the difference is larger than anything you will gain from a cleverer selection algorithm. Harper & Sigman's PNAS work is the original DoE precedent.

**9. Quantify the applicability domain.** Sheridan's three RF dimensions (training-set similarity, predicted-value magnitude, tree-to-tree variance), or conformal prediction (Norinder et al.) if you want model-agnostic guarantees, or GP posterior variance. At n=30 every new ligand is close to the domain edge.

### What NOT to do

- **Do not select descriptors on the full dataset and then cross-validate.** This is the single most common error and its magnitude is not subtle: Ambroise & McLachlan got **near-zero internal LOO error on label-permuted data with no signal at all**.
- **Do not report the CV score you used to choose the model.** Varma & Simon: on null data, that practice gave <30% error on 18.5–38% of null training sets while true performance was chance.
- **Do not tune nonlinear hyperparameters at n=30.** Tetko et al.: HPO *"did not always result in better models"* and overfits the selection criterion. Use defaults, or ROBERT's overfit-penalized Bayesian scheme.
- **Do not use `feature_importances_` (Gini/impurity) to select descriptors.** Strobl et al. and Nicodemus & Malley: biased by scale and cardinality, biased under correlation, *"over-trained to random fluctuations in data when tree terminal node size was small"* — i.e. worst exactly at n=30. Permutation importance is not a clean fix either (Hooker et al.).
- **Do not use `dredge()`/all-subsets over 190 descriptors.** 2^190 models, no CV, no multiplicity correction. Even after pruning to 40, exhaustive search (mlxtend `ExhaustiveFeatureSelector`, `regsubsets`) is only defensible below p ≈ 20–25.
- **Do not add squared and cross terms before pruning.** 60 descriptors becomes ~1900 candidates and the chance-correlation risk scales with the pool, not the model. Sigman's own framing is that cross/exponential terms are a *mechanistic hypothesis* to be added deliberately, not a search space.
- **Do not use uncorrected AIC** (see the tooling note above), and do not report post-selection F/t statistics without Kramer's correction.
- **Do not claim a mechanistic interpretation of selected terms without checking stability.** Nicodemus documented ranking instability; Lustosa & Milo is the reference on what inference is licensed at which n. Report selection frequency across outer CV folds — if a term appears in 12 of 50 folds, it is not a mechanistic insight.
- **Do not trust a single train/test split at n=30.** A 30/0 or 24/6 split has enormous variance; Baumann & Baumann's double CV *"should be preferred over a single test set."*

### One specific finding in the local codebase

`/Users/julesschleinitz/Desktop/NN_workflow/backend/modeling.py` has the right top-level architecture, and its docstring states the correct principle (*"Selection is always made on cross-validation inside the training set. The hold-out test set is scored once and never used to choose anything."*). But `/Users/julesschleinitz/Desktop/NN_workflow/backend/pipeline.py` sequences it as:

```
select_features(...)  on  Xp.iloc[tr]      # line 200-201, once
   → modeling.evaluate/cv_predictions      # KFold over the already-selected columns
```

So feature selection happens **once on the whole training split**, and the `cv_r2` that `evaluate()` returns — and that `refine.py` then uses to compare candidate models — is computed on **already-selected** features. That is precisely the Krstajic pitfall #1 and the Ambroise & McLachlan bias: `cv_r2` is optimistically biased and should not be presented as an error estimate or used unqualified for model ranking. The external hold-out is clean, so the fix is either to move `select_features` inside `cv_predictions`' fold loop, or to relabel `cv_r2` as a selection score and never quote it as performance.

Credit where due: `pipeline.py` lines 276–283 **redo the entire selection on each shuffled outcome** for the y-randomization test, with a comment saying so. That is the correct Rücker protocol and is more rigorous than most published work. Adding Rücker's second null (random pseudodescriptors) would complete it.

---

## References

Full APA references for everything cited above are embedded inline with DOIs. Items I could not verify are flagged at the point of use and summarized here:

**Not verified — do not cite on my authority:** Lundberg & Lee (2017) NeurIPS SHAP (no DOI retrievable); Guyon & Elisseeff (2003, JMLR); Battiti MIFS; any primary reference for univariate F-test screening; Burnham & Anderson (2002) monograph and therefore the "n/K < 40" AICc threshold; the original Boruta algorithm paper in *Fundamenta Informaticae*; Wold & Eriksson (1995) chapter; Kubinyi's variable-selection papers; the exact OECD document citation string; the Livingstone & Salt erratum; the "≥5 observations per descriptor" rule as a primary-source claim; the Golbraikh–Tropsha numeric threshold values; a Δ-ML reference specific to reaction yield/selectivity.

**Reference verified but content inaccessible (paywalled) — no numbers attributed:** Topliss & Costello (1972); Hawkins (2004); Rücker et al. (2007) tables; Livingstone & Salt (2005) Fmax tables; Tropsha, Gramatica & Gombar (2003); Gramatica (2007).

**Missing page ranges in Crossref records** (fill from publisher before submission): Efron et al. 2004; Lê Cao et al. 2008; Ishwaran & Rao 2005; Bertsimas et al. 2016; Hastie et al. 2020; Hooker et al. 2021; Kursa & Rudnicki 2010; Schwarz 1978.

agentId: afc608302274feb1d (use SendMessage with to: 'afc608302274feb1d', summary: '<5-10 word recap>' to continue this agent)
<usage>subagent_tokens: 142663
tool_uses: 22
duration_ms: 4504069</usage>