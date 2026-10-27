# Statistical Validation of QSAR/QSPR and Physical-Organic Regression Models on Small Chemical Datasets

**Scope.** Regression models with n ≈ 20–40 compounds/reactions and p ≈ 100–200 candidate descriptors, built with feature selection (forward/stepwise/GA/LASSO/exhaustive subset search). Emphasis: detecting the overfitting *introduced by the feature-selection step itself*.

**Verification policy used in this document.** Every reference in the reference list was verified through a tool (Crossref REST API for bibliographic metadata; Europe PMC / PubMed / PMC / MDPI / Semantic Scholar for abstracts and full text; PyPI / CRAN / r-universe / GitHub / vendor pages for software). Where I could verify only *metadata* (title, authors, journal, year, volume, pages) and could not read the content, the claim is marked **[METADATA-VERIFIED ONLY]**. Where I could read the abstract but not the body, and the specific detail you asked for lives in the body, that is marked **[BODY NOT RETRIEVED]** and I have deliberately *not* supplied the numbers from memory. Two DOIs commonly circulated in the literature turned out to be wrong and are corrected below (§7.1).

---

## PART A — METHODS

### 1. y-Randomization / y-scrambling

#### 1.1 Origin: chance correlation in structure–activity regression

The problem y-randomization addresses was posed before y-randomization itself existed. Topliss and Costello (1972) showed that in multiple regression structure–activity work, selecting a small number of descriptors from a larger pool produces regressions that look significant purely by chance, and gave guidance on the ratio of observations to screened variables (Topliss & Costello, 1972). Topliss and Edwards (1979) extended this to a systematic simulation study of "chance factors" in QSAR, quantifying how the probability of a chance correlation rises with the size of the descriptor pool screened relative to n (Topliss & Edwards, 1979). **[METADATA-VERIFIED ONLY — I verified both papers' exact bibliographic records via Crossref but could not retrieve their full text; the specific tables and rules of thumb in them should be re-read before quoting numbers.]**

Livingstone and Salt (2005) revisited the same question with modern computing, addressing how one should judge the statistical significance of a multiple linear regression model when the descriptors were *chosen* from a large pool — i.e. the maximum chance correlation attainable by search (Livingstone & Salt, 2005). **[METADATA-VERIFIED ONLY — Crossref record confirmed: J. Med. Chem. 2005, 48(3), 661–663. I was unable to retrieve the abstract or body, so I do not quote their equation or numeric results here.]**

Freedman (1983) is the canonical statistics reference for the same phenomenon outside chemistry: screening regressors on noise data and refitting only the "significant" ones yields spuriously large R² and spuriously small p-values (Freedman, 1983). **[METADATA-VERIFIED ONLY.]** Note the DOI correction in §7.1 — the DOI usually copied for this paper is wrong.

Baumann and Stiefl (2004) is the most directly relevant methodological precursor for our setting: validation tools specifically for *variable subset regression*, i.e. for models where subset selection is part of the fitting procedure (Baumann & Stiefl, 2004). **[METADATA-VERIFIED ONLY.]**

#### 1.2 The definitive treatment: Rücker, Rücker & Meringer (2007)

This paper is the reference you should build the protocol around. I retrieved its **full abstract verbatim** (Europe PMC, PMID 17880194). Its stated findings:

> "y-Randomization is a tool used in validation of QSPR/QSAR models, whereby the performance of the original model in data description (r²) is compared to that of models built for permuted (randomly shuffled) response, **based on the original descriptor pool and the original model building procedure**." (Rücker, Rücker & Meringer, 2007)

Key results, as stated by the authors:

1. **The whole model-building procedure, including descriptor selection, is part of what gets repeated.** The comparison is explicitly "based on the original descriptor pool and the original model building procedure"; the study setting is "multilinear regression (MLR) **with descriptor selection**"; and the computer experiments use "the same descriptor selection method". *Caveat:* this is the abstract's wording. I could **not** retrieve a body-text sentence literally reading "variable selection must be redone on each permuted y" **[BODY NOT RETRIEVED]**. The abstract nevertheless makes the design unambiguous, and the same distinction is stated explicitly in an open-access source I *did* retrieve — Roy et al. (2009) name the two variants:

   > "This method is of two types: process randomization and model randomization. In case of **process randomization**, the values of the dependent variable are randomly scrambled and **variable selection is done freshly from the whole descriptor matrix**. In case of **model randomization**, the Y column entries are scrambled and new QSAR models are developed using same set of variables as present in the unrandomized model." (Roy, Paul, Mitra & Roy, 2009, retrieved from MDPI open access)

   **Only "process randomization" is a valid test of a feature-selected model.** "Model randomization" — permuting y while keeping the already-selected descriptors fixed — tests only whether the *final* equation is chance; it cannot detect selection-induced overfitting, because the selection that caused the overfitting has been frozen in place. In an n≈30, p≈150 setting, model randomization will produce a reassuringly low random-r² and is essentially uninformative.

2. **Two different random-r² baselines exist, and the direction matters.** Verbatim from the abstract:

   > "For each combination of number of observations (compounds), number of descriptors in the final model, and number of descriptors in the pool to select from, computer experiments using the same descriptor selection method result in **two different mean highest random r² values. A lower one is produced by y-randomization or a variant likewise based on the original descriptors, while a higher one is obtained from variants that use random number pseudodescriptors. The difference is due to the intercorrelation of real descriptors in the pool.**"

   *Note the direction carefully*, because it is frequently mis-stated: permuting y against the **real** descriptor matrix gives the **LOWER** baseline; **random pseudodescriptors** give the **HIGHER** baseline. Real descriptors are mutually intercorrelated, so the effective number of independent directions available to a subset search is smaller than the nominal pool size p, and the best chance fit found is correspondingly worse than what p genuinely independent random columns could achieve.

3. **They recommend a double test.** "We propose to compare an original model's r² to both of these whenever possible," and the paper "discusses the meaning of the three possible outcomes of such a double test." Practically: a model that beats the pseudodescriptor baseline is safe on both counts; a model that beats the real-descriptor baseline but not the pseudodescriptor baseline is ambiguous; a model that beats neither is chance.

4. **A pseudodescriptor experiment is available even when y-randomization is not.** "Often y-randomization is not available to a potential user of a model, due to the values of all descriptors in the pool for all compounds not being published. In such cases random number experiments as proposed here are still possible." This is the practical argument for reporting the pseudodescriptor baseline in a paper: it lets a *referee or reader* reproduce a chance-correlation check without your descriptor matrix.

5. **They audited the literature and found failures.** "The test was applied to several recently published MLR QSAR equations, and **cases of failure were identified**."

6. They report progress toward computing the mean highest random r² analytically rather than by simulation.

**[BODY NOT RETRIEVED]** I could **not** retrieve (a) any recommended number of permutation runs, or (b) the numeric tables of mean highest random r² as a function of (n, model size, pool size). ACS elides the abstract from Semantic Scholar and the body is paywalled. If you need those tables — and for n≈30/p≈150 they would be directly usable as a lookup — obtain the PDF.

#### 1.3 The Rp² / cRp² corrected metric (Roy) — including the published correction

Roy, Paul, Mitra and Roy (2009) proposed two metrics intended to be stricter than Q² and R²_pred, one of which, **Rp²**, is explicitly a y-randomization-corrected statistic. I retrieved the **full text** from MDPI (open access). As published:

> "R²p = R² × √(R² − R²r)"  (their Eq. 5)

where R² is the determination coefficient of the non-randomized model and R̄²r is the *squared mean correlation coefficient* of the randomized models. Their stated acceptance criterion: "We have assumed that the value of Rp² should be greater than 0.5 for an acceptable model." The companion metric is r²m:

> "r²m(test) = r² × (1 − √(r² − r₀²))"  (their Eq. 4)

with r₀² the squared correlation between observed and predicted test values with intercept forced through zero; stated criterion r²m(test) > 0.5. Variants r²m(LOO) (training set, using LOO predictions) and r²m(overall) (whole set) are defined; "The r²m(overall) statistic may be used for selection of the best predictive models from among comparable models."

**The published correction (Roy et al., 2010) — you asked me to check it, and it matters.** I retrieved the correction notice in full from MDPI. It is a **semantic/wording correction, not an equation change**. The 2009 paper repeatedly described Rp² as penalizing R² for a **"large difference"** between the non-randomized R² and the mean randomized R̄²r. That is backwards relative to the formula. The correction changes three passages (abstract, §2.3.2.4, conclusions) to read **"a small difference"**:

> "...while the parameter Rp2 penalizes model R2 for **a small difference** between determination coefficient of nonrandom model and square of mean correlation coefficient of random models in case of a randomization test." (Roy et al., 2010)

Eq. (5) itself stands unchanged. The corrected reading is the self-consistent one: when the randomized models fit nearly as well as the real one, R² − R̄²r is small, the square root is small, and Rp² is driven down. **If you cite Rp², cite the 2009 paper *and* the 2010 correction, and use the corrected wording.** Note also that the abstract still displayed on MDPI's HTML landing page carries the *uncorrected* wording, so anyone reading only the abstract will get it wrong.

Further development of the r²m family, including the Δr²m and r̄²m variants, is in Ojha, Mitra, Das and Roy (2011) and Roy et al. (2012). **[METADATA-VERIFIED ONLY for both — Crossref records confirmed; bodies not retrieved.]** Caution: Chirico and Gramatica (2012) report from their abstract that "if based on the cutoff suggested by the proponent, r²m could also accept not predictive models in two of the possible biases (location, location plus scale), while in the case of scale shift bias, it appears to be the most restrictive" — i.e. the r²m threshold is not universally protective.

#### 1.4 How to report a y-randomization result

The weakest common practice is to report a single number ("y-scrambling gave R² = 0.12"). Report instead:

- **The null distribution itself**, as a histogram or as the Rücker-style plot of random r²/q² versus the correlation of the permuted y with the true y. Give its mean, SD, and — most importantly — its **maximum** over runs, since a subset search reports the *best* fit found and the relevant null quantity is the distribution of the *maximum* chance r², not the mean.
- **An empirical p-value.** The standard, conservative estimator (the one scikit-learn implements and documents) is
  p = (C + 1) / (N + 1),
  where C is the number of permutations whose score ≥ the observed score and N is the number of permutations; the best attainable p-value is 1/(N + 1) (verified from the current `sklearn.model_selection.permutation_test_score` documentation). This alone fixes N: **N = 999 gives a minimum reportable p of 0.001**; N = 99 caps you at p = 0.01, which a referee can reasonably call insufficient. sklearn's default `n_permutations=100` is too small for a publication claim.
- **Both baselines** (real-descriptor permuted-y and random-pseudodescriptor), per Rücker et al. (2007).
- **The statistic permuted must be the CV statistic, not the fit statistic.** Permuting y and reporting random *R²* of the refit model is much weaker than permuting y and reporting random *Q²/RMSECV from the full nested pipeline*. With n=30 and p=150, a subset search can drive R² near 1.0 on permuted y; the informative comparison is against the cross-validated statistic.

#### 1.5 What y-randomization does and does NOT prove

| Does prove | Does NOT prove |
|---|---|
| That the observed statistic is unlikely under the sharp null of no association between descriptors and response, **given your exact pipeline** | That the model is predictive. A model can be non-chance and still have useless RMSEP |
| That the descriptor-selection procedure, run at your n and p, does not by itself manufacture your effect size | That the selected descriptors are the *right* ones, or mechanistically meaningful. Permutation tests are insensitive to which subset is chosen |
| A calibrated false-positive rate for the "is there any signal at all?" question | Anything about extrapolation or applicability domain |
| (Process randomization only) that selection-induced optimism is accounted for | (Model randomization only) — this variant proves almost nothing at high p/n |
| | That the model will transfer to a new chemical series. The permutation null is exchangeability within *your* dataset |

---

### 2. Cross-validation

#### 2.1 LOO-Q² and its optimism

Golbraikh and Tropsha (2002) is the standard citation. Abstract retrieved verbatim (PubMed PMID 11858635):

> "Often, a high value of this statistical characteristic (q² > 0.5) is considered as a proof of the high predictive ability of the model. In this paper, we show that this assumption is generally incorrect... **No correlation between the values of q² for the training set and predictive ability for the test set was found for any of the datasets.** Thus, the high value of LOO q² appears to be the **necessary but not the sufficient condition** for the model to have a high predictive power. We argue that this is the general property of QSAR models developed using LOO cross-validation. We emphasize that the external validation is the only way to establish a reliable QSAR model. We formulate a set of criteria for evaluation of predictive ability of QSAR models." (Golbraikh & Tropsha, 2002)

**[BODY NOT RETRIEVED]** The paper's numeric acceptability thresholds — the widely quoted family involving q², R², the regression slopes k and k′ through the origin, and |r₀² − r₀′²| — are in the paywalled body. I am deliberately **not** reproducing the numbers here, because they are among the most frequently misquoted constants in the QSAR literature. Read the paper (or Chirico & Gramatica 2011/2012, which restate and recalibrate them) before writing thresholds into a manuscript.

Two independent critiques of the Golbraikh–Tropsha criteria exist and should be cited alongside them:
- **Alexander, Tropsha and Winkler (2015)** analyse the criteria "in a strict statistical manner", state that "**shortcomings in these criteria are identified, and a clearer and simpler alternative method to characterize model predictivity is provided**", and explicitly encourage "**reporting the root-mean-square error or equivalent measures of dispersion, which are typically of more practical importance than R²**" (abstract retrieved verbatim, Europe PMC PMID 26099013). Note Tropsha is a co-author — this is a self-correction, which makes it hard for a referee to dismiss. **[BODY NOT RETRIEVED]** — the precise "simpler alternative method" is defined in the body; free full text is at PMC4530125.
- **Chirico and Gramatica (2011, 2012)** propose the concordance correlation coefficient (CCC) and recalibrated thresholds (see §3).

#### 2.2 Model-selection bias and nested / double cross-validation

This is the crux for your problem. **Varma and Simon (2006)** (BMC Bioinformatics, open access; abstract *and* full text retrieved) is the cleanest demonstration. Their setup — 40 samples, 6000 features, ≥1000 simulated *null* datasets where by construction there is no signal — is structurally the same as yours (small n, huge p, feature selection/tuning inside the loop). Verbatim results:

> "Even though the mean true error is 50% (i.e. equal to randomly choosing the classes), the CV error estimate on the training set averages **37.8%** for the optimized Shrunken Centroid classifier and **41.7%** for the optimized SVM classifier. On more than one-fifth of the random training datasets, the bias is more than 20%."

Their Table 1 (retrieved): shrunken centroids, mean CV estimate 37.8% vs true 50.0%, **bias −12.2%**, with CV error < 30% on 18.5% of pure-noise datasets; SVM, 41.7% vs 50.0%, **bias −8.3%**. Their conclusion, verbatim:

> "Proper use of CV for estimating true error of a classifier developed using a well defined algorithm requires that **all steps of the algorithm, including classifier parameter tuning, be repeated in each CV loop. A nested CV procedure provides an almost unbiased estimate of the true error.**"

They also separate **"inherent bias"** (LOOCV pessimism from training on n−1) from **"parameter selection bias"**, noting "The parameter selection bias, on the other hand, is **always negative**" — i.e. selection always makes the reported error look better than it is, never worse. (One internal inconsistency to be aware of: the abstract says SVM training error < 30% on 38% of null datasets, while Table 1 reports 22.2% for the same quantity.)

**Cawley and Talbot (2010)**, "On over-fitting in model selection and subsequent selection bias in performance evaluation" (*Journal of Machine Learning Research*, 11, 2079–2107), is the standard machine-learning companion reference making the same argument for hyperparameter selection. **I could NOT verify this reference with a tool in this session** (JMLR articles carry no DOI, and my search/fetch budgets were exhausted). Treat it as unverified until you check it; the substantive point is fully covered by Varma & Simon (2006), which I did verify.

**Baumann and Baumann (2014)** transplant this directly into QSAR with variable selection, and give parameterization guidance. Abstract and full text retrieved (PMC4260165):

> "Double cross-validation, sometimes also termed nested cross-validation, offers an attractive possibility to generate test data and to select QSAR models since it uses the data very efficiently... **Double cross-validation reliably and unbiasedly estimates prediction errors under model uncertainty for regression models. As compared to a single test set, double cross-validation provided a more realistic picture of model quality and should be preferred over a single test set.**"

Retrieved full-text guidance:
- "the larger test set size is recommended for a less variable estimator of the prediction error. Using approximately **10% of the data for model assessment in the outer loop** also worked well for the real data sets."
- "it is recommended to **split the available data frequently** into test and training data. These repetitions reduce the risk of choosing [an unfortunate split]."
- "it is well known that **leave-one-out cross-validation as an estimator of the prediction error shows high variance**. In practical applications, the test set sizes should be varied."
- "the parameters for the **inner** loop of double cross-validation mainly influence bias and variance of the resulting models, the parameters for the **outer** loop mainly influence the **variability of the resulting prediction error estimate**."

**Krstajic, Buturovic, Leahy and Thomas (2014)** catalogue the specific CV pitfalls in selecting *and* assessing regression and classification models, and advocate repeated/nested schemes. **[METADATA-VERIFIED ONLY.]**

**Tetko et al. (2008)** is the QSAR paper whose title literally names your failure mode: "...focusing on applicability domain and **overfitting by variable selection**". Abstract retrieved verbatim. The abstract's coverage of the variable-selection half is one sentence — "We have shown that **incorrect validation of a model may result in the wrong estimation of its performance** and suggested how this problem could be circumvented" — with details in the paywalled body **[BODY NOT RETRIEVED]**. The retrievable and directly useful finding is on the uncertainty side: "**The distances to model based on standard deviation of predicted toxicity calculated from the ensemble of models afforded the best results**", and "the accuracy of prediction is mainly determined by the training set data distribution in the chemistry and activity spaces but not by QSAR approaches used to develop the models."

#### 2.3 Hawkins on overfitting and small samples

**Hawkins, Basak and Mills (2003)** answers the "should I even hold out a test set at n≈30?" question head-on. Abstract retrieved verbatim (PubMed PMID 12653524):

> "There are two standard ways of doing this — using a separate hold-out test sample and the computationally much more burdensome leave-one-out cross-validation... We show by theoretical argument and empiric study of a large QSAR data set that **when the available sample size is small — in the dozens or scores rather than the hundreds, holding a portion of it back for testing is wasteful, and that it is much better to use cross-validation, but ensure that this is done properly.**"

That sentence is the single most quotable line in the literature for an n≈30 dataset, and "ensure that this is done properly" is precisely the nested-CV requirement of Varma & Simon (2006) and Baumann & Baumann (2014). **[BODY NOT RETRIEVED for the elaboration of "properly".]**

**Hawkins (2004)**, "The problem of overfitting" (J. Chem. Inf. Comput. Sci. 44, 1–12), is the companion conceptual paper. **[METADATA-VERIFIED ONLY — I could not retrieve the abstract: ACS elides it from Semantic Scholar and the PubMed record (PMID 14741005) contains no abstract field at all. Do not attribute specific claims to it without reading it.]**

#### 2.4 Bootstrap and permutation tests

Bootstrap resampling (including the .632 and .632+ estimators) is the main alternative internal-validation family. Varma & Simon (2006) note in passing that "[parameter selection bias] is smaller for resampling methods with smaller variances, e.g. .632 Bootstrap and Bootstrap CV" — a real advantage at n=30 where k-fold estimates are noisy. Frank Harrell's *Regression Modeling Strategies* (2015) is the standard book-length treatment of bootstrap optimism correction and of why apparent-performance-minus-optimism is preferable to data splitting at small n; the `rms` R package implements it (`validate`, `calibrate`). **[METADATA-VERIFIED ONLY for the book.]**

Permutation tests as a general model-assessment device are exactly what §1 describes; sklearn's `permutation_test_score` is the general-purpose implementation (verified, §6).

#### 2.5 What cross-validation does and does NOT prove

| Does prove | Does NOT prove |
|---|---|
| **Nested/double CV**: a near-unbiased estimate of the generalization error of the *whole pipeline* (Varma & Simon, 2006; Baumann & Baumann, 2014) | That any single fitted model is good. Nested CV evaluates a *procedure*, not the final equation you publish |
| **Repeated k-fold**: reduces (does not eliminate) split-to-split variance | That the estimate is precise. At n=30 the SE of Q² is large; report a spread, not a point |
| **LOO-Q²**: a necessary condition — a model failing LOO-Q² is dead | Sufficiency. "No correlation between q² for the training set and predictive ability for the test set was found for any of the datasets" (Golbraikh & Tropsha, 2002) |
| Anything, if selection is inside the loop | Anything at all, if descriptor selection, scaling, or outlier removal was done on the full dataset before the loop. That is leakage (Kapoor & Narayanan, 2023) |

**The single most common fatal error in this literature**: running feature selection on all n compounds, *then* cross-validating the selected subset. This produces a Q² that is essentially fabricated. Varma & Simon's null-data experiments quantify how large the fabrication can be.

---

### 3. External validation and metrics

#### 3.1 Split strategies for small n

- **Random split** — the baseline; at n=30 a single random split is a coin toss and should be repeated many times.
- **Kennard–Stone (1969)** — the classic space-filling design algorithm ("Computer Aided Design of Experiments"), which selects a maximally spread training set by sequential maximin distance. It guarantees the training set covers descriptor space, which is what you want when the test set must be *interpolative*. It is also, by construction, optimistic: it puts the extremes in training, leaving the test set inside the hull. **[METADATA-VERIFIED ONLY.]**
- **Sphere exclusion / cluster-based / activity-stratified splits** — used to force representativeness in both sets.
- **Design-based holdout** — in physical-organic work, choosing the holdout to span the design space (e.g. a factorial corner set) rather than at random.
- **Time-split** — Sheridan (2013) shows time-split cross-validation better estimates prospective prediction than random split in an industrial setting. Rarely applicable at n=30, but if your 30 substrates were made in two campaigns, splitting by campaign is the closest honest analogue. **[METADATA-VERIFIED ONLY.]**

**Does rational splitting help?** Martin et al. (2012), "Does Rational Selection of Training and Test Sets Improve the Outcome of QSAR Modeling?" is the direct empirical test. **[METADATA-VERIFIED ONLY — Crossref record confirmed (JCIM 2012, 52, 2570–2578); I could not retrieve the abstract or body, so I make no claim about their answer.]** Rácz, Bajusz and Héberger (2015) address the same question ("Consistency of QSAR models: correct split of training and test sets, ranking of models and performance parameters"). **[METADATA-VERIFIED ONLY.]**

#### 3.2 Metrics

- **R²_pred / Q²_ext** — the external analogue of Q². The ambiguity in its definition is the subject of a well-defined literature thread:
  - **Schüürmann, Ebert, Chen, Wang and Kühne (2008)** raised the question of whether the sum of squares in the denominator should reference the **test set** mean or the **training set** mean.
  - **Consonni, Ballabio and Todeschini (2009)** continued that discussion and introduced a third formula. Verbatim from the retrieved abstract: "The two formulas... are one that adopted by the current OECD guidelines about QSAR validation and based on SS of the external test set referring to the **training set response mean** and the other based on SS of the external test set referring to the **test set response mean**. In addition to these two formulas, **another formula is evaluated here, based on SS referring to mean deviations of observed values from the training set mean over the training set** instead of the external evaluation set." These three are what the community subsequently labelled **Q²F1, Q²F2 and Q²F3** respectively. **[BODY NOT RETRIEVED — the labels Q²F1/F2/F3 do not appear in the abstract, and the paper's explicit recommendation is in the paywalled body. I am not asserting which one they recommend.]**
  - **Consonni, Ballabio and Todeschini (2010)**, "Evaluation of model predictive ability by external validation techniques" (J. Chemometrics 24, 194–201), is the follow-up. **[METADATA-VERIFIED ONLY.]**
- **CCC (Lin's concordance correlation coefficient)** — proposed for QSAR external validation by **Chirico and Gramatica (2011)**, and compared against Q²F1/F2/F3, r²m and Golbraikh–Tropsha in **Chirico and Gramatica (2012)**. From the retrieved 2012 abstract: they "studied and compared the general trends of the various criteria relative to different possible biases (**scale and location shifts**) in external data distributions", found that "Q²F1 and Q²F2 showed some problems in one of the possible biases (scale shift)" and that r²m "could also accept not predictive models in two of the possible biases", and "propose recalibrated, and intercomparable for the same data scatter, **new thresholds for each criterion**". **[BODY NOT RETRIEVED — the numeric recalibrated thresholds are in the body. Do not quote numbers without the paper.]** Their other retrievable and important conclusion: "the **scatter plot of experimental vs predicted external data must always be evaluated** to support the statistical criteria values: in some cases high statistical parameter values could hide models with unacceptable predictions."
- **RMSEP / MAE** — Alexander, Tropsha & Winkler (2015) explicitly encourage reporting RMSE or equivalent dispersion measures, "which are typically of more practical importance than R²". For physical-organic work reporting ΔΔG‡ in kcal/mol, RMSEP in physical units is far more interpretable to a referee than any squared correlation, and is not inflated by a wide y-range.
- **r²m (Roy)** — see §1.3.
- **Golbraikh–Tropsha acceptability criteria** — see §2.1. **[Numeric thresholds BODY NOT RETRIEVED.]**
- **Terminology hygiene** — Gramatica and Sangion (2016), "A historical excursus on the statistical validation parameters for QSAR models: a clarification concerning metrics and terminology", exists precisely because R², r², q², Q², R²_pred and Q²_ext are used inconsistently across papers. **[METADATA-VERIFIED ONLY.]**

#### 3.3 Critiques of arbitrary thresholds

The thresholds in this field (q² > 0.5, R² > 0.6, r²m > 0.5, Rp² > 0.5) are conventions, not derived from any error-rate control. Two verified critiques:
- Alexander et al. (2015): "Shortcomings in these criteria are identified" (of the Golbraikh–Tropsha set specifically).
- Chirico & Gramatica (2012): the *same nominal threshold* on different metrics corresponds to different levels of stringency, and each metric fails under a different kind of distributional bias — hence their recalibration exercise and their insistence on inspecting the scatter plot.
- Roy et al. (2009) themselves write of their Rp² criterion: "**We have assumed** that the value of Rp² should be greater than 0.5" — i.e. it is stipulated, not derived.

A referee-proof manuscript reports the *numbers and the plots*, treats thresholds as secondary, and gives an empirical p-value from permutation (which *is* an error-rate-controlled quantity) as the primary "is this real?" statistic.

#### 3.4 Is external validation feasible or wise at n ≈ 30?

The literature is genuinely split, and you should say so explicitly in a manuscript rather than pretending there is a consensus.

**Against a holdout at small n** — Hawkins, Basak and Mills (2003), verbatim: "when the available sample size is small — in the dozens or scores rather than the hundreds, **holding a portion of it back for testing is wasteful, and that it is much better to use cross-validation, but ensure that this is done properly.**" At n=30, a 20% holdout is 6 compounds; the standard error on an RMSEP estimated from 6 points is enormous, and you have simultaneously degraded the model by discarding 20% of an already-tiny training set. Baumann & Baumann (2014) reach the same conclusion from the other direction: "As compared to a **single test set**, double cross-validation provided a more realistic picture of model quality and **should be preferred over a single test set**."

**For external validation** — Golbraikh and Tropsha (2002): "We emphasize that **the external validation is the only way to establish a reliable QSAR model**." Esbensen and Geladi (2010), "Principles of proper validation: use and abuse of re-sampling for validation", argue the chemometric case for genuinely independent test sets. **[METADATA-VERIFIED ONLY — Crossref record confirmed (J. Chemometrics 2010, 24, 168–187); J. Chemometrics is not PubMed-indexed and I could not retrieve the abstract, so I do not characterize their argument beyond the title.]**

**The reconciliation that survives referees.** These positions are less opposed than they look, because they are answering different questions:
1. *Estimating* generalization error at n=30 → nested/double CV, not a single split (Hawkins 2003; Baumann & Baumann 2014; Varma & Simon 2006).
2. *Establishing* that a model works → prospective prediction of genuinely new compounds, which is what Golbraikh & Tropsha mean. For a physical-organic paper this is the strongest possible move and is often cheap: **synthesize and measure 3–8 new substrates chosen by the model, after the model is frozen**, and report the prediction versus measurement. A handful of truly prospective points is worth more than any resampling scheme, and referees know it.

So: at n≈30, do *not* carve out a random holdout and call it external validation. Do nested CV for the error estimate, and do a small **prospective** test for the predictivity claim.

---

### 4. Applicability domain and uncertainty

- **Leverage / Williams plot** — the standard QSAR AD. Leverage hᵢ from the hat matrix, warning value h* = 3(p+1)/n for MLR, plotted against standardized residuals; compounds with h > h* are extrapolations, |std. residual| > 3 are outliers. **At n=30 with p=3 descriptors, h* = 3·4/30 = 0.40, which is a very permissive bound** — leverage-based AD is weak in small samples and should not be the only criterion.
- **Standardized residuals** — the y-axis of the Williams plot; catches response outliers that leverage misses.
- **Distance-to-model** — Tetko et al. (2008) benchmarked six distance-to-model metrics (Tanimoto, leverage, correlation in space of models, etc.) against ability to discriminate small from large prediction errors, and found (verbatim) "**The distances to model based on standard deviation of predicted toxicity calculated from the ensemble of models afforded the best results.**" That is: **ensemble disagreement beat leverage and beat similarity metrics.** For a small-n physical-organic model, an ensemble of models from bootstrap resamples (or from the different subsets selected across CV folds) gives you a per-compound uncertainty essentially for free, and it is the best-performing AD metric in that benchmark.
- **kNN distance / other AD definitions** — Sahigara et al. (2012) compare the main approaches (range, geometric, distance-based, probability-density) systematically; Roy, Kar and Ambure (2015) propose a simple standardization-based approach usable without the full training matrix. **[METADATA-VERIFIED ONLY for both.]** Sushko et al. (2010) benchmark distance-to-model for classification. **[METADATA-VERIFIED ONLY.]**
- **Conformal prediction** — Norinder, Carlsson, Boyer and Eklund (2014) introduced it to cheminformatics explicitly as "**a transparent and flexible alternative to applicability domain determination**": instead of a binary in/out-of-domain verdict, it returns a prediction interval with a *guaranteed* marginal coverage (e.g. 80%) under exchangeability, which is exactly what a referee asking "how confident are you?" wants. The theory is Vovk, Gammerman and Shafer (2005). **At n=30 the calibration set is the bottleneck** — split conformal needs a held-out calibration set, which you cannot afford; use **cross-conformal / jackknife+ / CV+ variants**, which reuse all points (implemented in MAPIE and crepes, §6). Even so, with n=30 the achievable interval resolution is coarse: the finite-sample coverage guarantee is in steps of 1/(n_cal+1), so honest reporting is "80% intervals" not "83.7% intervals". **[Norinder et al. 2014: METADATA-VERIFIED ONLY for content; title itself carries the claim. Vovk et al. book: Crossref record confirmed but Crossref holds no author metadata for it — flag.]**
- **GP predictive variance** — a Gaussian process gives a closed-form per-point predictive variance that grows away from the training data, i.e. an AD and an uncertainty in one object. Attractive at n=30 because GPs are well-behaved in the small-n regime, but the variance is only as good as the kernel/hyperparameters, which are themselves fit on 30 points — the uncertainty is *not* calibrated and should be checked (e.g. against conformal coverage) before being reported as such. I did not verify a specific small-n chemistry GP-calibration reference in this session.
- **Ensembles** — see Tetko et al. (2008) above. Hirschfeld, Swanson, Yang, Barzilay and Coley (2020) benchmark uncertainty quantification methods (including ensembles) for molecular property prediction. **[METADATA-VERIFIED ONLY.]**

**What AD does and does NOT prove.** AD tells you where *not* to trust the model; it says nothing about whether the model is right inside the domain. A chance-correlated model has an applicability domain too. AD is orthogonal to, not a substitute for, y-randomization and nested CV.

---

### 5. Guidance documents and validation-malpractice commentary

- **OECD (2014/2007)**, *Guidance Document on the Validation of (Quantitative) Structure-Activity Relationship [(Q)SAR] Models*, OECD Series on Testing and Assessment No. 69. DOI verified: 10.1787/9789264085442-en (Crossref `issued` date is 2014, the re-issue; the original is ENV/JM/MONO(2007)2, 2007). This is the source of the five OECD principles — a defined endpoint; an unambiguous algorithm; a defined domain of applicability; appropriate measures of goodness-of-fit, robustness and predictivity; and, where possible, a mechanistic interpretation. **[CONTENT NOT RETRIEVED — I verified the DOI and title only; the five principles as I have stated them are standard but were not re-read from the document in this session.]** Note Consonni et al. (2009) confirm from their abstract that the OECD guidance at that time adopted the training-set-mean form of Q² (i.e. Q²F1).
- **Tropsha (2010)**, "Best practices for QSAR model development, validation, and exploitation", Mol. Inf. 29, 476–488. **[METADATA-VERIFIED ONLY.]**
- **Cherkasov et al. (2014)**, "QSAR modeling: where have you been? where are you going to?", J. Med. Chem. 57, 4977–5010 — the 20-author community consensus review. **[METADATA-VERIFIED ONLY.]**
- **Muratov et al. (2020)**, "QSAR without borders", Chem. Soc. Rev. 49, 3525–3564 — the successor consensus review (19 authors). **[METADATA-VERIFIED ONLY.]**
- **Artrith et al. (2021)**, "Best practices in machine learning for chemistry", Nat. Chem. 13, 505–508. **[METADATA-VERIFIED ONLY.]**
- **Kapoor and Narayanan (2023)**, "Leakage and the reproducibility crisis in machine-learning-based science", Patterns 4, 100804 — the cross-disciplinary taxonomy of leakage (including the "no independent test set" and "feature selection on the full dataset" failure modes that dominate small-n QSAR). **[METADATA-VERIFIED ONLY.]**
- **Kapoor et al. (2024)**, "REFORMS: Consensus-based recommendations for machine-learning-based science", Sci. Adv. 10, eadk3452 — the 19-author follow-up checklist. **[METADATA-VERIFIED ONLY.]** This is a good thing to cite when a referee asks for a reporting standard.
- **Bender et al. (2022)**, "Evaluation guidelines for machine learning tools in the chemical sciences", Nat. Rev. Chem. 6, 428–442. **[METADATA-VERIFIED ONLY.]**
- **Chuang and Keiser (2018a)**, Comment on "Predicting reaction performance in C–N cross-coupling using machine learning", Science 362, eaat8603, and **Chuang and Keiser (2018b)**, "Adversarial controls for scientific machine learning", ACS Chem. Biol. 13, 2819–2821. **[METADATA-VERIFIED ONLY for both.]** These are the most directly relevant items for a *physical-organic / reaction-prediction* audience: they argue for adversarial controls (random/shuffled features and shuffled labels) as a routine requirement in chemistry ML, in the specific context of a high-profile reaction-yield prediction paper. If you are publishing an MLR model of reaction outcome in a chemistry journal, this is the pair of citations that establishes that y-scrambling-style controls are expected in *your* subfield, not just in QSAR.
- **Walsh et al. (2021)**, DOME recommendations for reporting ML in biology. Not verified in this session — omitted from the reference list.

**Physical-organic context.** Sigman, Harper, Bess and Milo (2016) and Santiago, Guo and Sigman (2018) are the standard methodological references for multivariate linear regression in asymmetric catalysis and reaction development, i.e. the n≈20–40, parameterized-substrate regime this report targets. **[METADATA-VERIFIED ONLY for both.]** Zhang and Ling (2018) is a materials-science treatment of ML strategy for small datasets. **[METADATA-VERIFIED ONLY.]**

---

## PART B — SOFTWARE

All rows below were verified in this session against PyPI, CRAN/r-universe, GitHub, official documentation, or vendor pages. Version numbers are as of August 2026. Items I could not confirm from a primary source are marked **UNVERIFIED** in the notes.

| Tool | What it gives you here | License | Language / form | GUI? | URL |
|---|---|---|---|---|---|
| **scikit-learn** 1.9 | `permutation_test_score` (y-permutation + p-value), `cross_val_score`, `cross_validate`, `KFold`, `RepeatedKFold`, `LeaveOneOut`, `LeavePOut`, `GridSearchCV`; nested CV by wrapping `GridSearchCV` inside `cross_val_score`; `Pipeline` to keep selection inside the fold | BSD-3-Clause | Python | No (library) | https://scikit-learn.org/stable/api/sklearn.model_selection.html |
| **MAPIE** 1.5.0 | Conformal prediction intervals, split/cross-conformal/jackknife+, risk control | BSD-3-Clause | Python | No | https://github.com/scikit-learn-contrib/MAPIE — now under the scikit-learn-contrib org; docs at mapie.readthedocs.io |
| **crepes** 0.9.1 | Conformal regressors, conformal *predictive systems* (full predictive distributions), Mondrian/class-conditional variants, `WrapRegressor.predict_int` | BSD-3-Clause | Python | No | https://github.com/henrikbostrom/crepes |
| **nonconformist** 2.1.0 | Older conformal prediction framework; **unmaintained** (last release 2017) | MIT (repo LICENSE; PyPI metadata has none) | Python | No | https://github.com/donlnz/nonconformist |
| **mlchemad** 1.5.2 | Applicability domain: bounding box, PCA bounding box, convex hull, TOPKAT OPS, leverage, Hotelling T², centroid distance, kNN, isolation forest, kernel density | MIT | Python | No | https://github.com/OlivierBeq/mlchemad |
| **applicability-domain** 0.1.0 | sklearn-style k-NN AD detector; single release, Jul 2021 | Apache-2.0 | Python | No | https://github.com/yu9824/applicability_domain |
| **QSARINS** (QSAR-INSUBRIA) v2.2.4 | Purpose-built MLR/GA QSAR tool with **built-in y-scrambling plot** (K_xy vs R²/Q²LOO), Williams plot / leverage AD, Q²LOO, Q²LMO, Q²F1/F2/F3, CCC, RMSE | **UNVERIFIED** (see notes) | Desktop application | **Yes** | qsarins.com — **unreachable from this environment**; see notes |
| **alvaModel** (Alvascience) | Commercial QSAR/QSPR model building; AD via distance-based, leverage/hat matrix, bounding box, Williams plot | Commercial, quote-based | Desktop | Yes (Windows, Linux, macOS, 64-bit) | https://www.alvascience.com/alvamodel/ |
| **KNIME Analytics Platform** | Visual workflow tool; X-Partitioner / X-Aggregator cross-validation loop nodes; large cheminformatics node ecosystem | GPLv3 + node-API exception (dual-licensed) | Java / Eclipse | Yes | https://www.knime.com/open-source-story |
| **Orange3** 3.40.0 | Visual workflow; "Test and Score" widget with k-fold, stratified and leave-one-out CV | GPL-3.0-or-later | Python | Yes (Orange Canvas) + importable library | https://orangedatamining.com |
| **caret** 7.0-1 (R) | `train()` with `trainControl(method="repeatedcv"/"LOOCV"/"boot")`, recursive feature elimination with selection inside the resample | GPL (≥ 2) | R | No | CRAN |
| **rms** 8.1-1 (R) | `validate()` / `calibrate()` — bootstrap optimism correction, the Harrell approach | GPL (≥ 2) | R | No | CRAN |
| **boot** 1.3-32 (R) | Core bootstrap functions (Priority: recommended, ships with R) | Unlimited | R | No | CRAN |
| **mlr3** 1.8.0 (R) | Modern resampling/measures framework; `AutoTuner` inside `resample()` gives nested CV | LGPL-3 | R | No | CRAN |
| **rsample** 1.3.2 (R) | Resampling infrastructure (CV, bootstrap, nested) for tidymodels | MIT + file LICENSE | R | No | CRAN |
| **applicable** 0.2.1 (R) | Applicability domain: `apd_pca`, `apd_hat_values`, `apd_similarity`, `apd_isolation`. Lifecycle: **experimental**, niche | MIT + file LICENSE | R | No | https://applicable.tidymodels.org |

**Notes and caveats on the table**

1. **`permutation_test_score` details (verified from the current stable docs).** Signature: `permutation_test_score(estimator, X, y, *, groups=None, cv=None, n_permutations=100, ...)`. Docs verbatim: "Permutes targets to generate 'randomized data'"; `n_permutations` default = **100**; returns `score`, `permutation_scores` (shape `(n_permutations,)`), and `pvalue` computed as **(C + 1) / (n_permutations + 1)** where C is the number of permutations scoring ≥ the true score; best attainable p-value is 1/(n_permutations + 1). **Critical usage point for your problem:** pass a `Pipeline` whose *first* steps are the scaler and the feature selector, so that selection is refit inside every CV fold of every permutation. Passing a pre-selected X gives you "model randomization" and is close to worthless at p/n ≈ 5.
2. **There is no dedicated y-scrambling package.** Both `yscrambling` and `y-scrambling` return 404 on PyPI (checked against a fake-name control that returns an identical empty body, so the 404 is real). The only verified, installable, named y-randomization implementation is `sklearn.model_selection.permutation_test_score`. Anything else you need — in particular the Rücker random-pseudodescriptor baseline — you write yourself in ~20 lines.
3. **QSARINS is the weak link in this table.** qsarins.com, www.qsarins.com and www.qsar.it all returned empty bodies from this environment, and archive.org was blocked. So **"free for academics" and "Windows-only" are UNVERIFIED from the primary source** — do not state them as fact without checking. The feature/metric list above is confirmed from an independent peer-reviewed application paper using QSARINS. The software citations themselves are solid: Gramatica, Chirico, Papa, Cassani & Kovarich (2013) and Gramatica, Cassani & Chirico (2014), both verified via Crossref. Chirico et al. (2021) describe a **platform-independent** standalone QSARINS-Chem, whose title wording is consistent with (but not proof of) the original being Windows-only.
4. **alvaModel y-scrambling is NOT confirmed.** Platform, GUI and AD methods are quoted from the vendor page. Y-scrambling appears nowhere on the product page or in the Alvascience suite paper (Mauri & Bertola, 2022). Also: alvaDesc advertises a CLI; alvaModel does not — do not transfer that claim. Academic pricing/trial terms UNVERIFIED (pricing URLs dead).
5. **No R package named `qsarr` exists** — 404 on CRAN, r-universe, rdrr.io and github.com/cran. Do not cite it.
6. **`tidymodels` is a meta-package** that only loads rsample/tune/yardstick; cite `rsample` for the resampling infrastructure itself.
7. **CRAN index pages served stale caches** during verification (a 2014 snapshot for caret, 2017 for boot). Versions/licenses above were re-verified against `cran.r-universe.dev/<pkg>/DESCRIPTION`.
8. Software papers: scikit-learn (Pedregosa et al., 2011, JMLR 12, 2825–2830) and crepes/MAPIE conference papers carry **no DOI** and were **not verified** in this session — cite the URLs above instead, or verify those papers separately.

---

## PART C — RECOMMENDED VALIDATION PROTOCOL FOR n ≈ 30, p ≈ 100–200

Designed to survive a methodologically literate referee. Every step below is tied to a verified source.

### C.0 Before anything: freeze the pipeline

Write the complete pipeline as a single object — scaling → descriptor filtering (variance, intercorrelation) → descriptor selection → model fit — with **no step touching y or the full dataset outside a resampling fold**. Everything downstream depends on this. (Varma & Simon, 2006; Kapoor & Narayanan, 2023.)

State in the manuscript, explicitly: "descriptor pretreatment and selection were performed independently within each training fold." Referees look for this sentence.

### C.1 Reduce p honestly

- Remove near-constant descriptors and one of each pair with |r| > 0.95 — **but do this inside the fold**, or, if you do it globally, do it using **X only** (never y). Unsupervised filtering on X alone does not leak. Supervised filtering (correlation with y) is selection and must be in the fold.
- Report the pool size p actually searched. The chance-correlation baseline depends on it (Rücker et al., 2007; Topliss & Edwards, 1979).
- Cap final model complexity: with n = 30, **3 descriptors maximum** (n/k ≥ 10 heuristic; 4 only with a strong argument). Report the ratio explicitly.

### C.2 Error estimate: repeated nested (double) cross-validation

- **Outer loop: 5-fold, repeated 20 times** (100 outer fits). Not LOO — Baumann & Baumann (2014) note LOO "shows high variance" as a prediction-error estimator, and 5-fold at n=30 gives 6 test compounds per fold, which is the realistic minimum for a per-fold RMSEP. Their retrieved recommendation of "approximately 10% of the data for model assessment in the outer loop" implies 10-fold; at n=30 that is 3 compounds per fold, which is too few for a stable per-fold statistic, so **5-fold with many repeats** is the better bias/variance compromise here. Report both if you can.
- **Inner loop: 5-fold** (or LOO, which is cheap at n≈24), used *only* to choose the descriptor subset and any hyperparameter. Never report inner-loop numbers as performance.
- **Report:** mean and SD (or 5th–95th percentile) of outer-loop **Q²** and **RMSEP** across the 100 outer fits. A single Q² number at n=30 is not credible; the spread is the honest result. (Baumann & Baumann, 2014: outer-loop parameters "mainly influence the variability of the resulting prediction error estimate.")
- **Also report the naive number** — the Q² you would have obtained by selecting descriptors on all 30 compounds and then cross-validating. The gap between naive and nested Q² *is* your selection bias, and quantifying it is the single most persuasive thing you can put in a supporting information section. Varma & Simon (2006) measured this gap at −12.2% and −8.3% error in a comparable n/p regime.

### C.3 y-Randomization: exact numbers

Run **two** experiments, both wrapping the *entire* pipeline of C.0 (process randomization, per Rücker et al., 2007 and the Roy et al. 2009 terminology):

**Experiment 1 — permuted y, real descriptors.**
- **N = 999 permutations.** This is set by the p-value formula (C+1)/(N+1): 999 gives a minimum reportable p of 0.001, and is enough to characterize the upper tail. 100 (sklearn's default) caps you at p = 0.01 and gives a poorly resolved tail — do not use it for a publication claim.
- For each permutation: refit the *whole* pipeline including descriptor selection, and record **both** the fitted R² and the nested/repeated-CV Q².
- Report: histogram of random Q² (and random R²), their mean, SD, and **maximum**; the observed value marked on it; and p = (C+1)/1000.

**Experiment 2 — real y, random pseudodescriptors.**
- Replace the descriptor pool with p columns of random numbers, keep n and the pool size p identical, keep y unpermuted, run the same selection procedure. **N = 999.**
- This gives the **higher** of Rücker's two baselines, because random columns are uncorrelated whereas real descriptors are intercorrelated (Rücker et al., 2007).
- Report the mean and maximum random R²/Q² from this experiment too.

**Interpret with the double test** (Rücker et al., 2007): observed statistic above *both* baselines → clean; above the real-descriptor baseline but below the pseudodescriptor baseline → ambiguous, discuss; below both → the model is chance.

**Also report Rp²** (Roy et al., 2009, with the 2010 correction), Rp² = R² × √(R² − R̄²r), stating that you use the corrected interpretation (the penalty bites when the randomized models perform *close* to the real one). Note the stipulated Rp² > 0.5 threshold is a convention, not an error rate.

**Sentence to put in the manuscript:** "y-Randomization was performed as process randomization: for each of 999 permutations of the response, descriptor pretreatment, descriptor selection and model fitting were repeated in full, and the cross-validated Q² of the resulting model was recorded. The empirical p-value was computed as (C + 1)/(N + 1)."

### C.4 External / prospective validation

- **Do not** carve a random 20% holdout out of 30 compounds and call it external validation. Hawkins, Basak & Mills (2003): at "dozens or scores rather than hundreds", holding data back "is wasteful". Baumann & Baumann (2014): double CV "should be preferred over a single test set".
- **Do** run a genuinely prospective test: freeze the model, predict **3–8 new compounds/substrates** not in the dataset and not used in any way during model building, then measure them. Report predicted vs measured with error bars in physical units. This is what Golbraikh & Tropsha (2002) mean by "external validation is the only way to establish a reliable QSAR model", and it is worth more to a referee than any resampling number.
- If a prospective test is impossible, say so, and lean entirely on nested CV + y-randomization, stating the limitation explicitly.
- **If you do report an external set**, report Q²F1, Q²F2, Q²F3 and CCC together (Consonni et al., 2009; Chirico & Gramatica, 2011, 2012) — they disagree under location and scale shifts, and reporting only the most flattering one is a known abuse. **Always show the experimental-vs-predicted scatter plot** — Chirico & Gramatica (2012): "in some cases high statistical parameter values could hide models with unacceptable predictions."

### C.5 Metrics to report (the complete list)

1. **RMSEP and MAE in physical units** (kcal/mol, log units) — primary. (Alexander et al., 2015.)
2. Nested-CV **Q²**, as mean ± SD over 100 outer fits.
3. Naive (non-nested) Q², **for contrast**, with the gap named as selection bias.
4. Fitted R², adjusted R², and n/k ratio.
5. y-randomization: null histograms (both baselines), max random R²/Q², empirical p-value.
6. Rp² (Roy et al. 2009 + 2010 correction).
7. If an external/prospective set exists: R²_pred, Q²F1/F2/F3, CCC, RMSEP, and the scatter plot.
8. Applicability domain: Williams plot (leverage vs standardized residuals, h* = 3(p+1)/n), **plus** an ensemble-standard-deviation distance-to-model, which outperformed leverage in the Tetko et al. (2008) benchmark.
9. Per-prediction uncertainty: conformal intervals at a stated nominal coverage (cross-conformal / jackknife+ via MAPIE or crepes, since split conformal is unaffordable at n=30), with the caveat that finite-sample resolution is ~1/(n+1).
10. Full descriptor pool, the selection algorithm, its stopping rule, and the random seed. Deposit the code and the descriptor matrix — this is what makes independent y-randomization possible at all (Rücker et al., 2007, on the frequent unavailability of descriptor matrices).

### C.6 What you can then claim

You can claim: the observed relationship is not attributable to chance correlation from descriptor selection at your n and p (C.3); your best estimate of out-of-sample error, accounting for selection, is X ± Y (C.2); and predictions are trustworthy within a stated domain with stated intervals (C.5.8–9).

You cannot claim: mechanistic causality from descriptor identity (selection at p/n ≈ 5 is unstable — report descriptor *selection frequency* across the 100 outer folds instead of a single "the" model); that the model extrapolates to other substrate classes; or that a threshold-passing metric (q² > 0.5 etc.) means anything on its own.

---

## PART D — GAPS AND CAVEATS IN THIS REVIEW

Flagged per your instruction. **Content I could NOT read** (paywalled, elided by publisher, or blocked from this environment), and where I therefore refused to supply specifics:

1. **Rücker et al. (2007)** — body not retrieved. Missing: the recommended number of permutation runs, and the numeric tables of mean highest random r² as a function of (n, model size, pool size). Abstract retrieved verbatim; all §1.2 claims come from it.
2. **Golbraikh & Tropsha (2002)** — body not retrieved. The **numeric acceptability thresholds are not stated in this report.** Abstract retrieved verbatim.
3. **Chirico & Gramatica (2012)** — body not retrieved. The **recalibrated numeric thresholds are not stated in this report.** Abstract retrieved verbatim.
4. **Consonni et al. (2009)** — body not retrieved. The abstract confirms three Q² formulas exist and describes each, but does **not** state which is recommended; the Q²F1/F2/F3 labels do not appear in the abstract. I have not asserted their recommendation.
5. **Hawkins (2004)** — metadata verified only; no abstract exists in PubMed's record and ACS elides it from Semantic Scholar. No content claims made.
6. **Livingstone & Salt (2005)**, **Topliss & Costello (1972)**, **Topliss & Edwards (1979)**, **Freedman (1983)**, **Martin et al. (2012)**, **Esbensen & Geladi (2010)**, **Kennard & Stone (1969)** — metadata verified only. No numeric results quoted.
7. **OECD (2014)** — DOI and title verified; the document text was not retrieved. The five principles as summarized are standard but were not re-read.
8. **Cawley & Talbot (2010)** — **not verified by any tool** (JMLR, no DOI; search budget exhausted). Mentioned but deliberately excluded from the reference list.
9. **Walsh et al. (2021) / DOME** — not verified; excluded.
10. **scikit-learn (Pedregosa et al., 2011), MAPIE and crepes papers** — no DOIs; not verified as publications. Software itself verified via PyPI/GitHub.
11. **QSARINS licensing and platform** — vendor site unreachable; "free for academics" and "Windows-only" are UNVERIFIED.
12. **alvaModel y-scrambling capability** — UNVERIFIED (absent from vendor page).
13. **Vovk, Gammerman & Shafer (2005)** — Crossref record exists for the book DOI but contains **no author metadata**; authorship is from the book itself, not from Crossref.
14. Two DOIs in common circulation are **wrong**; corrected in §7.1. Anyone copying them from a reference manager will cite the wrong article.

Tooling note: WebSearch (200/200), the scite MCP (25/25 monthly, resets 2026-09-01), and the Chrome browser tools were all unavailable; `web_fetch` was heavily rate-limited and returns empty bodies for many JSON endpoints and for blocked hosts, making "empty" ambiguous between 404 and block. Several body-text retrievals that would normally succeed failed for this reason rather than because the content is genuinely unavailable — a second pass with working search would likely close gaps 2, 3, 4 and 6.

### 7.1 DOI corrections

- **Freedman (1983), "A Note on Screening Regression Equations."** The DOI widely copied, `10.1080/00031305.1983.10483114`, resolves to a **different article** (Posten, H. O., "Accent on Teaching Materials", Am. Stat. 1983, 37, 238–241). The **correct DOI is `10.1080/00031305.1983.10482729`** (Am. Stat. 37(2), 152–155).
- **Shi et al., "QSAR Models Using a Large Diverse Set of Estrogens."** `10.1021/ci000056e` is **not a registered DOI** (0 Crossref results). The **correct DOI is `10.1021/ci000066d`** (J. Chem. Inf. Comput. Sci. 41(1), 186–195; Crossref lists the ASAP date as 2000-12-15, but the issue year is 2001).
- Also note: Rücker et al. (2007)'s own reference list deposits Topliss & Costello as `10.1021/jm00280a018`, which in Crossref is Fuller & Marsh, "Structure-activity correlation for substrates of phenylethanolamine N-methyltransferase". The correct Topliss & Costello DOI is `10.1021/jm00280a017`.
- Metadata typos to fix if you import from Crossref: Muratov et al. (2020) — Crossref spells "Curtalolo" (correct: **Curtarolo, S.**) and "Alan Aspuru-Guzik" (correct: **Aspuru-Guzik, A.**). Bender et al. (2022) — Crossref splits family="Patrick Walters", given="W." (correct: **Walters, W. P.**). Harrell (2015) — Crossref family field is malformed ("Harrell ,"), the "Jr." suffix is mangled. Ojha et al. (2011) — Crossref title drops the sub/superscript, rendering "Further exploring **r** metrics"; the printed title is "Further exploring r_m² metrics".

---

## PART E — REFERENCES (APA, with DOIs)

All entries below were verified via Crossref unless otherwise noted.

Alexander, D. L. J., Tropsha, A., & Winkler, D. A. (2015). Beware of R²: Simple, unambiguous assessment of the prediction accuracy of QSAR and QSPR models. *Journal of Chemical Information and Modeling, 55*(7), 1316–1322. https://doi.org/10.1021/acs.jcim.5b00206

Artrith, N., Butler, K. T., Coudert, F.-X., Han, S., Isayev, O., Jain, A., & Walsh, A. (2021). Best practices in machine learning for chemistry. *Nature Chemistry, 13*(6), 505–508. https://doi.org/10.1038/s41557-021-00716-z

Baumann, D., & Baumann, K. (2014). Reliable estimation of prediction errors for QSAR models under model uncertainty using double cross-validation. *Journal of Cheminformatics, 6*, Article 47. https://doi.org/10.1186/s13321-014-0047-1

Baumann, K., & Stiefl, N. (2004). Validation tools for variable subset regression. *Journal of Computer-Aided Molecular Design, 18*(7–9), 549–562. https://doi.org/10.1007/s10822-004-4071-5

Bender, A., Schneider, N., Segler, M., Walters, W. P., Engkvist, O., & Rodrigues, T. (2022). Evaluation guidelines for machine learning tools in the chemical sciences. *Nature Reviews Chemistry, 6*(6), 428–442. https://doi.org/10.1038/s41570-022-00391-9

Berthold, M. R., Cebron, N., Dill, F., Gabriel, T. R., Kötter, T., Meinl, T., Ohl, P., Thiel, K., & Wiswedel, B. (2009). KNIME — the Konstanz information miner. *ACM SIGKDD Explorations Newsletter, 11*(1), 26–31. https://doi.org/10.1145/1656274.1656280

Cherkasov, A., Muratov, E. N., Fourches, D., Varnek, A., Baskin, I. I., Cronin, M., Dearden, J., Gramatica, P., Martin, Y. C., Todeschini, R., Consonni, V., Kuz'min, V. E., Cramer, R., Benigni, R., Yang, C., Rathman, J., Terfloth, L., Gasteiger, J., Richard, A., & Tropsha, A. (2014). QSAR modeling: Where have you been? Where are you going to? *Journal of Medicinal Chemistry, 57*(12), 4977–5010. https://doi.org/10.1021/jm4004285

Chirico, N., & Gramatica, P. (2011). Real external predictivity of QSAR models: How to evaluate it? Comparison of different validation criteria and proposal of using the concordance correlation coefficient. *Journal of Chemical Information and Modeling, 51*(9), 2320–2335. https://doi.org/10.1021/ci200211n

Chirico, N., & Gramatica, P. (2012). Real external predictivity of QSAR models. Part 2. New intercomparable thresholds for different validation criteria and the need for scatter plot inspection. *Journal of Chemical Information and Modeling, 52*(8), 2044–2058. https://doi.org/10.1021/ci300084j

Chuang, K. V., & Keiser, M. J. (2018a). Adversarial controls for scientific machine learning. *ACS Chemical Biology, 13*(10), 2819–2821. https://doi.org/10.1021/acschembio.8b00881

Chuang, K. V., & Keiser, M. J. (2018b). Comment on "Predicting reaction performance in C–N cross-coupling using machine learning". *Science, 362*(6416), eaat8603. https://doi.org/10.1126/science.aat8603

Consonni, V., Ballabio, D., & Todeschini, R. (2009). Comments on the definition of the Q² parameter for QSAR validation. *Journal of Chemical Information and Modeling, 49*(7), 1669–1678. https://doi.org/10.1021/ci900115y

Consonni, V., Ballabio, D., & Todeschini, R. (2010). Evaluation of model predictive ability by external validation techniques. *Journal of Chemometrics, 24*(3–4), 194–201. https://doi.org/10.1002/cem.1290

Esbensen, K. H., & Geladi, P. (2010). Principles of proper validation: Use and abuse of re-sampling for validation. *Journal of Chemometrics, 24*(3–4), 168–187. https://doi.org/10.1002/cem.1310

Freedman, D. A. (1983). A note on screening regression equations. *The American Statistician, 37*(2), 152–155. https://doi.org/10.1080/00031305.1983.10482729 *(Note: the DOI 10.1080/00031305.1983.10483114, frequently cited for this paper, is incorrect — see §7.1.)*

Golbraikh, A., & Tropsha, A. (2002). Beware of q²! *Journal of Molecular Graphics and Modelling, 20*(4), 269–276. https://doi.org/10.1016/S1093-3263(01)00123-1

Gramatica, P. (2007). Principles of QSAR models validation: Internal and external. *QSAR & Combinatorial Science, 26*(5), 694–701. https://doi.org/10.1002/qsar.200610151

Gramatica, P., Cassani, S., & Chirico, N. (2014). QSARINS-chem: Insubria datasets and new QSAR/QSPR models for environmental pollutants in QSARINS. *Journal of Computational Chemistry, 35*(13), 1036–1044. https://doi.org/10.1002/jcc.23576

Gramatica, P., Chirico, N., Papa, E., Cassani, S., & Kovarich, S. (2013). QSARINS: A new software for the development, analysis, and validation of QSAR MLR models. *Journal of Computational Chemistry, 34*(24), 2121–2132. https://doi.org/10.1002/jcc.23361

Gramatica, P., & Sangion, A. (2016). A historical excursus on the statistical validation parameters for QSAR models: A clarification concerning metrics and terminology. *Journal of Chemical Information and Modeling, 56*(6), 1127–1131. https://doi.org/10.1021/acs.jcim.6b00088

Harrell, F. E., Jr. (2015). *Regression modeling strategies: With applications to linear models, logistic and ordinal regression, and survival analysis* (2nd ed.). Springer. https://doi.org/10.1007/978-3-319-19425-7

Hawkins, D. M. (2004). The problem of overfitting. *Journal of Chemical Information and Computer Sciences, 44*(1), 1–12. https://doi.org/10.1021/ci0342472 *(Metadata verified only; abstract unavailable from all sources tried.)*

Hawkins, D. M., Basak, S. C., & Mills, D. (2003). Assessing model fit by cross-validation. *Journal of Chemical Information and Computer Sciences, 43*(2), 579–586. https://doi.org/10.1021/ci025626i

Hirschfeld, L., Swanson, K., Yang, K., Barzilay, R., & Coley, C. W. (2020). Uncertainty quantification using neural networks for molecular property prediction. *Journal of Chemical Information and Modeling, 60*(8), 3770–3780. https://doi.org/10.1021/acs.jcim.0c00502

Kapoor, S., Cantrell, E. M., Peng, K., Pham, T. H., Bail, C. A., Gundersen, O. E., Hofman, J. M., Hullman, J., Lones, M. A., Malik, M. M., Nanayakkara, P., Poldrack, R. A., Raji, I. D., Roberts, M., Salganik, M. J., Serra-Garcia, M., Stewart, B. M., Vandewiele, G., & Narayanan, A. (2024). REFORMS: Consensus-based recommendations for machine-learning-based science. *Science Advances, 10*(18), eadk3452. https://doi.org/10.1126/sciadv.adk3452

Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), 100804. https://doi.org/10.1016/j.patter.2023.100804

Kennard, R. W., & Stone, L. A. (1969). Computer aided design of experiments. *Technometrics, 11*(1), 137–148. https://doi.org/10.1080/00401706.1969.10490666

Krstajic, D., Buturovic, L. J., Leahy, D. E., & Thomas, S. (2014). Cross-validation pitfalls when selecting and assessing regression and classification models. *Journal of Cheminformatics, 6*, Article 10. https://doi.org/10.1186/1758-2946-6-10

Kuhn, M. (2008). Building predictive models in R using the caret package. *Journal of Statistical Software, 28*(5), 1–26. https://doi.org/10.18637/jss.v028.i05

Lang, M., Binder, M., Richter, J., Schratz, P., Pfisterer, F., Coors, S., Au, Q., Casalicchio, G., Kotthoff, L., & Bischl, B. (2019). mlr3: A modern object-oriented machine learning framework in R. *Journal of Open Source Software, 4*(44), 1903. https://doi.org/10.21105/joss.01903

Livingstone, D. J., & Salt, D. W. (2005). Judging the significance of multiple linear regression models. *Journal of Medicinal Chemistry, 48*(3), 661–663. https://doi.org/10.1021/jm049111p *(Metadata verified only.)*

Martin, T. M., Harten, P., Young, D. M., Muratov, E. N., Golbraikh, A., Zhu, H., & Tropsha, A. (2012). Does rational selection of training and test sets improve the outcome of QSAR modeling? *Journal of Chemical Information and Modeling, 52*(10), 2570–2578. https://doi.org/10.1021/ci300338w *(Metadata verified only.)*

Mauri, A., & Bertola, M. (2022). Alvascience: A new software suite for the QSAR workflow applied to the blood–brain barrier permeability. *International Journal of Molecular Sciences, 23*(21), 12882. https://doi.org/10.3390/ijms232112882 *(Verified via subagent retrieval of the vendor/publisher record; title wording should be re-checked before citation.)*

Muratov, E. N., Bajorath, J., Sheridan, R. P., Tetko, I. V., Filimonov, D., Poroikov, V., Oprea, T. I., Baskin, I. I., Varnek, A., Roitberg, A., Isayev, O., Curtarolo, S., Fourches, D., Cohen, Y., Aspuru-Guzik, A., Winkler, D. A., Agrafiotis, D., Cherkasov, A., & Tropsha, A. (2020). QSAR without borders. *Chemical Society Reviews, 49*(11), 3525–3564. https://doi.org/10.1039/D0CS00098A

Norinder, U., Carlsson, L., Boyer, S., & Eklund, M. (2014). Introducing conformal prediction in predictive modeling. A transparent and flexible alternative to applicability domain determination. *Journal of Chemical Information and Modeling, 54*(6), 1596–1603. https://doi.org/10.1021/ci5001168

OECD. (2014). *Guidance document on the validation of (quantitative) structure-activity relationship [(Q)SAR] models* (OECD Series on Testing and Assessment No. 69). OECD Publishing. https://doi.org/10.1787/9789264085442-en *(Originally issued 2007 as ENV/JM/MONO(2007)2. Document text not retrieved.)*

Ojha, P. K., Mitra, I., Das, R. N., & Roy, K. (2011). Further exploring r_m² metrics for validation of QSPR models. *Chemometrics and Intelligent Laboratory Systems, 107*(1), 194–205. https://doi.org/10.1016/j.chemolab.2011.03.011 *(Metadata verified only; Crossref title string drops the sub/superscript.)*

Rácz, A., Bajusz, D., & Héberger, K. (2015). Consistency of QSAR models: Correct split of training and test sets, ranking of models and performance parameters. *SAR and QSAR in Environmental Research, 26*(7–9), 683–700. https://doi.org/10.1080/1062936X.2015.1084647 *(Metadata verified only.)*

Roy, K., Kar, S., & Ambure, P. (2015). On a simple approach for determining applicability domain of QSAR models. *Chemometrics and Intelligent Laboratory Systems, 145*, 22–29. https://doi.org/10.1016/j.chemolab.2015.04.013 *(Metadata verified only.)*

Roy, K., Mitra, I., Kar, S., Ojha, P. K., Das, R. N., & Kabir, H. (2012). Comparative studies on some metrics for external validation of QSPR models. *Journal of Chemical Information and Modeling, 52*(2), 396–408. https://doi.org/10.1021/ci200520g *(Metadata verified only.)*

Roy, P. P., Paul, S., Mitra, I., & Roy, K. (2009). On two novel parameters for validation of predictive QSAR models. *Molecules, 14*(5), 1660–1701. https://doi.org/10.3390/molecules14051660

Roy, P. P., Paul, S., Mitra, I., & Roy, K. (2010). Correction: Roy et al. On two novel parameters for validation of predictive QSAR models. Molecules 2009, 14, 1660–1701. *Molecules, 15*(1), 604–605. https://doi.org/10.3390/molecules15010604

Rücker, C., Rücker, G., & Meringer, M. (2007). y-Randomization and its variants in QSPR/QSAR. *Journal of Chemical Information and Modeling, 47*(6), 2345–2357. https://doi.org/10.1021/ci700157b

Sahigara, F., Mansouri, K., Ballabio, D., Mauri, A., Consonni, V., & Todeschini, R. (2012). Comparison of different approaches to define the applicability domain of QSAR models. *Molecules, 17*(5), 4791–4810. https://doi.org/10.3390/molecules17054791 *(Metadata verified only.)*

Santiago, C. B., Guo, J.-Y., & Sigman, M. S. (2018). Predictive and mechanistic multivariate linear regression models for reaction development. *Chemical Science, 9*(9), 2398–2412. https://doi.org/10.1039/C7SC04679K *(Metadata verified only.)*

Schüürmann, G., Ebert, R.-U., Chen, J., Wang, B., & Kühne, R. (2008). External validation and prediction employing the predictive squared correlation coefficient — Test set activity mean vs training set activity mean. *Journal of Chemical Information and Modeling, 48*(11), 2140–2145. https://doi.org/10.1021/ci800253u *(Metadata verified only.)*

Sheridan, R. P. (2013). Time-split cross-validation as a method for estimating the goodness of prospective prediction. *Journal of Chemical Information and Modeling, 53*(4), 783–790. https://doi.org/10.1021/ci400084k *(Metadata verified only.)*

Shi, L. M., Fang, H., Tong, W., Wu, J., Perkins, R., Blair, R. M., Branham, W. S., Dial, S. L., Moland, C. L., & Sheehan, D. M. (2001). QSAR models using a large diverse set of estrogens. *Journal of Chemical Information and Computer Sciences, 41*(1), 186–195. https://doi.org/10.1021/ci000066d *(Note: the commonly cited DOI 10.1021/ci000056e does not exist — see §7.1. Metadata verified only.)*

Sigman, M. S., Harper, K. C., Bess, E. N., & Milo, A. (2016). The development of multidimensional analysis tools for asymmetric catalysis and beyond. *Accounts of Chemical Research, 49*(6), 1292–1301. https://doi.org/10.1021/acs.accounts.6b00194 *(Metadata verified only.)*

Sushko, I., Novotarskyi, S., Körner, R., Pandey, A. K., Cherkasov, A., Li, J., Gramatica, P., Hansen, K., Schroeter, T., Müller, K.-R., Xi, L., Liu, H., Yao, X., Öberg, T., Hormozdiari, F., Dao, P., Sahinalp, C., Todeschini, R., Polishchuk, P., … Tetko, I. V. (2010). Applicability domains for classification problems: Benchmarking of distance to models for Ames mutagenicity set. *Journal of Chemical Information and Modeling, 50*(12), 2094–2111. https://doi.org/10.1021/ci100253r *(Metadata verified only.)*

Tetko, I. V., Sushko, I., Pandey, A. K., Zhu, H., Tropsha, A., Papa, E., Öberg, T., Todeschini, R., Fourches, D., & Varnek, A. (2008). Critical assessment of QSAR models of environmental toxicity against *Tetrahymena pyriformis*: Focusing on applicability domain and overfitting by variable selection. *Journal of Chemical Information and Modeling, 48*(9), 1733–1746. https://doi.org/10.1021/ci800151m

Topliss, J. G., & Costello, R. J. (1972). Chance correlations in structure-activity studies using multiple regression analysis. *Journal of Medicinal Chemistry, 15*(10), 1066–1068. https://doi.org/10.1021/jm00280a017 *(Metadata verified only.)*

Topliss, J. G., & Edwards, R. P. (1979). Chance factors in studies of quantitative structure-activity relationships. *Journal of Medicinal Chemistry, 22*(10), 1238–1244. https://doi.org/10.1021/jm00196a017 *(Metadata verified only.)*

Tropsha, A. (2010). Best practices for QSAR model development, validation, and exploitation. *Molecular Informatics, 29*(6–7), 476–488. https://doi.org/10.1002/minf.201000061 *(Metadata verified only.)*

Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics, 7*, Article 91. https://doi.org/10.1186/1471-2105-7-91

Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic learning in a random world*. Springer. https://doi.org/10.1007/b106715 *(Crossref record has no author metadata; authorship taken from the book.)*

Zhang, Y., & Ling, C. (2018). A strategy to apply machine learning to small datasets in materials science. *npj Computational Materials, 4*, Article 25. https://doi.org/10.1038/s41524-018-0081-z *(Metadata verified only.)*

**Mentioned but NOT verified — do not cite from this document:** Cawley, G. C., & Talbot, N. L. C. (2010), *Journal of Machine Learning Research, 11*, 2079–2107 (no DOI); Pedregosa et al. (2011), scikit-learn, *JMLR, 12*, 2825–2830 (no DOI); the MAPIE and crepes conference papers; Walsh et al. (2021), DOME recommendations.
