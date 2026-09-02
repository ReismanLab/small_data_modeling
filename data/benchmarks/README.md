# External benchmark suite

Datasets from four review/methods papers, assembled so that this app's workflow
can be run against published models and the published numbers compared.

**Nothing here is downloaded yet.** This folder holds the *manifest* — what
exists, what it measures, where it lives, and what the original authors reported.
`DOWNLOAD.md` tells you what to fetch and where to put it. Downloads go to
`raw/`, which is gitignored.

Abbreviations used throughout: **ee** enantiomeric excess; **er** enantiomeric
ratio; **ΔΔG‡** difference in activation free energy between competing pathways
(the selectivity target); **ΔG‡** activation free energy; **MLR/MVLR/MVL**
multivariate linear regression; **CV** cross-validation; **LOO** leave-one-out;
**RF** random forest; **GB** gradient boosting; **NN** neural network; **KRR**
kernel ridge regression; **GP** Gaussian process; **HTE** high-throughput
experimentation; **SI** supporting/supplementary information; **DFT** density
functional theory; **xTB** extended tight-binding (GFN2-xTB); **AQME** Automated
Quantum Mechanical Environments; **ROBERT** the automated ML package of
Dalmau & Alegre-Requena; **COBRA** the Cao/Cavallo descriptor + MLR package;
**Kraken** the monodentate phosphine descriptor library; **SHAP** SHapley
Additive exPlanations; **%V_bur** percent buried volume.

## The four source papers

| key | citation | what it is | new data of its own? |
|---|---|---|---|
| `chemsci` | Dalmau, Sigman & Alegre-Requena, *Chem. Sci.* 2025, **16**, 8555. [10.1039/D5SC00996K](https://doi.org/10.1039/D5SC00996K) | methods paper: non-linear ML in low-data regimes, benchmarked on 11 literature datasets A–K | no new labels; ships curated input CSVs for all 11 |
| `robert` | Dalmau & Alegre-Requena, *WIREs Comput. Mol. Sci.* 2024, **14**, e1733. [10.1002/wcms.1733](https://doi.org/10.1002/wcms.1733) | software paper for ROBERT, benchmarked on 6 literature datasets A–F + 3 more | one new set: 23 oxazolone–Pd quantum yields |
| `sciadv` | Haas, Kalyani & Sigman, *Sci. Adv.* 2025, **11**, eadt3013. [10.1126/sciadv.adt3013](https://doi.org/10.1126/sciadv.adt3013) | tutorial review on sparse-data modelling; 14 worked case studies | **none** — every case is adapted from an earlier paper |
| `acscatal` | Dalmau, García-Abellán & Alegre-Requena, *ACS Catal.* 2026, **16**, 1. [10.1021/acscatal.5c06439](https://doi.org/10.1021/acscatal.5c06439) | viewpoint on best practice in homogeneous catalysis | **no experimental labels** — descriptors and chemical space only |

## What the counting comes to

- **30 entries** in `sources.csv`.
- **28 of them carry experimental or computed labels** (ee/ΔΔG‡, yield,
  conversion, rate constant, activation barrier, selectivity ratio, quantum
  yield, emission energy/lifetime, aqueous solubility, trajectory class).
- **2 carry descriptors only, no labels**: the 25,048-substrate Enamine aryl
  bromide space, and the Weix substrate scope used purely as a chemical-space
  overlay.
- **Sizes span 17 to 4608 data points.** About 14 entries are ≤ 50 points, i.e.
  the regime this app is built for; **10 of those sit in the 17–29 range** that
  matches BUNNY Case Study I (17 ligands).
- **Label type is dominated by ΔΔG‡ and ee/er** (about a dozen entries), then
  yield or conversion (9), then rate constants (2), then activation barriers,
  quantum yield, emission properties, solubility and trajectory class.
- Two papers overlap heavily: `chemsci` A/F/I/J/K are the same primary datasets
  as `robert` A/B/C/D/E. `sciadv` case 7 and `acscatal` case B are the same
  Biscoe/Sigman *Science* 2018 paper. `sources.csv` has one row per distinct
  dataset with cross-reference columns, so nothing is double-counted.

## Files here

| file | contents |
|---|---|
| `sources.csv` | one row per distinct dataset: system, primary citation, n, label, units, task, descriptors, where the data lives |
| `reported_models.csv` | the best model the original authors reported for each dataset — algorithm, chosen descriptors, headline statistics |
| `chemsci_results.csv` | the `chemsci` paper's own benchmark tables S3/S4/S5 verbatim: scaled RMSE for 10×5-fold CV and external test, and ROBERT score, for RF/GB/NN/MVL on A–H |
| `robert_runs.csv` | **extracted from the downloaded archive** — all 32 `chemsci` runs (8 datasets × 4 algorithms), with n, descriptors, CV/test/external R², MAE, RMSE, scaled RMSE, score, sorted-CV folds, y-distribution, outliers and warnings |
| `robert_2024_runs.csv` | **extracted from the downloaded archive** — the 9 `robert` runs (6 benchmarks + 2 SMILES workflows + the Pd discovery), with algorithm, train:validation split, descriptors before and after the PFI filter, metrics and score. This is Table S7's content |
| `libraries.csv` | the public descriptor libraries these papers draw on (Kraken, carboxylic acids, alkyl amines, aryl bromides, COBRA, Enamine Ar–Br) |
| `REPRODUCTION.md` | the plan for running this app against the benchmarks: the ingest blocker and the chosen fix, the exact three-way comparison targets for datasets A and F, protocol differences to control for, and the COBRA battery check |
| `DOWNLOAD.md` | manual download instructions, archive by archive |
| `raw/chemsci/` | datasets A–H, each with four ROBERT runs (MVL, NN, RF, GB) and full CURATE/GENERATE/PREDICT/VERIFY output |
| `raw/robert/` | `Benchmark/A–F`, `SMILES_workflows/A–B`, `Pd_workflow`, each with the input CSV, the submitted shell script and full ROBERT output |

## Verification status — read this before trusting a number

Every row in `sources.csv` and `reported_models.csv` carries a `verified`
column. It means:

- `text` — the value was read in the text of the paper or its SI and is quoted.
- `inferred` — deduced from constraints in the text (e.g. dataset sizes bounded
  by overlapping ranges), not stated anywhere.
- `unverified` — the value is printed inside a raster figure, or the paper is
  closed access with no open-access copy, and could not be read.

**Both Zenodo archives are now unpacked under `raw/`, and everything they could
settle has been settled.** Two gaps closed completely:

- **Per-dataset n and descriptor counts for `chemsci` A–H** were read directly
  out of the deposited CSVs. They are now `text`-verified, and the earlier
  inference was wrong in one place: A = 18 and B = 19, not the other way round.
- **ROBERT's per-example results** — algorithm, training fraction, descriptor
  count before and after the PFI filter, and score — were read out of the
  deposited `PREDICT_data.dat` and `ROBERT_report.pdf` files. This is Table S7's
  content. See `robert_2024_runs.csv`.

Remaining gaps, in order of how much they matter:

1. **`chemsci` dataset G is traced one link, but its primary publication is
   still unidentified.** `G.csv` is 44 zirconium complexes, `01_Zr`…`44_Zr`, with
   two buried-volume descriptors and a single ΔG — and it reproduces COBRA's own
   bundled `HQ-example.csv` exactly (z-scored with the sample standard deviation;
   max deviation 0.037, residual exactly √(43/44)). So it is the largest of
   COBRA's 29 datasets and the one they ship as their demonstration case. The
   best candidate for the ultimate source is Falivene, Cavallo & Talarico,
   *ACS Catal.* 2015, **5**, 6815 — but that paper is **not cited in COBRA's
   reference list** and its Zr count could not be established, so it stays a
   candidate. Opening COBRA's supplemental Table S1 in a browser would finish it;
   both it and the ACS SI return empty bodies to automated fetching.
2. Several closed-access primary papers (Engl 2017, Park 2018, Zhao 2018,
   van Dijk 2023) yielded no headline statistics at all.
3. The `chemsci` archive contains **A–H only**. Datasets I, J and K — the larger
   sets used for the dataset-size study in Figures S10/S11 — were not deposited.
   They are the same systems as `robert` benchmarks C, D and E, whose CSVs *are*
   in the ROBERT archive, so nothing is actually lost.

## Two corrections found while assembling this

Citations that circulate wrongly and are correct here:

- Doyle, *JACS* 2021, 143, 15873 is **10.1021/jacs.1c08105**.
- Maley (Ess), *PCCP* 2021, 23, 12309 is **10.1039/D1CP00612F**.
- Milo, *Nat. Chem.* 2019, 11, 543 is **10.1038/s41557-019-0258-1**.
- Terrones (Kulik), *Chem. Sci.* 2023, 14, 1419 is **10.1039/D2SC06150C**.
- Engl, *JACS* 2017, 139, 13117 is **10.1021/jacs.7b06947**, and has a published
  Correction (*JACS* 2018, **140**, 18227) fixing SI equations 5 and 7 — use the
  corrected SI. Piou (Paton), *JACS* 2017, 139, 1296 likewise has a Correction
  (*JACS* 2020, **142**, 7709).

## What the downloaded archives showed

Four things came out of the run logs that are not in either paper, and all four
bear on decisions already recorded in `CLAUDE.md`.

**The `chemsci` A–H datasets are tiny and very low-dimensional.** Verified row
and column counts:

| | A | B | C | D | E | F | G | H |
|---|---|---|---|---|---|---|---|---|
| rows | 18 | 19 | 21 | 21 | 26 | 29 | 44 | 44 |
| descriptor columns | 3 | 4 | 3 | 5 | 4 | 3 | 2 | 4 |
| descriptors actually used | 3 | 4 | **2** | **4** | 4 | 3 | 2 | 4 |

C and D are the two where a descriptor was dropped by the |r| > 0.7 filter,
exactly as the ESI says. Note that these are *pre-selected* descriptor sets — the
authors handed ROBERT 2–5 columns, not a library of 500 — so the benchmark
measures algorithm choice, not descriptor search. That is a materially easier
problem than the one this app solves, and the comparison should say so.

**The de novo predictions in dataset H collapse, and the paper's framing hides
it.** Internal test R² is 0.76, but on the 7 genuinely held-out couplings:

| | MVL | NN | RF | GB |
|---|---|---|---|---|
| external test R² | **0.38** | 0.25 | 0.19 | 0.14 |
| external RMSE (ln k) | 2.1 | 2.2 | 2.5 | 2.5 |

The paper reports the de novo comparison as "RMSE 5.32 vs 5.31 M⁻¹ min⁻¹" — in
raw k, where the two models look identical and fine. In ln k, the modelled
quantity, both explain little of the external variance. This is the same lesson
as the Q² vs R² gap recorded in `CLAUDE.md`: the statistic and the units chosen
for display decide what the reader concludes.

**Every dataset is non-uniform in y, several severely.** Dataset G — the
best-scoring one in the whole benchmark — has 1 point in the first quartile and
28 in the fourth. F has 1 versus 13. ROBERT flags these as moderate warnings and
still awards G an 8/10. A model fitted on that distribution is being scored
almost entirely on one end of its range.

**The two buried-volume descriptors are strongly collinear.** ROBERT reports
r up to 0.84 (R² 0.70) between `N%VBp` and `N%VBd` in B and D, and between
`N%VBp` and `Nσyy` in C. In a 19-point, 4-descriptor model that is well past the
R² = 0.5 pairwise limit `sparse_mlr` enforces here.

## Relevance to this repo

Six entries sit at BUNNY Case Study I scale (17–29 ligands) with ΔΔG‡ or ee as
the target and a published linear equation to reproduce: `cu_atrp_liu`,
`ni_styrene_oxide_doyle`, `rh_cp_ch_paton`, `rh_nicotinate_karimov`,
`cpa_transfer_hydrogenation_liles`, `negishi_newhouse_nn`. Those are the natural
first targets for the M1c-style coefficient comparison.

**None of these files can be ingested by the app as they stand** — an earlier
version of this README claimed otherwise and was wrong. Three checks block them,
in series, and they were verified by reading the code:

1. `ingest.detect_columns` identifies the ligand column by **RDKit-parsing its
   contents**, not by its name. These files carry bare names (`bpy`, `Me6TREN`,
   `TPMANMe2`), so `chem.smiles_fraction` returns 0, no ligand column is found,
   and `ingest.validate` returns `NO_LIGAND_COLUMN` at `error` severity.
   `sessions.set_mapping` then sets `can_proceed = False` and never writes
   `clean.csv`.
2. The target column names (`G_Exp`, `ddG`, `NddG≠`) match neither the `ee` nor
   the `yield` pattern, so there is no modellable outcome.
3. **The descriptor matrix only ever comes from a feature library.**
   `features.build_matrix(ligands, set_keys, ...)` raises on an empty `set_keys`,
   and every column it produces is `f"{key}::{column}"` from a folder under
   `data/features/`. There is no code path in which a numeric column of the
   uploaded table becomes a model feature — `ingest` records such columns as
   `numeric_other`, which is written once and read nowhere.

That third point is the substantive one: these benchmarks are *bring-your-own-
descriptor* tables, and the app is built around library lookup keyed on
canonical SMILES. Closing that gap is a design decision, not a config change.
See `REPRODUCTION.md` for the options and the chosen route.

`raw/chemsci/H/` is the fuller test: 44 rows, a 4-term equation whose
coefficients are printed in the `chemsci` text, a 7-row prospective set in
`H_test.csv`, and a known honest failure on that prospective set to reproduce.

`amide_coupling_haas` (n = 44, ln k, four-term MLR with all four coefficients
published in the `chemsci` paper's own text, plus a 7-point de novo external set
and machine-readable data on PubMed Central) is the single best-documented
reproduction target in the suite — it is the only one where the target values,
the descriptors, the model equation, the test statistic and a held-out
prospective set are all openly available.
