# CLAUDE.md

Context for working on this repository. Read `PLAN.md` for milestones and
`VERIFY.md` for how to distrust the code; this file is the things you should not
have to rediscover.

## What this is for

A pipeline a non-programmer can drive from a browser, correlating **N,N-bidentate
ligand** descriptors with enantioselectivity and yield, with a provenance chain
good enough that any number can be traced back to the data and code that made it.

**"NN" means N,N-bidentate ligands, not neural networks.** The folder name has
misled before. Model families are chosen for 25–60 ligand datasets: sparse
linear, trees, Gaussian processes.

Machine learning is **delegated to ROBERT** (`pip install robert`,
Dalmau & Alegre-Requena, *WIREs Comput. Mol. Sci.* 2024, 14, e1733). What lives
here is what has no equivalent elsewhere: descriptor-library management, ΔΔG‡
handling, stereochemical integrity, chemically meaningful splits, experimental
noise as a ceiling on model quality, and the provenance chain over all of it.

Validation target is the **BUNNY paper** — the user's own:
Gutiérrez-Valencia, Schleinitz, Wild et al., *ACS Catal.* 2026,
[10.1021/acscatal.6c02585](https://doi.org/10.1021/acscatal.6c02585); dataset
[10.5281/zenodo.19224101](https://doi.org/10.5281/zenodo.19224101). Its SI is
the source for every convention below. Full attribution in `REFERENCES.md`.

## Standing instruction

**Keep the code as simple as possible.** This is a tool for chemists, not a
framework. Prefer a readable function over a clever one. Comments should explain
*why* a guard exists, because the guards are the point — most of them exist
because a specific silent failure was found and fixed.

## Domain facts that cost time to rediscover

**ΔΔG‡ is the modelling target**, ee shown alongside:

```
ΔΔG‡ = R·T·ln[(100 + ee) / (100 − ee)]      R = 1.987204259e-3 kcal/mol/K
                                             T = 298.15 K
```

Verified against SI Table S15: +71% ee → 1.04, −79% → −1.26 kcal/mol. **Sign
convention: positive is the enantiomer obtained with an (R,R) ligand.** The
transform diverges at 100% ee, which is refused outright — a measurement of
exactly 100% is a detection limit, not a number.

`R_KCAL` is written as `8.314462618 / 4184` — the SI-exact gas constant over the
thermochemical calorie — so its digits cannot drift from their source. **The
paper truncated R to 0.001987**, so its own `ddg` column runs 1.03e-4 lower in
relative terms (≤1.6e-4 kcal/mol over Case Study I). Chemically irrelevant, but
larger than a float tolerance, so **M1c's coefficient comparison must allow for
it**. Table S15 quotes two decimals and cannot tell the constants apart;
`test_ddg_agrees_with_the_papers_own_ddg_column` can, by checking that rescaling
with their R reconciles the two columns exactly. That test reads
`data/incoming/hydride_...xlsx` and skips when it is absent.

**Ligand identity is the RDKit canonical SMILES.** Everything keys on it:
descriptor lookup, coverage, replicate grouping, split grouping, enantiomer
detection. There is deliberately no text-matching fallback — `c1ccncc1` and
`C1=CC=CN=C1` are the same pyridine and text comparison says otherwise, which
presents as "ligand missing from the library" rather than as a broken tool.
Canonicalisation does **not** unify tautomers, protonation states or salts;
`backend/matching.py` diagnoses those.

**The three BUNNY libraries** (`data/features/bunny_{nih2,nif2,free_ligand}/`),
1068 rows each:

| | columns | condensations |
|---|---|---|
| `bunny_nih2` (square planar) | 515 | Boltz, min, max, low_E |
| `bunny_nif2` (tetrahedral) | 515 | Boltz, min, max, low_E |
| `bunny_free_ligand` | 252 | min, max, **avg** |

Ligand column is `SMILES`, names in `id`, classes in `ligand_class`. They ship
as `.xlsx` (~4.9 MB each), not CSV or parquet. The free
ligand uses an unweighted mean, not a Boltzmann average, so its descriptors are
**not** comparable with the complexes condensation-for-condensation. It is also
not a relaxed structure: single points on the complex geometry with the metal
deleted.

**BUNNY stores one enantiomer per constitution; the experimental sheets record
the one actually used.** Measured 2026-08-26 on `bunny_nih2`: of 440 chiral
entries, 436 (99.1%) have no mirror image in the library. Sensible — achiral
scalar descriptors are identical for both enantiomers, so storing both is
redundant. But the case-study sheets record the configuration that went in the
flask, so **descriptor lookup must fold enantiomers onto the library's stored
configuration or ligands simply vanish.** On `CS1_combined_ddg_yield_cut` this is
4 of 17 ligands: coverage reports 13/17 in all three libraries, and
`features.diagnose_absent` correctly names the cause as `stereochemistry` with
`n_genuinely_absent: 0` for every one.

**Descriptor lookup therefore folds enantiomers** — `FeatureSet.resolve` falls
back to the mirror image on a miss, on by default, `rows_for(...,
fold_enantiomers=False)` to switch off. For a descriptor that is invariant under
reflection this is *exact*, not an approximation.

**48 of the 512 descriptors are not invariant, and are not transferred.**
Reflection permutes the octant and quadrant labels: `%Vbur_Ni_octant_+,+,+` for
an (R,R) ligand is a different octant for the (S,S) one. Which permutation
depends on BUNNY's own axis convention, which cannot be recovered from a SMILES,
so `rows_for` blanks those 32 octant + 16 quadrant columns for a mirror-resolved
ligand and the ordinary missing-descriptor path takes over. Consequence on
`CS1_combined_ddg_yield_cut`:

| set | covered, all descriptors | mirror-resolved | note |
|---|---|---|---|
| `bunny_nih2` | 13/17 | 4 | the 4 are blank in 48 handed columns |
| `bunny_nif2` | 13/17 | 4 | same |
| `bunny_free_ligand` | **17/17** | 4 | has no octant/quadrant descriptors |

All four descriptors in the published Case Study I equations
(`NMR_shift_C2_min`, `%Vbur_Ni_3.5Å_min`, `SASA_surface_area(Å²)_max`,
`Sterimol_B5_N2_Ni(Å)_morfeus_min`) are handedness-invariant, so **M1c has all 17
ligands**. Folding is always recorded — `build_matrix`'s manifest names the
ligands served this way and the columns it cost them.

**The two complexes are not interchangeable.** SI §6.1.4: NiH₂ gave the best
Case Study I models (test MAE 0.10 kcal/mol vs 0.19 NiF₂, 0.17 free ligand),
while Case Study II's retained models all used NiF₂. Comparing descriptor sets
is a real experiment, not a formality.

**N1/N2 convention** (SI §4.3.1): N2 is the sterically bulkier position by
buried-volume hemispheres with Ni at the centre of a 5 Å sphere; C1/C2 follow
their nitrogens. **Exception:** for PyOx ligands N1 is the aromatic nitrogen and
N2 the aliphatic one.

**Descriptor names vary along four axes**, which `backend/names.py` parses to
build swap groups: conformer condensation, site (N1/N2/C1/C2/Ni), buried-volume
radius (2.0–4.0 Å), and model complex. **Groups overlap** — a descriptor is a
sibling along every axis at once, and refinement uses the union.

Column names contain commas, parentheses and non-ASCII (`%Vbur_Ni_octant_–,+,–_min`,
`SASA_surface_area(Å²)_max`). They are sanitised reversibly before anything else
sees them; never mangle them irreversibly.

**There are two hold-out statistics and they are not interchangeable.**
`metrics.score()["r2"]` references the held-out set's **own** mean - this is what
`sklearn.r2_score` reports, so it is the number comparable with a published
R²_test. `metrics.q2_external()` references the **training** mean, and is what
`validity.assess` uses for the verdict. On a real 17-ligand run they differed by
**0.63** (Q² 0.40 against R² −0.23: "explains 40% of the variance" versus "worse
than useless"). The model card used to show one and the parity plot the other,
both labelled "hold-out R2", which is how a gap that size went unnoticed. Both
are now shown side by side, and a gap over 0.1 raises a warning. A gap means the
held-out ligands are not centred like the training set - too few of them, or a
split that put the extremes on one side.

**The descriptor limit is one per three training rows** (`workflows.descriptor_cap`,
`ROWS_PER_DESCRIPTOR = 3`), applied to **every** selector and reported with its
reason. It used to live inside `_forward_bic`'s loop condition, where it silently
overrode each selector's own `max_features`: with 17 training ligands the cap is
5, so forward-BIC's 6 and LASSO's 12 both became 5 and every model looked as
though it had independently chosen 5 descriptors. It is overridable per run
(`spec["max_descriptors"]`, blank in the interface = the default), and raising it
above the guard is recorded and flagged rather than applied quietly.

**The hold-out fraction is one run-level decision, 80/20 by default, and three of
the seven splits cannot act on it.** It used to live only in each split's registry
`params`, and `expandWorkflows` sent `split_params: {}` for everything, so the
fraction was whatever the registry default happened to be and there was no way to
change it — the same trap as the group column and the chemist's descriptor list
before them. It is now `spec["test_size"]`, cleaned by
`workflows.clean_test_size` (refused outside 0.05–0.5, since a hold-out of 90%
leaves two training rows) and injected by `pipeline.run` through
`workflows.apply_test_size`, with `setdefault`, so an explicit per-split value
still wins. Which splits can follow it is `SPLITS[...]["honours_test_size"]`:

| | follows the fraction |
|---|---|
| `random`, `y_equidistant`, `stratified_outcome` | yes — as a target |
| `scaffold`, `cluster` | approximately: whole scaffolds and clusters move together |
| `kennard_stone` | approximately: it rounds a *molecule* count, and rows follow |
| `leave_group_out` | **no** — the held-out group decides the size |
| `all_train` | **no** — there is no hold-out |

A split that cannot follow it is **not given the parameter**, because a parameter
recorded but never acted on is worse than an absent one: the manifest would say
0.2 for a split that held out a third. Even where it is followed it is a target
and not a guarantee — whole ligands move together and the training set is never
left below 5 rows — so **every split records `requested_test_size`,
`achieved_test_fraction` and a `test_size_note` when the two differ by more than
two points**, and `results["hold_out"]` collects them per workflow for the
interface to state. Verified on 17 real ligands: 70/30 gave 12 train / 5 test
(0.294) for `random` and `y_equidistant`, and `all_train` recorded 0 of 17 with
the reason.

**The hold-out split and the train/validation split are different objects, and
the second was the neglected one.** The hold-out is the outer split, configured
per workflow, grouped by ligand. The train/validation split is the *inner* loop:
it scores every candidate, picks the descriptors, and drives the swap search.
`GroupKFold(n_splits=k)` was constructed with **no `shuffle` and no
`random_state`**, so:

- the fold assignment fell out of the **row order of the spreadsheet**;
- the seed had no effect on it at all, which made the variability invisible as
  well as unaddressed;
- nothing balanced the outcome across folds, so a fold could hold only low-ee
  ligands and its model be fitted on a truncated range.

Measured on 13 real ligands with selection refitted per fold, CV R² ran from
**−0.53 to +0.69** over fold assignments — spread 1.22, sd 0.17, i.e. more than
the signal. Three things follow.

- **Balancing the folds on the outcome does not fix it.** Measured over 60
  assignments: unbalanced 0.487 ± **0.172**, balanced 0.468 ± **0.219** —
  marginally *worse*, about 3 standard errors, so not noise. Forcing an extreme
  ligand into every fold puts a hard case in every fold. Balancing is kept
  (`cv_folds` balances by default) because it makes each fold's score
  interpretable and stops a fold being fitted on a truncated range, **not**
  because it stabilises anything. Do not claim otherwise.
- **Averaging over repeats helps, sub-√n.** The repeats share the data, so the
  mean of 5 still varied by 0.155 sd over 40 independent tries against the 0.098
  that √5 would predict.
- **Leave-one-ligand-out has no arbitrary choice at all** — +0.5411 for every
  seed, exactly — and on 13 ligands costs 13 fits against 25 for five repeats of
  5-fold, so it is stabler *and* cheaper. `modeling.choose_cv` therefore selects
  it below `LOO_MAX_LIGANDS = 25`, records the reason, and 5-fold × 5 repeats
  above that.

**The inner protocol is chosen once from the ligand count and then left alone.**
It is deliberately not tunable, and `spec["cv_folds"]` is an override rather than
a knob to optimise: choosing the fold assignment that scores best is exactly how
an optimistic estimate is manufactured. `results["cross_validation"]` records
folds, repeats, the reason, and `tuned: false`.

**Consequence for refinement:** `min_gain` was a flat 0.005 while the criterion's
own sd across fold assignments was ~0.17 — thirty times larger — so swaps were
being accepted for nothing. It is now the standard error of the criterion over
`n_repeats` assignments, measured on the starting model and reported as
`criterion_noise_std` and `min_gain_reason`.

**`stratified_outcome` is not the paper's y-equidistant split, and both now
exist.** `y_equidistant` (default, BUNNY SI §6.1.2) orders ligands by outcome and
takes every k-th, so coverage of the range is exactly even and the seed only
shifts the starting offset. `stratified_outcome` bins ligands and samples at
random inside each bin: approximately even coverage, a different partition for
every seed. They were being conflated in conversation; the code now labels the
binned one "Binned by outcome, random within each bin" and points at the other.

**Kennard-Stone is the interpolation split, and it is the opposite of the
scaffold one.** A maximin greedy walk: start from the two furthest-apart
molecules, then repeatedly add the one whose *nearest* already-chosen neighbour
is furthest away. Any prefix is therefore a maximally spread subset, which is
what lets one function serve every hold-out fraction, and it is
**deterministic** — `np.argmax` takes the first maximum, so there is no seed and
no tie-breaking randomness. Three things about it are load-bearing.

- **It standardises first, inside the algorithm.** Euclidean distance on raw
  descriptors is decided by whichever column carries the largest units — the
  same argument that marks ridge, kNN and a Gaussian process `needs_scaling`.
  Here it is not a preprocessing *choice*, it is part of the method, so
  `_standardised_by_molecule` does it and `record["standardised"]` says so.
- **It walks molecules, not rows.** Replicate rows sit at distance zero from
  each other, so a row-wise walk spends its first picks on duplicates. Measured
  on a 12-molecule × 2-row table: 9 train / 3 test molecules, 18/6 rows,
  achieved fraction exactly 0.25, no molecule on both sides.
- **The hold-out is *inside* the training coverage**, which is the whole point
  and is also the thing a chemist could misread. It measures interpolation among
  the ligands you have, not extrapolation to new families — that is what
  `scaffold` asks. Asserted numerically rather than described: held-out
  molecules sat 1.367 from their nearest training molecule against 2.473 for
  training molecules from theirs. It does see the descriptor values of the
  molecules it holds out, which is inherent to a design-space method, but never
  the outcome, so it cannot manufacture a correlation.

The three "approximate" splits used to share one hard-coded phrase for why the
fraction was missed — "whole groups move together" — written for the scaffold
split and simply false of Kennard-Stone, which rounds a molecule count and has
no groups. Each registry entry now carries its own `test_size_note`, read by
both `make_split`'s achieved-fraction note and the interface's `holdOutMeta`, so
the two cannot drift.

**The train/validation loop decides by RMSE, and R2 is still reported.**
`spec["metric"]` is `rmse` (default), `mae` or `r2`, refused rather than
defaulted; `cv_scores` computes all three over the *same* repeats, so the
criterion and the reported figures describe one set of fits. Be precise about the
scope, because it is easy to expect more: **within one workflow the training rows
are fixed, so SST and n are fixed, so RMSE and R2 are both monotone in SSE and
rank candidates identically** — verified over 25 candidates on 40 rows, and
selftest reproduces its own score unchanged (0.7794 when this was written; 0.802 since the demo seed was fixed - see below). It does not change which descriptors are
selected or which swaps are accepted inside a workflow. What it changes: the
leaderboard *across* workflows, where different hold-outs mean different SST and
n (measured: R2 and RMSE disagree on 18% of random pairs), and what the number
means — an RMSE of 0.30 kcal/mol can be read against the noise floor, an R2 of
0.62 cannot. `mae` is the one option that reorders within a workflow too.
`rerank` reads the metric back off `results.json` rather than assuming, because
it is handed the results and not the spec.

**`LOO_MAX_LIGANDS` is 15, and the number is a judgement against the
measurement.** Below it the inner loop is leave-one-molecule-out. This repo's own
data says leave-one-out is *both* stabler and cheaper over the whole 13–25 band —
unique, so +0.5411 for every seed exactly, against 0.487 ± 0.172 for 5-fold over
60 assignments, and 13 fits against 25 — so in the 15–25 band the current
threshold buys a less reproducible number for more compute. It is 15 on request
and kept because k-fold is what a reader expects; **do not raise it back to 25
believing you have found a bug.** Both protocols remain selectable explicitly at
any size. The threshold was written into `app.jsx` twice as a literal 25; the
interface now reads `catalog.loo_max_molecules`.

**Ligands can be identified by name, and it is a declared alternative rather than
a fallback** (`identity.py`, `spec["identity_kind"]`). The no-text-matching rule
stands: `c1ccncc1` and `C1=CC=CN=C1` are one pyridine and text comparison says
otherwise. But **all fourteen ROBERT and Chem. Sci. benchmark datasets carry no
structure column at all** — `TPMANMe2`, `L9`, `R118`, `Rh19`, `01_Zr`,
`Ac13-N16` — so the choice there is not "structures or text", it is "text or
nothing".

- **One function computes the key on both sides.** The table and the descriptor
  store are joined on it, so a `strip()` on one side and not the other joins to
  nothing and reports every ligand as missing — the same failure from the other
  direction. `identity.key` is the only way either side may compute it.
- **Normalisation is four things**: NFKC (which strips the BOM welded to six of
  the benchmark CSVs' first header cells), outer whitespace, internal whitespace
  runs, case. **Not punctuation** — `L9` and `L-9` stay distinct, because
  guessing a hyphen is noise would be text-matching chemistry by another route.
  Case folding is the one rule that can merge labels a chemist meant to keep
  apart, so `collisions()` reports it.
- **What it costs is named from one capability list**, not restated per site:
  enantiomer folding, the scaffold split, structure drawing, the stereochemistry
  checks including invariant 6, and tautomer/salt diagnosis. The scaffold split
  **refuses** — under a name key its "scaffolds" would be the identifiers, one
  group per ligand, giving a random split presenting itself as the hardest
  available. `needs_identity` lets the interface disable it up front.
- `identity_kind` is an explicit parameter on `make_split`, not read off the
  frame: the only place to hang it on a DataFrame is `.attrs`, which pandas does
  not carry reliably through slicing.
- The key column keeps the name `ligand_smiles` under both modes, because every
  saved model, cache entry and run folder on disk reads it.

**Descriptors can come from the uploaded spreadsheet** (`features.matrix_from_table`,
`spec["descriptor_columns"]`). `X` only ever came from a curated library, and an
uploaded table's numeric columns were recorded as `ingest.numeric_other` —
written once and read nowhere. The rejected alternative was a placeholder library
with invented SMILES: no code changes, and `matrix_hash`, `diagnose_absent`,
enantiomer folding and the scaffold split would all describe a molecule that is
not the ligand. So the file is the source and **its own sha256 carries the
provenance** — there is no database version to fingerprint, and an edited
spreadsheet must be a visibly different run. `descriptor_groups` is a single
group, because a library declares its property families and a column called
`NqC-B` does not. The two sources are **mutually exclusive and refused up
front**: a library column is looked up by ligand identity while a file column is
read off the row.

**Detection was offering the target as a descriptor, and that was the worst bug
in this file.** It runs before the chemist picks the outcome, so every numeric
column — including the target — was in `numeric_other`, and `ddG` was in the
descriptor candidates of the dataset whose target is `ddG`. Accepting the
defaults would have fitted the outcome on itself: R2 = 1 and a leak with no
symptom. Anything that could be the outcome is now withheld, and the withheld
list is reported so a descriptor genuinely called `ddG_calc` can be ticked
deliberately.

**A target that is neither ee nor yield is modelled as itself**
(`ingest.GENERIC_OUTCOME`, the `outcome` column). `ee` was the only numeric slot,
so a free energy had to go in it — and `build_clean_table` then reads it as a
percentage and *derives* a ΔΔG‡ with RT·ln[(100+x)/(100−x)]. On a ddG of 0.92 that
gives **0.011 kcal/mol**, wrong by two orders of magnitude, and any |value| ≥ 100
is refused as a detection limit. Every published benchmark target is a free
energy, a barrier, a rate or a quantum yield, so without its own slot the whole
suite would be modelled through a transform written for percentages. Nothing is
derived from it.

**The reproduction works.** `chemsci F` / `robert B` is the cleanest test in the
suite because the three descriptors in the deposited file *are* the three terms
of the published equation, so there is no selection step to get wrong. Lau, Doyle
et al., *JACS* 2021 report **adjusted R² = 0.74**; OLS on all 29 rows gives
**0.7435**. Under this app's protocol: CV R² 0.61 against ROBERT 2025's published
MVL 0.60, hold-out R² 0.92, p = 0.0099. `data/benchmarks/make_tables.py` writes
one uploadable CSV per dataset (19 of 29 ready, all 14 core sets), and
`data/benchmarks/REPRODUCTION.md` holds the three-way targets.

**The screening view can show ee instead of ΔΔG‡, for reading only.** Monotone,
so the ranking never moves. The hazard is a second copy of the gas constant — the
paper truncated R to 0.001987 and ours is SI-exact — so the constants are served
in `/api/workflows` under `thermo` and a test fails if any is hard-coded in
`app.jsx`'s code. It saturates rather than overflowing (−18.8 kcal/mol, seen on a
real selection, is −100.0% ee and is marked, not hidden); the mean is averaged in
ΔΔG‡ *then* converted, since a mean of ee values would average a bounded ratio;
and the spread stays in kcal/mol, because a difference has no single ee value.

**Descriptor libraries can be downloaded** (`remote_libraries.py`,
`features.install_from_url`). 17 MolSSI libraries, catalogued with verified URLs
because none of this is documented — found by reading the site's own bundle:
`libraries.json` for the index, `{slug}/content/stats.json` for counts,
`{slug}/content/{slug}_library.xlsx` for the file. `refresh()` **reports** drift
rather than applying it. Five assumptions were wrong and all five were caught by
measuring:

- **13 of 16 ship SMILES**, under five names in three places (`Sheet1.smiles`
  lowercase, `Identifiers.SMILES`, `Identifiers.Canonical_SMILES`,
  `all_properties.SMILES`, `DFT.SMILES`). Only the three BUNNY sets are
  name-keyed. Identity is **detected per library**; assuming `name` for all of
  them would have discarded enantiomer folding, the scaffold split and structure
  drawing for thirteen.
- **They are workbooks of up to 8 sheets**, and the first is often an identifier
  block with no descriptors — `sulfonimidamides` installed with "0 descriptors"
  before `read_descriptor_workbook` chose by name, else by most numeric columns.
  The PCA sheets are excluded because they are *derived from* the descriptor
  block; the conformer sheets because they are one row per conformer.
- **`primary-amines` has `x1, x2, …` above its real header** — 172 columns, none
  numeric. Fixed by reusing `ingest.detect_header_row`, not a second copy of it.
- **`acids` is 113 MB** (all 16 total 264 MB), so installs are a background
  thread with a polled progress endpoint. The "largest is ~5 MB" claim came from
  measuring BUNNY alone.
- **The publisher's counts disagree with their files**: kraken's page says 576,
  its spreadsheet has 195. Both are carried; the table shows the file's, marked.

`anilines` has no downloadable file (six candidate names 404) and Auto-QChem
serves a loading shell and is GPL-3.0 — both listed **with the reason**, not
omitted. MolSSI's BUNNY is *newer* than the local copy (1097 vs 1068), and the
two are **not interchangeable**: 1024 of 1059 shared ligands agree to <0.1% of
range on every invariant descriptor, but ~35 were revised and the 48 handed
octant/quadrant descriptors differ by up to 86% of range for a few percent.

**ORD reaction datasets import** (`ord_import.py`). Datasets are parquet holding
serialized protobuf, so `ord-schema` (Apache-2.0, adds only protobuf and tqdm) is
needed and imported lazily. Two undocumented facts: the shard is `id[:2]`, and
the **`media.` host is required** — `raw.githubusercontent.com` serves the
131-byte git-LFS *pointer*, which parses as garbage rather than failing, so a
response under 200 bytes is refused naming the host rule.

**Input roles are the columns**, and their keys are **free text chosen by the
submitter** — `Base`, `amine`, `aryl halide`, `metal and ligand`, `Solvent` in
the Buchwald–Hartwig set — so flattening is per-dataset. Per-column completeness
is reported (`Solvent` on 741 of 750), and `reaction_type` is carried as a
grouping column because the dataset pools four different reactions.

**Which component of a role becomes the column value is decided by
`reaction_role`, and choosing by amount instead destroyed a whole dataset with no
symptom.** An input role is usually a *stock solution*: one REACTANT in
MICROMOLE plus its SOLVENT in MICROLITER. `_amount` returned the bare `value`
with no unit — its docstring asserting that "the comparison is always within one
role" and so safe, which is exactly the false premise — so 0.20 µL of DMSO beat
0.04 µmol of substrate. Measured on `ord_dataset-805ad863feef48579d95d86a728035f4`
(50,688 Cu-catalysed C–N couplings, every role a DMSO solution), before against
after:

| column | was | is |
|---|---|---|
| `electrophile soln` | 3 solvents | 4 aryl halides |
| `catalyst soln` | 3 solvents | 34 catalysts |
| `nucleophile soln` | 3 solvents | 2 amines |
| `base` | 5 solvents | 17 bases |
| `ligand soln` | 3 solvents | **163 ligands** |
| `solvent` | 3, from the one pure-solvent role | 4, pooled from every role |

Every reagent column held a solvent, and on the first plate they were all
*constant*, so all were dropped and the table arrived with nothing in it but a
`base` column of DMSO — a run would have proceeded. Four rules now:

- **SOLVENT components are pulled out of every role** and pooled into one
  column, under the submitter's own label where they had one (`Solvent` in the
  Buchwald set) and `solvent` otherwise; a role that is *nothing but* solvent
  therefore gets no column of its own and feeds the pool instead. Volumes are
  **summed per distinct solvent** before comparison, because a co-solvent
  arrives inside every stock solution: 6,144 reactions of that dataset are 4:1
  m-xylene/DMSO dispensed as 5 × 0.16 µL against 5 × 0.04 µL, and the largest
  *single* entry need not be the major component.
- **Amounts are compared only within one kind.** `_amount` returns
  `(kind, value)` in the kind's base unit; different kinds are not compared at
  all, and the record says `file order, because their amounts are in moles and
  volume, which are not comparable`.
- **The amount is a tie-break, not the rule.** It decides `metal and ligand` —
  a ligand *and* a Pd source in 748 of 750, both CATALYST and both in MOLE, the
  ligand larger at 8.86e-5 against 4.43e-5 — and nothing else. Every choice's
  `basis` is counted in the report, because a submitter who left `reaction_role`
  unset falls back to the amount and that must be visible rather than implied.
- **A component with no structure keeps its NAME.** 6,336 catalyst and 1,056
  ligand wells of that dataset are deliberate controls recorded as NAME `none`
  with no SMILES; blanking them turns a designed control into missing data. The
  count and the values are reported, since a descriptor library cannot join on
  them.

**A measurement type can appear twice on one product.** That dataset reports AREA
both raw and over the internal standard (`TWC peak area`, `TWC peak area / IS`),
and keying on the type alone kept the first and lost the other unrecorded. Each
gets its own column — `measured_area`, `measured_area_2` — and
`measurement_details` names the analysis, the internal-standard flag and the
`details` string per column.

**An ORD import arrives annotated** (`main.ord_columns`, pure and tested):
`reaction_id` → id; each role column → input with ORD's own kind (REACTANT →
reactant, CATALYST → catalyst, else reagent) and an identity decided by its
values (`chem.smiles_fraction > 0.5`, since the `none` control wells make a
column mixed); the pooled solvent → solvent; `product_smiles` → product; the
conditions → condition/numeric; `measured_yield`/`measured_ee` → that label and
every other `measured_*` → a label under its own name; `reaction_type` stays
ignored and still reaches clean.csv for leave-one-group-out. Replicates are kept.
Detection's default would have picked `metal and ligand` — 27 distinct values
over 750 reactions — as the ligand and averaged 27 catalysts over every
substrate.

**A row is a reaction, and every column is annotated with what it is to it**
(`ingest.ROLES`, `mapping["columns"]`). The app used to auto-pick one "ligand"
column and require it: `build_clean_table` raised without `mapping["ligand"]`,
and a reaction table only fitted by aliasing `reaction_id` into it. Now each
column carries `{"role": ignore | label | id | input | descriptor | name}`; an
input has a `kind` (reactant, reagent, catalyst, solvent, product, condition) and
an `identity` (smiles, name, numeric — how ITS cells are keyed, per column, not
per table); a label has a kind (ee, yield, other). **Every column starts
`ignore`.** Detection still runs but only fills `detected["suggested_columns"]`,
which the interface applies on one click — it used to pick the first
SMILES-parsing column as the ligand and, on the Buchwald–Hartwig set, would have
averaged 27 catalysts over every substrate.

- **The old keys are still written**, derived from the annotations in exactly one
  place (`sessions.set_mapping` → `ingest.legacy_from_columns`), so `validate`'s
  structure checks, the structures gallery and every saved session keep working;
  a pre-annotation `session.json` is translated the other way by
  `columns_from_legacy`. Both `columns` and `column_encoders` are dicts and have
  their own branch in **both** whitelists — the `list(mapping[key])` loop would
  keep only the column names.
- **`descriptor` is a role of its own, outside the key.** A polarisability
  already in the file is a property of the row, not something that identifies
  it. Legacy `descriptor_columns` first became `input/condition` and every
  benchmark table (one ligand column plus its descriptors) turned into a
  "reaction" key with the structure features switched off. Found by the Doyle
  reproduction test.

**The row key is the id column if one is annotated, else the combination of the
inputs** (`ingest.reaction_keys`). Per-column keys — canonical SMILES for a
structure, `normalise_name` for text, `f"{x:g}"` for a number so `80` and `80.0`
agree — joined by `KEY_SEP = " | "`, with a refusal if the join collides. Joining
ONE part is the part itself, so **a single structure column keys on its
canonical SMILES byte-for-byte as before** (`test_a_single_structure_input_keys_on_the_canonical_smiles_exactly_as_before`
asserts equal `frame_hash`), and BUNNY sessions, `build_matrix`, coverage,
enantiomer folding, the scaffold split and screening are untouched. Consequences:

- **The column keeps the on-disk name `ligand_smiles`** whatever composes it —
  the same trade made for the `name` key. `clean["key"]` and the run manifest's
  `dataset["key"]` record the composition: `kind` is `smiles`, `name`, `id` or
  `reaction`; `identity.KINDS` gained `reaction` (no capabilities;
  `identity.key(v, "reaction")` refuses — there is no one cell to key on).
  Reusing `name` would have told a user with three SMILES columns that their
  table "carries no structure column".
- **A blank input is a token, not a dropped row** (`""` in the tuple): ORD's
  solvent is on 741 of 750 rows, and a reaction with no solvent is a distinct
  valid reaction. **An unreadable structure in a MULTI-input key is kept as
  text**: ORD records its no-catalyst control wells as the word `none` in a
  SMILES column — 6,336 catalyst and 1,056 ligand wells — and dropping them for
  not parsing would throw away the controls. A library lookup on that column
  cannot resolve them and says so (`values_not_structures_by_column`); a one-hot
  treats `none` as the level it is. With ONE structure column the row IS the
  molecule and an unreadable value drops it as it always did.
- **Two rows with identical inputs are replicates**, whatever their id-less
  provenance; `report["replicates"]` (`n_reactions_with_several_measurements`,
  `n_rows_in_repeated_reactions`, `largest_group`) is computed in
  `reaction_keys` so `validate` (before confirm) and `build_clean_table` (after)
  cannot disagree. With an id AND inputs, `by_id_vs_inputs` counts ids that
  repeat another id's inputs and ids that span several input combinations — on
  the 805ad863 dataset, **50,688 ids over 44,414 distinct input combinations**,
  11,561 ids repeating another's inputs; an id spanning several is warned as
  "not a reaction identifier", since averaging under it would pool reactions.
- **A whole-table database is refused on a reaction key up front**
  (`pipeline.refuse_whole_table_database_on_a_reaction_key`): `build_matrix`
  would key `"CCO | DMSO | 80"` against a library and report every row as an
  unreadable SMILES — the wrong cause. The fix it names is assigning the
  database to the structure column, where the lookup keys on that column's own
  cells.
- **Several `other` labels, each under its own name.** `ee` and `yield` stay
  reserved (one each; ee still derives ΔΔG‡); the literal `outcome` column is no
  longer written; a label named like a bookkeeping column (`RESERVED_COLUMNS`) is
  refused rather than overwritten; `available_outcomes` lists them all and one is
  modelled per run. **Every column reaches `clean.csv`** under its own name,
  coerced only where the annotation says it is a number, with a colliding raw
  name kept as `<name>_in_file`. Cost: `clean.table_hash` changes for a re-upload
  of a file that used to drop columns, so the catalogue's comparability badge
  separates pre- and post-change sessions of one file.

**The representation follows the annotations.** Per input: the interface offers
an encoder by identity (`smiles` → library; `name` → one-hot, ordinal, library;
`numeric` → numeric, one-hot, ordinal), and copies `params.identity` into the
plan. Whole reaction: ONE `reaction_fingerprint` entry keyed on the first
reactant structure column, `reactant_columns` = the structure inputs that are not
the product in table order, `product_column` = the product — built by
`buildPlan` in `app.jsx`. Verified on the 805ad863 session: DRFP over seven
structure columns plus `temperature_c` numeric gives 452 columns in 0.9 s, and a
library lookup on `ligand soln` beside it is refused naming the column.

**`exclusive_conflict` now knows which columns are structures**
(`encoders.exclusive_conflict(plan, structure_columns)`). It refused a
fingerprint beside a *temperature*, which is not inside the reaction SMILES —
the one combination a reaction model wants. Three rules in order: an encoder on
a column the fingerprint is built from is refused; with `structure_columns`
given, an encoder on any structure column is refused and everything else
allowed; with none given (a ready-made reaction-SMILES column, contents unknown)
the old all-or-nothing rule holds. `pipeline` and `main._prepare` derive the set
from `spec["columns"]` and pass it as an argument — never read off the session
inside `features`.

**Library-encoded columns had no swap groups.** `FeatureSet.rows_for` already
names its columns `{set}::{descriptor}`; the library branch prefixed again,
giving `ligand.bunny_nih2::bunny_nih2::HOMO_Boltz`, while the group lookup built
`ligand.bunny_nih2::HOMO_Boltz` from the library's bare names — so `names` was
always empty and refinement could never swap a library descriptor. Fixed by
stripping the set key on rename, so the column is what the docstring promised.
One exploratory run on disk (`run-20260903-194836`, the ORD aryl-bromide check)
carries the doubled names and predates the fix; no saved model does.

**Wording follows the key**: one structure describes the row → "molecule";
several inputs → "reaction"; `app.jsx`'s `rowNoun(session, n)` and
`resNoun(res, n)` read `clean.key.kind` / `dataset.key.kind`, and "ligand" is
kept only where it is chemistry (the BUNNY libraries, enantiomer folding, N1/N2).
Static registry texts say "molecules or reactions" or "rows".

**Known limit: a reaction-level model cannot be screened.** `store._predict_with`
builds candidates with `features.build_matrix(ligands, feature_sets)` — a flat
list of SMILES — so a model fitted through `matrix_from_encoders` has no
prediction path; the screening candidate space is the descriptor libraries' key
space. It needs a candidate *table* with the same annotated columns and the
pinned `encoder_state`, and `matrix_from_encoders` already accepts both
(`keep_columns`, `pinned`). Likewise the Coverage step compares the row key with
a library, so under a reaction key it should run per structure column.

**One kept model per (workflow, family, descriptor set)**
(`pipeline.collapse_same_descriptors`). A ridge model at alpha 0.1, 1 and 10 on
the same descriptors is one model three ways, and all three used to take kept
slots that a model with *different* descriptors should have had. The best of
each group survives the ranking; the others' settings and scores are recorded on
it as `hyperparameters_also_tried` (shown on the card), and
`keeping.n_collapsed_same_descriptors` counts them. The key includes the
workflow, so two selectors that pick the same set in different workflows both
stay - that is a comparison of designs, not a sweep.

**A descriptor on a model card is clickable** (`GET /api/runs/{id}/descriptor`,
`interactive.descriptor_distribution`, `features.describe_descriptor`). One point
per molecule along the descriptor - replicate rows carry identical descriptors,
so per row would overdraw the repeated ones - coloured by the outcome, structure
on hover, a rug for density, the three lowest and highest named. Beside it, what
the descriptor IS, from the library's own metadata and nothing inferred from the
values: `computation` (DFT level, software, geometry), `provenance`, `citation`,
the unit, the group, and the name's axes via `names.axes` - the condensation's
definition from `conformer_condensations`, the donor-atom convention for the
site, the radius. **The same number means different spheres in different
families**: 5.0 Å is a buried-volume radius in `%Vbur_*` and the buried-Sterimol
sphere in `Buried_Sterimol_*`, and the first version said "buried volume" for
both. A file column, a one-hot indicator or a fingerprint bit gets the honest
short answer instead of a computation record it does not have.

**The construction behind a geometric descriptor is drawn, and for Sterimol it
is OURS and does not reproduce the column** (`names.measurement`,
`conformers._construction`, `sterimol.py`). Every atom the quantity is measured
on is marked - `names.axes` takes the first site token and stops, which is right
for swap groups and wrong for drawing, since an angle marked on one of its three
atoms is a picture of a different descriptor. Distances get a line, angles two
lines plus the arc of the angle actually measured, dihedrals three lines, a
buried volume a wireframe sphere of its stated radius. The value shown is
recomputed from the coordinates on screen, which is the point: on `_lowE`,
`_min` and `_max` it must equal the column, so a disagreement says the reader is
on the wrong conformer. Verified against the library's own columns on a real
g-xTB conformer - 1.9921508 vs 1.992, 81.80019 vs 81.8, 2.50607 vs 2.5.

A **sign** is drawn only where there is one. A three-atom angle is the angle
between two rays: 0-180, unchanged by swapping the outer atoms, and there is no
third direction to call positive, so the card says it is unsigned rather than
inventing a convention. A dihedral has one and it is the chemistry - it is what
tells a twist from its mirror image - so it is printed with its sign and the
IUPAC convention it is measured under. The regression test reflects a molecule
and asserts the angle does not move while the dihedral flips.

**The buried-volume sphere can be filled in, and its sectors drawn**
(`backend/vbur.py`, the "Buried volume" controls on the 3D panel). Three things
that look like one and are not:

- **The sphere** stays a wireframe - a solid 5 Å ball hides the molecule it is
  measured on.
- **The hard surface** is what the number counts: the van der Waals spheres of
  the atoms reaching into it, **clipped at the sphere**. Not clipped it is a
  blob of whole molecule - at 3 Å on a donor atom 29 of 36 atoms qualify - and
  the picture then shows which atoms are near rather than what is buried. The
  clip is per triangle of a 16×32 tessellation, one winding only: duplicating
  a lit opaque triangle for the second winding puts two coincident surfaces in
  the depth buffer and the ball comes out speckled black.
- **The sectors** are the hemispheres, quadrants and octants. They nest, and
  the drawing follows: an octant column switched to quadrants fills in the
  quadrant that octant lies in, which is exactly the N1/N2 hemisphere rule.
  Only the named sector is filled; the other seven are numbered only when the
  partition was asked for, since eight label boxes over one molecule is
  unreadable.

**The axis frame is not recoverable and is therefore declared, never guessed**
(`vbur_frames` in the library's metadata, written by `orca_pipeline.vbur_frames`
from the spec's `descriptors.orca.xyz.quadrants`). A frame is three settings of
the calculation - the centre, the z direction, the atom fixing the xz plane -
and nothing in a structure or a column name says what they were. A library
without one keeps the sphere and the hard surface, and the three sector buttons
are disabled with the reason and the fix. **A wrong frame does not look wrong**:
it permutes the octants in pairs, and every value still reads as a buried
volume.

**It is morfeus' frame, followed exactly, and the sign of z is the trap.**
morfeus rotates the mean of `z_axis_atoms` onto **-z**, not +z, and fixes +y as
`cross(v_xz, v_z)`. Taking the obvious +z flips two of the three signs. The
percentages are recomputed on a 0.1 Å lattice (Bondi radii × 1.17, the centre
always excluded, hydrides excluded where the frame says so), so they agree with
morfeus and with the library's own columns to **under 0.1 percentage points** -
verified on real conformers for all eight octants, all four quadrants and the
total. A sector is a percentage of its own eighth, so the eight octants
**average** to the total and never sum to it.

**The frame's exclusions belong to the frame, not to every %Vbur column.**
`%Vbur_atom_Ni_radius_5.0` and `%Vbur_Ni_octant_*` were written by different
calls: measured on one conformer, 36.8% against 33.1%, the difference being the
two hydrides the quadrant frame excludes. A plain sphere therefore borrows the
frame's *axes* - which are a property of the molecule - and never its radius or
its exclusions.

**A connected numbering table can be older than the descriptor table it
belongs to, and nothing said so** - which is how the frame check found it.
Five of the installed `nih2_*_gxtb` libraries held the `20261109` numbering
against `20261110` descriptors, so for every molecule whose N1/N2 the
`20261110` hemisphere pass swapped, the marked site atoms and the drawn
octants were the other nitrogen's. Measured on `BCXWBFWXWGPUJW`: the eight
octants came back as a clean permutation of the column, out by up to **34.7
percentage points**, while two other molecules agreed to 0.05. Re-connecting
each library from its pipeline spec fixed all five (worst disagreement now
0.086 points), and `nih2_goat_nif1_ewin6` was re-connected as well - its
overlay named a `20261112` numbering table that **does not exist**, so its 3D
view was refusing outright. The `20261112` run wrote no numbering table of its
own; that the `20261110` one still describes its descriptors was checked the
same way (32 octants over 4 molecules, worst 0.097) rather than assumed.

**The octant check is the only thing that catches this**, and that is the
general point: a stale numbering table changes WHICH atom a label names
without changing one column name, one count or one file date that the
interface shows. `LNiH2_library_002` is deliberately left on its `20260923`
table - its numbering is not stale, and re-connecting it would move it to a
different library version (`20261111`), which is a decision and not a repair.

**Sterimol is the exception and the discrepancy is expected.** L, B1 and B5 have
directions that no table carries, so `sterimol.py` recomputes the whole
construction: the substituent is what stays attached to the second atom once
the axis bond is **cut** - these are chelates, whose two arms are joined through
the backbone as well as through the metal, so a walk that merely avoids
visiting the base atom first comes back round and measures the entire complex -
then L along the axis, B5 the widest reach across it, B1 the narrowest over a
scan of the perpendicular plane, with RDKit's own radii. Three implementations,
one conformer, measured:

| | L | B1 | B5 | B1-B5 angle |
|---|---|---|---|---|
| ours (drawn) | 7.46 | 2.62 | 7.04 | 104° |
| morfeus (`Sterimol_*_L/Bmin/Bmax`) | 7.83 | 2.56 | 6.94 | - |
| DescriPyTor (`L_`/`B1_`/`B5_`/`B1-B5_angle_`) | 7.31 | 2.44 | 6.84 | 24° |

So **L differs by a constant offset** (a Verloop origin convention) and B1/B5 by
the radii convention, both of which are small and harmless. **The B1-B5 angle
differs by a lot and that is not a bug**: DescriPyTor restricts B1 to the four
axes of a scanned frame (`sterimol_standalone.py`, `b1_coords` is one of
`(max_x,0)`, `(min_x,0)`, `(0,max_y)`, `(0,min_y)`) while ours takes the true
minimum over the plane. The arrows are therefore captioned as a construction
and the column as the number, and the caveat is served from the payload so the
interface cannot restate it differently. `morfeus` is **not** a dependency -
installing it was refused in this environment - but it is the one change that
would make the drawn numbers reproduce the `Sterimol_*` columns exactly, since
it is the code that wrote them.

**The reactivity map is the charge-difference Fukui, because that is what the
columns are** (`fukui.py`, in the conformer payload). `orca_condensed.json`
holds two: xtb's own `--vfukui` output under `gxtb.fukui`, and the differences
of Mulliken charges over the neutral, cation and anion states it also stores.
They are not the same number - the metal came out 0.276 against 0.315 on a real
conformer - and the library's `fplus_/fminus_/fzero_mulliken_*` columns are the
**second**, checked on seven labelled sites of one conformer where all seven
match to three decimals. So the map draws that one and carries xtb's under
`alternative`, named. It is drawn as coloured atoms and never as a surface: a
condensed Fukui index is one number per atom, and there is no density in the
file to make an isosurface from. The scale is diverging, symmetric about zero
(the sign is the chemistry) and shared across both structures on screen. Note
the metal usually dominates it: `f0` on Ni was 0.315 against 0.05 or less for
most of the ligand.

**There is no wavefunction for the eight g-xTB libraries, and the cause is the
run flags rather than the condense step.** The engine is g-xTB through `xtb
6.7.1` (~0.5 s per state), the conformer folder holds four small files, and
`gxtb_parse.orbitals` reads the orbital table **out of stdout** - so
`mo.truncated: true` means only that xtb elided the middle of a long printed
table, not that anything was dropped on our side. The SCF had a wavefunction;
`options` shows no `--molden`, so it was never written. Enabling orbital
isosurfaces is therefore a re-run with a wavefunction kept per conformer, not a
recomputation and not a re-staging of DFT output. The older
`LNiH2_CEC_doyle_reisman_sigman-orca-15_v2` tree does carry 639 `inp.gbw`
files, but those are from the GOAT conformer search.

**Whether `--gxtb --molden` works together is still open, and two things about
it are already known.** The pipeline session tested the flag on this laptop and
could not settle it: `~/xtb/build/xtb` is 6.7.1 and answers `Unknown option
'--gxtb'`, so it ran plain GFN2 - the trap `gp.check_is_gxtb` guards, from the
other side - while `~/.local/bin/gxtb`, which does list `--gxtb ... via the
tblite library`, segfaults on every invocation there including the no-flag
control, so it says nothing about the flag either. Only the cluster build that
actually ran these libraries can answer it, on one conformer. What the GFN2 run
did establish is worth keeping, because both would bite us later: xtb writes
**`molden.input`**, not `*.molden` (425 kB, 11,304 lines, `[Molden Format]` on
the first line), so a glob for `*.molden` finds nothing even when the flag
works; and `--molden [THRESHOLD]` takes an optional energy threshold on
virtual-orbital printing, default 2 Eh, which is the dial on the file size the
~1 GB per library estimate was made without.

**A descriptor's variation across molecules is compared with its variation
across one molecule's conformers** (`descriptor_spread.py`,
`GET /api/features/{key}/spread|spread-plot`, `GET /api/runs/{id}/descriptor-spread`,
the "Conformer spread" panel on the Descriptors step and a third tab on the
descriptor view). A condensed value is one number standing in for an ensemble;
the ICC `s2_between / (s2_between + s2_within)` says how much of it is the
molecule. Bands: resolved >= 0.8, marginal, conformer-dominated < 0.5. **It is a
flag and never a filter** - a flagged descriptor that still passes the
permutation test is a finding.

- **It discriminates, which is the only reason to show it.** On
  `nih2_goat_default_gxtb_e6_r001` (113 molecules, 3,958 conformers, 241
  descriptors): 111 resolved, 95 marginal, 27 conformer-dominated. The bottom is
  chemically coherent - the hydride-site Fukui indices and the backbone
  dihedrals, i.e. the floppy coordinates.
- **Restricting to the dataset's molecules changes the answer completely, and
  that is the question worth asking.** The same library over the 21 ligands of
  one real session: **109 of 241 conformer-dominated against 27 over all 113**.
  Those ligands are more alike than the library is, so the between-molecule
  spread collapses while the conformer spread does not. A spread measured over
  the whole library says nothing about whether a descriptor separates the
  ligands in front of you, so `session_id` / the run's molecules are passed
  everywhere.
- **The within-spread is weighted per condensation and getting it backwards
  inverts verdicts.** A `_Boltz` never saw the unpopulated conformers, so it is
  judged against the Boltzmann-weighted spread; a `_min`/`_max` is reached in
  exactly such a conformer, so it is judged unweighted. Measured:
  `Dihed_N1_C1_C2_N2` 4.71 unweighted against 3.29 weighted. `BASIS` holds the
  pairing and the one-line reason, which the interface prints rather than
  restating.
- **The weighted variance uses reliability weights and an effective-count
  guard.** `1 - sum(w^2)` rather than `(n-1)/n`, or the weighted spread is
  systematically the smaller for no reason but the estimator; and a molecule
  whose weight sits on one conformer (`n_eff = 1/sum(w^2)` below
  `MIN_EFFECTIVE`) contributes none, since averaging its ~0 variance in reports
  every `_Boltz` as better resolved than it is.
- **A library is judged only on the condensations it ships**
  (`shipped_condensations`, read off the column names). Scoring every
  computable condensation put `dipole_z_Ni-N2-N1` top of the worst list on the
  strength of an `_avg` column that library does not have - and the three BUNNY
  sets disagree with each other about which they carry.
- **A `_min`/`_max` of pure noise still varies between molecules**, because the
  extreme over n draws is itself a random variable - measured in the test at
  7.5 against 1.7 for the mean. So the verdict is the ratio and never the
  numerator. Separately, the conformer *range* correlates with the conformer
  *count* (r = 0.43 for `SASA`), so a `_min` partly reports how hard the search
  tried; flagged above `RANGE_VS_N_FLAG` as `search_size_note`.
- **The worst list is stems, and a stem has no verdict.** The per-conformer
  table holds un-suffixed names, so `summary()["worst"]` carries the worst
  condensation beside each stem and the plot route takes `condensation`
  explicitly. Without it the panel answered "this column carries no
  condensation suffix" about the descriptor it had just ranked worst.
- **The swap table carries the band** (`alternatives._annotate_spread`), which
  is the column that decides a swap: on a real model `fzero_mulliken_C2_max`
  correlates with the chosen `fzero_mulliken_C2_boltz` at **r = 0.98** and sits
  at **ICC 0.79 against 0.87** - interchangeable by correlation, not
  interchangeable in fact. It mutates in place and never raises, because most
  databases ship no per-conformer table and "unavailable" is the ordinary case.
- **Refuses, with the cause and the fix.** Fewer than `MIN_MOLECULES` (5)
  molecules or fewer than `MIN_MULTI_CONFORMER` (3) with a second conformer:
  invariant 7's argument moved onto the descriptor. No per-conformer table (the
  three BUNNY sets, every MolSSI download): says so and names the `extract`
  re-run. None of the dataset's molecules in the database: names the Coverage
  panel. A one-hot level, a fingerprint bit or a file column: no ensemble
  behind it, and `_library_of` refuses to guess a library out of the prefix.
- **`names.strip_condensation` is public and is the only way to do it.**
  `conformers._library_stems` and `main.run_conformer` each had
  `rsplit("_", 1)` written out by hand, which leaves `..._low` for BUNNY's
  `_low_E` spelling and silently joins to nothing.

**A descriptor can also be drawn, and the site it is measured on cannot be
inferred** (`sites.py`, `schematics.py`, `descriptor_map.py`,
`GET /api/runs/{id}/descriptor-map`). The click on a descriptor now opens two
tabs: **Distribution** (unchanged) and **Structures** — a schematic of the
quantity, the maximum common substructure of the model's train and hold-out
molecules, then every one of those molecules with the site marked, its value
shown and the hold-out ones badged.

- **The library has to say which atom `C2` is.** BUNNY's N1/N2 rule is
  buried-volume hemispheres (SI §4.3.1), a property of a 3D structure, and the
  libraries ship descriptors not geometries — so inference would mean guessing
  between two chemically similar nitrogens and drawing the guess as a fact. The
  map is a SMARTS per site under `descriptor_sites.atom_map`, or in
  `data/features/<key>/sites.json` when the library is a pointer at a folder
  this project must not write into; the overlay wins and `map_source` says
  which was used. No map → `unmapped`, nothing marked, and the note names the
  key and `descriptors.py sites <library>`, which checks a candidate SMARTS
  against the library's own structures before it is written. Several matches →
  `ambiguous`, **every** match marked, because taking the first would assert the
  convention the map exists to carry. The pyox map is authored and resolves
  N1/N2/C1/C2 on all 49 structures; **no BUNNY library has one**, since its own
  convention is the one that cannot be recovered. `Ni`, `H1` and `H2` are
  `absent` there and say why: the descriptors are on the L-Ni(H)₂ complex and
  the stored structure is the free ligand.
- **The common core is strict and is not relaxed.** `depict.common_core` is
  `rdFMCS.FindMCS` over every molecule. rdFMCS's own `threshold` stops at the
  first substructure meeting it rather than maximising — on four pyridines plus
  one hexanol it returned a **single carbon** — so "shared by most of them" was
  dropped and "these molecules have no substructure in common" is the answer
  instead. A one-atom core drawn beside a gallery would read as a finding. The
  core is also the depiction template (`GenerateDepictionMatching2DStructure`),
  so the site sits in the same place on every card; unmatched and unreadable
  structures are **listed**, and without a core each molecule is laid out on its
  own and the panel says so.
- **The drawing beside each library on the Descriptors step is the fragment
  every molecule shares, never the most common one** (`depict.library_core`).
  A most-common scaffold (20 of 56) describes a subset and reads as the
  library. Compared by element, BnCl's shared core was the chlorine alone,
  because its rings are pyridines, pyrimidines and quinolines; so aromatic
  positions match by aromaticity only (isotope labels + `CompareIsotopes`) and
  every other atom by element. Measured: BnCl → Cl-C(C)-ring, 9 atoms, with the
  ring positions that are C in one molecule and N in another drawn as `A` (the
  spec's own word). Aliphatic rings may be cut (BnCl's C1-C3 is a ring bond only
  in the fused members), aromatic ones may not. Hydrogens are the fewest any
  molecule carries at that position. BUNNY and the demo share nothing of 4
  atoms and are drawn as nothing, with that said.
- **Two schematics are DescriPyTor's, MIT, vendored byte-for-byte**
  (`backend/assets/schematics/ATTRIBUTION.md`). Only two: its figures are 3D —
  the feature explorer takes `.xyz`/`.sdf`/Gaussian logs and draws with WebGL,
  SMILES is not an input — so it covers Sterimol and an atomic-charge map and
  nothing else we carry. Its charge map is **CM5 on its own molecule** while our
  charge descriptors are NPA/NBO, so the caption says it is a picture of the
  quantity and not of these numbers. The rest are ours. A family with no
  schematic shows the prose alone rather than an unrelated picture. They are
  served from `GET /api/schematics/{name}` into an `<img>`, which cannot execute
  script, so a third-party SVG stays inert.
- **`names.SITES` and `names.CONDENSATIONS` were BUNNY-only.** The pyox library
  writes `_boltz`/`_lowE` and uses `H1`/`H2`; matching is exact and
  case-sensitive, so `axes` returned `site: None` and `condensation: None` for
  its columns and **its swap groups were silently empty**. Aliases map each
  spelling to the canonical token, so two spellings of one condensation still
  group together.
- **A reaction key is refused up front.** Several input columns mean a row is
  not one molecule, so there is no structure to mark and the gallery is skipped
  with that reason, rather than drawing the first input column.

**A descriptor table's structure column must describe the molecule its own
identifier names, and one real table's did not.**
`20260923_LNiH2_library_002_descriptors.csv` holds **C13H17F3N2O** in `smiles`
where its own `inchi` column says **C13H15F3N2O** — the free ligand was
perceived from the Ni complex geometry and the metal's open valences were
filled with hydrogen, giving the dihydro species. **Not a tautomer: a different
compound**, so formula filtering in `matching.diagnose` correctly found no
candidate and reported "genuinely absent". Coverage against the experimental
sheet was 0 of 21, and the only message a chemist got was "not in the database
at all" — which points at their spreadsheet rather than at the library.

The table carries the answer itself, so this is checkable and now is:
`orca_pipeline.check_structures` recomputes the InChIKey from the structure
column and compares it with the recorded one; `best_structure_column` picks the
column that agrees (`smiles_noH` over `smiles` where that is the one) rather
than the first called "smiles", and when **none** agrees the best is still used
and the mismatch recorded, surfacing as a red `STRUCTURE_IDENTIFIER_MISMATCH` on
the database card at connect time. Measured: 0.00 agreement for that table,
0.983 for `aryl_alkynes`, 1.00 for the newer `20261021` table — the pipeline
fixed it between the two dates. Two more found in the same pass: a
`*_combined_descriptors.csv` was being offered as a library called
`<name>_combined` (349 conformers as 349 molecules), and one spec's
`group_by: inchikey` names a column its table calls `inchi`, so the key column
is resolved against the table rather than taken from the spec.

**A whole descriptor pipeline connects in one step** (`orca_pipeline.py`,
`POST /api/features/pipelines/scan|install`, "Connect a descriptor pipeline" on
the Descriptors step). One path to an `orca_descriptors` repository lists every
library its `specs/*.yaml` declare and connects one with its table, generated
metadata, site labels and geometries together.

- **Nothing is written into the repository.** The generated `metadata.json`
  lives in `data/features/<key>/` and `FeatureSet` reads it **only when the
  source folder has none** — the pipeline's own always wins (`meta_source`
  records which was used). This is the same argument as `sites.json`: a
  connected database is usually a folder this project must not write to.
- **The blanks are deliberate.** `computation.level_of_theory` and
  `provenance.computed_by` are empty because the spec does not record them;
  `metadata_problems` then flags them, which is better than a confident wrong
  provenance. `BOOKKEEPING` keeps `n_conformers` and friends out of the
  descriptor list — numeric columns that would otherwise look like properties.
- **A table whose spec has gone is still a library**, listed with its atoms read
  from its numbering table instead; "none found" about a file in the folder
  would be wrong. Two specs declaring one `name` (a real copy-paste in the
  repository) are flagged rather than silently writing to one database.
- **The route-order trap caught us a second time.**
  `GET /api/features/pipelines` was declared below `/api/features/{key}` and
  came back `Unknown feature database 'pipelines'` — exactly the failure
  `test_the_remote_library_routes_are_declared_before_the_key_route` was written
  for. That test now covers the pipeline routes too. A route table keyed by
  `(path, method)` does **not** catch this; only declaration order does.

**The 3D geometry behind a condensed value can be shown, and three of the four
condensations mean different things** (`conformers.py`,
`GET /api/runs/{id}/conformer`, 3Dmol.js loaded on demand). A library gets a
`conformers` block naming the calculation root and two tables; nothing is
copied.

- **`_lowE` is exact** (`idxmin` of `SCF_energy`). **`_min`/`_max` are exact but
  need the per-conformer table**: `orca_descriptors`' `aggregate.py:135-137`
  does a plain `v.min()`/`v.max()` and **never records which conformer won**,
  and the winner differs per column — so without that table the panel refuses
  and names the `extract` re-run, rather than substituting the lowest-energy
  conformer. **`_boltz`/`_avg` have no structure at all**: the lowest-energy one
  is shown as a *labelled placeholder* with the weight it carries and how many
  conformers reach 90%, because a reader shown an unlabelled geometry beside a
  Boltzmann number will read it as the structure the number came from.
- **A min or max is usually reached in a conformer nothing populates, and that
  is now said.** Measured on a real 41-conformer ligand of
  `LNiH2_library_002`: `%Vbur_atom_C1_radius_3.5_min` comes from **conf_33,
  5.35 kcal/mol above the lowest and carrying 0.0% of the Boltzmann weight**,
  and `_max` from conf_31 at 8.11 kcal/mol - while `_lowE` and `_boltz` both sit
  on conf_4 at 65.7%. The extreme is real, the structure is not one the reaction
  spends time in, and `population_note` says so below `UNPOPULATED = 0.01`. Not
  hidden and not filtered - annotated.
- **The weights use ORCA's own `kB` in Hartree/K** (`KB_HARTREE_PER_K =
  3.166811563e-6`), matching the aggregation that wrote the `_boltz` columns —
  a second constant would make the percentage describe a different ensemble.
- **The join is SMILES → the library's own row → InChIKey.** The run's tables
  are keyed on canonical SMILES and the calculation tree on InChIKey; the
  descriptor library carries both and is the only thing that can join them, so
  it is never guessed — a wrong join shows someone else's geometry.
- **The block is written by the interface, not by hand** (`conformers.discover`,
  the Structures section on each database card of the Descriptors step). Point
  it at the calculation folder and it classifies every CSV from its header, then
  **matches each candidate against this database by identifier overlap** — a
  calculation tree holds tables for several libraries, and the real one offered
  a same-shaped table covering **0 of 49** molecules. Two guards earned by
  measurement: `SKIP_PARTS` excludes `tests/`, `reference/`, `fixtures/` and the
  like, because a scan chose `tests/reference/library_per_conformer_condensed_json.csv`
  — a fixture covering 78% of the library, since a fixture is usually derived
  from the real data and so overlaps it well; and a per-conformer table must
  carry **this database's own descriptor stems** (`MIN_DESCRIPTOR_OVERLAP`),
  since "which conformer gave THIS column" cannot be answered by a table without
  the column however many molecules it names. The numbering table is accepted on
  any overlap and its coverage reported — a half-run tree is a real state —
  while the per-conformer one is held to both thresholds.
- **No geometries is a warning, not a failure.** Most databases are a table and
  nothing else; the card and the descriptor panel say only the 3D view is
  unavailable, and a test asserts the wording carries no "error"/"failed".
- **In 3D the site atom comes from the numbering table, 1-based**, which is what
  the descriptor was actually computed against, so it is exact where the SMARTS
  map is a convention. **3Dmol numbers an xyz model's atoms from 0**: the usual
  `serial: i + 1` highlighted the atom *after* the site, found by reading the
  atom list back out of a model built from a known xyz. Select on `index`.

**The 3D view reads a library's own atom labels, a normal mode, the charges,
the dipole and the frontier orbitals** (`names.measurement(name, sites)`,
`conformers.site_labels`, `vibrations.py`, `orbitals.py`,
`GET /api/runs/{id}/orbitals`). Five things found on BnCl:

- **Site tokens were BUNNY's alone.** `names.SITES` has no `C3`, `Cl`, `A1`, so
  `B1_C1-C3`, `B1-B5_angle_C1-C3`, `Bond_C1_Cl` and every Cl angle drew as bare
  marked atoms while their C1/C2 twins got arrows and lines. The library's labels
  are now passed in, read from **the pipeline spec's own `atoms:` block**
  (`orca_pipeline.spec_atoms`, via `source.json`'s `pipeline.spec`, re-read when
  the spec's mtime changes) - the spec defines them, so an edited spec is
  followed rather than the copy taken at connect time. A library with no spec
  falls back to the numbering `site_columns` + `descriptor_sites.atoms`. The 2D
  gallery's `_site_token` uses the same list.
- **A `vib_*` column names a frequency, not a mode.** DescriPyTor picks the mode
  in a window that moves the pair most; the mode is found again by matching THIS
  conformer's per-conformer frequency in `orca_condensed.json` (exact on BnCl,
  0.0 cm-1), refused beyond `MATCH_TOL_CM` = 1 rather than taking a neighbour.
- **`cm5` is Hirshfeld** in the ORCA libraries (their own `charges.note`), and
  `fminus_cm5_*` are Hirshfeld differences over the three states - C2 f- 0.0981
  both ways. `fukui.partition_for` picks the charge set from the column name; the
  map used to be Mulliken always.
- **The wavefunction is ORCA's own JSON** - `orca_condensed.json` keeps MO
  energies, not coefficients, but the pipeline's single point already writes
  `singlepoint.json` (`jsongbwfile true`): basis per atom, MO coefficients,
  energies, occupations (`orbitals.parse_orca_json`). ORCA lists a p shell
  **pz, px, py** (its `OrbitalLabels` say so and are checked); d is m = 0, +1,
  -1, +2, -2, already this module's order. Unrestricted: alpha then beta. On a
  BnCl conformer (330 functions) HOMO/LUMO pass the check at 1e-9, 2-4 s each.
  `sync` pulls only optimization.xyz + orca_condensed.json, so the JSON (~4 MB
  per conformer) has to be copied by hand for now.
- **NBOs: `singlepoint.nbo` is a .gbw with the NBOs in place of the MOs**
  ("Storing NBOs: singlepoint.nbo" in the output). `orca_2json` only takes a
  `.gbw` name: `cp singlepoint.nbo singlepoint_nbo.gbw && orca_2json
  singlepoint_nbo.gbw`. Orbital i of that file is NBO number i of the condensed
  `natural_bond_orbitals` (all 330 energies equal on BnCl). `FILE.47` is NOT a
  source: it has no NBO coefficients and every NBO step of the compound job
  overwrites it (the reduction's, open-shell, survives). `orbitals.pick_nbo`
  finds a column's NBO per conformer from its rank and atoms; BnCl's
  `nbo_hm_C*` columns are the carbon 1s cores (CR, ~-10.2 Eh). **Open shell**
  (Bnrad_molassembler_rot30, UHF doublet): the condensed table stores both
  spins (`spin` column, numbered 1..N each) and the JSON holds alpha then beta
  - all 276 + 276 energies match their own half. `nbo_table` keeps alpha.
- **The rank is a position in the NBO list, not an orbital.** NBO numbers are
  not in energy order (Lewis BD/CR/LP first, then BD*/RY), and the "highest
  occupied" reference (occupancy >= 0.1) can be an antibond: on BnCl conf_7 it
  is NBO 67, a pi* at 0.37, so the C1-Cl sigma* is `hm22`. Bond NBOs are also
  named in the order NBO lists the atoms (`Cl_C1` vs `C1_Cl`). With
  `homo_lumo_rank_range: [1..5]` only the CR columns have a value in every
  conformer (BnCl 3 of 16, LNiH2_library_002 2 of 8); none of them changes
  type between conformers there. `conformers.nbo_types_in_library` says this
  per column from the per-conformer `_type` twin.
- **f functions need ORCA's sign fix, and the FIRST passing convention is not
  enough**: LNiH2_library_002 (def2-TZVP, 736 functions, f on Ni and every
  heavy atom) read without the fix is off by 1.7e-3 over six orbitals - HOMO
  and LUMO alone pass the 1e-3 tolerance - and with it by 4e-9. Every
  convention is now scored and the best used; S is built once per primitive
  convention and the fix applied as a sign flip. ~10 s per orbital set there.
- **A Molden file is checked before it is drawn**: with the basis as built, the
  ANALYTIC overlap (Obara-Saika) must give HOMO and LUMO norm 1 and overlap 0. A
  grid integral cannot do this - at 0.4 bohr it gave norms of 0.7 for correct
  orbitals. **xtb 6.7 writes contraction coefficients for raw primitives**,
  against the Molden convention: read the documented way its MOs are off by up to
  1.56, read raw all 59 are orthonormal to 1e-5. Conventions (raw/normalised,
  ORCA's f/g sign fix) are tried in turn and the first that passes is used. The
  ORCA Molden path is untested on a real ORCA file; the ORCA JSON path is
  tested on BnCl (d only) and LNiH2_library_002 (f; no g in def2-TZVP).

**Interface text lives behind an ⓘ** (`Info` in `app.jsx`). Card titles and
controls stay; the paragraph of rationale each card had grown is one click away.
Paragraphs that carry facts (counts, the results headline, "tested against
chance: n of m") stay visible. Every sentence is a fixed template filled from the
API - JSX for the interface's own wording, backend strings (`cv.reason`,
`test_size_note`, `Issue.message`/`fix`) where the wording depends on which
branch the code took, so the interface cannot describe a branch that did not run.

**The equation is captioned by estimator.** Every linear estimator has
coefficients, so ridge, LASSO, elastic net and PLS all print an equation - but
only MVLR's are least-squares estimates. The caption names the penalty and says
"NOT least-squares estimates" for the shrunk ones, with the hyperparameters, and
that the coefficients are on standardised descriptors and cannot be applied to
raw values.

**Results is always reachable**, listing the completed runs on disk when no run
is open in the session; **the split plot is offered once per distinct partition**
(keyed on the held-out rows), not once per workflow; **Coverage sits above the
first pass** on the Descriptors step, with the Continue button below both.

**A library column with no database takes the one ticked on the Descriptors
step** (`encoders.fill_library_defaults`). The Data step is confirmed *before*
the Descriptors step, so when a structure column is set to "look it up in a
descriptor database" its own list is still empty - the databases get ticked a
screen later - and the run refused with "no database is chosen for it", naming
a choice the chemist had made in the other place. One ticked database fills the
gap and is recorded (`library_filled_from_ticked_databases`); several are
refused by name; none is refused naming the step. Consequently, with a plan that
has a library column, the ticked databases are the *pool* it draws from and not
a second whole-table request; the whole-table refusal now fires only when a plan
has no library column at all.

**The ΔΔG‡ temperature is the chemist's** (`sessions.set_mapping(temperature_k=)`,
the prompt on the Workflows step). 298.15 K unless changed; kept on the session so
a later confirm does not fall back to the default; bounded 150-600 K because a
typo of 2981 K would rescale every free energy tenfold and look plausible;
recorded in `clean.ddg_conversion.temperature_k` and in the run's `dataset`.
Changing it re-derives the whole ΔΔG‡ column by re-confirming the session.

**A Bokeh hover tooltip lives outside the plot's own element, so dropping the
plot's HTML left it on the page.** `BokehBox` renders a fragment with
`innerHTML` and replaced it whenever the payload changed - a new first-pass
threshold, another model on the screening map - or unmounted it when the step
was left; the Figure view stayed registered in `Bokeh.index` and its tooltip
stayed where the pointer had been ("253 descriptors kept" floating over the
Data step). `destroyBokehViews(el)` now calls `view.remove()` on every root
whose element is inside the box before the HTML goes, and the tooltip view goes
with its parent. Verified through the view registry: after a threshold change
the old Figure is gone from `Bokeh.index.roots` and the new one is the only
root in the DOM; the hover itself cannot be driven in the hidden preview pane
(no animation frames), so the removal was checked, not the paint.

**A heading's ⓘ sits on the heading's line** (`Info title=`, `.with-info`). A
heading followed by an `Info` block put the button alone on the next line, which
read as a control that had lost its label. Not flex: a flex heading let the
title shrink and wrap beside the button.

**Picks are a checklist**: the name, a count, and the reasons behind an ⓘ. The
inner-loop protocol is one line with the reasoning behind an ⓘ - the resolved
protocol is still stated before the run, which is the point of it.

**Coverage and the whole-table lookup follow the structure column, not the row
key** (`main._lookup_values`, `encoders.plan_for_ticked_databases`). A BUNNY
sheet annotated with `ligandID` as the id and `computational_smiles` as an input
is keyed on the id, so its row keys are "32", "34"… Coverage compared THOSE with
the library: every key unreadable, `absent` filled with `None`, and RDKit
crashed the report on the first one (`MolFromSmiles(None)`). Now: the lookup
values are the structure column's when the key is not one molecule; an
unreadable query is counted unreadable and never enters `absent`
(`matching.formula` also refuses a non-string); and a database ticked on the
Descriptors step with no per-column plan joins to the one structure column at
run time (recorded as `library_assigned_to_structure_column`) instead of being
refused as a whole-table request - two structure columns are refused by name.
Verified on the session that failed: 30 of 30 covered, a 30 × 513 matrix.

**The coverage route was decorating the wrong function.** `_lookup_values` was
inserted above `coverage` and the `@app.post(".../coverage")` decorator stayed
where it was, so the route called the helper and returned its raw tuple; the
Descriptors step broke on "check against these descriptors" while the test,
which called the functions directly, stayed green. The test now checks the
route table (`endpoint is main.coverage`) and that no route lands on a
`_`-prefixed helper. Found in the same log: `build_clean_table` added a
500-column BUNNY sheet to the tidy table one column at a time, and pandas'
PerformanceWarning on every insert read as a crash. The columns are collected
in a dict and the frame is built once.

**Per-column encoders** (`encoders.py`, `features.matrix_from_encoders`). Five
answers per column — `numeric`, `library`, `one_hot`, `ordinal`, `drop` — plus
`reaction_fingerprint`. Same `(matrix, record)` contract as the other two
builders, so nothing downstream changed. Built **per run**, not in
`build_clean_table`: re-encoding is then a different spec on the same session,
`matrix_hash` covers the plan, and `clean.csv` keeps the raw `solvent` column
that leave-one-group-out needs. Column names carry the source column as well as
the source (`ligand.bunny_nih2::HOMO_Boltz`, `onehot.solvent::toluene`), because
two columns may join the same database.

Three measured facts fixed the one-hot design:

- **Full dummies plus an intercept are rank-deficient** and no correlation filter
  substitutes for holding one out. Pairwise r between k dummies is −1/(k−1): the
  filter rescues k = 2 (r = −1) and from k = 3 up keeps every one — −0.50 at
  k = 3, **−0.09 at k = 12**, below every threshold in `PREPROCESSING`.
- **The reference is the most frequent level.** `drop_first=True` drops
  alphabetically, which made a 2-of-20 singleton the reference on a real table.
- **A rare level needs its own rule**: the first pass provably keeps it, since
  min-max scaling maps a 0/1 column onto itself and a 1-in-30 indicator has a
  scaled variance of **0.032** against a 1e-4 threshold. `min_level_count` pools
  them into one `__other`.

A hold-out-only level needs no machinery: all five recipes begin with
`drop_constant`, which removes its all-zero training column inside every fold.
`ordinal` **refuses to infer an order** — sorting the levels would assert that
toluene < THF < water.

**A one-hot block is not swappable.** `refine.candidate_groups` and
`swap_candidates` honour `descriptor_groups_swappable`, falling back to the
`ungrouped` rule for older records. Mutation testing found that flag was
**decorative** — `matrix_from_encoders` hard-coded `False` rather than reading
`ENCODERS[...]["swappable"]`, so flipping the registry changed nothing. It reads
the registry at all four sites now.

**Whole-reaction fingerprints** (`rxn_fingerprints.py`). DRFP (MIT,
deterministic, its package version reproduces it) and rxnfp (a downloaded BERT —
the *weights* come from HuggingFace on demand but `torch`/`transformers` cannot,
so it refuses with the install command). rxnfp's revision is **required**:
`main` moves, and a run naming only the model cannot be repeated —
`require_pinned_revision` is separate from the encoder precisely so it is
testable without torch, because inline it was unreachable and a mutation
defaulting to `"main"` survived. A fingerprint is `exclusive`: the ligand is
inside the reaction SMILES, so combining it with a per-column descriptor counts
the ligand twice. Bits set in fewer than `min_support` reactions are dropped, for
the same reason rare levels are pooled. Measured on 750 reactions: 2048 bits →
1390 kept, and the estimate states that width **before** the run.

**Cross-validation is nested, and it has to be.** Feature selection and
preprocessing are refitted inside every fold (`pipeline.fold_prepare` →
`modeling.cv_predictions(prepare=...)`), and the folds are grouped by ligand
(`modeling.cv_folds`). Selection used to run once on the whole training set,
outside the loop; measured on a real 13-row, 178-descriptor run that was worth
**+0.10** on the headline figure, and — the number that matters — it lifted the
CV R² of a **shuffled** outcome to a median of **+0.66** (best of 20: +0.87)
against **−3.59** for the nested protocol. So the old CV R² had a null near +0.66,
not 0, which is why 0.98 was not a predictive accuracy. Each model reports
`cv_r2_selection_outside` beside `cv_r2` so old runs stay interpretable and the
gap stays visible. `test_a_pure_noise_outcome_does_not_cross_validate_well` is
the guard.

**Every split is grouped by ligand — including the inner CV, and including the
fallbacks.** Three separate holes were found and closed: `make_split`'s `random`
and `stratified_outcome` were row-wise; `cluster` clustered *rows*, so one
ligand's rows could land in different clusters; and `_group_holdout`'s fallback
was a row-wise permutation, which reintroduced the leak precisely when grouping
had already failed. `leave_group_out` still puts a ligand on both sides when the
group column varies within a ligand — that is the point of
leave-one-reaction-out — but it now records `grouped_by_ligand: false` and warns
that the score is not comparable with the other splits.

**Descriptor swapping draws on the near-duplicates preprocessing pruned, not on
the declared group** (`spec["swap_source"]`, default `correlated_twins`). The
substitution that means something is the twin that was discarded *for being a
twin*: it measures the same property the model already found useful, so the
question is "which reading of this fits better", not "does any other descriptor
fit better". `Preprocessor.record["twin_of"]` maps each dropped column to the
keeper it duplicated most closely, and `prefilter` records the same thing;
`pipeline` merges both maps, since whichever pass prunes at the tighter threshold
is the one holding the twins. Measured on `CS1_combined_ddg_yield_cut`, four
descriptors selected by correlation:

| recipe | kept | candidates by group | by twin |
|---|---|---|---|
| `standard` (r > 0.95) | 189/512 | 84 | **38** |
| `strict_pruning` (r > 0.85) | 89/512 | 139 | **51** |
| `minimal` (no pruning) | 512/512 | 316 | **0** |

Once a real model settled it was **8 against 237** per round, a 30x cut, and the
twin search reached a *better* refined CV R² (0.611 against 0.538) in 2 trials
rather than 6. Note the last row and the trap it names: a recipe that prunes
nothing leaves no twin to recover, and with no first pass either the search
correctly finds nothing — `refine.swap_candidates` returns a `note` saying so
rather than looking like a model that could not be improved. A swapped-in twin is
not in the preprocessed matrix, so `pipeline` builds an augmented one via
`Preprocessor.transform_extra` (training-row statistics, so no leak) and
**everything downstream of refinement must index that matrix, not `Xp`** — the
COBRA battery, y-randomisation and `store.save` all take a refined feature list.
`store` also has to reapply the first pass and re-augment, or a saved model is not
the model that was scored.

**A first pass over the descriptor table** (`prefilter.py`, `spec["prefilter"]`,
off by default) runs before any split: near-zero variance, then correlation, both
unsupervised. Two things about it are easy to get wrong.

- **"Zero variance" and "close to zero variance" need different rules, and
  neither subsumes the other.** Variance on a *min-max scaled* column is the
  unit-free test (a z-score sets every variance to 1, so it could never drop
  anything; a raw variance drops a good charge descriptor in electrons and keeps a
  constant measured in thousands) — but min-max scaling **normalises flatness
  away**: 1e-9 of noise around 5000 stretches across the whole [0, 1] and comes
  out with variance 0.048, indistinguishable from a real descriptor. So the scaled
  variance detects a *spike* and says nothing about magnitude, and a separate
  relative-range rule detects magnitude and says nothing about shape. Both, or one
  of the two failures goes straight through. **The output is unscaled** — scaling
  belongs to the per-fold preprocessing, which is unchanged.
- **It is fitted on every row, which is a real if mild cost.** Neither filter sees
  the outcome, so neither can manufacture a correlation — the same argument that
  already licenses the unsupervised preprocessing inside
  `validity.y_randomisation`. But the descriptor values of the rows you will hold
  out do influence which columns exist. `prefilter.apply(fit_rows=...)` restricts
  it; every run records which rows it used.

The correlation threshold is worth choosing rather than inheriting: on BUNNY the
count falls **512 → 125 → 64 → 38 → 13** as |r| tightens from 1.0 to 0.5, so 0.95
"because that is the convention" is picking a descriptor count blind. The
interface plots that curve (`prefilter.curve`, 0.03 s over 512 descriptors) with
the current threshold marked.

**That plot and its control used to disagree, twice over, and both halves were
real.** The x axis was `1 - threshold` ("independence required") while the slider
beside it read the threshold, so *raising* |r| moved the marker **left**; and the
curve was sampled every 0.025 while the slider stepped 0.005, so the marker fell
between two grid points while the count in the box next to it was computed at the
exact threshold — the two differed by a few descriptors for no reason a reader
could recover. `interactive.prefilter_curve` now plots |r| directly, keeping the
independence figure in the hover, and `prefilter.curve(include=...)` puts the
chosen threshold on the grid exactly, so the marker sits **on** the curve and its
count is the count in the box (verified: 48 = 48 at |r| = 0.873 on
`bunny_free_ligand`). One number, one direction, three places. **The plot is also
an input**: a `CustomJS` tap handler dispatches `prefilter-threshold` on `window`
with the x coordinate and the panel listens for it, because Bokeh is embedded as
a script fragment and there is no Python callback to hook. The same panel has a
number box. All three routes go through one `choose()` in the panel, so they
cannot drift apart again; when the shown count is for a different threshold from
the control, the panel says so rather than showing both silently.

**Scaling is not optional for the models that need it, and the run refuses the
one combination that would skip it.** Every preprocessing recipe z-scores except
`raw` ("No preprocessing"), and the scaling is fitted on each fold's training rows
only, so the question was never *whether* to scale but what happens when `raw` is
paired with a model that needs it. `MODELS[...]["needs_scaling"]` marks the seven
that do — ridge, LASSO, elastic net, PLS, kNN, SVR, Gaussian process — because a
penalty, a distance or a kernel is computed on the descriptor values as they
stand: unscaled ridge penalises a descriptor measured in thousands essentially not
at all, and unscaled kNN lets the largest-valued column choose the neighbours.
That is a **different model**, not a worse-conditioned one, so
`pipeline.run` raises rather than scoring it, and the Workflows step disables the
run and names the pair. `ols` and the tree models are marked `False` and are
genuinely unaffected: least squares is equivariant under a linear rescaling of a
column, and trees split on order.

Scaling is deliberately **not** wrapped around the estimator per model (an
`sklearn.pipeline.Pipeline` would be leak-free and automatic) because
`modeling.py` reads `getattr(est, "coef_", None)`, and wrapping it returns `None`
— the published equation is the point of the linear models here. `recipe_scales`
reads the recipe's *steps* rather than a flag, so a recipe added later cannot
claim to scale without a scaling step.

**`correlation_top_k` is feature selection, not preprocessing, and the deciding
property is that it reads the outcome.** It ranks descriptors one at a time and
cuts, which is the shape of a preprocessing filter, and the `prescreen_to` inside
the stepwise selector is the same operation. But an unsupervised step may be
fitted once over the whole table — that is exactly the argument that licenses
`prefilter.py` and the unsupervised preprocessing inside `validity.y_randomisation`
— while a step that looks at ee or yield must be refitted inside every fold or the
score measures the search. Fitted outside the folds it lifted the CV R² of a
**shuffled** outcome to a median of **+0.66**. So it stays in `SELECTORS`, and each
selector now carries `kind` (`filter` ranks singly, `wrapper` searches
combinations judged by the model) and `supervised`, which the interface shows.
`test_top_k_by_correlation_is_a_supervised_selector_not_preprocessing` also
asserts that every `PREPROCESSING` step is one of `drop_constant`,
`drop_correlated`, `scale` — all unsupervised — so moving it across would fail
loudly.

**Ligand grouping is now verified, not asserted — and three paths were row-wise.**
`make_split` wrote `record["grouped_by_ligand"] = True` as a **literal** in five of
the seven strategies; only `leave_group_out` computed it. So nothing checked, and
the interface's own "not grouped by ligand" warning — which fires on `False` — was
**structurally unreachable**. `workflows.check_grouping` now computes the
intersection for every strategy; a shared ligand **raises** everywhere except
`leave_group_out`, where it is the question being asked and keeps its warning.
`grouping["inner_cv_grouped_by_ligand"]` comes from `cv_folds`' returned flag
rather than a literal.

This was not hypothetical. `run-20260828-160632` ran with
`replicate_policy: "none"` — **30 rows for 17 ligands** — so grouping was
load-bearing on the data being modelled, and three places ignored it:

- **`cobra.extrapolate`** took no `groups` and ranked *rows*, so with replicates
  kept it held out one row of a ligand and fitted on its twin. Now holds out whole
  ligands; `held_out_index` is recorded so the invariant is checkable afterwards.
- **`cobra.optimisation_cycles`** drew bags of rows and appended rows to the
  training set. Now bags whole ligands.
- **`sparse_mlr.press_r2`** is leave-one-out Q² in closed form from the hat matrix,
  and leverage is a property of a *row* — it cannot be given a group. So the
  bidirectional stepwise search ranked every subset by an inflated Q². This one is
  **refused rather than substituted** (`pipeline.check_selector_grouping`): a
  criterion that quietly means something other than its name is worse than one that
  stops and names the fix.

The run also warns up front when rows outnumber ligands, instead of leaving it to
one model's card.

**COBRA's "best ligands" means the largest |outcome|, and it did not.**
`extrapolate` used `argsort(y)[-k:]` and `battery` hard-coded `direction="top"`, so
on Case Study I's ΔΔG‡ (−1.26 … +1.04, 13 ligands, fraction 0.1 → k = 1) it held
out **+1.04 and trained on −1.26** — the most selective ligand in the set was in
the training data of the test that exists to ask whether the model can reach it.
`optimisation_cycles` was worse in a subtler way: `threshold = cutoff *
y[train].max()` **inverts** once the best-so-far is negative (0.8 × −0.30 = −0.24,
*stricter* than the best ligand ever measured, so nothing qualifies), and on an
outcome straddling zero "80% of the best" interpolates the bar toward ΔΔG‡ = 0 —
which is *racemic*, the worst possible catalyst, not a mediocre one.

Nothing told COBRA what `y` meant: `ingest.OUTCOME_KINDS` is a membership tuple
with no metadata. `ingest.OUTCOME_OBJECTIVE` now carries it — `magnitude` for `ee`
and `ddg`, `higher` for `yield` — and `pipeline` passes it to both battery call
sites. Verified on the real run: `objective: magnitude`, and extrapolation held out
the two most selective ligands (−1.45, −1.53) against a training range topping out
at +0.29.

**Two cross-validation numbers were computed over different row sets.**
`cv_scores` took `sst` over **every** training row while `sse` covered only the
rows that received an out-of-fold prediction — and `cv_folds` drops a fold whose
training side has fewer than two rows, leaving those rows unscored. R² was
inflated, in one direction only. `modeling.pooled_r2` now takes both sums over the
same rows and records `n_scored` when it falls short. Reaching that state needs a
degenerate fold, so it was latent rather than live; the named function exists
because the arithmetic deserved a test rather than a comment. In the same place:
`cv["rmse"]` came from the **first repeat only** while `cv["r2"]` was the
multi-repeat mean, so a single-assignment error sat beside a many-assignment R².

**The fold count reported was not the fold count that ran.** `choose_cv` is asked
about every ligand in the table; `cv_folds` then clamps `k = min(n_folds,
len(uniq))` over the ligands left **after the hold-out**. Verified:
`cross_validation.folds` 17, every model's `cv.folds` 14. Resolved per workflow
now, with `folds_that_ran` collecting the distinct values and the banner naming
both. Related, same run: `dataset.n_ligands` read **30** — it was `len(y)`, the row
count — so `n_rows` and `n_ligands` are both recorded under their own names.

**The train/validation control always worked; two things around it did not.**
`choose_cv` honours an explicit value — the `requested` branch returns before the
≤25-ligand rule, and across 115 runs on disk there is not one case of `cv_folds`
set and leave-one-out delivered. What was wrong: the interface sent **`0`** for
"leave one ligand out", which landed in the same bucket as `None`/`""`/`"auto"` and
was read as *decide for me*. Below 26 ligands that is invisible; at 26 and above an
explicit request for leave-one-out silently returned 5-fold. The sentinel is now
`modeling.LOO_REQUEST = "loo"` (and `0` is still honoured, for saved specs), the
clamp is recorded rather than applied quietly, and the **Workflows step states the
resolved protocol before the run** — ligand count, hold-out, training ligands,
folds — so the automatic choice is not a surprise discovered on the results page.

**"Nothing to swap" named the wrong cause.** The note fired whenever
`n_candidates_total == 0` and always blamed a recipe that pruned nothing. On
`run-20260828-160632` the recipe had pruned **340** columns and 94 of the 172
survivors had a twin — the selector had simply chosen two descriptors that were
never the survivor of a correlated pair. Two causes now, distinguished by
`nothing_to_swap_because` and reported with the numbers, because zero twins is a
property of the descriptors *this model* chose, not of the recipe.
`min_gain_required`, `criterion_noise_std` and `min_gain_reason` are shown too —
all three were computed and none displayed, and they are the answer to "it tried 90
swaps and kept none".

**Three exclusive things to do about a missing descriptor, not two.**
`drop_incomplete` lost the *ligands*; the only alternative was median-filling.
`spec["drop_incomplete_columns"]` drops the *descriptors* with a gap and keeps every
ligand, applied **before** the row mask so the ligands it rescues count as
complete. On BUNNY the commonest gap is the 48 handed octant/quadrant columns
blanked for a mirror-resolved ligand, so dropping 4 of 17 ligands to protect 48 of
515 columns was the wrong trade and there was no way to make the other one.
Measured on 20 ligands with 6 mirror-resolved: **14 ligands / 512 descriptors**
against **20 ligands / 464 descriptors**, or 20/512 with 288 filled values.

It is part of the **cache key** (`drop_cols` in the `build_feature_matrix` memo
params) because the two policies build genuinely different matrices from the same
ligands. `features.build_matrix(keep_columns=...)` pins the list for a *saved*
model, which fixed a second thing: a candidate whose only gaps were in columns the
model never used was being discarded for a gap that could not affect it.

The percentages come from the boolean NaN matrix, not from `blank_columns` —
`coverage_for` `continue`s for an absent ligand *before* the gap scan, so an absent
ligand contributes to no column count and an overall figure derived from those
counts under-reports badly. Absent and partial cells are reported apart because
they need different remedies.

**A finished model's descriptors can be asked what else could have stood in
their place** (`alternatives.py`, `GET /api/runs/{id}/alternatives`, "Alternative
descriptors" on the model card). For each descriptor the model chose, the pool
columns correlated with it above `min_r` (0.8), and the model you would have with
each one swapped in - scored on the same folds, repeats, seed and metric as the
leaderboard, with the hold-out beside it. The near-duplicates preprocessing
pruned never reach the model card although they are often the property a chemist
can more easily measure, and `refine.py` searches this space during a run but
greedily, keeping only what improved.

- **The correlation is on the training rows of `Xp_aug`**, the same rows and
  preprocessing as `collinearity.py` - not `artifacts/descriptor_matrix.csv`,
  which is raw and holds the hold-out. The held-out outcome must not influence
  which alternatives are offered.
- **Two sources, flagged per row rather than conflated.** `pruned_twin` means
  this run discarded it *for duplicating this descriptor* (the substitution
  refinement makes, with a chain of custody); `pruned_twin_of_another` means it
  was pruned on someone else's behalf; the rest survived pruning in their own
  right and are offered because the question literally asks for correlated
  descriptors, which is a superset. Calling the second kind "its twin" would
  assert a custody this run does not have.
- **A one-hot sibling is excluded**, from `descriptor_groups_swappable`, for the
  reason refinement excludes it: at two levels the pair is r = -1, so the
  siblings would *top* the list while the swap is a sign flip. A constant column
  is left out too - it has no correlation rather than a correlation of 0.0.
- **Nothing is written back and no swap is adopted.** Unlike `cobra_on_demand`
  and `validate_on_demand` beside it, this takes no run lock and does not touch
  `results.json` or `rerank`, because reading the best of twenty scored swaps is
  a search and its maximum is biased upward exactly as `cv_r2_after` is. The same
  `min_gain` refinement uses - the criterion's own standard error over fold
  assignments - marks each row `delta_beyond_noise`, and a swap worth adopting
  should be re-run as a model of its own.
- Listing is free and scoring is one cross-validation per candidate, so they are
  two clicks and `max_candidates` (10) caps the list and reports the omission.
  Measured on a real 2-descriptor MVLR over a 693-descriptor pool: 285 columns
  correlate with an angle descriptor at 0.8, 17 scored in 1.3 s, none better.

**Several alternatives can be swapped at once, and the result becomes a model
of its own** (`alternatives.combination`, `pipeline.adopt_descriptor_swap`,
`POST /api/runs/{id}/alternatives/combination|adopt`). The one-at-a-time table
cannot answer "are these two better together": measured on a real 2-descriptor
MVLR, two swaps worth **-0.027** and **-0.047** of CV RMSE alone were worth
**-0.056** together, not -0.074 - they overlap, and only fitting the combination
shows it. Each swap's solo delta is reported beside the joint one for that
reason.

Adoption is the escape hatch `alternatives.py`'s own docstring points at - "a
swap worth adopting should be re-run as a model in its own right" - so it
**re-runs it** rather than promoting the preview's number: cross-validated on
the run's folds, seed and repeats with the descriptors fixed, its own
y-randomisation, `validity.assess`, `rerank`, written back under the run lock
and appended to the manifest as `adopt_descriptor_swap`.

- **One `scoring_context` serves all three callers** - the table, the preview
  and the adoption. A second set of folds or row slices would not fail loudly;
  it would make the preview promise a number the adopted model does not
  reproduce, and the gap would read as a finding. `alternatives.py` contains
  exactly one `modeling.evaluate(` call and a test asserts it.
- **The null is `manual`, not the parent's selector.** An adopted model never
  ran forward-BIC; redoing it on every shuffle gives the null freedom the
  observed model did not have. This was wrong in `validate_on_demand` first
  time: it reads `wf["spec"]["selection"]` off the *workflow*, so re-testing an
  adopted model would silently have used a different null from the one it was
  adopted with. Both paths branch on `adopted_swap` now.
- **The choosing cannot be tested away, so it is recorded.** The combination was
  picked by reading cross-validated scores, so the new model's CV figure is
  post-selection exactly as `refinement.cv_r2_after` is: `cv_r2_is_optimised` is
  set, and the card says "chosen by hand after the run" with the replacements
  and the number of swaps scored - *not* the refinement wording, which describes
  a search that ran during the run. The permutation test holds the descriptors
  fixed, which is the right null for a model stated in advance and is **not** a
  test of the choosing. And the preview warns that picking by the hold-out
  column spends the hold-out.
- **The same combination twice is refused** by name and rank: two identical rows
  would make the second look like corroboration of the first.
- `defaultModelName` labels an adopted model `manual`, because naming it `fBIC`
  puts a claim about how it was built into a filename.

**Collinearity inside a finished model is reported as numbers**
(`collinearity.py`, `GET /api/runs/{id}/collinearity`). The signed-r heat map
already existed but sat behind a `<select>`, and it read
`artifacts/descriptor_matrix.csv` — raw, all rows including the hold-out, with an
`if c in X.columns` filter that silently omitted a swapped-in twin. The new check
computes on the **training rows of the matrix the model was fitted on**, via
`rebuild_model_matrix`, and refuses loudly if a feature cannot be rebuilt. Two
numbers, because neither answers the other:

- **pairwise R²** against `sparse_mlr.MAX_INTRA_MODEL_R2 = 0.5` — the limit the
  stepwise search already enforces, so a model is judged by the rule that built it
- **VIF**, which catches one descriptor predicted by the others *together*. A model
  can have every pair below 0.35 and a VIF of 84; that is exactly when the
  coefficients must not be read as separate physical effects, and no pairwise
  number can show it. The verdict names that case (`inflated`) separately from
  ordinary pairwise overlap (`collinear`).

On a real 5-descriptor ridge model: 4 pairs over 0.5, worst 0.77, max VIF 9.0.

**The results table's R² is now the model the verdict describes.**
`model["cv_r2"]` **is** the post-refinement value — `out = {**cand, **out}` lets
`refine_model`'s fresh `evaluate` win — and `validity.assess`, the sort key and
`best_cv_r2` all read it. The table deliberately displayed
`cv_r2_nested_before_refinement` instead, so the R² shown and the verdict beside it
described **different models**. The refined figure is the headline now, marked `*`
as an optimum, with **CV R² (before swaps)** in the next column. The caveat stands:
`cv_r2_after` is the maximum of many correlated estimates, and the hold-out plus
the p-value are what settle it.

**A descriptor cell needs a `min-width`, not only a `max-width`.** Every
`table.grid td` is `white-space: nowrap; max-width: 260px; overflow: hidden;
text-overflow: ellipsis`, and under `table-layout: auto` that ellipsis never fires:
the cell widens instead and pushes the right-hand columns out of the window. `td.wrap`
sets `white-space: normal` with one descriptor per line — but a max-width alone let
the other seventeen columns squeeze the cell to 91px, wrapping every name over three
lines. Measured: the longest real BUNNY name needs **247px** including padding, so
`min-width: 260px`.

**An "untested" model can be settled afterwards**
(`pipeline.validate_on_demand`, `POST /api/runs/{run_id}/validate`).
`spec["n_validated"]` (5) tests only the first few kept models by index in the
sorted loop; everything past it gets `y_randomisation = None`, which `assess` turns
into the verdict `untested` — deliberately ranked *below* `pass`, because nobody
testing it is not the same as it passing. Three things here are **not** a mirror of
the COBRA on-demand path:

- **The null must search `Xp_aug`, not `Xp`.** The test redoes the whole descriptor
  selection on every shuffle, so it needs the pool the run searched.
  `rebuild_model_matrix` re-adds only the twins *this model's* feature list names,
  which is right for COBRA and wrong here. Measured on a real model: **87 columns
  against 249** — the null would have had a third of the search space, and so an
  optimistically small p-value. `rebuild_model_matrix` now returns both.
- **`rank` is verdict-first**, so one new p-value can reorder every row.
  `pipeline.rerank` re-applies the run's own key and refreshes the manifest
  summary; `ResultsTable`'s `onRefresh` prop — declared and never passed — is now
  wired to `reload`.
- **The null can collapse.** Every permutation failing gives `p_value: None` and
  the verdict stays `untested`; that result is still written, with its note,
  because "ran and could not be scored" is a different fact from "not run".

Both on-demand paths now take a per-run lock and re-read `results.json` under it:
two overlapping writes would lose one result, and the validation path rewrites
`rank` on every row. Verified: the on-demand p-value reproduced the eager one
exactly (0.0323, null mean 0.0869) for the same model.

**Screening starts from the data, and lists every model — saved or not**
(`catalogue.py`, `GET /api/screening/origins`, `POST /api/screening/models`).
It used to be a flat list of `Pick` cards over saved models only, with no way to
ask "what has been modelled on this file".

**An origin is the file's own hash** (`catalogue.origin_key` → `file.sha256_16`),
never the project name and never the session id. The project name is free text and
editable, and `sessions.py` says outright that two projects may share one; the
session id is exact but too narrow — each upload of the same file mints a new one,
and one file here spans **55 sessions under three different filenames**. Runs join
to an origin through `spec.session_id`, and a run whose session is gone lands in an
`unknown` bucket rather than being dropped.

Within an origin, the run's `dataset.table_hash` is the badge of *comparability*:
it hashes the modelling subset, so it collapses across re-uploads and differs when
the outcome or the row filter differ. The table says so when more than one appears.
**Outcome is part of the filter, not a column** — CV R² for an `ee` model and a
`ddg` model are not comparable, and the table is ranked by CV R².

The list is **exhaustive** — no top-N, because a ranking over a truncated list is a
claim about a sample. Measured: 76 models for one file and database, 813 unfiltered,
in 0.2 s. Three widenings made it possible, each a few lines of fields that were
already on disk and simply dropped by a projection: `store.list_saved`
(+`candidate_id`, `session_id`, `table_hash`, `performance.test`, `workflow.split`),
`pipeline.list_runs` (+`session_id`, `table_hash`, `n_rows`, `n_ligands`),
`sessions.list_sessions` (+`file_sha256_16`, `table_hash`).

**Screening no longer needs the model saved first.** `store.predict` was split into
`_predict_with(bundle, meta, ligands)` plus two wrappers; `store.bundle_from_run`
refits the estimator from `rebuild_model_matrix`, which is four lines on top of what
`store.save` already did. Verified identical to the saved path over 60 candidates,
and that is the invariant — an exhaustive table that offered rows it could not act
on, or acted on with a *different* model, would be worse than the short list it
replaced. The Excel export and the PCA map still need a saved folder, and the
interface says so rather than failing.

**Sorting is new; there was no clickable `<th>` anywhere in the codebase.**
`bySortKey` puts `null` **last in both directions** — most columns are legitimately
absent (COBRA on some models, the permutation test on a few), and a comparator that
lets direction reach the null branch fills the top of a descending sort with blanks.

**A Bokeh hover with no `renderers` attaches to every glyph, and shows `???` on
any whose source lacks the fields.** `prefilter_curve` drew the chosen-threshold
marker from plain lists (`fig.scatter([chosen], [n_kept], ...)`), so Bokeh gave it
a private source holding only `x`/`y` — and it is the glyph a reader is most likely
to hover, being the threshold they just picked. `TOOLS` has no `hover`, so the two
stacked boxes were one HoverTool emitting one tooltip per hit renderer. Fixed by
naming the renderers and giving the marker a real `ColumnDataSource` with the same
four columns. `parity` had the same latent defect on its 1:1 diagonal.

**`projection` filtered NaN out of the candidates and not out of the measured
block.** Safe while the descriptor list came from one model over its own
databases; not once a projection unions several models' descriptors, because no
molecule then carries every column. `np.linalg.svd` raises "SVD did not converge",
which says nothing. Both blocks are filtered now, with
`n_measured_omitted` and a note — on a real cross-database union, 4 of 17
molecules are left off the map and it says which and why.

**"test it" looked like it did nothing, and the cause was that the row moved.**
`rank` is verdict-first, so a tested row that comes back `fail` is re-inserted at
the bottom; the slot the user was watching then holds a different model whose cell
still reads "test it", and the moved `<tr>` takes `document.activeElement` with it
so the browser's scroll anchor is lost. Nothing calls `scrollTo` — the jump was an
artefact of the keyed row move. `ValidateOnDemand` now reports where the row went,
`ResultsTable` highlights it and scrolls it into view, and `reload` returns its
promise so the spinner cannot clear while the table is still the old one. Also
real, separately: `onRefresh` was **not passed** at the `ModelCard` site, so the
detail page never refreshed after a test.

**`samples_per_feature` was rows per descriptor, and it gates a verdict.**
Labelled "ligands per descriptor" and checked against
`min_samples_per_feature = 5.0`. Replicate rows carry **identical** descriptor
vectors, so they add no degrees of freedom against overfitting — the figure was
inflated by exactly the replication factor. On a 30-row / 17-molecule table with 4
descriptors: **7.5 passes, the honest 4.25 fails.** It counts distinct molecules
now, with `rows_per_feature` kept beside it. This is the only units error in the
audit that changed a verdict rather than a caption, and it will move some existing
models toward `fail`.

**Molecules and rows, each under its own name.** The rule: a **molecule** is the
counted entity — what is split, folded and held out. A **ligand** is what it is
chemically — the library, the class, the identity. `features.coverage` and
`build_matrix` are internally consistent *in rows* and every key is named
`n_ligands*`, so the molecule counts were added alongside rather than renaming
JSON that saved models read. Corrected in the interface: the Coverage header, the
three gap options, the **≥ 8 gate** (8 rows of 4 molecules used to pass), the
protocol preview (it counted rows, so it could promise 5-fold where the run does
leave-one-molecule-out), the estimate screen, and the session list. Two latent
traps closed while there: `n_ligands_if_dropping_columns` tested membership against
a list **truncated to 200**, over-reporting survivors; and an unreadable input
SMILES becomes a `None` key, which made `sorted()` on the incomplete set raise.

**The stepwise selector no longer refuses replicates — it collapses them, weighted
by n.** `press_r2` is leave-one-**row**-out from the hat matrix and leverage cannot
be grouped. Replicate descriptor rows are **bit-identical** (verified on three real
runs: 0 of 13 multi-row groups differed across all 512 columns), so collapsing to
one row per molecule with the mean outcome and `w_i = n_i` makes the same closed
form exactly leave-one-molecule-out. Verified to 1e-16 with **unequal** counts (13
molecules × 2 rows, 4 × 1): the weighted collapsed fit reproduces the full-data OLS
coefficients, and the closed-form Q² equals explicit leave-one-molecule-out
refitting. `sparse_mlr` gained `w` through `_solve_with_leverage` / `press_r2` /
`_press_from` / `score_subset` / `search`; `select_features` takes `groups`.

Two honest caveats recorded with it. The Q² denominator is over the **molecule
means**, so it excludes within-molecule scatter — that scatter is the measurement
noise floor rather than model error, but it makes the number not comparable with a
row-wise Q² on the same table. And the row-wise version is **not reliably
optimistic**: measured over 40 synthetic problems it came out higher in 18 of 40.
It is the wrong statistic, not an inflated one; the earlier note claiming inflation
was wrong.

**Selection has never seen hold-out data**, asked and answered:
`select_features` has no parameter through which it could arrive, both call sites
index by `tr` (`pool.iloc[tr]`, and `rows = _tr[a] ⊆ tr` inside the folds), and the
stepwise branch passes no validation block, so `gap_penalty_applied` is `False`
unconditionally — a fact that was true and is now written into the record.

**A 100/0 hold-out is a real option.** `clean_test_size(0)` silently returned 0.2,
so a request for no hold-out became an 80/20 one with no record; and a zero
reaching `make_split` would still have held out one whole molecule, because every
fraction branch computes `max(1, round(f * n))` — for `y_equidistant` the single
most extreme molecule, for `scaffold`/`cluster` an entire arbitrary-size group.
Zero now means zero for every strategy, with `no_hold_out` and a note. The
downstream plumbing already handled an empty hold-out: `Xte`/`yte` become `None`
and `validity.assess` reports the external check as `passed: None` rather than a
failure.

**The screening table's "duplicates" were not duplicates.** They differ by
**hyperparameters**, which the table did not show: ridge α over {0.01 … 100} spans
CV R² **0.076 → 0.430** with the same descriptors, the same split and the same
folds; kNN's `n_neighbors`/`weights` spans 0.594 → 0.663. Averaging them would mix
a barely-penalised model with a heavily-penalised one. So the columns were added —
`hyperparameters_label`, the run's **code fingerprint** (a lasso model's CV R²
stepped 0.840 → 0.836 → 0.783 → 0.779 across 39 runs while its hold-out numbers
never moved, and the first step happened under the *same* git commit, so only the
per-file hashes catch it), `labels` (the replicate fact, read from the manifest's
`n_rows` vs `n_ligands`, never from mutable session state), and `fitted_on`.
`collapse_repeats` is opt-in and **strict**: it groups only rows identical in model,
hyperparameters, selection, preprocessing, descriptors, split, folds, table hash
*and* code. On real data that merged 44 groups of 265 models, every one with zero
spread — genuine re-runs and nothing else.

**Screening refits on train + test before predicting**, which is standard practice
and means the estimator that predicts is not the fit the scores describe. Handled
rather than flagged: `equation`/`importances` are **recomputed** from the refit
(copied from the run they would contradict the estimator in the same file —
measured difference up to 0.068 on a real model), the train-only pair is kept as
`equation_train_only`, `training_data.fitted_ligands` is what `in_training_set`
reads so a held-out molecule is not reported as unseen, `train_ligands` keeps
meaning the evaluation split, and `fitted_on` travels through `list_saved` into the
screening row so a refitted model is never ranked against a train-only one. The
caveat is stated on the screening result. `bundle_from_run` does the identical
refit, so an unsaved model and a saved copy still predict identically — verified.

**One verdict order, in `pipeline.VERDICT_ORDER`**, mirrored in `app.jsx`:
pass ▸ untested ▸ borderline ▸ fail. "untested" is second on purpose — nobody
having tested a model must not promote it above a tested pass, but it is not a
measured failure. A plain string comparator sorted alphabetically, which put
`borderline` first and `pass` third.

**A union projection over several models' descriptors** —
`POST /api/screening/projection`. `interactive.projection` needed no change; the
work is reconciling several models, and three things are reported rather than
swallowed: a model whose descriptors cannot be rebuilt, the measured molecules left
off the map, and models fitted on different `table_hash` values. Beside it, the
measured and predicted **distributions**, which immediately earned their place: on
a real selection the models predicted down to **−18.8 kcal/mol** against a measured
range of −1.49 to +0.16 — a ΔΔG‡ no chemistry supports, and a linear model has no
ceiling to stop it.

**The first pass is estimated on one row per molecule, not on every row.** Both
filters are estimates over rows, and a molecule's replicate rows carry **identical**
descriptors — so keeping them reweights every variance and every correlation toward
whichever molecules happened to be repeated, and inflates the sample size the |r| is
judged against, without adding one bit of information about the descriptors.
Deduplicating is the correct estimate, not an approximation.
`prefilter.one_row_per_molecule` feeds `apply(fit_rows=...)` and the matching new
`curve(fit_rows=...)`, so the curve and the count beside it keep agreeing. Measured
on the real 30-row / 17-molecule table at |r| > 0.95: **185 descriptors kept over
rows against 189 over molecules** — four descriptors were being called
near-duplicates by the duplicate rows alone.

**The candidate cap on the ligand map ranked by the signed prediction.**
`interactive.projection` kept "the 500 highest-predicted" of 1049, which on ee or
ΔΔG‡ discards the strongly (S,S)-selective candidates first — exactly the ones a
chemist wants to see. It now takes an `objective` from the same
`ingest.OUTCOME_OBJECTIVE` table COBRA's "best few" uses, ranks by |prediction|
under `magnitude`, and the note says "the 500 most selective" rather than
"highest-predicted". Both projection endpoints pass it - the per-model one
("One model at a time") did not until 2026-09-08 and showed the most positive
predictions; `test_every_projection_route_ranks_candidates_by_the_outcomes_objective`
now checks every call site.

**The split plot is interactive, because "which molecules" was the question it
could not answer.** `interactive.split_composition` draws one point per row with
the molecule, its structure and its measurement count on hover, the median of each
side as a line, and a clickable legend; it reports rows *and* molecules per side
(25 rows / 14 molecules against 5 / 3 on a real run). The hover names its
renderers, so it does not attach to the median lines — the `???` lesson applied.

**Correlation maps carry the number in the cell.** Colour answers "quite
correlated"; only the figure answers "is this pair past the R² = 0.5 limit the
stepwise search enforces", which is the decision the map exists to inform. Added to
`plots.descriptor_correlation` (matplotlib text annotations, white on the dark ends
of the diverging palette) and to the new `interactive.correlation_map`, which is
offered beside the screening projection: a PCA answers how much of the spread two
axes carry and says nothing about whether two descriptors are the same thing. On a
real two-model selection it immediately found `NMR_shift_C2_avg` /
`NMR_shift_C2_max` at R² 0.94.

**A saved model has a default name.** The placeholder used to be an example nobody
could act on, so models were called whatever was quickest to type.
`defaultModelName` builds `dataset_outcome_MODEL_selection_Nd_hyperparameters_split`
— e.g. `hydride_modeling_propert_ddG_RR_topk_7d_alp100_rand` — with abbreviations
(`MVLR`, `RR`, `GP`, `RF`, `fBIC`, `topk`, `yeq`…) and an ASCII outcome token,
because `outcomeShort` gives the typographically right `ΔΔG‡` and the folder slug
would strip it to nothing. The hyperparameters are in there because that is the
field that made near-duplicates look identical. Pre-filled and editable, with a
reset.

**The screening projection lists its descriptors and which model uses each.** "9
descriptors" does not say what the axes mean. `descriptors_by_model` gives the
per-model breakdown, shown as a table behind a `<details>`.

**The COBRA battery** (`cobra.py`, `spec["cobra"]`, on by default for the
validated models; Cao & Cavallo, *Cell Rep. Phys. Sci.* 2024, 5, 102348, MIT,
reimplemented not vendored) adds five tests, two of which exist nowhere else here:

- **Extrapolation to the best few** — hold out the *top* ligands by measured
  outcome, not a random few. On a real Case Study I model with LOO Q² 0.65 this
  predicted the single best ligand at −0.1 against a measured 12.0, below its own
  training maximum of 3.5. A random hold-out cannot ask this question, and it is
  the question a catalyst optimisation asks.
- **Simulated optimisation campaign** — bags of three, predict, "measure", add to
  the training set, retrain; scored as a classifier against `cutoff × best
  measured so far`. Precision is the number a screening budget is spent on and it
  is not monotone in R²: that model reached precision 1.00 with recall 0.18
  against a 11% base rate.
- Plus leave-one-**ligand**-out Q², COBRA's **scaled** R² form of y-scrambling
  (null/observed, reported as max and mean rather than only a p-value), and
  bootstrap stability of predictions *and* of coefficients — the second can be
  large while the first is small, which is exactly when an equation should not be
  read as a physical claim.

COBRA also records the Pearson correlation between each shuffled outcome and the
real one, which is worth keeping: on 10–13 rows, one of 200 "shuffles" landed at
r = 0.90 with the real y. That draw is not evidence of anything, and without the
record it is invisible.

**Almost all of a run's time is descriptor swapping, and how much is set by where
the swaps come from.** `refine.refine_model` tries every *other* member of a descriptor's group
in its place, per descriptor, for up to `refine_rounds` (3) rounds. BUNNY's steric
group holds 348 of its 512 descriptors, so one steric descriptor in a model costs
347 cross-validations per round. Measured on a real run (24 workflows × 6 models,
`n_best` 20, `n_permutations` 1000): **286 s for the refinement of the *first*
model**, against 1.8 s for all 24 preprocessing steps, 0.3 s for all 24 selections
and 0.09 s for all 24 splits — 99.2% of the recorded time in one step.
Cross-validation costs, timed on 13 rows × 2 descriptors: ridge/lasso/PLS ~1 ms,
kNN 4 ms, **random forest 620 ms**, so the model family that wins the leaderboard
decides whether refinement takes minutes or hours. Second is y-randomisation:
~690 ms per permutation with a random forest, i.e. **11 min per model at
`n_permutations` = 1000**. The model search itself is noise by comparison.

`runtime.swap_trials` now counts this from the actual source — group sizes for
the wide search, the measured correlation structure for the default one, which
`main._twin_counts` measures in 0.03 s — instead of the flat guess of 25 it used
to make — the old estimate was out by a factor of ~50,
which is how a run advertised as minutes ran for hours. `measure_unit_cost` also
charged the first family measured for importing scikit-learn (~0.9 s), which made
OLS look three thousand times more expensive than ridge and scaled the whole
estimate by it; it now warms up before timing.

**`n_best` is per workflow by default** (`spec["n_best_scope"]`, `per_workflow` or
`overall`). One workflow whose scores happen to be high used to fill the whole
kept list, so the comparison between splitting and preprocessing designs — the
actual experiment — never got made. Note the cost: per-workflow keeping multiplies
the refined models by the number of workflows, and refinement is the dominant
stage, so `n_best` 20 over 24 workflows means 480 refinements. `results["keeping"]`
records the scope, the total and the count per workflow.

**"Chemist's choice" (`selection: "manual"`) is the one mode with no selection
optimism.** The descriptors are given in `selection_params["features"]` as the
prefixed matrix column names (`bunny_nih2::NMR_shift_C2_min`), so nothing is
searched: y-randomisation then measures the model rather than the search, and the
cross-validated number means what it says. Two deliberate departures from the
other selectors:

- **The rows/3 cap does not trim the list.** An explicit choice is a hypothesis,
  and silently deleting half of it tests a different model. The excess is reported
  in `exceeds_guard_by` and in the `max_descriptors_reason` the interface already
  shows.
- **Descriptors missing from the matrix are named, loudly.** This is the normal
  case, not an edge one: measured on `CS1_combined_ddg_yield_cut`, the `standard`
  preprocessing recipe keeps **189 of 512** and removes three of the four
  descriptors in the published Case Study I equation. Use `minimal` to keep an
  explicit list intact — with it, all four survive and ridge reaches CV R² 0.68 on
  10 training rows (`exceeds_guard_by: 1`).

**The picker offers survivors, and each survivor's pruned twins as alternatives**
(`POST /api/sessions/{id}/descriptor-choices`). Offering a descriptor the pruning
has already removed is offering something the model cannot use, so the list is the
survivors at whichever threshold prunes first — the first pass if it is on (exact,
one pass over every row) or the tightest recipe threshold otherwise (approximate,
since the recipe is refitted per fold; the interface says which). For each
survivor, the descriptors discarded *for duplicating it* are offered as
alternatives with their |r|, because those measure the same property: on
`bunny_nih2` at 0.95, `LUMO_Boltz` has 11 — `LUMO_low_E` and `LUMO_max` at r =
1.000, then the electrophilicity index ω. Picking one replaces the parent in place
and can be swapped back.

**A chosen twin has to actually reach the model, or the offer is a lie.**
`pipeline.selection_pool` gives the **manual selector alone** the augmented matrix
(preprocessed columns plus the pruned twins, scaled by `transform_extra` from
training-row statistics); every automatic selector still sees `Xp`, since letting
`correlation_top_k` rummage through the twins would simply undo the pruning and
hand back all 323. `fold_prepare` widens each fold the same way, with that fold's
own statistics, so nothing leaks. Verified on a real run: `ω_Boltz`, pruned as a
duplicate of `LUMO_Boltz`, was served with no `not_available` warning in a
workflow whose recipe kept 178 of 512 columns.

**`refinement.cv_r2_after` is an optimum, not an estimate.** `refine.py` searches
descriptor swaps *by* cross-validated R², so its winning value is the maximum of
many correlated estimates and is biased upward by construction — nesting cannot
fix a search that sits outside the loop. Judge a refined model on the hold-out
and the y-randomisation p-value.

**ROBERT is still not installed and has never been invoked.** All splitting,
preprocessing, selection, hyperparameter search and cross-validation is our own
`workflows.py` + `modeling.py`. Hyperparameters are not tuned in an inner loop:
the whole grid × model families × workflows is scored and then *ranked* by the
same CV R² it reports, so the leaderboard maximum carries a winner's curse on top
of everything else. On the run examined the kept leaderboard ran median 0.942 /
minimum 0.901, so the inflation there was systematic rather than
selection-of-the-maximum.

**A published negative control:** the Case Study II manuscript model reports
R²_test = −0.27 against validation R² = 0.80. If the verdict machinery ever
calls that a pass, the thresholds are wrong.

**ΔΔG‡ is a derived column, and a `ddg` column in the uploaded file is ignored.**
`ingest.build_clean_table` computes it from `ee` *after* replicate aggregation —
ee is the measurement, so the mean of the replicate ee values is what gets
converted; converting first and averaging ΔΔG‡ would average a non-linear
function of the measurement. `DERIVED_OUTCOMES = ("ddg",)` and
`MODELLABLE_OUTCOMES = OUTCOME_KINDS + DERIVED_OUTCOMES`; `OUTCOME_KINDS` is
deliberately unchanged so column *detection* never hunts for a ddg column. The
published sheets carry their own `ddg` at the truncated R — that column is kept as
`ddg_in_file` and reported, never modelled and never silently overwritten. A row
at exactly 100% ee keeps its ee and gets a blank ΔΔG‡ (invariant 5), and the
pipeline's outcome-NaN filter then drops it from a ΔΔG‡ run only. The interface
defaults the outcome to `ddg` whenever it exists **and** asks, on the Workflows
step; the default without the question was cosmetic, because `ee` is always
present so the old "re-point if absent" effect never fired.

**Bidirectional stepwise MVLR is wired up, and its criterion is not optional.**
`workflows.SELECTORS["stepwise_bidirectional"]` drives the existing
`sparse_mlr.search`. Read their code before changing anything here
(`SigmanGroup/python-modeling/mlr_utils.py`):

- **`n_candidates = 30` is the beam width over candidate _models_**, not a
  descriptor budget — it appears only as `n_candidates * step` when trimming
  surviving subsets. Their descriptor list is never truncated: step 1 is
  `todo = [(feature,) for feature in features]`.
- **Their criterion is leave-one-out Q²** (`calculate_q2` with `LeaveOneOut()`).
  So `criterion="press"` is *their* protocol computed in closed form from the hat
  matrix, not a departure from it. It matters because training R² is monotone in
  terms added: with it the search takes `max_terms` every time (measured: 8 of 8
  problems) and both the backward step and the gap penalty become decoration,
  where PRESS stopped early on 4 of 8. `press_r2` agrees with refitting
  leave-one-out to 1e-9.
- **The backward step is inert at the default 3 terms**, and this is honest rather
  than broken: we enumerate *all pairs* exhaustively where they grow pairs from a
  beam of singles, so every subset the backward step could propose has already
  been scored. It becomes observable at 4 terms with a beam smaller than the
  number of pairs — measured 4383 subsets against 3129 forward-only. `backward` is
  switchable so the comparison can be made rather than argued about. A test
  written at the default settings passes with the backward step deleted; there are
  two tests here for exactly that reason.
- **The pool bound is ours, not theirs.** They can afford no prescreen because the
  search runs *once*; we refit selection inside every fold of every workflow, so
  their effectively-exhaustive pair stage arrives multiplied by folds × workflows.
  `prescreen_to` (120) is a **count**, not a threshold on |r|: a threshold bounds
  nothing predictably, and on 13 rows the null 95th percentile of |r| is ≈ 0.55, so
  a cut at 0.3 admits noise wholesale while a cut at 0.55 admits ~26 of 512 by
  chance alone. Any univariate cut also discards suppressors that matter only in
  combination. When it bites, the record carries the |r| at the cut *and* the null
  |r| for that row count. **The real dial is the unsupervised first pass**, which
  cannot manufacture a correlation.
- Cost, measured: **0.43 s per call on 90 descriptors × 17 rows, against 0.005 s
  for forward-BIC** — 86×, growing with the square of the descriptor count.

**Selection is now a priced stage, because for one selector it is the dominant
one.** `runtime.selection_calls` counts folds × repeats × workflows *plus*
`n_permutations × n_validated`, because `validity.y_randomisation` redoes the
selection on every shuffle. On a real 17-ligand run that was **267 calls, 250 of
them for the permutation test**, and the estimate went from "2 seconds, longest
stage descriptor swapping" to "30 seconds, longest stage descriptor selection".
`main._selection_width` applies the first pass and the widest recipe once so the
timing is on the width the selector actually sees — timing the stepwise search on
all 512 columns when the recipe keeps 90 would overstate it thirtyfold.

**`ols` is relabelled "Multivariate linear regression (MVLR)".** It always *was*
multivariate linear regression — least squares on whatever the selection step
chose — and chemists were looking for an MVLR entry that was already there. **The
registry key stays `ols`** so saved models and cache entries keep resolving.

**The COBRA battery runs on every kept model by default, and that is expensive.**
It used to be gated on `i < n_validated`, silently covering 5 models of a possible
several hundred. It now has `spec["n_cobra"]` (None = all, 0 = none eagerly) and
`results["cobra_scope"]` records the count and the reason. `runtime.cobra_fits`
prices it: **3,177 fits per model** at 200 cycles on 13 ligands (LOO + y-scrambling
× folds + 2 × bootstrap + extrapolate + campaign), so all 480 kept models of a
24-workflow run is **1.5 M fits** — minutes with linear models, days with a random
forest at 620 ms a fit. `POST /api/runs/{run_id}/cobra` runs it per model
afterwards, which is where it earns its cost: choosing between two or three
finalists. Verified that the on-demand battery reproduces the eager one on all
twelve metrics for the same model, which is the real invariant — it depends on
`pipeline.rebuild_model_matrix`, now shared with `store.save` rather than
duplicated, since a divergence there does not fail loudly, it silently
characterises a *different* model from the one the leaderboard scored. The
on-demand result is written back into `results.json` and appended to the run's own
manifest as `cobra_battery_on_demand`; `finish()` is deliberately not called
again, so the run's completion time is not re-stamped.

**All twelve of COBRA's radar metrics were always computed; five were shown.**
`cobra.battery()["pcs"]` has exactly twelve. Two different things make one `None`
and they must not read the same: a test that **could not run** on this many
ligands, and a metric that is **undefined** although its test ran. Measured on a
real 13-ligand run, `campaign_precision` was `None` with the campaign having made
40 decisions — the model simply never called a ligand good, which is a finding, not
a missing test. Each test now reports `ran`, and `pcs_unavailable` gives a reason
per missing metric. Note also that `pipeline` calls `battery(select=None)`, so
COBRA's y-scrambling measures the **fixed model** while `validity.y_randomisation`
above it redoes the whole search — `selection_redone_each_cycle` says which, and
the interface now states it.

**A radar over twelve incomparable scales has to normalise, and the rule has to be
stated.** `plots.cobra_axis_values`: R²-like clipped to [0, 1]; errors and
bootstrap spreads become 1 − value/(outcome range); the chance metrics become
1 − value. So outward is better on every axis, which is the only property a radar
is good for, and the raw values stay in the table beside it.

**The self-test's number is 0.802, and it was not reproducible before.**
`make_demo_data.py` seeded each synthetic library with `abs(hash(key))`, and
Python randomises string hashes per process, so every fresh install generated
different descriptors: two clean checkouts of one commit gave CV R² 0.3561 and
0.8332, and the documented 0.7794 no longer reproduced anywhere. `demo_seed` is
CRC32 of the library name. Measured in two clean checkouts under
PYTHONHASHSEED 11 and 22: both 0.802, both selecting exactly the planted
`buried_volume` and `homo`.
`test_the_demo_descriptors_are_the_same_in_every_python_process` runs the draw
under two hash seeds. A machine with demo data generated before the fix keeps
its old numbers until `data/demo/` and `data/features/*_demo/` are regenerated.

**The interface is served with `no-store` *and* an mtime-stamped URL.** Neither
alone was enough: babel-standalone fetches `app.jsx` through a cache entry the
header on our own fetches does not govern, so an edited interface kept rendering
the previous version against the current backend — a fixed bug looking unfixed and
a new control looking missing. `main.index` rewrites `/static/app.jsx` to
`?v=<mtime>`, which makes an edited file a different URL that no cache can get
wrong. This is what makes `./run.sh` reliably show your changes.

## Platform

Developed on macOS; **Linux is equivalent, Windows needs the two things below.**

**Text I/O names UTF-8 explicitly, everywhere.** On Python 3.11 an unencoded
`open`/`to_csv`/`read_text` uses `locale.getpreferredencoding()` — UTF-8 on Linux
and macOS, **cp1252 on Windows**. cp1252 cannot represent a Greek letter, and
real descriptor names contain them: `μ_max` is in MolSSI's amines library and
`Nσyy` in the Chem. Sci. C benchmark, so a Windows install raised
`UnicodeEncodeError` writing its own descriptor matrix. BUNNY's own non-ASCII
characters — `Å`, `²`, the en-dash — all happen to be *in* cp1252, which is why
this was invisible until the MolSSI libraries and the benchmark sets arrived.
`test_text_and_csv_io_names_utf8_so_windows_can_read_a_greek_descriptor` scans
the source and fails on a new unencoded call. JSON is safe either way:
`json.dumps` escapes non-ASCII by default and nothing here passes
`ensure_ascii=False`.

**`run.py` is the only entry point** (`run.sh` just execs `python3 run.py`).
Standard-library only and importable under Python 3.9, because that is what
macOS's `python3` is on a laptop that has never been used for Python.

**Dependencies live in `pyproject.toml` and are locked**, in `uv.lock` and in
`requirements.lock` (exported from it; `requirements.txt` only forwards to the
lock). After editing `pyproject.toml`: `uv lock` then
`uv export --frozen --no-dev --no-hashes --no-emit-project -o requirements.lock`;
CI fails if either is stale. Before this, `>=` ranges gave each colleague
whatever was newest on install day - a fresh clone got RDKit 2026.9.3 against
2026.3.5 here - and the first multi-user day was mostly installation failures.
Measured causes, each now handled in `run.py` and tested in
`tests/test_bootstrap.py`:

- **Only Python 3.11-3.14 can install it**, `requires-python = ">=3.11,<3.15"`.
  numpy>=2.3 needs 3.11; the pinned scikit-learn 1.7.2 has no 3.15 wheels, so
  pip tries to compile it. macOS's `python3` is 3.9.6. `run.py` uses uv when
  present (`uv sync --frozen --inexact --no-dev` - it fetches a Python itself,
  and `--inexact` keeps a hand-installed `robert`); otherwise it looks for
  `python3.14`…`python3.11` / `py -3.x`, and says what to install if none.
  `MIN_PYTHON`/`MAX_PYTHON` must match `requires-python`; a test checks.
- **A venv existing was taken as "installed".** A failed first install left
  `.venv/bin/python`, every later start skipped pip, and installing a correct
  Python did not help because the 3.9 `.venv` stayed. Now a marker
  (`.venv/.ligandlab-install.json`, the lock's sha256) is written only after
  success, a changed lock reinstalls on the next start (so `git pull` needs no
  `--install`), and a `.venv` made with an unsupported Python is rebuilt.
- PyYAML was imported but undeclared, arriving only via `uvicorn[standard]`.

Verified from a clean copy of the repo: the pip route launched from Python 3.9
found 3.14, installed, served `/` and `/api/workflows`, and passed the 324
tests; both routes replaced a planted 3.9 `.venv`.

Everything else was checked and is fine: paths go through `pathlib`, the atomic
writes use `Path.replace` (which is `os.replace` and overwrites on Windows), and
the one `subprocess` call passes a list with no shell. The optional
dependencies all have Windows wheels (`ord-schema` → protobuf; `drfp` → xgboost).
Note `descriptors.py status --verify` and the docs still say
`./.venv/bin/python`; on Windows that is `.venv\Scripts\python`.

## Invariants — do not regress these

Each has a named test in `tests/test_layer.py`. Most exist because the failure
was found once and has no visible symptom.

1. **Every split is grouped by ligand.** A ligand in several rows (pooled
   reactions, replicates) moves as a unit. Row-wise splitting inflated test R²
   by ~0.02 in 8 of 10 seeds, invisibly.
2. **Scaling is fitted on training rows only.**
3. **No missing descriptor reaches ROBERT.** `robert_io.prepare` *refuses*
   rather than warns, and passes `auto_fill=False` — ROBERT would otherwise
   KNN-impute silently, making an imputed value indistinguishable from a measured
   one.
4. **Missing descriptors are dropped by default, never imputed silently.**
5. **100% ee is refused**; ≥99.5% is flagged.
6. **An enantiomer pair with the same-sign outcome blocks the run.** Their
   descriptors are identical, so as written they cancel.
7. **Noise-floor statistics are suppressed below df = 5.** A precise-looking
   ceiling from two measurements is worse than none.
8. **Cache keys include the RDKit version** (`chem.fingerprint()`). RDKit's
   canonical output has changed between releases; cached canonicalised keys would
   otherwise go stale silently.
9. **SMILES validity is checked in descriptor files as well as user input.** An
   unreadable library row used to vanish, and its ligand was then reported absent.

## Known limits — be honest about these

**Little has been run against real data.** As of 2026-08-26 the three BUNNY
libraries load and verify, and `thermo.py` is checked against the paper's own
`ddg` column for 23 real Case Study I rows. Everything else in the tests is
synthetic or taken from the paper's tables. No model has been fitted to real
data, and ROBERT has never been invoked.

- **`stereo.py` and `matching.py` RDKit paths have now executed** (RDKit
  2026.03.5), and the prediction that this was the most likely place to find a
  bug was right — two were found and fixed:
  1. `analyse` keyed its rows on the SMILES *as typed* while `mirror_smiles`
     returns a *canonical* one, so no enantiomer pair was ever found unless the
     user happened to type canonical SMILES. A same-sign pair passed silently and
     `fold` folded it — invariant 6 defeated with no symptom. It also split one
     ligand written two ways into two ligands, which would have broken replicate
     and split grouping.
  2. `BIARYL_SMARTS` tested only "is this a biaryl bond" — every aromatic ring
     atom has two aromatic neighbours — so plain 2,2'-bipyridine and even
     biphenyl came back `undecidable` instead of `achiral`, and the paper's
     achiral exclusion could not run over two of BUNNY's six classes. Replaced
     by an ortho-crowding test on both rings of the axis.

  Both have named regression tests on the real RDKit path, and both were
  confirmed to fail on reversion (VERIFY.md §2). `matching.py`'s tautomer and
  salt paths are exercised by `descriptors.py status --verify`.
- **`robert_io.run()` has never invoked ROBERT.** The handoff files are tested;
  the invocation is not.
- **The old engine is unverified and slated for deletion during M1:**
  `modeling.py`, `workflows.py`, `validity.py`, `plots.py`, `main.py`,
  `pipeline.py`, `refine.py`, `runtime.py`, `store.py`. Reviewed against a
  *stubbed* scikit-learn only. `sparse_mlr.py` replaces the linear part.
- **The y-randomisation null test is not implemented** (milestone M2). Until it
  is, any "pass" verdict is provisional.
- **`stereo.py` is not wired into the pipeline.** Nothing in `ingest.py`,
  `pipeline.py` or `main.py` calls `analyse`, `classify` or `fold` — only the
  tests and `examples/02`. So invariant 6 currently guards the *module*, not any
  run. Wiring it in at upload is milestone M3a. The *descriptor-lookup* half of
  the enantiomer problem is now solved in `features.resolve` and does not depend
  on it; what M3a still adds is the same-sign contradiction check and the
  pair-to-replicate folding of the outcome column.
- **Leave-one-group-out needed three separate fixes to be usable at all**, and
  the lesson generalises: a split that cannot be configured from the interface is
  not a feature. (1) `ingest.build_clean_table` carried through only
  reference/notes columns, so a `rxn` or `batch` column was dropped before the
  split could see it — detection now has a `group` category plus a content rule
  for unrecognised label columns. (2) `sessions` discarded the detected list
  twice, once in the upload whitelist and once in `set_mapping`'s merge.
  (3) `expandWorkflows` sent `split_params: {}` for every split, so the column
  was always empty and the run died mid-way; there is now a picker fed by
  `/api/sessions/{id}/group-columns`, the run button refuses to start without a
  column, and `pipeline.run` refuses up front naming the columns that would work.
- **The achiral exclusion is deliberately not implemented.** The paper removes
  achiral ligands before ee modelling; that is a filter the user applies to their
  own input table, and `stereo.classify` is there to tell them which ligands
  those are. Not worth an app step.
- **Baselines are not wired into the pipeline.** `baselines.py` works standalone;
  nothing calls it automatically. SI §6.4 found `type_pyox` alone reached
  Q²_test = 0.663, so this matters.
- **The gap-penalty weight of 0.5 in `sparse_mlr` is invented.** The SI describes
  the penalty but not its weight, and on synthetic data it demoted a correct
  model from rank 1 to rank 11. Each model reports `rank_without_gap_penalty` so
  the disagreement is visible. Needs calibrating against Case Study I. **It does
  not apply on the pipeline path at all**: inside a fold there is no validation
  block, so `criterion="press"` is used and `gap_penalty_applied` is `false`.
- **The COBRA battery's default is expensive by design and only the estimate
  stands between the user and it.** `n_cobra` defaults to every kept model; with
  `n_best` 20 over 24 workflows and a random forest that is days of compute. The
  estimate names it as the dominant stage and says which dial to turn, but nothing
  refuses the run. If this ever bites someone, the answer is a confirmation step,
  not a quietly lowered default.
- **The screening map is capped at 500 candidates.** Each point embeds its
  structure as a PNG data URI, so a thousand of them is a document the browser has
  to hold in memory. The cap keeps the highest-predicted and `omitted_note` says
  how many were left out; the table and the Excel export have all of them.
- **Bokeh canvases could not be confirmed painted in the automated browser.** The
  preview pane in this environment creates the Bokeh document and root but never
  paints a canvas — for the *unchanged* parity plot as well as the new screening
  map — so the map was verified structurally instead (colour mapper, colour bar,
  both glyph sets, embedded structures, hover fields, the cap and its note). If a
  rendering bug exists in these plots, this verification would not have caught it.
- **`sparse_mlr.py` has not been diffed against
  `SigmanGroup/BNNY/modeling/linear_modeling_oos_validations_cs1.ipynb`.** It
  implements the documented protocol independently. Do not vendor their code —
  `SigmanGroup/python-modeling` carries **no licence file**.
- **BUNNY contains 6 conflicting duplicate structures** — same structure, two
  rows, different descriptor values, first row wins. Measured with RDKit
  2026.03.5 via `python descriptors.py status --verify`: 1068 rows → 1062 unique
  in each of the three libraries. (The figure of 4 recorded here previously was
  `freeligand_demo`, measured in degraded text-matching mode.)
- **The 48 handed descriptors are withheld from mirror-resolved ligands**, not
  relabelled: reflection permutes the octant and quadrant labels and the code has
  no way to know BUNNY's axis frame. Withholding is the safe direction — the
  ligand stays usable for the other 464 — and no published Case Study I model
  uses a handed descriptor, so nothing currently needs it.
- **Unresolved from the SI:** which parent complex the free-ligand geometry was
  extracted from. §4.3 says the metal was removed "from the complex" without
  saying which, and the two give different ligand conformations.
- **`LICENSE` is a placeholder.** MIT, unconfirmed. The repo is private; settle
  it before that changes. Caltech may have views.
- **`names.axes` takes the first site token it finds**, so a name mentioning two
  (`Sterimol_B5_N2_Ni`) is assigned one. Fine for grouping, possibly not what a
  chemist would call the site.

## Working conventions

- **Every refusal names the cause and the fix.** Bad data must produce an
  actionable message, never a plausible-looking number.
- **Tests name the failure mode they guard against**, in the docstring.
- **Provenance over convenience.** Runs write manifests hashing code,
  environment, inputs and outputs. If a step cannot be explained afterwards,
  it is not finished.
- **Notebooks are gitignored.** Sources live in `examples/*.py` (jupytext percent
  format, committed and diffable); `python make_notebooks.py` generates
  `notebooks/`. Notebook outputs make diffs unreadable and can carry unpublished
  data.
- **`data/incoming/` is gitignored** — third-party validation data lives there.
- Verify with `python tests/test_layer.py` (no pytest needed) or `pytest tests/ -q`.
  CI runs both plus the examples.

## First actions in a new session

Run these three; they take under a minute and are the cheapest way to find a
broken environment. All three were run on 2026-08-27 with the results noted.

**Use `./.venv/bin/python`, not `python`.** The bare interpreter on this machine
is a miniconda 3.13 with scikit-learn 1.9 and pandas 3, which is not the pinned
environment and will not reproduce a coefficient comparison. Measured: bare
`python` reports 3.13.5 / sklearn 1.9.0 / pandas 3.0.5, the venv 3.11.15 /
1.7.2 / 2.3.3. On Windows the interpreter is `.venv\Scripts\python`; every
command below is otherwise identical. `python run.py` is safe to invoke with the
*wrong* interpreter, because it only uses it to find the venv and then serves
with `.venv`'s own — verified by checking which interpreter ends up serving.

1. `./.venv/bin/python tests/test_layer.py` — 120 tests, no pytest needed. Was
   101; the 19 added cover derived ΔΔG‡, the bidirectional stepwise selector,
   COBRA's coverage and its per-metric reasons, the priced estimate, project
   naming, the design summary and the screening map. Every one of them was
   confirmed to fail on reverting the fix it guards (VERIFY.md §2).
2. `python examples/02_stereo_checks.py` — the RDKit stereo paths. It now
   asserts its own verdicts, so it fails rather than printing something wrong:
   bipyridine and phenanthroline `achiral`, biisoquinoline `undecidable`, the
   corrupted enantiomer pair blocking.
3. `python descriptors.py status --verify` — 6 conflicting duplicates per
   library, 1068 rows → 1062 unique, and confirmation the libraries load.

**Check the environment before trusting a modelling result.** `pyproject.toml`
pins `scikit-learn==1.7.2` and `pandas<3` because M1c reproduces published
coefficients, and RFECV/SelectKBest defaults have moved between releases:

```
python -c "import sys, sklearn, pandas; print(sys.version.split()[0], sklearn.__version__, pandas.__version__)"
```

Then `PLAN.md` milestone M1a. Note before starting it: 392 of the case-study
column names are non-ASCII, some carry trailing whitespace, and each row has both
`experimental_smiles` and `computational_smiles` — reconciling those two is
deliberately **not** an app step, it is done externally, so the ligand column is
always named explicitly.

**Rows can be removed from the structures gallery, and the unit is the molecule
rather than the row** (`sessions.set_excluded_rows`, `main._rows_by_molecule`,
`POST /api/sessions/{id}/excluded-rows`). The gallery is where a wrong ligand
shows itself, so it is where it can be dropped; the alternative was editing the
spreadsheet and uploading it again, which loses the session. Four things it does
deliberately:

- **The file is never touched.** The excluded rows are a session decision, kept
  as 0-based positions in `raw.csv`, recorded in the history and reversible.
  `sessions.modelling_table` is `raw_table` minus them and is what `set_mapping`
  reads, so the tidy table, the validation issues and every count on screen are
  about the rows being kept.
- **`source_row` comes from the index, not the position.** It was
  `[i + 2 for i in range(len(df))]`, which renumbers every row after a gap, so a
  message about row 14 would have named row 12 of the sheet once row 9 was
  removed.
- **One drawn molecule can stand for several rows**, and they move together. On
  the confirmed table the gallery is one row per molecule, so each item carries
  the rows of the file it covers - matched on the canonical SMILES, for the same
  reason every other join here is: a text comparison would present as a molecule
  that cannot be removed. Removing one spelling of a pyridine and leaving the
  other under the same key is exactly the failure.
- **Removing everything is refused**, and a re-read clears the exclusion
  entirely, since the row numbers then name different rows.

**The header row is detected, not assumed** (`ingest.detect_header_row`). Most of
the case-study sheets carry a numeric index row above the names, so a plain
`header=0` read gives columns called `0`…`15`, `x1`…, a first data row of the
names themselves, and no detectable ee column — the user is then left choosing
columns by number, which is how this was reported. The test is a property of the
*boundary*: how many columns hold a non-numeric name directly above a number.
Anything measured on the data below a candidate can only improve as the candidate
moves down, so it slides straight past the real header; this peaks at it. Ties go
to the earliest row, since every row skipped is a row of data lost. Verified over
all 22 sheets of the two case-study workbooks: row 1 wherever there is an index
row, row 0 for `univariate` and the two `CS2_*_yield` sheets that genuinely have
names in row 0. The choice, its reason and its source (`detected`/`given`) travel
in `info` and are shown in the interface with a number box to override them —
`POST /api/sessions/{id}/reread` re-reads the stored upload at another row or
sheet and discards the tidy table, because a mapping naming columns from the
wrong header row is worse than none.
