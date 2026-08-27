# Plan

Revised 2026-08-26 after (a) deciding to delegate the modelling engine to
ROBERT, and (b) reading the BUNNY supporting information. Both change the shape
of the project substantially.

Reference: Gutiérrez-Valencia, N. E., Schleinitz, J., Wild, T. H., et al. (2026).
*BUNNY: An N,N-bidentate nitrogen ligand descriptor library — development and
application to modeling of Ni-catalyzed asymmetric cross-electrophile coupling
reactions.* ACS Catalysis. https://doi.org/10.1021/acscatal.6c02585

---

## 1. Architecture decision

We stop maintaining our own modelling engine. ROBERT
([docs](https://robert.readthedocs.io), Dalmau & Alegre-Requena, *WIREs Comput.
Mol. Sci.* 2024, 14, e1733) does CURATE → GENERATE → PREDICT → VERIFY better
than we do, is peer-reviewed and CI-tested, and needs no AQME when descriptors
are precomputed — which BUNNY's are.

**What we delete** (~1,200 lines): the model zoo and its fixed hyperparameter
grids, generic preprocessing recipes, the generic split catalogue, and the
single-test validity module.

**What we keep, because nothing else does it:**

| Ours | Why it has no equivalent |
|---|---|
| BUNNY library management | Versioned, coverage-checked, provenance-per-batch descriptor libraries. AQME generates descriptors; nothing manages a curated one |
| ΔΔG‡ handling | Sign convention, temperature, the singularity at 100% ee |
| N,N data integrity | Enantiomer pairs, achiral ligands in an ee set, yield-gating |
| Chemically meaningful splits | Leave-one-class-out, leave-one-substituent-out, leave-one-ligand-out. ROBERT has none of these |
| Baselines | Morgan fingerprints and ligand-class one-hot, run automatically |
| Descriptor-set comparison | NiH₂ vs NiF₂ vs free ligand, head to head |
| Sparse MLR (Sigman-style) | See §2 — ROBERT cannot reproduce it |
| Descriptor-group swapping | Derived from BUNNY's own naming axes |
| Provenance | Wraps ROBERT's outputs so the chain stays unbroken |
| Next-experiment suggestion | Nothing equivalent |

**What we keep that I expected to delete.** ROBERT's model list is RF, MVL, GB,
GP, AdaB, MLP, Voting Regressor. The published models are 2–3 parameter MLR
selected under an intra-model collinearity constraint (Case Study I) and kernel
ridge / k-nearest-neighbours (Case Study II). ROBERT has neither KR-R nor KNN-R,
and its MVL path filters by permutation importance rather than doing sparse
subset selection. So a small, well-tested **sparse-MLR module stays** — it is
what the published models are and what the field expects for an interpretable
model. Everything else in the zoo goes.

---

## 2. What the SI settles

Reading §4.3, §5, §6 resolved most of the open questions and added several.

**ΔΔG‡ is confirmed, with the constants.** From Table S15, +71% ee ↔
1.04 kcal/mol and −79% ee ↔ −1.26 kcal/mol, which pins

```
ΔΔG‡ = RT · ln[(100 + ee) / (100 − ee)]        T = 298.15 K
```

Sign convention, quoting the SI: a positive value corresponds to the enantiomer
commonly obtained with an (R,R) ligand, negative with an (S,S) ligand. This is
exactly the risk R2 flagged — it is real, and the paper handles it by convention.
Our job is to *record* that convention and *check* datasets against it.

**Descriptor names are systematic, so swap groups can be parsed rather than
hand-listed.** Observed names include `NMR_shift_C2_min`, `%Vbur_Ni_3.5Å_min`,
`SASA_surface_area(Å²)_max`, `Sterimol_B5_N2_Ni(Å)_morfeus_min`,
`Buried_Sterimol_B1_N2_Ni_5.0(Å)_max`, `%Vbur_Ni_octant_–,+,–_min`. Four axes:

| Axis | Values | Swap meaning |
|---|---|---|
| conformer condensation | `min`, `max`, `Boltz`, `low_E` | same property, different ensemble summary |
| complex | NiH₂ (square planar), NiF₂ (tetrahedral), free ligand | same property, different model complex |
| buried-volume radius | 2.0, 2.5, 3.0, 3.5, 4.0 Å | same property, different sphere |
| site | N1, N2, C1, C2, Ni | same property, different atom |

This is a better grouping than the hand-written `descriptor_groups` I built, and
it removes work from you.

**Column names are a parsing hazard.** They contain commas, parentheses, `Å`,
`²` and en-dashes. Our ingest normalises column names, which must not mangle
these. Needs an explicit test.

**N1/N2 assignment is already defined** (SI §4.3.1), so risk R6 shrinks from
"invent a convention" to "record theirs": for all classes except PyOx, N2 is the
sterically bulkier position assigned by buried-volume hemispheres with C1/C2
following their nitrogens; for PyOx, N1 is the aromatic and N2 the aliphatic
nitrogen. Both belong in BUNNY's metadata and on screen.

**Ligand classes are enumerated:** bipyridine, phenanthroline, bi-oxazoline,
biimidazole, pyridine-oxazoline/pyridine-imidazole, bisoxazoline. Chelate ring
size (5- vs 6-membered) is a further natural grouping. This is the taxonomy for
leave-one-class-out, replacing the Murcko scaffold split that collapses a BiOx
series to a single scaffold (risk R4).

**Two things the paper does that we do not, and should.**

1. *Baselines.* §6.4 benchmarks the descriptors against Morgan fingerprints
   (radius 2) and one-hot ligand class. Sobering result: `type_pyox` alone
   reaches Q²_test = 0.663, competitive with the best descriptor model. Any tool
   that reports a descriptor model without that comparison is flattering itself.
2. *Leakage-aware selection.* §6.4 identifies the same problem as risk R1 —
   feature selection on ligands spanning multiple classes leaks into a
   leave-one-class-out evaluation — and fixes it by selecting features on a
   y-equidistant split of the training set, retraining on the full training set,
   and pooling Q² across held-out sets. Their selection metric also penalises the
   train–validation gap. We should adopt both.

**Splits to add** (we have none of these): y-equidistant, Kennard-Stone,
leave-one-ligand-out, leave-one-class-out, leave-one-substituent-out (substituent
α to the nitrogen of the chiral moiety: Ph, iPr, Cy, Me, Bn…).

**Grouped splitting is mandatory, not optional.** Case Study II splits 70/30 by
*ligand*, not by experiment, because the same ligand appears in several reactions.
Splitting by row would leak. We currently average replicates, which hides this
rather than solving it.

**Two data-integrity rules taken straight from the paper.** Achiral ligands are
removed before ee modelling. Case Study I also removes experiments predicted
below 30% yield — ee is not meaningful at low conversion. Both should be offered
as explicit, recorded filters.

**A `rxn` covariate is first-class.** Both case studies pool two reactions with a
one-hot reaction indicator. We have no notion of a condition covariate.

**A gift: a published negative result.** The Case Study II manuscript model
reports R²_test = −0.27 (MAE 0.30 kcal/mol) against validation R² = 0.80. If our
verdict machinery calls that a pass, our thresholds are wrong. It is the best
negative control we could ask for, and it is already published.

**Public code to diff against:** `SigmanGroup/python-modeling`,
`SigmanGroup/Multi-Threshold-Analysis-Public`, and `SigmanGroup/BNNY` — the last
containing `modeling/linear_modeling_oos_validations_cs1.ipynb`, which generates
the §6.4 numbers.

---

## 3. Risk register

| # | Risk | Status |
|---|---|---|
| R1 | Uncontrolled workflow search on 25–60 ligands | Sharpened. The SI shows the honest protocol; adopt it (M2) |
| R2 | Enantiomer / ee-sign integrity unchecked | Confirmed real; convention now known (M3a) |
| R3 | Descriptor groups cannot cross databases | Reframed. §6.1.4 finds NiH₂ ≠ NiF₂ ≠ free in predictive value, so cross-complex swapping must be opt-in, and comparison is the better feature (M3b) |
| R4 | Scaffold split useless for N,N series | Replaced by the paper's own class/substituent taxonomy (M3c) |
| R5 | No test suite | Unchanged (M4) |
| R6 | Donor-atom ordering undefined | Mostly dissolved: BUNNY defines it, we record it (M3d) |
| R7 | selftest never run on real scikit-learn | Unchanged (M0) |
| R8 | No temperature; ee modelled directly | Constants now known; singularity at 100% ee still needs handling (M1c) |
| **R9** | **Row-wise splitting leaks when a ligand appears in several experiments** | New, from CS II (M3e). Also affects ROBERT's own internal CV — see §7 |
| **R10** | **No baselines, so a descriptor model is never shown to beat "which class is it"** | New, from §6.4 (M2) |
| **R11** | **Descriptor column names contain commas, parentheses and non-ASCII** | New; resolved by reversible sanitisation, see §7 (M1a) |
| ~~R12~~ | ROBERT's duplicate filter removing genuine replicates | **Dismissed.** Source read: it drops only fully identical rows, so replicates survive. The real consequence is the opposite — nothing catches enantiomer pairs either (§7) |
| **R13** | **ROBERT's `auto_fill=True` silently KNN-imputes missing descriptors**, overriding our coverage handling where a gap is dropped or imputed *with a warning* | New, from source. Decided: discard incomplete ligands by default, assert zero gaps at the handoff, and set `auto_fill=False` (§7) |

---

## 4. Milestones

### M0 — Confirm the install
`python selftest.py`. Accept when all checks pass on real scikit-learn and RDKit.
Note that this tests code much of which M1 will delete; it is still the cheapest
way to find a broken environment.

### M1 — Reproduce the published models

**Inputs, and where they come from.**

| File | Source | Used for |
|---|---|---|
| `hydride_modeling_properties_w_experimental_data.xlsx` | `SigmanGroup/BNNY` | CS I — M1a, M1c |
| `fluoride_modeling_properties_w_experimental_data.xlsx` | `SigmanGroup/BNNY` | CS II — M1d |
| `Descriptor_libraries_BUNNY.zip` (12.2 MB, CC-BY-4.0) | [Zenodo 10.5281/zenodo.19224101](https://doi.org/10.5281/zenodo.19224101) | full library — coverage, M1e, virtual space |
| `modeling.yml` | `SigmanGroup/BNNY` | the environment to reproduce against |

The two xlsx files hold descriptors and experimental data **already joined**,
whereas the pipeline expects an experimental table plus a separate descriptor
library. So M1a begins by splitting one into those halves — a useful first
exercise for the name sanitisation and the coverage logic. The Zenodo library is
not needed until M1e.

Note that the two files match the SI's own finding: CS I's best models use the
hydride (NiH₂) descriptors, CS II's the fluoride (NiF₂).

**Environment.** `modeling.yml` pins Python 3.11.13, scikit-learn 1.7.2, numpy
2.3.3, pandas 2.3.2, RDKit 2025.09.1, plus optuna, scikit-optimize, xgboost,
shap, statsmodels and a pip dependency `artemis-ml==2.0.0` (unidentified — check
it). Our `requirements.txt` says `scikit-learn>=1.3`, which is too loose:
RFECV and SelectKBest defaults have moved between versions, so **M1c must run
against 1.7.2** for a coefficient mismatch to be informative rather than
ambiguous. ROBERT is absent from that environment, confirming the published
models predate it.

**M1a — plumbing.** Split the CS I xlsx into an experimental table and a
single-file descriptor database. Confirm the descriptor matrix round-trips with
column names intact (R11), the N1/N2 convention is recorded, coverage matches the
paper's ligand counts, and the descriptor block has no gaps before any handoff
(R13).

*Inspected 2026-08-26 — what the files actually look like:*

- **The header row is not row 0, and it varies by sheet.** `CS1_BnCl_ddg` has a
  numeric index row at 0 and its real header at 1, so a plain read yields integer
  column names `0..533`; the fluoride file's `univariate` sheet reads correctly
  with `header=0`. **Done:** `ingest.detect_header_row` decides, records the
  reason it decided, and takes an override — from the interface as well as from
  `--header-row`. Correct on all 22 sheets of the two workbooks.
- **392 non-ASCII column names** on that sheet alone (`μ_Boltz`, `μ_min`, …), and
  some carry trailing whitespace (`'substrate2_smiles '`, `'product smiles '`).
  R11 gets a real workout.
- **One file is not one case study.** The hydride file has 12 sheets including
  `CS2_*`; the fluoride file has 9 including `univariate`, `biox`, `box`, `pyox`.
- **`yield`, `ee`, `ddg`, `*_ddg_yield_cut` and `CS1_combined_ddg_yield_cut`
  already exist**, so the yield gate and the two-reaction pooling can be checked
  against the paper's own numbers rather than only implemented.
- **Ligand identity:** rows carry both `experimental_smiles` and
  `computational_smiles` plus `experimental_stereochem`. Reconciling those is
  **deliberately not an app step** — it is done externally — so the reader
  requires the ligand column to be named explicitly and guesses nothing.

*Status:* `scripts/split_bunny_xlsx.py` does the split. On `CS1_BnCl_ddg`:
520 descriptors, 392 non-ASCII names all round-tripping through `NameMap`, zero
gaps, 23 ligands. On `CS1_combined_ddg_yield_cut`: 17 ligands over 30 rows —
the pooled-reaction case that makes grouped splitting mandatory (R9).

**Coverage, and the enantiomer problem — resolved.** Exact matching put the CS I
combined set at **13 of 17** in all three libraries, and every one of the four
misses was an *enantiomer* of a ligand BUNNY does hold (`diagnose_absent`: cause
`stereochemistry`, `n_genuinely_absent: 0`). BUNNY stores one enantiomer per
constitution — 436 of 440 chiral entries have no mirror in the library — while
the sheets record the configuration used.

`FeatureSet.resolve` now falls back to the mirror image, which is *exact* for any
descriptor invariant under reflection. The 32 octant and 16 quadrant descriptors
are not invariant — reflection permutes their labels, and the permutation depends
on BUNNY's axis convention, which a SMILES does not carry — so they are withheld
from a mirror-resolved ligand rather than guessed. Result: `bunny_free_ligand`
goes to **17/17**; NiH₂ and NiF₂ stay at 13/17 for the *full* descriptor set but
carry all 17 ligands for the 464 invariant ones, **including all four descriptors
in the published Case Study I equations**. So M1c is unblocked.


**M1b — ΔΔG‡.** Implement the conversion above: temperature input (column or
per-dataset), refusal at 100% ee, an explicit recorded policy for censored
entries (">99%"), and the (R,R)-positive sign convention as a declared,
checkable field.

**M1c — Case Study I, sparse MLR.** Reproduce, with the y-equidistant split:

```
ΔΔG‡ = 0.4439 + 0.4280·NMR_shift_C2_min + 0.2435·%Vbur_Ni_3.5Å_min
       train R² 0.86, MAE 0.17    validation R² 0.95, MAE 0.11 kcal/mol

ΔΔG‡ = 0.4439 + 0.5274·SASA_surface_area_max − 0.5543·Sterimol_B5_N2_Ni_min
       train R² 0.93, MAE 0.17    validation R² 0.71, MAE 0.29 kcal/mol
```

Needs the intra-model collinearity constraint (R² ≤ 0.5 between selected
features) and standard scaling. **Accept when** coefficients and statistics match
to rounding, across all three splits (y-equidistant, Kennard-Stone, random) as
tabulated in Table S42.

**Allow for the R offset.** The paper truncated R to 0.001987 kcal/mol/K; we use
the SI-exact 8.314462618/4184. Its `ddg` column therefore runs 1.03e-4 lower in
relative terms, ≤1.6e-4 kcal/mol over this range. Small, but it propagates into
fitted coefficients, so the tolerance must absorb it rather than the mismatch
being read as a protocol difference. See `backend/thermo.py`.

**M1d — Case Study II via ROBERT.** The non-linear case. ROBERT lacks KR-R and
KNN-R, so exact reproduction is not the goal; the goal is that ROBERT's best
model lands in the same performance band, and that **our verdict machinery
reports the negative external R² honestly.** Accept when a model with
R²_test = −0.27 is not labelled `pass`.

**M1e — descriptor-set comparison.** Reproduce §6.1.4: NiH₂ beats NiF₂ and free
ligand for CS I, while CS II's best model uses NiF₂. Accept when the app produces
that comparison as a report rather than requiring three manual runs.

Explicitly also a success: finding that we *cannot* reproduce these. Better found
now, on data where you know the answer.

### M2 — Honest evaluation (R1, R10)

Adopt the §6.4 protocol: select features on a y-equidistant split of the training
set, retrain on the full training set, pool Q² over held-out sets, and use a
selection metric that penalises the train–validation gap. Add Morgan-fingerprint
and ligand-class-one-hot baselines to every report.

**Accept when** (i) the pipeline reproduces the §6.4 ranking tables, (ii) on
shuffled outcomes no model passes over ≥20 shuffles, and (iii) every report
states whether the descriptor model beat both baselines.

### M3 — N,N domain awareness

- **a. Stereochemistry pre-check, at upload.** Runs when the experimental CSV is
  dropped, alongside the existing column detection — before descriptors are
  touched and long before ROBERT is invoked. *Partly done:* the descriptor-lookup
  half is in `features.resolve` (see M1a). What remains here is the same-sign
  contradiction check and folding a pair into a replicate in the outcome column.
  The **achiral exclusion is deliberately out of scope** — it is a filter the
  user applies to their own table, and `stereo.classify` tells them which ligands
  it applies to. Mechanism: canonicalise with
  stereochemistry, build the mirror image by inverting every stereocentre,
  canonicalise that, and compare.

  | Comparison | Meaning | Action |
  |---|---|---|
  | mirror == itself | the ligand is achiral | flag; expect ee ≈ 0, and exclude from ee modelling as the paper does |
  | mirror found in dataset, opposite signs, similar magnitude | consistent enantiomer pair | fold onto the declared reference configuration; **the pair becomes a replicate**, contributing to σ |
  | mirror found, same sign | contradiction — data entry or sign convention | hard error, blocks the run |
  | mirror found, opposite signs, very different magnitude | suspicious | warn with both values |

  One canonical-SMILES comparison therefore covers both the achirality check and
  the enantiomer check. The reference configuration ((R,R) positive, per SI
  Table S15) becomes a declared, recorded field rather than an assumption.

  *Caveat:* this covers tetrahedral and double-bond stereochemistry. Axially
  chiral ligands — atropisomeric biaryl N,N systems — are handled poorly by
  RDKit's stereo perception, so the check must say when it cannot decide rather
  than reporting "no pair found".

  Also here: yield-gating filter, and the achiral exclusion the paper applies.

  **Accept when** a corrupted CS I dataset — one enantiomer pair with both ee
  positive, one ligand with stereochemistry stripped, one low-yield row — is
  caught at the upload screen with an actionable message for each.
- **b.** Descriptor groups parsed from BUNNY's naming axes; cross-complex
  swapping opt-in with the §6.1.4 caveat shown.
- **c.** Splits: y-equidistant, Kennard-Stone, leave-one-ligand-out,
  leave-one-class-out, leave-one-substituent-out.
- **d.** N1/N2 convention as a required, displayed metadata field.
- **e.** Grouped splitting keyed on ligand ID, plus a first-class condition
  covariate (`rxn`). Accept when no ligand appears in both train and test of any
  split.

### M4 — Tests
pytest over ingest and every warning code, the ΔΔG‡ conversion including its
edge cases, all splits, grouped-split leakage, the batch store's corruption
paths, provenance and cache. Regression tests for the scaffold-split,
parquet-bytes and coverage/matrix bugs. Fixtures from M1.

### M5 — Suggest the next experiment
Expected improvement and UCB over the scored virtual space, using GP uncertainty
where available. Accept when hiding the top CS I ligands and asking for
suggestions surfaces them early — a retrospective test the published data makes
possible.

### M6 — Deferred
HPC submission, automated descriptor generation, ligand enumeration.

---

## 5. Sequencing

```
M0  install check           one command
M1  reproduce BUNNY         a→b→c→d→e, the real starting point
M2  honest evaluation       adopt the SI's own §6.4 protocol
M3  N,N domain awareness    parallel with M2
M4  tests                   alongside M2 and M3
M5  next-experiment         once M1–M3 hold
M6  deferred
```

Deletion of the old engine happens during M1, not before: M1c needs a sparse-MLR
route, and it is easier to carve that out of what exists than to rebuild it.

---

## 6. Open decisions

1. **Where BUNNY lives.** Partly answered: an append-only store exists —
   `descriptors.py init/add` over `featurestore.add_batch`, with per-batch
   provenance and hash verification. The libraries currently sit as three
   single-file `.xlsx` sets (~4.9 MB each). What remains is whether to migrate
   them into the store, or keep single-file sets and reserve the store for
   incoming batches.
2. **How much of the ROBERT PDF report to surface** versus rendering our own
   views over its outputs.
3. **Censored ee entries** (">99%"): exclude, substitute by a recorded
   convention, or treat properly as censored observations.

---

## 7. Resolved design questions

Settled 2026-08-26, from ROBERT's documented parameters and the BUNNY SI.

**How our splits reach ROBERT.** ROBERT's `split` options (`even`, `RND`,
`stratified`, `KN`, `extra_q1`, `extra_q5`) are all y-distribution or
descriptor-space based; none is grouped or leave-one-class-out. We do not need a
parallel pipeline: `GENERATE` accepts `test_set 0` and `PREDICT` accepts
`csv_test`, so we compute any split we like, write train and held-out CSVs, and
hand them over.

> **Known limitation.** GENERATE's internal hyperparameter CV (`kfold=5`,
> `repeat_kfolds=10`) is drawn randomly and is **not group-aware**. With several
> rows per ligand it will leak across them even when our outer split is clean.
> Mitigation: aggregate replicates before handing data to ROBERT (see below).
> Worth reporting upstream.

**Descriptor removal transparency.** CURATE applies a correlation filter
(`thres_x=0.7`), an off-by-default noise filter (`thres_y=0.001`), duplicate
removal, then RFECV with repeated k-fold, capping descriptors at n/3. From the
source: the log *does* list the descriptors **retained**, per model, and
`correlation_filter` can emit a curated CSV per model (`*_CURATE_{model}.csv`) —
so different models legitimately end up with different descriptor sets, and our
provenance must record per-model rather than one set per run. Whether the log
names what each *removed* descriptor correlated with lives in
`utils.correlation_filter`; still a first-run check (M1a). Our layer records the
input-vs-curated diff regardless.

**Feature selection.** Mutual information is not in ROBERT (RFECV + PFI only),
but is required to reproduce the CS II kernel-ridge models, which used
`SelectKBest(mutual_info_regression)`. It stays in our sparse-MLR route.

**Descriptor groups overlap.** A descriptor belongs to one group per naming axis
simultaneously, and the refinement step should consider the **union** of siblings
across all four axes. Current code assigns a single sibling list per descriptor,
so a descriptor in two groups keeps only the last — a bug, fixed in M3b.

**Descriptor names (R11).** Sanitise to reversible ASCII-safe names at
matrix-build time, before ROBERT sees the data — e.g.
`%Vbur_Ni_octant_–,+,–_min` → `pcVbur_Ni_octant_m_p_m_min` — with the map in the
manifest. Not opaque IDs: ROBERT's PDF report is a deliverable and needs readable
labels. Original names are restored for our own interface, plots and equations.

**Replicates are kept, aggregated before handoff, and σ is reported.**

Checked in `robert/curate.py`: `dup_filter` uses a bare
`DataFrame.duplicated()`, i.e. all columns including y. It removes only *fully
identical* rows, so replicates (same x, different y) survive and the
group-leakage path stays open. The filter is hygiene against a row pasted twice,
not a guard against replicates — so it is not, as we hoped, the reason ROBERT's
internal CV can get away with being group-unaware.

Consequences:
- replicates never split across train and test (R9);
- aggregate before handing data to ROBERT, keeping σ in our layer;
- **an enantiomer pair is also identical-x with different-y** — achiral scalar
  descriptors are invariant under reflection — so `duplicated()` will not catch
  it and both would enter training as contradictory points. Must be resolved
  upstream of ROBERT (fold by sign flip, or drop one). See R2.

**Reporting σ (new work item, M3f).** From replicate spread:

```
pooled   σ̄² = Σ(nᵢ − 1)·sᵢ² / Σ(nᵢ − 1)        df = Σ(nᵢ − 1)
         MAE_floor ≈ σ̄ · √(2/π)               R²_max = 1 − σ̄² / Var(y)
```

Pooled within-ligand variance, not a mean of per-ligand SDs. Replicates are
converted to ΔΔG‡ *first* and the spread taken there, since the ee → ΔΔG‡
transform is non-linear and propagating σ_ee is only a small-σ approximation.

`R²_max` is the best achievable R² on the dataset and belongs on every report: a
model at R² 0.86 against R²_max 0.90 is nearly perfect, and hunting for more
descriptors is wasted effort. Where it appears:
- parity plot: per-point error bars, plus a ±σ̄ band around the diagonal;
- residual plot: the same band, so measurement error is visually separated from
  model error;
- model cards: MAE beside MAE_floor, R² beside R²_max, and a flag when
  MAE ≤ σ̄ — *at the noise floor, further improvement is not measurable*.

> **Honesty constraint.** σ̄ estimated from a handful of replicates is itself
> very uncertain, and a precise-looking ceiling built on two numbers is worse
> than none. Report `df` alongside, give R²_max a χ²-based interval, and suppress
> the figure entirely below df = 5 — saying so, rather than showing a number
> nobody should trust.

**Error propagation into ΔΔG‡, which doubles as the ceiling warning.**

```
δ(ΔΔG‡) = RT · 2/(1 − ee²) · δee
```

At 298 K a ±1% ee uncertainty is ±0.06 kcal/mol at 90% ee but ±0.6 kcal/mol at
99% ee. Propagated error bars therefore make the singularity of M1b visible on
the plot instead of a footnote: the most selective ligands visibly carry the
least reliable ΔΔG‡. Works from a stated analytical uncertainty when there are no
replicates, and from observed σ when there are.

**Temperature.** Default 298.15 K, shown for confirmation rather than applied
silently, accepted per-dataset or as a per-row column, always recorded.

**Missing descriptors: discard by default.** Decided. A ligand lacking any
selected descriptor is dropped, not imputed, and the interface names the
casualties. Two defences at the ROBERT boundary, because `auto_fill` would
otherwise quietly fill the gaps with a KNN imputer:
1. set `auto_fill=False` explicitly;
2. **assert** the descriptor block contains zero missing values before writing
   the handoff CSV, and *refuse* rather than warn if it does not. A warning is
   the wrong severity here: past this point the gap stops being visible, and an
   imputed descriptor is indistinguishable from a measured one in every
   downstream plot and equation.

Median imputation stays available as an explicit, recorded opt-in, as now.

**Baselines run in our layer** (Morgan radius 2, ligand-class one-hot, y-mean),
through the same split and the same downstream path, so the comparison is
apples-to-apples.

**Sparse MLR reuses `SigmanGroup/python-modeling`** rather than being
reimplemented. First M1c task: check its licence and whether it is importable or
script-shaped.
