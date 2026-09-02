# Reproduction plan

Goal: run this app on published benchmark datasets and compare, three ways —
against the **original authors' model**, against **ROBERT's model**, and against
**our own**. Two datasets first: `chemsci A` and `chemsci F`.

Everything below that is a number is verified against the deposited archive, not
against a paper's prose. Sources are `robert_runs.csv`, `robert_2024_runs.csv`,
`reported_models.csv`.

---

## 0. Blocker: the app cannot ingest these files

Established by reading the code, not assumed:

| # | check | file | what happens |
|---|---|---|---|
| 1 | `ingest.detect_columns` finds the ligand column by **RDKit-parsing cell contents** (`chem.smiles_fraction`), not by column name | `backend/ingest.py:238` | `bpy`, `Me6TREN`, `TPMANMe2` all fail; fraction 0; no ligand column; `NO_LIGAND_COLUMN` at `error`; `sessions.set_mapping` sets `can_proceed = False` and never writes `clean.csv` |
| 2 | outcome detection matches only the `ee` and `yield` name patterns | `backend/ingest.py` `PATTERNS` | `G_Exp` and `ddG` match neither |
| 3 | **X only ever comes from a feature library** | `backend/features.py:765` | `build_matrix(ligands, set_keys, …)` raises on empty `set_keys`; every column is `f"{key}::{col}"` from `data/features/<key>/`. Numeric columns of the uploaded table are recorded as `ingest.numeric_other`, which is **written once and read nowhere** |

There is no `keep_numeric`-style back door that reaches the model: a column
carried by `keep_numeric` lands in `clean.csv` and is never seen by
`build_matrix`.

### Decision: build a real in-file descriptor mode

Rejected alternative — synthesising a placeholder feature library with invented
SMILES — works with zero code changes but makes `matrix_hash`,
`diagnose_absent`, enantiomer folding and the `scaffold`/`cluster` splits all
describe a molecule that is not the ligand. For a repo whose stated priority is
*provenance over convenience*, that trade is the wrong way round. It is also not
a throwaway: **"my descriptors are already in my spreadsheet" is a real chemist
workflow**, arguably more common than owning a curated library.

Done properly the provenance is *stronger* than the library path, because the
descriptor values are hashed straight from the uploaded file rather than
resolved through a lookup.

#### Surface to change

| module | change |
|---|---|
| `ingest.py` | new mapping category `descriptor_columns`; promote `numeric_other` into it instead of dropping it; make the ligand column **optional** in `validate` when an identifier column plus ≥1 numeric descriptor column is present; carry the descriptors through `build_clean_table` |
| `sessions.py` | accept and persist `descriptor_columns` in `set_mapping`; stop discarding it in the upload whitelist and the mapping merge (the same trap that bit the `group` column — CLAUDE.md records it) |
| `pipeline.py` | branch in `_run_inner` (~line 197) building `X_raw` from `sub[descriptor_columns]`; `feat_record` carries the **file sha256** in place of library fingerprints |
| `workflows.py` | `ligand_groups` needs a key when there is no SMILES — use a synthetic `name:<identifier>` so `check_grouping` and `cv_folds` still work and still report `grouped_by_ligand` honestly |
| `main.py` | mirror the branch in `_prepare`; relax the "pick a descriptor database" guards on this path |
| guards | `scaffold` and `cluster` splits, `stereo`, `matching`, `depict`, `virtual_space`, screening projection and `store.predict` must **refuse** on a structure-less session rather than silently produce nonsense |

Non-negotiable: a structure-less session must be **visibly** structure-less in
the manifest and the interface, so no one later reads a scaffold split or an
enantiomer check that never happened. Refuse, name the cause, name the fix —
the repo's own working convention.

---

## 1. Dataset A — Cu-ATRP halogen-transfer activation (Liu)

`raw/chemsci/A/A.csv` · 18 rows · target `G_Exp`, ΔG‡ in kcal/mol, experimental
(from measured k_act) · y range 10 to 22, span 12 · descriptors `E_HOMO`,
`V_Bur`, `dist`

y distribution is uneven: Q1 2, Q2 5, Q3 4, Q4 7.

### Targets

| reported by | model | descriptors | statistics |
|---|---|---|---|
| **Fang et al., JACS 2019** | 3-parameter MLR | E_HOMO, %V_bur, ΔE_dist | **MUE 1.1 kcal/mol** over 18 ligands; 17/18 within ±2. Fitted on 9, predicted 9. No R² published |
| **ROBERT 2024** (v1.0.4) | **random forest**, 67:33 train:validation, 12:6 | 2 (V_Bur, dist); PFI keeps **dist alone** | train R² 0.85 MAE 1.5 RMSE 1.7; validation R² 0.92 MAE 0.73 RMSE 0.81. Score **8/10** both filters |
| **Chem Sci 2025** (v2.0.0) | four algorithms, 78:22, 14:4 | 3 (all) | see below |

| | RF | GB | NN | MVL |
|---|---|---|---|---|
| CV R² | 0.40 | 0.47 | 0.73 | 0.71 |
| CV scaled RMSE % | 22.50 | 21.67 | 16.67 | **15.83** |
| test R² | 0.87 | 0.84 | **0.95** | 0.88 |
| test scaled RMSE % | 12.50 | 9.17 | **6.25** | 10.00 |
| ROBERT score | 3 | 5 | 6 | **7** |

MVL sorted-CV folds: 14.67, 8.67, **26.0**, 20.75, 15.58 % — the third fold is
nearly twice the best, which is why extrapolation scores 0.

**Note the disagreement worth explaining.** ROBERT 2024 picked a random forest
and scored it 8/10; ROBERT 2025 scored RF on the same data **3/10** and put MVL
top. Same data, same software, two versions, opposite conclusions. If our app
lands on either, the interesting question is *why* — and the answer is in the
protocol change (train/validation split vs 10×5-fold CV plus a held-out test).

## 2. Dataset F — Ni/photoredox styrene oxide coupling (Doyle)

`raw/chemsci/F/F.csv` · 29 rows · target `ddG`, ΔΔG‡ in kcal/mol, from
experimental ee · y range 0.65 to 1.7, span 1.1 · descriptors `Pol`, `NBON1`,
`NBOC4`

y distribution is bad: Q1 **13**, Q2 5, Q3 **1**, Q4 10.

**This is the cleanest test in the suite**, because the three descriptors in the
file *are* the three terms of Doyle's published equation. There is no selection
step to get wrong — the app should recover that model and something close to its
adjusted R².

### Targets

| reported by | model | descriptors | statistics |
|---|---|---|---|
| **Lau et al., JACS 2021** | 3-term MVLR on the L*Ni(p-tolyl)Cl representation | NBO(N), NBO(C), polarizability | **adjusted R² 0.74** (vs 0.69 for L*NiF₂, 0.68 free ligand). Repeated stratified **nested** CV, selection inside the inner loop |
| **ROBERT 2024** | **random forest**, 69:31, 20:9 | 18 of a 23-column pool; PFI cuts to **3** | validation R² 0.99. Score 7/10 (all), **8/10** (PFI) |
| **Chem Sci 2025** | four algorithms, 79:21, 23:6 | 3 (all) | see below |

| | RF | GB | NN | MVL |
|---|---|---|---|---|
| CV R² | 0.54 | 0.54 | **0.71** | 0.60 |
| CV scaled RMSE % | 23.64 | 23.64 | **18.18** | 21.82 |
| test R² | **0.97** | **0.97** | 0.93 | 0.84 |
| test scaled RMSE % | 10.91 | 9.09 | 8.64 | 15.45 |
| ROBERT score | 5 | **6** | **6** | 5 |

MVL sorted-CV folds: 20.0, 9.09, **40.0**, 14.55, 30.0 % — a fourfold spread.

Doyle's own three-representation comparison (L*Ni(p-tolyl)Cl 0.74 / L*NiF₂ 0.69 /
free ligand 0.68) is the direct analogue of this repo's NiH₂ / NiF₂ /
free-ligand comparison. Worth reproducing as a second experiment once the first
works: the ROBERT archive's `B.csv` carries the full 23-column pool.

---

## 3. Four success tests, run and reported separately

### 3a. Same descriptors and coefficients

Run with `selection: "manual"` on the three in-file descriptors and
`preprocessing: "minimal"`. **`standard` would drop members of the published
equation** — CLAUDE.md already records that the standard recipe removes three of
the four descriptors in the published BUNNY Case Study I equation.

Compare: descriptor set, coefficient signs, relative magnitudes after
standardisation. This is the M1c-style test and the strongest evidence the
pipeline is sound. With 18 rows the descriptor cap is 6, so 3 is under the guard
and nothing gets trimmed.

### 3b. Same headline statistics

A second, protocol-matched run. To compare numbers with ROBERT you must copy
ROBERT's protocol, and the differences are real:

| | ROBERT 2.0.0 | this app's default |
|---|---|---|
| hold-out | 20%, "even" y-distribution | `y_equidistant`, `test_size` 0.2 |
| inner loop | 10× repeated 5-fold CV, **not grouped** | `choose_cv`: leave-one-molecule-out below 25 ligands, else 5-fold × 5, **grouped by ligand** |
| correlation filter | |r| > 0.7, fitted **once on all rows** | per-fold inside `Preprocessor`, recipe-dependent |
| selection | none — descriptors are given | must be forced to `manual` to match |
| reported R² | against the held-out set's own mean | `metrics.score()["r2"]`; use this one, **not** `q2_external` |

With 18 distinct ligands and no replicates, grouping is a no-op, so that
difference washes out here — but say so in the write-up rather than leaving it
implicit. The inner-loop difference does **not** wash out: leave-one-out against
10×5-fold on 14 training rows is not the same estimator, and CLAUDE.md's own
measurement puts the spread across fold assignments at ±0.17 in CV R².

Report the gap, do not tune to close it.

### 3c. Do the verdicts agree?

Map `validity.assess`'s pass / borderline / fail against ROBERT's 0–10 score and
its own prose assessment. Reference points already in hand:

- A/MVL: ROBERT score 7, assessment *"Decent model, but it has limitations"*
- A/RF: score 3, *"The model is unreliable"*
- F/MVL: score 5, *"Moderate model, with important limitations"*
- Both datasets trip ROBERT's **uneven-y** moderate warning; F badly (Q3 = 1).

The sharper test is dataset H: internal test R² 0.76 against external R² **0.38**
on the 7 prospective couplings. A verdict system that calls H a pass on the
internal numbers and does not flag the prospective collapse has the same blind
spot the paper's own framing has (it reported that comparison in raw k, where
both models look fine, rather than in ln k, the modelled quantity).

Keep the published negative control in view: the Case Study II manuscript model
reports R²_test = −0.27 against validation R² = 0.80. If the verdict machinery
ever calls that a pass, the thresholds are wrong.

### 3d. What to write down either way

A disagreement is a result, not a failure. Record for each run: the resolved
protocol (folds, hold-out, training ligands), the selected descriptors, the
coefficients, both R² and Q² side by side, the y-randomisation p-value, and the
run id. If our numbers differ from ROBERT's, the manifest should make it possible
to say **which** protocol difference accounts for it.

---

## 4. COBRA — yes, and for a better reason than another dataset list

Two separate things, both now in `sources.csv`:

**`cobra_public_cases`** — 7 bundled datasets (10–44 points each) plus the HQ and
LQ demos, with targets EE, Yield and ΔΔG‡. Modest value: they are small, real,
and in the same size regime, but their primary sources are only partly
identifiable and the paper's full 29-dataset list is locked in a supplemental
PDF. Worth having; not urgent.

**`cobra_reference_outputs`** — this is the valuable one, and it is not a
dataset. Every COBRA example ships the complete output of the battery that
`backend/cobra.py` **reimplements**: `.mlr_out` and `.mlr_r2`, `.loo_q2`,
`.boot_coef` / `.boot_r2` / `.boot_mae` / `.boot_pred`, `.yrand_dat` /
`.yrand_yr2`, `.pred_out` / `.pred_mae`, `.cycles_dat` / `.cycles_stat`, and
`.pcs` / `.radar_pcs` — the twelve radar metrics.

CLAUDE.md records `cobra.py` as *"reimplemented not vendored"* and never checked
against the original. These files make that check possible: run `cobra.py` on
`Examples/HQ-example` — which is dataset G, already on disk — and compare all
twelve metrics against the shipped reference.

**That is a stronger test than any of the modelling reproductions above**, and
cheaper. It isolates one module against a reference implementation, with no
protocol ambiguity to argue about: same data, same battery, same numbers or not.
`cobra.py` is also the module carrying the most reimplementation risk, since a
divergence there does not fail loudly — it silently characterises a different
model from the one the leaderboard scored.

Licence note: COBRA is MIT, so reading its outputs and comparing is unambiguously
fine. Do not vendor its code — and note separately that
`SigmanGroup/python-modeling`, which `sparse_mlr.py` follows, carries **no
licence file** at all.

---

## Suggested order

1. **COBRA battery check** — no code changes, no ingest problem, highest
   information per hour. Validates `cobra.py` against its reference.
2. **In-file descriptor mode** — the ingest work above, with guards and tests.
3. **Dataset F** — the cleanest reproduction: descriptors are the published
   equation, so only the fit is under test.
4. **Dataset A** — then explain the RF-versus-MVL disagreement between the two
   ROBERT versions.
5. **Dataset H** — the verdict test, including the prospective collapse.
