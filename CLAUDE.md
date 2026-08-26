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

Ligand column is `SMILES`, names in `id`, classes in `ligand_class`. The free
ligand uses an unweighted mean, not a Boltzmann average, so its descriptors are
**not** comparable with the complexes condensation-for-condensation. It is also
not a relaxed structure: single points on the complex geometry with the metal
deleted.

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

**A published negative control:** the Case Study II manuscript model reports
R²_test = −0.27 against validation R² = 0.80. If the verdict machinery ever
calls that a pass, the thresholds are wrong.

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

**Nothing has been run against real data yet.** Every number in the tests is
synthetic or taken from the paper's own tables.

- **`stereo.py` and `matching.py` RDKit paths have never executed.** They were
  built in an environment without RDKit and tested with injected fake functions.
  `mirror_smiles`, `FindPotentialStereo`, the biaryl SMARTS, `TautomerEnumerator`
  — all unexercised. **Most likely place to find a bug.** `examples/02_stereo_checks.py`
  is the first real test.
- **`robert_io.run()` has never invoked ROBERT.** The handoff files are tested;
  the invocation is not.
- **The old engine is unverified and slated for deletion during M1:**
  `modeling.py`, `workflows.py`, `validity.py`, `plots.py`, `main.py`,
  `pipeline.py`, `refine.py`, `runtime.py`, `store.py`. Reviewed against a
  *stubbed* scikit-learn only. `sparse_mlr.py` replaces the linear part.
- **The y-randomisation null test is not implemented** (milestone M2). Until it
  is, any "pass" verdict is provisional.
- **Baselines are not wired into the pipeline.** `baselines.py` works standalone;
  nothing calls it automatically. SI §6.4 found `type_pyox` alone reached
  Q²_test = 0.663, so this matters.
- **The gap-penalty weight of 0.5 in `sparse_mlr` is invented.** The SI describes
  the penalty but not its weight, and on synthetic data it demoted a correct
  model from rank 1 to rank 11. Each model reports `rank_without_gap_penalty` so
  the disagreement is visible. Needs calibrating against Case Study I.
- **`sparse_mlr.py` has not been diffed against
  `SigmanGroup/BNNY/modeling/linear_modeling_oos_validations_cs1.ipynb`.** It
  implements the documented protocol independently. Do not vendor their code —
  `SigmanGroup/python-modeling` carries **no licence file**.
- **BUNNY contains 4 conflicting duplicate structures** — same structure, two
  rows, different descriptor values, first row wins. Measured in degraded
  text-matching mode, so **4 is a lower bound**; re-measure with real RDKit via
  `python descriptors.py status --verify`.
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

1. `python tests/test_layer.py` — with real RDKit, several tests stop being
   no-ops for the first time.
2. `python examples/02_stereo_checks.py` — first real exercise of the mirror test
   on BiOx, PyOx and bipyridine SMILES.
3. `python descriptors.py status --verify` — the true conflicting-duplicate count
   in BUNNY, and confirmation the libraries load.
4. Then `PLAN.md` milestone M1a: split
   `data/incoming/hydride_modeling_properties_w_experimental_data.xlsx` into an
   experimental table and a descriptor database, and check coverage against the
   paper's 31-ligand screening set.
