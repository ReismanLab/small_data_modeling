# What to download, and where to put it

Downloads go under `raw/`, which is gitignored. Create the subfolder named in
each section and unpack there.

Do these in order — the first two resolve most of the `unverified` flags in
`sources.csv` and `reported_models.csv`, and everything after that is optional.

---

## 1. `chemsci` input databases and reports — **do this first**

**Zenodo 10.5281/zenodo.14834558** — <https://zenodo.org/records/14834558>
One file, `Extra_ESI.zip`, 112.9 MB, md5 `567e2380a0b69d5f5fbf9632b4de3727`,
CC BY 4.0.

```
mkdir -p raw/chemsci && cd raw/chemsci
# download Extra_ESI.zip from the link above, then:
unzip Extra_ESI.zip
```

Expected contents: `A.csv` … `K.csv`, `H_test.csv`, and one ROBERT PDF report
per dataset per algorithm.

**Three things to read out of it, in this order:**

1. `G.csv` — its header and row count identify the unidentified dataset G. Its
   ROBERT report names the descriptors. Update the `chemsci_G_unidentified` row
   in `sources.csv`.
2. The row count and column count of `A.csv` … `H.csv` — these fill the `n` and
   `n_descriptors` fields currently marked `inferred` or `unverified`.
3. `H.csv` and `H_test.csv` — the amide-coupling set. This is the reproduction
   target flagged in the README: 44 rows, `ln(k)_rate` as the target, `Coupling`
   as the name column, and a four-term published equation to reproduce.

Commands the authors used (ESI Table S2), for reference:

```
python -m robert --csv_name A.csv --y G_Exp        --names ligand   --model [MODEL]
python -m robert --csv_name B.csv --y NddG≠        --names Label    --model [MODEL]
python -m robert --csv_name C.csv --y Nselectivity --names Label    --model [MODEL]
python -m robert --csv_name D.csv --y NddG≠        --names Label    --model [MODEL]
python -m robert --csv_name E.csv --y NddG≠        --names Label    --model [MODEL]
python -m robert --csv_name F.csv --y ddG          --names LNiArCl  --model [MODEL]
python -m robert --csv_name G.csv --y NdG          --names Label    --model [MODEL]
python -m robert --csv_name H.csv --y ln(k)_rate   --names Coupling --model [MODEL] --csv_test H_test.csv
```
with `MODEL` one of `RF`, `GB`, `NN`, `MVL`. Descriptors correlating at |r| > 0.7
were auto-excluded; exactly one descriptor was dropped, in C and D only. Test
split is 20% (minimum 4 points), "even" distribution over y.

---

## 2. `robert` raw data and Table S7 — **do this second**

**Zenodo 10.5281/zenodo.10798528** — <https://zenodo.org/records/10798528>
Two files, 619.2 MB total, CC BY 4.0, version v2:

| file | size | md5 |
|---|---|---|
| `ESI_ROBERT.pdf` | 6.1 MB | `3ede3b9861e9e149b463ea39608a8303` |
| `ROBERT_data.zip` | 613.1 MB | `602b2ed0fd4865039acbd5c32e3b7cff` |

```
mkdir -p raw/robert && cd raw/robert
```

If you only want the missing numbers, **`ESI_ROBERT.pdf` alone is enough** —
Table S7 gives the per-example algorithm, training fraction, descriptor count,
error and ROBERT score for benchmark examples A–F. That closes the entire
"ROBERT reported" column currently marked `unverified` in `reported_models.csv`.

`ROBERT_data.zip` additionally carries a per-example `ROBERT_report.pdf` and the
submitted shell scripts, plus the oxazolone–Pd discovery example — the only new
experimental dataset in the four papers.

Note the ChemRxiv preprint cites a *different* Zenodo DOI
(`10.5281/zenodo.10057934`). The published record is `10798528`.

---

## 3. `acscatal` descriptor and clustering data — optional

**Zenodo 10.5281/zenodo.17084325** — <https://zenodo.org/records/17084325>
1.6 GB, CC BY 4.0.

```
mkdir -p raw/acscatal
```

| file | size | worth taking? |
|---|---|---|
| `ArBr_Enamine_filtered.csv` | 973 kB | **yes** — the 25,048 filtered substrates |
| `filter_ArylBr.ipynb` | 5.7 kB | yes — the filtering rules, small |
| `kmeans_and_random_sampling.zip` | 348 kB | yes — the clustering scripts |
| `enamine_input.sdf` | 83.8 MB | only if you want the structures |
| `AQME_descriptor_generation.zip` | 1.5 GB | only if you want every AQME descriptor |

There are **no experimental labels** in this record. It is a chemical-space and
sampling resource: useful for testing clustering and coverage, useless for
testing a regression workflow.

---

## 4. Individual primary datasets — take what you need

These are per-dataset, so fetch only the ones you intend to model. Put each in
`raw/primary/<dataset_id>/` so the folder name matches `sources.csv`.

**Machine-readable, no scraping required:**

| dataset_id | what to get |
|---|---|
| `amide_coupling_haas` | `pnas.2118451119.sd01.xlsx` and `sd02.xlsx` from <https://pmc.ncbi.nlm.nih.gov/articles/instance/9169781/> |
| `vaskas_space_balcells` | `git clone https://github.com/pascalfriederich/vaskas-space` — 1947 complexes, xyz + barriers + CSV |
| `cn_coupling_doyle_hte` | `git clone https://github.com/doylelab/rxnpredict` |
| `ni_smc_threshold` | `git clone https://github.com/SigmanGroup/threshold`, or Zenodo 10.5281/zenodo.5227162 |
| `ullmann_cn_hte` | `git clone https://github.com/SigmanGroup/CopperMap` |
| `bisphosphine_multiobjective_dotson` | `git clone https://github.com/SigmanGroup/Multiobjective_Optimization` — includes the >550-ligand bisphosphine library |
| `ir_phosphors_kulik` | RSC ESI files `SC-014-D2SC06150C-s001`/`-s002`; trained models at 10.5281/zenodo.7090417 (350 MB, models only) |
| `esol_solubility` | ACS figshare 7944677 |
| `frontal_romp_mcfadden` | ACS figshare 25975994 |
| `nhc_benzoin_milo` | Nature SI `41557_2019_258_MOESM86_ESM.xlsx` (data) and `MOESM87_ESM.zip` (MATLAB) |
| `asym_hydrogenation_sunoj` | code at <https://github.com/Sunojlab/ML-for-Asymmetric-Catalysis>; **the CSVs are not committed** — take them from the PNAS SI Datasets |

**SI PDF only — expect to transcribe:** `cu_atrp_liu`, `ru_ethenolysis_togni`,
`rh_cp_ch_paton`, `pd_mpaa_ch_sigman`, `ni_styrene_oxide_doyle`,
`rh_nicotinate_karimov`, `ni_enol_tosylate_zell`, `cpa_transfer_hydrogenation_liles`,
`pd_enantiodivergent_biscoe`, `sulfonimidamide_carbonylation_vandijk`,
`sulfonimidamide_acylation_haas`, `thiq_amination_milo2015`,
`thiq_amination_orlandi2017`, `negishi_newhouse_nn`, `arbr_weix`.

Free full texts for several of these are on PubMed Central or NSF-PAR — the URLs
are in the `data_url` column of `sources.csv`.

Two need the **corrected** SI, not the original: `ru_ethenolysis_togni`
(Correction *JACS* 2018, 140, 18227) and `rh_cp_ch_paton` (Correction *JACS*
2020, 142, 7709).

---

## 5. Descriptor libraries — optional, for coverage tests

See `libraries.csv`. All four public ones are aggregated at
<https://descriptor-libraries.molssi.org/>. Kraken is the one that matters for
the Sigman case studies: <https://kraken.cs.toronto.edu>.

**COBRA has no public dataset repository.** Its GitHub
(<https://github.com/AOCD-lab/cobra>) ships 7 example cases, not the 29 the
paper claims, and no dataset DOI is registered anywhere. Since COBRA supplies
the descriptors for `chemsci` datasets B, C, D, E and G, the practical route to
those descriptors is the `chemsci` Zenodo archive in step 1, not COBRA itself.

---

## Licensing

The three Zenodo records are all **CC BY 4.0** — reusable with attribution.
Publisher SI files are not: check each journal's terms before redistributing
anything derived from them. `REFERENCES.md` in the repo root is where attribution
for anything used should go.
