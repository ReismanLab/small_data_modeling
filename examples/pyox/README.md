# PyOx worked example

Enantioselectivity and yield for 41 pyridine-oxazoline (PyOx) ligands, and the
descriptor library computed for them on the L-Ni(H)₂ complex. This is the
example the [user guide](../../docs/USER_GUIDE.md) and the
[orca_descriptors guide](../../docs/ORCA_DESCRIPTORS.md) walk through.

```
examples/pyox/
  experiment_data_ee_v2_duplicates.xlsx      the measurements - upload this on the Data step
  descriptors/
    20261111_LNiH2_library_002_descriptors.csv   the descriptor library - connect this folder
    metadata.json                                what the library is, and which atom each site is
```

The library sits in its own folder because connecting a folder takes the
table inside it. With the spreadsheet beside it, the app would pick the wrong
one.

## The measurements

`experiment_data_ee_v2_duplicates.xlsx`, one sheet, **82 rows: 41 ligands × 2
runs**, one row per measurement.

| column | what it is |
|---|---|
| `Ligand number` | `L9` … `L49`, the lab's own label |
| `SMILES` | the ligand as it went into the flask, with its stereocentre |
| `ee` | % ee. 72 values, −18 to +69, mean 28. Positive is the enantiomer from an (R,R)-type ligand (sign convention in [CLAUDE.md](../../CLAUDE.md)) |
| `yield` | % yield. 64 values, 16 to 98 |

Ten ee and eighteen yield cells are blank: those runs were not measured. The
app averages the two runs of each ligand (replicate policy `mean`), then
converts the mean ee into ΔΔG‡ at the temperature you confirm.

## The descriptor library

`20261111_LNiH2_library_002_descriptors.csv`: **49 molecules × 3,288
descriptors**, each in four conformer condensations (`_min`, `_max`, `_lowE`,
`_boltz`).
- Computed with [orca_descriptors](../../docs/ORCA_DESCRIPTORS.md) using spec
  `specs/lnih2_l2_pyox.yaml` (library `LNiH2_library_002`).
- 349 conformers in total.
- Covers geometry, NBO and NAO charges and orbitals, redox Fukui indices,
  buried volume, Sterimol, and ring shape and HOMA.

**One column was added to this copy, and why matters.** The pipeline's own
`smiles` and `smiles_noH` columns in the 20261111 table do not describe the
ligand each row names. They hold the species perceived from the Ni complex
geometry, with the metal's valences filled by hydrogen: the dihydro form,
which is a different compound. Their InChIKeys agree with the row's own `inchi`
column for **0 of 49** rows, so no ligand would ever be found by structure.
- `smiles_ligand` is the free-ligand structure for the same InChIKey, taken from
  the 20261021 table of the same library.
- Each value was kept only after its recomputed InChIKey matched the row's
  `inchi`: **49 of 49** passed.
- `metadata.json` names `smiles_ligand` as the ligand column.
- The descriptor values are the 20261111 ones, untouched.

What you will see when you connect it:

| | |
|---|---|
| ligands found | **38 of 41**. L40, L41 and L42 are imidazolines (an N-substituted ring in place of the oxazoline O) and were never computed. The coverage check reports them as *not in the database*, and the gaps window lists them as SMILES to compute. |
| blank descriptors | 204 of 3,288 columns are blank for some ligands, almost all sparse NBO lone-pair and NHO terms that exist only in some conformers. **No ligand is complete in every column**, so dropping incomplete *ligands* would leave none. Dropping the incomplete *descriptors* keeps all 38 with 3,084. Default mode makes that choice for you and says so. |
| site map | `descriptor_sites.atom_map` marks all 14 sites (N1, N2, C1, C2, PyC3–6, OxC4, OxC5, OxO; Ni, H1 and H2 are noted as absent from the free ligand). The structures gallery works straight from this folder. |
| 3D views | **Not from this folder.** The conformer geometries stay in the calculation tree. Point the database card's *Structures* section at your orca_descriptors folder. See [ORCA_DESCRIPTORS.md](../../docs/ORCA_DESCRIPTORS.md). |
| buried-volume sectors | Not available for this library: its spec declares no quadrant frame (`quadrants: []`). |

## Checksums

```
8a5967e8bb006f121b67ab4dc37e310a6722727c89070477bde9b4fcd3c54944  experiment_data_ee_v2_duplicates.xlsx
f9d92a48ebd5a6d9e8a6563130ceb471c3f2385fcc88e3e0180b7fcb893681b2  descriptors/20261111_LNiH2_library_002_descriptors.csv
```

The descriptor table as the pipeline wrote it, before `smiles_ligand` was
added, had sha256
`ba46458c8cd195dca8e7582780a8826bf9cbdd52d8963752275192c455c777e4`.

A run records the hash of every file it reads, so a model fitted on this
example names these exact files.

These are unpublished results from the Reisman group, included with
permission for use inside this repository.
