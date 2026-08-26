# Descriptor databases

A database is a folder holding `metadata.json` plus the descriptor values. It can
sit here, or anywhere this Mac can see — including a synced group folder.

Two layouts exist. The pipeline cannot tell them apart, so pick by how the data
behaves, not by what the app needs.

## Layout 1: single file — for a dataset that is finished

```
data/features/NiH2/
    descriptors.csv      one row per ligand   (or .parquet / .tsv / .xlsx)
    metadata.json        how those numbers were computed
```

Simple and readable. Use it for a fixed published set. Do **not** use it for a
database you keep adding to: every edit changes the file, so every model ever
saved reports that its descriptors changed, and you can no longer tell ordinary
growth from a real inconsistency.

## Layout 2: append-only batches — for a database that keeps growing

```
NiH2/
    metadata.json     the protocol. One file, edited rarely.
    index.json        the ordered list of batches, with hashes and row counts
    batches/
        0001-2026-03-14-initial-import.parquet
        0002-2026-08-25-morfeus-rerun.parquet
        0003-2026-09-02-new-phosphites.parquet
```

Batches are written once and never touched again. That single rule buys a lot:

- **Adding descriptors only adds a file.** A syncing folder cannot produce a
  write conflict, and only the new few megabytes upload.
- **A version is "batches 1..n".** A model records the batch hashes it used, and
  that set stays valid forever, however many batches arrive later. Six months on,
  the app can still say *"four batches were added since; this model's own data is
  intact"* — instead of just *"the file changed"*.
- **A correction is a new batch.** The later row for a ligand wins, and the old
  value stays on disk with the date and reason it was superseded.
- **Every row knows which batch it came from** (`_batch`).

Create one, then tell the app where it is:

```bash
python descriptors.py init ~/"Library/CloudStorage/GoogleDrive-you@caltech.edu/My Drive/ligand_descriptors/NiH2" \
    --label "Ni(H)2 complex" --method DFT \
    --level "B3LYP-D3(BJ)/def2-TZVP" --software "Gaussian 16 rev C.01" \
    --by "Your Name" --on 2026-03-14

python descriptors.py connect NiH2 ~/"Library/CloudStorage/GoogleDrive-you@caltech.edu/My Drive/ligand_descriptors/NiH2"
python descriptors.py add NiH2 new_rows.csv --note "phosphites, September run"
python descriptors.py status NiH2 --verify
```

Or do all of it in the interface: **Descriptors → Connect a database stored
elsewhere**, then **Add new descriptors** on the database itself.

## Connecting a database that lives elsewhere

`connect` writes one small pointer file and copies nothing:

```
data/features/NiH2/source.json     {"path": "/Users/you/.../My Drive/.../NiH2"}
```

The app reads the shared folder in place, so when the folder syncs, the app sees
the new data. Your descriptor values never enter this project directory, and
never leave your machine — the server binds to 127.0.0.1 only.

### There is no way to paste a cloud *link*

`https://drive.google.com/drive/folders/...` will not work. The app reads a
filesystem path, so the cloud folder has to be mounted as a local folder by the
vendor's desktop client first. What to paste, per service:

| Service | Path to paste |
|---|---|
| Google Drive | `~/Library/CloudStorage/GoogleDrive-you@caltech.edu/My Drive/…` |
| Google shared drive | `~/Library/CloudStorage/GoogleDrive-you@caltech.edu/Shared drives/<drive>/…` |
| Box | `~/Library/CloudStorage/Box-Box/…` |
| OneDrive / SharePoint | `~/Library/CloudStorage/OneDrive-<Org>/…` |
| Dropbox | `~/Dropbox/…` |
| Network share | `/Volumes/<share>/…` |

Older Google Drive versions used `/Volumes/GoogleDrive/My Drive/…`; current ones
use `~/Library/CloudStorage/` because macOS 12.1+ requires cloud clients to go
through Apple's File Provider API. To get the exact path: right-click the folder
in Finder, hold **Option**, and choose *Copy … as Pathname*.

### One setting you must change

Drive, Box and OneDrive all default to **streaming**: files show up in Finder but
are online-only placeholders, downloaded on access. A descriptor store read
repeatedly needs the real bytes.

- **Google Drive:** right-click the folder → *Offline access* → *Available
  offline*. (Or set Drive for desktop to *Mirror files* instead of *Stream
  files*, which makes everything local.)
- **Box Drive:** right-click → *Make Available Offline*.
- **OneDrive:** right-click → *Always keep on this device*.

If you skip this, the app tells you rather than guessing: a batch that has not
finished downloading is caught by its recorded size and reported as
*"not finished downloading"*, and the run stops instead of quietly modelling a
truncated file.

## metadata.json

This file is what makes a model built on the database reproducible, so the
interface checks it and shows a warning for every field left empty.

```json
{
  "name": "NiH2",
  "label": "Ni(H)2-ligand complex",
  "version": "1.2",
  "description": "Descriptors of the L-Ni(H)2 complex.",
  "ligand_column": "ligand_smiles",
  "computation": {
    "method": "DFT",
    "level_of_theory": "B3LYP-D3(BJ)/def2-TZVP",
    "software": "Gaussian 16 rev C.01",
    "geometry": "optimised, frequencies verified as minima",
    "conformer_protocol": "CREST/GFN2-xTB, lowest conformer kept",
    "solvation": "gas phase",
    "descriptor_engine": "morfeus 0.7.2 plus in-house scripts",
    "input_files": "archive/NiH2_inputs.tar.gz"
  },
  "provenance": {
    "computed_by": "your name",
    "computed_on": "2026-03-14",
    "hpc": "cluster name, queue, walltime",
    "notes": "Batch dates and notes live in index.json."
  },
  "descriptor_groups": {
    "sterics": ["buried_volume_3.5", "cone_angle", "sasa"],
    "electronics": ["homo", "lumo", "nbo_charge_P", "dipole"],
    "geometry": ["ni_p_distance", "bite_angle"]
  },
  "units": { "cone_angle": "degrees", "homo": "eV" },
  "citation": "DOI or internal report reference",
  "exclude_columns": ["comment"]
}
```

**`descriptor_groups` matters twice.** It groups descriptors that measure the
same physical thing, and the pipeline uses those groups when it fine-tunes a
model by swapping a chosen descriptor for its siblings. Descriptors you do not
list still work — they land in a bucket called `ungrouped` and are never
swapped, since nothing declares them comparable.

## Adding columns later

Start computing a new descriptor and the batch that introduces it has a column
the earlier ones lack. Earlier ligands then have no value for it, which makes
them *incomplete* and gets them dropped from any run using that descriptor. The
app says so when you add the batch, and `python descriptors.py status` lists
which columns are only in some batches. Backfill by adding a batch with the old
ligands and the new column.

## When a ligand is reported as missing but isn't

Exact canonical-SMILES matching is the right way to decide identity, but a bare
"not found" is unhelpful: it says the same thing whether the ligand was never
computed or is sitting in the library written differently. Before you request
new calculations, the interface diagnoses each miss — and recomputing a ligand
you already have is the expensive mistake.

The search is cheap because it only runs on misses and because **molecular
formula does the filtering**. Formula is invariant under tautomerism and under
stereochemistry, so any near miss shares a formula with its library entry, and
the expensive normalisations only ever touch the two or three candidates a
formula lookup returns. Only the formula index is built over the whole library.

Four causes, tested most-likely-first for a chiral ligand library:

| Cause | What it means | What to do |
|---|---|---|
| `stereochemistry` | same constitution, different or absent stereocentres | Decide which configuration you actually used. Descriptors are identical for both enantiomers, and the **sign of ee** depends on the answer |
| `tautomer` | same molecule, proton and double bond moved | Descriptors belong to the library's tautomer, which may not be the relevant form |
| `protonation_or_salt` | a counterion or an extra proton; the formula differs, so this is caught on a neutralised, desalted form | Strip the counterion in your sheet |
| `same_formula_different_structure` | shares a formula, genuinely different molecule | Probably coincidence; the ligand really is absent |

Nothing is ever substituted automatically — the output is a named suggestion for
a person to accept. Tautomer comparison needs
`rdkit.Chem.MolStandardize`; without it the stereochemistry and formula checks
still work, and the interface says so.

## Missing ligands

When ligands in an uploaded table have no row in the database, the interface can
write a job specification to `data/calculation_requests/`. It restates the
protocol from this metadata so a new calculation stays comparable, and lists
exactly which ligands and which columns are needed. Feed the results back with
`descriptors.py add`.

## When there are a great many batches

Reading the store means reading every batch, then the result is cached locally
under the version hash. At a few hundred batches this is imperceptible. If you
append daily for years and it starts to drag, merge the old batches into one
sealed file and keep the originals in an `archive/` folder — but only then, and
record the merge in `provenance.notes`, because it rewrites history that saved
models point at.
