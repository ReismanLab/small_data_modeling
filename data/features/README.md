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

## Which atom is `N1`? — `descriptor_sites.atom_map`

A descriptor name carries a site token (`%Vbur_atom_C1_…`, `nao_C2_…`), and the
results page can draw that site on every molecule — but only if the database
says which atom it is. It cannot be inferred: BUNNY's rule is "N2 is the
sterically bulkier position by buried-volume hemispheres", a property of a 3D
structure, and the database ships descriptors rather than geometries. Guessing
would put a red dot on an atom and make it look like a fact.

So add a SMARTS per site:

```json
"descriptor_sites": {
  "atoms": ["N1", "N2", "C1", "C2", "Ni"],
  "atom_map": {
    "N1": {"smarts": "[n;$(n1ccccc1)]", "atom": 0,
           "note": "The pyridine nitrogen."},
    "Ni": {"smarts": "[Ni]", "atom": 0,
           "note": "The metal of the complex the descriptors were computed on; the
                    stored structure is the free ligand, so it has no such atom."}
  },
  "atom_map_by_ligand_class": { "pyox": { "N1": {"smarts": "...", "atom": 0} } }
}
```

`atom` is the 0-based index **within the SMARTS** whose match is the site; it
defaults to 0. `note` is shown when the SMARTS matches nothing, which is how a
metal or hydride site says why rather than looking like a failure. A SMARTS that
matches several atoms is reported as ambiguous and every match is marked —
picking the first would assert the convention the map exists to record.

Check one before you write it, against the database's own structures:

```
python descriptors.py sites NiH2_pyox --try "N1=[n;\$(n1ccccc1)]"
python descriptors.py sites NiH2_pyox
```

If the database lives in a folder this project must not write into, put the same
block in `data/features/<key>/sites.json` instead. That file wins over the
database's own `metadata.json`, and the results page names which one it used.
Without either, the structures are still drawn — just with nothing marked, and
with a line saying which database has not recorded it.

## A whole calculation pipeline at once

A library produced by the `orca_descriptors` pipeline is a table, a numbering
table, a tree of geometries and a metadata block — four things to wire up by
hand, per library. Its `specs/*.yaml` already say all of it, so on the
Descriptors step **Connect a descriptor pipeline** takes one path (the folder
holding `specs/`, `desc_utils/` and `DATA/`), lists every library in it, and
connects one complete: descriptors, provenance, site labels and structures.

Nothing is copied and nothing is written into the repository. The table is read
where it sits; the generated `metadata.json` is kept in this project's own
`data/features/<key>/`, which is read **only when the source folder has none of
its own** — if the pipeline ever writes one, it wins.

What is generated comes from the spec and nothing else:

| from the spec | |
|---|---|
| `name`, `data.root`, `geometry_file` | what it is and where the geometries are |
| `atoms` | the descriptor sites |
| `aggregate.stats`, `temperature_K`, `group_by` | the conformer condensations |
| `output` filename templates | which table is which |

**The level of theory and who ran it are left blank**, because the spec does not
record them and a guessed provenance is worse than an empty field the interface
already flags as a gap. Fill them in before the numbers go into a paper.

A table whose spec has been moved or renamed is still listed — its atoms come
from its numbering table instead — and says so, since reporting "nothing found"
about a file sitting in the folder would be wrong. Two specs declaring one
`name` are flagged rather than silently writing to one database.

## The 3D structure behind a value — `conformers`

A condensed descriptor is one number taken from a conformer ensemble, and the
results page can show the geometry it came from. Point the database at the
calculation tree; nothing is copied, so the descriptor file's own hash still
carries the provenance:

```json
"conformers": {
  "root": "/path/to/orca_descriptors_prod",
  "numbering_table": "20260923_<name>_atom_numbering_results.csv",
  "per_conformer_table": "20260923_<name>_combined_descriptors.csv",
  "key_column": "inchi", "library_key_column": "inchikey",
  "path_column": "path", "geometry_column": "xyz_name",
  "energy_column": "SCF_energy", "atom_index_base": 1
}
```

Top level of `metadata.json`, or of `data/features/<key>/sites.json` when the
database lives in a folder this project must not write into.

**You should not have to write this by hand.** On the Descriptors step, each
database card has a **Structures** section: give it the calculation folder and
it finds the tables itself, matching each candidate against *this* database —
a calculation folder usually holds tables for several libraries, and one real
tree offered a table covering 0 of 49 of them. It reports what it found before
anything is saved, and tables under `tests/`, `reference/`, `fixtures/` and the
like are skipped: a scan once chose a test fixture that happened to cover 78%
of a library, and would have decided which conformer gave a `_min` from it.

A database with no geometries is **not** a problem — most have none. The card
says so as a warning, and only the 3D view is unavailable.

**Each condensation needs a different answer and only one is a real structure.**

| suffix | shown |
|---|---|
| `_lowE` | the lowest-energy conformer — exact |
| `_min` / `_max` | the conformer with the smallest/largest value **of that column** — exact, and different columns of one molecule win on different conformers |
| `_boltz`, `_avg` | the lowest-energy conformer as a **placeholder**, labelled as one, with the weight it carries and how many conformers reach 90% — an ensemble average is carried by no single structure |

`numbering_table` alone is enough for `_lowE` and `_boltz`. `_min`/`_max` need
`per_conformer_table`, because the aggregation that wrote the `_min` column used
a plain `min()` and never recorded which conformer won; without that table the
panel refuses and says so rather than showing the lowest-energy one instead.

The numbering table also gives the site atom per conformer, so in 3D the marked
atom is the one the descriptor was computed against — not a SMARTS match.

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
