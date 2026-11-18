# Bringing in descriptors from orca_descriptors

[orca_descriptors](https://github.com/ReismanLab/orca_descriptors) turns a list
of SMILES into a per-molecule descriptor table: conformer ensembles, one ORCA
job per conformer, and descriptors computed from the output. This page covers
three ways to get its results into the workbench, for modelling **and** for the
3D views. It uses the PyOx library as the worked example.

## Quick start: from SMILES to models

The short version. Each step links to the detail.

**On the cluster** — [orca_descriptors' own README](https://github.com/ReismanLab/orca_descriptors#readme)
covers this part:

1. Write your ligands in a text file, one SMILES per line, a name after it if
   you like.
2. Copy `configs/orca_library_example.yaml` to `<LIB>.yaml` and set two lines:
   `library_dir` (where the results go on the cluster) and `smiles` (your file).
3. Submit, then check until every molecule has finished:

   ```bash
   orcadesc submit <LIB>.yaml
   orcadesc status <LIB>.yaml
   ```

**On your laptop, once** — see the [Install section of its README](https://github.com/ReismanLab/orca_descriptors#install-laptop-once):

4. Clone orca_descriptors and create its `gp_env` conda environment.
5. Add a spec for the library: copy `specs/lnih2_pyox.yaml` to
   `specs/<LIB>.yaml` and set `name` and `data.root: DATA/<LIB>`. It says which
   atoms are labelled and which descriptors to compute.

**In the workbench:**

6. Load your measurements on the **Data** step ([user guide](USER_GUIDE.md#1-load-the-table)).
7. On the **Descriptors** step, click **Get a library from the cluster** and fill
   in the orca_descriptors folder, the spec, the library config and the SSH
   host. Click **Connect** and answer what the cluster asks: your password, and
   a Duo code if it uses one.
8. Click **Check what would be copied**, then **Copy, extract and connect**.
   This copies the geometries down, computes the descriptors on your laptop and
   adds the library to the list ([detail](#1-get-a-library-from-the-cluster)).
9. Tick the new library and carry on as in the [user guide](USER_GUIDE.md#4-tick-a-descriptor-database):
   coverage, workflows, run.

**Later — molecules missing?** On the Coverage card, **Fill the gaps** lists
the SMILES still to compute. Add them to your SMILES file, run
`orcadesc submit <LIB>.yaml` again (finished molecules are skipped), and when
the jobs are done use **Sync and re-extract** ([detail](#the-fill-the-gaps-window)).

---

| you have | use | the 3D view |
|---|---|---|
| a library computed on the cluster, not yet on your laptop | [**Get a library from the cluster**](#1-get-a-library-from-the-cluster): copies the geometries, runs the extraction, connects the result | yes |
| an orca_descriptors folder on your laptop with the tables already written | [**Connect a descriptor pipeline**](#2-connect-a-descriptor-pipeline) | yes |
| just a descriptor table (a CSV), like `examples/pyox/descriptors` | [**Connect a database stored elsewhere**](#3-connect-a-table) then, optionally, [connect the geometries](#3d-views-connect-the-geometries) | once the geometries are connected |

---

## What orca_descriptors produces

The work happens in two places (from its README):

```
cluster   orcadesc submit <LIB>.yaml   SMILES -> ensembles -> ORCA job per conformer
                                       -> <library_dir>/<InChIKey>/conf_N/
                                            optimization.xyz, orca_condensed.json
laptop    python -m desc_utils.run all --spec specs/<LIB>.yaml
                                       number -> extract -> aggregate
                                       -> <date>_<LIB>_descriptors.csv
```

Two files describe a library:

| file | in | gives |
|---|---|---|
| **spec** | `specs/<LIB>.yaml` | `name` (used in the table names), `data.root` (where the conformers must be on the laptop, e.g. `DATA/LNiH2_library_002`), the labelled atoms, the descriptors, how conformers are condensed |
| **library config** | `configs/<LIB>.yaml`, the file given to `orcadesc submit` | `library_dir` (where the cluster wrote the conformers) and `smiles` (the list of molecules) |

The extraction writes three tables into the repository folder, named with the
date and the spec's `name`:

| table | one row per | the workbench uses it for |
|---|---|---|
| `<date>_<LIB>_descriptors.csv` | molecule | **the descriptors**: every descriptor as `_min`, `_max`, `_lowE` and `_boltz` |
| `<date>_<LIB>_atom_numbering_results.csv` | conformer | which atom each label (N1, C2, Ni…) is in each conformer, the energy, and where its geometry is. It lets the 3D view mark the right atom |
| `<date>_<LIB>_combined_descriptors.csv` | conformer | every descriptor before condensing. It shows **which** conformer a `_min` or `_max` came from, and gives the conformer-spread check its data |

A fourth, `<date>_<LIB>_conformers_to_check.csv`, lists conformers that could
not be numbered or whose ORCA job did not finish. The
[gaps window](#the-fill-the-gaps-window) reads it.

**PyOx:**
- spec `specs/lnih2_l2_pyox.yaml`, `name: LNiH2_library_002`;
- 49 ligands, 349 conformers, 3,298 columns;
- 14 labelled atoms: H1, Ni, H2, N1, C1, C2, N2, the pyridine C3–C6, and the
  oxazoline C4, C5 and O.

> **Check the structure column of a new table.** In the 20261111 PyOx table,
> the `smiles` and `smiles_noH` columns hold the species perceived from the Ni
> complex geometry, with the metal's valences filled by hydrogen. That is the
> dihydro form, a different compound. Its InChIKey matches the row's own
> `inchi` column for **0 of 49** rows, so nothing can be found by structure:
> coverage reports every ligand as "not in the database". The 20261021 table of
> the same library is correct (38 of 41 found). `examples/pyox` carries a
> repaired column, `smiles_ligand`; how it was made is in
> [its README](../examples/pyox/README.md). When a library comes in through
> *Connect a descriptor pipeline*, the app compares each structure column with
> the identifier column and picks one that agrees. If none agrees, the database
> card shows a red **STRUCTURE_IDENTIFIER_MISMATCH**. The fix belongs in
> orca_descriptors.

---

## 1. Get a library from the cluster

**Descriptors step → Get a library from the cluster** (both modes). This is the
laptop half of orca_descriptors, run for you: copy the geometries from the
cluster, run `desc_utils.run all`, connect the tables it writes.

![The cluster panel](images/orca/cluster_sync_panel.png)

**Once, beforehand:**
- Have an orca_descriptors clone and its `gp_env` conda environment on your
  laptop (see its README, *Install*).
- Know the host name you use with `ssh` (a name from `~/.ssh/config` is
  offered as you type). Nothing else is needed: the app signs in for you, below.

**Then fill in:**

| field | what to put | PyOx |
|---|---|---|
| orca_descriptors folder | the clone on your laptop. Folders used before are filled in | `~/Desktop/orca_descriptors` |
| Spec | pick from its `specs/` | `lnih2_l2_pyox.yaml` |
| Library config | pick from its `configs/`. Gives the cluster folder and the SMILES list | the config you submitted with |
| Cluster folder | filled from the config. Type it if the config writes it as a relative path, or if you have no config | `/groups/ReismanLab/DATA/orca/LNiH2_library_002` |
| Cluster (SSH host) | a name from your `~/.ssh/config` (offered as you type), or `user@host`. **Blank** means the cluster folder is on this computer or a mounted drive | your cluster |
| gp_env python | found automatically when conda has a `gp_env` | |
| Name it here | the database name in the workbench | defaults to the spec's `name` |
| Parallel jobs | for the extraction | 4 |

**Connect** appears as soon as a host is entered. It starts `ssh` to the
cluster and shows you, one at a time, whatever the cluster asks at login: your
password, a Duo or one-time code, or *continue connecting (yes/no)?* the first
time you reach a new host. Type the answer and press **Send**, as you would at a
terminal.

- What you type is hidden, except for a yes/no question.
- Each answer is handed straight to `ssh` on this computer. It sits in a file
  only you can read, for the moment `ssh` takes to read it, and is then
  deleted. It is **never stored, logged, or written into the job record**, and
  goes nowhere but `ssh`.
- Signing in opens one connection that stays open for 15 idle minutes. The dry
  run and the copy reuse it, so a cluster with two-factor login asks once, not
  for every command. **Disconnect** closes it.
- With an SSH key already loaded (`ssh-add`), Connect asks nothing and goes
  straight to *Signed in*.
- **Check what would be copied** stays disabled until you are signed in. If the
  connection has closed in the meantime, the check or the copy stops at once
  and says to press Connect again, rather than waiting on a question nobody
  can see.

**Check what would be copied** does a dry run: the number of files, the size,
the folder they go into, and the exact two commands that will run. Nothing has
been copied yet.

**Copy, extract and connect** then:
1. **copies** each conformer's `optimization.xyz` and `orca_condensed.json` from
   the cluster folder into the spec's `data.root`. Only those two files travel,
   about 0.5 MB a conformer; the ORCA `.gbw` and output files stay on the
   cluster. Nothing on the cluster is changed, and nothing on your laptop is
   deleted, even if the cluster no longer has it;
2. **extracts**: runs `python -m desc_utils.run all --spec <spec> --jobs N` with
   gp_env's python, in the orca_descriptors folder. This writes the
   date-stamped tables there, as running it by hand would;
3. **connects** the tables and the geometries, as *Connect a descriptor
   pipeline* does (below).

Progress, the log and the tables written are shown as it runs. Every job is
recorded in `data/cluster_sync/<job>/job.json`: the commands, host, paths, file
counts, exit codes, and the sha256 of each table produced. The settings are
remembered per library, so the next sync needs no retyping.

**Measured on the PyOx library** (from a local copy standing in for the
cluster): 698 files (175 MB) copied, the extraction wrote a fresh 49 × 3,298
table, and the library connected with its 3D view ready for all 349 conformers.
This was not run against a real cluster from here. The sign-in relay is
tested by running the actual helper `ssh` calls, answering it and checking
nothing is left behind; the failure path was exercised against a host that does
not exist; the copy commands are tested as built. A live sign-in has not been
tried.

---

## 2. Connect a descriptor pipeline

**Descriptors step → Connect a descriptor pipeline** (Expert mode). Use it when
the tables are already in your orca_descriptors folder.

![Connecting a pipeline](images/orca/connect_pipeline.png)

1. Paste the orca_descriptors folder and click **List its libraries**. Every
   spec in `specs/` is listed, showing:
   - its descriptor count;
   - whether its geometries are there;
   - **structures match**: whether the table's SMILES column agrees with its
     InChIKey column. A row whose structure does not match shows the red
     STRUCTURE_IDENTIFIER_MISMATCH;
   - its molecule count.
2. Set **name it** if you want a name other than the spec's, then click
   **Connect**.

**What it writes** (inside the workbench, never into the orca_descriptors
folder):

| file | content |
|---|---|
| `data/features/<name>/source.json` | where the table is, and which spec and library it came from |
| `data/features/<name>/metadata.json` | generated from the spec: the descriptors, the labelled atoms, the condensations, the energy column, the quadrant frame if the spec declares one |
| `data/features/<name>/sites.json` | where the geometries and the two per-conformer tables are |

The level of theory and "computed by" are **left blank** on purpose, because
the spec does not record them; the database card then flags the metadata as
incomplete. Fill them in by editing `metadata.json`. Connecting again
**replaces** a generated `metadata.json`, so keep hand edits in a copy.

---

## 3. Connect a table

**Descriptors step → Connect a database stored elsewhere** (both modes). The
most basic route: a folder holding one descriptor table, with a
`metadata.json` beside it if you have one.

With the PyOx example:
1. **Name it** `pyox_example`.
2. **File or folder path**: the full path to `examples/pyox/descriptors`.
3. **Connect**.

Only a pointer is stored, in `data/features/pyox_example/source.json`; nothing
is copied. The folder holds exactly one table, which matters: given a folder,
the app takes the first table it finds. Paste the path to the CSV itself when
a folder holds several.

The example's `metadata.json` tells the app:

| key | PyOx |
|---|---|
| `ligand_column` | `smiles_ligand`, the verified structure column |
| `exclude_columns` | bookkeeping that is not a descriptor: `n_conformers`, the DFT CPU-hour columns, the identifiers |
| `descriptor_sites.atoms` | the 14 labels |
| `descriptor_sites.atom_map` | which atom each label is ([below](#which-atom-is-which)) |
| `computation`, `provenance` | how the numbers were made |

A table with no `metadata.json` still works, but the app then offers every
numeric column as a descriptor, `n_conformers` and CPU hours included, and
flags the missing provenance.

### Which atom is which

A descriptor named `charge_NBO_C2_boltz` is measured on the atom labelled C2.
Which atom that is follows the library's own convention, and **cannot be
inferred from the structure**: BUNNY's N1/N2 rule depends on buried-volume
hemispheres in 3D. So the library has to say, as a SMARTS pattern per label,
under `descriptor_sites.atom_map` in `metadata.json` or in
`data/features/<name>/sites.json`.

PyOx's map, abbreviated:

```json
"atom_map": {
  "N1": {"smarts": "[n;$(n1ccccc1)]", "atom": 0,
         "note": "The pyridine nitrogen. PyOx exception: N1 is the aromatic nitrogen."},
  "N2": {"smarts": "[N;R;$([N]=C)]", "atom": 0, "note": "The oxazoline nitrogen."},
  "C1": {"smarts": "[c;$(c(:n)-[#6]=[#7])]", "atom": 0},
  "C2": {"smarts": "[#6;$([#6](=[#7])-c:n)]", "atom": 0}
}
```

Check a new pattern against every structure in the library before writing it:

```bash
./.venv/bin/python descriptors.py sites pyox_example --try "N1=[n;$(n1ccccc1)]"
```

A pattern that matches nowhere, or more than once, is reported, not guessed
at. The 2D structures gallery uses this map. The 3D view uses the numbering
table, which records the atom the descriptor was actually computed on.

### 3D views: connect the geometries

On the database's card (Expert mode), **Structures → connect**:
1. **Calculation folder**: the orca_descriptors folder that holds
   `DATA/LNiH2_library_002/` and the numbering and combined tables.
2. **Look for structures**. The app reads the header of every table in the
   folder and keeps those whose molecules overlap **this** database: a
   calculation folder holds tables for several libraries. Folders called
   `tests`, `reference` and the like are skipped.
3. **Check the file names** it picked. `pre_trans_backup/` is **not** skipped,
   and it holds older tables of the same library. Then click **Use these**.

What each 3D feature needs, and whether PyOx has it:

| feature | needs | PyOx |
|---|---|---|
| the conformer behind a `_lowE` value | numbering table + `optimization.xyz` | yes |
| the conformer behind a `_min` / `_max` value | + the combined (per-conformer) table | yes |
| site atoms marked in 3D | label columns in the numbering table | yes, all 14 |
| Fukui colouring | `orca_condensed.json` in each conformer folder | yes |
| Sterimol arrows | a `Sterimol_<A>_<B>_…` descriptor with both atoms labelled | yes |
| conformer spread / ICC | the combined table | yes |
| buried-volume **sectors** (quadrants, octants) | a quadrant frame in the spec (`descriptors.orca.xyz.quadrants`) | **no**: the spec has `quadrants: []`. The sphere itself is still drawn |

---

## The Fill the gaps window

When a library is missing molecules or descriptors for your table, the
Coverage card on the Descriptors step shows **Fill the gaps** next to it in
Expert mode.

![The gaps window](images/orca/gaps_window.png)

It has two parts, because there are two kinds of gap and they have different
fixes.

**Molecules not in the database.** Each is diagnosed first:
- **found under another form**: as its mirror image, a tautomer or a salt. It
  is already in the library, so it is **left off** the list. Computing it again
  would add a duplicate under a second name;
- **genuinely absent**: listed in the format of an orcadesc `smiles:` file,
  SMILES then your name for it, ready to **Download** or **Copy**.

For PyOx that is L40, L41 and L42, the three imidazolines. Then, on the
cluster:
1. Add the lines to the SMILES file your library config names.
2. Run `orcadesc submit <config>` again. Finished molecules are skipped, so
   only the new ones are computed.
3. When the jobs have finished, come back and use **Sync and re-extract**.

The app runs nothing on the cluster. **Also record a calculation request**
writes a job file under `data/calculation_requests/` that restates the
library's protocol, for a record or for someone else to fulfil.

**Descriptors blank for molecules that are there.** The window lists which
columns and which molecules, and the reason the pipeline itself recorded in
`conformers_to_check.csv` (a conformer that could not be numbered, an ORCA job
that did not finish).

Some gaps are not failures. A third lone pair on a hydride exists only in some
conformers, which is why 204 PyOx columns are blank for some ligands. For
those, dropping the descriptors is the right choice, and Default mode makes it.

**Sync and re-extract** reruns [the cluster panel](#1-get-a-library-from-the-cluster)
with the settings used last time for this library. Use it after new molecules
have finished on the cluster, or after the spec gained descriptors. It is
offered when the library came from a pipeline or a cluster sync. A library
connected as a plain table gets the list and the request button only.

---

## Naming conventions the app relies on

The app reads meaning out of descriptor names (`backend/names.py`). It uses
this to group near-duplicate readings of one property (refinement swaps among
them) and to know what to draw.

| part | values | example |
|---|---|---|
| condensation suffix | `_boltz` (Boltzmann-weighted), `_lowE` (lowest-energy conformer), `_min`, `_max`, `_avg`; BUNNY's `_Boltz`, `_low_E` | `SASA_surface_area_max` |
| site | `N1`, `N2`, `C1`, `C2`, `Ni`, `H1`, `H2`, `PyC3`–`PyC6`, `OxC4`, `OxC5`, `OxO`, as whole tokens | `charge_NBO_C2_boltz` |
| buried-volume radius | `radius_3.5`, `3.5Å` | `%Vbur_atom_N1_radius_3.5_min` |
| sector | `octant_+,+,+`, `quadrant_+,-` | `%Vbur_Ni_octant_-,+,-_lowE` |

Column names are kept exactly as written: commas, parentheses, `Å` and `²`
included.

**Units and provenance travel with a run.** The run's manifest records each
library's file hash, so a model names the exact table it was fitted on. A
table re-extracted after a spec change is, correctly, a different run.
