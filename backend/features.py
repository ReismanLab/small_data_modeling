"""Feature databases: discovery, metadata contract, coverage checks.

Two layouts are supported, and the pipeline cannot tell them apart:

  single-file    one table, edited by hand. Fine for a fixed dataset.

      data/features/NiH2/
          descriptors.csv      one row per ligand
          metadata.json        how those numbers were computed

  append-only    batches that are written once and never touched, for a
                 database that keeps growing. See featurestore.py.

Either can live outside this project - on a synced group folder, say - by
placing a pointer instead of the data:

      data/features/NiH2/source.json   {"path": "/Users/.../Box/NiH2"}

No descriptor value is ever copied into the project in that case; the app
reads the shared store in place.

The metadata is not optional decoration - it is the record that makes any
model built on these descriptors reproducible. `check_metadata` reports what
is missing so a database can never quietly lose its provenance.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from . import identity, chem, featurestore, stereo
from .paths import FEATURES_DIR, REQUESTS_DIR
from .provenance import content_hash, file_hash, new_id, to_jsonable, utc_now

# Descriptors that are NOT invariant under reflection, so they cannot be carried
# across from a ligand's mirror image (see `FeatureSet.resolve`). Reflecting a
# complex permutes the octant and quadrant labels: what BUNNY records as
# `%Vbur_Ni_octant_+,+,+` for an (R,R) ligand is a *different* octant for the
# (S,S) one. Which permutation depends on BUNNY's own axis convention (SI §4.3),
# which is not derivable from a SMILES, so these are left blank rather than
# guessed. 48 of bunny_nih2's 512 descriptors: 32 octant, 16 quadrant.
HANDED_DESCRIPTOR = re.compile(r"octant|quadrant", re.IGNORECASE)

DATA_FILENAMES = ("descriptors.parquet", "descriptors.csv", "descriptors.tsv",
                  "descriptors.xlsx")

REQUIRED_METADATA = ["name", "version", "computation", "provenance"]
REQUIRED_COMPUTATION = ["method", "software", "level_of_theory"]
REQUIRED_PROVENANCE = ["computed_by", "computed_on"]

ID_COLUMNS = ("ligand_smiles", "smiles", "SMILES", "canonical_smiles")
NAME_COLUMNS = ("ligand_name", "name", "label", "id", "ligand_id")

# Second ways a SMILES-keyed library can name its molecules, tried in this order
# when the canonical SMILES misses. Both exist because of one real failure: an
# orca_descriptors table whose `smiles` held the dihydro species (the free
# ligand perceived off the complex with the metal's valences filled by H), so
# 0 of 41 pyox ligands matched while its own InChIKey column matched 38. The
# InChIKey is computed from the query's canonical SMILES and compared whole,
# stereo layer included; the `smiles_noH` cells are canonicalised exactly as the
# main column is, so no comparison here is ever on text.
INCHIKEY_COLUMNS = ("inchikey", "InChIKey", "INCHIKEY", "inchi_key", "inchi")
NOH_SMILES_COLUMNS = ("smiles_noH",)
INCHIKEY_RE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
# Numeric columns a calculation writes that are not properties of the molecule.
# Compute time (`dft_cpu_hours`, `dft_oxidation_cpu_hours`, ...) measures the
# cluster. A total SCF energy (`SCF_energy_min`, `SCF_energy_orca_boltz`, ...)
# scales with the number of electrons, so between two ligands it mostly counts
# atoms. Both are matched by name, condensation suffix included, and never
# offered for modelling; the conformer views still read SCF_energy from the
# per-conformer table, which this does not touch.
NOT_DESCRIPTOR_SUBSTRINGS = ("cpu_hours",)
NOT_DESCRIPTOR_PREFIXES = ("scf_energy",)


def is_not_a_descriptor(column: str) -> bool:
    c = str(column).strip().lower()
    return (any(s in c for s in NOT_DESCRIPTOR_SUBSTRINGS)
            or c.startswith(NOT_DESCRIPTOR_PREFIXES))


def _read(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".xlsx":
        return pd.read_excel(path)
    return pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",", encoding="utf-8")


def _norm(s: str) -> str:
    """Lowercase, alphanumerics only — so '%Vbur' matches 'pcVbur_Ni_3.5A'."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _stem_matches(stem: str, column: str) -> bool:
    """Does a metadata property family cover this column name?"""
    col = column.split("::")[-1]
    return _norm(col).startswith(_norm(stem))


def check_metadata(meta: dict) -> list[str]:
    """List the traceability fields this database is missing."""
    problems = [f"missing '{k}'" for k in REQUIRED_METADATA if not meta.get(k)]
    for parent, keys in (("computation", REQUIRED_COMPUTATION),
                         ("provenance", REQUIRED_PROVENANCE)):
        block = meta.get(parent) or {}
        problems += [f"missing '{parent}.{k}'" for k in keys if not block.get(k)]
    return problems


def check_capabilities(meta: dict) -> list[str]:
    """What this database cannot do for want of a declaration, not of provenance.

    Kept apart from `check_metadata` because the two have different consequences
    and were being reported as one. A missing `level_of_theory` means a number
    cannot be traced to the calculation that produced it - that is a
    reproducibility failure. A missing `descriptor_groups` costs nothing of the
    sort: the group map is not in the fingerprint, not in the matrix hash and not
    an input to any number, so a model fitted without it is the same model. What
    it costs is one swap source, and not the default one - `spec["swap_source"]`
    is `correlated_twins`, which reads the near-duplicates preprocessing pruned
    and needs no metadata at all. Reporting it as "will not be fully
    reproducible" overstated it on every database the app generates, none of
    which declares property families.
    """
    notes: list[str] = []
    groups = meta.get("descriptor_groups")
    if not groups or not any(
            isinstance(v, (list, tuple)) and v
            for k, v in groups.items() if not str(k).startswith("_")):
        notes.append(
            "no property families are declared ('descriptor_groups'), so every "
            "descriptor is one ungrouped pool. Refinement still runs on its "
            "default source, the near-duplicates preprocessing pruned; what is "
            "unavailable is swapping within a declared family "
            "(swap_source 'descriptor_group' or 'both')")
    return notes


class FeatureSet:
    """One feature database, loaded lazily."""

    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.key = self.dir.name
        self._df: pd.DataFrame | None = None
        self._index: dict[str, int] | None = None
        # {"inchikey": {key: row}, "smiles_noH": {canonical: row}}, see
        # `_alternate_indexes`. Empty unless the library carries such a column.
        self._alt: dict[str, dict[str, int]] = {}
        self.alternate_report: dict = {}

        # A database can live elsewhere - typically a synced folder shared with
        # the group. data/features/<key>/source.json is then just a pointer, and
        # no descriptor value is ever copied into this project.
        self.source: dict | None = None
        self.root = self.dir
        self.source_error: str | None = None
        src = self.dir / "source.json"
        if src.exists():
            try:
                self.source = json.loads(src.read_text(encoding="utf-8"))
                if not self.source.get("path"):
                    raise ValueError("it has no 'path'")
                self.root = Path(self.source["path"]).expanduser()
            except Exception as exc:
                # Never fall back to reading whatever happens to be in the
                # project folder: that would serve the wrong data silently.
                self.source = {"error": str(exc)}
                self.source_error = (f"{src} is unusable: {exc}. Reconnect the "
                                     f"database, or delete that file to use a "
                                     f"local one.")

        self.reachable = self.source_error is None and self.root.exists()
        self.layout = "append-only-batches" if (
            self.reachable and featurestore.is_store(self.root)) else "single-file"

        self.meta_path = self.root / "metadata.json"
        self.meta: dict = {}
        self.meta_error: str | None = None
        self.meta_missing = False
        self.meta_source: str | None = None
        if self.source_error:
            self.meta_error = self.source_error
        elif not self.reachable:
            self.meta_error = (
                f"{self.root} is not reachable. If it lives in Box, SharePoint or "
                f"Drive, check the sync client is running and that the folder is "
                f"downloaded rather than online-only.")
        elif self.meta_path.exists():
            try:
                self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except Exception as exc:
                self.meta_error = f"metadata.json is not valid JSON: {exc}"
        elif (self.dir != self.root and (self.dir / "metadata.json").exists()):
            # A project-side overlay. A connected database often lives in a
            # folder this project must not write into - a shared drive, or the
            # pipeline repository itself - so metadata generated here (see
            # `orca_pipeline.install`) is kept beside the pointer instead. The
            # source folder's own metadata.json is read above and always wins:
            # this branch is only reached when it has none.
            try:
                self.meta = json.loads(
                    (self.dir / "metadata.json").read_text(encoding="utf-8"))
                self.meta_source = str(self.dir / "metadata.json")
            except Exception as exc:
                self.meta_error = f"metadata.json is not valid JSON: {exc}"
        else:
            # Optional, not required: a bare table is a usable database. What is
            # lost is provenance, which `metadata_problems` reports as a warning
            # rather than refusing the file (see `_infer_meta`).
            self.meta_missing = True

        self.data_path: Path | None = None
        pinned = (self.source or {}).get("file")
        if self.reachable and self.layout == "single-file" and pinned:
            # Connected as one file: never scan its folder, which may be Downloads.
            self.data_path = self.root / pinned
            if not self.data_path.exists():
                self.data_path = None
                self.meta_error = f"{self.root / pinned} no longer exists."
        elif self.reachable and self.layout == "single-file":
            self.data_path = next(
                (self.root / n for n in DATA_FILENAMES if (self.root / n).exists()), None)
            if self.data_path is None:
                found = [p for p in self.root.glob("*")
                         if p.suffix in (".csv", ".parquet", ".tsv", ".xlsx")
                         and p.name != "metadata.json"]
                self.data_path = found[0] if found else None

        if self.meta_missing and self.data_path is not None:
            self._infer_meta()
        self.metadata_problems = check_metadata(self.meta)
        self.capability_notes = check_capabilities(self.meta)
        if self.meta_missing:
            self.metadata_problems.insert(0, "no metadata.json")
        self.load_report: dict = {}

    def _infer_meta(self) -> None:
        """Stand in for a missing metadata.json by reading the table itself.

        Identity cannot be left to the default: a name-keyed file read as SMILES
        reports every ligand unreadable. So the ligand column is the first
        recognised SMILES header, else the first text column, and the mode is
        `smiles` only if its values parse as structures. Nothing is written to
        disk - the file's own hash already carries the provenance - and the
        guess is stated in `meta["inferred"]` so it is visible, not silent.
        """
        try:
            df = _read(self.data_path)
        except Exception:
            return      # `df` will raise the real reason when it is needed
        df.columns = [str(c).strip() for c in df.columns]
        col = next((c for c in ID_COLUMNS if c in df.columns), None)
        if col is None:
            col = next((c for c in df.columns
                        if not pd.api.types.is_numeric_dtype(df[c])), None)
        if col is None:
            return
        kind = "smiles" if chem.smiles_fraction(df[col].dropna().head(50)) > 0.8 \
            else "name"
        self.meta = {"ligand_column": col, "identity_kind": kind,
                     "inferred": f"no metadata.json; ligand column '{col}' read as "
                                 f"{kind}, every other numeric column as a descriptor"}

    @property
    def usable(self) -> bool:
        """Usable means: readable, and it actually has descriptors in it."""
        if not self.reachable:
            return False
        if self.layout == "append-only-batches":
            try:
                if not featurestore.read_index(self.root)["batches"]:
                    return False
            except Exception:
                return False
        elif self.data_path is None:
            return False
        try:
            return len(self.descriptor_columns) > 0
        except Exception:
            return False

    # -- data --------------------------------------------------------------- #
    @property
    def df(self) -> pd.DataFrame:
        if self._df is None:
            if not self.reachable:
                raise FileNotFoundError(self.meta_error)
            if self.layout == "append-only-batches":
                df = featurestore.load(self.root, self.meta.get("ligand_column"))
                if self.identity_kind == "name" and "_key" in df.columns:
                    pass    # already keyed by `identity.key` inside the store
            else:
                if self.data_path is None:
                    raise FileNotFoundError(f"No descriptor table in {self.root}")
                df = _read(self.data_path)
                df.columns = [str(c).strip() for c in df.columns]
                id_col = self.meta.get("ligand_column") or next(
                    (c for c in ID_COLUMNS if c in df.columns), None)
                if id_col is None:
                    raise ValueError(
                        f"'{self.key}' has no ligand identifier column "
                        f"(expected one of {ID_COLUMNS} or metadata.ligand_column)")
                # Validate before dropping. A descriptor row whose SMILES cannot
                # be read used to vanish here, and the ligand it described was
                # then reported as absent from the library - which reads as
                # missing data rather than a broken row.
                if self.identity_kind == "smiles":
                    check = chem.validate_smiles_column(df[id_col], id_col)
                    df["_key"] = check["canonical"]
                else:
                    # The other half of the join, through the same function the
                    # experimental table used. A local strip/lower here would
                    # join to nothing and blame the library.
                    keys = [identity.key(v, self.identity_kind)
                            for v in df[id_col]]
                    blank = [str(df[id_col].iloc[i])
                             for i, k in enumerate(keys) if k is None]
                    check = {"column": id_col, "n": int(len(keys)),
                             "n_readable": int(sum(k is not None for k in keys)),
                             "n_unreadable": len(blank),
                             "unreadable": blank[:20],
                             "identity_kind": self.identity_kind}
                    df["_key"] = keys
                numeric = [c for c in df.columns
                           if c != id_col and c != "_key"
                           and pd.api.types.is_numeric_dtype(df[c])]
                self.load_report = {
                    **{k: v for k, v in check.items() if k != "canonical"},
                    **chem.duplicate_conflicts(check, df, numeric),
                }
                df = df[df["_key"].notna()].drop_duplicates("_key", keep="first")
            self._df = df.reset_index(drop=True)
            self._index = {k: i for i, k in enumerate(self._df["_key"])}
            if self.identity_kind == "smiles":
                self._alt, self.alternate_report = self._alternate_indexes(
                    self._df, self.meta.get("ligand_column"))
        return self._df

    @staticmethod
    def _alternate_indexes(df: pd.DataFrame, id_col: str | None):
        """InChIKey and `smiles_noH` indexes onto the rows of `df`.

        Built on the deduplicated frame, so a row number here is the same row
        the main index would have served. A column is used as InChIKeys only if
        most of its cells look like one - BUNNY-style tables call an InChIKey
        column `inchi`, and a real InChI string must not be read as a key.
        """
        alt: dict[str, dict[str, int]] = {}
        report: dict = {}
        for col in INCHIKEY_COLUMNS:
            if col not in df.columns or col == id_col:
                continue
            vals = df[col].astype("string").str.strip()
            ok = vals.fillna("").str.fullmatch(INCHIKEY_RE.pattern)
            if ok.mean() < 0.5:
                continue
            idx: dict[str, int] = {}
            for i, (v, good) in enumerate(zip(vals, ok)):
                if good and v not in idx:
                    idx[v] = i
            alt["inchikey"] = idx
            report["inchikey"] = {"column": col, "n": len(idx)}
            break
        for col in NOH_SMILES_COLUMNS:
            if col not in df.columns or col == id_col:
                continue
            idx = {}
            for i, v in enumerate(df[col]):
                k = chem.canonical_smiles(v) if isinstance(v, str) else None
                if k and k not in idx:
                    idx[k] = i
            alt["smiles_noH"] = idx
            report["smiles_noH"] = {"column": col, "n": len(idx)}
            break
        return alt, report

    def _find(self, canonical: str) -> tuple[int, str | None]:
        """Row for one canonical SMILES: exact, then InChIKey, then smiles_noH.

        Returns the row and how it was found (None when exact).
        """
        j = (self._index or {}).get(canonical, -1)
        if j >= 0 or not self._alt:
            return j, None
        ik = self._alt.get("inchikey")
        if ik:
            key = chem.inchikey(canonical)
            if key and key in ik:
                return ik[key], "inchikey"
        noh = self._alt.get("smiles_noH")
        if noh and canonical in noh:
            return noh[canonical], "smiles_noH"
        return -1, None

    @property
    def data_quality(self) -> dict:
        """What loading this database found wrong with it. Empty until loaded."""
        if self._df is None:
            try:
                _ = self.df
            except Exception as exc:
                return {"error": str(exc)}
        if self.layout == "append-only-batches":
            return dict(self._df.attrs.get("load_report", {}))
        return dict(getattr(self, "load_report", {}) or {})

    def quality_issues(self) -> list[dict]:
        """Data-quality problems worth putting in front of the user."""
        q = self.data_quality
        out = []
        # Recorded at connect time by `orca_pipeline.install`: the structure
        # column did not describe the molecule its own identifier names, so
        # every lookup against an experimental sheet will miss and the only
        # message would be "not in the database at all" - which points at the
        # sheet rather than at the library.
        bad = (self.meta or {}).get("structure_column_check") or {}
        if bad and bad.get("ok") is False:
            ex = (bad.get("examples") or [{}])[0]
            out.append({
                "severity": "error", "code": "STRUCTURE_IDENTIFIER_MISMATCH",
                "message": bad.get("note") or (
                    f"The structure column of '{self.key}' disagrees with its "
                    f"own identifier column."),
                "fix": (f"Regenerate this table with a pipeline version that "
                        f"writes the structures correctly, or use a database "
                        f"whose structures match. Example: the identifier says "
                        f"{ex.get('recorded')} but the structure is "
                        f"{ex.get('from_structure')}."),
                "n": (bad.get("checked") or 0) - (bad.get("agree") or 0)})
        if q.get("error"):
            return [{"severity": "error", "code": "LOAD_FAILED",
                     "message": q["error"]}]
        if q.get("n_unreadable"):
            examples = "; ".join(
                f"row {u['row']}: {u['value']!r} ({u['reason'][:50]})"
                for u in (q.get("unreadable") or [])[:3])
            out.append({
                "severity": "error", "code": "UNREADABLE_DESCRIPTOR_SMILES",
                "message": (f"{q['n_unreadable']} of {q['n_rows']} rows in "
                            f"'{self.key}' have a structure RDKit cannot read, "
                            f"so those ligands are missing from the library "
                            f"entirely and will be reported as absent."),
                "fix": f"Correct them at the source. First few - {examples}",
                "n": q["n_unreadable"]})
        if q.get("n_conflicting"):
            out.append({
                "severity": "warning", "code": "CONFLICTING_DUPLICATES",
                "message": (f"{q['n_conflicting']} structure(s) in '{self.key}' "
                            f"appear more than once with different descriptor "
                            f"values; only the first row is kept."),
                "fix": q.get("advice", ""), "n": q["n_conflicting"]})
        elif q.get("n_duplicated_keys"):
            out.append({
                "severity": "info", "code": "DUPLICATE_STRUCTURES",
                "message": (f"{q['n_duplicated_keys']} structure(s) in "
                            f"'{self.key}' are written more than one way; their "
                            f"values agree, so collapsing them loses nothing."),
                "fix": "", "n": q["n_duplicated_keys"]})
        return out

    @property
    def descriptor_columns(self) -> list[str]:
        skip = set(ID_COLUMNS) | set(NAME_COLUMNS) | {"_key", "_batch"} | \
            set(self.meta.get("exclude_columns", []))
        idc = self.meta.get("ligand_column")
        if idc:
            skip.add(idc)
        return [c for c in self.df.columns
                if c not in skip and not is_not_a_descriptor(c)
                and pd.api.types.is_numeric_dtype(self.df[c])]

    def groups(self) -> dict[str, list[str]]:
        """descriptor -> group mapping from metadata, restricted to real columns.

        Descriptors not listed in metadata land in group 'ungrouped'.
        """
        cols = set(self.descriptor_columns)
        out: dict[str, list[str]] = {}
        listed: set[str] = set()
        for gname, members in (self.meta.get("descriptor_groups") or {}).items():
            # Keys beginning with _ are documentation, not groups, and a string
            # would otherwise be iterated character by character.
            if gname.startswith("_") or not isinstance(members, (list, tuple)):
                continue
            # Match by stem, not by exact name. Metadata lists property families
            # ("HOMO", "%Vbur") while real columns carry site, radius and
            # condensation suffixes ("HOMO_Boltz", "%Vbur_Ni_3.5Å_min"), so
            # exact matching would put every descriptor in "ungrouped".
            present = [c for c in cols
                       if any(_stem_matches(m, c) for m in members)]
            if present:
                out[gname] = present
                listed.update(present)
        rest = sorted(cols - listed)
        if rest:
            out["ungrouped"] = rest
        return out

    # -- provenance --------------------------------------------------------- #
    def fingerprint(self) -> dict:
        """Exactly which data a run used, in a form that stays checkable.

        For an append-only store that is the ordered batch hashes, so growth
        later is recognisable as growth rather than as a mismatch.
        """
        base = {
            "feature_set": self.key,
            "version": self.meta.get("version"),
            "layout": self.layout,
            "metadata_sha256_16": (file_hash(self.meta_path)
                                   if self.meta_path.exists() else None),
            "n_ligands": int(len(self.df)) if self.usable else 0,
            "n_descriptors": len(self.descriptor_columns) if self.usable else 0,
        }
        if self.layout == "append-only-batches":
            base["store"] = featurestore.fingerprint(self.root)
        else:
            base["data_file"] = self.data_path.name if self.data_path else None
            base["data_file_sha256_16"] = (file_hash(self.data_path)
                                           if self.data_path else None)
        return base

    def summary(self) -> dict:
        d: dict = {
            "key": self.key,
            "label": self.meta.get("label") or self.meta.get("name") or self.key,
            "description": self.meta.get("description", ""),
            "version": self.meta.get("version"),
            "layout": self.layout,
            "external": self.source is not None,
            "location": str(self.root) if self.source else None,
            "usable": self.usable,
            "metadata_ok": self.meta_error is None and not self.metadata_problems,
            "metadata_error": self.meta_error,
            "metadata_problems": self.metadata_problems,
            "capability_notes": self.capability_notes,
            "computation": self.meta.get("computation", {}),
            "provenance": self.meta.get("provenance", {}),
            "citation": self.meta.get("citation"),
        }
        if self.layout == "append-only-batches" and self.reachable:
            try:
                d["store"] = featurestore.describe(self.root)
            except Exception as exc:
                d["usable"] = False
                d["metadata_error"] = str(exc)
        if d["usable"]:
            try:
                d["n_ligands"] = int(len(self.df))
                d["n_descriptors"] = len(self.descriptor_columns)
                d["groups"] = {g: len(m) for g, m in self.groups().items()}
                q = self.data_quality
                d["data_quality"] = {k: q.get(k) for k in
                                     ("n_rows", "n_readable", "n_unreadable",
                                      "n_unique", "n_duplicated_keys",
                                      "n_conflicting", "rdkit")}
                d["quality_issues"] = self.quality_issues()
            except Exception as exc:
                d["usable"] = False
                d["metadata_error"] = str(exc)
        else:
            d["metadata_error"] = d["metadata_error"] or "no descriptor table found"
        return d

    # -- lookup ------------------------------------------------------------- #
    def has(self, canonical: str) -> bool:
        """Present under this key, an InChIKey or `smiles_noH` - not the mirror.

        The same lookup `rows_for` serves rows with, so the refusal in
        `matrix_from_encoders` and the coverage count cannot disagree with it.
        """
        _ = self.df
        if self.identity_kind != "smiles":
            return canonical in (self._index or {})
        return self._find(canonical)[0] >= 0

    def coverage_for(self, keys: list[str]) -> dict:
        """Two different kinds of gap, which need two different remedies.

        A ligand can be *absent* - no row at all, so it needs calculating - or
        *partial*: it has a row, but a descriptor added to the database later
        than this ligand is blank for it, so only those columns need computing.
        Both make a ligand unusable, and conflating them sends you off to
        recompute work you have already done.
        """
        rows = self.rows_for(keys)
        via_mirror = rows.attrs.get("resolved_via_mirror", {})
        via_alt = rows.attrs.get("resolved_via_alternate", {})
        prefix = f"{self.key}::"
        absent, partial = [], {}
        blank_columns: dict[str, int] = {}
        # Counted by row, not by distinct ligand: the same ligand can appear
        # several times when replicates are kept separately, and the pipeline
        # will drop each of those rows.
        unusable_rows = [False] * len(keys)
        na = rows.isna().to_numpy()
        cols = [c[len(prefix):] for c in rows.columns]
        for i, lg in enumerate(keys):
            # An unreadable query (None) is not "absent from the library": it has
            # no key to look up. It is counted unusable and reported upstream as
            # unreadable; putting None in `absent` sent it on to RDKit, which
            # crashed the whole coverage report on one bad cell.
            if lg is None:
                unusable_rows[i] = True
                continue
            # `has` does not fold; a mirror-resolved ligand is not absent,
            # and saying otherwise would contradict the row `rows_for` just built.
            if not self.has(lg) and lg not in via_mirror and lg not in via_alt:
                if lg not in absent:
                    absent.append(lg)
                unusable_rows[i] = True
                continue
            gaps = [c for j, c in enumerate(cols) if na[i, j]]
            if gaps:
                unusable_rows[i] = True
                if lg not in partial:
                    partial[lg] = gaps
                    for c in gaps:
                        blank_columns[c] = blank_columns.get(c, 0) + 1
        # The percentages, from the boolean matrix itself rather than from
        # `blank_columns`. The loop above `continue`s for an absent ligand
        # *before* the gap scan, so an absent ligand contributes to no column
        # count - deriving an overall figure from those counts under-reports
        # badly. Absent and partial cells are also reported apart, because they
        # need different remedies: one needs the ligand calculating, the other
        # needs a handful of columns calculating.
        n_cells = int(na.size)
        n_missing = int(na.sum())
        absent_set = set(absent)
        absent_rows = [i for i, lg in enumerate(keys) if lg in absent_set]
        n_absent_cells = int(na[absent_rows].sum()) if absent_rows else 0
        per_ligand = [{"ligand": lg,
                       "n_missing": int(na[i].sum()),
                       "pct_missing": round(100.0 * na[i].sum() / max(1, na.shape[1]), 1),
                       "reason": "absent" if lg in absent_set else "partial"}
                      for i, lg in enumerate(keys) if na[i].any()]
        return {
            "absent": absent,
            "partial": partial,
            "unusable_rows": unusable_rows,
            "n_complete": sum(not u for u in unusable_rows),
            "n_descriptors": int(na.shape[1]),
            "n_cells": n_cells,
            "n_cells_missing": n_missing,
            "pct_cells_missing": round(100.0 * n_missing / max(1, n_cells), 2),
            "n_cells_missing_absent_ligands": n_absent_cells,
            "n_cells_missing_partial_ligands": n_missing - n_absent_cells,
            "per_ligand_missing": sorted(per_ligand,
                                         key=lambda d: -d["n_missing"])[:200],
            # Columns with a gap for at least one ligand that *has* a row - the
            # set the "drop the incomplete descriptors" option removes.
            "n_blank_columns": len(blank_columns),
            "blank_columns": dict(sorted(blank_columns.items(),
                                         key=lambda kv: -kv[1])),
            # Never silent: folding is exact for reflection-invariant descriptors
            # but it is still a substitution, and a report that hides it is worse
            # than one that loses the ligand.
            "resolved_via_mirror": via_mirror,
            "n_resolved_via_mirror": len(via_mirror),
            "handed_descriptors_blanked": (sorted(self.handed_columns())
                                           if via_mirror else []),
            # Found by InChIKey or `smiles_noH` after the canonical SMILES
            # missed - usually a structure column that is not the molecule.
            "resolved_via_alternate": via_alt,
            "n_resolved_via_alternate": len(via_alt),
        }

    def handed_columns(self) -> list[str]:
        """Descriptors whose value depends on the ligand's handedness."""
        return [c for c in self.descriptor_columns if HANDED_DESCRIPTOR.search(c)]

    @property
    def identity_kind(self) -> str:
        """How this database identifies a ligand - from its own metadata.

        Declared per database rather than sniffed from the values, so a database
        of identifiers is never read one day as structures. Defaults to
        `"smiles"`, which is what every existing database is.
        """
        return identity.clean_kind(self.meta.get("identity_kind"))

    def resolve(self, keys: Iterable[str]) -> tuple[list[int], dict[str, str]]:
        """Row index per key, plus the ligands that were found via their mirror.

        BUNNY stores one enantiomer per constitution - 436 of its 440 chiral
        entries have no mirror image in the library - because achiral scalar
        descriptors are identical for both, so storing both would be redundant.
        The experimental sheets, however, record the configuration that actually
        went in the flask. Exact matching therefore reports a ligand as *absent*
        when the library holds its mirror image, and on Case Study I that loses 4
        of 17 ligands with no symptom beyond a smaller dataset.

        So a miss falls back to the mirror image. For every descriptor that is
        invariant under reflection this is exact rather than approximate. The
        handedness-resolved ones are not, and `rows_for` blanks them.
        """
        idx, via_mirror, _ = self.resolve_recorded(keys)
        return idx, via_mirror

    def resolve_recorded(self, keys: Iterable[str], fold_enantiomers: bool = True):
        """`resolve`, plus the ligands found through a second identifier.

        A miss on the canonical SMILES tries the library's InChIKey column, then
        its `smiles_noH` column (see `INCHIKEY_COLUMNS`), and only then the
        mirror image, through the same three. The third return value maps each
        ligand found that way to `{"by": ..., "library_smiles": ...}` - never
        silent, because a match on InChIKey is looser than one on the canonical
        SMILES: standard InChI merges mobile-H tautomers.
        """
        _ = self.df
        idx, via_mirror, via_alt = [], {}, {}
        # Reflecting an identifier is meaningless, so under a name key this is
        # exact matching and the fallback is skipped rather than attempted on
        # text. `coverage` reports the mode so a miss is not mistaken for a
        # library gap.
        if self.identity_kind != "smiles":
            index = self._index or {}
            return [index.get(k, -1) for k in keys], {}, {}
        can_fold = fold_enantiomers and identity.supports(
            self.identity_kind, "fold_enantiomers")
        for k in keys:
            j, how = self._find(k) if k else (-1, None)
            if j < 0 and k and can_fold:
                mirror = stereo.mirror_smiles(k)
                if mirror and mirror != k:
                    j, how = self._find(mirror)
                    if j >= 0:
                        via_mirror[k] = mirror
            if how:
                via_alt[k] = {"by": how,
                              "library_smiles": str(self._df["_key"].iloc[j])}
            idx.append(j)
        return idx, via_mirror, via_alt

    def rows_for(self, keys: Iterable[str],
                 fold_enantiomers: bool = True) -> pd.DataFrame:
        """Descriptor rows in the given ligand order; missing ligands -> NaN row.

        `fold_enantiomers` lets a ligand be served by its mirror image, which is
        what makes the BUNNY libraries usable at all (see `resolve`). Set it False
        to see coverage under exact matching only.
        """
        keys = list(keys)
        df, cols = self.df, self.descriptor_columns
        idx, via_mirror, via_alt = self.resolve_recorded(keys, fold_enantiomers)
        out = pd.DataFrame(np.nan, index=range(len(idx)),
                           columns=[f"{self.key}::{c}" for c in cols])
        present = [(i, j) for i, j in enumerate(idx) if j >= 0]
        if present:
            src = df.loc[[j for _, j in present], cols].to_numpy(dtype=float)
            out.iloc[[i for i, _ in present], :] = src
        # A mirror-resolved row cannot carry the handed descriptors, so they go
        # back to NaN and the ordinary "missing descriptor" handling takes over -
        # dropped by default, never quietly imputed.
        handed = [f"{self.key}::{c}" for c in self.handed_columns()]
        if via_mirror and handed:
            rows = [i for i, k in enumerate(keys) if k in via_mirror]
            out.loc[rows, handed] = np.nan
        out.attrs["resolved_via_mirror"] = via_mirror
        out.attrs["resolved_via_alternate"] = via_alt
        return out


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #
def list_sets() -> list[FeatureSet]:
    return [FeatureSet(d) for d in sorted(FEATURES_DIR.iterdir())
            if d.is_dir() and not d.name.startswith(("_", "."))]


SAFE_KEY = re.compile(r"[A-Za-z0-9_.-]+")


def get_set(key: str) -> FeatureSet:
    # The key arrives from the browser and becomes a path, so it is checked
    # before it is used: only a plain folder name under data/features/.
    name = str(key)
    if not SAFE_KEY.fullmatch(name) or ".." in name or len(name) > 128 or name == ".":
        raise KeyError(f"Unknown feature database '{name[:60]}'")
    d = FEATURES_DIR / name
    if not d.is_dir():
        raise KeyError(f"Unknown feature database '{name}'")
    return FeatureSet(d)


def catalog() -> list[dict]:
    return [fs.summary() for fs in list_sets()]


# --------------------------------------------------------------------------- #
# connecting an external store
# --------------------------------------------------------------------------- #
# A ceiling on a downloaded descriptor file. `aryl_bromide` is 12,849 molecules
# and the largest MolSSI file measured is ~5 MB, so 200 MB is far above anything
# real and exists to stop a redirect to something else filling the disk.
MAX_DOWNLOAD_BYTES = 200 * 1024 * 1024


def install_from_url(key: str, url: str, *, label: str | None = None,
                     description: str = "", ligand_column: str = "Compound_Name",
                     identity_kind: str = "name", citation: str = "",
                     licence: str = "", source_name: str = "",
                     note: str = "", progress=None) -> dict:
    """Download a descriptor library and install it as a local database.

    The counterpart to `connect`, which points at a folder that already exists.
    Here the folder is created from a URL, and the file's own **sha256 is the
    provenance**: a remote library has no version we control, so re-installing
    after the publisher edits their file must produce a visibly different
    database rather than the same key with different numbers.

    `metadata.json` is generated, not copied, because the publisher does not ship
    one in this repo's shape. It is checked with `check_metadata` exactly as a
    hand-written one is, so a gap is reported rather than discovered when the set
    fails to load.

    `identity_kind` defaults to `"name"` because that is what the MolSSI files
    are: measured against this repo's own copy of the same data, their
    spreadsheet carries `Compound_Name` and no SMILES column at all. Passing
    `"smiles"` for such a file would report every ligand as unreadable.
    """
    name = str(key).strip()
    if not SAFE_KEY.fullmatch(name) or ".." in name or len(name) > 128 or name == ".":
        raise ValueError(f"'{name[:60]}' is not a usable name - letters, digits, "
                         f"dot, dash and underscore only")

    u = str(url).strip()
    # https only. Not pedantry: this writes a file into the app's own data
    # directory from a name the caller supplied, and a downgrade to http would
    # let anything on the path decide what the descriptors are.
    if not u.lower().startswith("https://"):
        raise ValueError(f"Descriptor libraries are downloaded over https only, "
                         f"and this URL is '{u[:60]}'. If the file is already on "
                         f"this machine, use Connect instead and give its folder.")

    d = FEATURES_DIR / name
    local = (d / "metadata.json").exists() or any(
        (d / n).exists() for n in DATA_FILENAMES)
    if local and not (d / "source.json").exists():
        raise ValueError(
            f"'{name}' already exists here as a local database. Pick a different "
            f"name, or move data/features/{name} aside first - otherwise the "
            f"local copy would be shadowed and easy to forget about.")

    suffix = "".join(Path(u.split("?")[0]).suffixes[-1:]) or ".xlsx"
    if suffix not in (".xlsx", ".csv", ".tsv", ".parquet"):
        raise ValueError(
            f"'{suffix}' is not a descriptor table this app can read. It reads "
            f".xlsx, .csv, .tsv and .parquet.")

    tmp = Path(tempfile.mkdtemp(prefix="descriptor-dl-")) / f"download{suffix}"
    sha = hashlib.sha256()
    total = 0
    req = urllib.request.Request(u, headers={"User-Agent": "nn-workflow/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as out:
            declared = r.headers.get("Content-Length")
            if declared and int(declared) > MAX_DOWNLOAD_BYTES:
                raise ValueError(
                    f"{u} declares {int(declared) / 1e6:.0f} MB, above the "
                    f"{MAX_DOWNLOAD_BYTES / 1e6:.0f} MB ceiling. If that is "
                    f"genuinely the library, download it yourself and use "
                    f"Connect.")
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    raise ValueError(
                        f"{u} sent more than the "
                        f"{MAX_DOWNLOAD_BYTES / 1e6:.0f} MB ceiling and was "
                        f"stopped. Download it yourself and use Connect.")
                sha.update(chunk)
                out.write(chunk)
                if progress:
                    progress(total, int(declared) if declared else None)
    except urllib.error.HTTPError as e:
        raise ValueError(
            f"{u} returned HTTP {e.code}. The publisher may have renamed or "
            f"withdrawn the file; open the library page and check.") from e
    except urllib.error.URLError as e:
        raise ValueError(f"Could not reach {u}: {e.reason}. Check the network, "
                         f"or download the file and use Connect.") from e

    if total == 0:
        raise ValueError(f"{u} returned an empty file. Nothing was installed.")

    digest = sha.hexdigest()[:16]
    # Read it before installing: a file that pandas cannot open must not become a
    # database that fails later with the cause a step away. A publisher's
    # workbook may put its values on a later sheet - see
    # `read_descriptor_workbook`.
    try:
        probe, book = read_descriptor_workbook(tmp, ligand_column)
    except Exception as e:
        raise ValueError(f"Downloaded {total / 1e6:.1f} MB from {u}, but it could "
                         f"not be read as a table ({type(e).__name__}: {e}). "
                         f"Nothing was installed.") from e

    # DETECTED, not assumed. Some of these libraries ship structures on an
    # identifier sheet and some do not, and a library with SMILES is worth much
    # more than one without - it keeps enantiomer folding, the scaffold split and
    # the structure drawings. Assuming "name" for all of them threw that away.
    smiles_col = book.get("smiles_column")
    if smiles_col and identity_kind == "name":
        ligand_column, identity_kind = smiles_col, "smiles"
        book["identity_upgraded"] = (
            f"This library ships structures on its {book['identifier_sheet']!r} "
            f"sheet, so it is keyed on SMILES rather than on the name - which "
            f"keeps enantiomer folding, the scaffold split and the structure "
            f"drawings.")

    if ligand_column not in probe.columns:
        raise ValueError(
            f"The downloaded file has no '{ligand_column}' column, so there is "
            f"nothing to identify a ligand by. Its first columns are "
            f"{', '.join(map(str, probe.columns[:6]))}. Install it with Connect "
            f"and set `ligand_column` in metadata.json by hand.")

    d.mkdir(parents=True, exist_ok=True)
    # Written as CSV rather than moved as-is when the workbook needed resolving:
    # `FeatureSet` reads one table, and re-deriving "which sheet, joined how"
    # on every load would repeat a judgement made once here. The original is
    # kept beside it so nothing is lost.
    if book.get("descriptor_sheet") and len(book.get("sheets") or []) > 1:
        dest = d / "descriptors.csv"
        probe.to_csv(dest, index=False, encoding="utf-8")
        shutil.move(str(tmp), d / f"source_workbook{suffix}")
    else:
        dest = d / f"descriptors{suffix}"
        shutil.move(str(tmp), dest)
    shutil.rmtree(tmp.parent, ignore_errors=True)

    n_desc = sum(1 for c in probe.columns
                 if c != ligand_column
                 and pd.api.types.is_numeric_dtype(probe[c]))
    meta = installed_metadata(
        name, u, digest, total, probe, ligand_column, identity_kind,
        label=label, description=description, citation=citation,
        licence=licence, source_name=source_name, note=note, workbook=book)
    (d / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    fs = FeatureSet(d)
    return {
        "key": name,
        "url": u,
        "bytes": int(total),
        "sha256_16": digest,
        "n_ligands": int(len(probe)),
        "n_descriptors": n_desc,
        "identity_kind": identity_kind,
        "ligand_column": ligand_column,
        # Named, not implied: everything a name key cannot do.
        "identity": identity.describe(identity_kind),
        "workbook": book,
        "metadata_problems": check_metadata(meta),
        "capability_notes": check_capabilities(meta),
        "summary": fs.summary(),
    }


# Sheet names a publisher uses for the block of descriptor values, and for the
# block that carries structures. Ordered by preference. Discovered by surveying
# the MolSSI workbooks: `nn-ligands-hydride` is a single unnamed `Sheet1`, while
# `sulfonimidamides` has six sheets - `Identifiers` (Compound_Name + SMILES),
# `Descriptors` (Compound_Name + 300 values), then PCA and conformer blocks.
# Reading only the first sheet gave "0 descriptors" for the second kind, which is
# how this was found.
DESCRIPTOR_SHEETS = ("Descriptors", "descriptors", "Descriptor", "Data")
IDENTIFIER_SHEETS = ("Identifiers", "identifiers", "Identifier", "Structures")

# Column names that hold a structure, surveyed across all sixteen downloadable
# libraries. Five spellings in three places, which is why this is a list and not
# an assumption: `Sheet1.smiles` (aryl_bromide, lowercase, in the descriptor
# sheet itself), `Identifiers.SMILES`, `Identifiers.Canonical_SMILES`
# (primary/secondary amines), `all_properties.SMILES` (sulfonyl fluorides),
# `DFT.SMILES` (sulfonates, quinones). Only the three BUNNY libraries have none.
SMILES_COLUMN_NAMES = ("smiles", "canonical_smiles", "smiles_canonical",
                       "structure")


def _smiles_column(frame: pd.DataFrame) -> str | None:
    """The structure column of a frame, whatever the publisher called it."""
    for c in frame.columns:
        if str(c).strip().lower() in SMILES_COLUMN_NAMES:
            return c
    return None


def _parse_sheet(book, sheet: str, report: dict) -> pd.DataFrame:
    """One sheet, with the header row found rather than assumed.

    `primary-amines` puts `Unnamed: 0, Unnamed: 1, x1, x2, ...` above its real
    names, so a plain read gave 172 columns of which **none** were numeric - the
    first data row was the header. This is the same defect
    `ingest.detect_header_row` already solves for uploaded sheets, so it is
    reused rather than re-solved: it was written against 22 real case-study
    sheets and has a test for each outcome.
    """
    from . import ingest

    probe = book.parse(sheet, header=None, nrows=ingest.HEADER_SEARCH_ROWS + 5)
    row, why = ingest.detect_header_row(probe)
    df = book.parse(sheet, header=row)
    df.columns = [str(c).strip() for c in df.columns]
    if row:
        report["header_row"] = int(row)
        report["header_row_reason"] = why
    return df


def read_descriptor_workbook(path: Path, ligand_column: str) -> tuple[pd.DataFrame, dict]:
    """The descriptor table out of a publisher's workbook, plus what was found.

    A single-sheet file is read as it stands. A multi-sheet workbook is not: its
    first sheet may be an identifier block with no descriptors at all, and the
    values sit on a later one. So the descriptor sheet is chosen by name where a
    known name is present and otherwise by *which sheet has the most numeric
    columns* - a fact about the data rather than a guess about the publisher's
    naming.

    Where a separate identifier sheet carries structures, they are joined in on
    `ligand_column`, because a library with SMILES is worth far more than one
    without: it keeps enantiomer folding, the scaffold split and the structure
    drawings that a name key gives up.

    The PCA and conformer sheets are deliberately left out. `Descriptors_PCA` and
    `PCA_Coordinates` are *derived* from the descriptor block, so including them
    would feed a model its own principal components alongside their inputs, and
    `All_Conformer_Properties` is one row per conformer rather than per molecule.
    """
    report: dict = {"sheets": [], "descriptor_sheet": None,
                    "identifier_sheet": None, "smiles_column": None,
                    "sheets_ignored": [], "why": ""}
    if path.suffix != ".xlsx":
        df = _read(path)
        df.columns = [str(c).strip() for c in df.columns]
        report["why"] = f"{path.suffix} file, read as one table"
        return df, report

    book = pd.ExcelFile(path)
    report["sheets"] = list(book.sheet_names)
    if len(book.sheet_names) == 1:
        df = _parse_sheet(book, book.sheet_names[0], report)
        report["descriptor_sheet"] = book.sheet_names[0]
        report["why"] = "one sheet, read as it stands"
        here = _smiles_column(df)
        if here:
            report["smiles_column"] = here
            report["identifier_sheet"] = book.sheet_names[0]
            report["n_with_smiles"] = int(df[here].notna().sum())
    else:
        named = [sh for sh in book.sheet_names if sh in DESCRIPTOR_SHEETS]
        if named:
            pick, why = named[0], f"the sheet named {named[0]!r}"
        else:
            counts = {}
            for sh in book.sheet_names:
                head = book.parse(sh, nrows=5)
                counts[sh] = sum(1 for c in head.columns
                                 if pd.api.types.is_numeric_dtype(head[c]))
            pick = max(counts, key=lambda k: counts[k])
            why = (f"{pick!r}, the sheet with the most numeric columns "
                   f"({counts[pick]})")
        df = _parse_sheet(book, pick, report)
        report["descriptor_sheet"] = pick
        report["why"] = f"{len(book.sheet_names)} sheets; took {why}"
        report["sheets_ignored"] = [sh for sh in book.sheet_names if sh != pick]

        # In the descriptor sheet itself first - `aryl_bromide`, `kraken` and
        # `cyanoarenes` all carry their structures there, and looking only at
        # sibling sheets missed them.
        here = _smiles_column(df)
        if here:
            report["smiles_column"] = here
            report["identifier_sheet"] = pick
            report["n_with_smiles"] = int(df[here].notna().sum())

        # Otherwise from a sibling sheet, joined on the shared key.
        for sh in ([] if here else list(IDENTIFIER_SHEETS) + list(book.sheet_names)):
            if sh == pick or sh not in book.sheet_names:
                continue
            other = _parse_sheet(book, sh, {})
            smi = _smiles_column(other)
            if smi and ligand_column in other.columns and ligand_column in df.columns:
                keep = other[[ligand_column, smi]].dropna().drop_duplicates(
                    subset=[ligand_column])
                before = len(df)
                df = df.merge(keep, on=ligand_column, how="left")
                report["identifier_sheet"] = sh
                report["smiles_column"] = smi
                report["n_with_smiles"] = int(df[smi].notna().sum())
                report["n_rows"] = before
                report["sheets_ignored"] = [x for x in report["sheets_ignored"]
                                            if x != sh]
                break
    return df, report


def installed_metadata(name: str, url: str, digest: str, n_bytes: int,
                       probe: pd.DataFrame, ligand_column: str,
                       identity_kind: str, *, label: str | None = None,
                       description: str = "", citation: str = "",
                       licence: str = "", source_name: str = "",
                       note: str = "", workbook: dict | None = None) -> dict:
    """The `metadata.json` for a downloaded library.

    Extracted from `install_from_url` so it can be tested without standing up a
    web server. It was not, at first, and a mutation removing the file hash from
    the version string survived the test that was supposed to guard it.

    Two fields are deliberately *not* invented. `computation.method` and
    `level_of_theory` say that the publisher does not state them in
    machine-readable form and point at the library page, rather than guessing
    "DFT" - a provenance chain that reads plausibly and is made up is worse than
    one with a stated gap.
    """
    return {
        "name": name,
        "label": label or name,
        "description": description,
        # The file's hash IS the version. There is nothing else to pin: the
        # publisher exposes no version number, so an edited file has to read as a
        # different database.
        "version": f"downloaded-{digest}",
        "ligand_column": ligand_column,
        "identity_kind": identity_kind,
        "exclude_columns": [],
        "computation": {
            "method": "not stated by the publisher in machine-readable form",
            "software": "not stated by the publisher in machine-readable form",
            "level_of_theory": "see the library page named in provenance.source",
        },
        "provenance": {
            "computed_by": source_name or "see provenance.source",
            "computed_on": "not stated by the publisher; downloaded "
                           + utc_now()[:10],
            "source": url,
            "source_sha256_16": digest,
            "source_bytes": int(n_bytes),
            "downloaded_utc": utc_now(),
            "notes": (note or "") + (
                " Descriptor values are read, not recomputed, by this pipeline. "
                "The computation fields above are deliberately not invented - "
                "read the library page for how these numbers were produced."),
        },
        "citation": citation,
        "licence": licence,
        # One group, for the same reason `matrix_from_table` declares one: the
        # publisher's spreadsheet does not say which property family a column
        # belongs to, and inventing families from the names would be a guess
        # presented as metadata.
        "descriptor_groups": {
            "all": [],
            "_matching": "Ungrouped on purpose. This file arrived as a flat "
                         "spreadsheet with no declared property families, so "
                         "every descriptor is offered as one group. The "
                         "axis-based swap groups (condensation, radius, site) "
                         "are still derived from the real column names by "
                         "backend/names.py.",
        },
        "delivered_file": {
            "n_ligands": int(len(probe)),
            "n_columns": int(probe.shape[1]),
            "ligand_column": ligand_column,
            # Which sheet the values came from and which were left out. A
            # workbook with six sheets is a judgement, and the judgement belongs
            # in the provenance rather than in the reader's head.
            "workbook": workbook or {},
            "checked_on": utc_now()[:10],
        },
    }


def connect(key: str, path: str, note: str = "") -> dict:
    """Point a database key at a folder elsewhere on this machine.

    Typically a synced group folder. Only the pointer is stored here.
    """
    name = str(key).strip()
    if not SAFE_KEY.fullmatch(name) or ".." in name or len(name) > 128 or name == ".":
        raise ValueError(f"'{name[:60]}' is not a usable name - letters, digits, "
                         f"dot, dash and underscore only")
    target = Path(str(path).strip()).expanduser()
    if not target.exists():
        raise ValueError(f"{target} does not exist. If it is in Box, SharePoint or "
                         f"Drive, make sure the folder is downloaded locally and "
                         f"paste the path the sync client shows in Finder.")
    pinned = None
    if not target.is_dir():
        # A single table is enough; the folder is only where it lives.
        if target.suffix not in (".csv", ".tsv", ".parquet", ".xlsx"):
            raise ValueError(f"{target} is not a descriptor table. It reads "
                             f".xlsx, .csv, .tsv and .parquet files, or a folder.")
        pinned, target = target.name, target.parent

    d = FEATURES_DIR / name
    local = (d / "metadata.json").exists() or any(
        (d / n).exists() for n in DATA_FILENAMES)
    if local and not (d / "source.json").exists():
        raise ValueError(
            f"'{name}' already exists here as a local database. Pick a different "
            f"name, or move data/features/{name} aside first - otherwise the "
            f"local copy would be shadowed and easy to forget about.")

    d.mkdir(parents=True, exist_ok=True)
    (d / "source.json").write_text(json.dumps({
        "path": str(target), "note": note, "connected_utc": utc_now(),
        **({"file": pinned} if pinned else {}),
    }, indent=2))

    fs = FeatureSet(d)
    return {"key": name, "path": str(target), "summary": fs.summary()}


def disconnect(key: str) -> dict:
    """Forget an external database. The data itself is untouched."""
    fs = get_set(key)
    src = fs.dir / "source.json"
    existed = src.exists()
    src.unlink(missing_ok=True)
    # A connected entry is only a pointer; once it is gone the folder is an
    # empty shell that would still be listed as an unusable database.
    if existed and not any(fs.dir.iterdir()):
        fs.dir.rmdir()
    return {"key": key, "removed_pointer": existed}


def remove(key: str) -> dict:
    """Take a database off the list.

    A connected one loses its pointer (the data lives elsewhere and is not
    touched). A local one is moved to data/features/_removed/, not deleted: runs
    and saved models name it, and a library that took minutes to download or
    that nobody else has should be one `mv` from coming back. The leading
    underscore is what `list_sets` already skips.
    """
    fs = get_set(key)
    if (fs.dir / "source.json").exists():
        return {**disconnect(key), "moved_to": None}
    trash = FEATURES_DIR / "_removed"
    trash.mkdir(exist_ok=True)
    dest = trash / f"{fs.dir.name}-{utc_now()[:19].replace(':', '').replace('-', '')}"
    shutil.move(str(fs.dir), str(dest))
    return {"key": key, "removed_pointer": False, "moved_to": str(dest)}


def add_descriptors(key: str, table: pd.DataFrame, note: str = "",
                    added_by: str = "", source: str = "") -> dict:
    """Append a batch of descriptor rows to an append-only database."""
    fs = get_set(key)
    if fs.layout != "append-only-batches":
        raise ValueError(
            f"'{key}' is a single-file database, so rows cannot be appended "
            f"safely. Convert it first (see data/features/README.md) or edit "
            f"{fs.data_path.name if fs.data_path else 'the table'} by hand.")
    report = featurestore.add_batch(fs.root, table, note, added_by, source,
                                    fs.meta.get("ligand_column"))
    return {"feature_set": key, **report}


# --------------------------------------------------------------------------- #
# coverage
# --------------------------------------------------------------------------- #
def as_keys(ligands: list[str]) -> tuple[list[str], list[dict]]:
    """Normalise a ligand list to identity keys, idempotently.

    Callers are supposed to pass canonical SMILES already, but canonicalising a
    canonical SMILES is a no-op while forgetting to canonicalise gives a silently
    wrong answer — so it is done defensively here. Anything unreadable is
    returned separately rather than dropped.
    """
    keys, bad = [], []
    for i, lg in enumerate(ligands):
        k = chem.canonical_smiles(lg) if isinstance(lg, str) else None
        if k is None:
            bad.append({"position": i, "value": (str(lg)[:120] if lg is not None
                                                 else None),
                        "reason": chem.why_unreadable(lg) or "unknown"})
        keys.append(k)
    return keys, bad


def diagnose_absent(ligands: list[str], set_key: str, deep: bool = True,
                    limit: int = 200) -> dict:
    """For ligands absent from one database, work out whether they really are.

    Runs only on misses, and filters candidates by molecular formula first —
    which is invariant under tautomerism and stereochemistry — so the expensive
    normalisations touch two or three candidates rather than the whole library.
    """
    from . import matching

    fs = get_set(set_key)
    keys, _ = as_keys(ligands)
    absent = [k for k in keys if k and not fs.has(k)]
    if not absent:
        return {"feature_set": set_key, "n_examined": 0,
                "advice": "Every ligand was found by exact matching."}
    return {"feature_set": set_key,
            **matching.diagnose(absent, list(fs.df["_key"]), deep)}


def coverage(ligands: list[str], set_keys: list[str],
             diagnose_misses: bool = True) -> dict:
    """Which ligands are fully usable in every chosen database.

    "Usable" means every descriptor has a value. A ligand with a row but a
    blank descriptor is just as unusable as one with no row, and is counted
    here the same way the pipeline will actually treat it - separately,
    because the fix is different.
    """
    chem.require_matching("A coverage report")
    ligands, unreadable = as_keys(ligands)
    sets = [get_set(k) for k in set_keys]
    per_set = {}
    # Unreadable rows in a descriptor file masquerade as absent ligands, so the
    # library's own problems are reported alongside the coverage numbers.
    library_issues = [{**i, "feature_set": fs.key}
                      for fs in sets for i in fs.quality_issues()]
    # per row, so this figure always equals the number of rows build_matrix keeps
    unusable_rows = [False] * len(ligands)
    absent_all: set[str] = set()          # untruncated, unlike per_set's copy
    for fs in sets:
        c = fs.coverage_for(ligands)
        absent_all |= set(c["absent"])
        missing = c["absent"] + list(c["partial"])
        unusable_rows = [a or b for a, b in zip(unusable_rows, c["unusable_rows"])]
        per_set[fs.key] = {
            "label": fs.summary()["label"],
            "layout": fs.layout,
            "n_covered": c["n_complete"],
            "n_resolved_via_mirror": c["n_resolved_via_mirror"],
            "resolved_via_mirror": c["resolved_via_mirror"],
            "n_resolved_via_alternate": c["n_resolved_via_alternate"],
            "resolved_via_alternate": c["resolved_via_alternate"],
            "n_handed_descriptors_blanked": len(c["handed_descriptors_blanked"]),
            "n_missing": len(missing),
            "n_absent": len(c["absent"]),
            "n_partial": len(c["partial"]),
            "missing_ligands": missing[:200],
            "absent_ligands": c["absent"][:200],
            "partial_ligands": dict(list(c["partial"].items())[:200]),
            "blank_columns": c["blank_columns"],
            "n_blank_columns": c["n_blank_columns"],
            "n_cells": c["n_cells"],
            "n_cells_missing": c["n_cells_missing"],
            "pct_cells_missing": c["pct_cells_missing"],
            "n_cells_missing_absent_ligands": c["n_cells_missing_absent_ligands"],
            "n_cells_missing_partial_ligands": c["n_cells_missing_partial_ligands"],
            "per_ligand_missing": c["per_ligand_missing"],
            "n_descriptors": len(fs.descriptor_columns),
            "fingerprint": fs.fingerprint(),
        }
        # Only for ligands with no row at all: a ligand that is present but
        # missing one late-added descriptor is a different problem.
        if diagnose_misses and c["absent"]:
            from . import matching
            if matching.RDKIT:
                per_set[fs.key]["near_misses"] = matching.LibraryIndex(
                    list(fs.df["_key"])).explain_misses(c["absent"])

    n_bad = sum(unusable_rows)
    # Rows and molecules, each under its own name. Every `n_*` key below is a ROW
    # count and stays one, so nothing reading this breaks; the `*_molecules` keys
    # are the countable entity - what gets split, folded and held out. A molecule
    # is complete only if every one of its rows is.
    # `as_keys` returns None for an unreadable SMILES and keeps its position, so
    # the key list can contain None. Those rows are already reported separately in
    # `unreadable_query_ligands`; excluding them here keeps the molecule counts -
    # and `sorted()` below, which used to raise on a None - well defined.
    bad_mols = {lg for lg, bad in zip(ligands, unusable_rows)
                if bad and lg is not None}
    all_mols = {lg for lg in ligands if lg is not None}
    return {
        "feature_sets": set_keys,
        "per_set": per_set,
        "n_rows": len(ligands),
        "n_molecules": len(all_mols),
        "n_complete_molecules": len(all_mols - bad_mols),
        "n_incomplete_molecules": len(bad_mols),
        "rows_exceed_molecules": len(ligands) > len(all_mols),
        "n_ligands": len(ligands),
        "n_complete": len(ligands) - n_bad,
        "n_incomplete": n_bad,
        "incomplete_ligands": sorted(bad_mols)[:200],
        "total_descriptors": sum(v["n_descriptors"] for v in per_set.values()),
        # The overall figure, over every set at once, so "how much is missing" has
        # a single answer rather than one per database. Absent and partial are
        # kept apart: one needs the ligand calculating, the other a few columns.
        "n_cells": sum(v["n_cells"] for v in per_set.values()),
        "n_cells_missing": sum(v["n_cells_missing"] for v in per_set.values()),
        "pct_cells_missing": round(
            100.0 * sum(v["n_cells_missing"] for v in per_set.values())
            / max(1, sum(v["n_cells"] for v in per_set.values())), 2),
        "n_cells_missing_absent_ligands": sum(
            v["n_cells_missing_absent_ligands"] for v in per_set.values()),
        "n_cells_missing_partial_ligands": sum(
            v["n_cells_missing_partial_ligands"] for v in per_set.values()),
        # The descriptors the "drop the incomplete descriptors" option removes,
        # prefixed as `build_matrix` names them.
        "incomplete_columns": sorted({
            f"{k}::{c}" for k, v in per_set.items() for c in v["blank_columns"]}),
        "n_incomplete_columns": len({
            f"{k}::{c}" for k, v in per_set.items() for c in v["blank_columns"]}),
        # How many rows survive under each of the three options, so the interface
        # can state the consequence rather than the setting. Counted in ROWS, like
        # `n_ligands`/`n_complete` above - mixing a distinct-ligand count with a
        # row count here gave 13 survivors on a table where every ligand was
        # absent, which is the units mistake this project keeps finding.
        "n_ligands_if_dropping_ligands": len(ligands) - n_bad,
        # `absent_ligands` in `per_set` is truncated to 200, so testing membership
        # against it over-reported survivors on a large table. Use the untruncated
        # absent set instead.
        "n_ligands_if_dropping_columns": sum(
            1 for lg in ligands if lg is not None and lg not in absent_all),
        "n_molecules_if_dropping_ligands": len(all_mols - bad_mols),
        "n_molecules_if_dropping_columns": len(all_mols - absent_all),
        "can_proceed_with_all": n_bad == 0,
        "unreadable_query_ligands": unreadable,
        "n_unreadable_query_ligands": len(unreadable),
        "library_issues": library_issues,
        "library_warning": (
            "Some ligands reported as absent may not be absent: see "
            "library_issues, where a descriptor row with an unreadable "
            "structure has been dropped from the library."
            if any(i["severity"] == "error" for i in library_issues) else None),
    }


# The prefix in-file descriptors carry, in place of a database key. Same
# `<source>::<descriptor>` shape as a library column, so `names.py`'s axis
# parsing, the swap groups, the preprocessing and the saved-model paths all treat
# them the same way and needed no special case.
IN_FILE_PREFIX = "file"


def matrix_from_table(table: pd.DataFrame, descriptor_columns: list[str],
                      drop_incomplete: bool = True,
                      drop_incomplete_columns: bool = False,
                      keep_columns: list[str] | None = None,
                      file_sha256_16: str | None = None,
                      identity_kind: str = "smiles") -> tuple[pd.DataFrame, dict]:
    """Descriptors that are already in the uploaded spreadsheet.

    `X` only ever came from a curated feature library, and the numeric columns of
    an uploaded table were recorded as `ingest.numeric_other` - written once and
    read nowhere. So a chemist whose descriptors were already in their
    spreadsheet had no way to model them, and none of the fourteen published
    benchmark datasets could be opened at all.

    The rejected alternative was to synthesise a placeholder feature library with
    invented SMILES. It needs no code changes and it makes `matrix_hash`,
    `diagnose_absent`, enantiomer folding and the scaffold split all describe a
    molecule that is not the ligand. For a repo whose stated priority is
    provenance over convenience, that trade is the wrong way round.

    Returns the same (matrix, record) contract as `build_matrix`, so everything
    downstream - the first pass, the per-fold preprocessing, refinement,
    y-randomisation, COBRA, `store.save` - is unchanged. Two fields differ in
    substance rather than in shape:

    - `feature_sets` is empty and `source_file_sha256_16` names the upload
      instead. There is no database version to fingerprint, so provenance rests
      on the file's own hash: re-upload an edited spreadsheet and the run is
      visibly a different one.
    - `descriptor_groups` is a single group. A library knows its own property
      families; a spreadsheet column called `NqC-B` does not say what it
      measures, and inventing families from the names would be a guess presented
      as metadata. One group means the swap search offers every other in-file
      descriptor, which is the honest answer.
    """
    cols = [c for c in (descriptor_columns or []) if c in table.columns]
    missing = [c for c in (descriptor_columns or []) if c not in table.columns]
    if not cols:
        raise ValueError(
            "No usable descriptor columns. You chose "
            f"{len(descriptor_columns or [])} column(s)"
            + (f" and none of them are in the table ({', '.join(missing[:5])})"
               if missing else " but the list is empty")
            + ". Pick the numeric columns that hold your descriptors on the "
              "Data step, or choose a descriptor database instead.")

    X = pd.DataFrame(index=pd.RangeIndex(len(table)))
    X["ligand_smiles"] = table["ligand_smiles"].to_numpy()
    for c in cols:
        X[f"{IN_FILE_PREFIX}::{c}"] = pd.to_numeric(
            table[c], errors="coerce").to_numpy(float)

    # Exactly the three-way gap policy of `build_matrix`, in the same order:
    # columns first, so the ligands that step rescues are then complete and kept.
    desc = [c for c in X.columns if c != "ligand_smiles"]
    dropped_columns: list[str] = []
    absent_ligands: list[str] = []
    if keep_columns is not None:
        want = [c for c in keep_columns if c in desc]
        dropped_columns = [c for c in desc if c not in set(want)]
        X = X[["ligand_smiles"] + want]
        desc = want
    elif drop_incomplete_columns:
        # One source, so "absent" is a row blank in every chosen column.
        X, absent_ligands, dropped_columns = _drop_absent_then_gappy_columns(
            X, [desc])
        desc = [c for c in X.columns if c != "ligand_smiles"]

    incomplete = (X[desc].isna().any(axis=1) if desc
                  else pd.Series(False, index=X.index))
    record = {
        "source": "uploaded_table",
        "feature_sets": [],
        # No database to fingerprint, so the file's own hash carries the
        # provenance. An edited spreadsheet is visibly a different run.
        "source_file_sha256_16": file_sha256_16,
        "descriptor_columns_requested": list(descriptor_columns or []),
        "descriptor_columns_absent": missing,
        "chem": chem.fingerprint(),
        "identity_kind": identity_kind,
        "unreadable_query_ligands": [],
        "library_issues": [],
        "descriptor_groups": {f"{IN_FILE_PREFIX}::all": list(desc)},
        "descriptor_groups_note": (
            "One group. A descriptor database declares its own property "
            "families; a spreadsheet column does not say what it measures, and "
            "inventing families from the names would be a guess presented as "
            "metadata. So the swap search offers every other in-file descriptor."),
        # Nothing here is structure-derived, so these are constants rather than
        # measurements - stated so nobody reads a folding that never happened.
        "resolved_via_mirror": {},
        "n_resolved_via_mirror": 0,
        "handed_descriptors_blanked": [],
        "n_ligands_in": int(len(table)),
        "n_incomplete": int(incomplete.sum()),
        "dropped_ligands": (X.loc[incomplete, "ligand_smiles"].tolist()
                            if drop_incomplete else []),
        "drop_incomplete": drop_incomplete,
        "drop_incomplete_columns": bool(drop_incomplete_columns),
        # Molecules with no row in a database, set aside before the gappy
        # columns were chosen: the list to request calculations for.
        "absent_ligands": absent_ligands,
        "n_absent_ligands": len(absent_ligands),
        "dropped_columns": dropped_columns,
        "n_dropped_columns": len(dropped_columns),
        "columns_pinned_to_saved_model": keep_columns is not None,
        "gap_policy": ("the columns the saved model was fitted on"
                       if keep_columns is not None else
                       "molecules absent from the database were dropped, then "
                       "the descriptors with a gap among the rest"
                       if drop_incomplete_columns else
                       "ligands with a gap were dropped" if drop_incomplete else
                       "everything kept; gaps filled per fold with the training "
                       "median"),
        "built_utc": utc_now(),
    }
    if drop_incomplete and incomplete.any():
        X = X[~incomplete]
    record["kept_rows"] = X.index.tolist()
    record["n_ligands_out"] = int(len(X))
    record["descriptor_columns"] = [c for c in X.columns if c != "ligand_smiles"]
    record["matrix_hash"] = content_hash({
        "cols": record["descriptor_columns"],
        "ligands": X["ligand_smiles"].tolist(),
        # the file, in place of the database fingerprints
        "source_file": file_sha256_16,
    })
    return X, record


def matrix_from_encoders(table: pd.DataFrame, plan: dict,
                         drop_incomplete: bool = True,
                         drop_incomplete_columns: bool = False,
                         keep_columns: list[str] | None = None,
                         file_sha256_16: str | None = None,
                         identity_kind: str = "smiles",
                         pinned: dict | None = None,
                         structure_columns: set | None = None
                         ) -> tuple[pd.DataFrame, dict]:
    """A descriptor matrix from a per-column encoder plan.

    `structure_columns` says which columns hold molecules, so a whole-reaction
    fingerprint may share the matrix with a temperature (not inside the reaction
    SMILES) but not with a descriptor on the ligand (inside it). An argument,
    not read off the session here - the `identity_kind` precedent.

    The third matrix builder, beside `build_matrix` (a curated library keyed by
    ligand identity) and `matrix_from_table` (numeric columns read off the row).
    It returns the same `(matrix, record)` contract as both, so the first pass,
    the per-fold preprocessing, refinement, y-randomisation, COBRA and
    `store.save` need no changes.

    **Why here and not in `build_clean_table`.** Encoding in ingest would bake
    one choice into `clean.csv`, so comparing one-hot against a library lookup
    would mean re-uploading; `matrix_hash` could not cover the choice, so the
    cache could serve the wrong matrix; and `clean.csv` would lose the raw
    `solvent` column that leave-one-group-out needs. Here the plan is an
    argument, so the hash covers it and a saved model pins it through `pinned`.

    Column names carry the source column as well as the source, because two
    columns may join the same database: `ligand.bunny_nih2::HOMO_Boltz`,
    `onehot.solvent::toluene`, `file::temperature_c`.
    """
    from . import encoders as enc

    plan = enc.clean_plan(plan, list(table.columns))
    clash = enc.exclusive_conflict(plan, structure_columns)
    if clash:
        raise ValueError(clash)
    live = enc.active(plan)
    if not live:
        raise ValueError(
            "Every column is set to *Leave this column out*, so there are no "
            "descriptors. Assign an encoder to at least one column on the Data "
            "step, or tick a descriptor database instead.")

    idx = pd.RangeIndex(len(table))
    # Blocks, concatenated once at the end. Assigning 307 columns one at a time
    # re-fragments the frame on every insert - pandas warns about it, and on a
    # 12,849-row library it is slow enough to notice.
    blocks: list[pd.DataFrame] = []
    groups: dict[str, list[str]] = {}
    swappable: dict[str, bool] = {}
    per_column: dict[str, dict] = {}
    state_out: dict[str, dict] = {}
    library_fingerprints: list[dict] = []
    pinned = pinned or {}

    for col, spec in live.items():
        kind, params = spec["encoder"], spec["params"]
        values = table[col]

        if kind == "numeric":
            prefix = IN_FILE_PREFIX
            name = f"{prefix}::{col}"
            num = pd.to_numeric(values, errors="coerce")
            bad = int(num.isna().sum() - values.isna().sum())
            if bad > 0 and bad >= 0.5 * len(values):
                examples = [str(v) for v in values[num.isna() & values.notna()]
                            .head(3)]
                raise ValueError(
                    f"Column '{col}' is set to *Numeric*, but {bad} of "
                    f"{len(values)} values are not numbers (first: "
                    f"{', '.join(repr(e) for e in examples)}). Choose *One-hot* "
                    f"for it if it is a category, or correct those cells. "
                    f"Coercing them would give a descriptor that is blank for "
                    f"most rows and then drop every one of them.")
            blocks.append(pd.DataFrame({name: num.to_numpy(float)}, index=idx))
            # One group, as `matrix_from_table` declares: a spreadsheet column
            # does not say which property family it belongs to.
            groups.setdefault(f"{prefix}::all", []).append(name)
            swappable[f"{prefix}::all"] = enc.ENCODERS[kind]["swappable"]
            per_column[col] = {"encoder": kind, "n_columns": 1,
                               "columns": [name], "n_not_a_number": bad}

        elif kind == "one_hot":
            prefix = f"onehot.{col}"
            state = pinned.get(col) or enc.fit_one_hot(values, params)
            frame, rec = enc.apply_one_hot(values, state, prefix)
            if frame.shape[1] == 0:
                raise ValueError(
                    f"One-hot on '{col}' produces no columns: it has one "
                    f"distinct value, which every preprocessing recipe drops as "
                    f"constant. Leave the column out instead.")
            if state["n_levels"] >= len(table):
                raise ValueError(
                    f"One-hot on '{col}' would make one column per row: "
                    f"{state['n_levels']} levels over {len(table)} rows. That is "
                    f"an identity matrix - it fits any outcome exactly and "
                    f"predicts nothing. Pick a column whose values repeat, or "
                    f"look this one up in a descriptor database.")
            if state["n_levels"] > enc.MAX_LEVELS:
                raise ValueError(
                    f"One-hot on '{col}' has {state['n_levels']} levels, above "
                    f"the {enc.MAX_LEVELS} this app allows. Raise "
                    f"`min_level_count` to pool the rare ones, or use a "
                    f"descriptor database for this column.")
            blocks.append(frame.astype(float).set_axis(idx))
            # NOT swappable: the levels are mutually exclusive, not
            # interchangeable readings of one property.
            groups[f"{prefix}::levels"] = list(frame.columns)
            swappable[f"{prefix}::levels"] = enc.ENCODERS[kind]["swappable"]
            state_out[col] = state
            per_column[col] = {"encoder": kind, "columns": list(frame.columns),
                               **rec}

        elif kind == "ordinal":
            prefix = f"ordinal.{col}"
            state = pinned.get(col) or enc.fit_ordinal(values, params, col)
            frame, rec = enc.apply_ordinal(values, state, prefix)
            blocks.append(frame.astype(float).set_axis(idx))
            groups[f"{prefix}::rank"] = list(frame.columns)
            swappable[f"{prefix}::rank"] = enc.ENCODERS[kind]["swappable"]
            state_out[col] = state
            per_column[col] = {"encoder": kind, "columns": list(frame.columns),
                               **rec}

        elif kind == "library":
            set_key = params.get("feature_set")
            if not set_key:
                raise ValueError(
                    f"Column '{col}' is set to *look it up in a descriptor "
                    f"database* but no database is chosen for it. Pick one, or "
                    f"choose a different encoder.")
            fs = get_set(set_key)
            keys = [identity.key(v, fs.identity_kind) for v in values]
            n_ok = sum(1 for k in keys if k and fs.has(k))
            if n_ok == 0 or n_ok < 0.2 * len(keys):
                shown = [str(v) for v in values.dropna().head(3)]
                raise ValueError(
                    f"Looking '{col}' up in {set_key} joins by ligand identity, "
                    f"and only {n_ok} of {len(keys)} values resolve (first few: "
                    f"{', '.join(repr(x) for x in shown)}). That database "
                    f"identifies ligands by "
                    f"{identity.KINDS[fs.identity_kind]['label'].lower()} while "
                    f"this column is keyed by "
                    f"{identity.KINDS[identity.clean_kind(params.get('identity') or identity_kind)]['label'].lower()}. "
                    f"Use a database that carries these ligands, correct the "
                    f"column, or model it as a category with One-hot.")
            rows = fs.rows_for(keys, fold_enantiomers=bool(
                params.get("fold_enantiomers", True)))
            prefix = f"{col}.{set_key}"
            # `rows_for` already names its columns `{set_key}::{descriptor}`.
            # Prefixing on top of that gave `ligand.bunny_nih2::bunny_nih2::HOMO`
            # while the group lookup below built `ligand.bunny_nih2::HOMO` from
            # the library's bare descriptor names - so no library column was
            # ever in a group and refinement could never swap one. Strip the
            # set key first; the docstring's `ligand.bunny_nih2::HOMO_Boltz` is
            # now what the column is called.
            block = rows.rename(columns={
                c: f"{prefix}::{c.removeprefix(set_key + '::')}"
                for c in rows.columns})
            blocks.append(block.set_axis(idx))
            here = set(block.columns)
            # The library's OWN groups, so swapping %Vbur at 3.5 A for 4.0 A on
            # this column stays a real physical substitution.
            for g, members in fs.groups().items():
                names = [f"{prefix}::{m}" for m in members
                         if f"{prefix}::{m}" in here]
                if names:
                    groups[f"{prefix}::{g}"] = names
                    swappable[f"{prefix}::{g}"] = (
                        enc.ENCODERS[kind]["swappable"] and g != "ungrouped")
            library_fingerprints.append({"column": col, **fs.fingerprint()})
            per_column[col] = {
                "encoder": kind, "feature_set": set_key,
                "n_columns": int(rows.shape[1]),
                "n_resolved": int(n_ok), "n_rows": int(len(keys)),
                "n_unresolved": int(len(keys) - n_ok),
                "identity_kind": fs.identity_kind,
                "n_resolved_via_mirror": len(
                    rows.attrs.get("resolved_via_mirror", {})),
                "resolved_via_alternate": rows.attrs.get(
                    "resolved_via_alternate", {}),
            }
        elif kind == "reaction_fingerprint":
            from . import rxn_fingerprints as rf

            backend = rf.clean_backend(params.get("backend"))
            reactants = list(params.get("reactant_columns") or [])
            # Either the assigned column already holds reaction SMILES, or the
            # reactant columns say how to build them. ORD gives one column per
            # role and no reaction SMILES at all, so both routes are needed.
            looks_like_rxn = (values.dropna().astype(str)
                              .str.contains(">>", regex=False).mean() > 0.8
                              if values.notna().any() else False)
            if looks_like_rxn and not reactants:
                smiles = values.astype("object").tolist()
                built = {"from": "the column itself"}
            elif reactants:
                smiles = rf.build_reaction_smiles(
                    table, reactants, params.get("product_column")).tolist()
                built = {"from": reactants,
                         "product_column": params.get("product_column")}
            else:
                raise ValueError(
                    f"Column '{col}' is set to *Whole-reaction fingerprint*, but "
                    f"it does not hold reaction SMILES (no '>>' in its values) "
                    f"and no reactant columns were given to build them from. "
                    f"Either point it at a reaction-SMILES column, or list the "
                    f"columns that hold the reagent structures.")
            frame, rec = rf.encode(smiles, backend, params)
            if frame.shape[1] == 0:
                raise ValueError(
                    f"The {backend} fingerprint of '{col}' set no bits at all - "
                    f"none of its {len(smiles)} values parsed as a reaction. "
                    f"Check that they read like 'reactants>>product'.")
            blocks.append(frame.set_axis(idx))
            group = f"{backend}.rxn::bits"
            groups[group] = list(frame.columns)
            swappable[group] = enc.ENCODERS[kind]["swappable"]
            per_column[col] = {"encoder": kind, "backend": backend,
                               "built_from": built, **rec}
        else:                                               # pragma: no cover
            raise ValueError(f"Encoder '{kind}' has no implementation.")

    X = pd.concat(
        [pd.DataFrame({"ligand_smiles": table["ligand_smiles"].to_numpy()},
                      index=idx)] + blocks, axis=1)
    desc = [c for c in X.columns if c != "ligand_smiles"]
    if not desc:
        raise ValueError("The encoder plan produced no descriptor columns.")

    # The same three-way gap policy as the other builders, in the same order:
    # columns first, so the rows that step rescues are then complete and kept.
    dropped_columns: list[str] = []
    absent_ligands: list[str] = []
    if keep_columns is not None:
        want = [c for c in keep_columns if c in desc]
        dropped_columns = [c for c in desc if c not in set(want)]
        X = X[["ligand_smiles"] + want]
        desc = want
    elif drop_incomplete_columns:
        # Per encoder block: a row blank across one database's block is absent
        # from that database, even if its other columns are filled.
        X, absent_ligands, dropped_columns = _drop_absent_then_gappy_columns(
            X, [list(b.columns) for b in blocks])
        desc = [c for c in X.columns if c != "ligand_smiles"]

    incomplete = (X[desc].isna().any(axis=1) if desc
                  else pd.Series(False, index=X.index))
    record = {
        "source": "column_encoders",
        "feature_sets": library_fingerprints,
        "source_file_sha256_16": file_sha256_16,
        "column_encoders": {c: {"encoder": s["encoder"], "params": s["params"]}
                            for c, s in plan.items()},
        "per_column": per_column,
        # Pinned so a saved model reuses the levels it was fitted with rather
        # than re-deriving them from a new table.
        "encoder_state": state_out,
        "chem": chem.fingerprint(),
        "identity_kind": identity.clean_kind(identity_kind),
        "unreadable_query_ligands": [],
        "library_issues": [],
        "descriptor_groups": {g: v for g, v in groups.items() if v},
        # Which groups refinement may swap within. A one-hot block is not one:
        # its levels are mutually exclusive. Read by `refine.swap_candidates`.
        "descriptor_groups_swappable": swappable,
        "resolved_via_mirror": {},
        "n_resolved_via_mirror": sum(
            v.get("n_resolved_via_mirror", 0) for v in per_column.values()),
        "handed_descriptors_blanked": [],
        "n_ligands_in": int(len(table)),
        "n_incomplete": int(incomplete.sum()),
        "dropped_ligands": (X.loc[incomplete, "ligand_smiles"].tolist()
                            if drop_incomplete else []),
        "drop_incomplete": drop_incomplete,
        "drop_incomplete_columns": bool(drop_incomplete_columns),
        # Molecules with no row in a database, set aside before the gappy
        # columns were chosen: the list to request calculations for.
        "absent_ligands": absent_ligands,
        "n_absent_ligands": len(absent_ligands),
        "dropped_columns": dropped_columns,
        "n_dropped_columns": len(dropped_columns),
        "columns_pinned_to_saved_model": keep_columns is not None,
        "gap_policy": ("the columns the saved model was fitted on"
                       if keep_columns is not None else
                       "molecules absent from the database were dropped, then "
                       "the descriptors with a gap among the rest"
                       if drop_incomplete_columns else
                       "ligands with a gap were dropped" if drop_incomplete else
                       "everything kept; gaps filled per fold with the training "
                       "median"),
        "built_utc": utc_now(),
    }
    if drop_incomplete and incomplete.any():
        X = X[~incomplete]
    record["kept_rows"] = X.index.tolist()
    record["n_ligands_out"] = int(len(X))
    record["descriptor_columns"] = [c for c in X.columns if c != "ligand_smiles"]
    record["matrix_hash"] = content_hash({
        "cols": record["descriptor_columns"],
        "ligands": X["ligand_smiles"].tolist(),
        "source_file": file_sha256_16,
        # The plan and the fitted level sets are part of the identity of this
        # matrix: two runs differing only in how `solvent` was encoded must not
        # collide in the cache or read alike in the manifest.
        "plan": record["column_encoders"],
        "state": state_out,
        "sets": [f.get("feature_set") for f in library_fingerprints],
    })
    return X, record


def _drop_absent_then_gappy_columns(X: pd.DataFrame, blocks: list[list[str]]
                                    ) -> tuple[pd.DataFrame, list[str], list[str]]:
    """The "drop the descriptors with a gap" policy, absent molecules first.

    A molecule with no row in a database is blank in *every* one of that
    database's columns, so one absent molecule gave every column a gap and the
    policy dropped all of them. Absent molecules are therefore set aside first -
    they need calculating, not a column trade - and named so the calculations can
    be requested; only then are the columns with a gap among the rest dropped.
    This is what the Coverage step already counts (`n_molecules_if_dropping_columns`
    excludes the absent ones), so the run now does what the interface promised.

    `blocks` is the column list of each source; a row entirely blank within any
    one block is absent from that source. Returns (X, absent molecules, dropped
    columns), with X keeping its positional index.
    """
    absent = pd.Series(False, index=X.index)
    for cols in blocks:
        if cols:
            absent |= X[cols].isna().all(axis=1)
    absent_ligands = sorted({lg for lg in X.loc[absent, "ligand_smiles"]
                             if lg is not None})
    X = X[~absent]
    if X.empty:
        raise ValueError(
            "Every molecule is absent from at least one of the chosen descriptor "
            "databases, so there is nothing left to model. Check the Coverage step "
            "for which databases cover your molecules, or request the calculations.")
    desc = [c for c in X.columns if c != "ligand_smiles"]
    gappy = [c for c in desc if X[c].isna().any()]
    X = X.drop(columns=gappy)
    if len(X.columns) <= 1:
        raise ValueError(
            f"Even after setting aside the {len(absent_ligands)} molecule(s) absent "
            f"from the database, every one of the {len(gappy)} descriptors is blank "
            f"for at least one remaining molecule. Drop the incomplete molecules "
            f"instead, or request the calculations.")
    return X, absent_ligands, gappy


def build_matrix(ligands: list[str], set_keys: list[str],
                 drop_incomplete: bool = True,
                 drop_incomplete_columns: bool = False,
                 keep_columns: list[str] | None = None
                 ) -> tuple[pd.DataFrame, dict]:
    """Assemble the descriptor matrix. Columns are prefixed '<set>::<descriptor>'.

    Returns (matrix indexed 0..n-1, record) where record carries the exact
    database fingerprints used and which ligands were dropped.

    Three mutually exclusive ways to deal with a gap, not two booleans:

    - `drop_incomplete=True` (the default): lose the *ligands* that have a gap.
    - `drop_incomplete_columns=True`: lose the *descriptors* that have a gap, and
      keep every ligand. On BUNNY the commonest cause of a gap is the 48 handed
      octant/quadrant columns blanked for a mirror-resolved ligand, so dropping 4
      of 17 ligands to protect 48 of 515 columns is usually the wrong trade.
      Applied **before** the ligand mask, so the ligands it rescues are then
      complete and are kept.
    - both `False`: keep everything, and the per-fold preprocessing fills the gaps
      with the training median - a made-up number the model treats as measured.

    `keep_columns` pins the column list, for a *saved* model being asked to
    predict: it must be handed the descriptors it was fitted on, not whatever the
    current settings would produce.
    """
    if not set_keys:
        raise ValueError("Choose at least one descriptor database before running.")
    if not ligands:
        raise ValueError("No ligands to look up.")
    # Descriptor lookup is pure identity matching, so it must not proceed on
    # text comparison: a mismatch would show up as a missing ligand.
    chem.require_matching("Building a descriptor matrix")
    ligands, unreadable_query = as_keys(ligands)
    sets = [get_set(k) for k in set_keys]
    blocks = [fs.rows_for(ligands) for fs in sets]
    folded = {fs.key: b.attrs.get("resolved_via_mirror", {})
              for fs, b in zip(sets, blocks)}
    alternate = {fs.key: b.attrs.get("resolved_via_alternate", {})
                 for fs, b in zip(sets, blocks)}
    X = pd.concat(blocks, axis=1)
    X.insert(0, "ligand_smiles", ligands)

    # Columns first, so a ligand rescued by dropping a column counts as complete.
    dropped_columns: list[str] = []
    absent_ligands: list[str] = []
    if keep_columns is not None:
        want = [c for c in keep_columns if c in X.columns]
        dropped_columns = [c for c in X.columns
                           if c != "ligand_smiles" and c not in set(keep_columns)]
        X = X[["ligand_smiles"] + want]
    elif drop_incomplete_columns:
        X, absent_ligands, dropped_columns = _drop_absent_then_gappy_columns(
            X, [list(b.columns) for b in blocks])

    incomplete = X.drop(columns=["ligand_smiles"]).isna().any(axis=1)
    record = {
        "feature_sets": [fs.fingerprint() for fs in sets],
        "chem": chem.fingerprint(),
        "unreadable_query_ligands": unreadable_query,
        "library_issues": [{**i, "feature_set": fs.key}
                           for fs in sets for i in fs.quality_issues()],
        "descriptor_groups": {f"{fs.key}::{g}": [f"{fs.key}::{c}" for c in cols]
                              for fs in sets for g, cols in fs.groups().items()},
        # Which ligands were served by their mirror image, and which descriptors
        # that cost them. Exact for reflection-invariant descriptors; the handed
        # ones are blank, so they drop out through the normal missing-value path.
        "resolved_via_mirror": {k: v for k, v in folded.items() if v},
        "n_resolved_via_mirror": sum(len(v) for v in folded.values()),
        "resolved_via_alternate": {k: v for k, v in alternate.items() if v},
        "handed_descriptors_blanked": sorted(
            {f"{fs.key}::{c}" for fs in sets if folded.get(fs.key)
             for c in fs.handed_columns()}),
        "n_ligands_in": len(ligands),
        "n_incomplete": int(incomplete.sum()),
        "dropped_ligands": X.loc[incomplete, "ligand_smiles"].tolist() if drop_incomplete else [],
        "drop_incomplete": drop_incomplete,
        "drop_incomplete_columns": bool(drop_incomplete_columns),
        # Molecules with no row in a database, set aside before the gappy
        # columns were chosen: the list to request calculations for.
        "absent_ligands": absent_ligands,
        "n_absent_ligands": len(absent_ligands),
        "dropped_columns": dropped_columns,
        "n_dropped_columns": len(dropped_columns),
        "columns_pinned_to_saved_model": keep_columns is not None,
        "gap_policy": ("the columns the saved model was fitted on"
                       if keep_columns is not None else
                       "molecules absent from the database were dropped, then "
                       "the descriptors with a gap among the rest"
                       if drop_incomplete_columns else
                       "ligands with a gap were dropped" if drop_incomplete else
                       "everything kept; gaps filled per fold with the training "
                       "median"),
        "built_utc": utc_now(),
    }
    if drop_incomplete and incomplete.any():
        # keep the positional index: callers align their own table by X.index,
        # which stays correct even when the same ligand appears in several rows
        X = X[~incomplete]
    record["kept_rows"] = X.index.tolist()
    record["n_ligands_out"] = int(len(X))
    record["descriptor_columns"] = [c for c in X.columns if c != "ligand_smiles"]
    record["matrix_hash"] = content_hash({
        "cols": record["descriptor_columns"],
        "ligands": X["ligand_smiles"].tolist(),
        "sets": record["feature_sets"],
    })
    return X, record


def virtual_space(set_keys: list[str], exclude: list[str] | None = None) -> dict:
    """Ligands that have complete descriptors but are not in the user's data.

    This is the candidate pool for virtual screening.
    """
    sets = [get_set(k) for k in set_keys]
    if not sets:
        return {"n_candidates": 0, "candidates": []}
    pool = set(sets[0].df["_key"])
    for fs in sets[1:]:
        pool &= set(fs.df["_key"])
    pool -= set(exclude or [])
    cands = sorted(pool)
    return {"feature_sets": set_keys, "n_candidates": len(cands),
            "candidates": cands, "preview": cands[:50]}


# --------------------------------------------------------------------------- #
# requesting new calculations
# --------------------------------------------------------------------------- #
def request_calculation(ligands: list[str], set_key: str, requested_by: str = "",
                        note: str = "", columns: list[str] | None = None) -> dict:
    """Write a portable job specification for ligands that lack descriptors.

    Nothing is submitted anywhere: this file is the hand-off. It restates the
    exact protocol from the database's own metadata so a new calculation is
    guaranteed comparable with the existing rows.
    """
    fs = get_set(set_key)
    req_id = new_id("calc")
    spec = {
        "request_id": req_id,
        "created_utc": utc_now(),
        "requested_by": requested_by,
        "note": note,
        "target_feature_set": set_key,
        "target_fingerprint": fs.fingerprint(),
        "protocol_to_reproduce": fs.meta.get("computation", {}),
        "expected_descriptors": columns or fs.descriptor_columns,
        "only_these_columns_are_missing": bool(columns),
        "n_ligands": len(ligands),
        "ligands": ligands,
        "how_to_fulfil": [
            "Run the protocol above for each SMILES in this file"
            + (f", computing only: {', '.join(columns)}." if columns
               else ", computing every descriptor listed above."),
        ] + ([
            f"Add the results as a new batch: "
            f"python descriptors.py add {set_key} results.csv "
            f"--note \"{req_id}\". Nothing already in the store is rewritten.",
        ] if fs.layout == "append-only-batches" else [
            f"Append one row per ligand to "
            f"{fs.data_path.name if fs.data_path else 'descriptors.csv'}, "
            f"keeping the same column names.",
            "Bump 'version' in metadata.json and add a line to provenance.notes "
            "describing this batch, so older models stay traceable to the old "
            "version. (An append-only store does this for you - see "
            "data/features/README.md.)",
        ]),
        "status": "pending",
    }
    path = REQUESTS_DIR / f"{req_id}.json"
    path.write_text(json.dumps(to_jsonable(spec), indent=2), encoding="utf-8")
    return {"request_id": req_id, "path": str(path), "n_ligands": len(ligands)}


def list_requests() -> list[dict]:
    out = []
    for p in sorted(REQUESTS_DIR.glob("calc-*.json"), reverse=True):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            out.append({k: d.get(k) for k in
                        ("request_id", "created_utc", "target_feature_set",
                         "n_ligands", "status", "note")} | {"path": str(p)})
        except Exception:
            continue
    return out


def describe_descriptor(full_name: str) -> dict:
    """What one matrix column is and where its numbers came from.

    A model card names its descriptors; this is the answer to "what IS
    `%Vbur_N1_3.5Å_min`". Assembled from the library's own metadata - the
    computation record, the conformer-condensation definitions, the donor-atom
    convention, the units, the citation - plus the name decomposed along its
    axes by `names.axes`. Nothing here is inferred from the values.

    For a column that is not from a library the honest answer is shorter: a file
    column has no computation record beyond the file's hash; a one-hot indicator
    or a fingerprint bit is an encoding, not a measured property.
    """
    from . import names as _names
    set_key, _, col = full_name.partition("::")
    out: dict = {"name": full_name, "column": col, "source_key": set_key}

    if set_key == IN_FILE_PREFIX:
        out.update(kind="file column", explanation=(
            "A column of the uploaded spreadsheet, used as it stands. There is no "
            "computation record for it beyond the file's own fingerprint, which "
            "the run manifest carries."))
        return out
    if set_key.startswith("onehot."):
        out.update(kind="one-hot indicator", explanation=(
            f"1 when the '{set_key.split('.', 1)[1]}' column holds the level "
            f"'{col}', 0 otherwise. An encoding of a category, not a measured "
            f"property - its coefficient is that level's offset from the "
            f"reference level."))
        return out
    if set_key.startswith("ordinal."):
        out.update(kind="ordinal rank", explanation=(
            f"The position of the '{set_key.split('.', 1)[1]}' value in the order "
            f"you gave, lowest first. Only the order is a fact; the spacing is an "
            f"assumption."))
        return out
    if ".rxn" in set_key:
        out.update(kind="reaction fingerprint bit", explanation=(
            "One bit of a hashed whole-reaction fingerprint: set when a particular "
            "changed substructure is present. A bit index is not a property and "
            "carries no physical interpretation."))
        return out

    # `bunny_nih2` from a whole-table run, `ligand.bunny_nih2` from a per-column one
    lib_key = set_key.split(".", 1)[1] if "." in set_key else set_key
    try:
        fs = get_set(lib_key)
    except Exception as e:                                  # noqa: BLE001
        out.update(kind="library descriptor", library=lib_key,
                   explanation=f"From the descriptor database '{lib_key}', which is "
                               f"not connected here ({e}).")
        return out
    meta = fs.meta or {}
    ax = _names.axes(col)
    units = meta.get("units") or {}
    unit_key = max((k for k in units if k in col), key=len, default=None)
    conds = meta.get("conformer_condensations") or {}
    donor = meta.get("donor_atom_convention") or {}
    groups = [g for g, members in fs.groups().items() if col in members]
    out.update({
        "kind": "library descriptor",
        "library": lib_key,
        "library_label": meta.get("label") or meta.get("name") or lib_key,
        "library_description": meta.get("description"),
        "computation": meta.get("computation") or {},
        "provenance": meta.get("provenance") or {},
        "citation": meta.get("citation"),
        "version": meta.get("version"),
        "unit": units.get(unit_key) if unit_key else None,
        "groups": groups,
        "axes": {k: ax.get(k) for k in ("condensation", "site", "radius", "complex")},
        "condensation_meaning": conds.get(ax.get("condensation")) if ax.get("condensation") else None,
        "site_convention": (donor.get("general_rule") if ax.get("site") else None),
        "site_exception": (donor.get("exception") or donor.get("pyox_exception")) if ax.get("site") else None,
        # The same "5.0" means different things in different descriptor families,
        # and saying "buried volume" for a buried-Sterimol radius would be a
        # confident wrong sentence. Named per family, generic otherwise.
        "radius_meaning": (
            None if not ax.get("radius") else
            f"Sphere radius {ax['radius']} Å around the site atom, over which the "
            f"buried volume is counted." if "Vbur" in col else
            f"Sphere radius {ax['radius']} Å within which the Sterimol parameter is "
            f"evaluated (buried Sterimol)." if "Sterimol" in col else
            f"A radius parameter of {ax['radius']} Å in this descriptor's definition."),
    })
    return out
