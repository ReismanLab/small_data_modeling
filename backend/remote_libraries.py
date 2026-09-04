"""Descriptor libraries that can be fetched rather than found on disk.

`features.connect` points at a folder that already exists, and there is no HTTP
client anywhere else in the backend, so the public libraries this app could use
were invisible to it. This module is the catalogue: what exists, one line on what
it covers, where its page is, and the URL its whole-library file comes from.

**The URLs were found by reading the site's own JavaScript, not from
documentation, so they are recorded here rather than derived at runtime.**
`https://descriptor-libraries.molssi.org/libraries.json` lists the libraries and
`{slug}/content/stats.json` gives their counts, but nothing published says how to
download one. The app bundle does: `{slug}/content/{slug}_library.xlsx`, verified
for sixteen of the seventeen. A registry that silently re-derived that from a
minified bundle on every page load would break without warning the day they
rebuild; `refresh()` exists to *report* drift against the live endpoints rather
than to apply it.

**What a downloaded library is not.** MolSSI's spreadsheet carries
`Compound_Name` and **no SMILES column** — measured against this repo's own local
copy of the same data, the two share 512 descriptor columns while the download
adds `Compound_Name` and the local file adds `id`, `SMILES` and `ligand_class`.
So an installed library is keyed by name, with everything that costs
(`identity.KINDS["name"]`: no enantiomer folding, no scaffold split, no structure
drawing, no stereochemistry checks). That is stated at install time, not
discovered later.

The one-line descriptions below are ours, written to be scannable. Each entry's
`page_url` is the authors' own account, which is longer and better.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

MOLSSI = "https://descriptor-libraries.molssi.org"
INDEX_URL = f"{MOLSSI}/libraries.json"

# How long to wait on any one MolSSI request. Short: this runs while a chemist is
# looking at the page, and a stale catalogue is better than a hung one.
TIMEOUT_S = 25


def _molssi(slug: str, label: str, blurb: str, n_molecules: int | None,
            n_descriptors: int | None, *, megabytes: float | None = None,
            in_file_descriptors: int | None = None,
            in_file_rows: int | None = None,
            ligand_column: str | None = None,
            available: bool = True, why_not: str | None = None) -> dict:
    """One MolSSI entry. The download URL follows their own naming rule.

    `megabytes` is measured, not guessed, and it matters: these files run from
    0.6 MB to **113 MB**. An install is therefore a background job with progress
    rather than a request that returns - the first version of this assumed the
    largest was ~5 MB, which was true only of the BUNNY libraries that happened
    to be measured first.
    """
    return {
        "key": f"molssi_{slug.replace('-', '_')}",
        "source": "molssi",
        "slug": slug,
        "label": label,
        "description": blurb,
        "page_url": f"{MOLSSI}/{slug}",
        "download_url": (f"{MOLSSI}/{slug}/content/{slug}_library.xlsx"
                         if available else None),
        "stats_url": f"{MOLSSI}/{slug}/content/stats.json",
        "n_molecules": n_molecules,
        "n_descriptors": n_descriptors,
        "megabytes": megabytes,
        # DETECTED per library by reading every workbook, not assumed. Thirteen
        # of the sixteen ship structures; only the three BUNNY libraries do not.
        # The first version of this file assumed all of them were name-keyed,
        # because BUNNY was the one measured first - and that would have thrown
        # away enantiomer folding, the scaffold split and the structure drawings
        # for thirteen libraries that support them.
        "identity_kind": "smiles" if ligand_column else "name",
        "ligand_column": ligand_column or "Compound_Name",
        # What the FILE actually holds, beside `n_descriptors`, which is the
        # publisher's claim from stats.json. They disagree: kraken's page says
        # 576 descriptors and its spreadsheet has 195.
        "in_file_descriptors": in_file_descriptors,
        "in_file_rows": in_file_rows,
        "licence": "see the library page; the MolSSI project aggregates C-CAS data",
        "citation": f"Descriptor Libraries Project (MolSSI) - {MOLSSI}/{slug}",
        "available": available,
        "why_not": why_not,
    }


# Counts read from each library's own `content/stats.json` on 2026-09-02. They are
# recorded so the catalogue can be shown without seventeen network calls, and
# `refresh()` reports when they have moved.
CATALOGUE: list[dict] = [
    _molssi("aryl_bromide", "Aryl bromides",
            "Aryl bromides for cross-coupling", 12849, 132, megabytes=17.3, in_file_descriptors=132, in_file_rows=12849, ligand_column='smiles'),
    _molssi("acids", "Carboxylic acids",
            "Carboxylic acids, decarboxylative chemistry", 8528, 275, megabytes=113.3, in_file_descriptors=341, in_file_rows=8528, ligand_column='Canonical_SMILES'),
    _molssi("amines", "Alkyl amines (combined)",
            "Primary and secondary alkyl amines", 8121, 135, megabytes=16.6, in_file_descriptors=136, in_file_rows=8121, ligand_column='SMILES'),
    _molssi("primary-amines", "Primary alkyl amines",
            "Primary alkyl amines only", 4272, 170, megabytes=36.3, in_file_descriptors=171, in_file_rows=4272, ligand_column='Canonical_SMILES'),
    _molssi("secondary-amines", "Secondary alkyl amines",
            "Secondary alkyl amines only", 3849, 145, megabytes=29.0, in_file_descriptors=146, in_file_rows=3849, ligand_column='Canonical_SMILES'),
    _molssi("sulfonyl-fluorides", "Sulfonyl fluorides",
            "Sulfonyl fluorides for SuFEx chemistry", 3517, 245, megabytes=25.1, in_file_descriptors=296, in_file_rows=3517, ligand_column='SMILES'),
    _molssi("sulfides", "Sulfides",
            "Sulfides, lowest-energy conformer only", 2809, 27, megabytes=1.6, in_file_descriptors=27, in_file_rows=2809, ligand_column='SMILES'),
    _molssi("kraken", "Kraken - monodentate phosphines",
            "Monodentate organophosphorus ligands", 1614, 576, megabytes=3.4, in_file_descriptors=195, in_file_rows=1614, ligand_column='SMILES'),
    # This repo's own paper. MolSSI's copy is NEWER than the local one - 1097 rows
    # against 1068 - which is the most useful thing in this catalogue for us.
    _molssi("nn-ligands-hydride", "BUNNY - N,N-ligands on NiH2",
            "N,N-bidentate ligands, square-planar NiH2", 1097, 520, megabytes=4.9, in_file_descriptors=512, in_file_rows=1097),
    _molssi("nn-ligands-fluoride", "BUNNY - N,N-ligands on NiF2",
            "N,N-bidentate ligands, tetrahedral NiF2", 1099, 520, megabytes=5.0, in_file_descriptors=513, in_file_rows=1099),
    _molssi("nn-ligands-ligand-only", "BUNNY - free N,N-ligand",
            "N,N-bidentate ligands, metal removed", 1097, 249, megabytes=2.9, in_file_descriptors=250, in_file_rows=1097),
    _molssi("unactivated-primary-alkyl-bromides", "Unactivated primary alkyl bromides",
            "Unactivated primary alkyl bromides", 878, 300, megabytes=3.6, in_file_descriptors=301, in_file_rows=878, ligand_column='SMILES'),
    _molssi("sulfonates", "Sulfonates",
            "Sulfonate esters and leaving groups", 720, 228, megabytes=1.7, in_file_descriptors=229, in_file_rows=720, ligand_column='SMILES'),
    _molssi("quinones", "Quinones",
            "Quinones, redox-active organics", 582, 88, megabytes=0.6, in_file_descriptors=89, in_file_rows=582, ligand_column='SMILES'),
    _molssi("cyanoarenes", "Cyanoarenes",
            "Cyanoarenes for photoredox catalysis", 340, 188, megabytes=1.0, in_file_descriptors=188, in_file_rows=340, ligand_column='SMILES'),
    _molssi("sulfonimidamides", "Sulfonimidamides",
            "Sulfonimidamides, sulfur(VI) motifs", 117, 300, megabytes=1.1, in_file_descriptors=300, in_file_rows=117, ligand_column='SMILES'),
    # Its page and stats exist, but no downloadable file does: the predictable
    # name 404s, and so do `aniline_library.xlsx`, `anilines.xlsx`,
    # `library.xlsx`, `.csv` and `.xls`. Listed with the reason rather than
    # omitted, because a chemist looking for it should learn why it is not here.
    _molssi("anilines", "Anilines", "Anilines, C-N coupling partners", 220, 82,
            available=False,
            why_not="MolSSI publishes no whole-library file for this one - the "
                    "download URL every other library uses returns 404, and so "
                    "do five other plausible names. Open the library page and "
                    "use its own export, then install it as a local folder."),
    {
        # Asked for by name. Not available, and saying so is the useful answer.
        "key": "autoqchem",
        "source": "autoqchem",
        "slug": "autoqchem",
        "label": "Auto-QChem (Doyle lab)",
        "description": "DFT descriptors for organic molecules",
        "page_url": "https://autoqchem.org",
        "download_url": None,
        "stats_url": None,
        "n_molecules": None,
        "n_descriptors": None,
        "identity_kind": "smiles",
        "ligand_column": None,
        "licence": "GPL-3.0 (the code; the database's terms are not stated)",
        "citation": "Auto-QChem, Doyle lab - github.com/doyle-lab-ucla/auto-qchem",
        "available": False,
        "why_not": "autoqchem.org serves only a loading shell, so no data route "
                   "could be confirmed. Its code is GPL-3.0, which this "
                   "repository cannot vendor. Several of the MolSSI libraries "
                   "above were built from Auto-QChem data, so start there.",
    },
]


def catalogue() -> list[dict]:
    """The registry, ready to show. No network access."""
    return [dict(e) for e in CATALOGUE]


def get(key: str) -> dict:
    """One entry, refusing an unknown key by name rather than returning None."""
    for e in CATALOGUE:
        if e["key"] == key:
            return dict(e)
    raise KeyError(
        f"No remote descriptor library '{key}'. Available: "
        f"{', '.join(e['key'] for e in CATALOGUE)}.")


def installable(key: str) -> dict:
    """One entry, refusing the ones that cannot be downloaded and saying why."""
    e = get(key)
    if not e["available"] or not e["download_url"]:
        raise ValueError(f"{e['label']} cannot be installed automatically. "
                         f"{e['why_not'] or ''}".strip())
    return e


def _fetch_json(url: str):
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def refresh() -> dict:
    """Compare the recorded catalogue with the live site, and REPORT the drift.

    Deliberately not self-updating. The counts and URLs here were verified by
    hand; rewriting them from a live endpoint would mean the app silently changed
    what it offers, and a wrong count that nobody chose is worse than a stale one
    that someone did. Run it, read the differences, edit the registry.
    """
    out: dict = {"checked_url": INDEX_URL, "problems": [], "drift": [],
                 "new_libraries": [], "gone": []}
    try:
        live = _fetch_json(INDEX_URL)
    except Exception as e:                                  # pragma: no cover
        out["problems"].append(f"could not read {INDEX_URL}: {e}")
        return out

    live_slugs = {x["url"].rstrip("/").split("/")[-1]: x.get("name", "")
                  for x in live}
    ours = {e["slug"]: e for e in CATALOGUE if e["source"] == "molssi"}
    out["new_libraries"] = sorted(set(live_slugs) - set(ours))
    out["gone"] = sorted(set(ours) - set(live_slugs))

    for slug, e in sorted(ours.items()):
        if slug not in live_slugs:
            continue
        try:
            stats = _fetch_json(e["stats_url"])
        except Exception as ex:
            out["problems"].append(f"{slug}: stats unreadable ({ex})")
            continue
        # "1,097 DFT-calculated molecules" -> 1097
        nums = []
        for d in stats:
            try:
                nums.append(int(str(d.get("number", "")).replace(",", "")
                                .replace("+", "")))
            except ValueError:
                nums.append(None)
        live_mol = nums[0] if nums else None
        if live_mol is not None and e["n_molecules"] != live_mol:
            out["drift"].append({"slug": slug, "field": "n_molecules",
                                 "recorded": e["n_molecules"],
                                 "live": live_mol})
    return out
