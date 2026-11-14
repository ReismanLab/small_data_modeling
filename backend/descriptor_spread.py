"""Is a descriptor's variation across molecules bigger than its variation
across the conformers of one molecule?

A condensed descriptor - `_Boltz`, `_low_E`, `_min`, `_max` - is one number
standing in for an ensemble. Two spreads compete inside it:

- **between molecules**: how far apart the condensed values of different
  molecules sit. This is the only part a model can learn from.
- **within a molecule**: how far the per-conformer values of ONE molecule
  scatter. This is a property of the conformer search, not of the ligand.

Their ratio is the intraclass correlation,
``ICC = s2_between / (s2_between + s2_within)``. At 1 the condensation is a
property of the molecule; at 0.5 the two spreads are equal and the number says
as much about which conformers the search happened to find as about the
chemistry. It is the same argument as the experimental noise floor (invariant
7), moved from the measurement onto the descriptor.

Measured on `nih2_goat_default_gxtb_e6_r001` (113 molecules, 3,958 conformers,
243 descriptors): median ICC 0.84, lower quartile 0.69, **minimum 0.30**. The
bottom of the list is chemically coherent - backbone dihedrals
(`Dihed_N1_C1_C2_N2`, 0.32) and the hydride-site Fukui indices
(`fplus_mulliken_H1`, 0.30) are the floppy coordinates, where a conformer moves
the number further than a substituent does. So the statistic discriminates
rather than rubber-stamping everything, which is the only reason to show it.

**The within-spread is weighted differently per condensation, and that is not a
detail.** A `_Boltz` average never saw the conformers carrying no population,
so charging it for their scatter describes an ensemble it did not average; a
`_min` or `_max` is reached in precisely such a conformer, so for those the
unweighted spread is the honest one. Both are computed, each verdict says which
it used. Measured, the choice moves the number a long way:

===========================  ==============  ==================
descriptor                   sd within, raw  sd within, weighted
===========================  ==============  ==================
``Dihed_N1_C1_C2_N2``                  4.71                3.29
``%Vbur_atom_Ni_radius_3.5``           1.67                1.05
``HOMO_energy``                      0.0485              0.0253
===========================  ==============  ==================

**A second flag falls out of the same pass, and for `_min`/`_max` it is the
worse one.** The observed range of a descriptor over a molecule's conformers
correlates with how many conformers that molecule has - r = 0.43 for `SASA`,
0.47 for `%Vbur_atom_Ni_radius_3.5` on the library above. A `_min` therefore
partly encodes how hard the conformer search tried on that ligand, which is not
chemistry. `conformers.UNPOPULATED` already annotates the single-value version
of this ("the min is reached in a conformer carrying 0% of the weight"); this is
the population-level statement of it.

Nothing here refuses anything. A conformer-dominated descriptor that survives a
permutation test is still a finding, and a low ICC on its own is a reason to
look, not a reason to delete the chemist's hypothesis.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import names as _names

# ICC thresholds. Deliberately three bands rather than a pass/fail: the
# interesting case is the middle one, where the descriptor carries real signal
# AND real conformer noise and the right response is to look at the plot.
RESOLVED = 0.8
MARGINAL = 0.5

VERDICTS = ("resolved", "marginal", "conformer_dominated", "unavailable")

# Below this many molecules the decomposition is not reported at all. The same
# argument as invariant 7: a precise-looking ratio from four molecules is worse
# than no ratio, because it will be read as one.
MIN_MOLECULES = 5

# And how many molecules must carry more than one conformer before a
# within-spread means anything. A library where almost every molecule has a
# single conformer has no within-spread to measure, which is a fact about the
# search rather than about the descriptors.
MIN_MULTI_CONFORMER = 3

# A molecule whose Boltzmann weight sits essentially on one conformer has an
# ensemble of one, whatever the geometry count says. Below this effective count
# it contributes no weighted spread - including it would average a ~0 variance
# into the pooled figure and report a descriptor as better resolved than it is.
MIN_EFFECTIVE = 1.2

# Above this correlation between a molecule's conformer range and its conformer
# count, a `_min`/`_max` is partly reporting the size of the search.
RANGE_VS_N_FLAG = 0.3

# ORCA's own Boltzmann constant in Hartree/K. Imported from `conformers` rather
# than written again, because a second value would weight a different ensemble
# from the one that produced the `_Boltz` columns.
from .conformers import KB_HARTREE_PER_K          # noqa: E402

# Which within-spread each condensation is judged against, and why in one line
# the interface can print.
BASIS = {
    "Boltz": ("weighted", "the Boltzmann average never saw the unpopulated "
                          "conformers, so their scatter is not charged to it"),
    "avg":   ("unweighted", "an unweighted mean gives every conformer the same "
                            "say, so every conformer's scatter counts"),
    "low_E": ("weighted", "the lowest-energy conformer is picked from the "
                          "populated ones, so that is the spread it could move "
                          "within"),
    "LEC":   ("weighted", "the lowest-energy conformer is picked from the "
                          "populated ones, so that is the spread it could move "
                          "within"),
    "min":   ("unweighted", "a minimum is usually reached in a conformer "
                            "nothing populates, so every conformer counts"),
    "max":   ("unweighted", "a maximum is usually reached in a conformer "
                            "nothing populates, so every conformer counts"),
}

CONDENSATIONS = ("Boltz", "low_E", "min", "max", "avg")


# --------------------------------------------------------------------------- #
# the decomposition itself - pure, one pass over the per-conformer table
# --------------------------------------------------------------------------- #
def decompose(frame: pd.DataFrame, key_column: str, energy_column: str,
              columns: list[str] | None = None,
              temperature_k: float = 298.15,
              condensations: list[str] | None = None) -> dict:
    """Between- and within-molecule spread of every descriptor, per molecule key.

    `frame` is a per-conformer table: one row per conformer, `key_column` naming
    the molecule and `energy_column` the energy the library condensed on. The
    descriptor columns carry their names WITHOUT a condensation suffix, which is
    what `names.strip_condensation` produces from a condensed column.

    `condensations` are the ones this library actually ships. It matters: every
    condensation of a stem is computable from the same pass, but judging a stem
    against a condensation the library does not carry makes the whole database
    look worse than it is - the unweighted `_avg` of a floppy dihedral scores
    ICC 0.17 where its `_Boltz` scores 0.49, and the Ni libraries ship no
    `_avg`. Without the list every condensation is reported, which is right for
    a caller that knows what it is asking for.

    Pure and vectorised: 243 descriptors over 3,958 conformers in well under a
    second, which is what lets this be offered as a panel rather than a job.
    """
    if key_column not in frame.columns:
        raise KeyError(f"The per-conformer table has no '{key_column}' column, "
                       f"so its rows cannot be grouped into molecules.")
    if energy_column not in frame.columns:
        raise KeyError(f"The per-conformer table has no '{energy_column}' "
                       f"column, so Boltzmann weights cannot be computed. "
                       f"Without them a _Boltz value has nothing to be "
                       f"compared against.")

    df = frame[np.isfinite(pd.to_numeric(frame[energy_column], errors="coerce"))]
    df = df[df[key_column].notna()]
    cols = _descriptor_columns(df, key_column, energy_column, columns)

    keys = df[key_column].astype(str)
    n_mol = int(keys.nunique())
    out: dict = {
        "n_molecules": n_mol, "n_conformers": int(len(df)),
        "n_descriptors": len(cols), "temperature_k": float(temperature_k),
        "energy_column": energy_column, "key_column": key_column,
        "records": {}, "reason": None,
        "condensations": [c for c in (condensations or CONDENSATIONS)
                          if c in BASIS],
    }
    counts = keys.groupby(keys).size()
    n_multi = int((counts > 1).sum())
    out["n_molecules_with_several_conformers"] = n_multi
    out["conformers_per_molecule"] = {
        "min": int(counts.min()) if len(counts) else 0,
        "median": float(counts.median()) if len(counts) else 0.0,
        "max": int(counts.max()) if len(counts) else 0,
    }
    if n_mol < MIN_MOLECULES:
        out["reason"] = (
            f"Only {n_mol} molecule(s) of this database have conformers here, "
            f"below the {MIN_MOLECULES} this comparison needs. A ratio of two "
            f"spreads estimated from that many molecules would read as a "
            f"precise number and is not one.")
        return out
    if n_multi < MIN_MULTI_CONFORMER:
        out["reason"] = (
            f"Only {n_multi} molecule(s) here have more than one conformer, so "
            f"there is almost no within-molecule spread to compare against. "
            f"That is a fact about the conformer search rather than about "
            f"these descriptors.")
        return out
    if not cols:
        out["reason"] = ("This per-conformer table carries no numeric "
                         "descriptor column to decompose.")
        return out

    # ---- Boltzmann weights, per conformer --------------------------------- #
    e = pd.to_numeric(df[energy_column], errors="coerce").astype(float)
    kt = KB_HARTREE_PER_K * float(temperature_k)
    w = np.exp(-(e - e.groupby(keys).transform("min")) / kt)
    w = w / w.groupby(keys).transform("sum")

    V = df[cols].apply(pd.to_numeric, errors="coerce").astype(float)
    present = V.notna()
    g = lambda frm: frm.groupby(keys.to_numpy())       # noqa: E731

    # The weights must be renormalised per column: a descriptor missing from
    # some conformers would otherwise be averaged over a weight that does not
    # sum to one, quietly shrinking it toward zero.
    W = present.mul(w, axis=0)
    w_sum = g(W).sum()
    boltz = g(V.mul(w, axis=0)).sum(min_count=1) / w_sum.replace(0.0, np.nan)

    lowest = e.groupby(keys).idxmin()
    low_e = V.loc[lowest.to_numpy()]
    low_e.index = lowest.index

    vmin, vmax = g(V).min(), g(V).max()
    avg = g(V).mean()
    n_per = g(present).sum()

    # ---- the two within-molecule spreads ---------------------------------- #
    # Unweighted: the plain variance over the conformers, which is what a
    # _min/_max moves within. Weighted: the variance the Boltzmann average
    # actually integrated over.
    var_unw = g(V).var(ddof=1)
    dev2 = pd.DataFrame(
        (V.to_numpy() - boltz.reindex(keys.to_numpy()).to_numpy()) ** 2,
        index=V.index, columns=V.columns)
    # Reliability weights, so the unbiased correction is 1 - sum(w^2) rather
    # than the (n-1)/n of an unweighted variance. Without it the weighted
    # spread is systematically the smaller of the two for no reason other than
    # the estimator, and every _Boltz column drifts toward "resolved".
    w2 = g(present.mul(w * w, axis=0)).sum()
    denom = (w_sum ** 2 - w2).where(lambda d: d > 0) / w_sum.replace(0.0, np.nan)
    var_w = g(dev2.mul(w, axis=0)).sum(min_count=1) / denom

    # Pooled over molecules: the root of the mean within-molecule variance,
    # which is the sd a single molecule's conformers scatter by. Only molecules
    # with more than one conformer contribute - a singleton has no spread, and
    # counting its zero would dilute the pooled figure toward "resolved".
    #
    # The weighted side needs the same guard and for a sharper reason: a
    # molecule whose Boltzmann weight sits almost entirely on ONE conformer has
    # an ensemble of one however many geometries were found, so its weighted
    # variance is ~0 and averaging it in understates the spread the Boltzmann
    # value could have moved within. The effective count 1/sum(w^2) is what
    # says so; the unweighted count cannot.
    n_eff = (w_sum ** 2 / w2.replace(0.0, np.nan))
    multi = (n_per > 1)
    sd_within_unw = np.sqrt(var_unw.where(multi).mean())
    sd_within_w = np.sqrt(var_w.where(multi & (n_eff > MIN_EFFECTIVE)).mean())

    # ---- the conformer-count confound, for _min/_max ---------------------- #
    spread = (vmax - vmin)
    n_conf = counts.reindex(spread.index).astype(float)
    # A descriptor constant over every conformer has a zero-variance spread, so
    # this correlation is 0/0. That is a real answer - no relationship - and
    # numpy is simply loud about the arithmetic, so the warning is silenced
    # here rather than the column being dropped.
    with np.errstate(invalid="ignore", divide="ignore"):
        range_vs_n = spread.corrwith(n_conf.rename(None), axis=0)

    condensed = {"Boltz": boltz, "low_E": low_e, "min": vmin, "max": vmax,
                 "avg": avg}
    sd_between = {k: v.std(ddof=1) for k, v in condensed.items()}

    for c in cols:
        rec = {
            "descriptor": c,
            "n_molecules": int(n_per[c].gt(0).sum()),
            "n_conformers": int(present[c].sum()),
            "sd_within_unweighted": _f(sd_within_unw.get(c)),
            "sd_within_weighted": _f(sd_within_w.get(c)),
        "n_molecules_pooled_weighted": int(
            (multi[c] & (n_eff[c] > MIN_EFFECTIVE)).sum()),
            "sd_between": {k: _f(v.get(c)) for k, v in sd_between.items()},
            "value_range": [_f(vmin[c].min()), _f(vmax[c].max())],
            "range_vs_n_conformers": _f(range_vs_n.get(c)),
            "icc": {}, "verdict": {},
        }
        for cond in out["condensations"]:
            weighting, _why = BASIS[cond]
            sw = rec[f"sd_within_{weighting}"]
            sb = rec["sd_between"][cond]
            rec["icc"][cond] = _icc(sb, sw)
            rec["verdict"][cond] = verdict_for(rec["icc"][cond])
        out["records"][c] = rec
    return out


def _descriptor_columns(df, key_column, energy_column,
                        columns: list[str] | None) -> list[str]:
    """The numeric columns worth decomposing.

    `columns` - normally the library's own descriptor stems - is the precise
    answer and is used when given. Without it, the bookkeeping has to be
    excluded by name: a conformer count and an atom index are both numeric and
    would otherwise be decomposed and reported as descriptors.
    """
    from .orca_pipeline import BOOKKEEPING
    skip_lower = {str(s).strip().lower() for s in BOOKKEEPING}
    skip_lower |= {str(key_column).lower(), str(energy_column).lower(),
                   "path", "xyz_name", "smiles", "smiles_noh"}
    if columns is not None:
        want = {str(c) for c in columns}
        return [c for c in df.columns if str(c) in want
                and pd.api.types.is_numeric_dtype(df[c])]
    out = []
    for c in df.columns:
        s = str(c)
        if s.lower() in skip_lower or s.startswith(("orca_", "n_conformer")):
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        out.append(s)
    return out


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(v) else round(v, 6)


def _icc(sd_between, sd_within):
    """s2_b / (s2_b + s2_w), or None where it is not defined.

    A descriptor that is constant over the whole library has neither spread and
    no ICC - reported as None rather than as 0.0, which would read as "all
    conformer noise" when there is no noise and no signal either.
    """
    if sd_between is None or sd_within is None:
        return None
    b, w = float(sd_between) ** 2, float(sd_within) ** 2
    if b + w <= 0:
        return None
    return round(b / (b + w), 4)


def verdict_for(icc) -> str:
    if icc is None:
        return "unavailable"
    if icc >= RESOLVED:
        return "resolved"
    if icc >= MARGINAL:
        return "marginal"
    return "conformer_dominated"


# --------------------------------------------------------------------------- #
# one descriptor's profile, in the words the interface prints
# --------------------------------------------------------------------------- #
def profile(record: dict | None, condensation: str | None) -> dict:
    """What to say about ONE condensed descriptor, from its stem's record.

    The verdict depends on the condensation as well as on the stem, because the
    two within-spreads differ - so this cannot be flattened into one flag per
    descriptor name without losing the part that matters.
    """
    cond = condensation if condensation in BASIS else None
    if record is None:
        return {"verdict": "unavailable", "icc": None, "condensation": cond,
                "note": None}
    if cond is None:
        # No condensation suffix: the column is not an ensemble summary at all,
        # so there is no within-molecule spread behind it to compare with.
        return {"verdict": "unavailable", "icc": None, "condensation": None,
                "descriptor": record["descriptor"],
                "note": ("This column carries no condensation suffix, so it is "
                         "not a summary over a conformer ensemble and there is "
                         "nothing within-molecule to compare it against.")}
    weighting, why = BASIS[cond]
    icc = record["icc"].get(cond)
    sb = record["sd_between"].get(cond)
    sw = record[f"sd_within_{weighting}"]
    v = verdict_for(icc)
    out = {
        "verdict": v, "icc": icc, "condensation": cond,
        "descriptor": record["descriptor"],
        "sd_between": sb, "sd_within": sw,
        "within_weighting": weighting, "within_weighting_reason": why,
        "n_molecules": record["n_molecules"],
        "n_conformers": record["n_conformers"],
        "range_vs_n_conformers": record.get("range_vs_n_conformers"),
        "note": None, "search_size_note": None,
    }
    if v == "resolved":
        out["note"] = (
            f"Across molecules this descriptor varies by {_s(sb)}, against "
            f"{_s(sw)} across the conformers of one molecule (ICC {icc:.2f}). "
            f"The condensed value is a property of the molecule.")
    elif v == "marginal":
        out["note"] = (
            f"Across molecules this descriptor varies by {_s(sb)}; across the "
            f"conformers of one molecule it varies by {_s(sw)} - comparable "
            f"(ICC {icc:.2f}). Part of what separates two molecules here is "
            f"which conformers the search found for each. Worth looking at the "
            f"spread plot before reading a coefficient on it.")
    elif v == "conformer_dominated":
        out["note"] = (
            f"Across the conformers of ONE molecule this descriptor varies by "
            f"{_s(sw)} - more than the {_s(sb)} that separates different "
            f"molecules (ICC {icc:.2f}). The condensed value says more about "
            f"which conformers the search happened to find than about the "
            f"ligand, so a correlation with the outcome is coincidence until "
            f"something else supports it.")
    else:
        out["note"] = ("This descriptor is constant over the molecules here, so "
                       "there are no two spreads to compare.")
    out["note"] += (f" Judged against the {weighting} conformer spread, "
                    f"because {why}.")

    r = record.get("range_vs_n_conformers")
    if cond in ("min", "max") and r is not None and abs(r) >= RANGE_VS_N_FLAG:
        out["search_size_note"] = (
            f"How wide this descriptor's conformer range is correlates with how "
            f"many conformers a molecule has (r = {r:.2f}), so a _{cond} partly "
            f"reports how hard the conformer search tried on that ligand rather "
            f"than chemistry. A _Boltz or _low_E of the same quantity does not "
            f"carry that.")
    return out


def _s(x):
    if x is None:
        return "an unknown amount"
    a = abs(float(x))
    if a and (a < 0.001 or a >= 10000):
        return f"{float(x):.2e}"
    return f"{float(x):.3g}"


# --------------------------------------------------------------------------- #
# resolving it for a library, and for a run's descriptor names
# --------------------------------------------------------------------------- #
def for_set(fs, molecules: list[str] | None = None,
            columns: list[str] | None = None) -> dict:
    """The decomposition for one descriptor database.

    `molecules` are canonical SMILES - normally the session's own - and restrict
    the comparison to them. That restriction is the point on the Descriptors
    step: a spread measured over a 1,000-molecule library says nothing about
    whether a descriptor separates the 17 ligands in front of you.
    """
    from . import conformers
    cfg, where = conformers.source(fs)
    if not cfg:
        src = fs.source if isinstance(fs.source, dict) else {}
        return {"ok": False, "has_conformers": False,
                "reason": conformers.missing_source_note(
                    fs.key, bool(src.get("pipeline")))}
    per = conformers._table(cfg, "per_conformer_table")
    if per is None:
        avail = conformers.available(fs)
        return {"ok": False, "has_conformers": True,
                "reason": avail.get("per_conformer_note") or (
                    f"'{fs.key}' has no per-conformer descriptor table, so the "
                    f"values its condensations were computed from are not "
                    f"recorded anywhere and the within-molecule spread cannot "
                    f"be measured.")}

    key_column = cfg.get("key_column") or "inchikey"
    restricted = None
    if molecules:
        wanted, unmatched = [], []
        for smi in molecules:
            k = conformers.molecule_key(fs, smi)
            (wanted if k else unmatched).append(k or smi)
        restricted = {"n_requested": len(molecules),
                      "n_matched": len(wanted),
                      "n_not_in_database": len(unmatched)}
        if not wanted:
            return {"ok": False, "has_conformers": True, "restricted": restricted,
                    "reason": (
                        f"None of these {len(molecules)} molecules has a row in "
                        f"'{fs.key}', so none of them has conformers here. "
                        f"Check the Coverage panel on this database first.")}
        per = per[per[key_column].astype(str).isin({str(k) for k in wanted})]

    stems = conformers._library_stems(fs)
    out = decompose(per, key_column,
                    cfg.get("energy_column") or "SCF_energy",
                    columns if columns is not None
                    else (sorted(stems) if stems else None),
                    float(cfg.get("temperature_k") or 298.15),
                    shipped_condensations(fs))
    out.update({"ok": out["reason"] is None, "library": fs.key,
                "source": where, "restricted": restricted,
                "has_conformers": True,
                "measured_on": ("the molecules of this dataset that the "
                                "database has conformers for" if molecules
                                else "every molecule in this database")})
    return out


def summary(result: dict, condensation: str | None = None) -> dict:
    """How many descriptors fall in each band, for the headline on the panel."""
    bands = {v: 0 for v in VERDICTS}
    worst = []
    shipped = result.get("condensations") or list(CONDENSATIONS)
    for rec in (result.get("records") or {}).values():
        conds = [condensation] if condensation else list(shipped)
        # One descriptor stem, several condensations: the band shown is the
        # worst of the condensations this library actually ships, because a
        # stem whose _Boltz is clean and whose _max is noise is a stem a
        # chemist must not read one flag for.
        vs = [rec["verdict"].get(c) for c in conds if rec["icc"].get(c) is not None]
        if not vs:
            bands["unavailable"] += 1
            continue
        order = {"conformer_dominated": 0, "marginal": 1, "resolved": 2}
        band = min(vs, key=lambda v: order.get(v, 3))
        bands[band] += 1
        iccs = {c: rec["icc"][c] for c in conds if rec["icc"].get(c) is not None}
        low = min(iccs, key=lambda c: iccs[c])
        # The condensation travels with the stem. A per-conformer table holds
        # UN-suffixed names, so the worst list is stems - and a stem alone
        # cannot be profiled, because the verdict depends on which within-spread
        # the condensation is judged against. Returning the stem by itself made
        # the panel answer "this column carries no condensation suffix".
        worst.append((iccs[low], rec["descriptor"], low))
    worst.sort(key=lambda t: (t[0], t[1]))
    return {"bands": bands,
            "n_descriptors": sum(bands.values()),
            "thresholds": {"resolved": RESOLVED, "marginal": MARGINAL},
            "condensations": list(shipped),
            "worst": [{"descriptor": d, "icc": round(i, 4), "condensation": c}
                      for i, d, c in worst[:10]]}


def flags_for(names: list[str], molecules: list[str] | None = None) -> dict:
    """prefixed run column name -> its profile. For a model card.

    Names arrive as the matrix writes them, `ligand.bunny_nih2::HOMO_Boltz`, so
    the library and the condensation both come off the name. Grouped by library
    so each one's table is read once however many of its descriptors a model
    chose.
    """
    from . import features
    by_lib: dict[str, list[str]] = {}
    out: dict[str, dict] = {}
    for n in names:
        lib = _library_of(n)
        if lib is None:
            out[n] = {"verdict": "unavailable", "icc": None, "note": (
                "This is not a descriptor-database column - a file column, a "
                "one-hot level or a fingerprint bit has no conformer ensemble "
                "behind it."), "descriptor": n}
            continue
        by_lib.setdefault(lib, []).append(n)

    for lib, cols in by_lib.items():
        try:
            fs = features.get_set(lib)
            # Only the stems these columns need. The whole-library pass is 0.5 s
            # and this is called per model card, where a handful of descriptors
            # is the whole question.
            stems = sorted({_names.strip_condensation(str(c).split("::")[-1])
                            for c in cols})
            res = for_set(fs, molecules, columns=stems)
        except Exception as exc:                          # noqa: BLE001
            for n in cols:
                out[n] = {"verdict": "unavailable", "icc": None,
                          "descriptor": n, "library": lib,
                          "note": f"{type(exc).__name__}: {exc}"}
            continue
        for n in cols:
            col = str(n).split("::")[-1]
            stem = _names.strip_condensation(col)
            cond = _names.axes(col)["condensation"]
            rec = (res.get("records") or {}).get(stem)
            p = profile(rec, cond)
            p["library"] = lib
            p["name"] = n
            if rec is None and res.get("reason"):
                p["note"] = res["reason"]
            out[n] = p
    return out


def _library_of(name: str) -> str | None:
    """The descriptor database a matrix column came from, or None.

    `matrix_from_encoders` writes `ligand.bunny_nih2::HOMO_Boltz` and
    `FeatureSet.rows_for` writes `bunny_nih2::HOMO_Boltz`; a one-hot level is
    `onehot.solvent::toluene` and a fingerprint bit has its own prefix, neither
    of which is a library.
    """
    head, sep, _tail = str(name).partition("::")
    if not sep:
        return None
    if "." in head:
        source, _, lib = head.partition(".")
        if source in ("onehot", "ordinal", "numeric", "drfp", "rxnfp"):
            return None
        return lib or None
    return head or None


def shipped_condensations(fs) -> list[str]:
    """Which condensations this library's own columns carry.

    Read off the column names rather than assumed, because the three BUNNY sets
    disagree with each other - the two complexes ship Boltz/min/max/low_E and
    the free ligand ships min/max/avg - and judging a stem against a
    condensation its library never computed reports a descriptor as noisier
    than anything in the database actually is.
    """
    out: list[str] = []
    try:
        cols = list(fs.descriptor_columns)
    except Exception:                                # noqa: BLE001
        return list(CONDENSATIONS)
    for c in cols:
        cond = _names.axes(str(c))["condensation"]
        if cond in BASIS and cond not in out:
            out.append(cond)
    return out or list(CONDENSATIONS)


# --------------------------------------------------------------------------- #
# the per-molecule detail behind the plot
# --------------------------------------------------------------------------- #
# How many molecules the comparison plot draws. One row per molecule, so this is
# a height rather than a cost; a 113-molecule library is a plot nobody scrolls.
MAX_MOLECULES_PLOTTED = 60


def per_molecule(fs, stem: str, molecules: list[str] | None = None,
                 limit: int = MAX_MOLECULES_PLOTTED,
                 condensation: str | None = None) -> dict:
    """Every conformer value of ONE descriptor, grouped by molecule.

    This is what makes the ICC readable instead of a number to take on trust:
    one strip per molecule, and you see at a glance whether the strips overlap
    each other. Ordered by the condensed value, so a descriptor that separates
    molecules draws a staircase and one that does not draws a block.
    """
    from . import conformers
    cfg, _where = conformers.source(fs)
    if not cfg:
        return {"ok": False, "reason": conformers.missing_source_note(fs.key)}
    per = conformers._table(cfg, "per_conformer_table")
    if per is None:
        return {"ok": False, "reason": (
            f"'{fs.key}' has no per-conformer descriptor table, so the values "
            f"behind its condensations were never recorded.")}
    if stem not in per.columns:
        return {"ok": False, "reason": (
            f"The per-conformer table of '{fs.key}' has no '{stem}' column, so "
            f"the conformer values behind this descriptor are not recorded "
            f"even though its condensed value is.")}

    key_column = cfg.get("key_column") or "inchikey"
    energy = cfg.get("energy_column") or "SCF_energy"
    kt = KB_HARTREE_PER_K * float(cfg.get("temperature_k") or 298.15)

    smiles_for: dict[str, str] = {}
    if molecules:
        for smi in molecules:
            k = conformers.molecule_key(fs, smi)
            if k:
                smiles_for[str(k)] = smi
        per = per[per[key_column].astype(str).isin(set(smiles_for))]
        if per.empty:
            return {"ok": False, "reason": (
                f"None of these molecules has conformers in '{fs.key}'.")}

    rows, n_total = [], 0
    for key, sub in per.groupby(per[key_column].astype(str)):
        v = pd.to_numeric(sub[stem], errors="coerce").astype(float)
        e = pd.to_numeric(sub[energy], errors="coerce").astype(float)
        m = np.isfinite(v) & np.isfinite(e)
        v, e = v[m].to_numpy(), e[m].to_numpy()
        if not len(v):
            continue
        n_total += 1
        w = np.exp(-(e - e.min()) / kt)
        w = w / w.sum() if w.sum() else np.full(len(w), np.nan)
        order = np.argsort(e)
        rows.append({
            "key": key, "smiles": smiles_for.get(key),
            "n_conformers": int(len(v)),
            "values": [_f(x) for x in v[order]],
            "weights": [_f(x) for x in w[order]],
            "relative_energy_kcal": [_f((x - e.min()) * 627.5094740631)
                                     for x in e[order]],
            "min": _f(v.min()), "max": _f(v.max()),
            "Boltz": _f(float((w * v).sum())),
            "low_E": _f(float(v[int(np.argmin(e))])),
            "avg": _f(float(v.mean())),
            "spread": _f(float(v.max() - v.min())),
        })
    if not rows:
        return {"ok": False, "reason": (
            f"No conformer of these molecules carries a value for '{stem}'.")}

    cond = condensation if condensation in BASIS else "Boltz"
    key_of = cond if cond in ("Boltz", "low_E", "avg", "min", "max") else "Boltz"
    rows.sort(key=lambda r: (r.get(key_of) is None, r.get(key_of)))
    shown = rows[:limit]
    return {
        "ok": True, "library": fs.key, "stem": stem, "condensation": cond,
        "ordered_by": key_of, "rows": shown,
        "n_molecules": n_total, "n_molecules_shown": len(shown),
        "n_conformers": int(sum(r["n_conformers"] for r in rows)),
        "omitted_note": None if len(shown) == n_total else (
            f"{n_total - len(shown)} further molecule(s) are not drawn; the "
            f"figures above the plot are over all {n_total}. Ordered by the "
            f"_{key_of} value, so the ones drawn are the lowest."),
    }


def molecules_of_run(run_dir) -> list[str] | None:
    """The molecules a run was fitted on, for restricting a decomposition.

    A spread measured over the whole library is the wrong comparison for a model
    card: the coefficient was fitted on these molecules, so the question is
    whether the descriptor separates THESE by more than their own conformers
    scatter.
    """
    p = Path(run_dir) / "artifacts" / "descriptor_matrix.csv"
    if not p.exists():
        return None
    try:
        col = pd.read_csv(p, usecols=["ligand_smiles"], encoding="utf-8")
    except Exception:                                    # noqa: BLE001
        return None
    return [str(x) for x in col["ligand_smiles"].dropna().unique()]
