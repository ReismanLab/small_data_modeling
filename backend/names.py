"""Descriptor names: safe on the wire, interpretable on the screen.

BUNNY's column names carry real information but also commas, parentheses and
non-ASCII characters:

    %Vbur_Ni_octant_–,+,–_min
    Sterimol_B5_N2_Ni(Å)_morfeus_min
    SASA_surface_area(Å²)_max

A comma inside a CSV header is an invitation to silent corruption, and every
tool in the chain normalises names slightly differently. So names are sanitised
once, reversibly, at the point the descriptor matrix is built, and restored for
anything a person reads.

Sanitised rather than replaced by opaque identifiers, because ROBERT's PDF
report is one of the deliverables and `d0042` would make it useless.

The same naming regularity gives the swap groups for free. Four axes vary
independently:

    condensation   min | max | Boltz | low_E     how the conformer ensemble was summarised
    site           N1 | N2 | C1 | C2 | Ni        which atom or bond
    radius         2.0 … 5.0 Å                   sphere size for buried volume
    complex        NiH2 | NiF2 | free ligand     which model complex (from the set prefix)

Two descriptors are siblings along an axis when they agree on everything else.
A descriptor therefore belongs to several groups at once, and the refinement
step should consider the union - which is what `swap_groups` returns.
"""
from __future__ import annotations

import re
from functools import lru_cache
from dataclasses import dataclass

# Character substitutions, applied longest-first. Chosen to stay readable.
SUBSTITUTIONS = [
    ("Å", "A"), ("²", "2"), ("³", "3"), ("°", "deg"),
    ("μ", "mu"), ("η", "eta"), ("ω", "omega"), ("Δ", "D"), ("‡", "x"),
    ("–", "-"), ("—", "-"), ("−", "-"),          # en, em, minus
    ("%", "pc"), ("+", "p"), ("*", "star"),
    ("(", "_"), (")", "_"), ("[", "_"), ("]", "_"), ("{", "_"), ("}", "_"),
    (",", "_"), (";", "_"), (":", "_"), ("/", "_"), ("\\", "_"),
    ("'", ""), ('"', ""), ("`", ""), ("#", "n"), ("&", "and"),
    (" ", "_"), ("\t", "_"), ("\n", "_"),
]

# Longest-first, because "low_E" must be tested before "E" could ever match and
# because endswith is checked in order. `avg` is the free-ligand library's
# condensation: it carries min/max/avg where the two Ni complexes carry
# Boltz/min/max/low_E, so a parser that knows only the complexes' four suffixes
# silently fails to group any free-ligand descriptor.
CONDENSATIONS = ("Boltz", "low_E", "LEC", "avg", "min", "max")

# Spelling varies between libraries: BUNNY writes `_Boltz` and `_low_E`, the
# ORCA-derived pyox library writes `_boltz` and `_lowE`. Matching is exact and
# case-sensitive, so without these aliases `axes` returned condensation None for
# every pyox column and its swap groups were silently empty. Each alias maps to
# the canonical token, so two spellings of one condensation group together.
CONDENSATION_ALIASES = {
    "boltz": "Boltz", "Boltzmann": "Boltz", "boltzmann": "Boltz",
    "lowE": "low_E", "low_e": "low_E", "lowe": "low_E",
    "lec": "LEC", "Avg": "avg", "mean": "avg",
}

# Longest suffix first, so `low_e` is tested before `e` could ever match.
_CONDENSATION_SUFFIXES = sorted(
    [(t, t) for t in CONDENSATIONS] + list(CONDENSATION_ALIASES.items()),
    key=lambda kv: -len(kv[0]))

# H1/H2 are the hydride positions of the pyox NiH2 library; the rest is BUNNY's
# donor-atom convention (SI §4.3.1).
# The chelate core, then the rest of the pyox ligand's two rings. The core four are NOT the
# rings' own numbering - `N1` is the pyridine N1 but `C1` is its C2, and `C2`/`N2` are the
# oxazoline's C2/N3 - which is why the ring labels jump to 3 and 4; see the library's spec.
# Order matters only for `axes`, which takes the FIRST match: the core stays in front so a
# name mentioning a core atom groups the way it always did. `_SITE_RE` below sorts by length
# instead, so the longer token wins where one is a prefix of another.
SITES = ("N1", "N2", "C1", "C2", "H1", "H2", "Ni",
         "PyC3", "PyC4", "PyC5", "PyC6", "OxC4", "OxC5", "OxO")
RADIUS_RE = re.compile(r"(?<![0-9])([0-9]\.[05])(?:A|Å)?(?![0-9])")


def sanitise_one(name: str) -> str:
    """One name, ASCII-safe. Not guaranteed unique - use `NameMap` for that."""
    out = str(name).strip()
    for src, dst in SUBSTITUTIONS:
        out = out.replace(src, dst)
    out = re.sub(r"[^A-Za-z0-9_.\-]", "_", out)
    out = re.sub(r"_+", "_", out).strip("_")
    if not out:
        out = "descriptor"
    if out[0].isdigit():
        out = "d_" + out
    return out


@dataclass
class NameMap:
    """Bidirectional, collision-free mapping between real and safe names."""

    to_safe: dict[str, str]
    to_original: dict[str, str]
    collisions: list[dict]

    @classmethod
    def build(cls, names: list[str]) -> "NameMap":
        to_safe: dict[str, str] = {}
        to_original: dict[str, str] = {}
        collisions: list[dict] = []
        for name in names:
            base = sanitise_one(name)
            safe, n = base, 2
            while safe in to_original and to_original[safe] != name:
                # Two different real names collapsed to one safe name. Keep both
                # distinguishable and say so, rather than silently merging.
                safe = f"{base}__{n}"
                n += 1
            if safe != base:
                collisions.append({"original": name, "would_be": base,
                                   "used": safe})
            to_safe[name] = safe
            to_original[safe] = name
        return cls(to_safe, to_original, collisions)

    def safe(self, name: str) -> str:
        return self.to_safe.get(name, sanitise_one(name))

    def original(self, safe: str) -> str:
        return self.to_original.get(safe, safe)

    def restore(self, names) -> list[str]:
        return [self.original(n) for n in names]

    def dict(self) -> dict:
        return {"n_names": len(self.to_safe),
                "n_changed": sum(1 for k, v in self.to_safe.items() if k != v),
                "collisions": self.collisions,
                "map": self.to_safe}


# --------------------------------------------------------------------------- #
# axes
# --------------------------------------------------------------------------- #
def _strip_set_prefix(name: str) -> tuple[str | None, str]:
    """'NiH2::%Vbur_Ni_3.5Å_min' -> ('NiH2', '%Vbur_Ni_3.5Å_min')."""
    if "::" in name:
        head, tail = name.split("::", 1)
        return head, tail
    return None, name


def axes(name: str) -> dict:
    """Decompose one descriptor name into its axis values plus a stem.

    The stem is what remains once the varying tokens are removed; two
    descriptors are siblings along an axis when their stems match.
    """
    complex_name, rest = _strip_set_prefix(name)
    stem = rest

    condensation = None
    for token, canonical in _CONDENSATION_SUFFIXES:   # longest-first ordering
        if stem.endswith("_" + token):
            condensation = canonical
            stem = stem[: -(len(token) + 1)]
            break

    radius = None
    m = RADIUS_RE.search(stem)
    if m:
        radius = m.group(1)
        stem = (stem[: m.start()] + "<r>" + stem[m.end():])

    site = None
    for token in SITES:
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])", stem):
            site = token
            stem = re.sub(rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])",
                          "<site>", stem, count=1)
            break

    stem = re.sub(r"_+", "_", stem).strip("_")
    return {"name": name, "complex": complex_name, "condensation": condensation,
            "radius": radius, "site": site, "stem": stem}


AXIS_NAMES = ("condensation", "radius", "site", "complex")


def swap_groups(names: list[str], axes_used=AXIS_NAMES) -> dict[str, list[str]]:
    """descriptor -> every sibling along any axis, deduplicated.

    Groups overlap by design: `%Vbur_Ni_3.5Å_min` is a sibling of the other
    condensations, of the other radii, of the other sites, and of the same
    quantity on another model complex. The refinement step gets the union.
    """
    parsed = {n: axes(n) for n in names}
    buckets: dict[tuple, list[str]] = {}
    for axis in axes_used:
        for n, a in parsed.items():
            if a.get(axis) is None:
                continue
            key = (axis,) + tuple(a[k] for k in AXIS_NAMES if k != axis) + (a["stem"],)
            buckets.setdefault(key, []).append(n)

    out: dict[str, set[str]] = {n: set() for n in names}
    for members in buckets.values():
        if len(members) < 2:
            continue
        for m in members:
            out[m].update(x for x in members if x != m)
    return {n: sorted(v) for n, v in out.items() if v}


def describe_groups(names: list[str]) -> dict:
    """Human-readable summary of the axis structure, for the interface."""
    parsed = [axes(n) for n in names]
    counts = {}
    for axis in AXIS_NAMES:
        vals: dict[str, int] = {}
        for a in parsed:
            if a.get(axis) is not None:
                vals[str(a[axis])] = vals.get(str(a[axis]), 0) + 1
        counts[axis] = dict(sorted(vals.items(), key=lambda kv: -kv[1]))
    groups = swap_groups(names)
    sizes = [len(v) for v in groups.values()]
    return {
        "n_descriptors": len(names),
        "axis_values": counts,
        "n_with_siblings": len(groups),
        "median_siblings": sorted(sizes)[len(sizes) // 2] if sizes else 0,
        "max_siblings": max(sizes) if sizes else 0,
        "n_unparsed": sum(1 for a in parsed
                          if all(a.get(k) is None for k in AXIS_NAMES)),
    }


# --------------------------------------------------------------------------- #
# what a geometric descriptor is measured on
# --------------------------------------------------------------------------- #
# `axes` above takes the FIRST site token and stops, which is right for swap
# groups - a group is a group however many atoms the name mentions - and wrong
# for drawing. `Bond_Ni_N1` is measured on two atoms, `Angle_N1_Ni_N2` on three,
# `Dihed_N1_C1_C2_N2` on four, and a picture that marks only the first is a
# picture of the wrong thing.
@lru_cache(maxsize=64)
def _site_re(extra: tuple[str, ...] = ()) -> re.Pattern:
    """The site-token pattern: BUNNY's and pyox's labels plus a library's own.

    A library labels its atoms in its spec - BnCl's are Cl, C1, C2, C3, A1, A2 -
    and a token missing here is invisible to `measurement`, so `B1_C1-C3` was
    drawn as two marked atoms while `B1_C1-C2` got its Sterimol arrows, and
    `Bond_C1_Cl` no line while `Bond_C1_C2` had one. Longest first, so a token
    that is a prefix of another (C1 of C10) never wins.
    """
    tokens = set(SITES) | {str(t) for t in extra if str(t).strip()}
    return re.compile(r"(?<![A-Za-z0-9])("
                      + "|".join(re.escape(t) for t in sorted(tokens, key=len, reverse=True))
                      + r")(?![A-Za-z0-9])")


_SITE_RE = _site_re()

# kind -> how many atoms it is measured on, and what to draw.
ARITY = {"distance": 2, "angle": 3, "dihedral": 4, "axis": 2, "sphere": 1,
         "vibration": 2,
         "pyramid": 1, "surface": 1,
         # A sector names ONE atom - the centre of the sphere. The two or three
         # further atoms its frame needs are not in the name: they are the
         # calculation's own setting, read from the library's `vbur_frames`.
         "hemisphere": 1, "quadrant": 1, "octant": 1}

# A sector of a buried-volume sphere and how many signs its label carries.
SECTOR_KINDS = {"hemisphere": 1, "quadrant": 2, "octant": 3}

# `%Vbur_Ni_octant_-,+,+_min` with an EN DASH, which is how the pipeline and
# BUNNY both spell the minus. Matched on either, so a sector can be recognised
# whichever dash the library used.
SECTOR_RE = re.compile(
    r"_(hemisphere|quadrant|octant)_((?:[-+\u2010-\u2015\u2212]\s*,?\s*)+)",
    re.IGNORECASE)


def sites_in(name: str, sites: tuple[str, ...] = ()) -> list[str]:
    """Every site token in a descriptor name, in the order it is written.

    The order is the name's own and is not normalised: `Sterimol_Ni_N1_L` is
    measured along Ni->N1 and `Sterimol_N1_Ni_L` along N1->Ni, so sorting them
    would silently reverse an axis.
    """
    _, rest = _strip_set_prefix(name)
    out, seen = [], set()
    for m in _site_re(tuple(sorted(set(sites)))).finditer(rest):
        token = m.group(1)
        if token not in seen:           # a name never repeats a site; keeping
            seen.add(token)             # the first occurrence is defensive
            out.append(token)
    return out


def strip_condensation(name: str) -> str:
    """The descriptor name with its condensation suffix removed.

    This is the name a per-conformer table carries, so it is the join between a
    condensed column and the ensemble behind it. Longest-suffix-first, which is
    the whole point of doing it here rather than with `rsplit("_", 1)`: BUNNY
    spells it `_low_E`, so a split on the last underscore leaves `..._low` and
    the join finds nothing. Two callers had that split written out by hand.
    """
    for token, _ in _CONDENSATION_SUFFIXES:
        if name.endswith("_" + token):
            return name[: -(len(token) + 1)]
    return name


_strip_condensation = strip_condensation          # the name it had when private


def measurement(name: str, sites: tuple[str, ...] = ()) -> dict:
    """How this descriptor is measured, for drawing it on a 3D structure.

    kind is one of:

        distance   a bond or non-bonded separation: a line through two atoms
        angle      three atoms, two lines meeting at the middle one
        dihedral   four atoms, three lines
        vibration  a normal mode picked for an atom pair (`vib_freq_C1-C2`,
                   `vib_amp_bend_Cl-C3`): the mode, animated, with the pair marked
        axis       a Sterimol-family quantity, measured along a vector between
                   two atoms (L, B1, B5, Bmin, Bmax and their angle)
        sphere     buried volume: a sphere of the stated radius on one atom
        pyramid    how far out of its neighbours' plane an atom sits: the atom,
                   its three neighbours, that plane and the perpendicular
        surface    a solvent-accessible surface - the whole molecule's for a
                   total area or volume, one atom's patch for a per-atom area.
                   The ONLY kind that can name no site at all, because the
                   quantity is the whole molecule.
        atoms      everything else that names a site - a charge, an NMR shift.
                   The atom is marked; there is nothing to draw between atoms,
                   so nothing is drawn.

    `sites` is truncated to the kind's arity, so a name mentioning more tokens
    than the quantity uses cannot produce a line to an atom it does not touch.

    The `sites` argument is the library's own atom labels (see `_site_re`).
    """
    _, rest = _strip_set_prefix(name)
    stem = _strip_condensation(rest)
    found = sites_in(stem, sites)
    low = stem.lower()
    m = RADIUS_RE.search(stem)
    radius = float(m.group(1)) if m else None
    sector = _sector(stem)

    kind = "atoms"
    # Sterimol first: `B1-B5_angle_Ni-N1` carries the word "angle" but is a
    # Sterimol quantity on a two-atom axis, not a three-atom angle.
    if len(found) >= 2 and (low.startswith("sterimol") or low.startswith("l_")
                            or low.startswith("b1") or low.startswith("b5")):
        kind = "axis"
    elif sector and found:
        # Before the plain sphere: an octant name carries no radius of its own
        # (the frame's radius is the calculation's setting), so the radius test
        # below would never fire and the sector would be drawn as a bare atom.
        kind = sector["kind"]
    elif radius is not None and "vbur" in low and found:
        kind = "sphere"
    elif len(found) >= 2 and low.startswith(("vib_freq", "vib_amp")):
        # DescriPyTor's stretch/bend descriptors: the frequency, or the
        # amplitude, of the normal mode that moves this atom pair the most
        # inside a frequency window. The picture is that mode, animated.
        kind = "vibration"
    elif len(found) >= 4 and low.startswith("dihed"):
        kind = "dihedral"
    elif len(found) >= 3 and low.startswith("angle"):
        kind = "angle"
    elif len(found) >= 2 and (low.startswith("bond") or low.startswith("dist")):
        kind = "distance"
    elif low.startswith("pyr") and found:
        kind = "pyramid"
    elif low.startswith("sasa"):
        # The one kind that stands without a site: `SASA` and `SASA_Volume` are
        # properties of the whole molecule, and the surface is still the picture
        # of them. `SASA_C1` names an atom and gets that atom's patch.
        kind = "surface"
    n = ARITY.get(kind)
    out = {"name": name, "kind": kind, "sites": found[:n] if n else found,
           "radius": radius, "all_sites": found}
    if kind in SECTOR_KINDS:
        out["signs"] = sector["signs"]
        # The frame is named by the label the column carries between `%Vbur_`
        # and `_octant`, which need not be the centre atom's own label - the
        # pipeline lets a quadrant entry be labelled anything. Falling back to
        # the site is right for every library connected here and wrong silently
        # for none, because an unknown frame label is refused by name.
        out["frame"] = sector["label"] or (found[0] if found else None)
    return out


def _sector(stem: str) -> dict | None:
    """`{kind, signs, label}` for a quadrant/octant/hemisphere column, else None.

    `signs` is normalised to ASCII `+`/`-` so it can be compared with the
    drawing's own sector keys; the library's en dash never leaves this module.
    """
    m = SECTOR_RE.search(stem)
    if not m:
        return None
    kind = m.group(1).lower()
    raw = m.group(2)
    for dash in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212":
        raw = raw.replace(dash, "-")
    signs = [s for s in re.split(r"[,\s]+", raw.strip()) if s in ("+", "-")]
    if len(signs) != SECTOR_KINDS[kind]:
        return None                      # a name we do not understand, not a guess
    head = stem[: m.start()]
    label = head.split("_", 1)[1] if "_" in head else ""
    return {"kind": kind, "signs": ",".join(signs), "label": label or None}
