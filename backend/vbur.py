"""The buried-volume construction, recomputed from a geometry so it can be drawn.

`%Vbur_Ni_3.5A` is the fraction of a sphere of that radius around the metal
that the ligand's van der Waals spheres occupy. The wireframe sphere on the 3D
view says where the sphere is; it does not say WHAT fills it, and the quadrant
and octant columns say even less - `%Vbur_Ni_octant_+,+,+` names a sector of a
coordinate frame that no descriptor table carries.

Two things live here, and they are different in kind:

  **the occupancy** - which atoms' spheres reach into the measured sphere, and
  at what radii. That is the "hard surface" drawn inside the wireframe, and it
  is exact: the same radii, the same exclusions and the same include_hs rule
  the library's own calculation used.

  **the frame** - the x/y/z axes the octant and quadrant labels are signs in.
  It is NOT recoverable from a structure: it is three choices (which atom is
  the centre, which direction is z, which plane is xz) that live in the
  calculation's own settings. So it is read from the library's `vbur_frames`
  block and never guessed. Without one the sphere is still drawn and the
  sectors are refused by name - the alternative, inventing a frame, would draw
  a picture of someone else's octant and look exactly as convincing.

Both reproduce morfeus (`BuriedVolume`, the code that wrote these columns), so
the percentage under the picture can be checked against the column beside it:
Bondi radii scaled by 1.17, hydrogens included or not as the library says, the
centre atom always excluded from the volume, and morfeus' own frame
construction - the mean of the z-axis atoms put on **-z**, the xz-plane atom
fixing +y through `cross(v_xz, v_z)`.

The percentage itself is a numerical estimate over a lattice rather than
morfeus' own point set, so it agrees to about a tenth of a percent and not to
the last digit; `method` says so and `RESOLUTION` is the dial.
"""
from __future__ import annotations

import math

import numpy as np

# Bondi, J. Phys. Chem. 1964, 68, 441 - the table morfeus uses by default,
# scaled by its default 1.17. An element Bondi does not cover falls back to
# 2.0 A before scaling, which is morfeus' own fallback: matching it matters
# more than a better radius would, because the point is to reproduce the
# column rather than to improve on it. Nickel is one such element, and it is
# also always excluded from the volume, so the fallback is rarely load-bearing.
BONDI = {
    "H": 1.2, "He": 1.4, "Li": 1.81, "C": 1.7, "N": 1.55, "O": 1.52,
    "F": 1.47, "Ne": 1.54, "Na": 2.27, "Mg": 1.73, "Si": 2.1, "P": 1.8,
    "S": 1.8, "Cl": 1.75, "Ar": 1.88, "K": 2.75, "Ga": 1.87, "As": 1.85,
    "Se": 1.9, "Br": 1.83, "Kr": 2.02, "In": 1.93, "Sn": 2.17, "Te": 2.06,
    "I": 1.98, "Xe": 2.16, "Tl": 1.96, "Pb": 2.02,
}
RADII_SCALE = 1.17
MISSING_RADIUS = 2.0

# Lattice spacing, in A, for the percentage. 0.1 A over a 5 A sphere is about
# half a million points and a tenth of a second; the error against morfeus is
# then well under the 0.1% the columns are quoted to. Raising it is cheap in
# accuracy and expensive in time, which is the wrong trade for a picture.
RESOLUTION = 0.1

# morfeus' own sign conventions, which the pipeline's column names follow.
# Written out rather than computed so the mapping between a column name and a
# sector of the drawing is one table that can be read and checked.
OCTANT_SIGNS = ["+,+,+", "-,+,+", "-,-,+", "+,-,+",
                "+,-,-", "-,-,-", "-,+,-", "+,+,-"]
QUADRANT_SIGNS = ["+,+", "-,+", "-,-", "+,-"]
# The hemispheres are the quadrant sums BUNNY's N1/N2 rule is decided on:
# north is the two quadrants with a leading `+`, i.e. simply x > 0.
HEMISPHERE_SIGNS = ["+", "-"]


def normalise_signs(text: str) -> str:
    """A sign string from a column name, with the dashes made ASCII.

    The pipeline writes `%Vbur_Ni_octant_-,+,+` with an EN DASH, and a plain
    `"-"` comparison against it silently matches nothing - the sector would
    then never be highlighted and the picture would look like a bug in the
    drawing rather than in one character.
    """
    out = str(text).strip()
    for dash in ("‐", "‑", "‒", "–", "—", "−"):
        out = out.replace(dash, "-")
    return out.replace(" ", "")


def radii(elements) -> list[float]:
    """Bondi radii, scaled, in the order given."""
    out = []
    for el in elements:
        sym = str(el).strip().capitalize()
        out.append(BONDI.get(sym, MISSING_RADIUS) * RADII_SCALE)
    return out


def frame(points, centre: int, z_axis_atoms, xz_plane_atoms) -> dict | None:
    """The x/y/z unit vectors of the octant frame, in the geometry's own coordinates.

    morfeus' construction, followed exactly (`BuriedVolume.__init__`): the mean
    of `z_axis_atoms`, measured from the centre, is rotated onto **-z**, and
    `cross(v_xz, v_z)` onto **+y**. So the z axis drawn here points AWAY from
    the atoms that define it, which looks wrong until you remember the sign of
    the octant labels depends on it.
    """
    P = np.asarray(points, dtype=float)
    try:
        o = P[centre]
        v1 = P[list(z_axis_atoms)].mean(axis=0) - o
        v2 = P[list(xz_plane_atoms)].mean(axis=0) - o
    except (IndexError, ValueError):
        return None
    v3 = np.cross(v2, v1)
    n1, n3 = np.linalg.norm(v1), np.linalg.norm(v3)
    if not n1 or not n3:
        return None                       # collinear: the xz plane is undefined
    z = -v1 / n1
    y = v3 / n3
    x = np.cross(y, z)
    return {"origin": [float(c) for c in o],
            "x": [float(c) for c in x],
            "y": [float(c) for c in y],
            "z": [float(c) for c in z]}


def _vector_in_frame(f: dict, key: str) -> np.ndarray:
    return np.asarray(f[key], dtype=float)


def occupancy(elements, points, centre: int, radius: float,
              exclude=(), include_hs: bool = True) -> list[dict]:
    """The atoms whose van der Waals sphere reaches into the measured sphere.

    This is the hard surface: morfeus' own membership test (`atom.radius +
    sphere.radius > |atom - centre|`), so an atom drawn here is an atom that
    contributed and an atom left out contributed nothing. The centre is always
    excluded, as morfeus always excludes it - a metal filling its own sphere
    would make every %Vbur meaningless.
    """
    P = np.asarray(points, dtype=float)
    rad = radii(elements)
    drop = {int(i) for i in exclude} | {int(centre)}
    out = []
    for i, el in enumerate(elements):
        if i in drop:
            continue
        if not include_hs and str(el).strip().capitalize() == "H":
            continue
        d = float(np.linalg.norm(P[i] - P[centre]))
        if rad[i] + radius > d:
            out.append({"index": i, "element": str(el), "radius": rad[i],
                        "distance": d})
    return out


def percent_buried(elements, points, centre: int, radius: float,
                   exclude=(), include_hs: bool = True,
                   axes: dict | None = None,
                   resolution: float = RESOLUTION) -> dict:
    """%Vbur over the whole sphere and, with a frame, over its sectors.

    The lattice is offset by half a step from the centre on every axis, so no
    point lands exactly on a dividing plane. morfeus' octant test is a strict
    inequality on both sides, which silently drops any point that does - on a
    lattice built the obvious way that is a whole plane of them.
    """
    P = np.asarray(points, dtype=float)
    o = P[centre]
    kept = occupancy(elements, points, centre, radius, exclude, include_hs)
    n = max(2, int(math.ceil(2 * radius / resolution)))
    g = (np.arange(n) + 0.5) / n * 2 * radius - radius
    gx, gy, gz = np.meshgrid(g, g, g, indexing="ij")
    pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    pts = pts[np.einsum("ij,ij->i", pts, pts) < radius * radius]
    buried = np.zeros(len(pts), dtype=bool)
    for a in kept:
        d = pts - (P[a["index"]] - o)
        buried |= np.einsum("ij,ij->i", d, d) < a["radius"] ** 2
    out = {"percent": 100.0 * float(buried.mean()) if len(pts) else None,
           "n_points": int(len(pts)),
           "n_atoms": len(kept),
           "method": (f"a {resolution} A lattice over the sphere, {len(pts):,} "
                      f"points - a numerical estimate, so it reproduces the "
                      f"column to about a tenth of a percent and not to the "
                      f"last digit"),
           "octants": None, "quadrants": None, "hemispheres": None}
    if not axes or not len(pts):
        return out
    c = np.column_stack([pts @ _vector_in_frame(axes, k) for k in ("x", "y", "z")])
    sx, sy, sz = (c[:, 0] > 0), (c[:, 1] > 0), (c[:, 2] > 0)

    def block(mask):
        total = int(mask.sum())
        return None if not total else 100.0 * float(buried[mask].sum()) / total

    oct_of = {"+,+,+": (sx, sy, sz), "-,+,+": (~sx, sy, sz),
              "-,-,+": (~sx, ~sy, sz), "+,-,+": (sx, ~sy, sz),
              "+,-,-": (sx, ~sy, ~sz), "-,-,-": (~sx, ~sy, ~sz),
              "-,+,-": (~sx, sy, ~sz), "+,+,-": (sx, sy, ~sz)}
    out["octants"] = {k: block(a & b & d) for k, (a, b, d) in oct_of.items()}
    out["quadrants"] = {"+,+": block(sx & sy), "-,+": block(~sx & sy),
                        "-,-": block(~sx & ~sy), "+,-": block(sx & ~sy)}
    out["hemispheres"] = {"+": block(sx), "-": block(~sx)}
    return out
