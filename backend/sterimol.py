"""The Sterimol construction, recomputed from a geometry so it can be drawn.

A Sterimol descriptor is three numbers along one axis: L, how far the
substituent reaches ALONG the axis, and B1/B5, how far it reaches ACROSS it at
its narrowest and widest. The descriptor tables carry the numbers; nothing in
them says which direction B5 points, which is the thing a chemist wants to see
on the structure. So the vectors are recomputed here from the coordinates being
drawn.

**This is our construction, not the table's number.** Two implementations wrote
the columns in the libraries connected here - `Sterimol_*_L/Bmin/Bmax` from
morfeus with its own radii, `L_/B1_/B5_/B1-B5_angle_` from DescriPyTor with CPK
radii and its own substituent rule - and neither ships its vectors. The radii
convention alone moves B1 and B5 by a tenth of an angstrom or so, so the
recomputed length is reported beside the drawing as what it is: the length of
the vector on screen, under the convention stated below, which is there to show
the DIRECTION the descriptor measures in. It is not a reproduction of the
column and must never be presented as one.

The convention, stated because it is a choice:

    atoms      van der Waals spheres, Bondi radii as RDKit ships them
    axis       from the first atom the descriptor names to the second
    substituent  the atoms still reachable from the second atom once the
                 axis bond is cut - the first atom's side is not measured
    L          max over substituent atoms of (projection on the axis + radius),
               measured from the first atom
    B5         max over substituent atoms of (perpendicular distance + radius)
    B1         min over directions in the perpendicular plane of the furthest
               any atom reaches in that direction - the narrowest width of the
               whole substituent, which is why it is a scan and not an atom
"""
from __future__ import annotations

import math

# How finely the perpendicular plane is scanned for B1. 0.5 deg is 720 trial
# directions, which costs nothing here and puts the worst-case error on B1 at
# under 1e-4 A for a 5 A substituent - far below the disagreement between two
# radii conventions, which is what the number is limited by.
B1_STEP_DEGREES = 0.5
BOND_TOLERANCE = 1.3


def _radii(elements: list[str]) -> tuple[list[float], list[float]]:
    """(van der Waals, covalent) radii, from RDKit's own periodic table.

    Not a hand-typed table: a typo in one row of it would move one element's
    sphere and nothing would ever catch it.
    """
    from rdkit import Chem
    pt = Chem.GetPeriodicTable()
    vdw, cov = [], []
    for el in elements:
        try:
            n = pt.GetAtomicNumber(el.capitalize())
        except Exception:                               # noqa: BLE001
            n = 6
        vdw.append(float(pt.GetRvdw(n)))
        cov.append(float(pt.GetRcovalent(n)))
    return vdw, cov


def _sub(a, b):
    return [a[i] - b[i] for i in range(3)]


def _dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def _norm(v):
    return math.sqrt(_dot(v, v))


def _unit(v):
    n = _norm(v)
    return [x / n for x in v] if n else None


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]]


def substituent(coords, cov, base: int, attached: int) -> list[int]:
    """The atoms on the `attached` side once the base-attached bond is cut.

    Breadth-first over a covalent-radius adjacency, never stepping onto `base`.
    A substituent that loops back round to the base atom - a chelate, which is
    exactly what these ligands are - would otherwise swallow the whole molecule;
    the base is removed from the graph rather than merely not visited first, so
    a ring through it is cut there too.
    """
    n = len(coords)
    seen, stack = {attached}, [attached]
    while stack:
        i = stack.pop()
        for j in range(n):
            if j in seen or j == base:
                continue
            d = _norm(_sub(coords[i], coords[j]))
            if d < BOND_TOLERANCE * (cov[i] + cov[j]):
                seen.add(j)
                stack.append(j)
    return sorted(seen)


def vectors(elements: list[str], coords: list[list[float]],
            base: int, attached: int) -> dict | None:
    """L, B1 and B5 as lengths AND directions, in the frame of the geometry.

    Returns None when the axis is degenerate or either atom is out of range,
    rather than a vector of length zero that would be drawn as a dot.
    """
    n = len(coords)
    if not (0 <= base < n and 0 <= attached < n) or base == attached:
        return None
    axis = _unit(_sub(coords[attached], coords[base]))
    if axis is None:
        return None
    vdw, cov = _radii(elements)
    group = substituent(coords, cov, base, attached)
    if not group:
        return None

    # An orthonormal pair spanning the plane perpendicular to the axis. Seeded
    # from whichever cartesian axis is least parallel to it, so the cross
    # product can never be near zero.
    seed = min(((abs(axis[k]), k) for k in range(3)))[1]
    e1 = _unit(_cross(axis, [1.0 if k == seed else 0.0 for k in range(3)]))
    e2 = _cross(axis, e1)

    origin = coords[base]
    best_l, l_atom = -1e9, None
    perp = []           # (x, y, radius, atom index) in the e1/e2 plane
    for i in group:
        v = _sub(coords[i], origin)
        along = _dot(v, axis) + vdw[i]
        if along > best_l:
            best_l, l_atom = along, i
        perp.append((_dot(v, e1), _dot(v, e2), vdw[i], i))

    best_b5, b5 = -1e9, None
    for x, y, r, i in perp:
        d = math.hypot(x, y) + r
        if d > best_b5:
            best_b5, b5 = d, (x, y, r, i)
    # B5's direction is the one the widest atom sits in. An atom sitting ON the
    # axis has no direction to point in; it cannot be the widest unless the
    # substituent is a single atom, and then any direction is as good.
    b5_dir = _unit([b5[0] * e1[k] + b5[1] * e2[k] for k in range(3)]) or e1

    # B1 is a property of the whole silhouette, not of one atom: the narrowest
    # width over every direction in the plane. Scanned, because the minimum of
    # a max of shifted circles has no closed form worth the trouble here.
    steps = int(round(360.0 / B1_STEP_DEGREES))
    best_b1, b1_angle, b1_atom = None, 0.0, None
    for s in range(steps):
        th = 2 * math.pi * s / steps
        ux, uy = math.cos(th), math.sin(th)
        # The atom that TOUCHES the narrow face, not merely the narrowest atom:
        # B1 is where the whole silhouette is thinnest, so the atom responsible
        # is whichever one reaches furthest in that direction.
        reach, who = max((x * ux + y * uy + r, i) for x, y, r, i in perp)
        if best_b1 is None or reach < best_b1:
            best_b1, b1_angle, b1_atom = reach, th, who
    b1_dir = _unit([math.cos(b1_angle) * e1[k] + math.sin(b1_angle) * e2[k]
                    for k in range(3)])

    cos = max(-1.0, min(1.0, _dot(b1_dir, b5_dir)))

    def foot_of(i):
        """Where the atom responsible sits ALONG the axis.

        The perpendicular dropped from it to the axis is the line a reader
        needs to see which atom a width belongs to: an arrow drawn from the
        attached atom says the magnitude and not the owner.
        """
        if i is None:
            return None
        v = _sub(coords[i], origin)
        t = _dot(v, axis)
        return [origin[k] + t * axis[k] for k in range(3)]

    # Which way the sweep from B1 to B5 runs about the axis, by the right-hand
    # rule. Without it a wedge is drawn with no way to tell which of the two
    # angles between the arrows it means.
    sense = _dot(_cross(b1_dir, b5_dir), axis)
    return {
        "axis": axis, "origin": origin, "n_substituent_atoms": len(group),
        "L": {"value": best_l, "direction": axis, "from": origin,
              "atom": l_atom, "atom_position": list(coords[l_atom]),
              "foot": foot_of(l_atom)},
        "B5": {"value": best_b5, "direction": b5_dir, "from": coords[attached],
               "atom": b5[3], "atom_position": list(coords[b5[3]]),
               "foot": foot_of(b5[3])},
        "B1": {"value": best_b1, "direction": b1_dir, "from": coords[attached],
               "atom": b1_atom,
               "atom_position": list(coords[b1_atom]) if b1_atom is not None else None,
               "foot": foot_of(b1_atom)},
        "B1_B5_angle": math.degrees(math.acos(cos)),
        "angle_sense": "anticlockwise" if sense >= 0 else "clockwise",
        "b1_direction": b1_dir, "b5_direction": b5_dir,
        "anchor": list(coords[attached]),
        "convention": ("Bondi van der Waals radii; the substituent is what stays "
                       "attached to the second atom once the axis bond is cut"),
    }
