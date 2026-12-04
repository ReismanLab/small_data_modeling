"""HOMO, LUMO and natural bond orbitals of one conformer, as cubes 3Dmol can draw.

The descriptor tables carry orbital ENERGIES (`HOMO_energy`, `LUMO_energy`,
hardness, electrophilicity, `nbo_*_energy`...); a picture of the orbital needs
its coefficients and basis set, which the condensed `orca_condensed.json` does
not keep. Three sources are read, from the conformer's own folder:

1. **Cube files written by the calculation** (`*homo*.cube`, `*lumo*.cube`),
   e.g. from ORCA's `%plots` block. Exact by construction: shown as they are.
2. **ORCA's JSON wavefunction** (`singlepoint.json`), which the pipeline's
   single point already writes (`jsongbwfile true`): basis set per atom, MO
   coefficients, energies, occupations. Evaluated here on a grid.
3. **A Molden file** (`singlepoint.molden.input`, `molden.input`, `*.molden`)
   - ORCA's `orca_2mkl <base> -molden`, xtb's `--molden`. Evaluated here too.

**NBOs** come from `singlepoint_nbo.json`: ORCA stores the NBOs of a run in
`<base>.nbo`, a file in `.gbw` format with the NBOs where the MOs are, and
`cp singlepoint.nbo singlepoint_nbo.gbw && orca_2json singlepoint_nbo.gbw`
turns it into the same JSON. Orbital i of that file is NBO number i of the
condensed `natural_bond_orbitals` table - all 330 energies agree to 1e-5 on a
BnCl conformer (alpha set first for an open shell).

Evaluating a Molden file is where conventions bite: Cartesian or spherical d/f/g
(the `[5D]`, `[7F]`, `[9G]` flags), how each function is normalised, and ORCA's
sign convention for some f and g functions, which differs from the format's.
None of these produces an error - each produces a plausible wrong surface. So
the orbitals are CHECKED before anything is drawn: with the basis as this code
builds it, the analytic overlap matrix S must give C^T S C = 1 for HOMO and LUMO
and 0 between them. A wrong normalisation or a flipped sign breaks that, while
a grid integral cannot tell - at a 0.4 bohr spacing it undersamples the tight
core functions and reported norms of 0.7 for orbitals that were correct.
Conventions are tried in turn (as written, then with ORCA's sign fix) and the
first that passes is used; when none does, the orbital is refused with the
numbers.
"""
from __future__ import annotations

import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

ANGSTROM_PER_BOHR = 0.529177210903
SHELL_L = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4}
GRID_SPACING_BOHR = 0.4          # ~0.21 A
GRID_PADDING_BOHR = 7.0          # ~3.7 A past the outermost nucleus
NORM_TOLERANCE = 1e-3            # |<psi|psi> - 1|, analytic
OVERLAP_TOLERANCE = 1e-3         # |<HOMO|LUMO>|, analytic

MOLDEN_NAMES = ("singlepoint.molden.input", "singlepoint.molden", "molden.input")
ORCA_JSON_NAMES = ("singlepoint.json",)
NBO_JSON_NAMES = ("singlepoint_nbo.json",)
CONDENSED_NAME = "orca_condensed.json"
CUBE_RE = re.compile(r"(homo|lumo)", re.IGNORECASE)
# `nbo_<rank>[_<dup>]_<atom labels>_<field>`, as orca_descriptors names them:
# rank `homo`, `hmN` (N below the highest occupied NBO), `lpN` (N above), or
# `hm` / `lp` with no N once a library's ranks were merged into one column.
NBO_COLUMN_RE = re.compile(
    r"^nbo_(?P<rank>homo|hm\d*|lp\d*)(?:_(?P<dup>\d+))?_(?P<atoms>.+?)"
    r"_(?P<field>energy|occupancy|bond_index|type)$")
HOMO_NBO_OCCUPANCY = 0.1    # orca_descriptors' own cut for "occupied"
# orca_descriptors' chemical naming (`naming: chemical`, desc_utils/nbo_keys.py): the NBO is named by
# its type, symmetry class and atoms, `nbo_LP_dz2_Ni_occupancy_mean`, `nbo_BD_sigma_Ni_H1_alpha_pol_Ni`,
# and an E2 column `nbo_e2_<donor key>_to_<acceptor key>[_spin]`. Which NBO numbers a key stands for
# in a conformer is recorded by the pipeline beside it, in `nbo_keys.json`; nothing is re-derived here.
NBO_KEYS_NAME = "nbo_keys.json"
CHEMICAL_NBO_RE = re.compile(r"^nbo_(?:e2_)?(?:CR|LP|LV|LPstar|BD|BDstar|3C|3Cstar|3Cn)_")


# --------------------------------------------------------------------------- #
# where the orbitals are
# --------------------------------------------------------------------------- #
def _first(folder: Path, names) -> Path | None:
    return next((folder / n for n in names if (folder / n).exists()), None)


def source_in(folder: Path) -> dict:
    """What this conformer folder offers: ready cubes, ORCA's JSON wavefunction,
    a Molden file, or none; and, apart from those, whether its NBOs are there."""
    folder = Path(folder)
    nbo = _first(folder, NBO_JSON_NAMES)
    out = {"kind": None, "nbo": nbo}
    cubes = {}
    for p in sorted(folder.glob("*.cube")):
        m = CUBE_RE.search(p.name)
        if m:
            cubes.setdefault(m.group(1).lower(), p)
    if {"homo", "lumo"} & set(cubes):
        return {**out, "kind": "cube", "cubes": cubes}
    p = _first(folder, ORCA_JSON_NAMES)
    if p:
        return {**out, "kind": "orca_json", "path": p}
    p = _first(folder, MOLDEN_NAMES)
    if p:
        return {**out, "kind": "molden", "path": p}
    for p in sorted(folder.glob("*.molden*")):
        if "[MO]" in p.read_text(encoding="utf-8", errors="replace"):
            return {**out, "kind": "molden", "path": p}
    return out


def missing_note(folder: Path) -> str:
    return (f"This conformer's folder ({Path(folder).name}) holds no wavefunction "
            "- no singlepoint.json, no Molden file and no HOMO/LUMO cube - so the "
            "orbitals cannot be drawn; the descriptor table keeps only their "
            "energies. The pipeline's single point writes singlepoint.json next "
            "to singlepoint.gbw on the cluster: copy it into this folder.")


def nbo_missing_note(folder: Path) -> str:
    return (f"This conformer's folder ({Path(folder).name}) has no "
            "singlepoint_nbo.json, so the NBO cannot be drawn. On the cluster, in "
            "the conformer folder: `cp singlepoint.nbo singlepoint_nbo.gbw && "
            "orca_2json singlepoint_nbo.gbw` (module orca/6.1.0), then copy "
            "singlepoint_nbo.json here.")


# --------------------------------------------------------------------------- #
# Molden
# --------------------------------------------------------------------------- #
def _num(tok) -> float:
    if not isinstance(tok, str):
        return float(tok)
    return float(tok.replace("D", "E").replace("d", "e"))


def parse_molden(text: str) -> dict:
    """Atoms (bohr), shells and MOs of a Molden file. Raises ValueError."""
    lines = text.splitlines()
    sections: dict[str, tuple[int, str]] = {}
    for i, ln in enumerate(lines):
        m = re.match(r"\s*\[([^\]]+)\](.*)", ln)
        if m:
            sections[m.group(1).strip().lower()] = (i, m.group(2).strip())
    if "atoms" not in sections or "gto" not in sections or "mo" not in sections:
        raise ValueError("not a Molden file with [Atoms], [GTO] and [MO] sections")
    flags = set(sections)
    spherical = {2: bool(flags & {"5d", "5d7f", "5d10f"}),
                 3: bool(flags & {"5d7f", "7f"}),
                 4: "9g" in flags}

    def body(name):
        start = sections[name][0] + 1
        out = []
        for ln in lines[start:]:
            if re.match(r"\s*\[", ln):
                break
            out.append(ln)
        return out

    unit = sections["atoms"][1].lower()
    scale = 1.0 / ANGSTROM_PER_BOHR if unit.startswith("ang") else 1.0
    atoms = []
    for ln in body("atoms"):
        t = ln.split()
        if len(t) >= 6:
            atoms.append({"el": t[0], "z": int(t[2]),
                          "xyz": np.array([_num(x) for x in t[3:6]]) * scale})

    shells, it = [], iter(body("gto"))
    atom = None
    for ln in it:
        t = ln.split()
        if not t:
            continue
        if len(t) == 2 and t[0].isdigit():
            atom = int(t[0]) - 1
            continue
        if t[0].lower() in SHELL_L and atom is not None:
            l, n = SHELL_L[t[0].lower()], int(t[1])
            prim = [next(it).split() for _ in range(n)]
            shells.append({"atom": atom, "l": l,
                           "exp": np.array([_num(p[0]) for p in prim]),
                           "coef": np.array([_num(p[1]) for p in prim])})
        elif t[0].lower() == "sp":
            raise ValueError("SP shells are not supported")

    mos, cur = [], None
    for ln in body("mo"):
        t = ln.strip()
        if not t:
            continue
        if "=" in t:
            k, v = [x.strip() for x in t.split("=", 1)]
            if k.lower() == "sym" or cur is None or cur.get("coef"):
                cur = {"coef": {}}
                mos.append(cur)
            cur[k.lower()] = v
        else:
            i, c = t.split()[:2]
            cur["coef"][int(i) - 1] = _num(c)
    return {"atoms": atoms, "shells": shells, "spherical": spherical, "mos": mos}


# --------------------------------------------------------------------------- #
# ORCA JSON (orca_2json, or `jsongbwfile true` in a %output block)
# --------------------------------------------------------------------------- #
# ORCA orders a p shell z, x, y; this module builds x, y, z. Position k of the
# reordered shell takes ORCA component ORCA_P_ORDER[k].
ORCA_P_ORDER = (1, 2, 0)
# The component names ORCA writes in `OrbitalLabels`, in its own order. The d
# order (m = 0, +1, -1, +2, -2) is the one `_angular` builds, so only p moves.
ORCA_COMPONENTS = {0: ("s",), 1: ("pz", "px", "py"),
                   2: ("dz2", "dxz", "dyz", "dx2y2", "dxy"),
                   3: ("f0", "f+1", "f-1", "f+2", "f-2", "f+3", "f-3")}


def parse_orca_json(data: dict) -> dict:
    """Atoms (bohr), shells and MOs of ORCA's JSON wavefunction, with the MO
    coefficients reordered into the AO order `_basis` builds. ORCA's basis is
    always spherical from d up. An unrestricted file lists the alpha orbitals,
    then the beta ones. Raises ValueError."""
    try:
        mol = data["Molecule"]
        mo_block = mol["MolecularOrbitals"]
        raw_mos = mo_block["MOs"]
        labels = mo_block.get("OrbitalLabels") or []
        unit = str(mol.get("CoordinateUnits", "Bohrs")).lower()
    except (KeyError, TypeError) as exc:
        raise ValueError(f"not an ORCA JSON wavefunction (no {exc})") from None
    scale = 1.0 / ANGSTROM_PER_BOHR if unit.startswith("ang") else 1.0
    atoms, shells, perm = [], [], []
    for i, a in enumerate(mol["Atoms"]):
        atoms.append({"el": a["ElementLabel"], "z": int(a["ElementNumber"]),
                      "xyz": np.array(a["Coords"], dtype=float) * scale})
        for sh in a.get("Basis") or []:
            kind = str(sh["Shell"]).lower()
            if kind not in SHELL_L:
                raise ValueError(f"shell type '{sh['Shell']}' is not supported")
            l, start = SHELL_L[kind], len(perm)
            n = 2 * l + 1
            if l in ORCA_COMPONENTS and len(labels) >= start + n:
                got = tuple(labels[start + k].split()[-1].lstrip("0123456789")
                            for k in range(n))
                if got != ORCA_COMPONENTS[l]:
                    raise ValueError(
                        f"atom {i} {kind} shell: components {got}, expected "
                        f"ORCA's {ORCA_COMPONENTS[l]}")
            perm += [start + k for k in (ORCA_P_ORDER if l == 1 else range(n))]
            shells.append({"atom": i, "l": l,
                           "exp": np.array(sh["Exponents"], dtype=float),
                           "coef": np.array(sh["Coefficients"], dtype=float)})
    nbf = len(perm)
    # A subset file (orca_descriptors' orbital_subset: the frontier window and the
    # NBOs its columns name) keeps each orbital's position in the full list as
    # `Index` - alpha 0..nbf-1, then beta - so NBO i is still found as orbital i.
    subset = bool(mo_block.get("Subset"))
    if not raw_mos or (not subset and len(raw_mos) % nbf):
        raise ValueError(f"{len(raw_mos)} orbitals for {nbf} basis functions")
    if subset and int(mo_block.get("NBasisFunctions", nbf)) != nbf:
        raise ValueError(f"subset file written for {mo_block.get('NBasisFunctions')} "
                         f"basis functions, the basis here has {nbf}")
    perm = np.array(perm)
    mos = []
    for k, m in enumerate(raw_mos):
        c = np.asarray(m["MOCoefficients"], dtype=float)
        if len(c) != nbf:
            raise ValueError(f"orbital {k} has {len(c)} coefficients for "
                             f"{nbf} basis functions")
        pos = int(m["Index"]) if subset else k
        mos.append({"coef": c[perm], "ene": float(m.get("OrbitalEnergy", math.nan)),
                    "occup": float(m.get("Occupancy", 0.0)),
                    "spin": "Alpha" if pos < nbf else "Beta", "index": pos % nbf})
    return {"atoms": atoms, "shells": shells,
            "spherical": {2: True, 3: True, 4: True}, "mos": mos, "nbf": nbf}


# --------------------------------------------------------------------------- #
# angular functions, normalised by construction
# --------------------------------------------------------------------------- #
def _dfact(n: int) -> int:
    return 1 if n <= 0 else n * _dfact(n - 2)


def _cart_order(l: int) -> list[tuple[int, int, int]]:
    """Molden's Cartesian ordering."""
    return {0: [(0, 0, 0)],
            1: [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
            2: [(2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)],
            3: [(3, 0, 0), (0, 3, 0), (0, 0, 3), (1, 2, 0), (2, 1, 0), (2, 0, 1),
                (1, 0, 2), (0, 1, 2), (0, 2, 1), (1, 1, 1)],
            4: [(4, 0, 0), (0, 4, 0), (0, 0, 4), (3, 1, 0), (3, 0, 1), (1, 3, 0),
                (0, 3, 1), (1, 0, 3), (0, 1, 3), (2, 2, 0), (2, 0, 2), (0, 2, 2),
                (2, 1, 1), (1, 2, 1), (1, 1, 2)]}[l]


def _gauss_moment(poly: dict) -> float:
    """Integral of poly(x,y,z)^2 * exp(-r^2), poly as {(a,b,c): coef}."""
    tot = 0.0
    items = list(poly.items())
    for (a1, b1, c1), u in items:
        for (a2, b2, c2), v in items:
            a, b, c = a1 + a2, b1 + b2, c1 + c2
            if a % 2 or b % 2 or c % 2:
                continue
            tot += u * v * math.prod(_dfact(k - 1) * math.sqrt(math.pi) / 2 ** (k // 2)
                                     for k in (a, b, c))
    return tot


def _normalised(poly: dict, l: int) -> dict:
    """Scale an angular polynomial to the norm of x^l, so every component of a
    shell carries the same radial normalisation."""
    ref = _gauss_moment({(l, 0, 0): 1.0})
    f = math.sqrt(ref / _gauss_moment(poly))
    return {k: v * f for k, v in poly.items()}


def _solid_harmonic(l: int, m: int) -> dict:
    """Real regular solid harmonic as a Cartesian polynomial (Helgaker 6.4.47)."""
    am = abs(m)
    vm = 0.0 if m >= 0 else 0.5
    poly: dict = {}
    for t in range((l - am) // 2 + 1):
        for u in range(t + 1):
            v = vm
            while v <= math.floor(am / 2 - vm) + vm + 1e-9:
                c = ((-1) ** (t + v - vm) * 0.25 ** t * math.comb(l, t)
                     * math.comb(l - t, am + t) * math.comb(t, u)
                     * math.comb(am, int(round(2 * v))))
                key = (int(round(2 * t + am - 2 * (u + v))), int(round(2 * (u + v))),
                       l - 2 * t - am)
                poly[key] = poly.get(key, 0.0) + c
                v += 1
    return {k: c for k, c in poly.items() if abs(c) > 1e-14}


def _angular(l: int, spherical: bool) -> list[dict]:
    if not spherical or l < 2:
        return [_normalised({k: 1.0}, l) for k in _cart_order(l)]
    order = [0]
    for m in range(1, l + 1):
        order += [m, -m]                       # 0, +1, -1, +2, -2, ...
    return [_normalised(_solid_harmonic(l, m), l) for m in order]


# ORCA writes the m = +-3 f and the m = +-3, +-4 g functions with the opposite
# sign to the Molden convention (the same correction IOData applies).
ORCA_SIGN_FIX = {3: (5, 6), 4: (5, 6, 7, 8)}


def _basis(parsed: dict, orca_fix: bool, raw_primitives: bool = False):
    """[(atom, l, exps, coefs, [angular polys])] with contractions normalised.

    `raw_primitives`: the contraction coefficients multiply exp(-a r^2) as it
    stands rather than a normalised primitive. The Molden format says the
    latter; xtb 6.7 writes the former - every one of its 59 orbitals on a BnCl
    conformer is orthonormal to 1e-5 read that way and off by up to 1.56 read
    the documented way.
    """
    out = []
    for sh in parsed["shells"]:
        l = sh["l"]
        a, c = sh["exp"], sh["coef"].astype(float)
        n = (2 * a / math.pi) ** 0.75 * (4 * a) ** (l / 2) / math.sqrt(_dfact(2 * l - 1))
        cn = c if raw_primitives else c * n
        s = np.sum(np.outer(cn, cn) * _dfact(2 * l - 1) * math.pi ** 1.5
                   / (2 ** l * np.add.outer(a, a) ** (l + 1.5)))
        cn = cn / math.sqrt(s)
        sph = parsed["spherical"].get(l, False)
        ang = _angular(l, sph)
        if orca_fix and sph and l in ORCA_SIGN_FIX:
            ang = [{k: -v for k, v in p.items()} if i in ORCA_SIGN_FIX[l] else p
                   for i, p in enumerate(ang)]
        out.append((sh["atom"], l, a, cn, ang))
    return out


def _overlap_1d(i: int, j: int, xpa: float, xpb: float, p: float) -> float:
    """Obara-Saika: integral of (x-A)^i (x-B)^j exp(-p (x-P)^2) dx."""
    S = np.zeros((i + 1, j + 1))
    S[0, 0] = math.sqrt(math.pi / p)
    for a in range(i + 1):
        for b in range(j + 1):
            if a == 0 and b == 0:
                continue
            if a > 0:
                v = xpa * S[a - 1, b]
                if a > 1:
                    v += (a - 1) / (2 * p) * S[a - 2, b]
                if b > 0:
                    v += b / (2 * p) * S[a - 1, b - 1]
            else:
                v = xpb * S[a, b - 1]
                if b > 1:
                    v += (b - 1) / (2 * p) * S[a, b - 2]
            S[a, b] = v
    return S[i, j]


def overlap_matrix(parsed: dict, basis) -> np.ndarray:
    """Analytic AO overlap matrix, in the order the MO coefficients use."""
    funcs = []
    for atom, l, a, cn, ang in basis:
        for poly in ang:
            funcs.append((parsed["atoms"][atom]["xyz"], a, cn, poly))
    n = len(funcs)
    S = np.zeros((n, n))
    for u in range(n):
        A, aa, ca, pa = funcs[u]
        for v in range(u, n):
            B, bb, cb, pb = funcs[v]
            ab2 = float(np.dot(A - B, A - B))
            tot = 0.0
            for x, ci in zip(aa, ca):
                for y, cj in zip(bb, cb):
                    p = x + y
                    P = (x * A + y * B) / p
                    pre = ci * cj * math.exp(-x * y / p * ab2)
                    for (i1, j1, k1), w1 in pa.items():
                        for (i2, j2, k2), w2 in pb.items():
                            tot += pre * w1 * w2 * (
                                _overlap_1d(i1, i2, P[0] - A[0], P[0] - B[0], p)
                                * _overlap_1d(j1, j2, P[1] - A[1], P[1] - B[1], p)
                                * _overlap_1d(k1, k2, P[2] - A[2], P[2] - B[2], p))
            S[u, v] = S[v, u] = tot
    return S


def _evaluate(parsed: dict, basis, coef_sets: list[np.ndarray], pts: np.ndarray,
              chunk: int = 60000) -> list[np.ndarray]:
    """Each MO's value at every point (bohr)."""
    vals = [np.zeros(len(pts)) for _ in coef_sets]
    centres = [a["xyz"] for a in parsed["atoms"]]
    for s0 in range(0, len(pts), chunk):
        p = pts[s0:s0 + chunk]
        idx = 0
        for atom, l, a, cn, ang in basis:
            d = p - centres[atom]
            r2 = np.einsum("ij,ij->i", d, d)
            rad = np.exp(-np.outer(r2, a)) @ cn
            for poly in ang:
                f = np.zeros(len(p))
                for (i, j, k), w in poly.items():
                    f += w * d[:, 0] ** i * d[:, 1] ** j * d[:, 2] ** k
                f *= rad
                for v, cs in zip(vals, coef_sets):
                    if idx < len(cs) and cs[idx]:
                        v[s0:s0 + chunk] += cs[idx] * f
                idx += 1
    return vals


def _frontier(parsed: dict) -> dict:
    """HOMO and LUMO of the alpha (or restricted) set, by energy."""
    mos = [m for m in parsed["mos"]
           if (m.get("spin") or "alpha").lower().startswith("alpha")]
    mos = sorted(mos, key=lambda m: _num(m.get("ene", "0")))
    occ = [m for m in mos if _num(m.get("occup", "0")) > 0.5]
    vir = [m for m in mos if _num(m.get("occup", "0")) <= 0.5]
    out = {}
    if occ:
        out["homo"] = occ[-1]
    if vir:
        out["lumo"] = vir[0]
    return out


def _cube_text(parsed, origin, n, step, values, title) -> str:
    head = [title, "generated by NN_workflow orbitals.py",
            f"{len(parsed['atoms']):5d} {origin[0]:12.6f} {origin[1]:12.6f} {origin[2]:12.6f}"]
    for k in range(3):
        v = [0.0, 0.0, 0.0]
        v[k] = step
        head.append(f"{n[k]:5d} {v[0]:12.6f} {v[1]:12.6f} {v[2]:12.6f}")
    for a in parsed["atoms"]:
        x, y, z = a["xyz"]
        head.append(f"{a['z']:5d} {float(a['z']):12.6f} {x:12.6f} {y:12.6f} {z:12.6f}")
    body = []
    grid = values.reshape(n)
    for i in range(n[0]):
        for j in range(n[1]):
            row = grid[i, j]
            for s in range(0, n[2], 6):
                body.append(" ".join(f"{x:10.3E}" for x in row[s:s + 6]))
    return "\n".join(head + body) + "\n"


def _grid(parsed: dict):
    """A box around the molecule: its origin, point counts and every point."""
    xyz = np.array([a["xyz"] for a in parsed["atoms"]])
    lo, hi = xyz.min(0) - GRID_PADDING_BOHR, xyz.max(0) + GRID_PADDING_BOHR
    n = np.ceil((hi - lo) / GRID_SPACING_BOHR).astype(int) + 1
    axes = [lo[k] + GRID_SPACING_BOHR * np.arange(n[k]) for k in range(3)]
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    return lo, n, np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])


def _sign_vector(parsed: dict) -> np.ndarray:
    """+1/-1 per basis function: -1 where ORCA's f/g sign fix flips it."""
    out = []
    for sh in parsed["shells"]:
        l = sh["l"]
        sph = parsed["spherical"].get(l, False)
        n = 2 * l + 1 if (sph or l < 2) else len(_cart_order(l))
        flip = ORCA_SIGN_FIX.get(l, ()) if sph else ()
        out += [-1.0 if k in flip else 1.0 for k in range(n)]
    return np.array(out)


def _checked_cubes(parsed: dict, picks: list[dict], others: list[np.ndarray],
                   conventions, what: str) -> dict:
    """Cubes of `picks` ({key, coef, energy, title}), drawn only once the basis
    as built makes them - together with `others`, more orbitals of the same
    orthonormal set - orthonormal under the analytic overlap matrix.

    EVERY convention is scored and the best one is used, not the first that
    clears the tolerance: on a Ni conformer with f functions on every heavy
    atom, ORCA's JSON read without the f sign fix is off by 1.7e-3 - inside the
    tolerance for HOMO and LUMO alone - and with it by 4e-9. The sign fix only
    flips basis functions, so S is built once per primitive convention."""
    keys = [p["key"] for p in picks]
    C = np.array([p["coef"] for p in picks] + list(others))
    attempts, signs, cache = [], _sign_vector(parsed), {}
    for fix, raw in conventions:
        if raw not in cache:
            cache[raw] = overlap_matrix(parsed, _basis(parsed, False, raw))
        S = cache[raw] * np.outer(signs, signs) if fix else cache[raw]
        if S.shape[0] != C.shape[1]:
            raise ValueError(f"the basis has {S.shape[0]} functions but the "
                             f"orbitals have {C.shape[1]} coefficients")
        M = C @ S @ C.T
        norms = np.diag(M)
        off = float(np.max(np.abs(M - np.diag(norms)))) if len(C) > 1 else 0.0
        err = max(float(np.max(np.abs(norms - 1))), off)
        attempts.append({"orca_sign_fix": fix, "raw_primitives": raw,
                         "norms": {k: float(x) for k, x in zip(keys, norms)},
                         "n_checked": int(len(C)), "max_overlap": off,
                         "error": err,
                         "passed": (err < NORM_TOLERANCE
                                    and off < OVERLAP_TOLERANCE)})
    best = min(attempts, key=lambda a: a["error"])
    if best["passed"]:
        basis = _basis(parsed, best["orca_sign_fix"], best["raw_primitives"])
        lo, n, pts = _grid(parsed)
        vals = _evaluate(parsed, basis, [p["coef"] for p in picks], pts)
        return {"ok": True, "check": best, "attempts": attempts,
                "orbitals": {p["key"]: {
                    "energy_hartree": p["energy"], "label": p.get("label"),
                    "cube": _cube_text(parsed, lo, n, GRID_SPACING_BOHR, v,
                                       p["title"])}
                    for p, v in zip(picks, vals)}}
    return {"ok": False, "attempts": attempts, "reason": (
        f"The orbitals in {what} fail the check that keeps a wrong convention "
        "from being drawn (with the analytic overlap matrix, each must have "
        "norm 1 and be orthogonal to the others checked): "
        + "; ".join(f"{'with' if a['orca_sign_fix'] else 'without'} ORCA's sign "
                    f"fix, {'raw' if a['raw_primitives'] else 'normalised'} "
                    f"primitives, norms {', '.join(f'{k} {v:.3f}' for k, v in a['norms'].items())}"
                    f", largest overlap {a['max_overlap']:.3f}" for a in attempts)
        + ". Nothing is drawn rather than a surface that may be wrong.")}


def _conventions(parsed: dict, orca: bool):
    """(ORCA sign fix, raw primitives) pairs to try. The sign fix only means
    something where spherical f or g shells exist."""
    has_fg = any(parsed["spherical"].get(l) and any(s["l"] == l for s in parsed["shells"])
                 for l in ORCA_SIGN_FIX)
    return [(fix, raw) for fix in ((False, True) if (orca and has_fg) else (False,))
            for raw in (False, True)]


@lru_cache(maxsize=32)
def _from_molden(path: str, mtime: float) -> dict:
    parsed = parse_molden(Path(path).read_text(encoding="utf-8", errors="replace"))
    fr = _frontier(parsed)
    if not fr:
        raise ValueError("the Molden file has no occupied or virtual orbitals")
    nbf = 1 + max(max(m["coef"]) for m in parsed["mos"] if m["coef"])
    picks = [{"key": k, "energy": _num(fr[k].get("ene", "nan")),
              "title": f"{k.upper()} of {Path(path).name}",
              "coef": np.array([fr[k]["coef"].get(i, 0.0) for i in range(nbf)])}
             for k in ("homo", "lumo") if k in fr]
    return _checked_cubes(parsed, picks, [], _conventions(parsed, True),
                          "this Molden file")


@lru_cache(maxsize=8)
def _orca_json(path: str, mtime: float) -> dict:
    import json
    return parse_orca_json(json.loads(Path(path).read_text(encoding="utf-8")))


@lru_cache(maxsize=32)
def _frontier_from_orca_json(path: str, mtime: float) -> dict:
    parsed = _orca_json(path, mtime)
    fr = _frontier(parsed)
    if not fr:
        raise ValueError("the file has no occupied or virtual orbitals")
    picks = [{"key": k, "energy": float(fr[k]["ene"]), "coef": fr[k]["coef"],
              "title": f"{k.upper()} of {Path(path).name}"}
             for k in ("homo", "lumo") if k in fr]
    # Four more occupied orbitals join the check: the frontier pair alone can
    # carry too little f character to tell the conventions apart.
    occ = sorted((m for m in parsed["mos"] if m["spin"] == "Alpha"
                  and m["occup"] > 0.5), key=lambda m: m["ene"])
    others = [m["coef"] for m in occ[-5:-1]]
    return _checked_cubes(parsed, picks, others, _conventions(parsed, True),
                          Path(path).name)


def frontier(folder: Path) -> dict:
    """HOMO and LUMO cubes for one conformer folder, or the reason there are none."""
    src = source_in(folder)
    if src["kind"] == "cube":
        return {"ok": True, "source": "cube files in the conformer folder",
                "orbitals": {k: {"cube": p.read_text(encoding="utf-8"),
                                 "energy_hartree": None, "file": p.name}
                             for k, p in src["cubes"].items()}}
    if src["kind"] in ("orca_json", "molden"):
        p = src["path"]
        fn = _frontier_from_orca_json if src["kind"] == "orca_json" else _from_molden
        try:
            out = dict(fn(str(p), p.stat().st_mtime))
        except (ValueError, KeyError, TypeError) as exc:
            return {"ok": False, "reason": f"{p.name} could not be read: {exc}."}
        out["source"] = f"evaluated from {p.name}"
        return out
    return {"ok": False, "reason": missing_note(folder)}


# --------------------------------------------------------------------------- #
# natural bond orbitals
# --------------------------------------------------------------------------- #
def nbo_table(folder: Path) -> list[dict]:
    """The first NBO block's `natural_bond_orbitals` of the conformer's
    `orca_condensed.json` (the single point's, alpha set for an open shell -
    the one orca_descriptors names its columns from), as dicts."""
    import json
    p = Path(folder) / CONDENSED_NAME
    if not p.exists():
        raise ValueError(f"the folder has no {CONDENSED_NAME}")
    blocks = (json.loads(p.read_text(encoding="utf-8")).get("nbo") or {}).get("blocks") or []
    if not blocks:
        raise ValueError(f"{CONDENSED_NAME} holds no NBO block")
    t = (blocks[0].get("results") or {}).get("natural_bond_orbitals") or {}
    rows = ([dict(zip(t["columns"], r)) for r in t["rows"]]
            if isinstance(t, dict) and "columns" in t else list(t))
    # An open shell stores both spin sets, numbered 1..N each; the columns are
    # named from the alpha set (orca_descriptors' `spin: alpha` default), and
    # the alpha NBOs are the first half of singlepoint_nbo.json.
    if any(r.get("spin") for r in rows):
        rows = [r for r in rows if str(r.get("spin")).lower() == "alpha"]
    return rows


def pick_nbo(rows: list[dict], column: str, site_atoms: list[dict]) -> dict:
    """The NBO a `nbo_<rank>_<atoms>_<field>` column of THIS conformer is about.

    The rank counts from the highest NBO number whose occupancy is at least
    0.1, as orca_descriptors counts it; the atoms are the column's labels,
    resolved to this conformer's atoms by the numbering table (`site_atoms`,
    0-based). A merged `hm` / `lp` column names no rank, so it is the one NBO on
    those atoms below (above) that line. Returns {"row": ...} or {"reason": ...}.
    """
    m = NBO_COLUMN_RE.match(column)
    if not m:
        return {"reason": f"'{column}' does not name a natural bond orbital."}
    index = {s["label"]: s["index"] for s in site_atoms or []}
    labels = m["atoms"].split("_")
    missing = [x for x in labels if x not in index]
    if missing:
        return {"reason": ("Which atom " + ", ".join(missing) + " is in this "
                           "conformer is not known, so its NBO cannot be found.")}
    atoms = [index[x] + 1 for x in labels]          # condensed atoms are 1-based
    occupied = [r["nbo_num"] for r in rows if r.get("nbo_num") is not None
                and (r.get("occupancy") or 0.0) >= HOMO_NBO_OCCUPANCY]
    if not occupied:
        return {"reason": "No NBO of this conformer is occupied."}
    top = max(occupied)
    rank = m["rank"]
    by_num = {r["nbo_num"]: r for r in rows if r.get("nbo_num") is not None}
    on_atoms = lambda r: list(r.get("atoms") or []) == atoms

    def token(n):
        return "homo" if n == top else (f"hm{top - n}" if n < top else f"lp{n - top}")

    def where_they_are() -> str:
        """Where this conformer's NBOs on these atoms actually sit, in either
        atom order - orca_descriptors names a pair in the order NBO lists it."""
        same = sorted((r for r in by_num.values()
                       if sorted(r.get("atoms") or []) == sorted(atoms)),
                      key=lambda r: r["nbo_num"])
        if not same:
            return ""
        return (" Its NBOs on these atoms are " + ", ".join(
            f"{r['nbo_num']} {r.get('nbo_type')} ({token(r['nbo_num'])}"
            + ("" if on_atoms(r) else ", atoms listed the other way") + ")"
            for r in same) + ".")
    if rank == "homo" or rank[2:]:
        num = top if rank == "homo" else top + (-1 if rank.startswith("hm") else 1) * int(rank[2:])
        row = by_num.get(num)
        if row is None or not on_atoms(row):
            return {"reason": (
                f"NBO {num} of this conformer ({rank} counted from the highest "
                f"occupied, {top}) is not on {'-'.join(labels)}, so this "
                f"conformer has no value for '{column}'." + where_they_are())}
        return {"row": row, "rank_from": top}
    below = rank == "hm"
    hits = sorted((r for r in by_num.values() if on_atoms(r)
                   and (r["nbo_num"] < top if below else r["nbo_num"] > top)),
                  key=lambda r: r["nbo_num"])
    dup = int(m["dup"]) if m["dup"] else 1
    if len(hits) == 1 or (m["dup"] and len(hits) >= dup):
        return {"row": hits[dup - 1 if m["dup"] else 0], "rank_from": top}
    where = "below" if below else "above"
    if not hits:
        return {"reason": (f"This conformer has no NBO on {'-'.join(labels)} "
                           f"{where} the highest occupied one ({top})."
                           + where_they_are())}
    return {"reason": (
        f"This conformer has {len(hits)} NBOs on {'-'.join(labels)} {where} the "
        f"highest occupied one (numbers {', '.join(str(r['nbo_num']) for r in hits)}), "
        f"and '{column}' does not say which.")}


@lru_cache(maxsize=32)
def _nbo_cube(path: str, mtime: float, num: int, energy: float, title: str,
              label: str, spin: str | None = None) -> dict:
    parsed = _orca_json(path, mtime)
    # alpha NBOs first, then beta, each numbered 1..N (unrestricted runs)
    want = "Beta" if str(spin).lower() == "beta" else "Alpha"
    by_index = {mo["index"]: mo for mo in parsed["mos"] if mo["spin"] == want}
    if num - 1 not in by_index:
        raise ValueError(f"it holds {len(by_index)} {want.lower()} orbitals and "
                         f"NBO {num} is not one of them")
    target = by_index[num - 1]
    if abs(target["ene"] - energy) > 1e-3:
        return {"ok": False, "reason": (
            f"Orbital {num} of {Path(path).name} has energy {target['ene']:.5f} "
            f"Eh but NBO {num} of orca_condensed.json has {energy:.5f}: the two "
            f"files are not from the same NBO run, so nothing is drawn.")}
    others = [by_index[k]["coef"] for k in (num - 2, num) if k in by_index]
    return _checked_cubes(parsed, [{"key": "nbo", "coef": target["coef"],
                                    "energy": energy, "title": title,
                                    "label": label}],
                          others, _conventions(parsed, True), Path(path).name)


# NBO's own type codes, in words.
NBO_TYPES = {"CR": "core orbital", "LP": "lone pair", "LV": "lone vacancy",
             "BD": "bond", "BD*": "antibond", "3C": "three-centre bond",
             "3C*": "three-centre antibond", "3Cn": "three-centre nonbond",
             "RY": "Rydberg orbital", "RY*": "Rydberg orbital"}


def is_nbo_column(column: str) -> bool:
    """A rank-named (`nbo_hm2_C1_Cl_energy`) or chemically named
    (`nbo_LP_p_Cl_energy_mean`, `nbo_e2_LP_p_Cl_to_BDstar_sigma_C1_C2`) NBO column."""
    return bool(NBO_COLUMN_RE.match(column) or CHEMICAL_NBO_RE.match(column))


def _key_index(folder: Path) -> dict | None:
    import json
    p = Path(folder) / NBO_KEYS_NAME
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _stem_of(keys: dict, text: str) -> str | None:
    """The longest recorded key that `text` is, or starts with followed by `_`."""
    hits = [k for k in keys if text == k or text.startswith(k + "_")]
    return max(hits, key=len) if hits else None


def chemical_nbo_identity(folder: Path, column: str) -> dict:
    """Which NBO a chemically named column is about on this conformer, from the
    pipeline's `nbo_keys.json`: {"row", "label", "kind", "spin", "of"} or {"reason"}.

    A key can stand for several NBOs (Cl's two p lone pairs, `n` > 1); the one
    drawn follows the column's statistic - the lowest-energy member for an
    `_energy_min`, the highest for `_energy_max`, likewise for occupancy, else
    the first - and the label says which of how many. An E2 column draws its
    donor."""
    idx = _key_index(folder)
    if idx is None:
        return {"reason": (f"This conformer's folder ({Path(folder).name}) has no "
                           f"{NBO_KEYS_NAME}, which orca_descriptors writes beside "
                           "each conformer when it extracts chemically named NBO "
                           "columns; without it the column cannot be matched to an "
                           "orbital. Re-run the extraction with a current "
                           "orca_descriptors.")}
    keys = idx.get("keys") or {}
    body = column[len("nbo_"):]
    role = None
    if body.startswith("e2_") and "_to_" in body:
        donor, _, acceptor = body[len("e2_"):].partition("_to_")
        spin = next((s for s in ("_alpha", "_beta") if acceptor.endswith(s)), "")
        acceptor = acceptor[: len(acceptor) - len(spin)]
        stem, field = _stem_of(keys, donor + spin), ""
        role = f"donor of the E(2) to {acceptor}"
    else:
        stem = _stem_of(keys, body)
        field = body[len(stem) + 1:] if stem else ""
    if not stem:
        return {"reason": (f"This conformer has no NBO under '{column}' "
                           "(the key is absent here, e.g. a lone pair NBO's Lewis "
                           "structure did not form in this conformer).")}
    members = keys[stem]
    pick = members[0]
    for stat, choose in (("_min", min), ("_max", max)):
        for f in ("energy", "occupancy"):
            if field == f + stat:
                pick = choose(members, key=lambda m: float(m.get(f) or 0.0))
    kind = NBO_TYPES.get(str(pick.get("type")), "orbital")
    spin = pick.get("spin")
    of = f", {members.index(pick) + 1} of {len(members)}" if len(members) > 1 else ""
    label = (f"NBO {pick['nbo_num']}{' ' + spin if spin else ''}: {pick.get('type')} "
             f"({kind}) {stem}{of}, occupancy {float(pick.get('occupancy') or 0):.3f}"
             + (f" - {role}" if role else ""))
    row = {"nbo_num": pick["nbo_num"], "nbo_type": pick.get("type"),
           "energy": pick.get("energy"), "occupancy": pick.get("occupancy")}
    return {"row": row, "label": label, "kind": kind, "spin": spin,
            "rank_from": None, "of": len(members)}


def nbo_identity(folder: Path, column: str, site_atoms: list[dict]) -> dict:
    """Which NBO one `nbo_*` column is about on this conformer, from
    `orca_condensed.json` alone (no wavefunction needed): {"row", "label",
    "rank_from", "kind"} or {"reason"}."""
    if CHEMICAL_NBO_RE.match(column) and not NBO_COLUMN_RE.match(column):
        return chemical_nbo_identity(folder, column)
    try:
        rows = nbo_table(folder)
    except ValueError as exc:
        return {"reason": f"The NBO table could not be read: {exc}."}
    pick = pick_nbo(rows, column, site_atoms)
    if "reason" in pick:
        return pick
    row = pick["row"]
    atoms = "-".join(NBO_COLUMN_RE.match(column)["atoms"].split("_"))
    kind = NBO_TYPES.get(str(row.get("nbo_type")), "orbital")
    return {**pick, "kind": kind, "label": (
        f"NBO {row['nbo_num']}: {row.get('nbo_type')} ({kind}) {atoms}, "
        f"occupancy {float(row.get('occupancy') or 0):.3f}")}


def nbo(folder: Path, column: str, site_atoms: list[dict]) -> dict:
    """The cube of the NBO one `nbo_*` descriptor column is about, on this
    conformer, or the reason there is none."""
    folder = Path(folder)
    ident = nbo_identity(folder, column, site_atoms)
    if "reason" in ident:
        return {"ok": False, "reason": ident["reason"]}
    row, label = ident["row"], ident["label"]
    src = source_in(folder)["nbo"]
    if src is None:
        return {"ok": False, "reason": nbo_missing_note(folder), "nbo": row}
    try:
        out = dict(_nbo_cube(str(src), src.stat().st_mtime, int(row["nbo_num"]),
                             float(row["energy"]), f"{label} of {src.name}", label,
                             ident.get("spin")))
    except (ValueError, KeyError, TypeError) as exc:
        return {"ok": False, "reason": f"{src.name} could not be read: {exc}."}
    out["source"] = f"evaluated from {src.name}"
    out["nbo"] = {**row, "rank_from": ident["rank_from"], "label": label}
    return out
