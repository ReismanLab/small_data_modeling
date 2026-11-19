"""HOMO and LUMO of one conformer, as cube files 3Dmol can draw.

The descriptor tables carry orbital ENERGIES (`HOMO_energy`, `LUMO_energy`,
hardness, electrophilicity...); a picture of the orbital needs its coefficients
and basis set, which the condensed `orca_condensed.json` does not keep. Two
sources are read, from the conformer's own folder:

1. **Cube files written by the calculation** (`*homo*.cube`, `*lumo*.cube`),
   e.g. from ORCA's `%plots` block. Exact by construction: shown as they are.
2. **A Molden file** (`singlepoint.molden.input`, `molden.input`, `*.molden`)
   - ORCA's `orca_2mkl <base> -molden`, xtb's `--molden`. The orbital is
   evaluated here on a grid.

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
CUBE_RE = re.compile(r"(homo|lumo)", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# where the orbitals are
# --------------------------------------------------------------------------- #
def source_in(folder: Path) -> dict:
    """What this conformer folder offers: ready cubes, a Molden file, or neither."""
    folder = Path(folder)
    cubes = {}
    for p in sorted(folder.glob("*.cube")):
        m = CUBE_RE.search(p.name)
        if m:
            cubes.setdefault(m.group(1).lower(), p)
    if {"homo", "lumo"} & set(cubes):
        return {"kind": "cube", "cubes": cubes}
    for name in MOLDEN_NAMES:
        if (folder / name).exists():
            return {"kind": "molden", "path": folder / name}
    for p in sorted(folder.glob("*.molden*")):
        if "[MO]" in p.read_text(encoding="utf-8", errors="replace"):
            return {"kind": "molden", "path": p}
    return {"kind": None}


def missing_note(folder: Path) -> str:
    return (f"This conformer's folder ({Path(folder).name}) holds no wavefunction "
            "- no Molden file and no HOMO/LUMO cube - so the orbitals cannot be "
            "drawn; the descriptor table keeps only their energies. Have the "
            "pipeline keep one per conformer: run `orca_2mkl singlepoint -molden` "
            "after the single point (writes singlepoint.molden.input), or add a "
            "%plots block that writes homo.cube and lumo.cube.")


# --------------------------------------------------------------------------- #
# Molden
# --------------------------------------------------------------------------- #
def _num(tok: str) -> float:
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


@lru_cache(maxsize=32)
def _from_molden(path: str, mtime: float) -> dict:
    parsed = parse_molden(Path(path).read_text(encoding="utf-8", errors="replace"))
    fr = _frontier(parsed)
    if not fr:
        raise ValueError("the Molden file has no occupied or virtual orbitals")
    xyz = np.array([a["xyz"] for a in parsed["atoms"]])
    lo, hi = xyz.min(0) - GRID_PADDING_BOHR, xyz.max(0) + GRID_PADDING_BOHR
    n = np.ceil((hi - lo) / GRID_SPACING_BOHR).astype(int) + 1
    axes = [lo[k] + GRID_SPACING_BOHR * np.arange(n[k]) for k in range(3)]
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    nbf = 1 + max(max(m["coef"]) for m in parsed["mos"] if m["coef"])
    keys = [k for k in ("homo", "lumo") if k in fr]
    coefs = [np.array([fr[k]["coef"].get(i, 0.0) for i in range(nbf)]) for k in keys]
    attempts = []
    orca = any(parsed["spherical"].get(l) and any(s["l"] == l for s in parsed["shells"])
               for l in ORCA_SIGN_FIX)
    conventions = [(fix, raw) for fix in ((False, True) if orca else (False,))
                   for raw in (False, True)]
    for fix, raw in conventions:
        basis = _basis(parsed, fix, raw)
        S = overlap_matrix(parsed, basis)
        if S.shape[0] != nbf:
            raise ValueError(f"the basis has {S.shape[0]} functions but the MOs "
                             f"have {nbf} coefficients")
        norms = [float(c @ S @ c) for c in coefs]
        overlap = float(coefs[0] @ S @ coefs[1]) if len(coefs) == 2 else 0.0
        ok = (all(abs(x - 1) < NORM_TOLERANCE for x in norms)
              and abs(overlap) < OVERLAP_TOLERANCE)
        attempts.append({"orca_sign_fix": fix, "raw_primitives": raw,
                         "norms": dict(zip(keys, norms)),
                         "homo_lumo_overlap": overlap, "passed": ok})
        if ok:
            vals = _evaluate(parsed, basis, coefs, pts)
            out = {"ok": True, "check": attempts[-1], "attempts": attempts,
                   "orbitals": {}}
            for k, v in zip(keys, vals):
                out["orbitals"][k] = {
                    "energy_hartree": _num(fr[k].get("ene", "nan")),
                    "cube": _cube_text(parsed, lo, n, GRID_SPACING_BOHR, v,
                                       f"{k.upper()} of {Path(path).name}")}
            return out
    return {"ok": False, "attempts": attempts, "reason": (
        "The orbitals in this Molden file fail the check that keeps a wrong "
        "convention from being drawn (with the analytic overlap matrix, each must "
        "have norm 1 and HOMO and LUMO must be orthogonal): "
        + "; ".join(f"{'with' if a['orca_sign_fix'] else 'without'} ORCA's sign "
                    f"fix, {'raw' if a['raw_primitives'] else 'normalised'} "
                    f"primitives, norms {', '.join(f'{k} {v:.3f}' for k, v in a['norms'].items())}"
                    f", overlap {a['homo_lumo_overlap']:.3f}" for a in attempts)
        + ". Nothing is drawn rather than a surface that may be wrong.")}


def frontier(folder: Path) -> dict:
    """HOMO and LUMO cubes for one conformer folder, or the reason there are none."""
    src = source_in(folder)
    if src["kind"] == "cube":
        return {"ok": True, "source": "cube files in the conformer folder",
                "orbitals": {k: {"cube": p.read_text(encoding="utf-8"),
                                 "energy_hartree": None, "file": p.name}
                             for k, p in src["cubes"].items()}}
    if src["kind"] == "molden":
        p = src["path"]
        try:
            out = dict(_from_molden(str(p), p.stat().st_mtime))
        except ValueError as exc:
            return {"ok": False, "reason": f"{p.name} could not be read: {exc}."}
        out["source"] = f"evaluated from {p.name}"
        return out
    return {"ok": False, "reason": missing_note(folder)}
