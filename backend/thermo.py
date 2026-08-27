"""Enantiomeric excess to differential activation free energy.

    ΔΔG‡ = R·T·ln[(100 + ee) / (100 − ee)]        ee in percent, signed

Why bother: physical descriptors act linearly on an energy, not on a ratio, so
ΔΔG‡ is the target this literature regresses. The catch is that the transform
diverges as |ee| → 100, which is exactly where the interesting ligands sit.

Constants and sign convention follow the BUNNY paper (SI Table S15): positive
corresponds to the enantiomer commonly obtained with an (R,R) ligand, negative
with an (S,S) ligand. Verified against the two tabulated values:

    +71% ee → 1.05 kcal/mol   (paper: 1.04)
    −79% ee → −1.27 kcal/mol  (paper: −1.26)

The convention is not assumed anywhere in this module - it is carried as data
and recorded, because a sign convention that lives only in someone's head is
the single easiest way to destroy an enantioselectivity dataset.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

# R in kcal/(mol·K), because ΔΔG‡ is reported in kcal/mol throughout - that is
# the unit the chemistry is discussed in. The digits are not arbitrary:
#
#     R       = 8.314462618 J/(mol·K)   exact since the 2019 SI redefinition,
#                                       which fixed k_B and N_A
#     1 cal   = 4.184 J                 thermochemical calorie, exact
#     R_KCAL  = 8.314462618 / 4184      = 1.9872042586e-3 kcal/(mol·K)
#
# Written as that division rather than as a transcribed decimal, so the digits
# cannot drift from the two exact constants they come from.
#
# The BUNNY paper truncated R to four significant figures (0.001987), so its own
# `ddg` column runs 1.03e-4 lower in relative terms than ours - at most 1.6e-4
# kcal/mol over the Case Study I range, which is chemically irrelevant but larger
# than a float tolerance. Table S15 quotes ΔΔG‡ to two decimals and so cannot
# distinguish the two constants; `test_ddg_agrees_with_the_papers_own_ddg_column`
# does, by checking that rescaling with their R reconciles the columns exactly.
# M1c's coefficient comparison must allow for this offset.
R_KCAL = 8.314462618 / 4184  # kcal / (mol·K)
DEFAULT_TEMPERATURE_K = 298.15

# |ee| at or above which the transform is refused outright, and the softer
# level at which it is merely flagged.
EE_REFUSE = 100.0
EE_WARN = 99.5


@dataclass
class Convention:
    """How a dataset's ee sign is to be read. Recorded with every run."""

    positive_means: str = "(R,R)"
    negative_means: str = "(S,S)"
    note: str = ("Sign of ee, and therefore of ΔΔG‡, is relative to the ligand "
                 "configuration named here.")

    def dict(self) -> dict:
        return {"positive_means": self.positive_means,
                "negative_means": self.negative_means, "note": self.note}


@dataclass
class Conversion:
    """One converted value, with everything needed to defend it later."""

    ee_percent: float | None
    temperature_k: float
    ddg_kcal: float | None
    uncertainty_kcal: float | None = None
    censored: bool = False
    refused: str | None = None
    notes: list[str] = field(default_factory=list)

    def dict(self) -> dict:
        return {
            "ee_percent": self.ee_percent,
            "temperature_k": self.temperature_k,
            "ddg_kcal": self.ddg_kcal,
            "uncertainty_kcal": self.uncertainty_kcal,
            "censored": self.censored,
            "refused": self.refused,
            "notes": self.notes,
        }


# --------------------------------------------------------------------------- #
# the conversion itself
# --------------------------------------------------------------------------- #
def ee_to_ddg(ee_percent: float, temperature_k: float = DEFAULT_TEMPERATURE_K,
              ee_uncertainty: float | None = None) -> Conversion:
    """Convert a single signed ee (percent) to ΔΔG‡ in kcal/mol.

    `ee_uncertainty` is an absolute uncertainty in percentage points (e.g. 1.0
    for "±1% ee from HPLC"). It is propagated analytically, which is the honest
    way to show what the divergence costs: at 298 K, ±1% ee is ±0.06 kcal/mol
    at 90% ee but ±0.6 kcal/mol at 99% ee.
    """
    c = Conversion(ee_percent=ee_percent, temperature_k=temperature_k,
                   ddg_kcal=None)

    if ee_percent is None or (isinstance(ee_percent, float) and math.isnan(ee_percent)):
        c.refused = "no ee value"
        return c
    if temperature_k is None or temperature_k <= 0:
        c.refused = f"temperature must be positive, got {temperature_k}"
        return c

    ee = float(ee_percent)
    if abs(ee) >= EE_REFUSE:
        c.refused = (
            f"|ee| = {abs(ee):g}% gives an infinite ΔΔG‡. A measurement of "
            f"exactly 100% ee means 'no minor enantiomer detected', which is a "
            f"detection limit rather than a number - record it as the limit "
            f"(e.g. 99.5) or treat it as censored.")
        return c

    if abs(ee) >= EE_WARN:
        c.notes.append(
            f"|ee| = {abs(ee):g}% is close to the ceiling, where ΔΔG‡ is very "
            f"sensitive to the last decimal place. This point will carry "
            f"disproportionate weight in any fit.")

    ratio = (100.0 + ee) / (100.0 - ee)
    c.ddg_kcal = R_KCAL * temperature_k * math.log(ratio)

    if ee_uncertainty is not None and ee_uncertainty > 0:
        c.uncertainty_kcal = ddg_uncertainty(ee, temperature_k, ee_uncertainty)

    return c


def ddg_to_ee(ddg_kcal: float, temperature_k: float = DEFAULT_TEMPERATURE_K) -> float:
    """Inverse transform, for showing predictions back in the units chemists use."""
    z = math.exp(ddg_kcal / (R_KCAL * temperature_k))
    return 100.0 * (z - 1.0) / (z + 1.0)


def ddg_uncertainty(ee_percent: float, temperature_k: float,
                    ee_uncertainty: float) -> float:
    """Propagated uncertainty in ΔΔG‡ from an uncertainty in ee.

        d(ΔΔG‡)/d(ee) = R·T · 2 / (1 − ee²)      with ee as a fraction

    This is the same divergence as the transform itself, and plotting it is the
    clearest way to make the ceiling problem visible rather than a footnote.
    """
    e = float(ee_percent) / 100.0
    de = float(ee_uncertainty) / 100.0
    denom = 1.0 - e * e
    if denom <= 0:
        return float("inf")
    return R_KCAL * temperature_k * (2.0 / denom) * de


# --------------------------------------------------------------------------- #
# censored measurements
# --------------------------------------------------------------------------- #
CENSORED_POLICIES = {
    "exclude": "Drop the row. Loses data but assumes nothing.",
    "limit": "Use the stated limit as the value (>99 becomes 99). Biases ΔΔG‡ "
             "downwards for the best ligands, and the bias is recorded.",
    "flag_only": "Keep the parsed number but mark the row censored, so a "
                 "later censored-regression model can use it properly.",
}
DEFAULT_CENSORED_POLICY = "exclude"


def parse_ee(raw, policy: str = DEFAULT_CENSORED_POLICY) -> tuple[float | None, bool, str | None]:
    """Read one ee cell, which in real spreadsheets is not always a number.

    Returns (value, censored, note). Handles ">99", "<5", "99.5%", "n.d.",
    "nd", "-", blanks, and comma decimal separators.
    """
    if raw is None:
        return None, False, None
    if isinstance(raw, (int, float)):
        if isinstance(raw, float) and math.isnan(raw):
            return None, False, None
        return float(raw), False, None

    s = str(raw).strip().replace("%", "").replace(" ", "")
    if not s or s.lower() in {"nd", "n.d.", "n.d", "na", "n/a", "-", "--", "none"}:
        return None, False, f"{raw!r} is not a measurement"

    censored = False
    if s[0] in "><≥≤":
        censored = True
        s = s[1:].lstrip("=")

    s = s.replace(",", ".")
    try:
        value = float(s)
    except ValueError:
        return None, False, f"could not read {raw!r} as a number"

    if not censored:
        return value, False, None

    if policy == "exclude":
        return None, True, (f"{raw!r} is a detection limit, not a value; "
                            f"excluded under the '{policy}' policy")
    if policy == "limit":
        return value, True, (f"{raw!r} treated as exactly {value:g} under the "
                             f"'{policy}' policy - this understates ΔΔG‡ for "
                             f"the most selective ligands")
    return value, True, f"{raw!r} kept and marked censored under '{policy}'"


# --------------------------------------------------------------------------- #
# whole-column conversion
# --------------------------------------------------------------------------- #
def convert_column(values, temperature_k=DEFAULT_TEMPERATURE_K,
                   ee_uncertainty: float | None = None,
                   censored_policy: str = DEFAULT_CENSORED_POLICY,
                   convention: Convention | None = None) -> dict:
    """Convert a column of ee cells, returning values plus a full audit.

    `temperature_k` may be a single number or one value per row, because
    reactions in one table are not always run at one temperature.
    """
    convention = convention or Convention()
    n = len(values)
    temps = ([float(temperature_k)] * n if not hasattr(temperature_k, "__len__")
             else [float(t) for t in temperature_k])
    if len(temps) != n:
        raise ValueError(f"{len(temps)} temperatures for {n} rows")

    ddg, sigma, censored, refused, notes = [], [], [], [], []
    for i, raw in enumerate(values):
        ee, is_censored, note = parse_ee(raw, censored_policy)
        if note:
            notes.append({"row": i, "message": note})
        censored.append(is_censored)
        if ee is None:
            ddg.append(None)
            sigma.append(None)
            continue
        c = ee_to_ddg(ee, temps[i], ee_uncertainty)
        if c.refused:
            refused.append({"row": i, "ee_percent": ee, "reason": c.refused})
            ddg.append(None)
            sigma.append(None)
            continue
        for m in c.notes:
            notes.append({"row": i, "message": m})
        ddg.append(c.ddg_kcal)
        sigma.append(c.uncertainty_kcal)

    usable = [v for v in ddg if v is not None]
    return {
        "ddg_kcal": ddg,
        "uncertainty_kcal": sigma,
        "censored": censored,
        "refused": refused,
        "notes": notes,
        "temperature_k": temps[0] if len(set(temps)) == 1 else temps,
        "temperature_is_uniform": len(set(temps)) == 1,
        "censored_policy": censored_policy,
        "convention": convention.dict(),
        "n_converted": len(usable),
        "n_unusable": n - len(usable),
        "constants": {"R_kcal_per_mol_K": R_KCAL,
                      "formula": "ddG = R*T*ln((100+ee)/(100-ee))"},
    }


def self_check() -> list[str]:
    """Verify the constants against the two values tabulated in the paper."""
    problems = []
    for ee, expected in ((71.0, 1.04), (-79.0, -1.26)):
        got = ee_to_ddg(ee).ddg_kcal
        if abs(got - expected) > 0.02:
            problems.append(f"ee={ee}: expected ≈{expected}, got {got:.4f}")
    if abs(ddg_to_ee(ee_to_ddg(80.0).ddg_kcal) - 80.0) > 1e-9:
        problems.append("round trip ee → ΔΔG‡ → ee is not identity")
    return problems
