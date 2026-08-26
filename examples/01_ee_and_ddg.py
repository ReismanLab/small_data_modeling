# %% [markdown]
# # 1. ee to ΔΔG‡ — check the arithmetic yourself
#
# Everything in this notebook is checkable with a calculator. That is the point:
# the constants and the sign convention come from your own SI Table S15, and if
# they are wrong then every model downstream is wrong in the same direction.
#
# What to look for:
# - do the two tabulated values reproduce?
# - does the uncertainty really explode near the ceiling, or is that a story?
# - does a `>99` cell behave the way you would want it to?

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == "notebooks"
                       else Path.cwd()))

import numpy as np
from backend import thermo

print("formula:", thermo.ee_to_ddg(50).dict()["ee_percent"], "-> see below")
print("R =", thermo.R_KCAL, "kcal/(mol·K)   default T =",
      thermo.DEFAULT_TEMPERATURE_K, "K")

# %% [markdown]
# ## Against SI Table S15
#
# The paper gives L12 at +71% ee → 1.04 kcal/mol and L24 at −79% ee →
# −1.26 kcal/mol. Check by hand:
#
#     ΔΔG‡ = 0.0019872 × 298.15 × ln(171/29) = 1.0507
#
# A disagreement here means the temperature or the gas constant is wrong.

# %%
for ee, published in ((71.0, 1.04), (-79.0, -1.26)):
    got = thermo.ee_to_ddg(ee).ddg_kcal
    print(f"  ee {ee:+6.1f}%  ->  {got:+.4f} kcal/mol   "
          f"(paper {published:+.2f}, difference {abs(got - published):.4f})")

print("\nself_check() reports:", thermo.self_check() or "no problems")

# %% [markdown]
# ## The ceiling
#
# This is the reason I pushed back on modelling ee directly. Watch the
# uncertainty column: a ±1% ee measurement error is worth ±0.06 kcal/mol at 90%
# ee and ±1.19 at 99.5%. Your most selective — most interesting — ligands carry
# the least reliable ΔΔG‡, and they will dominate any least-squares fit.
#
# Ask yourself whether ±1% is even the right analytical uncertainty for your
# HPLC method, and change it below.

# %%
EE_UNCERTAINTY = 1.0        # percentage points; change this to your real value

print(f"{'ee (%)':>8} {'ΔΔG‡':>10} {'± (kcal/mol)':>14} {'as % of value':>14}")
for ee in (0, 25, 50, 71, 80, 90, 95, 99, 99.5, 99.9):
    c = thermo.ee_to_ddg(ee, ee_uncertainty=EE_UNCERTAINTY)
    frac = f"{100 * c.uncertainty_kcal / c.ddg_kcal:.0f}%" if c.ddg_kcal else "—"
    print(f"{ee:>8} {c.ddg_kcal:>10.3f} {c.uncertainty_kcal:>14.3f} {frac:>14}")

# %% [markdown]
# And at exactly 100% ee the transform has no value at all. The module refuses
# rather than returning `inf`, because an `inf` would propagate into a fit and
# produce a model that looks fine.

# %%
print(thermo.ee_to_ddg(100.0).refused)

# %% [markdown]
# ## Real spreadsheet cells
#
# Try your own values in this list. The three censored-entry policies differ,
# and the difference matters: `limit` biases ΔΔG‡ *downwards* for your best
# ligands, which is exactly where the model is most sensitive.

# %%
CELLS = [">99", "99.5%", 95, "n.d.", "", "85,3", "<5", None, "abc", 100, -79]

for policy in ("exclude", "limit", "flag_only"):
    print(f"\npolicy = {policy!r}: {thermo.CENSORED_POLICIES[policy]}")
    for raw in CELLS:
        value, censored, note = thermo.parse_ee(raw, policy)
        mark = " [censored]" if censored else ""
        print(f"   {raw!r:>10} -> {str(value):>7}{mark}"
              + (f"   {note[:60]}" if note else ""))

# %% [markdown]
# ## A whole column, with the audit trail
#
# This is what the pipeline actually records. Check that `refused`, `notes` and
# `convention` say what you would want a reviewer to see in two years.

# %%
column = [">99", 71, "n.d.", -79, 100, 99.7, 45.2]
out = thermo.convert_column(column, temperature_k=298.15,
                            ee_uncertainty=EE_UNCERTAINTY)

print(f"converted {out['n_converted']} of {len(column)}; "
      f"{out['n_unusable']} unusable")
print("convention:", out["convention"])
print("\nrefused:")
for r in out["refused"]:
    print("  row", r["row"], "-", r["reason"][:80])
print("\nnotes:")
for n in out["notes"]:
    print("  row", n["row"], "-", n["message"][:80])

# %% [markdown]
# ## Try to break it
#
# Some suggestions. None of these should produce a plausible-looking number.

# %%
checks = {
    "negative temperature": lambda: thermo.ee_to_ddg(50, temperature_k=-5),
    "zero temperature": lambda: thermo.ee_to_ddg(50, temperature_k=0),
    "ee beyond 100": lambda: thermo.ee_to_ddg(150),
    "ee = nan": lambda: thermo.ee_to_ddg(float("nan")),
    "ee just under the limit": lambda: thermo.ee_to_ddg(99.999),
}
for label, fn in checks.items():
    c = fn()
    print(f"  {label:<26} -> ddG={c.ddg_kcal}  refused={(c.refused or '')[:52]}")

# %% [markdown]
# `ee = 99.999` is worth a moment: it is *allowed*, and gives ΔΔG‡ ≈ 7.3
# kcal/mol with an uncertainty of ±60. If your data contains values like that,
# the `limit` policy or an explicit cap is not optional.

# %%
c = thermo.ee_to_ddg(99.999, ee_uncertainty=1.0)
print(f"ΔΔG‡ = {c.ddg_kcal:.2f} ± {c.uncertainty_kcal:.1f} kcal/mol")
print("note:", c.notes)
