# %% [markdown]
# # 2. Stereochemistry — the first run against real RDKit
#
# **Read this before running.** My tests for `stereo.py` inject fake mirror
# functions, because RDKit was not installed where I built it. The RDKit paths —
# `mirror_smiles`, `FindPotentialStereo`, the biaryl SMARTS — have never
# executed. This notebook is the first time they will, on real N,N-bidentate
# ligands.
#
# So this is the most likely place in the project to find a bug. Look for:
# - does the mirror of a (4R,4'R)-BiOx canonicalise to the (4S,4'S) SMILES?
# - is an achiral bipyridine actually called achiral?
# - is a PyOx handled sensibly despite its two inequivalent nitrogens?
# - does anything get called *undecidable* that obviously should not?

# %%
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == "notebooks"
                       else Path.cwd()))

from backend import stereo, thermo

print("RDKit available:", stereo.RDKIT)
if not stereo.RDKIT:
    print("  -> install it (pip install rdkit); without it every ligand comes "
          "back 'undecidable' and nothing below is meaningful")

# %% [markdown]
# ## Ligands to test
#
# Replace these with your real screening set — L1–L31 from the paper would be
# the useful test. The point is to run this on ligands whose stereochemistry you
# already know, so you can tell whether the verdicts are right.

# %%
LIGANDS = {
    # achiral: symmetric bipyridine and phenanthroline
    "bpy": "c1ccnc(-c2ccccn2)c1",
    "4,4'-dMe-bpy": "Cc1ccnc(-c2cc(C)ccn2)c1",
    "phenanthroline": "c1cnc2c(c1)ccc1cccnc12",
    # chiral: a bis(oxazoline) as its two enantiomers
    "(S,S)-iPr-biox": "CC(C)[C@H]1COC(=N1)C1=N[C@@H](C(C)C)CO1",
    "(R,R)-iPr-biox": "CC(C)[C@@H]1COC(=N1)C1=N[C@H](C(C)C)CO1",
    # chiral, only one enantiomer present
    "(S)-tBu-PyOx": "CC(C)(C)[C@H]1COC(=N1)c1ccccn1",
    # a biaryl that could be atropisomeric
    "biisoquinoline": "c1ccc2c(c1)ccnc2-c1nccc2ccccc12",
}

EXPECTED = {
    "bpy": stereo.ACHIRAL, "4,4'-dMe-bpy": stereo.ACHIRAL,
    "phenanthroline": stereo.ACHIRAL, "(S,S)-iPr-biox": stereo.CHIRAL,
    "(R,R)-iPr-biox": stereo.CHIRAL, "(S)-tBu-PyOx": stereo.CHIRAL,
    # 1,1'-biisoquinoline really is axially chiral: the ortho position of each
    # ring is a ring-fusion carbon, so the abstention here is correct.
    "biisoquinoline": stereo.UNDECIDABLE,
}

for name, smi in LIGANDS.items():
    verdict, reason = stereo.classify(smi)
    print(f"  {name:<18} {verdict:<12} {(reason or '')[:64]}")
    assert verdict == EXPECTED[name], (
        f"{name}: expected {EXPECTED[name]}, got {verdict}. An unsubstituted "
        f"bipyridine coming back 'undecidable' means the biaryl ortho test has "
        f"regressed to matching every biaryl bond.")

# %% [markdown]
# ## The mirror test, explicitly
#
# `classify` is a thin wrapper over this comparison. Seeing both strings is the
# quickest way to tell whether RDKit is doing what we assume.

# %%
from rdkit import Chem  # noqa: E402

for name, smi in LIGANDS.items():
    canon = Chem.MolToSmiles(Chem.MolFromSmiles(smi))
    mirror = stereo.mirror_smiles(smi)
    same = "SAME -> achiral" if mirror == canon else "different -> chiral"
    print(f"\n  {name}")
    print(f"    canonical {canon}")
    print(f"    mirror    {mirror}   [{same}]")

# %% [markdown]
# **Check:** does `(S,S)-iPr-biox`'s mirror string equal the canonical form of
# `(R,R)-iPr-biox`? If not, either my SMILES are wrong or the inversion is, and
# the enantiomer detection below cannot work.

# %%
a = Chem.MolToSmiles(Chem.MolFromSmiles(LIGANDS["(R,R)-iPr-biox"]))
b = stereo.mirror_smiles(LIGANDS["(S,S)-iPr-biox"])
print("mirror of (S,S) equals canonical (R,R):", a == b)
print("  ", a)
print("  ", b)

# %% [markdown]
# ## A dataset with an enantiomer pair
#
# Signed ee, following your convention: positive for the enantiomer from an
# (R,R) ligand. The pair should come back *consistent*, and folding it should
# create a replicate.

# %%
names_in_data = ["(R,R)-iPr-biox", "(S,S)-iPr-biox", "(S)-tBu-PyOx", "bpy"]
smiles = [LIGANDS[n] for n in names_in_data]
ee = [71.0, -68.0, 55.0, 0.0]
ddg = [thermo.ee_to_ddg(e).ddg_kcal for e in ee]

report = stereo.analyse(smiles, ddg)
assert report.pairs, (
    "no enantiomer pair found in a dataset that contains one. `analyse` must "
    "key rows on the canonical SMILES, since mirror_smiles returns one.")
d = report.dict()
print("achiral:", len(d["achiral"]), "| undecidable:", len(d["undecidable"]),
      "| pairs:", d["n_pairs"], "| contradictory:", d["n_contradictory_pairs"])
for p in d["pairs"]:
    print("\n  pair rows", p["rows_a"], "and", p["rows_b"],
          "->", p["status"])
    print("   ", p["message"][:150])

# %%
folded = stereo.fold(smiles, ddg, report)
print("folded:", folded["folded"], "| rows flipped:", folded["n_rows_flipped"])
for g in folded.get("replicate_groups_created", []):
    print("  replicate group:", g["rows"], "->",
          g["n_replicates_after_folding"], "measurements of one |ΔΔG‡|")

# %% [markdown]
# ## Now corrupt it
#
# The failure this module exists to catch: both partners recorded positive.
# Their descriptors are identical, so as written they cancel — and nothing
# downstream would notice. This must **block**.

# %%
bad_ee = [71.0, 68.0, 55.0, 0.0]        # sign of the (S,S) entry is wrong
bad_ddg = [thermo.ee_to_ddg(e).ddg_kcal for e in bad_ee]

bad_report = stereo.analyse(smiles, bad_ddg)
assert bad_report.pairs, "the corrupted pair was not even detected"
p = bad_report.pairs[0]
print("status:", p.status)
print(p.message)
assert p.status == "same_sign", f"a same-sign pair must block, got {p.status}"
print()
attempt = stereo.fold(smiles, bad_ddg, bad_report)
print("fold refused:", not attempt["folded"], "|", attempt.get("reason"))
assert not attempt["folded"], "fold must refuse a contradictory pair"

# %% [markdown]
# ## Magnitudes that disagree
#
# Opposite signs but very different magnitudes is not an error — it is a
# question. 71% against −20% for mirror-image ligands means something is off
# with one of the experiments, and you should see it before folding.

# %%
odd = stereo.analyse(smiles, [thermo.ee_to_ddg(e).ddg_kcal
                              for e in (71.0, -20.0, 55.0, 0.0)])
assert odd.pairs, "the pair was not detected"
print(odd.pairs[0].status, "|", odd.pairs[0].message[:170])
assert odd.pairs[0].status == "magnitude"

# %% [markdown]
# ## Your turn
#
# Paste your real screening-set SMILES here. Things worth checking:
#
# 1. Any ligand you know to be chiral coming back `achiral` is a bug.
# 2. Any ligand called `undecidable` that is obviously fine — check whether the
#    biaryl test is over-matching. It abstains only when *both* rings of a
#    biaryl axis carry ortho bulk (a substituent, or a ring-fusion atom as in a
#    binaphthyl), so plain bipyridines should come back `achiral`. An earlier
#    version tested only "is this a biaryl bond" and abstained on all of them.
# 3. `unspecified_stereo` counting elements you consider fully specified.

# %%
YOUR_LIGANDS: dict[str, str] = {
    # "L9": "...",
}

for name, smi in YOUR_LIGANDS.items():
    verdict, reason = stereo.classify(smi)
    print(f"  {name:<10} {verdict:<12} unspecified={stereo.unspecified_stereo(smi)}"
          f"  biaryl={stereo.looks_atropisomeric(smi)}  {(reason or '')[:50]}")
