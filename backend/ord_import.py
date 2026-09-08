"""Open Reaction Database datasets, flattened into a table this app can model.

The app models one molecule per row: every descriptor is looked up by a single
ligand identity. A *reaction* depends on a ligand and a base and a solvent and a
temperature all at once, so an ORD dataset could not be opened at all - which
rules out most published high-throughput data.

**What becomes a column is the whole design question**, so it is explicit and
recorded rather than implicit. An ORD reaction carries its inputs in a map whose
keys are **free text chosen by the submitter**: the Buchwald-Hartwig dataset uses
`Base`, `amine`, `aryl halide`, `metal and ligand`. Those keys become the
columns, because that is what a chemist would put in a spreadsheet, and it is
what the per-column descriptor assignment in `encoders.py` then attaches to. They
vary between datasets, so flattening is per-dataset and the report names every
key it found and every one it could not place.

**Which component of a role becomes that role's value is decided by
`reaction_role`, not by the amount.** This is the one thing here that has to be
right, because getting it wrong has no symptom. An input role is usually a *stock
solution* - one REACTANT in MICROMOLE plus its SOLVENT in MICROLITER - and the
first version of this compared the bare `value` with no unit, so 0.20 uL of DMSO
beat 0.04 umol of substrate and the **solvent became the value of the column**.
Measured on ord_dataset-805ad863feef48579d95d86a728035f4, 50,688 C-N couplings:
DMSO won all five roles, all five columns were then constant, all five were
dropped, and a screen designed over 32 ligands, 8 catalysts and 4 bases arrived
with nothing in it to model. A run would have proceeded on what was left.

So: SOLVENT components are taken out of every role and pooled into one solvent
column, under the submitter's own label where they had one. Of what remains, the
largest amount wins - `metal and ligand` is a ligand *and* a Pd source, and the
ligand is the larger - and amounts are compared **only within one kind**, since
moles and litres are not comparable. The basis for every choice is counted in the
report, because a submitter who left `reaction_role` unset falls back to the
amount and the chemist should be able to see which rule ran.

Four more things are recorded rather than swallowed:

- the components a multi-component role did *not* keep, per reaction;
- a component recorded only by NAME - 98 wells of that dataset are no-catalyst
  and no-ligand controls named "none", and blanking them would turn a designed
  control into missing data;
- a condition present on only some reactions becomes a column with gaps, and the
  count is reported;
- every measurement is kept, including a **second measurement of the same type**
  on one product: that dataset reports AREA twice, raw and over the internal
  standard, and keying on the type alone kept the first and lost the other.

Licence: the datasets are **CC-BY-SA-4.0** (ShareAlike). Downloads land in
gitignored space and the licence is recorded per dataset.
"""
from __future__ import annotations

import hashlib
import re
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from .paths import ROOT
from .provenance import utc_now

# Where a fetched dataset lands. Gitignored: third-party CC-BY-SA data.
ORD_DIR = ROOT / "data" / "incoming" / "ord"

# The dataset files are git-LFS objects. `raw.githubusercontent.com` serves the
# 131-byte pointer text, not the parquet - which parses as garbage rather than
# failing cleanly - so the `media.` host is required. Verified on four datasets
# across four shards.
MEDIA_HOST = "https://media.githubusercontent.com/media"
ORD_REPO = "open-reaction-database/ord-data"
ORD_BRANCH = "main"

ID_RE = re.compile(r"^[0-9a-f]{32}$")

# A ceiling. The Buchwald-Hartwig dataset is 274 kB; the USPTO ones run much
# larger, and a 2 GB download into a chemist's laptop should be a decision.
MAX_DATASET_BYTES = 500 * 1024 * 1024


def clean_dataset_id(value) -> str:
    """The 32-hex dataset id, however the chemist pasted it.

    They copy a URL, a filename, or `ord_dataset-<id>` from a paper as often as
    the bare id, so all four are accepted - and anything else is refused by
    shape rather than left to 404 later.
    """
    s = str(value or "").strip()
    s = s.split("?")[0].rstrip("/")
    s = s.rsplit("/", 1)[-1]
    s = s.removesuffix(".parquet").removesuffix(".pb.gz")
    s = s.removeprefix("ord_dataset-")
    s = s.lower()
    if not ID_RE.fullmatch(s):
        raise ValueError(
            f"'{str(value)[:60]}' is not an ORD dataset id. It should be 32 "
            f"hexadecimal characters, like "
            f"00005539a1e04c809a9a78647bea649c - you can paste the id, the "
            f"filename, or the URL from the dataset's page at "
            f"open-reaction-database.org.")
    return s


def dataset_url(dataset_id: str) -> str:
    """The download URL for a dataset id.

    The shard is the first two characters of the id - confirmed against four
    datasets in four different shards.
    """
    d = clean_dataset_id(dataset_id)
    return (f"{MEDIA_HOST}/{ORD_REPO}/{ORD_BRANCH}/data/{d[:2]}/"
            f"ord_dataset-{d}.parquet")


def fetch(dataset_id: str, *, progress=None, force: bool = False) -> dict:
    """Download one dataset, or reuse the copy already here.

    The file's sha256 is recorded because it is the provenance: ORD is a living
    repository, and a dataset re-downloaded after a correction must be visibly a
    different input.
    """
    d = clean_dataset_id(dataset_id)
    url = dataset_url(d)
    ORD_DIR.mkdir(parents=True, exist_ok=True)
    dest = ORD_DIR / f"ord_dataset-{d}.parquet"

    if dest.exists() and not force:
        raw = dest.read_bytes()
        return {"dataset_id": d, "path": str(dest), "url": url,
                "bytes": len(raw), "reused": True,
                "sha256_16": hashlib.sha256(raw).hexdigest()[:16]}

    sha, total = hashlib.sha256(), 0
    tmp = dest.with_suffix(".part")
    req = urllib.request.Request(url, headers={"User-Agent": "nn-workflow/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as out:
            declared = r.headers.get("Content-Length")
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_DATASET_BYTES:
                    raise ValueError(
                        f"This dataset is larger than the "
                        f"{MAX_DATASET_BYTES / 1e6:.0f} MB ceiling and was "
                        f"stopped. Download it yourself from "
                        f"github.com/{ORD_REPO} and open the file directly.")
                sha.update(chunk)
                out.write(chunk)
                if progress:
                    progress(total, int(declared) if declared else None)
    except urllib.error.HTTPError as e:
        tmp.unlink(missing_ok=True)
        if e.code == 404:
            raise ValueError(
                f"ORD has no dataset {d}. Check the id against the list at "
                f"open-reaction-database.org, or at "
                f"github.com/{ORD_REPO}/tree/main/data/{d[:2]}.") from e
        raise ValueError(f"{url} returned HTTP {e.code}.") from e
    except urllib.error.URLError as e:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"Could not reach ORD: {e.reason}.") from e

    if total < 200:
        tmp.unlink(missing_ok=True)
        raise ValueError(
            f"{url} returned only {total} bytes. That is the size of a git-LFS "
            f"pointer rather than a dataset - if this URL was edited by hand, "
            f"note that the '{MEDIA_HOST}' host is required and "
            f"raw.githubusercontent.com will not work.")
    tmp.replace(dest)
    return {"dataset_id": d, "path": str(dest), "url": url, "bytes": int(total),
            "reused": False, "sha256_16": sha.hexdigest()[:16]}


def _require_schema():
    """`ord_schema`, or a refusal naming the install command.

    Imported lazily so the app starts, and every other feature keeps working,
    on a machine that has never touched ORD.
    """
    try:
        from ord_schema.proto import reaction_pb2
    except ImportError as e:                                # pragma: no cover
        raise ValueError(
            "Reading an ORD dataset needs the `ord-schema` package, which is "
            "not installed here. `pip install ord-schema` (Apache-2.0; it adds "
            "protobuf and tqdm to this environment and nothing heavier)."
        ) from e
    return reaction_pb2


def _temperature_c(setpoint, pb) -> float | None:
    """A setpoint in Celsius, whatever unit it was recorded in."""
    if not setpoint or not setpoint.units:
        return None
    unit = pb.Temperature.TemperatureUnit.Name(setpoint.units)
    v = float(setpoint.value)
    if unit == "CELSIUS":
        return v
    if unit == "FAHRENHEIT":
        return (v - 32.0) * 5.0 / 9.0
    if unit == "KELVIN":
        return v - 273.15
    return None


def _hours(t, pb) -> float | None:
    """A duration in hours, whatever unit it was recorded in."""
    if not t or not t.units:
        return None
    unit = pb.Time.TimeUnit.Name(t.units)
    v = float(t.value)
    return {"HOUR": v, "MINUTE": v / 60.0, "SECOND": v / 3600.0,
            "DAY": v * 24.0}.get(unit)


# What a unit means in its kind's base unit. Comparing a solute in MICROMOLE
# with its solvent in MICROLITER by the bare `value` is not a comparison at all,
# and on a real dataset it decided every column: ord_dataset-805ad863... records
# each role as a *stock solution* - 0.04 umol of reactant in 0.20 uL of DMSO -
# so 0.20 > 0.04 put DMSO in five of five reagent columns, and the 31 ligands the
# screen was designed to compare were then dropped as a constant column.
_UNIT_FACTORS: dict[str, dict[str, float]] = {
    "moles": {"MOLE": 1.0, "MILLIMOLE": 1e-3, "MICROMOLE": 1e-6,
              "NANOMOLE": 1e-9},
    "mass": {"KILOGRAM": 1e3, "GRAM": 1.0, "MILLIGRAM": 1e-3,
             "MICROGRAM": 1e-6},
    "volume": {"LITER": 1.0, "MILLILITER": 1e-3, "MICROLITER": 1e-6,
               "NANOLITER": 1e-9},
}


def _amount(component, pb) -> tuple[str | None, float | None]:
    """A component's amount as (kind, value in that kind's base unit).

    **The kind is returned because two amounts of different kinds cannot be
    compared.** Moles against volume is not an edge case, it is what a stock
    solution looks like in this schema, so a caller that ignores the kind is
    reliably wrong rather than occasionally wrong.
    """
    kind = component.amount.WhichOneof("kind")
    if kind not in _UNIT_FACTORS:
        return None, None
    a = getattr(component.amount, kind)
    enum = {"moles": pb.Moles.MolesUnit, "mass": pb.Mass.MassUnit,
            "volume": pb.Volume.VolumeUnit}[kind]
    factor = _UNIT_FACTORS[kind].get(enum.Name(a.units))
    if factor is None:                        # UNSPECIFIED: a number, no scale
        return kind, None
    return kind, float(a.value) * factor


# Identifier types to read, in the order they are preferred. SMILES is the only
# one a descriptor library can be joined on, but a NAME is still worth carrying:
# the 805ad863 dataset records its no-catalyst and no-ligand control wells as
# NAME "none" with no structure, and emitting a blank there would turn 98
# designed control experiments into missing data.
_ID_PREFERENCE = ("SMILES", "NAME", "CUSTOM")


def _identity(compound, pb) -> tuple[str | None, str | None]:
    """(value, which identifier it came from), preferring a structure."""
    have: dict[str, str] = {}
    for i in compound.identifiers:
        name = pb.CompoundIdentifier.CompoundIdentifierType.Name(i.type)
        if i.value and name not in have:
            have[name] = i.value
    for want in _ID_PREFERENCE:
        if want in have:
            return have[want], want.lower()
    return None, None


def _role(component, pb) -> str:
    return pb.ReactionRole.ReactionRoleType.Name(component.reaction_role)


def choose_component(components, pb) -> dict:
    """Which component of an input role becomes that role's column value.

    **`reaction_role` decides; the amount is only a tie-break.** ORD states
    outright which component is the solvent, and that is the fact this needs: a
    role holding one REACTANT and one SOLVENT is a stock solution, and the column
    means the reactant. Choosing by amount instead - which is what this did -
    picks the solvent almost every time, because a solvent is present in the
    largest quantity by construction.

    Returns the component kept, the solvents pulled out of the role, the
    non-solvent candidates that lost, and the `basis` on which it was decided.
    The basis is counted per dataset rather than assumed, because a submitter who
    left `reaction_role` unset falls back to the amount and the chemist should be
    able to see which rule ran on their data.
    """
    solvents = [c for c in components if _role(c, pb) == "SOLVENT"]
    candidates = [c for c in components if _role(c, pb) != "SOLVENT"]

    if not candidates:
        # A role that is nothing but solvent - `Solvent` in the
        # Buchwald-Hartwig set. It names no reagent, so it feeds the solvent
        # column instead of getting one of its own.
        return {"kept": None, "solvents": solvents, "lost": [],
                "basis": "the whole role is solvent"}
    if len(candidates) == 1:
        return {"kept": candidates[0], "solvents": solvents, "lost": [],
                "basis": ("reaction_role: the one component that is not solvent"
                          if solvents else "the only component")}

    # Several real components in one role: `metal and ligand` is a ligand AND a
    # Pd source (748 of 750 Buchwald-Hartwig reactions). Both are CATALYST and
    # both are in MOLE, so the amount is a legitimate tie-break here - and it is
    # only ever consulted between components of comparable kind.
    measured = [_amount(c, pb) for c in candidates]
    kinds = {k for k, _ in measured if k}
    if len(kinds) == 1 and all(v is not None for _, v in measured):
        order = sorted(range(len(candidates)), key=lambda i: -measured[i][1])
        return {"kept": candidates[order[0]], "solvents": solvents,
                "lost": [candidates[i] for i in order[1:]],
                "basis": f"the largest amount, compared in {sorted(kinds)[0]}"}
    why = ("their amounts are in " + " and ".join(sorted(kinds)) +
           ", which are not comparable" if len(kinds) > 1
           else "their amounts are missing or have no units")
    return {"kept": candidates[0], "solvents": solvents, "lost": candidates[1:],
            "basis": f"file order, because {why}"}


def flatten(path: str | Path, *, max_reactions: int | None = None) -> tuple[pd.DataFrame, dict]:
    """One row per reaction, one column per input role. Plus a report.

    The report is the point as much as the table: which role keys were found,
    which roles held more than one component and what was dropped, which
    conditions were present often enough to be columns, and which product
    measurement became the outcome.
    """
    pb = _require_schema()

    raw = pd.read_parquet(path)
    if "reaction" not in raw.columns:
        raise ValueError(
            f"{Path(path).name} has columns {list(raw.columns)[:6]} and no "
            f"'reaction' column, so it is not an ORD dataset parquet.")
    if max_reactions:
        raw = raw.head(int(max_reactions))

    # The pooled solvent goes here first and is renamed once the whole dataset
    # has been read, because its name depends on what the submitter called their
    # own solvent role - which is not known until every reaction has been seen.
    SOLVENT_TMP = "\x00solvent"

    rows: list[dict] = []
    role_of: dict[str, set] = {}
    multi: list[dict] = []
    mixtures: list[dict] = []
    named: dict[str, dict[str, int]] = {}
    basis_counts: dict[str, int] = {}
    solvent_from: set[str] = set()
    pure_solvent_roles: dict[str, int] = {}
    measurement_types: dict[str, int] = {}
    measurement_meta: dict[str, dict] = {}
    reaction_types: dict[str, int] = {}
    n_bad = 0

    for rid, blob in zip(raw.get("reaction_id", raw.index), raw["reaction"]):
        r = pb.Reaction()
        try:
            r.ParseFromString(bytes(blob))
        except Exception:                                   # pragma: no cover
            n_bad += 1
            continue
        row: dict = {"reaction_id": r.reaction_id or str(rid)}
        solvent_pool: list = []

        for key in r.inputs:
            comps = list(r.inputs[key].components)
            if not comps:
                continue
            pick = choose_component(comps, pb)
            basis_counts[pick["basis"]] = basis_counts.get(pick["basis"], 0) + 1
            if pick["solvents"]:
                solvent_pool.extend(pick["solvents"])
                if pick["kept"] is not None:
                    solvent_from.add(key)
            if pick["kept"] is None:
                pure_solvent_roles[key] = pure_solvent_roles.get(key, 0) + 1
                continue

            value, id_kind = _identity(pick["kept"], pb)
            row[key] = value
            if value is not None and id_kind != "smiles":
                named.setdefault(key, {})
                named[key][value] = named[key].get(value, 0) + 1
            role_of.setdefault(key, set()).add(_role(pick["kept"], pb))
            if pick["lost"]:
                multi.append({
                    "reaction_id": row["reaction_id"], "role_key": key,
                    "kept": value, "n_components": len(comps),
                    "basis": pick["basis"],
                    "also": [_identity(c, pb)[0] for c in pick["lost"]],
                })

        # Solvents from every role land in ONE column. A dataset that records a
        # `Solvent` role and a dataset that dissolves each reagent separately
        # are describing the same thing, and a model needs one solvent column
        # either way.
        if solvent_pool:
            # Volumes are SUMMED per distinct solvent before they are compared.
            # A co-solvent system is dispensed as part of every stock solution,
            # so the same solvent arrives several times and the largest single
            # entry is not the major component: measured on 6,144 reactions of
            # ord_dataset-805ad863..., m-xylene arrives as 5 x 0.16 uL and DMSO
            # as 5 x 0.04 uL, a 4:1 mixture. Here the two rules agree; with
            # unequal role volumes they need not.
            volumes: dict[str, float] = {}
            order: list[str] = []
            for c in solvent_pool:
                v, _ = _identity(c, pb)
                if v is None:
                    continue
                if v not in volumes:
                    order.append(v)
                    volumes[v] = 0.0
                kind, amt = _amount(c, pb)
                if kind == "volume" and amt is not None:
                    volumes[v] += amt
            if order:
                # Falls back to the order the roles were read in when no volume
                # was recorded at all, which is why `order` is kept separately:
                # a dict of zeros would otherwise be decided by `max`'s tie rule.
                row[SOLVENT_TMP] = max(order, key=lambda v: volumes[v]) \
                    if any(volumes.values()) else order[0]
                if len(order) > 1:
                    mixtures.append({
                        "reaction_id": row["reaction_id"],
                        "kept": row[SOLVENT_TMP],
                        "solvents": order,
                        "volumes_litres": {k: volumes[k] for k in order},
                    })

        t = _temperature_c(r.conditions.temperature.setpoint, pb)
        if t is not None:
            row["temperature_c"] = t

        for o in r.outcomes:
            h = _hours(o.reaction_time, pb)
            if h is not None and h > 0:
                row["time_h"] = h
            for p_ in o.products:
                if not p_.is_desired_product and len(o.products) > 1:
                    continue
                row.setdefault("product_smiles", _identity(p_, pb)[0])
                # A type can appear more than once on one product: this dataset
                # reports AREA twice, as a raw peak area and as area/internal
                # standard. Keying on the type alone kept the first and lost the
                # second with no record, so each gets its own column and the
                # report says which analysis it came from.
                nth: dict[str, int] = {}
                for m in p_.measurements:
                    name = pb.ProductMeasurement.ProductMeasurementType.Name(
                        m.type)
                    measurement_types[name] = measurement_types.get(name, 0) + 1
                    val = (m.percentage.value if m.HasField("percentage")
                           else m.float_value.value if m.HasField("float_value")
                           else None)
                    if val is None:
                        continue
                    nth[name] = nth.get(name, 0) + 1
                    col = f"measured_{name.lower()}" + (
                        "" if nth[name] == 1 else f"_{nth[name]}")
                    row.setdefault(col, float(val))
                    measurement_meta.setdefault(col, {
                        "type": name,
                        "analysis": m.analysis_key or None,
                        "uses_internal_standard": bool(
                            m.uses_internal_standard),
                        "details": m.details or None})
            break                        # the first outcome; the rest are rare

        for i in r.identifiers:
            if pb.ReactionIdentifier.ReactionIdentifierType.Name(i.type) == \
                    "REACTION_TYPE":
                row["reaction_type"] = i.value
                reaction_types[i.value] = reaction_types.get(i.value, 0) + 1
        rows.append(row)

    df = pd.DataFrame(rows)
    n = len(df)

    # Name the pooled solvent column. The submitter's own label is kept when
    # they had one, because every other column here carries their wording; a
    # dataset that dissolves each reagent separately has no such label and gets
    # the plain name.
    solvent_column = None
    if SOLVENT_TMP in df.columns:
        solvent_column = (sorted(pure_solvent_roles)[0]
                          if len(pure_solvent_roles) == 1 else "solvent")
        if solvent_column in df.columns:                    # pragma: no cover
            solvent_column = "solvent_pooled"
        df = df.rename(columns={SOLVENT_TMP: solvent_column})

    # A column that is empty, or the same value on every reaction, is not a
    # variable - it is a constant of the dataset. Recorded and dropped, because
    # a constant descriptor is dropped by every preprocessing recipe anyway and
    # offering it as a modelling choice wastes the chemist's attention.
    constant, empty = [], []
    for c in list(df.columns):
        if c == "reaction_id":
            continue
        nn = df[c].notna().sum()
        if nn == 0:
            empty.append(c)
            df = df.drop(columns=[c])
        elif df[c].nunique(dropna=True) <= 1 and nn == n:
            constant.append({"column": c, "value": str(df[c].dropna().iloc[0])[:80]})
            df = df.drop(columns=[c])

    role_keys = [c for c in df.columns
                 if c in role_of and c not in ("reaction_id",)]
    measured = sorted(c for c in df.columns if c.startswith("measured_"))
    named = {k: v for k, v in named.items() if k in df.columns}
    report = {
        "n_reactions": int(n),
        "n_unparseable": int(n_bad),
        # The whole point, stated: these are the submitter's own labels, and they
        # differ between datasets.
        "role_keys": role_keys,
        "role_kinds": {k: sorted(v) for k, v in sorted(role_of.items())},
        "role_keys_dropped_as_constant": [c["column"] for c in constant
                                          if c["column"] in role_of],
        "conditions": [c for c in ("temperature_c", "time_h") if c in df.columns],
        "measurements_available": dict(sorted(measurement_types.items())),
        "measurement_columns": measured,
        "reaction_types": dict(sorted(reaction_types.items(),
                                      key=lambda kv: -kv[1])[:5]),
        "columns_constant": constant,
        "columns_empty": empty,
        # How complete each column is. A role recorded for only some reactions
        # becomes a column with gaps, and the gap policy then decides whether
        # those reactions or that column is lost - so the count has to be visible
        # before the choice. Measured on the Buchwald-Hartwig set: `Solvent` is
        # absent from some reactions while the four reactants are on all 750.
        "completeness": {c: {"n": int(df[c].notna().sum()),
                             "of": int(n),
                             "n_distinct": int(df[c].nunique(dropna=True))}
                         for c in df.columns if c != "reaction_id"},
        # A dataset can hold several *different reactions*. This one mixes bromo,
        # chloro and iodo Buchwald-Hartwig aminations plus 92 unassigned, and
        # modelling all 750 together pools four reactions. `reaction_type` is
        # therefore worth keeping as a grouping column for leave-one-group-out
        # rather than as a descriptor.
        "is_heterogeneous": len(reaction_types) > 1,
        "roles_with_several_components": {
            "n_reactions_affected": len({m["reaction_id"] for m in multi}),
            "role_keys": sorted({m["role_key"] for m in multi}),
            "rule": ("solvents are taken out by their reaction_role and pooled "
                     "into the solvent column; of what is left, the component "
                     "with the largest amount is kept and the rest are named "
                     "here. Amounts are compared only within one kind, since a "
                     "stock solution records its solute in moles and its "
                     "solvent in volume."),
            "examples": multi[:5],
        },
        # How every role column was decided, counted rather than asserted. A
        # dataset whose submitter left `reaction_role` unset falls back to the
        # amount, and that has to be visible instead of implied.
        "component_choice": {
            "rule": "reaction_role first, amount only as a tie-break",
            "by_basis": dict(sorted(basis_counts.items(),
                                    key=lambda kv: -kv[1])),
        },
        # Where the solvent went. Before this existed the solvent won every
        # role's amount comparison and became the value of five reagent columns
        # at once, which is how a screen over 31 ligands presented as a dataset
        # with no ligand column.
        "solvent": {
            "column": solvent_column,
            "pure_solvent_roles": sorted(pure_solvent_roles),
            "extracted_from_roles": sorted(solvent_from),
            "n_distinct": (int(df[solvent_column].nunique(dropna=True))
                           if solvent_column in df.columns else
                           (1 if solvent_column else 0)),
            "rule": ("every component whose reaction_role is SOLVENT, from any "
                     "role, pooled into one column; the major component by "
                     "volume where a reaction has several"),
            "n_reactions_with_a_mixture": len(mixtures),
            "mixtures": mixtures[:5],
        },
        # A component recorded by name and not by structure. Usually deliberate:
        # 98 of this dataset's wells are no-catalyst and no-ligand controls,
        # named "none". Carried as the name rather than blanked, so they stay
        # one-hot levels - but a descriptor library cannot join on them, and the
        # count is what says so before a run is configured.
        "values_not_structures": {
            k: {"n": int(sum(v.values())), "of": int(n),
                "values": dict(sorted(v.items(), key=lambda kv: -kv[1])[:8])}
            for k, v in sorted(named.items())},
        # Which analysis each measurement column came from. Two AREA
        # measurements on one product - a raw peak area and area/internal
        # standard - used to collapse into one column, first wins, unrecorded.
        "measurement_details": {k: measurement_meta[k]
                                for k in measured if k in measurement_meta},
        "licence": "CC-BY-SA-4.0 (ord-data). Derived tables inherit ShareAlike.",
        "flattened_utc": utc_now(),
    }
    return df, report


def suggested_outcome(report: dict) -> str | None:
    """Which measurement column to offer as the target, and nothing implicit.

    Yield is the usual one; an ee or selectivity measurement is preferred when
    present because that is what this app was built for. Returned as a
    suggestion for the mapping step, never applied here.
    """
    cols = report.get("measurement_columns") or []
    for want in ("measured_selectivity", "measured_ee", "measured_yield"):
        if want in cols:
            return want
    return cols[0] if cols else None
