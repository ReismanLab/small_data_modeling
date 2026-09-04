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

Three things are recorded rather than swallowed:

- a role holding **several components** - `metal and ligand` is a ligand *and* a
  Pd source - keeps the largest by amount, and names the others;
- a condition present on only some reactions becomes a column with gaps, and the
  count is reported;
- every measurement type on the product is kept, and which one became the
  outcome is stated.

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


def _amount(component) -> float | None:
    """A component's amount in moles where it is expressed that way.

    Used only to choose *which* component of a multi-component role to keep, so
    a mixture of units across roles does not matter - the comparison is always
    within one role of one reaction.
    """
    kind = component.amount.WhichOneof("kind")
    if not kind:
        return None
    a = getattr(component.amount, kind)
    return float(getattr(a, "value", 0.0) or 0.0)


def flatten(path: str | Path, *, max_reactions: int | None = None) -> tuple[pd.DataFrame, dict]:
    """One row per reaction, one column per input role. Plus a report.

    The report is the point as much as the table: which role keys were found,
    which roles held more than one component and what was dropped, which
    conditions were present often enough to be columns, and which product
    measurement became the outcome.
    """
    pb = _require_schema()
    SMILES = pb.CompoundIdentifier.CompoundIdentifierType.Value("SMILES")

    raw = pd.read_parquet(path)
    if "reaction" not in raw.columns:
        raise ValueError(
            f"{Path(path).name} has columns {list(raw.columns)[:6]} and no "
            f"'reaction' column, so it is not an ORD dataset parquet.")
    if max_reactions:
        raw = raw.head(int(max_reactions))

    def smiles_of(obj):
        return next((i.value for i in obj.identifiers if i.type == SMILES), None)

    rows: list[dict] = []
    role_of: dict[str, set] = {}
    multi: list[dict] = []
    measurement_types: dict[str, int] = {}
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

        for key in r.inputs:
            comps = list(r.inputs[key].components)
            if not comps:
                continue
            # The largest by amount. `metal and ligand` is a ligand AND a Pd
            # source; the ligand is the larger and is what a chemist means by
            # that column. The others are named, never silently dropped.
            comps.sort(key=lambda c: -(_amount(c) or 0.0))
            keep = comps[0]
            row[key] = smiles_of(keep)
            if len(comps) > 1:
                multi.append({
                    "reaction_id": row["reaction_id"], "role_key": key,
                    "kept": smiles_of(keep), "n_components": len(comps),
                    "also": [smiles_of(c) for c in comps[1:]],
                })
            role_of.setdefault(key, set()).add(
                pb.ReactionRole.ReactionRoleType.Name(keep.reaction_role))

        t = _temperature_c(r.conditions.temperature.setpoint, pb)
        if t is not None:
            row["temperature_c"] = t

        for o in r.outcomes:
            h = _hours(o.reaction_time, pb)
            if h is not None and h > 0:
                row["time_h"] = h
            for p in o.products:
                if not p.is_desired_product and len(o.products) > 1:
                    continue
                row.setdefault("product_smiles", smiles_of(p))
                for m in p.measurements:
                    name = pb.ProductMeasurement.ProductMeasurementType.Name(m.type)
                    measurement_types[name] = measurement_types.get(name, 0) + 1
                    val = (m.percentage.value if m.HasField("percentage")
                           else m.float_value.value if m.HasField("float_value")
                           else None)
                    if val is not None:
                        row.setdefault(f"measured_{name.lower()}", float(val))
            break                        # the first outcome; the rest are rare

        for i in r.identifiers:
            if pb.ReactionIdentifier.ReactionIdentifierType.Name(i.type) == \
                    "REACTION_TYPE":
                row["reaction_type"] = i.value
                reaction_types[i.value] = reaction_types.get(i.value, 0) + 1
        rows.append(row)

    df = pd.DataFrame(rows)
    n = len(df)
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
            "rule": "the component with the largest recorded amount is kept",
            "examples": multi[:5],
        },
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
