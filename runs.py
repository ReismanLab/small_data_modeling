"""Read a finished run from the command line, without opening results.json.

A run folder holds two large JSON files and the thing people actually want -
which model won, on which descriptors, with which hyperparameters - is buried
several levels into `results.json`. `manifest.json` is the provenance log and
does **not** carry the hyperparameters at all, which is where the hunt usually
starts and fails.

    python runs.py list                       # the runs on disk, newest first
    python runs.py show  run-20261027-131322-ad02bc
    python runs.py model run-20261027-131322-ad02bc --rank 1
    python runs.py model run-20261027-131322-ad02bc --id 5d526cdc
    python runs.py keys  run-20261027-131322-ad02bc --find hyperparam

`keys --find` searches the key *names* of either file, so "where does this live"
is answerable without knowing the schema.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "data" / "runs"


def _load(run_id: str, name: str) -> dict:
    path = RUNS / run_id / name
    if not path.exists():
        sys.exit(f"no {name} in {path.parent} - is '{run_id}' a run id? "
                 f"try: python runs.py list")
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(x, nd=4) -> str:
    if x is None:
        return "-"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def _hp(model: dict) -> str:
    """The hyperparameters, or why there are none."""
    hp = model.get("hyperparameters") or {}
    if hp:
        return ", ".join(f"{k}={v}" for k, v in sorted(hp.items()))
    return "none (this estimator has no hyperparameters to set)"


def cmd_list(a) -> None:
    folders = sorted((p for p in RUNS.iterdir() if (p / "results.json").exists()),
                     reverse=True)[: a.limit]
    if not folders:
        sys.exit(f"no runs under {RUNS}")
    for p in folders:
        r = json.loads((p / "results.json").read_text(encoding="utf-8"))
        best = min(r.get("models") or [], key=lambda m: m.get("rank", 1e9), default=None)
        print(f"{p.name}  {r.get('outcome', '?'):>5}  "
              f"{len(r.get('models') or [])} kept  "
              f"best {best.get('model_label', '?') if best else '-'}"
              f" CV R2 {_fmt((best or {}).get('cv_r2'), 3)}")


def cmd_show(a) -> None:
    r = _load(a.run_id, "results.json")
    ds = r.get("dataset", {})
    print(f"run       {r.get('run_id')}")
    print(f"outcome   {r.get('outcome')}   "
          f"{ds.get('n_rows', '?')} rows / {ds.get('n_ligands', '?')} molecules, "
          f"{ds.get('n_descriptors', '?')} descriptors")
    print(f"ranked by {r.get('metric_label', r.get('metric'))}")
    cv = r.get("cross_validation", {})
    if cv:
        print(f"inner CV  {cv.get('reason', '')}")
    print()
    print(f"{'#':>2}  {'model':<38} {'hyperparameters':<36} "
          f"{'CV R2':>7} {'hold-out':>9}  verdict")
    for m in sorted(r.get("models") or [], key=lambda m: m.get("rank", 1e9)):
        print(f"{m.get('rank', '?'):>2}  {m.get('model_label', m.get('model', '?')):<38} "
              f"{_hp(m) if m.get('hyperparameters') else '-':<36} "
              f"{_fmt(m.get('cv_r2'), 3):>7} {_fmt(m.get('test_r2'), 3):>9}  "
              f"{(m.get('validity') or {}).get('verdict', '-')}")
    print("\nper-model detail:  python runs.py model %s --rank 1" % a.run_id)


def _pick(models: list, a) -> dict:
    if a.id:
        hits = [m for m in models if str(m.get("candidate_id", "")).startswith(a.id)]
        if not hits:
            sys.exit(f"no model whose candidate_id starts with {a.id!r}")
        if len(hits) > 1:
            sys.exit("that id prefix matches several models; give more characters")
        return hits[0]
    hits = [m for m in models if m.get("rank") == a.rank]
    if not hits:
        sys.exit(f"no model at rank {a.rank} (there are {len(models)})")
    return hits[0]


def cmd_model(a) -> None:
    r = _load(a.run_id, "results.json")
    m = _pick(r.get("models") or [], a)
    wf = m.get("workflow_spec", {})

    print(f"rank {m.get('rank')}   {m.get('model_label', m.get('model'))}"
          f"   candidate {m.get('candidate_id')}")
    print(f"hyperparameters   {_hp(m)}")
    also = m.get("hyperparameters_also_tried") or []
    if also:
        print(f"  also tried on the same descriptors ({len(also)}; the best was kept):")
        for alt in also:
            hp = ", ".join(f"{k}={v}" for k, v in sorted((alt.get("hyperparameters") or {}).items()))
            print(f"    {hp:<40} CV R2 {_fmt(alt.get('cv_r2'), 3)}")
    print()
    print("descriptors")
    for f in m.get("features") or []:
        print(f"  {f}")
    ref = m.get("refinement") or {}
    if ref.get("n_swaps"):
        print(f"  ({ref['n_swaps']} swapped in during refinement, from "
              f"{_fmt(ref.get('cv_r2_before'), 3)} to {_fmt(ref.get('cv_r2_after'), 3)};"
              f" that figure is the best of a search, not an estimate)")
    print()
    print("design")
    print(f"  split          {wf.get('split')}")
    print(f"  preprocessing  {wf.get('preprocessing')}")
    print(f"  selection      {wf.get('selection')}")
    print()
    print("scores")
    print(f"  CV R2                {_fmt(m.get('cv_r2'), 3)}"
          f"{'  * the maximum of a descriptor search' if m.get('cv_r2_is_optimised') else ''}")
    print(f"  CV R2 before swaps   {_fmt(m.get('cv_r2_nested_before_refinement'), 3)}")
    print(f"  hold-out R2          {_fmt(m.get('test_r2'), 3)}")
    yr = m.get("y_randomisation") or {}
    print(f"  p (y-randomisation)  {_fmt(yr.get('p_value'), 4)}")
    v = m.get("validity") or {}
    print(f"  verdict              {v.get('verdict', '-')}")
    for issue in v.get("issues") or []:
        print(f"    - {issue.get('message', issue)}")


def _walk(obj, prefix=""):
    if isinstance(obj, dict):
        for k, val in obj.items():
            here = f"{prefix}.{k}" if prefix else k
            yield here, val
            yield from _walk(val, here)
    elif isinstance(obj, list) and obj:
        yield from _walk(obj[0], f"{prefix}[0]")


def cmd_keys(a) -> None:
    """Where does a thing live? Searches key names in both files."""
    for name in ("results.json", "manifest.json"):
        found = []
        for path, val in _walk(_load(a.run_id, name)):
            if a.find.lower() in path.rsplit(".", 1)[-1].lower():
                shown = val if not isinstance(val, (dict, list)) else f"<{type(val).__name__}>"
                found.append((path, str(shown)[:70]))
        print(f"== {name}: {len(found)} key(s) matching {a.find!r}")
        for path, shown in found[: a.limit]:
            print(f"   {path}  =  {shown}")
        if len(found) > a.limit:
            print(f"   ... and {len(found) - a.limit} more (--limit to see them)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("list", help="the runs on disk, newest first")
    q.add_argument("--limit", type=int, default=20)
    q.set_defaults(func=cmd_list)

    q = sub.add_parser("show", help="one run's leaderboard, with hyperparameters")
    q.add_argument("run_id")
    q.set_defaults(func=cmd_show)

    q = sub.add_parser("model", help="one model in full")
    q.add_argument("run_id")
    q.add_argument("--rank", type=int, default=1)
    q.add_argument("--id", help="candidate_id, or a prefix of one")
    q.set_defaults(func=cmd_model)

    q = sub.add_parser("keys", help="find where a key lives in either file")
    q.add_argument("run_id")
    q.add_argument("--find", required=True)
    q.add_argument("--limit", type=int, default=30)
    q.set_defaults(func=cmd_keys)

    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
