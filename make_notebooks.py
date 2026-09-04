"""Turn examples/*.py into runnable notebooks/*.ipynb.

The sources live as plain Python in jupytext "percent" format, so they are
diffable, reviewable in a pull request, and runnable without Jupyter. The
notebooks generated from them are gitignored, because notebook outputs make
diffs unreadable and can quietly carry unpublished data into a public repo.

    python make_notebooks.py

No dependencies: the .ipynb format is small enough to write directly. If you
have jupytext installed you can skip this and open examples/*.py in Jupyter.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "examples"
TARGET = ROOT / "notebooks"


def split_cells(text: str) -> list[tuple[str, str]]:
    """Split percent-format Python into (kind, source) cells."""
    cells: list[tuple[str, list[str]]] = []
    kind = "code"
    body: list[str] = []
    for line in text.splitlines():
        if line.startswith("# %%"):
            if body:
                cells.append((kind, body))
            kind = "markdown" if "[markdown]" in line else "code"
            body = []
            continue
        body.append(line)
    if body:
        cells.append((kind, body))

    out = []
    for k, lines in cells:
        if k == "markdown":
            # strip the leading comment marker from markdown cells
            lines = [l[2:] if l.startswith("# ") else l.lstrip("#")
                     for l in lines]
        src = "\n".join(lines).strip("\n")
        if src.strip():
            out.append((k, src))
    return out


def to_notebook(cells: list[tuple[str, str]]) -> dict:
    return {
        "cells": [
            {"cell_type": k,
             "metadata": {},
             "source": (s + "\n").splitlines(keepends=True),
             **({"outputs": [], "execution_count": None} if k == "code" else {})}
            for k, s in cells
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }


def main() -> None:
    TARGET.mkdir(exist_ok=True)
    sources = sorted(SOURCE.glob("*.py"))
    if not sources:
        print(f"no examples found in {SOURCE}")
        return
    for src in sources:
        cells = split_cells(src.read_text(encoding="utf-8"))
        out = TARGET / (src.stem + ".ipynb")
        out.write_text(json.dumps(to_notebook(cells), indent=1), encoding="utf-8")
        n_code = sum(1 for k, _ in cells if k == "code")
        print(f"  {out.relative_to(ROOT)}  ({len(cells)} cells, {n_code} code)")
    print(f"\nOpen with:  jupyter lab {TARGET.relative_to(ROOT)}")
    print("Or run any example directly:  python examples/01_ee_and_ddg.py")


if __name__ == "__main__":
    main()
