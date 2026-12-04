"""Put the repository root on the import path for every test file.

CI runs `pytest tests/ -q`, which (unlike `python -m pytest`) does not add the
working directory, so `from backend import ...` fails in any test file that
does not insert the path itself (tests/test_layer.py does)."""
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
