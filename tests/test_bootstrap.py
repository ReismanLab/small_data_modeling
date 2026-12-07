"""run.py, the installer every colleague goes through. Each test names a way
the first install failed in practice, with no message that pointed at the cause.

Runs under pytest or as a script: python tests/test_bootstrap.py"""
import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import run  # noqa: E402


def _venv(tmp: Path, cfg_line: str) -> Path:
    root = tmp / ".venv"
    root.mkdir()
    (root / "pyvenv.cfg").write_text(f"home = /x\n{cfg_line}\n", encoding="utf-8")
    return root


def test_python_outside_the_supported_range_is_refused():
    """macOS's own python3 is 3.9 and python.org's newest is 3.15; both used to
    reach pip and fail on numpy / scikit-learn with no word about the version."""
    assert not run.supported((3, 9, 6))
    assert not run.supported((3, 10, 14))
    assert not run.supported((3, 15, 0))
    assert run.supported((3, 11, 0)) and run.supported((3, 14, 4))


def test_the_supported_range_matches_pyproject():
    """Two copies of one bound drift; a mismatch would make run.py accept a
    Python the lock cannot install, or refuse one it can."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    lo, hi = re.search(r'requires-python = ">=(\d+\.\d+),<(\d+\.\d+)"', text).groups()
    assert tuple(map(int, lo.split("."))) == run.MIN_PYTHON
    hi = tuple(map(int, hi.split(".")))
    assert (hi[0], hi[1] - 1) == run.MAX_PYTHON


def test_venv_version_reads_both_pyvenv_spellings():
    """The standard library writes `version`, uv writes `version_info`; reading
    only one made a uv-made venv look broken and get rebuilt every start."""
    with tempfile.TemporaryDirectory() as d:
        assert run.venv_version(_venv(Path(d), "version = 3.9.6")) == (3, 9)
    with tempfile.TemporaryDirectory() as d:
        assert run.venv_version(_venv(Path(d), "version_info = 3.14.4")) == (3, 14)
    with tempfile.TemporaryDirectory() as d:
        assert run.venv_version(Path(d) / "absent") is None


def test_a_failed_install_is_retried_rather_than_taken_as_done():
    """A venv existing used to mean "installed": after a failed first install,
    every later start skipped pip and died on ModuleNotFoundError."""
    with tempfile.TemporaryDirectory() as d:
        root = _venv(Path(d), "version = 3.12.1")
        lock = Path(d) / "requirements.lock"
        lock.write_text("numpy==2.4.6\n", encoding="utf-8")
        assert run.needs_install(root, lock) == "no completed install recorded"
        (root / run.MARKER_NAME).write_text(
            json.dumps({"lock": run.lock_digest(lock)}), encoding="utf-8")
        assert run.needs_install(root, lock) is None


def test_changed_dependencies_are_installed_on_the_next_start():
    """After a `git pull` that added a package, nothing reinstalled unless the
    user knew to pass --install."""
    with tempfile.TemporaryDirectory() as d:
        root = _venv(Path(d), "version = 3.12.1")
        lock = Path(d) / "requirements.lock"
        lock.write_text("numpy==2.4.6\n", encoding="utf-8")
        (root / run.MARKER_NAME).write_text(
            json.dumps({"lock": run.lock_digest(lock)}), encoding="utf-8")
        lock.write_text("numpy==2.4.6\npyyaml==6.0.3\n", encoding="utf-8")
        assert run.needs_install(root, lock) == "the dependencies changed since the last install"


def test_requirements_txt_forwards_to_the_lock():
    """An old instruction to `pip install -r requirements.txt` must install the
    locked versions, not resolve fresh ranges on someone's laptop."""
    lines = [l.strip() for l in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.lstrip().startswith("#")]
    assert lines == ["-r requirements.lock"]


def test_the_pip_lock_pins_every_package_and_includes_pyyaml():
    """An unpinned line is a version that differs per laptop; PyYAML is imported
    by the app and used to arrive only as a dependency of uvicorn[standard]."""
    body = [l for l in (ROOT / "requirements.lock").read_text(encoding="utf-8").splitlines()
            if l and not l.startswith((" ", "#"))]
    assert body and all("==" in l for l in body), [l for l in body if "==" not in l]
    assert any(l.startswith("pyyaml==") for l in body)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"  ok    {t.__name__}")
    print(f"\n{len(tests)}/{len(tests)} passed")
