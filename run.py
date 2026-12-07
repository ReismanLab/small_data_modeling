"""Start the app, on any platform.

    python3 run.py                 # start it (installs on first run)
    python3 run.py --install       # reinstall everything first
    python3 run.py --port 8011     # somewhere else
    python3 run.py --pip           # ignore uv even if it is installed

It installs the exact versions in the lock files, into `.venv/` inside the
project, and then serves on 127.0.0.1. Two ways, in order of preference:

1. **uv**, if it is installed. uv fetches a suitable Python by itself, so it
   does not matter which Python the laptop has - that was the cause of most
   failed installs. `uv sync` also brings `.venv` up to date on every start,
   which is quick when nothing changed.
2. **pip**, otherwise. Then this script has to find a supported Python
   itself, and it remembers in `.venv` which lock file it installed, so that a
   failed install is retried and a `git pull` that changed the dependencies is
   installed on the next start.

Deliberately standard library only, and written to run even under an old
Python (macOS's own `python3` is 3.9): it has to work on a machine where
nothing is installed yet, which is exactly when a missing dependency is least
helpful.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
LOCK = ROOT / "requirements.lock"
MARKER_NAME = ".ligandlab-install.json"

# Keep in step with `requires-python` in pyproject.toml. The upper bound is
# real: scikit-learn 1.7.2 (pinned) has no wheels for 3.15, and pip then tries
# to compile it and fails with an error that never mentions the Python version.
MIN_PYTHON = (3, 11)
MAX_PYTHON = (3, 14)
SUPPORTED = f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]} to {MAX_PYTHON[0]}.{MAX_PYTHON[1]}"

UV_INSTALL = {
    "nt": 'powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"',
    "posix": "curl -LsSf https://astral.sh/uv/install.sh | sh",
}


def venv_python(root: Path = VENV) -> Path:
    """The interpreter inside the virtual environment.

    Windows puts it in `Scripts\\python.exe`; POSIX in `bin/python`. This one
    difference is why `run.sh` cannot be the only entry point.
    """
    if os.name == "nt":
        return root / "Scripts" / "python.exe"
    return root / "bin" / "python"


def supported(version: tuple) -> bool:
    return MIN_PYTHON <= tuple(version[:2]) <= MAX_PYTHON


def venv_version(root: Path = VENV) -> tuple | None:
    """The Python version a virtual environment was made with, from pyvenv.cfg.

    The standard library writes `version = 3.11.15`, uv writes
    `version_info = 3.14.4`. Read without running the interpreter, because a
    venv whose Python has since been uninstalled cannot be run at all.
    """
    cfg = root / "pyvenv.cfg"
    if not cfg.exists():
        return None
    for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
        key, _, value = line.partition("=")
        if key.strip() in ("version", "version_info"):
            try:
                return tuple(int(p) for p in value.strip().split(".")[:2])
            except ValueError:
                return None
    return None


def lock_digest(lock: Path = LOCK) -> str:
    return hashlib.sha256(lock.read_bytes()).hexdigest()[:16]


def needs_install(root: Path = VENV, lock: Path = LOCK) -> str | None:
    """Why the pip path must (re)install, or None if `.venv` is current.

    The marker is written only after an install succeeds. Before it existed,
    a first install that failed left `.venv/bin/python` behind, every later
    start took that as "installed", and the user got ModuleNotFoundError
    indefinitely - even after installing a correct Python.
    """
    marker = root / MARKER_NAME
    if not marker.exists():
        return "no completed install recorded"
    try:
        recorded = json.loads(marker.read_text(encoding="utf-8")).get("lock")
    except (OSError, ValueError):
        return "the install record is unreadable"
    if recorded != lock_digest(lock):
        return "the dependencies changed since the last install"
    return None


def find_uv() -> str | None:
    found = shutil.which("uv")
    if found:
        return found
    # The installer puts it here, but a terminal opened before the install
    # does not have that folder on its PATH yet.
    for p in (Path.home() / ".local" / "bin" / "uv",
              Path.home() / ".cargo" / "bin" / "uv",
              Path.home() / ".local" / "bin" / "uv.exe"):
        if p.exists():
            return str(p)
    return None


def find_python() -> list[str] | None:
    """A command that runs a supported Python, or None.

    The Python running this script first; then versioned names on the PATH,
    newest first; then the Windows `py` launcher. On macOS `python3` is
    usually Apple's 3.9, while python.org and Homebrew installs add
    `python3.12` etc. beside it - which is why looking is worth it.
    """
    if supported(sys.version_info):
        return [sys.executable]
    minors = range(MAX_PYTHON[1], MIN_PYTHON[1] - 1, -1)
    for m in minors:
        exe = shutil.which(f"python3.{m}")
        if exe:
            return [exe]
    if os.name == "nt" and shutil.which("py"):
        for m in minors:
            cmd = ["py", f"-3.{m}"]
            if subprocess.run(cmd + ["-c", "pass"], capture_output=True).returncode == 0:
                return cmd
    return None


def no_python_message() -> str:
    here = ".".join(map(str, sys.version_info[:3]))
    return (
        f"\nThis app needs Python {SUPPORTED}; this is Python {here}, and no "
        f"other suitable Python was found.\n\n"
        f"Easiest fix - install uv, which fetches the right Python by itself:\n"
        f"    {UV_INSTALL['nt' if os.name == 'nt' else 'posix']}\n"
        f"then open a NEW terminal and run this again.\n\n"
        f"Or install Python 3.12 from https://www.python.org/downloads/ "
        f"(not 3.15: it is too new for scikit-learn 1.7.2) and run this "
        f"again.\n")


def install_with_uv(uv: str, force: bool) -> int:
    print("Setting up with uv (it fetches a suitable Python if needed) ...")
    # --frozen: install the lock exactly, never re-resolve on a user's laptop.
    # --inexact: keep packages installed by hand beside it (robert, rxnfp),
    #   which a plain sync would remove as "not in the lock".
    # --no-dev: Jupyter is for developers, not for running the app.
    cmd = [uv, "sync", "--frozen", "--inexact", "--no-dev"]
    if force:
        cmd.append("--reinstall")
    return subprocess.run(cmd, cwd=ROOT).returncode


def install_with_pip(force: bool) -> int:
    have = venv_version()
    if VENV.exists() and (have is None or not supported(have)):
        made = ".".join(map(str, have)) if have else "an unknown Python"
        print(f"The existing {VENV.name} was made with {made}, which this app "
              f"cannot use. Rebuilding it.")
        shutil.rmtree(VENV)

    if not venv_python().exists():
        base = find_python()
        if base is None:
            print(no_python_message())
            return 1
        print(f"Creating the virtual environment in {VENV.name} ...")
        r = subprocess.run(base + ["-m", "venv", str(VENV)], cwd=ROOT)
        if r.returncode or not venv_python().exists():
            print("Could not create it. On Debian or Ubuntu you may need: "
                  "sudo apt install python3-venv")
            return 1

    why = "requested with --install" if force else needs_install()
    if why is None:
        return 0
    print(f"Installing the locked dependencies ({why}) ...")
    py = str(venv_python())
    subprocess.run([py, "-m", "pip", "install", "--upgrade", "pip"], cwd=ROOT)
    r = subprocess.run([py, "-m", "pip", "install", "-r", str(LOCK)], cwd=ROOT)
    if r.returncode:
        print("\nThe install failed - see the output above. Nothing was "
              "recorded, so the next start will try again.")
        return r.returncode
    v = venv_version()
    (VENV / MARKER_NAME).write_text(
        json.dumps({"lock": lock_digest(),
                    "python": ".".join(map(str, v)) if v else None}),
        encoding="utf-8")
    return 0


def main(argv: list[str]) -> int:
    args = list(argv)
    force = "--install" in args
    if force:
        args.remove("--install")
    use_pip = "--pip" in args
    if use_pip:
        args.remove("--pip")
    port = "8000"
    if "--port" in args:
        i = args.index("--port")
        try:
            port = args[i + 1]
        except IndexError:
            print("--port needs a number, e.g. --port 8011")
            return 2
        del args[i:i + 2]

    uv = None if use_pip else find_uv()
    code = install_with_uv(uv, force) if uv else install_with_pip(force)
    if code:
        return code

    print(f"\n  Open your browser at:  http://127.0.0.1:{port}\n")
    # Not `exec`: Windows has no execve that replaces the process usefully, so
    # this stays as the parent and forwards Ctrl-C.
    try:
        return subprocess.run(
            [str(venv_python()), "-m", "uvicorn", "backend.main:app",
             "--host", "127.0.0.1", "--port", str(port)] + args,
            cwd=ROOT).returncode
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
