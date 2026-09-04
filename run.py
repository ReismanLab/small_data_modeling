"""Start the app, on any platform.

`run.sh` is bash and hard-codes `.venv/bin/python`, which is
`.venv\\Scripts\\python.exe` on Windows - so this is the portable entry point.
Same behaviour: create the virtual environment on first run, install
requirements, serve on 127.0.0.1:8000.

    python run.py                 # start it
    python run.py --install       # reinstall requirements first
    python run.py --port 8011     # somewhere else

Deliberately standard library only, and deliberately not clever: it has to work
on a machine where nothing is installed yet, which is exactly when a missing
dependency is least helpful.
"""
from __future__ import annotations

import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"


def venv_python(root: Path = VENV) -> Path:
    """The interpreter inside the virtual environment.

    Windows puts it in `Scripts\\python.exe`; POSIX in `bin/python`. This one
    difference is why `run.sh` cannot be the only entry point.
    """
    if os.name == "nt":
        return root / "Scripts" / "python.exe"
    return root / "bin" / "python"


def main(argv: list[str]) -> int:
    args = list(argv)
    install = "--install" in args
    if install:
        args.remove("--install")
    port = "8000"
    if "--port" in args:
        i = args.index("--port")
        try:
            port = args[i + 1]
        except IndexError:
            print("--port needs a number, e.g. --port 8011")
            return 2
        del args[i:i + 2]

    py = venv_python()
    if not py.exists():
        print(f"Creating the virtual environment in {VENV.name} ...")
        # `with_pip=True` matters: some Linux distributions ship a python
        # without ensurepip, and the failure is much clearer here than as a
        # missing `pip` three lines later.
        try:
            venv.EnvBuilder(with_pip=True).create(VENV)
        except Exception as e:
            print(f"Could not create it: {e}\n"
                  f"On Debian or Ubuntu you may need: "
                  f"sudo apt install python3-venv")
            return 1
        install = True

    if install:
        print("Installing requirements ...")
        r = subprocess.run([str(py), "-m", "pip", "install", "--upgrade", "pip"],
                           cwd=ROOT)
        r = subprocess.run([str(py), "-m", "pip", "install", "-r",
                            str(ROOT / "requirements.txt")], cwd=ROOT)
        if r.returncode:
            print("The install failed - see the output above.")
            return r.returncode

    print(f"\n  Open your browser at:  http://127.0.0.1:{port}\n")
    # Not `exec`: Windows has no execve that replaces the process usefully, so
    # this stays as the parent and forwards Ctrl-C.
    try:
        return subprocess.run(
            [str(py), "-m", "uvicorn", "backend.main:app",
             "--host", "127.0.0.1", "--port", str(port)] + args,
            cwd=ROOT).returncode
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
