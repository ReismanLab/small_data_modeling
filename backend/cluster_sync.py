"""Bring a descriptor library down from the cluster, and say what is still missing.

orca_descriptors splits its work in two (its README, "On the laptop"):

    cluster   orcadesc submit <LIB>.yaml  ->  <library_dir>/<InChIKey>/conf_N/
                                              optimization.xyz, orca_condensed.json
    laptop    rsync those two files per conformer into DATA/<LIB>, then
              python -m desc_utils.run all --spec specs/<LIB>.yaml

This module is that laptop step, run from the interface, followed by the
connect step `orca_pipeline.install` already does. Nothing here computes a
descriptor and nothing runs on the cluster: the pull is read-only, and the only
program started is the pipeline's own extraction, on this machine.

Two files decide everything, and both already exist for every library:
- the **spec** (`specs/<LIB>.yaml`) gives the library's `name` and `data.root`,
  which is where the geometries must land for the extraction to find them;
- the **library config** (the file handed to `orcadesc submit`) gives
  `library_dir`, where the cluster wrote them, and `smiles`, the list a missing
  molecule has to be added to.

The guards, each of which exists because the failure would be silent:
- **No shell, anywhere.** Every command is an argument list. The host and the
  remote path are still checked against strict patterns, because the REMOTE side
  of rsync hands the path to a login shell, and `--protect-args` cannot be
  relied on: macOS ships openrsync ("rsync version 2.6.9 compatible").
- **One sign-in, relayed and never kept.** Whatever the cluster asks at login -
  a password, a Duo or one-time code, "continue connecting (yes/no)?" - is
  relayed to the interface by an SSH_ASKPASS helper and the answer handed
  straight back to ssh (`AuthSession`). It is held in a 0600 file for the
  instant ssh takes to read it, then deleted; it is never logged, never put in
  job.json or the remembered settings, and never sent anywhere but ssh. The
  sign-in opens one shared connection (ControlMaster) that the dry run and the
  copy reuse, so a cluster with two-factor login asks once, not per command;
  those commands themselves run with BatchMode and cannot prompt or hang.
  A loaded key (`ssh-add`) still works and simply asks nothing.
- **Pull only, no `--delete`.** A geometry that exists here and not on the
  cluster - scratch purged, a library moved - is kept, not erased.
- **Only the two files the extraction reads** (`optimization.xyz`,
  `orca_condensed.json`). A conformer folder also holds the ORCA `.gbw` and
  output files, hundreds of MB a molecule.
- **Every job is recorded** in `data/cluster_sync/<job>/job.json`: the commands,
  the host, the paths, the byte counts, the exit codes and the sha256 of the
  tables the extraction wrote. A library connected this way can be traced to
  the pull that produced it.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from .paths import DATA_DIR
from .provenance import new_id, utc_now

SYNC_DIR = DATA_DIR / "cluster_sync"
SETTINGS = SYNC_DIR / "settings.json"

# The two files a conformer needs for `desc_utils.run`: the geometry and the
# condensed ORCA output. Everything else stays on the cluster.
PULLED_FILES = ("optimization.xyz", "orca_condensed.json")

# An ssh alias or user@host. Letters, digits, dot, dash, underscore, and one @
# - and never a leading dash, which ssh would read as an option (`-oProxyCommand`).
_HOST = re.compile(r"^(?:[A-Za-z0-9][A-Za-z0-9._-]*@)?[A-Za-z0-9][A-Za-z0-9._-]*$")
# A path the remote shell cannot reinterpret: no spaces, quotes, $, ;, |, &, `,
# globs or redirections. `~` is allowed only as the first character.
_PATH = re.compile(r"^~?[A-Za-z0-9._/+-]+$")


class SyncError(ValueError):
    """A refusal with the cause and the fix, shown as it is."""


# --------------------------------------------------------------------------- #
# signing in: ssh's prompts relayed to the interface
# --------------------------------------------------------------------------- #
def _private_dir() -> Path:
    """A 0700 folder for the control socket and the sign-in exchange.

    Under /tmp, not data/: a Unix socket path is limited to ~104 characters on
    macOS, and this project's own path plus ssh's %C hash already exceeds it.
    """
    d = Path(f"/tmp/workbench-ssh-{os.getuid()}") if hasattr(os, "getuid") \
        else Path(os.environ.get("TEMP", ".")) / "workbench-ssh"
    d.mkdir(mode=0o700, exist_ok=True)
    os.chmod(d, 0o700)
    return d


def ssh_control_opts() -> list[str]:
    return ["-o", f"ControlPath={_private_dir()}/%C"]


def is_connected(host: str) -> bool:
    """Is there a signed-in connection to `host` the copy can reuse?"""
    host = check_host(host)
    try:
        r = subprocess.run(["ssh", *ssh_control_opts(), "-O", "check", host],
                           capture_output=True, text=True, timeout=15)
        return r.returncode == 0
    except Exception:                                # noqa: BLE001
        return False


def disconnect(host: str) -> bool:
    host = check_host(host)
    subprocess.run(["ssh", *ssh_control_opts(), "-O", "exit", host],
                   capture_output=True, text=True, timeout=15)
    return not is_connected(host)


# ssh runs this for every question it would have asked at a terminal, with the
# question as its argument. It writes the question to a file the server shows,
# waits for the answer file, prints it to ssh and deletes it. Nothing else.
ASKPASS = """#!{python}
import json, os, sys, time
from pathlib import Path
d = Path(os.environ["WORKBENCH_ASKPASS_DIR"])
n = len(list(d.glob("prompt-*.json")))
(d / f"prompt-{{n}}.json").write_text(json.dumps({{"prompt": sys.argv[1] if len(sys.argv) > 1 else ""}}), encoding="utf-8")
answer = d / f"answer-{{n}}"
t0 = time.time()
while not answer.exists():
    if time.time() - t0 > 300 or (d / "cancel").exists():
        sys.exit(1)
    time.sleep(0.2)
value = answer.read_text(encoding="utf-8")   # not the locale: a non-ASCII password on Windows
answer.unlink()
sys.stdout.write(value + "\\n")
"""

ANSWER_TIMEOUT_S = 300


class AuthSession:
    """One sign-in to one host: start ssh, relay its questions, report the end.

    The ssh is `-N -f` with ControlMaster: once signed in it forks a background
    connection that persists 15 idle minutes, and every later rsync rides on it
    without asking again.
    """
    _all: dict[str, "AuthSession"] = {}

    def __init__(self, host: str):
        self.host = check_host(host)
        if not self.host:
            raise SyncError("Signing in needs a host; a local folder needs none.")
        self.id = new_id("auth")
        self.dir = Path(tempfile.mkdtemp(prefix="auth-", dir=_private_dir()))
        os.chmod(self.dir, 0o700)
        helper = self.dir / "askpass.py"
        helper.write_text(ASKPASS.format(python=sys.executable), encoding="utf-8")
        os.chmod(helper, 0o700)
        self.helper = helper
        self.status = "starting"
        self.error = None
        AuthSession._all[self.id] = self
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        env = {**os.environ, "SSH_ASKPASS": str(self.helper),
               "SSH_ASKPASS_REQUIRE": "force", "DISPLAY": os.environ.get("DISPLAY", ":0"),
               "WORKBENCH_ASKPASS_DIR": str(self.dir)}
        # stderr to a file, not a pipe: with -f the backgrounded connection keeps
        # the descriptor open, and reading a pipe would wait for it forever.
        err = self.dir / "stderr.txt"
        try:
            with err.open("w", encoding="utf-8") as fh:
                code = subprocess.run(
                    ["ssh", *ssh_control_opts(), "-o", "ControlMaster=yes",
                     "-o", "ControlPersist=15m", "-o", "ConnectTimeout=15",
                     "-o", "NumberOfPasswordPrompts=1", "-N", "-f", self.host],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=fh, env=env, timeout=ANSWER_TIMEOUT_S + 60).returncode
            text = err.read_text(encoding="utf-8", errors="replace")
            if code == 0 and is_connected(self.host):
                self.status = "connected"
            else:
                self.status = "failed"
                self.error = explain_ssh_failure(text) + (f"\n\n{text[-800:]}" if text else "")
        except subprocess.TimeoutExpired:
            self.status, self.error = "failed", "No answer was given in time."
        except FileNotFoundError:
            self.status, self.error = "failed", "ssh is not installed on this machine."
        finally:
            (self.dir / "cancel").touch()
            self._cleanup()

    def _pending(self) -> tuple[int, str] | None:
        """The question ssh is waiting on, if any."""
        for p in sorted(self.dir.glob("prompt-*.json"),
                        key=lambda q: int(q.stem.split("-")[1])):
            n = int(p.stem.split("-")[1])
            if not (self.dir / f"answered-{n}").exists():
                try:
                    return n, json.loads(p.read_text(encoding="utf-8"))["prompt"]
                except Exception:                    # noqa: BLE001
                    return n, ""
        return None

    def state(self) -> dict:
        out = {"auth_id": self.id, "host": self.host, "status": self.status}
        if self.status in ("starting", "waiting"):
            pend = self._pending() if self.dir.exists() else None
            if pend:
                self.status = "waiting"
                # The question is the cluster's own text, shown as text. Whether
                # to hide what is typed is the interface's call: always.
                out.update(status="waiting", prompt=pend[1], n=pend[0])
        if self.error:
            out["error"] = self.error
        return out

    def answer(self, n: int, value: str) -> None:
        """Hand one answer to ssh. Written 0600, read and deleted by the helper.
        The value is never logged, returned or kept here."""
        pend = self._pending()
        if not pend or pend[0] != n:
            raise SyncError("That question is no longer waiting for an answer.")
        tmp = self.dir / f".answer-{n}"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(str(value))
        (self.dir / f"answered-{n}").touch()
        os.replace(tmp, self.dir / f"answer-{n}")   # appears whole, never half-written

    def cancel(self) -> None:
        (self.dir / "cancel").touch()

    def _cleanup(self):
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    @classmethod
    def get(cls, auth_id: str) -> "AuthSession":
        s = cls._all.get(auth_id)
        if s is None:
            raise SyncError("That sign-in has ended. Press Connect again.")
        return s


# --------------------------------------------------------------------------- #
# reading the two files
# --------------------------------------------------------------------------- #
def _yaml(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:                       # pragma: no cover
        raise SyncError("Reading a spec or library config needs PyYAML - "
                        "pip install pyyaml") from exc
    if not path.is_file():
        raise SyncError(f"{path} does not exist.")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise SyncError(f"{path} is not a YAML mapping.")
    return data


def read_spec(path: str | Path) -> dict:
    """The library name and where its geometries have to be."""
    path = Path(path).expanduser()
    spec = _yaml(path)
    name = spec.get("name")
    root = (spec.get("data") or {}).get("root")
    if not name:
        raise SyncError(f"{path.name} has no `name`, so the tables it produces "
                        f"cannot be found afterwards. Add `name: <LIB>`.")
    if not root:
        raise SyncError(f"{path.name} has no `data.root`, so there is nowhere to "
                        f"put the geometries where the extraction will look. Add "
                        f"`data: {{root: DATA/{name}}}`.")
    return {"name": str(name), "data_root": str(root), "path": str(path)}


def read_library_config(path: str | Path) -> dict:
    """Where the cluster wrote the library, and the SMILES list it was built from.

    Relative paths resolve against the config file - the config's own first line
    says so - which is right for a mounted path and wrong for a cluster one, so
    `remote_library_dir` refuses a relative path when a host is given.
    """
    path = Path(path).expanduser()
    cfg = _yaml(path)
    lib = cfg.get("library_dir")
    if not lib:
        raise SyncError(f"{path.name} has no `library_dir`. That is the folder on "
                        f"the cluster the conformers were written to.")
    smiles = cfg.get("smiles")
    resolve = lambda p: str(p) if Path(str(p)).is_absolute() or str(p).startswith("~") \
        else str((path.parent / str(p)).resolve())
    return {"library_dir": str(lib),
            "library_dir_resolved": resolve(lib),
            "library_dir_is_absolute": Path(str(lib)).is_absolute()
                                       or str(lib).startswith("~"),
            "smiles_file": resolve(smiles) if smiles else None,
            "smiles_file_as_written": str(smiles) if smiles else None,
            "path": str(path)}


# --------------------------------------------------------------------------- #
# building the commands
# --------------------------------------------------------------------------- #
def check_host(host: str | None) -> str | None:
    host = (host or "").strip()
    if not host:
        return None
    if not _HOST.match(host):
        raise SyncError(f"'{host}' is not a host name this app will pass to ssh. "
                        f"Use the name from your ~/.ssh/config, or user@host, with "
                        f"no spaces or punctuation.")
    return host


def check_remote_path(path: str) -> str:
    path = (path or "").strip()
    if not path:
        raise SyncError("No library folder was given.")
    if not _PATH.match(path) or ".." in Path(path).parts or path.startswith("-"):
        raise SyncError(
            f"'{path}' contains characters the cluster's shell could reinterpret "
            f"(spaces, quotes, $, ;, *, and so on) or a '..'. Rename the folder, "
            f"or mount it and use the local path.")
    return path.rstrip("/")


def rsync_command(host: str | None, library_dir: str, repo: str | Path,
                  data_root: str, dry_run: bool = False) -> tuple[list[str], str]:
    """The pull, as an argument list, and the folder it fills.

    The orca_descriptors README writes it with no slash after the library folder
    and `DATA/` as the destination, so `<cluster>/.../LNiH2_library_002` arrives
    as `DATA/LNiH2_library_002`. That holds only when the two folder names agree;
    when they do not (a library computed under one name and specced under
    another), the contents are copied INTO `data.root` instead, which is where
    the extraction looks either way.
    """
    host = check_host(host)
    src = check_remote_path(library_dir) if host else str(Path(library_dir).expanduser())
    dest_root = (Path(repo).expanduser() / data_root).resolve()
    if Path(src.rstrip("/")).name == dest_root.name:
        source, dest = src.rstrip("/"), str(dest_root.parent) + "/"
    else:
        source, dest = src.rstrip("/") + "/", str(dest_root) + "/"
    cmd = ["rsync", "-az", "--stats"]
    if dry_run:
        cmd.append("--dry-run")
    cmd += ["--include=*/"] + [f"--include={f}" for f in PULLED_FILES] + ["--exclude=*"]
    if host:
        # Through the connection the sign-in opened (ControlPath), and with
        # BatchMode so that, if it has closed, this fails at once with "connect
        # again" rather than waiting on a prompt nobody can see.
        cmd += ["-e", "ssh " + " ".join(ssh_control_opts()) +
                " -o ControlMaster=no -o BatchMode=yes -o ConnectTimeout=15"]
        source = f"{host}:{source}"
    cmd += [source, dest]
    return cmd, str(dest_root)


def extract_command(python: str, spec_path: str, jobs: int = 4) -> list[str]:
    """The pipeline's own extraction, with its own interpreter.

    `gp_env` pins numpy, morfeus and DescriPyTor's dependencies; this app's venv
    pins scikit-learn and pandas for a different reason. They are not the same
    environment and must not be made into one.
    """
    if not python or not Path(python).expanduser().is_file():
        raise SyncError(
            "The orca_descriptors environment (gp_env) was not found. Give the "
            "path to its python, e.g. ~/miniconda3/envs/gp_env/bin/python - "
            "`conda env list` prints where it lives.")
    jobs = max(1, min(int(jobs or 1), os.cpu_count() or 4))
    return [str(Path(python).expanduser()), "-m", "desc_utils.run", "all",
            "--spec", str(spec_path), "--jobs", str(jobs)]


_SIZE = re.compile(r"([\d.,]+)\s*([KMGT]?)(?:B|bytes)\b", re.I)


def parse_stats(text: str) -> dict:
    """File count and bytes from `rsync --stats`, for GNU rsync and openrsync.

    GNU rsync writes "Total transferred file size: 1,234 bytes"; openrsync, which
    macOS ships, writes "Total transferred file size: 5 B" and may scale to K/M.
    """
    def number(line_start: str):
        for line in text.splitlines():
            if line.strip().lower().startswith(line_start):
                tail = line.split(":", 1)[1]
                m = _SIZE.search(tail)
                if m:
                    v = float(m.group(1).replace(",", ""))
                    return int(v * {"": 1, "K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}
                               [m.group(2).upper()])
                m = re.search(r"[\d,]+", tail)
                return int(m.group(0).replace(",", "")) if m else None
        return None
    return {"n_files_to_transfer": number("number of regular files transferred")
                                   or number("number of files transferred"),
            "bytes_to_transfer": number("total transferred file size"),
            "n_files_seen": number("number of files")}


# --------------------------------------------------------------------------- #
# what this machine has
# --------------------------------------------------------------------------- #
def ssh_hosts() -> list[str]:
    """The `Host` names in ~/.ssh/config, wildcards left out.

    Only those names are read. The rest of the file - users, key paths, proxies
    - is none of this app's business and is not parsed, stored or sent.
    """
    cfg = Path.home() / ".ssh" / "config"
    if not cfg.is_file():
        return []
    names = []
    for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0].lower() == "host":
            names += [h for h in parts[1:] if not any(c in h for c in "*?!")]
    return sorted(set(names))


def find_env_python(name: str = "gp_env") -> str | None:
    """The python of a conda environment, without needing conda on PATH.

    The server is often started from a shell where conda was never activated, so
    `conda env list` is tried last; the usual install locations come first.
    """
    bases = [os.environ.get("CONDA_PREFIX_1"), os.environ.get("CONDA_ROOT"),
             str(Path.home() / "miniconda3"), str(Path.home() / "anaconda3"),
             str(Path.home() / "miniforge3"), str(Path.home() / "mambaforge"),
             "/opt/homebrew/Caskroom/miniconda/base", "/opt/miniconda3",
             "/opt/conda"]
    exe = os.environ.get("CONDA_EXE")
    if exe:
        bases.insert(0, str(Path(exe).parent.parent))
    for b in bases:
        if not b:
            continue
        for py in (Path(b) / "envs" / name / "bin" / "python",
                   Path(b) / "envs" / name / "python.exe"):
            if py.is_file():
                return str(py)
    try:
        out = subprocess.run(["conda", "env", "list", "--json"], capture_output=True,
                             text=True, timeout=20)
        for p in json.loads(out.stdout or "{}").get("envs", []):
            if Path(p).name == name and (Path(p) / "bin" / "python").is_file():
                return str(Path(p) / "bin" / "python")
    except Exception:                                # noqa: BLE001
        pass
    return None


def list_specs(repo: str | Path) -> list[dict]:
    """Every spec in the repository, with the library it names."""
    repo = Path(repo).expanduser()
    out = []
    for p in sorted((repo / "specs").glob("*.y*ml")):
        try:
            s = read_spec(p)
            out.append({"file": p.name, "name": s["name"], "data_root": s["data_root"]})
        except Exception as exc:                     # noqa: BLE001
            out.append({"file": p.name, "error": str(exc)})
    return out


def list_configs(repo: str | Path) -> list[str]:
    repo = Path(repo).expanduser()
    return [p.name for p in sorted((repo / "configs").glob("*.y*ml"))]


# --------------------------------------------------------------------------- #
# remembered settings, so "Sync and re-extract" needs no retyping
# --------------------------------------------------------------------------- #
def load_settings() -> dict:
    try:
        return json.loads(SETTINGS.read_text(encoding="utf-8"))
    except Exception:                                # noqa: BLE001
        return {}


def remember(library: str, settings: dict) -> None:
    SYNC_DIR.mkdir(parents=True, exist_ok=True)
    allv = load_settings()
    allv[library] = {k: settings.get(k) for k in
                     ("repo", "spec", "config", "host", "library_dir", "python",
                      "jobs", "key")}
    SETTINGS.write_text(json.dumps(allv, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- #
# planning and running
# --------------------------------------------------------------------------- #
def resolve(params: dict) -> dict:
    """Everything a job needs, checked, from what the form sent."""
    repo = Path(params.get("repo") or "").expanduser()
    if not (repo / "specs").is_dir():
        raise SyncError(f"{repo} has no specs/ folder, so it is not an "
                        f"orca_descriptors repository.")
    spec_path = Path(params.get("spec") or "")
    if not spec_path.is_absolute():
        spec_path = repo / "specs" / spec_path
    spec = read_spec(spec_path)
    host = check_host(params.get("host"))
    lib = (params.get("library_dir") or "").strip()
    cfg = None
    if params.get("config"):
        cfg_path = Path(params["config"]).expanduser()
        if not cfg_path.is_absolute():
            cfg_path = repo / "configs" / cfg_path
        cfg = read_library_config(cfg_path)
        if not lib:
            if host and not cfg["library_dir_is_absolute"]:
                raise SyncError(
                    f"{cfg_path.name} gives library_dir as the relative path "
                    f"'{cfg['library_dir']}', which only means something next to "
                    f"the config file. Type the absolute path on the cluster "
                    f"(the config's own comment suggests "
                    f"/groups/ReismanLab/DATA/orca/<LIB>).")
            lib = cfg["library_dir"] if host else cfg["library_dir_resolved"]
    if not lib:
        raise SyncError("Give the library config, or type the library folder.")
    pull, dest = rsync_command(host, lib, repo, spec["data_root"])
    plan, _ = rsync_command(host, lib, repo, spec["data_root"], dry_run=True)
    return {"repo": str(repo), "spec": spec, "config": cfg, "host": host,
            "library_dir": lib, "dest": dest, "pull": pull, "dry_run": plan,
            "python": params.get("python") or find_env_python(),
            "jobs": int(params.get("jobs") or 4),
            "key": (params.get("key") or "").strip() or spec["name"]}


def _run(cmd: list[str], cwd: str | None = None, timeout: int | None = None,
         log: Path | None = None) -> tuple[int, str]:
    """One command, no shell, output kept. A missing program is a refusal."""
    try:
        if log is None:
            r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                               timeout=timeout)
            return r.returncode, (r.stdout or "") + (r.stderr or "")
        with log.open("a", encoding="utf-8") as fh:
            fh.write(f"\n$ {' '.join(cmd)}\n")
            fh.flush()
            r = subprocess.run(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT,
                               text=True, timeout=timeout)
        return r.returncode, log.read_text(encoding="utf-8")[-4000:]
    except FileNotFoundError as exc:
        raise SyncError(f"'{cmd[0]}' is not installed on this machine.") from exc
    except subprocess.TimeoutExpired as exc:
        raise SyncError(f"'{cmd[0]}' did not finish within {timeout} s.") from exc


def explain_ssh_failure(output: str) -> str:
    low = output.lower()
    if "permission denied" in low or "batchmode" in low or "passphrase" in low:
        return ("The cluster did not accept the sign-in, or the connection it "
                "opened has closed. Press Connect again and answer what the "
                "cluster asks.")
    if "could not resolve" in low or "name or service not known" in low:
        return "That host name does not resolve. Use the name from ~/.ssh/config."
    if "timed out" in low:
        return "The cluster did not answer in 15 s. Check the VPN, then retry."
    if "no such file" in low:
        return "That library folder does not exist on the cluster."
    return "rsync failed - its output is below."


def require_connection(host: str | None) -> None:
    if host and not is_connected(host):
        raise SyncError(f"Not signed in to {host}. Press Connect and answer what "
                        f"the cluster asks; the copy then reuses that connection.")


def plan(params: dict) -> dict:
    """What a pull would move, before anything is moved."""
    r = resolve(params)
    require_connection(r["host"])
    code, out = _run(r["dry_run"], timeout=120)
    if code != 0:
        raise SyncError(f"{explain_ssh_failure(out)}\n\n{out[-1500:]}")
    return {**{k: r[k] for k in ("host", "library_dir", "dest", "python", "jobs", "key")},
            "library": r["spec"]["name"], "spec": r["spec"]["path"],
            "smiles_file": (r["config"] or {}).get("smiles_file"),
            "commands": {"pull": r["pull"],
                         "extract": extract_command(r["python"], r["spec"]["path"],
                                                    r["jobs"]) if r["python"] else None},
            "python_found": bool(r["python"]),
            "writes_into": [r["dest"], f"{r['repo']}/<date>_{r['spec']['name']}_*.csv"],
            **parse_stats(out)}


_JOBS: dict[str, dict] = {}
_LOCK = threading.Lock()


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _newest_tables(repo: Path, name: str) -> dict:
    out = {}
    for kind in ("descriptors", "atom_numbering_results", "combined_descriptors",
                 "conformers_to_check"):
        found = sorted(repo.glob(f"*_{name}_{kind}.csv"))
        if found:
            out[kind] = found[-1]
    return out


def start(params: dict, connect: bool = True) -> dict:
    """Pull, extract, connect - in a background thread, polled by job id."""
    r = resolve(params)
    require_connection(r["host"])
    if not r["python"]:
        extract_command(None, "", 1)                 # raises with the fix
    name = r["spec"]["name"]
    with _LOCK:
        for j in _JOBS.values():
            if j["library"] == name and j["status"] == "running":
                raise SyncError(f"{name} is already being synced (job {j['job_id']}).")
        job_id = new_id("sync")
        d = SYNC_DIR / job_id
        d.mkdir(parents=True, exist_ok=True)
        job = {"job_id": job_id, "library": name, "key": r["key"],
               "status": "running", "stage": "pull", "started_utc": utc_now(),
               "host": r["host"], "library_dir": r["library_dir"],
               "repo": r["repo"], "spec": r["spec"]["path"], "dest": r["dest"],
               "commands": {"pull": r["pull"],
                            "extract": extract_command(r["python"], r["spec"]["path"],
                                                       r["jobs"])},
               "steps": [], "log": str(d / "log.txt")}
        _JOBS[job_id] = job
    remember(name, {**params, "python": r["python"], "key": r["key"]})
    threading.Thread(target=_work, args=(job, r, connect), daemon=True).start()
    return dict(job)


def _save(job: dict) -> None:
    (SYNC_DIR / job["job_id"] / "job.json").write_text(
        json.dumps(job, indent=2, default=str), encoding="utf-8")


def _work(job: dict, r: dict, connect: bool) -> None:
    log = Path(job["log"])
    repo = Path(r["repo"])
    try:
        # Create the folder rsync writes INTO (its last argument), never the
        # library folder it creates itself: pre-creating DATA/<LIB> made macOS's
        # openrsync fail with "unable to escalate mode" (exit 23) on a folder
        # it had not made.
        Path(r["pull"][-1]).mkdir(parents=True, exist_ok=True)
        code, out = _run(r["pull"], log=log)
        job["steps"].append({"stage": "pull", "exit_code": code, **parse_stats(out)})
        if code != 0:
            raise SyncError(explain_ssh_failure(out))
        job["stage"] = "extract"; _save(job)
        before = {k: str(v) for k, v in _newest_tables(repo, r["spec"]["name"]).items()}
        code, out = _run(job["commands"]["extract"], cwd=str(repo), log=log)
        job["steps"].append({"stage": "extract", "exit_code": code})
        if code != 0:
            raise SyncError("The extraction failed - the last lines of its output "
                            "are in the log below. Nothing was connected.")
        tables = _newest_tables(repo, r["spec"]["name"])
        job["tables"] = {k: {"path": str(v), "sha256": _sha256(v),
                             "new": str(v) != before.get(k)} for k, v in tables.items()}
        if connect:
            job["stage"] = "connect"; _save(job)
            from . import orca_pipeline
            job["connected"] = orca_pipeline.install(r["repo"], r["spec"]["name"],
                                                     r["key"])
        job["status"] = "done"; job["stage"] = "done"
    except Exception as exc:                         # noqa: BLE001
        job["status"] = "failed"
        job["error"] = str(exc)
    finally:
        job["finished_utc"] = utc_now()
        try:
            job["log_tail"] = log.read_text(encoding="utf-8")[-3000:]
        except Exception:                            # noqa: BLE001
            job["log_tail"] = ""
        _save(job)


def status(job_id: str) -> dict:
    job = _JOBS.get(job_id)
    if job is None:
        p = SYNC_DIR / job_id / "job.json"
        if not re.match(r"^[A-Za-z0-9_-]+$", job_id) or not p.is_file():
            raise SyncError(f"No sync job '{job_id}'.")
        return json.loads(p.read_text(encoding="utf-8"))
    out = dict(job)
    try:
        out["log_tail"] = Path(job["log"]).read_text(encoding="utf-8")[-3000:]
    except Exception:                                # noqa: BLE001
        out["log_tail"] = ""
    return out


# --------------------------------------------------------------------------- #
# the gaps window
# --------------------------------------------------------------------------- #
def smiles_file_lines(absent: list[dict], names: dict[str, str]) -> list[str]:
    """Lines for an orcadesc `smiles:` file: SMILES, a space, an optional name.

    Only molecules diagnosed as GENUINELY absent. One found under another
    stereochemistry, tautomer or salt form is already in the library - computing
    it again would add a duplicate under a second key, and the fix for it is the
    folding or the input, not the cluster.
    """
    out = []
    for item in absent:
        if item.get("cause"):
            continue
        smi = item.get("query")
        if not smi:
            continue
        name = re.sub(r"\s+", "_", str(names.get(smi, "")).strip())
        out.append(f"{smi} {name}".rstrip())
    return out


def conformer_problems(repo: str | Path, name: str, inchikeys: set[str]) -> dict:
    """Why the pipeline itself flagged conformers of these molecules, if it did.

    `<date>_<LIB>_conformers_to_check.csv` lists every conformer that could not
    be numbered or whose ORCA job did not finish; a molecule with blank
    descriptors usually has its reason there.
    """
    import pandas as pd
    t = _newest_tables(Path(repo).expanduser(), name).get("conformers_to_check")
    if t is None:
        return {}
    df = pd.read_csv(t, encoding="utf-8")
    out: dict[str, list[str]] = {}
    for _, row in df.iterrows():
        parts = Path(str(row.get("path", ""))).parts
        key = next((p for p in parts if p in inchikeys), None)
        if key:
            out.setdefault(key, []).append(
                f"{parts[-1]}: {row.get('reason', '')}"
                + (f" ({row.get('numbering_notes')})"
                   if isinstance(row.get("numbering_notes"), str) else ""))
    return {"table": str(t), "by_molecule": out}
