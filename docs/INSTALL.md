# Installing the reaction correlation workbench

Everything here is for someone who has never installed a Python program. If you
have, the short version is: Python 3.11+, `git clone`, `python3 run.py`, open
<http://127.0.0.1:8000>.

When it is running, the [user guide](USER_GUIDE.md) walks through a first
analysis with the PyOx example in this repository.

You need **Python 3.11 or newer** and nothing else. Everything the app uses is
installed into a virtual environment inside the project folder, so nothing is
added to your system Python and uninstalling is deleting the folder.

If you have never used a terminal: on macOS open **Terminal** (⌘-space, type
"terminal"); on Windows open **PowerShell** (Start menu, type "powershell"); on
Linux open your usual one. Every command below is typed there, one line at a
time, pressing Return after each.

## 1. Check you have Python

```bash
python3 --version
```

On Windows use `python --version`. You want `3.11` or higher. If the command is
not found, or the number is lower, install Python from
[python.org/downloads](https://www.python.org/downloads/) - on Windows tick
**"Add python.exe to PATH"** on the first screen of the installer, which is the
one step that is easy to miss and the one that causes "python is not
recognized" later. Then close the terminal, open a new one, and check again.

## 2. Check you have git

git is what fetches the code and, later, updates it with one command. Most
machines that have never been used for programming do not have it.

```bash
git --version
```

Any version will do - if it prints a number, skip to the next step. If it is
not found, install it in the terminal:

**macOS.** Apple ships git with the command line developer tools, and asking
for git is enough to be offered them:

```bash
xcode-select --install
```

A dialog box appears; click **Install** and wait (a few minutes). If you have
[Homebrew](https://brew.sh), `brew install git` works too and gives you a newer
git than Apple's.

**Windows.** In PowerShell:

```powershell
winget install --id Git.Git -e
```

Then **close PowerShell and open a new one** - a newly installed program is not
on the PATH of a window that was already open, which is the usual reason
`git --version` still fails right after installing. If `winget` is not found
(Windows 10 without the App Installer), download the installer from
[git-scm.com/download/win](https://git-scm.com/download/win) and accept every
default.

**Linux.** Whichever matches your distribution:

```bash
sudo apt install git            # Debian, Ubuntu
sudo dnf install git            # Fedora, RHEL
sudo pacman -S git              # Arch
```

Check it took:

```bash
git --version
```

You do not need a GitHub account, and you do not need to configure a name or an
email: those are for *writing* commits, and installing the app only reads.

## 3. Get the code

```bash
git clone https://github.com/ReismanLab/modeling_app.git
cd modeling_app
```

That makes a `modeling_app` folder inside whatever folder your terminal is in -
your home folder, if you have not moved. `cd ~/Desktop` first if you would
rather have it on the Desktop.

If the clone asks for a username and password, or says *repository not found*,
the repository is private and your account needs access to it - ask whoever
sent you here rather than retyping the password, since GitHub stopped accepting
account passwords on the command line.

If you would rather not use git at all, download the ZIP from the repository's
green **Code** button, unzip it somewhere you will find again (not inside the
Downloads folder, where it is easy to delete by accident), and `cd` into the
unzipped folder. Everything works, except that updating means downloading a
fresh ZIP each time.

Everything from here on is run **from inside that folder**. If a command says
"no such file", you are probably somewhere else: `pwd` on macOS and Linux, `cd`
alone on Windows, tells you where you are.

## 4. Start it

```bash
python3 run.py
```

On Windows: `python run.py`, or `py run.py` if that is not found.

The first run creates `.venv/` and downloads the packages - several minutes and
a few hundred megabytes, with a lot of output. It is finished when it prints

```
  Open your browser at:  http://127.0.0.1:8000
```

Open that address in your browser and you have the app. Stop it with **Ctrl-C**
in the terminal (Ctrl, not ⌘, on macOS too). Later runs skip the install and
start in seconds.

> `./run.sh` does exactly the same thing on macOS and Linux. On Windows use
> `python run.py`: `run.sh` is a bash script and hard-codes `.venv/bin/python`,
> which is `.venv\Scripts\python.exe` there. `run.py` branches on the platform,
> so it is the one entry point that works everywhere.

## 5. Confirm the install is healthy

Optional, and the fastest way to find out that something is wrong before you
trust a number. In a second terminal, in the same folder:

```bash
./.venv/bin/python selftest.py
```

It walks the whole pipeline without the browser: it plants a correlation in
synthetic data - the outcome depends on `buried_volume` and `homo` - and checks
that it is recovered. It should report the best model at **CV R² 0.802**, with
`buried_volume` and `homo` selected, and end with **`=== all checks passed`**.
It takes a few minutes the first time. On Windows the interpreter is
`.venv\Scripts\python`.

0.802 is the same on every install: the synthetic descriptors are generated
from fixed seeds. A different number means either the environment is not the
pinned one (see the table below) or the synthetic data in `data/demo/` and
`data/features/*_demo/` came from an older version of `make_demo_data.py` -
delete those folders and run it again.

## Updating it

```bash
git pull
python3 run.py --install
```

The `--install` reinstalls the requirements, which is only needed when they
have changed; `python3 run.py` alone is enough otherwise.

## Optional extras

Two things are left out of the install because they are large, and the app runs
and says what is missing when you ask for them:

```bash
./.venv/bin/python -m pip install robert                      # the ROBERT handoff
./.venv/bin/python -m pip install torch transformers rxnfp    # the learned reaction fingerprint (~2.5 GB)
```

## If something goes wrong

| what you see | what it means |
|---|---|
| `python: command not found` | Python is not installed, or not on your PATH. Try `python3`, or `py` on Windows; otherwise reinstall from python.org with **Add to PATH** ticked. |
| `git: command not found`, or `git` opens a help page and nothing else | git is not installed, or you installed it in a window that was already open - close the terminal, open a new one, and check `git --version` again. See step 2. |
| `No module named venv`, or the virtual environment cannot be created | On Debian or Ubuntu: `sudo apt install python3-venv`. |
| The install fails part-way | Run `python3 run.py --install` again - a half-finished download is the usual cause. If it keeps failing, delete the `.venv` folder and start over. |
| `Address already in use` | The app is already running in another window, or something else has port 8000. Use `python3 run.py --port 8011` and open that port instead. |
| The page loads but is blank | The interface fetches React, Babel and Bokeh from CDNs, so the first load needs internet. |
| `python3 run.py` works but `./run.sh` says "permission denied" | `chmod +x run.sh`, or just use `python3 run.py`. |
| Numbers do not reproduce | You are probably running a different interpreter from the one `run.py` built - see the table in the next section. This project pins `scikit-learn` and `pandas` deliberately. |

## Running it after the first time

Once installed, every later start is:

```bash
python3 run.py
```

Then open <http://127.0.0.1:8000>. Stop it with Ctrl-C.

To reinstall dependencies after pulling changes, or to serve somewhere else:

```bash
python run.py --install
python run.py --port 8011
```

## Running the other scripts

The commands below spell out the virtual environment's interpreter, because the
bare `python` on a machine with conda or several Pythons installed is usually
**not** the one `run.py` created - and this project pins `scikit-learn` and
`pandas` deliberately, so the wrong interpreter will not reproduce a published
coefficient.

| | macOS / Linux | Windows |
|---|---|---|
| the interpreter | `./.venv/bin/python` | `.venv\Scripts\python` |
| the test suite | `./.venv/bin/python tests/test_layer.py` | `.venv\Scripts\python tests\test_layer.py` |
| the self-test | `./.venv/bin/python selftest.py` | `.venv\Scripts\python selftest.py` |
| descriptor status | `./.venv/bin/python descriptors.py status --verify` | `.venv\Scripts\python descriptors.py status --verify` |

Everywhere else in this repository's documentation you will see
`./.venv/bin/python`; on Windows substitute `.venv\Scripts\python`.

No descriptor databases yet? Generate synthetic ones and a messy demo table:

```bash
./.venv/bin/python make_demo_data.py   # writes data/features/*_demo and data/demo/
./.venv/bin/python selftest.py         # walks the whole pipeline without the browser
```

`selftest.py` is the fastest way to confirm an install is healthy. It checks
that a planted correlation is recovered (CV R² 0.802), that the manifest records every step,
that plots render, that a saved model can screen new molecules, and that a
repeated run comes back from cache with identical numbers.
