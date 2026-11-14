"""Regenerate the screenshots in docs/images from a running app.

    ./.venv/bin/python run.py --port 8011          # in one terminal
    ./.venv/bin/python scripts/capture_screenshots.py --base http://127.0.0.1:8011

The documentation shows the interface, and the interface changes. A screenshot
taken by hand goes stale without anyone noticing; this walks the same path a
chemist would - the PyOx example in Default mode, then Expert mode - and writes
every image again, so updating the docs after a change to the interface is one
command.

It drives a headless Google Chrome over the DevTools protocol with
`websockets`, which uvicorn[standard] already installs, so it adds no
dependency. It needs Chrome (or Chromium) installed; pass --chrome if it is not
where macOS, Linux or Windows usually put it.

What it does to this project, so nothing is a surprise:
- uploads `examples/pyox/experiment_data_ee_v2_duplicates.xlsx` as a new
  session called "PyOx example (docs)";
- connects `examples/pyox/descriptors` as the database `pyox_example` if it is
  not connected already (a pointer in data/features/pyox_example/);
- runs one Default-mode model search (about three minutes; cached afterwards);
- with --geometries <orca_descriptors folder>, also connects the conformer
  geometries to `pyox_example` for the 3D screenshots.

Plots that are the app's own figures (parity, residuals, the permutation null,
the COBRA radar) are fetched from the same routes the interface uses, so the
picture in the docs is byte-for-byte the one on screen.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "pyox"
OUT = ROOT / "docs" / "images"
PROJECT = "PyOx example (docs)"
LIB_KEY = "pyox_example"

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]


# --------------------------------------------------------------------------- #
# the app's own HTTP API
# --------------------------------------------------------------------------- #
class Api:
    def __init__(self, base: str):
        self.base = base.rstrip("/")

    def get(self, path: str):
        with urllib.request.urlopen(self.base + path, timeout=120) as r:
            body = r.read()
            return json.loads(body) if r.headers.get_content_type() == "application/json" else body

    def post(self, path: str, data: dict):
        req = urllib.request.Request(self.base + path, data=json.dumps(data).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())

    def upload(self, file: Path, project: str) -> dict:
        boundary = uuid.uuid4().hex
        parts = [
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"project_name\"\r\n\r\n{project}\r\n".encode(),
            (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
             f"filename=\"{file.name}\"\r\nContent-Type: application/octet-stream\r\n\r\n").encode()
            + file.read_bytes() + b"\r\n",
            f"--{boundary}--\r\n".encode()]
        req = urllib.request.Request(self.base + "/api/upload", data=b"".join(parts),
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())


# --------------------------------------------------------------------------- #
# a minimal DevTools client
# --------------------------------------------------------------------------- #
class Browser:
    def __init__(self, chrome: str, width: int = 1280, height: int = 900):
        from websockets.sync.client import connect
        self.profile = tempfile.mkdtemp(prefix="workbench-shots-")
        self.port = 9300 + os.getpid() % 500
        self.proc = subprocess.Popen(
            [chrome, "--headless=new", f"--remote-debugging-port={self.port}",
             f"--user-data-dir={self.profile}", f"--window-size={width},{height}",
             "--hide-scrollbars", "--no-first-run", "--no-default-browser-check",
             # 3Dmol draws with WebGL, which headless Chrome only provides
             # through its software renderer
             "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
             "--ignore-gpu-blocklist",
             "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ws = None
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json/list", timeout=2) as r:
                    pages = [p for p in json.loads(r.read()) if p.get("type") == "page"]
                if pages:
                    ws = pages[0]["webSocketDebuggerUrl"]
                    break
            except Exception:                        # noqa: BLE001
                pass
            time.sleep(0.2)
        if not ws:
            raise SystemExit("Chrome did not start its DevTools endpoint.")
        self.ws = connect(ws, max_size=None, open_timeout=20)
        self.n = 0
        self.width, self.height = width, height
        self.send("Page.enable")
        self.send("Emulation.setDeviceMetricsOverride", width=width, height=height,
                  deviceScaleFactor=1, mobile=False)

    def send(self, method: str, **params):
        self.n += 1
        my = self.n
        self.ws.send(json.dumps({"id": my, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv(timeout=600))
            if msg.get("id") == my:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    def js(self, expr: str):
        r = self.send("Runtime.evaluate", expression=expr, awaitPromise=True,
                      returnByValue=True)
        if r.get("exceptionDetails"):
            raise RuntimeError(r["exceptionDetails"].get("text", "") + " "
                               + json.dumps(r["exceptionDetails"].get("exception", {}))[:300])
        return r.get("result", {}).get("value")

    def go(self, url: str, settle: float = 2.5):
        self.send("Page.navigate", url=url)
        self.wait("document.readyState === 'complete' && document.querySelector('#root').dataset.started === '1'", 60)
        # The page header is sticky; in a capture taller than the window it is
        # painted over the middle of the picture.
        self.js("""(() => { const s = document.createElement('style');
            s.textContent = 'header.top { position: static !important; }';
            document.head.appendChild(s); })()""")
        time.sleep(settle)

    def wait(self, predicate: str, timeout: float = 60, every: float = 0.5):
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                if self.js(f"!!({predicate})"):
                    return True
            except RuntimeError:
                pass
            time.sleep(every)
        raise TimeoutError(f"waited {timeout}s for: {predicate}")

    # Every text match below uses textContent, never innerText: headings here are
    # uppercased by CSS (text-transform), and innerText returns the transformed
    # text, so "COBRA battery" would never match.
    def click(self, text: str, selector: str = "button", exact: bool = False, nth: int = 0):
        """Click the element whose text matches - the way a person finds a button."""
        test = "t === want" if exact else "t.includes(want)"
        ok = self.js(f"""(() => {{ const want = {json.dumps(text)};
            const els = [...document.querySelectorAll({json.dumps(selector)})]
              .filter(e => {{ const t = e.textContent.trim(); return {test}; }});
            const el = els[{nth}]; if (!el) return false;
            el.scrollIntoView({{block: 'center'}}); el.click(); return true; }})()""")
        if not ok:
            raise RuntimeError(f"no {selector} with text {text!r}")
        time.sleep(0.6)

    def select(self, row_text: str, value: str):
        """Set the role <select> in the column table row for one column. React
        listens for a native 'change', so the value is set through the setter."""
        ok = self.js(f"""(() => {{
            const row = [...document.querySelectorAll('table.grid tbody tr')]
              .find(r => r.cells[0] && r.cells[0].textContent.trim() === {json.dumps(row_text)});
            if (!row) return false; const s = row.querySelector('select');
            const set = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set;
            set.call(s, {json.dumps(value)}); s.dispatchEvent(new Event('change', {{bubbles: true}}));
            return true; }})()""")
        if not ok:
            raise RuntimeError(f"no column row {row_text!r}")
        time.sleep(0.5)

    def shot(self, path: Path, selector: str | None = None, nth: int = 0,
             pad: int = 8, full: bool = False, max_height: int = 2600):
        """A PNG of one element (a card) or the viewport."""
        path.parent.mkdir(parents=True, exist_ok=True)
        params = {"format": "png", "captureBeyondViewport": True}
        if selector:
            box = self.js(f"""(() => {{ const el = [...document.querySelectorAll({json.dumps(selector)})][{nth}];
                if (!el) return null; el.scrollIntoView({{block: 'start'}});
                const r = el.getBoundingClientRect();
                return {{x: r.left + scrollX, y: r.top + scrollY, w: r.width, h: r.height}}; }})()""")
            if not box:
                raise RuntimeError(f"nothing matches {selector!r}[{nth}]")
            time.sleep(0.4)
            params["clip"] = {"x": max(0, box["x"] - pad), "y": max(0, box["y"] - pad),
                              "width": box["w"] + 2 * pad,
                              "height": min(box["h"] + 2 * pad, max_height), "scale": 1}
        elif full:
            h = self.js("document.documentElement.scrollHeight")
            params["clip"] = {"x": 0, "y": 0, "width": self.width,
                              "height": min(h, max_height), "scale": 1}
        data = self.send("Page.captureScreenshot", **params)["data"]
        path.write_bytes(base64.b64decode(data))
        print(f"  wrote {path.relative_to(ROOT)}")

    def section(self, path: Path, heading: str, pad: int = 10, max_height: int = 2200):
        """A PNG from a heading down to the next heading at its level - for the
        panels inside a model card, which are headed sections, not cards."""
        box = self.js(f"""(() => {{
            const hs = [...document.querySelectorAll('h2, h3')];
            const i = hs.findIndex(h => h.textContent.trim().startsWith({json.dumps(heading)}));
            if (i < 0) return null; const h = hs[i];
            h.scrollIntoView({{block: 'start'}});
            const top = h.getBoundingClientRect().top + scrollY;
            const next = hs.slice(i + 1).find(x => x.tagName <= h.tagName
                && x.getBoundingClientRect().top + scrollY > top + 5);
            const host = h.parentElement.getBoundingClientRect();
            const bottom = next ? next.getBoundingClientRect().top + scrollY
                                : host.bottom + scrollY;
            return {{x: host.left + scrollX, y: top, w: host.width, h: bottom - top}}; }})()""")
        if not box:
            raise RuntimeError(f"no heading {heading!r}")
        time.sleep(0.4)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.send("Page.captureScreenshot", format="png", captureBeyondViewport=True,
                         clip={"x": max(0, box["x"] - pad), "y": max(0, box["y"] - pad),
                               "width": box["w"] + 2 * pad,
                               "height": min(box["h"] + pad, max_height), "scale": 1})["data"]
        path.write_bytes(base64.b64decode(data))
        print(f"  wrote {path.relative_to(ROOT)}")

    def card(self, heading: str) -> int:
        """Index of the .card whose text starts with a heading, for `shot`."""
        i = self.js(f"""[...document.querySelectorAll('.card')]
            .findIndex(c => c.textContent.trim().startsWith({json.dumps(heading)}))""")
        if i is None or i < 0:
            raise RuntimeError(f"no card headed {heading!r}")
        return i

    def close(self):
        try:
            self.ws.close()
        finally:
            self.proc.terminate()
            shutil.rmtree(self.profile, ignore_errors=True)


# --------------------------------------------------------------------------- #
# the walk
# --------------------------------------------------------------------------- #
def ensure_library(api: Api):
    sets = {s["key"] for s in api.get("/api/features")["feature_sets"]}
    if LIB_KEY not in sets:
        api.post("/api/features/connect", {"key": LIB_KEY,
                                           "path": str(EXAMPLE / "descriptors"),
                                           "note": "PyOx worked example from the repository"})
        print(f"  connected {LIB_KEY}")


def connect_geometries(api: Api, repo: str):
    """The Structures section of the database card, done through its own routes."""
    found = api.post(f"/api/features/{LIB_KEY}/structures/scan", {"path": repo})
    if not found.get("ok") or not found.get("config"):
        raise SystemExit(f"No geometries for {LIB_KEY} under {repo}: "
                         f"{found.get('reason') or found}")
    api.post(f"/api/features/{LIB_KEY}/structures", {"config": found["config"]})
    print("  geometries connected")


def open_run(b: "Browser", run_id: str):
    """Open a run from the Results tab's list: the id is in the row, not on its
    button, so find the row and press the button inside it."""
    b.wait(f"document.body.textContent.includes({json.dumps(run_id)})", 60)
    b.js(f"""(() => {{ const rows = [...document.querySelectorAll('tr')]
        .filter(r => r.textContent.includes({json.dumps(run_id)}));
        const row = rows[rows.length - 1]; const btn = row && row.querySelector('button');
        if (btn) btn.click(); }})()""")
    b.wait("document.body.textContent.includes('models kept out of')", 60)


def step(name, fn, failures):
    try:
        fn()
    except Exception as exc:                         # noqa: BLE001
        failures.append(f"{name}: {exc}")
        print(f"  ! {name}: {exc}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--chrome", default=None)
    ap.add_argument("--geometries", default=None,
                    help="an orca_descriptors folder holding DATA/LNiH2_library_002, "
                         "for the 3D screenshots")
    ap.add_argument("--run-id", default=None,
                    help="reuse a finished run instead of starting one")
    args = ap.parse_args(argv)
    chrome = args.chrome or next((c for c in CHROME_CANDIDATES if Path(c).exists()), None)
    if not chrome:
        raise SystemExit("Google Chrome or Chromium was not found; pass --chrome.")
    api = Api(args.base)
    ensure_library(api)
    if args.geometries:
        connect_geometries(api, args.geometries)
    sess = api.upload(EXAMPLE / "experiment_data_ee_v2_duplicates.xlsx", PROJECT)
    print(f"  session {sess['session_id']}")
    failures: list[str] = []
    b = Browser(chrome)
    G, S, V, O = OUT / "guide", OUT / "stats", OUT / "viz", OUT / "orca"
    try:
        # ------------------------------------------------ Default mode ---
        b.go(args.base)
        b.js("localStorage.setItem('workbench-mode', 'default')")
        b.go(args.base)
        step("landing", lambda: b.shot(G / "01_landing.png", full=True, max_height=900), failures)
        b.click("Recently used")
        b.wait(f"document.body.textContent.includes({json.dumps(PROJECT)})")
        b.js(f"""(() => {{ const row = [...document.querySelectorAll('tr')]
            .find(r => r.textContent.includes({json.dumps(PROJECT)}));
            [...row.querySelectorAll('button')].find(x => x.textContent.startsWith('Open')).click(); }})()""")
        b.wait("document.body.textContent.includes('What each column is')")
        time.sleep(1)
        b.select("Ligand number", "name")
        step("columns", lambda: b.shot(G / "02_columns.png", ".card", b.card("What each column is")), failures)
        b.js("[...document.querySelectorAll('label')].find(l => l.textContent.includes('temperature the reaction was run at')).querySelector('input').click()")
        time.sleep(0.4)
        step("temperature", lambda: b.shot(G / "03_temperature_and_confirm.png", ".card", b.card("Checks")), failures)
        b.click("Confirm and continue")
        b.wait("document.body.textContent.includes('Descriptor sets')", 60)
        time.sleep(1.5)
        b.wait("[...document.querySelectorAll('.pick')].some(x => x.textContent.startsWith('PyOx example'))", 60)
        b.js(f"""(() => {{ const p = [...document.querySelectorAll('.pick')]
            .find(x => x.textContent.startsWith('PyOx example'));
            p.scrollIntoView({{block: 'center'}}); (p.querySelector('input[type=checkbox]') || p).click(); }})()""")
        b.wait("document.body.textContent.includes('Continue with')", 120)
        b.wait("document.body.textContent.includes('descriptors remain')", 120)
        step("databases", lambda: b.shot(G / "04_databases.png", ".card", b.card("Descriptor sets"), max_height=900), failures)
        step("coverage", lambda: b.shot(G / "05_coverage_default.png", ".card", b.card("Coverage")), failures)
        step("first pass", lambda: b.shot(G / "06_first_pass_default.png", ".card", b.card("First pass over the descriptors")), failures)
        b.click("Continue with")
        b.wait("document.body.textContent.includes('What will be run')")
        step("workflows", lambda: b.shot(G / "07_workflows_default.png", ".card", b.card("What will be run")), failures)
        run_id = args.run_id
        if not run_id:
            b.click("Estimate the time")
            # The button is on screen, disabled, while the estimate is computed;
            # waiting for its text alone clicked a disabled button.
            b.wait("[...document.querySelectorAll('button.primary')].some(x => "
                   "x.textContent.includes('Run it now') && !x.disabled)", 300)
            time.sleep(1)
            step("estimate", lambda: b.shot(G / "08_estimate.png", full=True, max_height=1100), failures)
            b.js("[...document.querySelectorAll('button.primary')].find(x => x.textContent.includes('Run it now')).click()")
            time.sleep(3)
            step("progress", lambda: b.shot(G / "09_running.png", full=True, max_height=900), failures)
            b.wait("document.body.textContent.includes('models kept out of')", 1800, every=5)
            time.sleep(2)
            run_id = b.js("(document.querySelector('main').textContent.match(/run-[0-9]{8}-[0-9]{6}-[0-9a-f]{6}/) || [null])[0]")
        else:
            b.click("5. Results", "nav button")
            open_run(b, run_id)
        print(f"  run {run_id}")
        step("results", lambda: b.shot(G / "10_results.png", full=True, max_height=1500), failures)
        res = api.get(f"/api/runs/{run_id}")
        res = res.get("results", res)
        top = res["models"][0]
        cid = top["candidate_id"]
        # the swap plot is only informative for a model whose swaps were scored
        ref_cid = next((m["candidate_id"] for m in res["models"]
                        if sum(1 for x in (m.get("refinement") or {}).get("trials") or []
                               if x.get("cv_r2") is not None) >= 2), cid)
        step("leaderboard", lambda: b.shot(S / "leaderboard.png", "table.grid", 0, max_height=1200), failures)

        # one model on its own page
        b.go(f"{args.base}/#/run/{run_id}/model/{cid}", settle=4)
        step("model page", lambda: b.shot(G / "11_model_page.png", full=True, max_height=1600), failures)
        step("model numbers", lambda: b.shot(S / "model_card_numbers.png", ".card", 0, max_height=1100), failures)
        for kind, name in (("parity", "parity"), ("residuals", "residuals"),
                           ("permutation_null", "y_randomisation"),
                           ("descriptor_correlation", "descriptor_correlation"),
                           ("refinement_trials", "refinement_trials"),
                           ("outcome_distribution", "outcome_distribution"),
                           ("leaderboard", "leaderboard_bars")):
            def fetch(kind=kind, name=name):
                q = urllib.parse.urlencode({"kind": kind, "candidate_id":
                                            ref_cid if kind == "refinement_trials" else cid})
                data = api.get(f"/api/runs/{run_id}/plot?{q}")
                if isinstance(data, dict):
                    raise RuntimeError(json.dumps(data)[:200])
                (V / f"{name}.png").write_bytes(data)
                print(f"  wrote docs/images/viz/{name}.png")
            V.mkdir(parents=True, exist_ok=True)
            step(f"plot {kind}", fetch, failures)
        # COBRA on demand, then its radar
        def cobra():
            api.post(f"/api/runs/{run_id}/cobra", {"candidate_id": cid})
            q = urllib.parse.urlencode({"kind": "cobra_radar", "candidate_id": cid})
            (V / "cobra_radar.png").write_bytes(api.get(f"/api/runs/{run_id}/plot?{q}"))
            print("  wrote docs/images/viz/cobra_radar.png")
        step("cobra", cobra, failures)
        b.go(f"{args.base}/#/run/{run_id}/model/{cid}", settle=4)
        def cobra_panel():
            b.wait("document.body.textContent.includes('COBRA battery')", 30)
            b.section(S / "cobra_panel.png", "COBRA battery")
        step("cobra panel", cobra_panel, failures)
        def collinearity():
            b.wait("document.body.textContent.includes('largest VIF')", 60)
            b.section(S / "collinearity.png", "Descriptor correlation")
        step("collinearity", collinearity, failures)
        def interactive_parity():
            b.js("""(() => { const p = [...document.querySelectorAll('.pick')]
                .find(x => x.textContent.trim().startsWith('Interactive'));
                (p.querySelector('input[type=checkbox]') || p).click(); })()""")
            time.sleep(5)
            b.section(V / "parity_interactive.png", "Look at it", max_height=900)
        step("interactive parity", interactive_parity, failures)
        # a descriptor: its distribution and its structures
        feat = top["features"][0]
        def descriptor_views():
            b.js(f"""[...document.querySelectorAll('button, .tag, a')]
                .find(x => x.textContent.includes({json.dumps(feat.split('::')[-1][:40])}))?.click()""")
            b.wait("document.body.textContent.includes('Distribution')", 30)
            time.sleep(4)
            b.shot(V / "descriptor_distribution.png", full=True, max_height=1500)
            b.click("Structures", "button")
            time.sleep(5)
            b.shot(V / "descriptor_structures.png", full=True, max_height=1800)
            if args.geometries:
                b.click("show the 3D structure", "button")
                time.sleep(10)
                b.js("""(() => { const t = [...document.querySelectorAll('b, h3, h4')]
                    .find(x => x.textContent.trim().startsWith('3D structures'));
                    let el = t; while (el && !(el.querySelector && el.querySelector('canvas')))
                      el = el.parentElement;
                    if (el) el.setAttribute('data-shot', '3d'); })()""")
                b.shot(V / "conformer_3d.png", "[data-shot='3d']", 0, max_height=1600)
        step("descriptor views", descriptor_views, failures)

        # ------------------------------------------------- Expert mode ---
        b.go(args.base)
        b.js("localStorage.setItem('workbench-mode', 'expert')")
        b.go(args.base)
        b.click("Recently used")
        b.wait(f"document.body.textContent.includes({json.dumps(PROJECT)})")
        b.js(f"""(() => {{ const row = [...document.querySelectorAll('tr')]
            .find(r => r.textContent.includes({json.dumps(PROJECT)}));
            [...row.querySelectorAll('button')].find(x => x.textContent.startsWith('Open')).click(); }})()""")
        time.sleep(2)
        b.click("1. Data", "nav button")
        b.wait("document.body.textContent.includes('What each column is')")
        time.sleep(1)
        step("expert columns", lambda: b.shot(G / "20_expert_columns.png", ".card", b.card("What each column is")), failures)
        b.click("Confirm and continue")
        b.wait("document.body.textContent.includes('Descriptor sets')", 60)
        time.sleep(1.5)
        b.wait("[...document.querySelectorAll('.pick')].some(x => x.textContent.startsWith('PyOx example'))", 60)
        b.js(f"""(() => {{ const p = [...document.querySelectorAll('.pick')]
            .find(x => x.textContent.startsWith('PyOx example'));
            p.scrollIntoView({{block: 'center'}}); (p.querySelector('input[type=checkbox]') || p).click(); }})()""")
        time.sleep(1)
        b.click("Check my molecules against these")
        b.wait("document.body.textContent.includes('Continue with')", 120)
        # Expert mode's gap policy starts at "drop the molecules", which keeps
        # none of the PyOx ligands; choose the descriptors, as Default mode does.
        b.js("""(() => { const p = [...document.querySelectorAll('.pick')]
            .find(x => x.textContent.includes('descriptors that have a gap'));
            if (p) (p.querySelector('input[type=checkbox]') || p).click(); })()""")
        time.sleep(1)
        step("expert coverage", lambda: b.shot(G / "21_expert_coverage.png", ".card", b.card("Coverage")), failures)
        def gaps():
            b.click("Fill the gaps")
            b.wait("document.body.textContent.includes('to compute, in the format')", 60)
            time.sleep(1)
            b.shot(O / "gaps_window.png", ".modal", 0, max_height=1800)
            b.click("Close", ".modal button", exact=True)
        step("gaps window", gaps, failures)
        def prefilter():
            # Expert mode keeps the Default preset's first pass, so it may already
            # be on - clicking its box then would switch it OFF.
            b.js("""(() => { const c = [...document.querySelectorAll('.card')].find(x => x.textContent.startsWith('First pass over the descriptor table'));
                const box = c.querySelector('.pick input[type=checkbox]');
                if (box && !box.checked) box.click(); })()""")
            time.sleep(0.5)
            b.click("Show me the curve")
            b.wait("document.body.textContent.includes('descriptors kept')", 120)
            time.sleep(4)
            b.shot(V / "prefilter_curve.png", ".card", b.card("First pass over the descriptor table"))
        step("prefilter curve", prefilter, failures)
        def cluster_panel():
            b.click("Get a library from the cluster")
            time.sleep(2)
            # a placeholder host, so the picture shows the sign-in step; only
            # `ssh -O check` runs, which asks whether a connection exists
            b.js("""(() => { const lab = [...document.querySelectorAll('label.field')]
                .find(l => l.textContent.startsWith('Cluster (SSH host)'));
                const inp = lab.parentElement.querySelector('input');
                const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
                set.call(inp, 'hpc'); inp.dispatchEvent(new Event('input', {bubbles: true})); })()""")
            time.sleep(2)
            b.shot(O / "cluster_sync_panel.png", ".card", b.card("Get a library from the cluster"))
        step("cluster panel", cluster_panel, failures)
        def pipeline_panel():
            b.click("Connect a descriptor pipeline")
            time.sleep(1)
            b.click("List its libraries")
            b.wait("document.body.textContent.includes('structures match')", 60)
            b.shot(O / "connect_pipeline.png", ".card", b.card("Connect a descriptor pipeline"))
        step("pipeline panel", pipeline_panel, failures)
        b.click("Continue with")
        b.wait("document.body.textContent.includes('What to model, and how')")
        step("expert workflows", lambda: b.shot(G / "22_expert_workflows.png", full=True, max_height=2600), failures)
        b.click("5. Results", "nav button")
        time.sleep(2)
        def split_plot():
            open_run(b, run_id)
            # "Look back at any stage" is a <select>; React listens for 'change'
            b.js("""(() => { const s = [...document.querySelectorAll('select')]
                .find(x => [...x.options].some(o => o.value === 'split_composition'));
                const set = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set;
                set.call(s, 'split_composition');
                s.dispatchEvent(new Event('change', {bubbles: true})); })()""")
            time.sleep(5)
            b.shot(V / "split_composition.png", ".card", b.card("Look back at any stage"), max_height=1400)
        step("split plot", split_plot, failures)
    finally:
        b.close()
    if failures:
        print(f"\n{len(failures)} screenshot(s) failed:")
        for f in failures:
            print("  -", f)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
