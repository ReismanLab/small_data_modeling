/* Ligand correlation workbench - single-file interface, no build step. */
const { useState, useEffect, useRef, useCallback, useContext } = React;

/* ------------------------------------------------------------------ api --- */
async function api(path, opts = {}) {
  const res = await fetch(path, {
    ...opts,
    headers: opts.body instanceof FormData ? undefined
      : { "Content-Type": "application/json", ...(opts.headers || {}) },
  });
  const data = await res.json().catch(() => ({ error: "Bad response from server" }));
  // Only the HTTP status decides whether the request failed. A successful
  // response describing a failed *run* is still a successful response.
  // FastAPI puts its own messages under "detail", ours are under "error".
  if (!res.ok) throw new Error(data.error
    || (typeof data.detail === "string" ? data.detail : null)
    || `HTTP ${res.status}`);
  return data;
}
const post = (p, body) => api(p, { method: "POST", body: JSON.stringify(body || {}) });
const num = (v, d = 3) => (v === null || v === undefined ? "-" : Number(v).toFixed(d));

/* Outcome names as a chemist writes them. "ddg" is a column name; the thing it
   holds is a free energy in kcal/mol, and labelling axes and table headers with
   the column name made the recommended target look like an implementation
   detail. */
/* The two cross-validated numbers, explained once. Both used to live only in
   ModelCard tooltips and were hand-copied into ResultsTable's headers, so they
   could drift apart; and both stated the conclusion without the arithmetic. */
const CV_NESTED_TIP =
  "Nested, out-of-fold R2. Folds hold out whole molecules (or reactions) and are balanced on the " +
  "outcome. Inside each fold the preprocessing AND the descriptor selection are " +
  "refitted on that fold's training rows only; the held-out fold is then " +
  "predicted. The predictions are pooled - one per training row - and R2 is " +
  "computed ONCE over that pooled vector, 1 - sum(y - yhat)^2 / sum(y - ybar)^2, " +
  "not averaged across folds. The whole thing repeats over several fold " +
  "assignments and the headline is their mean, with the spread shown as +/-.";
const CV_OUTSIDE_TIP =
  "The same folds, seeds and repeats, with one difference: the descriptors were " +
  "chosen using EVERY training row before the loop started. That is the number " +
  "this app used to report and the number most published CV figures are. The gap " +
  "is the cost of the shortcut - worth +0.10 on a real 13-molecule run, and it " +
  "lifted a SHUFFLED outcome to a median CV R2 of +0.66 against -3.59 nested. " +
  "Which is why 0.98 was never a predictive accuracy.";
const CV_OPTIMISED_TIP =
  "Descriptor swapping searched many combinations judged BY this very number, " +
  "from outside the cross-validation loop, so it is the maximum of many " +
  "correlated estimates rather than an estimate. It is shown because it belongs " +
  "to the model that was actually kept, saved and screened - the verdict beside " +
  "it uses it too - but judge the model on the hold-out and the p-value.";

const OUTCOME_LABELS = {
  ee: "ee (%)",
  yield: "yield (%)",
  ddg: "\u0394\u0394G\u2021 (kcal/mol)",
  // A target that is neither ee nor yield - a free energy, a barrier, a rate, a
  // quantum yield - modelled as itself with no transformation. Every published
  // benchmark target is of this kind.
  outcome: "your target column, as measured",
};
const outcomeLabel = (o) => OUTCOME_LABELS[o] || o || "outcome";
const outcomeShort = (o) => (o === "ddg" ? "\u0394\u0394G\u2021" : o);

/* ee <-> ddG for DISPLAY only. Nothing here touches a prediction: the models are
   fitted on and predict whatever the run modelled, and this only re-expresses
   the number in the unit a chemist reads.

   Two properties worth knowing. The transform is monotone, so switching the
   display never reorders the table - the ranking a chemist is reading stays the
   ranking the model produced. And it saturates rather than breaking: a linear
   model has no ceiling and can predict a ddG no chemistry supports (-18.8
   kcal/mol has been seen on a real selection), which comes out as -100.0% ee.
   That is honest - it IS a prediction of complete selectivity - so the caller
   flags a saturated value rather than this function hiding it.

   The constants come from `catalog.thermo`, not from a copy here: the paper
   truncated R to 0.001987 and ours is the SI-exact value, so a hard-coded third
   version is exactly the drift to avoid. */
function ddgToEe(ddg, thermo) {
  if (ddg === null || ddg === undefined || !isFinite(ddg) || !thermo) return null;
  const z = ddg / (thermo.r_kcal * thermo.temperature_k);
  // exp overflows above ~709; past |z| = 40 the ee is already 100 to more
  // decimals than anyone reports, so clamp rather than return Infinity
  if (z > 40) return 100;
  if (z < -40) return -100;
  const e = Math.exp(z);
  return 100 * (e - 1) / (e + 1);
}

/* Whether a converted ee has hit the rail. |ee| >= 99.95 rounds to 100.0 at one
   decimal, and exactly 100% is refused as a detection limit on the way IN - so
   showing it without a mark on the way out would present a saturated
   extrapolation as a measurement-grade number. */
const eeSaturated = (ee) => ee !== null && Math.abs(ee) >= 99.95;

/* One place that decides how a modelled value is shown, so the table, the map
   summary and the distributions cannot disagree. `as` is "native" or "ee". */
function showOutcome(value, outcome, as, thermo, dp = 2) {
  if (value === null || value === undefined) return { text: "-", saturated: false };
  if (as !== "ee" || outcome !== "ddg")
    return { text: (+value).toFixed(dp), saturated: false };
  const ee = ddgToEe(+value, thermo);
  if (ee === null) return { text: "-", saturated: false };
  return { text: ee.toFixed(1), saturated: eeSaturated(ee) };
}

/* --------------------------------------------------------------- widgets --- */

/* A structure beside its SMILES. A pasted-in wrong ligand or a stereocentre
   that got stripped is obvious in a picture and invisible in text, which is the
   whole reason these appear next to every ligand list. */
function Structure({ smiles, width = 150, height = 115, highlight }) {
  if (!smiles) return <span className="muted">-</span>;
  const q = new URLSearchParams({ smiles, width, height });
  if (highlight) q.set("highlight", highlight);
  return <img className="structure" alt={smiles} title={smiles}
    width={width} height={height} src={`/api/depict?${q.toString()}`} />;
}

/* `selected`/`onToggle` turn the gallery into a checklist. They are optional:
   every other caller draws structures to be looked at, not chosen from. */
function StructureGrid({ items, note, selected, onToggle }) {
  if (!items) return null;
  const pick = !!onToggle;
  return (
    <>
      {note && <p className="muted">{note}</p>}
      <div className="sgrid">
        {items.map((it, i) => {
          const on = pick && !!(selected && selected.has(i));
          const cls = [it.canonical ? "" : "unreadable",
                       pick ? "pickable" : "", on ? "picked" : "",
                       it.excluded ? "removed" : ""].filter(Boolean).join(" ");
          return (
            <figure key={i} className={cls}
              onClick={pick ? () => onToggle(i) : undefined}>
              {pick && <input type="checkbox" checked={on} readOnly
                className="pick" aria-label={`select ${it.label || it.smiles}`} />}
              <img src={`data:image/svg+xml;utf8,${encodeURIComponent(it.svg)}`}
                alt={it.smiles} />
              <figcaption title={it.smiles}>
                {it.label || it.smiles}
                {!it.canonical && <span className="tag fail">unreadable</span>}
                {it.excluded && <span className="tag">removed</span>}
              </figcaption>
            </figure>);
        })}
      </div>
    </>
  );
}

/* Bokeh ships a <script> plus a target <div>. React will not execute a script
   that arrives through innerHTML, so the script element is rebuilt for real -
   and Bokeh's own JS is fetched once per page, not once per plot. */
let bokehReady = null;
function loadBokeh(resources) {
  if (bokehReady) return bokehReady;

  /* Strictly one after another, in the order Bokeh lists them. The core bundle
     comes first and the plugins (bokeh-gl, bokeh-widgets, bokeh-tables) register
     themselves against it, so loading them in parallel fails with
     "Cannot find Bokeh 3.9.2. You have to load it prior to loading plugins." */
  const one = (src) => new Promise((resolve, reject) => {
    const el = document.createElement("script");
    el.src = src; el.crossOrigin = "anonymous";
    el.onload = resolve;
    el.onerror = () => reject(new Error(
      "Bokeh could not be fetched from the CDN. The interactive plots need "
      + "internet access on first load; the static plots do not."));
    document.head.appendChild(el);
  });

  bokehReady = (async () => {
    if (window.Bokeh) return;
    if (!resources.js.length) throw new Error("Bokeh reported no scripts to load");
    for (const src of resources.js) await one(src);
  })().catch(e => { bokehReady = null; throw e; });   // let a retry try again
  return bokehReady;
}

/* `payload` for a fragment the caller already has, `path` for one to fetch. */
function destroyBokehViews(el) {
  const index = window.Bokeh && window.Bokeh.index;
  if (!index || !el) return;
  for (const view of (index.roots || [])) {
    if (view.el && el.contains(view.el)) {
      try { view.remove(); } catch (e) { /* already gone */ }
    }
  }
}

function BokehBox({ path, body, caption, reloadKey, payload }) {
  const [state, setState] = useState({ loading: true });
  const host = useRef(null);

  useEffect(() => {
    let dead = false;
    setState({ loading: true });
    (payload ? Promise.resolve(payload) : (body ? post(path, body) : api(path)))
      .then(async d => {
        await loadBokeh(d.resources);
        if (!dead) setState({ payload: d });
      })
      .catch(e => { if (!dead) setState({ error: e.message }); });
    return () => { dead = true; };
  }, [path, reloadKey, payload, JSON.stringify(body || {})]);

  useEffect(() => {
    const d = state.payload;
    const el = host.current;
    if (!d || !el) return;
    el.innerHTML = d.div;
    const sc = document.createElement("script");
    sc.type = "text/javascript";
    sc.text = d.script.replace(/<\/?script[^>]*>/g, "");
    el.appendChild(sc);
    // Bokeh keeps the hover tooltip outside the plot's own element. When the
    // plot is replaced (a new threshold, another model) or the step is left
    // while the pointer is over a point, dropping the HTML leaves the tooltip
    // stuck on the page. Destroy the plot's views first; that takes it with them.
    return () => destroyBokehViews(el);
  }, [state.payload]);

  if (state.error) return <div className="issue warning"><b>{state.error}</b></div>;
  if (state.loading) return <p className="muted">Building the interactive plot...</p>;
  return (
    <div style={{ marginTop: 10 }}>
      <div ref={host} />
      {caption && <div className="muted" style={{ marginTop: 4 }}>{caption}</div>}
      {state.payload && state.payload.variance_explained &&
        <div className="muted">
          Projection fitted on the {state.payload.n_measured} measured molecules only,
          using {state.payload.descriptors.length} descriptor(s) from the model;
          the {state.payload.n_candidates} library candidates are pushed through it.
          A candidate far from the squares is a molecule the model must extrapolate to.
          {state.payload.colour_range &&
            ` Colour spans ${state.payload.coloured_by} ` +
            `${state.payload.colour_range[0]} to ${state.payload.colour_range[1]}.`}
        </div>}
      {/* Never let a capped map read as the whole library. */}
      {state.payload && state.payload.omitted_note &&
        <div className="issue info" style={{ marginTop: 6 }}>
          <b>{state.payload.n_candidates_omitted} candidate(s) are not on this
            map.</b>
          <div className="fix">{state.payload.omitted_note}</div>
        </div>}
    </div>
  );
}

function Err({ e, onClose }) {
  if (!e) return null;
  return <div className="err"><b>Something went wrong.</b> {String(e)}
    {onClose && <> <button className="link" onClick={onClose}>dismiss</button></>}</div>;
}

/* An explanation behind an "i" button. `lead` is the one line that stays
   visible; the children are the reasons, shown only when asked. The cards had
   grown a paragraph each, and a chemist scanning for the control did not need
   the rationale in front of it every time. */
/* True while a page is being laid out for print. An explanation nobody expanded
   is still part of the record, so printing opens every one of them: a PDF whose
   caveats are hidden behind a control that no longer exists would state the
   numbers without the reasons they are qualified. */
const PrintContext = React.createContext(false);

function Info({ lead, title, level: Heading = "h3", children, open: startOpen = false }) {
  const [open_, setOpen] = useState(startOpen);
  const open = open_ || useContext(PrintContext);
  const btn = <button type="button" className={`info-btn ${open ? "on" : ""}`}
                      title={open ? "Hide the explanation" : "Why, and what to watch for"}
                      aria-label="More information" onClick={() => setOpen(!open)}>i</button>;
  // With a title the button sits on the heading's own line, and the explanation
  // opens beneath it - a heading, then an "i" alone on the next line, read as a
  // control that had lost its label.
  if (title) return (
    <>
      <Heading className="with-info">{title}{btn}</Heading>
      {lead && <p className="hint">{lead}</p>}
      {open && <div className="info-body">{children}</div>}
    </>
  );
  return (
    <div className="info-body">
      {lead && <span className="hint" style={{ color: "var(--muted)", fontSize: 13 }}>{lead}</span>}
      {btn}
      {open && children}
    </div>
  );
}

/* A checklist row: the box, the name, a count if there is one, and the reasons
   behind an "i". The boxes with a paragraph each made the Workflows step a wall;
   a chemist choosing five splits needs the five names. */
function Pick({ on, disabled, label, desc, meta, children, onClick }) {
  const [more, setMore] = useState(false);
  return (
    <div className={`pick ${on ? "on" : ""} ${disabled ? "bad" : ""}`}>
      <label className="pickrow" onClick={disabled ? undefined : onClick}>
        <input type="checkbox" checked={!!on} disabled={disabled} readOnly />
        <span className="label">{label}</span>
        {meta && <span className="meta">{meta}</span>}
      </label>
      {desc && <button type="button" className={`info-btn ${more ? "on" : ""}`}
                       aria-label="More information"
                       title={more ? "Hide" : "Why, and what to watch for"}
                       onClick={e => { e.stopPropagation(); setMore(!more); }}>i</button>}
      {(more && desc) && <div className="desc">{desc}</div>}
      {children && <div className="pickchildren">{children}</div>}
    </div>
  );
}

function Issues({ items }) {
  if (!items || !items.length) return null;
  const order = { error: 0, warning: 1, info: 2 };
  return <>{[...items].sort((a, b) => order[a.severity] - order[b.severity]).map((i, k) => (
    <div key={k} className={`issue ${i.severity}`}>
      <b>{i.message}</b>
      {i.fix && <div className="fix">{i.fix}</div>}
      {i.row_count > 0 && <div className="rows">
        spreadsheet row{i.row_count > 1 ? "s" : ""}: {i.rows.join(", ")}
        {i.row_count > i.rows.length && ` ... (${i.row_count} total)`}
      </div>}
    </div>
  ))}</>;
}

function Table({ columns, rows, limit = 12 }) {
  return (
    <div className="scroll">
      <table className="grid">
        <thead><tr>{columns.map(c => <th key={c}>{c}</th>)}</tr></thead>
        <tbody>{rows.slice(0, limit).map((r, i) => (
          <tr key={i}>{columns.map(c => (
            <td key={c}>{r[c] === null || r[c] === undefined ? "" : String(r[c])}</td>
          ))}</tr>))}</tbody>
      </table>
    </div>
  );
}

/* ---------------------------------------------------------- step 1: data --- */
/* (a) The uploaded table, drawn. This is the cheapest check in the app: the
   ligand you meant to type is either on the screen or it is not. */
function SessionStructures({ session, setSession, column, confirmedIsMolecule,
                            setError }) {
  const [gal, setGal] = useState(null);
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  /* Which drawn structures are ticked, by position in the gallery. The rows of
     the file they stand for come from the item itself, so one molecule drawn
     once still removes all of its rows. */
  const [sel, setSel] = useState(() => new Set());
  const [saving, setSaving] = useState(false);
  const id = session && session.session_id;
  const hash = session && session.table_hash;
  const confirmed = !!(session && session.clean);
  const excluded = (session && session.excluded_rows) || [];

  /* A new file, a re-read at a different header row, or a different ligand
     column all invalidate what is on screen. */
  useEffect(() => {
    setGal(null); setOpen(false); setSel(new Set());
  }, [id, hash, column, confirmed]);

  const show = async () => {
    setOpen(true); setBusy(true); setSel(new Set());
    /* Before the mapping is confirmed there is no tidy table, so draw the column
       that is selected right now - which is exactly when a wrong header row or a
       wrong column shows itself. */
    /* When the confirmed row is one molecule the tidy table is drawn (one row
       per molecule, canonical). When it is a reaction there is no one molecule
       per row, so the structure column is drawn from the file as uploaded. */
    const q = (confirmed && confirmedIsMolecule) ? ""
      : `&column=${encodeURIComponent(column || "")}`;
    try { setGal(await api(`/api/sessions/${id}/structures?limit=400${q}`)); }
    catch (e) { setError(e.message); setOpen(false); }
    finally { setBusy(false); }
  };
  if (!id) return null;
  return (
    <div className="card">
      <div className="spread">
        <h2>Structures</h2>
        {!open && <button className="ghost" onClick={show}
          disabled={!(confirmed && confirmedIsMolecule) && !column}>
          Draw the structures</button>}
      </div>
      <p className="hint">Every structure in {column ? <>the <code>{column}</code> column</> : "the table"},
        drawn from its SMILES with (R)/(S) labels. Check these before anything else:
        the sign of ee depends on the configuration, so a stereocentre lost in
        transcription changes the answer rather than breaking the run.</p>
      {!(confirmed && confirmedIsMolecule) && !column &&
        <p className="muted">Mark a structure column as a reaction input first.</p>}
      {open && busy && <p className="muted">Drawing...</p>}
      {gal && <>
        {gal.source && <p className="muted">Drawn from {gal.source}.</p>}
        {gal.n_unreadable > 0 && <div className="issue warning">
          <b>{gal.n_unreadable} of {gal.n_shown} structure(s) could not be drawn.</b>
          <div className="fix">They are outlined in red below. An unreadable
            structure has no descriptors either, so those rows will be dropped.
            {!gal.confirmed_mapping && gal.n_unreadable === gal.n_shown &&
              " None of them read as a structure at all, which usually means this" +
              " is the wrong column - or that the column names were taken from" +
              " the wrong row of the sheet."}</div>
        </div>}
        {gal.truncated && <p className="muted">Showing the first {gal.n_shown} of
          {" "}{gal.n_total} structures.</p>}
        <RemoveStructures gal={gal} sel={sel} setSel={setSel}
          excluded={excluded} saving={saving}
          apply={async (rows) => {
            setSaving(true); setError(null);
            try {
              const st = await post(`/api/sessions/${id}/excluded-rows`, { rows });
              if (setSession) setSession(st);
              setSel(new Set());
              /* Re-draw rather than patch: after a removal the confirmed table
                 has been rebuilt, so what should be on screen is whatever the
                 gallery says now. */
              const q = (confirmed && confirmedIsMolecule) ? ""
                : `&column=${encodeURIComponent(column || "")}`;
              setGal(await api(`/api/sessions/${id}/structures?limit=400${q}`));
            } catch (e) { setError(e.message); } finally { setSaving(false); }
          }} />
        <StructureGrid items={gal.items} selected={sel}
          onToggle={i => setSel(prev => {
            const next = new Set(prev);
            next.has(i) ? next.delete(i) : next.add(i);
            return next;
          })} />
      </>}
    </div>
  );
}

/* Selecting structures to drop. The gallery is where a wrong ligand shows
   itself, so it is also where it should be possible to remove it: a chemist who
   has spotted a mis-drawn ligand would otherwise have to go back to Excel and
   upload the file again. Nothing is deleted - the rows are set aside on the
   session, counted, and can be put back. */
function RemoveStructures({ gal, sel, setSel, excluded, saving, apply }) {
  const items = gal.items || [];
  const rowsOf = (i) => (items[i] && items[i].rows) || [];
  const chosen = [...sel];
  const rows = [...new Set(chosen.flatMap(rowsOf))];
  const anyRemoved = (excluded || []).length > 0;
  /* A molecule whose rows are already set aside: ticking it means "put it back"
     rather than "remove it", so the two buttons are offered separately. */
  const toRemove = rows.filter(r => !(excluded || []).includes(r));
  const toRestore = rows.filter(r => (excluded || []).includes(r));
  const all = () => setSel(new Set(items.map((_, i) => i)));
  const none = () => setSel(new Set());
  return (
    <div className="row" style={{ marginTop: 10, gap: 10, alignItems: "center",
                                  flexWrap: "wrap" }}>
      <button className="ghost" onClick={all} disabled={saving}>Select all</button>
      <button className="ghost" onClick={none}
        disabled={saving || !sel.size}>Select none</button>
      <button className="ghost" disabled={saving || !toRemove.length}
        onClick={() => apply([...new Set([...(excluded || []), ...toRemove])])}>
        {saving ? "Applying..." : `Remove ${toRemove.length} row(s)`}</button>
      {!!toRestore.length && <button className="ghost" disabled={saving}
        onClick={() => apply((excluded || []).filter(r => !toRestore.includes(r)))}>
        Put {toRestore.length} row(s) back</button>}
      {anyRemoved && <button className="ghost" disabled={saving}
        onClick={() => apply([])}>Put all {excluded.length} back</button>}
      <span className="muted" style={{ flex: 1 }}>
        {sel.size ? `${sel.size} structure(s) selected, ${rows.length} row(s) of the file. ` : ""}
        {anyRemoved ? `${excluded.length} of ${gal.n_rows_in_file} row(s) are set aside.`
                    : "Click a structure to select it."}
        <Info>
          <p className="hint">Removing a structure sets its rows aside for this
            project only - your file is not changed, the decision is recorded in
            the session history, and the rows can be put back. One drawn molecule
            can stand for several rows (replicates), and all of them move
            together. The tidy table is rebuilt immediately, so the row and
            molecule counts above are the ones the run will use.</p>
        </Info>
      </span>
    </div>
  );
}

/* (b) Which row holds the column names, and which sheet. Detected, but shown and
   overridable: a workbook of twelve sheets with a numeric index row above the
   names is normal, and a wrong guess here makes every later step nonsense. */
function ReadOptions({ session, setSession, setError }) {
  const f = session.file || {};
  const [sheet, setSheet] = useState(f.sheet_used || "");
  const [row, setRow] = useState(String((f.header_row || 0) + 1));
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    setSheet(f.sheet_used || ""); setRow(String((f.header_row || 0) + 1));
  }, [session.session_id, f.sheet_used, f.header_row]);

  const sheets = f.sheets || [];
  const changed = (sheet || "") !== (f.sheet_used || "")
    || Number(row) !== (f.header_row || 0) + 1;

  const reread = async () => {
    setBusy(true); setError(null);
    try {
      setSession(await post(`/api/sessions/${session.session_id}/reread`,
        { sheet: sheet || null, header_row: Math.max(0, Number(row) - 1) }));
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  };

  return (
    <div className="row" style={{ marginTop: 12, alignItems: "flex-end", gap: 14 }}>
      {sheets.length > 1 && <div>
        <label className="field">Sheet</label>
        <select value={sheet} onChange={e => setSheet(e.target.value)}>
          {sheets.map(v => <option key={v} value={v}>{v}</option>)}
        </select>
      </div>}
      <div>
        <label className="field">Column names are in row</label>
        <input type="number" min="1" style={{ width: 90 }} value={row}
          onChange={e => setRow(e.target.value)} />
      </div>
      <button className="ghost" onClick={reread} disabled={busy || !changed}>
        {busy ? "Reading..." : "Re-read the file"}</button>
      <span className="muted" style={{ flex: 1 }}>
        {changed && "Re-read to apply the change - the column mapping is redone."}
        <Info>
          <p className="hint">
            {f.header_row_source === "detected" ? "Detected: " : ""}
            {f.header_row_reason || `row ${(f.header_row || 0) + 1}`}.</p>
        </Info>
      </span>
    </div>
  );
}

/* Import a reaction dataset from the Open Reaction Database.

   A reaction table needs different defaults from a ligand table, and the
   backend sets them: the row is identified by `reaction_id` rather than by any
   one molecule, and replicates are kept. Left to detection, the first
   SMILES-parsing column becomes the key - `metal and ligand`, with 27 distinct
   values over 750 reactions - and the default replicate policy would average
   the yields of 27 catalysts across every aryl halide and amine. */
function OrdImport({ setSession, setError, projectName }) {
  const [open, setOpen] = useState(false);
  const [id, setId] = useState("");
  const [prog, setProg] = useState(null);
  const [busy, setBusy] = useState(false);

  const go = async () => {
    setBusy(true); setError(null); setProg(null);
    try {
      await post("/api/sessions/from-ord", {
        dataset_id: id.trim(),
        project_name: (projectName || "").trim() || undefined });
      const key = id.trim().replace(/^.*ord_dataset-/, "")
        .replace(/\.parquet$/, "");
      for (;;) {
        await new Promise(r => setTimeout(r, 1500));
        const st = await api(`/api/sessions/from-ord/${key}`);
        setProg(st);
        if (st.status === "done") {
          setSession(await api(`/api/sessions/${st.session_id}`));
          break;
        }
        if (st.status === "failed") { setError(st.error); break; }
      }
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  };

  if (!open) return (
    <div className="row">
      <button className="ghost" type="button" onClick={() => setOpen(true)}>
        Paste a dataset id
      </button>
      <span className="muted">it is downloaded and flattened into one row per
        reaction, with every column already annotated</span>
    </div>
  );

  return (
    <div style={{ marginTop: 12, paddingTop: 12, borderTop: "1px solid #e6e9ec" }}>
      <label className="field">Open Reaction Database dataset</label>
      <div className="row">
        <input type="text" style={{ minWidth: 380 }} value={id}
               placeholder="e.g. ord_dataset-00005539a1e04c809a9a78647bea649c"
               onChange={e => setId(e.target.value)} />
        <button className="primary" type="button" disabled={busy || !id.trim()}
                onClick={go}>
          {busy ? "Importing..." : "Import"}
        </button>
        <button className="link" type="button" onClick={() => setOpen(false)}>
          cancel
        </button>
      </div>
      <div className="muted" style={{ marginTop: 4 }}>
        The id, the filename or the URL from{" "}
        <a href="https://open-reaction-database.org" target="_blank"
           rel="noreferrer">open-reaction-database.org</a> all work. Each input
        role in the dataset &mdash; base, solvent, catalyst, each reactant &mdash;
        becomes its own column, and you say what each one means on the next
        screen. The data is CC-BY-SA-4.0.
      </div>
      {prog && <div className={`issue ${prog.status === "failed" ? "warning" : "info"}`}
                    style={{ marginTop: 10 }}>
        <b>{prog.message}</b>
        {prog.report && <div className="fix">
          {prog.report.n_reactions} reactions;{" "}
          {(prog.report.role_keys || []).length} reaction roles:{" "}
          {(prog.report.role_keys || []).map(k => <code key={k}
            style={{ marginRight: 6 }}>{k}</code>)}
          {prog.report.is_heterogeneous && <div style={{ marginTop: 4 }}>
            This dataset holds more than one reaction type. `reaction_type` is
            carried as a grouping column, so you can hold one out rather than
            pooling them.</div>}
          {(prog.report.roles_with_several_components || {}).role_keys &&
            prog.report.roles_with_several_components.role_keys.length > 0 &&
            <div style={{ marginTop: 4 }}>
              {prog.report.roles_with_several_components.role_keys.join(", ")}
              {" "}held several components in{" "}
              {prog.report.roles_with_several_components.n_reactions_affected}
              {" "}reaction(s); of the ones that are not solvent, the largest by
              amount was kept and the rest are in the run notes.</div>}
          {/* Where the solvent went. Worth stating even when it is boring: the
              roles in a high-throughput dataset are usually stock solutions, so
              most columns have a solvent in them that must NOT become the
              column's value. */}
          {(prog.report.solvent || {}).column && <div style={{ marginTop: 4 }}>
            Solvent collected into <code>{prog.report.solvent.column}</code>
            {" "}from{" "}
            {(prog.report.solvent.extracted_from_roles || []).length > 0
              ? <>the {prog.report.solvent.extracted_from_roles.length} stock
                  solutions the reagents were dissolved in</>
              : <>its own role</>}
            {" "}&mdash; {prog.report.solvent.n_distinct} distinct
            {prog.report.solvent.n_reactions_with_a_mixture > 0 && <>
              , with a mixture in{" "}
              {prog.report.solvent.n_reactions_with_a_mixture} reaction(s)</>}.
          </div>}
          {Object.keys(prog.report.values_not_structures || {}).length > 0 &&
            <div style={{ marginTop: 4 }}>
              Recorded by name rather than by structure:{" "}
              {Object.entries(prog.report.values_not_structures).map(
                ([c, v]) => `${c} (${v.n} of ${v.of}: ${
                  Object.keys(v.values).join(", ")})`).join("; ")}.
              A descriptor library cannot be looked up for those, so one-hot
              them or leave those reactions out.</div>}
          {(prog.report.columns_constant || []).length > 0 &&
            <div style={{ marginTop: 4 }}>
              The same in every reaction, so dropped:{" "}
              {prog.report.columns_constant.map(c => c.column).join(", ")}.
            </div>}
        </div>}
      </div>}
    </div>
  );
}


/* What each column IS to the reaction, one row per column.

   Replaces two things: a row of "which column is the ligand / the ee / the
   yield" dropdowns, and a separate encoder table. Both assumed one molecule per
   row. A row is a REACTION described by several variables - a ligand AND a
   base AND a solvent AND a temperature - so every column is annotated with its
   role, and nothing is assumed: every column starts ignored, and detection's
   guesses sit in a "looks like" column with one button to take them.

   The annotation drives two things downstream. The row KEY: an id column if
   there is one, else the combination of the inputs - so one structure column
   keys on its SMILES exactly as before, and two rows with the same ligand,
   solvent and temperature are replicates. And the REPRESENTATION: one encoder
   per input, or a whole-reaction fingerprint assembled from the structure
   columns, beside which only conditions (not inside the reaction SMILES) may
   keep an encoder of their own. The vocabularies come from the backend. */
const ROLE_LABEL = { ignore: "ignored", input: "reaction input", label: "label (measured)",
                     id: "reaction id (text key)", descriptor: "descriptor (already in the file)",
                     name: "name or code (caption only)" };
const IDENT_LABEL = { smiles: "structure (SMILES)", name: "text", numeric: "number" };
const KIND_LABEL = { other: "other measurement" };

/* Mirrors `ingest.describe_key`: what identifies a row, from the annotations. */
function keyKindOf(ann) {
  const ids = Object.keys(ann).filter(c => ann[c] && ann[c].role === "id");
  const inputs = Object.keys(ann).filter(c => ann[c] && ann[c].role === "input");
  if (ids.length) return "id";
  if (!inputs.length) return null;
  if (inputs.length === 1) return ann[inputs[0]].identity === "smiles" ? "smiles" : "name";
  return "reaction";
}
/* The user's rule: one molecule describes the row -> "molecule"; several inputs
   -> "reaction". Read off the confirmed key when there is one. */
const nounFor = (kind, n) => {
  const w = (kind === "smiles" || kind === "name") ? "molecule"
          : kind ? "reaction" : "row";
  return n === 1 ? w : w + "s";
};
const sessionKeyKind = (session) =>
  ((session && session.clean && session.clean.key) || {}).kind || null;
const rowNoun = (session, n) => nounFor(sessionKeyKind(session), n);
/* The same for a finished run: its manifest records what composed the key.
   Runs from before annotations existed carry no key and were all one molecule
   per row. */
const resNoun = (res, n) =>
  nounFor(((res && res.dataset && res.dataset.key) || {}).kind || "smiles", n);

function ColumnRoles({ session, catalog, ann, setAnn, enc, setEnc, mode, setMode,
                       fp, setFp, sets }) {
  const d = session.detected || {};
  const cands = d.candidates || {};
  const cols = d.all_columns || [];
  const sug = d.suggested_columns || {};
  const vocab = (catalog && catalog.column_roles) || {};
  const roles = vocab.roles || ["ignore", "label", "id", "input", "descriptor", "name"];
  const inputKinds = vocab.input_kinds || [];
  const labelKinds = vocab.label_kinds || [];
  const encoders = (catalog && catalog.encoders) || [];
  const fpSpec = encoders.find(e => e.key === "reaction_fingerprint");
  const backends = (catalog && catalog.reaction_backends) || [];
  const preview = session.preview || {};

  const numericish = new Set([...(cands.descriptor_columns || []),
    ...(cands.outcome_other || []), ...(cands.ee || []), ...(cands.yield || []),
    ...(d.numeric_other || [])]);
  const smilesish = new Set(d.identity_kind === "smiles" ? (cands.ligand || []) : []);
  const defaultIdentity = (col) =>
    (sug[col] && sug[col].identity) ||
    (numericish.has(col) ? "numeric" : smilesish.has(col) ? "smiles" : "name");
  const samples = (col) => {
    if (!(preview.columns || []).includes(col)) return "";
    const seen = [];
    for (const r of preview.rows || []) {           // one record per row
      const v = r[col];
      if (v === null || v === undefined || v === "" || seen.includes(String(v))) continue;
      seen.push(String(v));
      if (seen.length === 3) break;
    }
    return seen.map(v => v.length > 22 ? v.slice(0, 21) + "…" : v).join(", ");
  };
  const describe = (a) => !a || a.role === "ignore" ? "—"
    : a.role === "input" ? `input · ${a.kind} · ${IDENT_LABEL[a.identity] || a.identity}`
    : a.role === "label" ? `label · ${KIND_LABEL[a.kind] || a.kind}`
    : a.role === "descriptor" ? `descriptor · ${IDENT_LABEL[a.identity] || a.identity}`
    : ROLE_LABEL[a.role] || a.role;

  /* Encoders a column may take, by how its values are keyed. A structure is
     looked up in a database or left out; text is a category; a number is used
     as it is unless the chemist says it is a category or an order. */
  const optionsFor = (a) => {
    if (!a || !["input", "descriptor"].includes(a.role)) return [];
    if (a.identity === "smiles") return ["library"];
    if (a.identity === "name") return ["one_hot", "ordinal", "library"];
    return ["numeric", "one_hot", "ordinal"];
  };
  const defaultEncoder = (a) => a.identity === "numeric" ? "numeric" : null;

  const setRole = (col, role) => {
    const s = sug[col] || {};
    let a = { role };
    if (role === "label") a.kind = s.role === "label" ? s.kind : "other";
    if (role === "input") {
      a.kind = s.role === "input" ? s.kind : "reagent";
      a.identity = defaultIdentity(col);
    }
    if (role === "descriptor") {
      const id0 = defaultIdentity(col);
      a.identity = id0 === "smiles" ? "name" : id0;
    }
    setAnn({ ...ann, [col]: a });
    const next = { ...enc };
    const e0 = defaultEncoder(a);
    if (["input", "descriptor"].includes(role) && e0) next[col] = { encoder: e0, params: {} };
    else delete next[col];
    setEnc(next);
  };
  const setField = (col, field, value) => {
    const a = { ...ann[col], [field]: value };
    setAnn({ ...ann, [col]: a });
    if (field === "identity") {
      const next = { ...enc };
      const e0 = defaultEncoder(a);
      if (e0) next[col] = { encoder: e0, params: {} }; else delete next[col];
      setEnc(next);
    }
  };
  const setOne = (col, patch) => setEnc({
    ...enc, [col]: { encoder: "numeric", params: {}, ...(enc[col] || {}), ...patch } });
  const clearEnc = (col) => { const n = { ...enc }; delete n[col]; setEnc(n); };

  const useSuggestions = () => {
    const a = {}; const e = {};
    for (const c of cols) {
      a[c] = sug[c] || { role: "ignore" };
      const e0 = defaultEncoder(a[c]);
      if (["input", "descriptor"].includes(a[c].role) && e0) e[c] = { encoder: e0, params: {} };
    }
    setAnn(a); setEnc(e);
  };
  const ignoreAll = () => {
    setAnn(Object.fromEntries(cols.map(c => [c, { role: "ignore" }]))); setEnc({});
  };

  const inputs = cols.filter(c => ann[c] && ann[c].role === "input");
  const structure = inputs.filter(c => ann[c].identity === "smiles");
  const kind = keyKindOf(ann);
  const nAnnotated = cols.filter(c => ann[c] && ann[c].role !== "ignore").length;
  const nSug = cols.filter(c => sug[c] && sug[c].role !== "ignore").length;
  const expert = useUiMode() === "expert";
  const wholeOk = structure.length > 0 && fpSpec;
  const inFingerprint = (c) => mode === "whole" && ann[c] && ann[c].role === "input"
    && ann[c].identity === "smiles";

  return (
    <>
    <div className="card">
      <h2>What each column is</h2>
      <div className="row" style={{ marginBottom: 8 }}>
        <span className="muted">Mark each column as an input, a label, the id, a
          descriptor, or leave it ignored.</span>
        {nSug > 0 && <button className="link" type="button" onClick={useSuggestions}>
          use the {nSug} suggestions</button>}
        {nAnnotated > 0 && <button className="link" type="button" onClick={ignoreAll}>
          ignore everything</button>}
        <Info>
          <p className="hint">A row is a reaction. Its <b>inputs</b> describe it - a
            ligand, a substrate, a base, a solvent, a temperature - and together they
            identify it: two rows with the same inputs are the same reaction, measured
            twice. A <b>label</b> is what was measured. A <b>descriptor</b> is a number
            already in the file that a model may use but that does not identify the
            reaction. Everything starts ignored on purpose, and an ignored column still
            travels with the table.</p>
          <p className="hint">The <b>descriptors</b> column says whether a model sees
            the input. <i>Identifier only</i>: the column identifies the reaction (two
            rows with the same value are the same reaction) but contributes no
            descriptor. <i>Look it up in a descriptor database</i>: the molecule's
            computed descriptors are joined in from the library you choose. A text
            input can instead be one-hot encoded; a number used as it is.</p>
        </Info>
      </div>
      {kind === "id" && structure.length > 0 && <div className="issue warning"
           style={{ marginBottom: 8 }}>
        <b>Rows will be keyed on the text of{" "}
          <code>{cols.find(c => ann[c] && ann[c].role === "id")}</code>, not on the
          structure.</b>
        <div className="fix">A reaction id is for tables where no single molecule
          identifies a row. Here {structure.length === 1 ? <>the structure column{" "}
          <code>{structure[0]}</code> does</> : "structure columns exist"}, and keying
          on the id text switches off enantiomer folding, the scaffold split and the
          stereochemistry checks. For a one-molecule table mark the id column as{" "}
          <i>name or code</i> instead: the canonical SMILES is then the key, and the
          code stays as the caption.</div>
      </div>}
      <div className="scroll" style={{ maxHeight: 520 }}>
        <table className="grid">
          <thead><tr>
            <th>column</th><th>values</th><th>looks like</th><th>role</th>
            <th>kind</th>{expert && <><th>keyed by</th><th>descriptors</th></>}
          </tr></thead>
          <tbody>
            {cols.map(col => {
              const a = ann[col] || { role: "ignore" };
              const e = enc[col];
              const opts = optionsFor(a);
              const spec = e && encoders.find(x => x.key === e.encoder);
              return (
                <tr key={col} style={a.role === "ignore" ? { opacity: 0.75 } : {}}>
                  <td><code>{col}</code></td>
                  <td className="muted" style={{ maxWidth: 200 }}>{samples(col)}</td>
                  <td className="muted">{describe(sug[col])}</td>
                  <td>
                    <select value={a.role} onChange={ev => setRole(col, ev.target.value)}>
                      {roles.map(r => <option key={r} value={r}>{ROLE_LABEL[r] || r}</option>)}
                    </select>
                  </td>
                  <td>
                    {a.role === "input" && <select value={a.kind}
                        onChange={ev => setField(col, "kind", ev.target.value)}>
                      {inputKinds.map(k => <option key={k} value={k}>{k}</option>)}
                    </select>}
                    {a.role === "label" && <select value={a.kind}
                        onChange={ev => setField(col, "kind", ev.target.value)}>
                      {labelKinds.map(k => <option key={k} value={k}>{KIND_LABEL[k] || k}</option>)}
                    </select>}
                  </td>
                  {expert && <>
                  <td>
                    {a.role === "input" && <select value={a.identity}
                        onChange={ev => setField(col, "identity", ev.target.value)}>
                      {Object.entries(IDENT_LABEL).map(([k, v]) =>
                        <option key={k} value={k}>{v}</option>)}
                    </select>}
                    {a.role === "descriptor" && <select value={a.identity}
                        onChange={ev => setField(col, "identity", ev.target.value)}>
                      <option value="numeric">{IDENT_LABEL.numeric}</option>
                      <option value="name">{IDENT_LABEL.name}</option>
                    </select>}
                  </td>
                  <td>
                    {inFingerprint(col)
                      ? <span className="muted">inside the reaction fingerprint</span>
                      : opts.length > 0 && <>
                        <select value={(e && e.encoder) || ""}
                                onChange={ev => ev.target.value
                                  ? setOne(col, { encoder: ev.target.value, params: {} })
                                  : clearEnc(col)}>
                          <option value="">{a.role === "input" ? "identifier only" : "ignored"}</option>
                          {opts.map(k => {
                            const s = encoders.find(x => x.key === k);
                            return <option key={k} value={k}>{s ? s.label : k}</option>;
                          })}
                        </select>
                        {e && e.encoder === "library" && <>{" "}<select
                          value={(e.params || {}).feature_set || ""}
                          onChange={ev => setOne(col, {
                            params: { ...(e.params || {}), feature_set: ev.target.value || null } })}>
                          <option value="">choose a database...</option>
                          {(sets || []).map(k => <option key={k} value={k}>{k}</option>)}
                        </select>
                        {!(sets || []).length && <span className="muted"> No database is
                          ticked &mdash; pick or download one on the Descriptors step.</span>}</>}
                        {e && e.encoder === "one_hot" && <span className="muted">
                          {" "}pool levels seen fewer than{" "}
                          <input type="number" min={1} max={20} style={{ width: 52 }}
                            value={(e.params || {}).min_level_count ?? 2}
                            onChange={ev => setOne(col, { params: { ...(e.params || {}),
                              min_level_count: Number(ev.target.value) || 1 } })} />
                          {" "}times</span>}
                        {e && e.encoder === "ordinal" && <input type="text"
                          style={{ minWidth: 220, marginLeft: 6 }}
                          placeholder="the order, lowest first, comma separated"
                          value={((e.params || {}).order || []).join(", ")}
                          onChange={ev => setOne(col, { params: { ...(e.params || {}),
                            order: ev.target.value.split(",").map(s => s.trim()).filter(Boolean) } })} />}
                        {spec && spec.available === false && spec.why_not &&
                          <span className="muted"> {spec.why_not}</span>}
                      </>}
                  </td>
                  </>}
                </tr>);
            })}
          </tbody>
        </table>
      </div>

    </div>

      {/* The representation: per input, or the whole reaction at once. Only
          offered once a structure column exists, because a fingerprint hashes a
          reaction SMILES and there is none to build without one. Conditions
          keep their own encoder beside the fingerprint - a temperature is not
          inside the SMILES - and structure columns lose theirs, because they
          are. */}
      {expert && inputs.length > 0 && <div className="card">
        <h2>How the reaction is represented</h2>
        <div className="row">
          <Pick on={mode !== "whole"} onClick={() => setMode("per_input")}
            label="One encoder per input"
            desc="Each input is described on its own: a structure looked up in a descriptor database, a category one-hot encoded, a number as it is." />
          <Pick on={mode === "whole"} disabled={!wholeOk}
            onClick={() => wholeOk && setMode("whole")}
            label="One fingerprint for the whole reaction"
            desc={!structure.length
              ? "Needs at least one structure input to build a reaction SMILES from."
              : `The ${structure.length} structure column(s) become one reaction SMILES, hashed into a fixed vector. Conditions keep their own encoder; nothing else may describe a structure a second time.`} />
        </div>
        {mode === "whole" && <div className="row" style={{ marginTop: 8 }}>
          <span className="muted">Fingerprint:</span>
          <select value={fp.backend || "drfp"}
                  onChange={ev => setFp({ ...fp, backend: ev.target.value })}>
            {backends.map(b => <option key={b.key} value={b.key} disabled={!b.available}>
              {b.label}{b.available ? "" : " (not installed)"}</option>)}
          </select>
          <span className="muted">
            reactants: {structure.filter(c => ann[c].kind !== "product").join(", ") || "none"}
            {" "}&raquo; product: {structure.find(c => ann[c].kind === "product") || "none"}
          </span>
          {backends.find(b => b.key === (fp.backend || "drfp")
            && b.available === false) && <span className="muted">
            {backends.find(b => b.key === (fp.backend || "drfp")).why_not}</span>}
        </div>}
      </div>}

    </>
  );
}

/* Builds the per-column encoder plan the backend runs from the annotations. In
   whole-reaction mode exactly one entry is a fingerprint, keyed on the first
   reactant structure column, with the reactant and product columns taken from
   the annotations in table order - the fingerprint of a.b>>p is not that of
   b.a>>p for every backend, so the order is the table's, not a set's. */
function buildPlan(cols, ann, enc, mode, fp) {
  const plan = {};
  const inputs = cols.filter(c => ann[c] && ann[c].role === "input");
  const structure = inputs.filter(c => ann[c].identity === "smiles");
  for (const c of cols) {
    const a = ann[c];
    if (!a || !["input", "descriptor"].includes(a.role)) continue;
    if (mode === "whole" && a.role === "input" && a.identity === "smiles") continue;
    const e = enc[c];
    if (!e || !e.encoder) continue;
    plan[c] = { encoder: e.encoder, params: { ...(e.params || {}), identity: a.identity } };
  }
  if (mode === "whole" && structure.length) {
    const reactants = structure.filter(c => ann[c].kind !== "product");
    const product = structure.find(c => ann[c].kind === "product") || null;
    const keyCol = reactants.find(c => ann[c].kind === "reactant") || reactants[0] || structure[0];
    plan[keyCol] = { encoder: "reaction_fingerprint",
                     params: { backend: fp.backend || "drfp",
                               reactant_columns: reactants, product_column: product } };
  }
  return plan;
}

/* The files worked on before. One entry per FILE, not per session: re-uploading
   the same spreadsheet mints a new session each time, so a list keyed on the
   session offers the same file four times over. "Open" reuses the newest
   session of that file and keeps the column mapping made for it; "start again"
   re-reads the stored copy into a fresh session, which is what you want when
   the mapping itself is the thing to change. */
function RecentFiles({ setSession, setError, projectName }) {
  const [rows, setRows] = useState(null);
  const [busy, setBusy] = useState(null);

  useEffect(() => {
    api("/api/recent-files").then(setRows).catch(e => setError(e.message));
  }, []);

  const open = async (r) => {
    setBusy(r.session_id); setError(null);
    try { setSession(await api(`/api/sessions/${r.session_id}`)); }
    catch (e) { setError(e.message); } finally { setBusy(null); }
  };
  const again = async (r) => {
    setBusy(r.session_id); setError(null);
    try {
      setSession(await post(`/api/sessions/${r.session_id}/duplicate`,
        projectName && projectName.trim() ? { project_name: projectName.trim() } : {}));
    } catch (e) { setError(e.message); } finally { setBusy(null); }
  };

  if (rows === null) return <p className="hint">Looking for earlier files...</p>;
  if (!rows.length) return (
    <p className="hint">Nothing here yet &mdash; the files you load will be listed
      here so you can pick one up again without finding it on disk.</p>);

  return (
    <table className="grid">
      <thead><tr>
        <th>File</th><th>Project</th><th>Last opened</th><th>Size</th><th></th>
      </tr></thead>
      <tbody>
        {rows.map(r => (
          <tr key={r.session_id}>
            <td>{r.file}
              {r.sheet_used ? <span className="muted"> &mdash; sheet "{r.sheet_used}"</span> : null}</td>
            <td>{r.project_name || <span className="muted">-</span>}
              {r.n_sessions > 1
                ? <span className="muted"> ({r.n_sessions} sessions)</span> : null}</td>
            <td>{(r.created_utc || "").slice(0, 16).replace("T", " ")}</td>
            <td>{r.n_rows ? `${r.n_rows} rows` : "-"}
              {r.n_columns ? `, ${r.n_columns} columns` : ""}</td>
            <td>
              <button className="ghost" disabled={busy === r.session_id}
                      onClick={() => open(r)}>
                {r.confirmed ? "Open" : "Open (columns not set yet)"}
              </button>{" "}
              {/* Offered only when the uploaded copy is still on disk, so the
                  refusal does not arrive after the click. */}
              {r.stored
                ? <button className="link" disabled={busy === r.session_id}
                          onClick={() => again(r)}>start again</button>
                : <span className="muted" title="The uploaded copy is no longer on disk.">
                    file not kept</span>}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function StepData({ session, setSession, setSessionStay, setError, catalog,
                    featureSets }) {
  const [over, setOver] = useState(false);
  const [busy, setBusy] = useState(false);
  // {column: annotation} - what each column is to the reaction. Every column
  // starts ignored; the old ligand/ee/yield keys are derived from this on the
  // server, so nothing here names a "ligand column".
  const [ann, setAnn] = useState({});
  const [policy, setPolicy] = useState("mean");
  // {column: {encoder, params}} for the inputs and descriptors, plus how the
  // reaction is represented: per input, or one fingerprint for the whole thing.
  const [colEnc, setColEnc] = useState({});
  const [mode, setMode] = useState("per_input");
  const [fp, setFp] = useState({ backend: "drfp" });
  const [project, setProject] = useState("");
  const [renaming, setRenaming] = useState(false);
  // Which way of getting a table in is on screen. Three ways fitted on one
  // card badly; "recent" is where a chemist who has been here before starts.
  const [source, setSource] = useState("upload");
  const fileRef = useRef();
  const expert = useUiMode() === "expert";
  // Default mode asks for the reaction temperature BEFORE ee is turned into
  // ΔΔG‡, because the conversion happens when the mapping is confirmed and
  // every free energy in the table depends on it. Expert mode asks on the
  // Workflows step instead (DdgPrompt), where it always has.
  const [tempK, setTempK] = useState("298.15");
  const [tempOk, setTempOk] = useState(false);

  /* Re-reading the file at a different header row re-detects the columns, so the
     dropdowns must follow the new detection rather than keep names that may no
     longer exist. Keyed on the table hash: that is what changed. */
  const hash = session && session.table_hash;
  useEffect(() => {
    if (!session) return;
    const m = session.mapping || {};
    const savedCols = m.columns || {};
    const sug = (session.detected || {}).suggested_columns || {};
    /* Default mode applies the detection's suggestions itself - but only while
       nothing has been annotated, so it never overwrites a choice, and the table
       stays on screen to be checked and confirmed: a wrongly guessed label is a
       wrong model with no symptom. Done HERE, not in ColumnRoles: a child's
       effect runs before its parent's, so this reset used to wipe them. */
    const untouched = !Object.values(savedCols).some(a => a && a.role && a.role !== "ignore");
    if (!expert && untouched && Object.values(sug).some(a => a && a.role !== "ignore")) {
      setAnn({ ...sug });
      setPolicy(session.replicate_policy || "mean");
      setColEnc(Object.fromEntries(Object.entries(sug).filter(([, a]) =>
        a && ["input", "descriptor"].includes(a.role) && a.identity === "numeric")
        .map(([c]) => [c, { encoder: "numeric", params: {} }])));
      setMode("per_input");
      return;
    }
    setAnn({ ...savedCols });
    setPolicy(session.replicate_policy || "mean");
    // The saved plan, split back into the per-column encoders and the
    // whole-reaction choice it was built from.
    const saved = { ...(m.column_encoders || {}) };
    const fpCol = Object.keys(saved).find(c => saved[c].encoder === "reaction_fingerprint");
    if (fpCol) {
      setMode("whole");
      setFp({ backend: (saved[fpCol].params || {}).backend || "drfp" });
      delete saved[fpCol];
    } else setMode("per_input");
    setColEnc(saved);
    const t0 = ((session.clean || {}).ddg_conversion || {}).temperature_k;
    if (t0) setTempK(String(t0));
  }, [session && session.session_id, hash]);

  const hasEe = Object.values(ann).some(a => a && a.role === "label" && a.kind === "ee");
  const tempNum = Number(tempK);
  const tempValid = tempNum >= 150 && tempNum <= 600;
  const needsTemp = !expert && hasEe;

  const upload = async (file) => {
    setBusy(true); setError(null);
    try {
      const fd = new FormData(); fd.append("file", file);
      if (project.trim()) fd.append("project_name", project.trim());
      const s = await api("/api/upload", { method: "POST", body: fd });
      setSession(s);
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  };

  const confirm = async () => {
    setBusy(true); setError(null);
    try {
      // `columns` is the whole mapping; the old keys and how the row is
      // identified are derived from it on the server, in one place.
      setSession(await post(`/api/sessions/${session.session_id}/mapping`,
        { columns: ann,
          column_encoders: buildPlan(session.detected.all_columns, ann, colEnc, mode, fp),
          replicate_policy: expert ? policy : "mean",
          ...(needsTemp ? { temperature_k: tempNum } : {}) }));
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  };

  if (!session) return (
    <div className="card">
      <h2>Data loader</h2>
      <h3>Name your project</h3>
      <div className="row" style={{ marginBottom: 18 }}>
        <input type="text" style={{ minWidth: 340 }}
          placeholder="e.g. Ni hydride, Case Study I"
          value={project} onChange={e => setProject(e.target.value)} />
        <span className="muted">Leave it blank and the filename is used; you can
          rename it at any time.</span>
      </div>

      <div className="row" style={{ marginBottom: 14 }}>
        {[["upload", "Upload a file"], ["recent", "Recently used"],
          ["ord", "Open Reaction Database"]].map(([k, label]) => (
          <button type="button" key={k} onClick={() => setSource(k)}
                  className={`tag ${source === k ? "blue" : ""}`}>{label}</button>
        ))}
      </div>

      {source === "recent" && <RecentFiles setSession={setSession}
        setError={setError} projectName={project} />}

      {source === "ord" &&
        /* `setSessionStay`, not `setSession`: an ORD session arrives with its
           mapping already set, so the auto-advance would skip the Data step and
           the chemist would never see what each column means. */
        <OrdImport setSession={setSessionStay || setSession} setError={setError}
                   projectName={project} />}

      {source === "upload" && <>
      <Info title="Upload your data"
            lead="An Excel or CSV file with one row per reaction.">
        <p className="hint">On the next screen you say what each column is &mdash;
          the reaction's inputs (a ligand, a substrate, a solvent, a temperature),
          what was measured, and what identifies a row &mdash; and nothing is assumed
          for you. A table with one structure column and no measurement is fine too:
          you can screen it with a saved model.</p>
      </Info>
      <div className={`drop ${over ? "over" : ""}`}
           onClick={() => fileRef.current.click()}
           onDragOver={e => { e.preventDefault(); setOver(true); }}
           onDragLeave={() => setOver(false)}
           onDrop={e => { e.preventDefault(); setOver(false);
                          if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]); }}>
        <strong>{busy ? "Reading the file..." : "Drop your file here"}</strong>
        <span>or click to choose - .xlsx, .xls, .csv, .tsv</span>
      </div>
      <input ref={fileRef} type="file" hidden accept=".xlsx,.xls,.csv,.tsv"
             onChange={e => e.target.files[0] && upload(e.target.files[0])} />
      </>}
    </div>
  );

  const liveKind = keyKindOf(ann);
  const structureCols = (session.detected.all_columns || [])
    .filter(c => ann[c] && ann[c].role === "input" && ann[c].identity === "smiles");
  // Before confirm the count is not known; after it, both the key and how often
  // it repeats are on the session.
  const rep = (session.clean && session.clean.replicates)
    || (session.summary && session.summary.replicates) || null;
  const noun = nounFor(sessionKeyKind(session) || liveKind, 2);
  const noun1 = nounFor(sessionKeyKind(session) || liveKind, 1);

  return (
    <>
      <div className="card">
        <div className="spread">
          <div>
            {renaming
              ? <div className="row" style={{ marginBottom: 6 }}>
                  <input type="text" autoFocus style={{ minWidth: 300 }}
                    defaultValue={session.project_name || ""}
                    onKeyDown={async (e) => {
                      if (e.key !== "Enter") return;
                      try {
                        setSession(await post(
                          `/api/sessions/${session.session_id}/project-name`,
                          { project_name: e.target.value }));
                        setRenaming(false);
                      } catch (err) { setError(err.message); }
                    }} />
                  <span className="muted">press Enter to save</span>
                  <button className="link" onClick={() => setRenaming(false)}>cancel</button>
                </div>
              : <h2>{session.project_name || session.file.original_name}{" "}
                  <button className="link" style={{ fontSize: 13, fontWeight: 400 }}
                    onClick={() => setRenaming(true)}>rename</button></h2>}
            <p className="hint">{session.file.original_name}{" - "}
              {session.file.n_rows} rows, {session.file.n_columns} columns
              {session.file.sheet_used ? ` - sheet "${session.file.sheet_used}"` : ""}
</p>
          </div>
          <button className="ghost" onClick={() => { setAnn({}); setSession(null); }}>
            Use a different file
          </button>
        </div>
        <ReadOptions session={session} setSession={setSession} setError={setError} />
        <Table columns={session.preview.columns} rows={session.preview.rows} />
      </div>

      <ColumnRoles session={session} catalog={catalog} ann={ann} setAnn={setAnn}
                   enc={colEnc} setEnc={setColEnc} mode={mode} setMode={setMode}
                   fp={fp} setFp={setFp} sets={featureSets} />

      <div className="card">
        <h2>Repeated {noun}</h2>
        <div className="grid2">
          <div>
            <label className="field">When the same {noun1} was measured more than once</label>
            {expert
              ? <select value={policy} onChange={e => setPolicy(e.target.value)}>
                  <option value="mean">average the replicates</option>
                  <option value="median">take the median</option>
                  <option value="first">keep the first row</option>
                  <option value="none">keep every row separately</option>
                </select>
              : <span>the measurements are averaged
                  <span className="muted"> (Expert mode offers the median, the first
                  row, or keeping every row)</span></span>}
          </div>
          <div className="muted" style={{ alignSelf: "end" }}>
            {/* From the confirmed key, so it is the count the run will see.
                Policy-independent: how many repeat does not change with what is
                done about it. */}
            {rep
              ? <>{rep.n_reactions_with_several_measurements} of {rep.n_reactions} {noun}
                  {" "}carry more than one measurement
                  {rep.n_reactions_with_several_measurements > 0 && <>
                    {" "}({rep.n_rows_in_repeated_reactions} rows, up to {rep.largest_group}
                    {" "}each). "Average the replicates" makes them one row each; "keep
                    every row" keeps all {rep.n_rows_in_repeated_reactions}, grouped
                    together in every split so no {noun1} sits on both sides</>}.
                  {rep.by_id_vs_inputs && <>{" "}
                    {rep.by_id_vs_inputs.n_distinct_ids} reaction ids over{" "}
                    {rep.by_id_vs_inputs.n_distinct_input_combinations} distinct input
                    combinations
                    {rep.by_id_vs_inputs.n_ids_sharing_an_input_combination > 0 && <>
                      {" "}&mdash; {rep.by_id_vs_inputs.n_ids_sharing_an_input_combination}
                      {" "}ids repeat another id's inputs and count as different reactions,
                      because the id is the key</>}
                    {rep.by_id_vs_inputs.n_ids_spanning_several_input_combinations > 0 && <>
                      {" "}&mdash; <b>{rep.by_id_vs_inputs.n_ids_spanning_several_input_combinations}
                      {" "}id(s) span rows whose inputs differ</b>, so the id is not a
                      reaction identifier</>}.</>}
                </>
              : null}
          </div>
        </div>

        {/* What the key costs, from the backend's single capability table, so a
            check that silently never ran is named here instead. */}
        {session.clean && session.identity && session.clean.key
          && session.clean.key.kind !== "smiles" &&
          <div className="issue info" style={{ marginTop: 12 }}>
            <b>{session.clean.key.kind === "reaction"
                ? `Rows are reactions, keyed on the combination of ${(session.clean.key.columns || []).join(", ")}.`
                : session.clean.key.kind === "id"
                ? `Rows are keyed on the reaction id, as exact text.`
                : "Rows are matched on one column, as exact text."}</b>
            <div className="fix">
              {session.clean.key.kind === "reaction"
                ? "Each structure column is still a molecule and can be looked up in a descriptor database on its own. What is not available is everything that treats the whole row as one molecule:"
                : <>Trimmed of whitespace and case-folded, so <code>L9</code> and
                  {" "}<code>l9</code> are one &mdash; but <code>L9</code> and{" "}
                  <code>L-9</code> are not, because guessing that a hyphen is noise
                  would be text-matching chemistry. Unavailable:</>}
              <ul style={{ margin: "6px 0 0 0" }}>
                {(session.identity.unavailable || []).map(u =>
                  <li key={u.capability}><b>{u.capability.replace(/_/g, " ")}</b>
                    {" "}&mdash; {u.why}</li>)}
              </ul>
            </div>
          </div>}
        {session.clean && (session.clean.identity_collisions || {}).note &&
          <div className="issue warning" style={{ marginTop: 12 }}>
            <b>{session.clean.identity_collisions.note}</b>
            <div className="fix">
              {Object.entries(session.clean.identity_collisions.merged || {})
                .slice(0, 8).map(([k, vs]) =>
                  <div key={k}>
                    {vs.map((v, i) => <React.Fragment key={v}>
                      {i > 0 && ", "}<code>{v}</code></React.Fragment>)}
                    {" "}&rarr; one {noun1}</div>)}
            </div>
          </div>}
      </div>

      <div className="card">
        <h2>Checks</h2>
        {/* The server's checks describe the LAST confirmed annotation. Once the
            table above says a row has a key, the "nothing says what a row is"
            error is stale and is dropped here rather than left on screen; any
            other change is flagged as unchecked until confirm. */}
        {(() => {
          const stale = JSON.stringify(ann) !==
            JSON.stringify((session.mapping || {}).columns || {});
          const shown = session.issues.filter(i =>
            !(liveKind && i.code === "NO_LIGAND_COLUMN"));
          return <>
            {stale && <p className="muted">The annotations changed since the last
              check &mdash; confirm to re-run it.</p>}
            {shown.length === 0
              ? (!stale && <div className="issue info"><b>No problems found.</b></div>)
              : <Issues items={shown} />}
          </>;
        })()}
        {needsTemp && <div className="issue info" style={{ marginTop: 14 }}>
          <b>ee will be converted to &Delta;&Delta;G&#8225;, the outcome Default mode
            models.</b>
          <div className="fix">
            <div className="row">
              <span>Reaction temperature</span>
              <input type="number" step="0.01" min="150" max="600" style={{ width: 90 }}
                     value={tempK} onChange={e => { setTempK(e.target.value); setTempOk(false); }} />
              <span>K{tempValid && Math.abs(tempNum - 273.15) > 0.001 &&
                ` (${(tempNum - 273.15).toFixed(1)} °C)`}</span>
              <label className="row" style={{ gap: 6 }}>
                <input type="checkbox" checked={tempOk} disabled={!tempValid}
                       onChange={e => setTempOk(e.target.checked)} />
                this is the temperature the reaction was run at</label>
              <Info>
                <p className="hint">&Delta;&Delta;G&#8225; = RT&#183;ln[(100&nbsp;+&nbsp;ee)/(100&nbsp;&minus;&nbsp;ee)]
                  is the free-energy difference between the two transition states,
                  which the descriptors act on roughly linearly; ee compresses
                  exactly the region you care about. T enters every value, so a
                  wrong temperature rescales the whole outcome column. 298.15 K is
                  25 &deg;C. Accepted between 150 and 600 K.</p>
              </Info>
            </div>
            {!tempValid && <div>Enter a temperature between 150 and 600 K.</div>}
          </div>
        </div>}
        <div className="row" style={{ marginTop: 14 }}>
          <button className="primary" onClick={confirm}
                  disabled={busy || !liveKind || (needsTemp && !(tempOk && tempValid))}
                  title={!liveKind ? "Annotate at least one reaction input, or the reaction id"
                    : needsTemp && !tempOk ? "Confirm the reaction temperature first" : ""}>
            {busy ? "Checking..." : "Confirm and continue"}
          </button>
          {!liveKind && <span className="muted">
            Nothing says what a row is yet: mark the columns that describe the reaction
            as inputs, or one column as the reaction id.</span>}
          {session.clean && <span className="muted">
            Ready: {session.clean.rows_out} {rowNoun(session, session.clean.rows_out)}
            {session.clean.rows_dropped_unusable_key ?
              ` - ${session.clean.rows_dropped_unusable_key} dropped (${session.clean.rows_dropped_reason})` : ""}
            {session.clean.rows_merged_as_replicates ?
              ` - ${session.clean.rows_merged_as_replicates} merged as replicates` : ""}
            {" - outcomes: "}{session.clean.available_outcomes.join(", ") || "none"}
          </span>}
        </div>
        {(session.blocking_issues || []).length > 0 &&
          <p className="muted" style={{ marginTop: 10 }}>
            The red items stop the pipeline. Fix them in your file and upload it again.
          </p>}
      </div>

      <SessionStructures session={session}
                         setSession={setSessionStay || setSession}
                         column={structureCols[0] || null}
                         confirmedIsMolecule={sessionKeyKind(session) === "smiles"}
                         setError={setError} />
    </>
  );
}

/* --------------------------------------------------- step 2: descriptors --- */
/* Connecting a database that lives elsewhere - typically a synced group folder.
   Only the path is stored; no descriptor value is copied into the project. */
function ConnectStore({ onDone, setError, startOpen = false }) {
  const [open, setOpen] = useState(startOpen);
  const [key, setKey] = useState("");
  const [path, setPath] = useState("");
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);

  const connect = async () => {
    setBusy(true); setError(null);
    try {
      const r = await post("/api/features/connect", { key, path, note });
      setOpen(false); setKey(""); setPath(""); setNote("");
      onDone(r);
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  };

  if (!open) return (
    <button className="ghost" onClick={() => setOpen(true)}>
      Connect a database stored elsewhere</button>
  );

  return (
    <div className="card" style={{ background: "#fbfcfe" }}>
      <Info title="Connect a database"><p className="hint">Point at a descriptor table (.csv, .xlsx, .parquet) or at a folder holding one. A <code>metadata.json</code> is optional: without one the ligand column is detected and the database is flagged as lacking provenance.
        It can sit in Box, SharePoint, Drive or on a network share — anywhere this
        Mac can see it. Nothing is copied: the app reads it in place, so when the
        folder syncs, the app sees the new data.</p></Info>
      <div className="row">
        <div>
          <label className="field">Name it (shown in the list)</label>
          <input type="text" value={key} placeholder="NiH2"
            onChange={e => setKey(e.target.value)} />
        </div>
        <div style={{ flex: 1, minWidth: 320 }}>
          <label className="field">File or folder path</label>
          <input type="text" value={path} style={{ width: "100%" }}
            placeholder="/Users/you/Library/CloudStorage/Box-Box/ligand_descriptors/NiH2"
            onChange={e => setPath(e.target.value)} />
        </div>
      </div>
      <div className="row" style={{ marginTop: 10 }}>
        <div style={{ flex: 1, minWidth: 320 }}>
          <label className="field">Note (optional)</label>
          <input type="text" value={note} style={{ width: "100%" }}
            placeholder="shared group store, synced by Box"
            onChange={e => setNote(e.target.value)} />
        </div>
      </div>
      <p className="muted" style={{ marginTop: 8 }}>
        In Finder, right-click the folder and hold Option to copy its path.
      </p>
      <div className="row" style={{ marginTop: 12 }}>
        <button className="primary" onClick={connect} disabled={busy || !key || !path}>
          {busy ? "Checking…" : "Connect"}</button>
        <button className="ghost" onClick={() => setOpen(false)}>Cancel</button>
      </div>
    </div>
  );
}

/* Where this database's conformer geometries live, so the 3D structure behind a
   condensed value can be shown.

   Optional by design, and its absence is a warning rather than a failure: most
   databases ship a table and no calculation tree at all, and every other part
   of a descriptor works without one. Point it at the folder and the app finds
   the tables itself - a calculation folder holds tables for several libraries,
   so each candidate is matched against THIS database rather than taken on the
   shape of its header. */
function DescriptorSpreadStore({ fs, sessionId, setError }) {
  const [state, setState] = useState(null);
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [pick, setPick] = useState(null);

  const load = async () => {
    setBusy(true); setError(null);
    try {
      setState(await api(`/api/features/${fs.key}/spread`
        + (sessionId ? `?session_id=${sessionId}` : "")));
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  };
  const show = () => { setOpen(!open); if (!open && !state) load(); };

  if (!fs.usable) return null;
  const sum = state && state.summary;
  const bands = (sum && sum.bands) || {};
  return (
    <div style={{ marginTop: 8, borderTop: "1px solid #eef1f6", paddingTop: 8 }}
         onClick={e => e.stopPropagation()}>
      <div className="spread" style={{ alignItems: "baseline" }}>
        <b style={{ fontSize: 12 }}>Conformer spread</b>
        <button className="link" type="button" onClick={show} disabled={busy}>
          {busy ? "measuring..." : open ? "hide" : "check these descriptors"}</button>
      </div>
      {open && <>
        <Info lead={"Does a descriptor separate your molecules by more than its "
                  + "own conformers scatter? Where it does not, the condensed "
                  + "value is mostly a statement about which conformers the "
                  + "search happened to find."}>
          <p>Each condensed descriptor - <code>_Boltz</code>, <code>_low_E</code>,{" "}
            <code>_min</code>, <code>_max</code> - is one number standing in for
            a whole ensemble. The spread between molecules is the part a model
            can learn from; the spread within one molecule&rsquo;s conformers is
            a property of the conformer search. Their ratio is the intraclass
            correlation, and a descriptor below{" "}
            {sum ? num(sum.thresholds.marginal, 2) : "0.5"} scatters further
            inside one molecule than it does between molecules.</p>
          <p>The two are weighted differently per condensation and that is not a
            detail: a Boltzmann average never saw the unpopulated conformers, so
            their scatter is not charged to it, while a <code>_min</code> or{" "}
            <code>_max</code> is usually reached in exactly such a conformer.</p>
          <p>Nothing is excluded by this. It is a flag that says where to look
            first, and a descriptor flagged here can still turn out to carry
            real signal.</p>
        </Info>
        {state && !state.ok && <p className="muted">{state.reason}</p>}
        {state && state.ok && sum && <>
          <p className="hint">
            {sum.n_descriptors} descriptor(s) over {state.n_molecules} molecule(s)
            and {state.n_conformers} conformer(s) of theirs
            {state.restricted
              ? ` (of the ${state.restricted.n_requested} in this dataset, `
                + `${state.restricted.n_not_in_database} are not in this database)`
              : ", over the whole database"}.
            {" "}Condensations judged: {(sum.condensations || []).join(", ")}.
          </p>
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
            <span className="tag pass">{bands.resolved || 0} vary between molecules</span>
            <span className="tag borderline">{bands.marginal || 0} part conformer noise</span>
            <span className="tag fail">{bands.conformer_dominated || 0} conformer-dominated</span>
            {bands.unavailable ? <span className="tag untested">
              {bands.unavailable} constant here</span> : null}
          </div>
          {sum.worst.length > 0 && <>
            <p className="hint" style={{ marginTop: 8 }}>
              Worst first - click one to see the conformers behind it:</p>
            <div className="scroll">
              <table className="grid">
                <thead><tr><th>descriptor</th><th>worst condensation</th>
                  <th>ICC</th><th></th></tr></thead>
                <tbody>
                  {sum.worst.map(w => (
                    <tr key={w.descriptor}>
                      <td className="wrap">{w.descriptor}</td>
                      <td>_{w.condensation}</td>
                      <td>{num(w.icc, 2)}</td>
                      <td><button className="link" type="button"
                              onClick={() => setPick(pick && pick.descriptor === w.descriptor
                                ? null : w)}>
                        {pick && pick.descriptor === w.descriptor ? "hide" : "show"}</button></td>
                    </tr>))}
                </tbody>
              </table>
            </div></>}
          {pick && <LibrarySpreadPlot fs={fs} name={pick.descriptor}
                                      condensation={pick.condensation}
                                      sessionId={sessionId} setError={setError} />}
        </>}
      </>}
    </div>
  );
}

/* One descriptor's conformer strips, from the Descriptors step - the same plot
   the model card shows, before a model exists to put it on. */
function LibrarySpreadPlot({ fs, name, condensation, sessionId, setError }) {
  const [data, setData] = useState(null);
  useEffect(() => {
    setData(null);
    api(`/api/features/${fs.key}/spread-plot?name=${encodeURIComponent(name)}`
      + (condensation ? `&condensation=${encodeURIComponent(condensation)}` : "")
      + (sessionId ? `&session_id=${sessionId}` : ""))
      .then(setData).catch(e => setError(e.message));
  }, [fs.key, name, condensation, sessionId]);
  if (!data) return <p className="muted">Loading {name}...</p>;
  if (data.ok === false) return <p className="muted">{data.reason}</p>;
  const p = data.profile || {};
  return (
    <div style={{ marginTop: 8 }}>
      <div className="spread" style={{ alignItems: "baseline" }}>
        <b style={{ fontSize: 12 }}>{name}{condensation ? `_${condensation}` : ""}</b>
        <SpreadBadge spread={p} />
      </div>
      <p className="muted">{p.note}</p>
      {p.search_size_note && <p className="muted"><b>Also:</b> {p.search_size_note}</p>}
      <BokehBox payload={data} />
      <p className="muted">
        One row per molecule: the bar is the range its conformers span, each dot
        is one conformer sized by Boltzmann weight, the red diamond is the
        _{data.condensation} value shipped.
        {data.omitted_note ? ` ${data.omitted_note}` : ""}</p>
    </div>
  );
}

function StructureStore({ fs, setError }) {
  const [state, setState] = useState(null);
  const [open, setOpen] = useState(false);
  const [path, setPath] = useState("");
  const [found, setFound] = useState(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => { let dead = false;
    api(`/api/features/${fs.key}/structures`)
      .then(r => { if (!dead) setState(r); }).catch(() => {});
    return () => { dead = true; }; }, [fs.key]);

  const scan = async () => {
    setBusy(true); setError(null); setFound(null);
    try { setFound(await post(`/api/features/${fs.key}/structures/scan`, { path })); }
    catch (e) { setError(e.message); } finally { setBusy(false); }
  };
  const save = async (config) => {
    setBusy(true); setError(null);
    try {
      setState(await post(`/api/features/${fs.key}/structures`, { config }));
      setOpen(false); setFound(null);
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  };

  if (!fs.usable) return null;
  const on = state && state.ok;

  return (
    <div style={{ marginTop: 10, borderTop: "1px solid #eef1f6", paddingTop: 8 }}>
      <div className="spread">
        <b style={{ fontSize: 12 }}>Structures</b>
        <button className="link" type="button" style={{ fontSize: 11 }}
                onClick={(e) => { e.stopPropagation(); setOpen(!open); }}>
          {on ? "change" : "connect"}</button>
      </div>
      {on
        ? <div className="muted" style={{ fontSize: 11 }}>
            {state.n_conformers} conformers over {state.n_molecules} molecules.
            {state.has_per_conformer_values
              ? " The conformer behind a min, max or lowest-energy value can be shown."
              : " Lowest-energy conformers only."}
            {state.pruning_note
              ? <div style={{ marginTop: 2 }}>{state.pruning_note}</div> : null}
            {state.per_conformer_note
              ? <div style={{ marginTop: 2 }}>{state.per_conformer_note}</div> : null}
          </div>
        : <div className="muted" style={{ fontSize: 11 }}>
            No geometries connected — the 3D structure behind a value will not be
            available for this database's descriptors. Nothing else is affected.
          </div>}

      {open && <div className="card" style={{ marginTop: 8, background: "#fbfcfe" }}
                    onClick={e => e.stopPropagation()}>
        <Info title="Where the geometries are"><p className="hint">Point at the folder the calculations were run in. The app looks for the tables that say which conformer is which - one row per conformer with a folder path, a geometry filename and an energy - and checks how many of this database's molecules each one actually covers, because a calculation folder usually holds tables for several libraries. Nothing is copied: the xyz files are read where they are.</p></Info>
        <label className="field">Calculation folder</label>
        <input type="text" value={path} style={{ width: "100%" }}
               placeholder="/Users/you/Desktop/orca_descriptors_prod"
               onChange={e => setPath(e.target.value)} />
        <div className="row" style={{ marginTop: 10 }}>
          <button className="primary" onClick={scan} disabled={busy || !path}>
            {busy ? "Looking…" : "Look for structures"}</button>
          {on && <button className="ghost" onClick={() => save(null)} disabled={busy}>
            Forget them</button>}
          <button className="ghost" onClick={() => { setOpen(false); setFound(null); }}>
            Cancel</button>
        </div>

        {found && <div style={{ marginTop: 10 }}>
          {found.ok
            ? <>
                <p className="muted">
                  Found <b>{found.numbering.file}</b>, covering{" "}
                  {found.numbering.n_molecules_matched} of{" "}
                  {found.n_library_molecules} molecules in this database.
                  {found.per_conformer
                    ? <> Per-conformer values from <b>{found.per_conformer.file}</b>,
                        so min and max can be traced to a conformer.</>
                    : <> {found.per_conformer_note}</>}
                  {found.partial_note ? ` ${found.partial_note}` : ""}
                </p>
                <button className="primary" onClick={() => save(found.config)}
                        disabled={busy}>Use these</button>
              </>
            : <p className="muted">{found.reason}</p>}
          {(found.candidates || []).length > 1 &&
            <details style={{ marginTop: 8 }}>
              <summary className="muted">
                {found.candidates.length} tables looked at</summary>
              <table className="grid" style={{ marginTop: 6 }}><tbody>
                {found.candidates.slice(0, 20).map(c =>
                  <tr key={c.path}>
                    <td className="wrap">{c.file}</td>
                    <td>{c.kind === "numbering" ? "conformer list" : "per-conformer values"}</td>
                    <td>{c.n_molecules_matched} of {found.n_library_molecules} molecules</td>
                  </tr>)}
              </tbody></table>
            </details>}
        </div>}
      </div>}
    </div>
  );
}

/* A whole descriptor-calculation repository at once.

   A library produced by the orca_descriptors pipeline is three files and a tree
   of geometries, and connecting one by hand means three paths plus a metadata
   block. The repository's own specs/*.yaml already say all of it, so one path
   lists every library in it and connecting one brings the table, the
   provenance, the site labels and the structures together.

   Nothing is written into the repository: the table is read in place and the
   generated metadata is kept in this project. */
/* Pull a library down from the cluster, extract it, connect it - the laptop
   half of orca_descriptors, run from here (`backend/cluster_sync.py`). Two files
   decide everything: the spec (name, and where the geometries must land) and the
   library config handed to `orcadesc submit` (where the cluster wrote them, and
   the SMILES list). A dry run comes first, so the size is confirmed before
   anything moves; nothing is written on the cluster and no password is ever
   asked for - a key loaded with ssh-add is the only way in. */
function ClusterSync({ onDone, setError, preset, startOpen = false }) {
  const [open, setOpen] = useState(!!preset || startOpen);
  const [env, setEnv] = useState(null);
  const [f, setF] = useState({ repo: "", spec: "", config: "", host: "",
                               library_dir: "", python: "", key: "", jobs: 4,
                               ...(preset || {}) });
  const [plan, setPlan] = useState(null);
  const [job, setJob] = useState(null);
  const [busy, setBusy] = useState(false);
  // Signing in: {status, prompt, n, auth_id, error}. The answer box is local
  // state only, cleared the moment it is sent; it is never put in `f`, so it
  // cannot reach the remembered settings or the job record.
  const [conn, setConn] = useState(null);
  const [reply, setReply] = useState("");
  const set = (patch) => { setPlan(null); setF(x => ({ ...x, ...patch })); };
  const host = (f.host || "").trim();
  const signedIn = !host || (conn && conn.status === "connected");

  useEffect(() => {
    setConn(null);
    if (!open || !host) return;
    const t = setTimeout(() => api(`/api/cluster-sync/connected?host=${encodeURIComponent(host)}`)
      .then(r => setConn(r.connected ? { status: "connected" } : null)).catch(() => {}), 400);
    return () => clearTimeout(t);
  }, [host, open]);
  useEffect(() => {
    if (!conn || !conn.auth_id || !["starting", "waiting"].includes(conn.status)) return;
    const t = setInterval(() => api(`/api/cluster-sync/connect/${conn.auth_id}`)
      .then(s => setConn(c => ({ ...c, ...s }))).catch(e => setConn({ status: "failed", error: e.message })), 800);
    return () => clearInterval(t);
  }, [conn && conn.auth_id, conn && conn.status]);
  const signIn = async () => {
    setError(null); setReply("");
    try { setConn(await post("/api/cluster-sync/connect", { host })); }
    catch (e) { setError(e.message); }
  };
  const sendReply = async () => {
    const value = reply; setReply("");
    try { await post(`/api/cluster-sync/connect/${conn.auth_id}/answer`, { n: conn.n, answer: value });
          setConn(c => ({ ...c, status: "starting", prompt: null })); }
    catch (e) { setError(e.message); }
  };
  const signOut = async () => {
    try { await post("/api/cluster-sync/disconnect", { host }); setConn(null); }
    catch (e) { setError(e.message); }
  };

  const loadEnv = (repo) => api(`/api/cluster-sync/environment${repo
      ? `?repo=${encodeURIComponent(repo)}` : ""}`)
    .then(e => { setEnv(e);
      setF(x => ({ ...x, repo: x.repo || repo || (e.repos || [])[0] || "",
                   python: x.python || e.python || "" })); })
    .catch(e => setError(e.message));
  useEffect(() => { if (open) loadEnv(f.repo); }, [open]);
  useEffect(() => { if (open && f.repo) loadEnv(f.repo); }, [f.repo]);

  // Picking a spec fills in what was used for that library last time.
  const pickSpec = (file) => {
    const s = ((env && env.specs) || []).find(x => x.file === file);
    const r = s && env.remembered && env.remembered[s.name];
    set({ spec: file, ...(r ? { config: r.config || "", host: r.host || "",
                                library_dir: r.library_dir || "",
                                key: r.key || "" } : {}) });
  };

  const dry = async () => {
    setBusy(true); setError(null); setPlan(null);
    try { setPlan(await post("/api/cluster-sync/plan", f)); }
    catch (e) { setError(e.message); } finally { setBusy(false); }
  };
  const go = async () => {
    setBusy(true); setError(null);
    try { setJob(await post("/api/cluster-sync/start", f)); }
    catch (e) { setError(e.message); } finally { setBusy(false); }
  };
  useEffect(() => {
    if (!job || job.status !== "running") return;
    const t = setInterval(() => api(`/api/cluster-sync/jobs/${job.job_id}`)
      .then(j => { setJob(j); if (j.status === "done") onDone && onDone(j); })
      .catch(() => {}), 2000);
    return () => clearInterval(t);
  }, [job && job.job_id, job && job.status]);

  if (!open) return (
    <button className="ghost" onClick={() => setOpen(true)}>
      Get a library from the cluster</button>);

  const mb = (b) => b == null ? "?" : b > 1e9 ? `${(b / 1e9).toFixed(2)} GB`
    : b > 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.round(b / 1e3)} kB`;
  const specs = (env && env.specs) || [];
  const configs = (env && env.configs) || [];
  return (
    <div className="card" style={{ background: "#fbfcfe", width: "100%" }}>
      <Info title="Get a library from the cluster" level="h2"><p className="hint">The
          laptop half of orca_descriptors, done for you: copy each conformer&rsquo;s
          <code> optimization.xyz</code> and <code>orca_condensed.json</code> from
          the cluster into the repository&rsquo;s <code>DATA/</code> folder, run
          <code> desc_utils.run all</code> with the pipeline&rsquo;s own
          environment, then connect the tables it writes. Only those two files per
          conformer travel (about 0.5 MB each); nothing on the cluster is changed;
          nothing here is deleted. To reach the cluster, press <b>Connect</b> and
          answer what it asks - your password, a Duo or one-time code - exactly
          as you would at a terminal. The answers go straight to <code>ssh</code>
          and are never stored or logged; the connection then stays open for 15
          idle minutes so the copy does not ask again. With an SSH key loaded
          (<code>ssh-add</code>) it asks nothing.</p></Info>
      <div className="grid2">
        <div>
          <label className="field">orca_descriptors folder on this computer</label>
          <input type="text" value={f.repo} style={{ width: "100%" }}
                 placeholder="/Users/you/Desktop/orca_descriptors"
                 onChange={e => set({ repo: e.target.value })} />
        </div>
        <div>
          <label className="field">Spec (which molecules, which descriptors)</label>
          <select value={f.spec} onChange={e => pickSpec(e.target.value)}
                  style={{ width: "100%" }}>
            <option value="">choose a spec...</option>
            {specs.map(s => <option key={s.file} value={s.file} disabled={!!s.error}>
              {s.file}{s.name ? ` - ${s.name}` : ""}{s.error ? " (unreadable)" : ""}</option>)}
          </select>
        </div>
        <div>
          <label className="field">Library config (the file given to orcadesc submit)</label>
          <select value={f.config} onChange={e => set({ config: e.target.value })}
                  style={{ width: "100%" }}>
            <option value="">none - type the cluster folder instead</option>
            {configs.map(c => <option key={c} value={c}>{c}</option>)}
          </select>
        </div>
        <div>
          <label className="field">Cluster folder (library_dir)</label>
          <input type="text" value={f.library_dir} style={{ width: "100%" }}
                 placeholder={f.config ? "read from the config" : "/groups/yourlab/DATA/orca/LIB"}
                 onChange={e => set({ library_dir: e.target.value })} />
        </div>
        <div>
          <label className="field">Cluster (SSH host)</label>
          <input type="text" value={f.host} list="ssh-hosts" style={{ width: "100%" }}
                 placeholder="blank = a folder on this computer or a mounted drive"
                 onChange={e => set({ host: e.target.value })} />
          <datalist id="ssh-hosts">
            {((env && env.hosts) || []).map(h => <option key={h} value={h} />)}
          </datalist>
        </div>
        <div>
          <label className="field">gp_env python</label>
          <input type="text" value={f.python} style={{ width: "100%" }}
                 placeholder="~/miniconda3/envs/gp_env/bin/python"
                 onChange={e => set({ python: e.target.value })} />
          {env && !env.python && !f.python && <span className="muted">Not found
            automatically - <code>conda env list</code> shows where it is.</span>}
        </div>
        <div>
          <label className="field">Name it here</label>
          <input type="text" value={f.key} placeholder="the spec's library name"
                 onChange={e => set({ key: e.target.value })} />
        </div>
        <div>
          <label className="field">Parallel jobs for the extraction</label>
          <input type="number" min={1} max={32} value={f.jobs} style={{ width: 70 }}
                 onChange={e => set({ jobs: +e.target.value || 1 })} />
        </div>
      </div>
      {host && <div className="issue info" style={{ marginTop: 12 }}>
        {(!conn || conn.status === "failed") && <>
          <b>Sign in to {host}</b>
          <div className="fix">
            {conn && conn.error && <p style={{ whiteSpace: "pre-wrap" }}>{conn.error}</p>}
            <button className="primary" onClick={signIn}>Connect</button>
          </div></>}
        {conn && conn.status === "starting" && <b>Connecting to {host}...</b>}
        {conn && conn.status === "waiting" && <>
          {/* The cluster's own question, shown as text. What is typed is hidden
              unless the question is a yes/no, such as accepting a new host key. */}
          <b>{host} asks: {conn.prompt}</b>
          <div className="fix"><div className="row">
            <input type={/\(yes\/no/i.test(conn.prompt || "") ? "text" : "password"}
                   autoComplete="off" autoFocus value={reply} style={{ minWidth: 260 }}
                   onChange={e => setReply(e.target.value)}
                   onKeyDown={e => { if (e.key === "Enter") sendReply(); }} />
            <button className="primary" onClick={sendReply}>Send</button>
            <button className="ghost" onClick={() =>
              post(`/api/cluster-sync/connect/${conn.auth_id}/cancel`, {}).catch(() => {})}>
              Cancel</button>
          </div>
          <span className="muted">Sent only to ssh on this computer; never stored.</span></div></>}
        {conn && conn.status === "connected" && <>
          <b>Signed in to {host}</b>
          <div className="fix">The connection stays open for 15 idle minutes, so
            checking and copying will not ask again.{" "}
            <button className="link" onClick={signOut}>Disconnect</button></div></>}
      </div>}

      <div className="row" style={{ marginTop: 12 }}>
        <button className="primary" onClick={dry}
                disabled={busy || !signedIn || !f.repo || !f.spec || (!f.config && !f.library_dir)}>
          {busy && !plan ? "Asking the cluster..." : "Check what would be copied"}</button>
        {!preset && <button className="ghost" onClick={() => setOpen(false)}>Close</button>}
      </div>

      {plan && <div className="issue info" style={{ marginTop: 12 }}>
        <b>{plan.n_files_to_transfer ?? "?"} file(s), {mb(plan.bytes_to_transfer)}, to
          copy for {plan.library}</b>
        <div className="fix">
          This writes into <code>{plan.dest}</code> and adds date-stamped tables to the
          repository folder - the same places the manual workflow does. Then:
          <pre className="cmd">{(plan.commands.pull || []).join(" ")}{"\n"}
            {plan.commands.extract ? plan.commands.extract.join(" ")
              : "(gp_env python not found - give its path above)"}</pre>
          <button className="primary" onClick={go}
                  disabled={busy || !signedIn || !plan.python_found || (job && job.status === "running")}>
            Copy, extract and connect</button>
        </div>
      </div>}

      {job && <div className={`issue ${job.status === "failed" ? "error"
          : job.status === "done" ? "info" : "warning"}`} style={{ marginTop: 12 }}>
        <b>{job.status === "running" ? `Running: ${job.stage}...`
          : job.status === "done" ? `Done - connected as ${job.key}`
          : `Stopped at ${job.stage}`}</b>
        <div className="fix">
          {job.error && <p>{job.error}</p>}
          {(job.steps || []).map((s, i) => <div key={i}>{s.stage}: exit {s.exit_code}
            {s.n_files_to_transfer != null ? `, ${s.n_files_to_transfer} file(s)` : ""}</div>)}
          {job.tables && <div>Tables: {Object.entries(job.tables).map(([k, v]) =>
            `${k}${v.new ? " (new)" : ""}`).join(", ")}</div>}
          {job.log_tail && <details><summary>Log</summary>
            <pre className="cmd">{job.log_tail}</pre></details>}
          <div className="muted">Recorded in data/cluster_sync/{job.job_id}/job.json</div>
        </div>
      </div>}
    </div>
  );
}

/* What one library is missing for this table, in two parts with two remedies
   (`POST /api/sessions/{id}/gaps/{key}`). A molecule with no row has to be
   computed - only if it is genuinely absent; one found as a mirror image,
   tautomer or salt is already there. A molecule with a row but blank
   descriptors usually has its reason in the pipeline's conformers_to_check
   table, and a re-extraction may fill it. Nothing here runs on the cluster: the
   window writes the SMILES list and the commands, and the pull back is the
   ClusterSync panel. */
function GapsWindow({ setKey, session, cov, setError, onClose, onRequest, onRefreshed }) {
  const [g, setG] = useState(null);
  const [copied, setCopied] = useState(false);
  const [resync, setResync] = useState(false);
  useEffect(() => {
    post(`/api/sessions/${session.session_id}/gaps/${encodeURIComponent(setKey)}`, {})
      .then(setG).catch(e => { setError(e.message); onClose(); });
  }, [setKey]);
  const text = g ? g.absent.smiles_lines.join("\n") + (g.absent.smiles_lines.length ? "\n" : "") : "";
  const download = () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
    a.download = `${setKey}_to_compute.txt`; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  const copy = async () => {
    try { await navigator.clipboard.writeText(text); setCopied(true); }
    catch (e) { setError("The browser would not copy; use Download instead."); }
  };
  const rem = (g && g.remembered) || {};
  const cfg = rem.config || "<your library config>.yaml";
  const recoverable = g ? Object.entries(g.absent.by_cause || {})
    .filter(([cause]) => cause !== "absent") : [];

  return (
    <div className="modal-back" onClick={onClose}>
      <div className="modal" onClick={e => e.stopPropagation()}>
        <div className="spread">
          <h2>Fill the gaps in {setKey}</h2>
          <button className="ghost" onClick={onClose}>Close</button>
        </div>
        {!g && <p className="muted">Looking...</p>}
        {g && <>
          <h3>{g.absent.n} molecule(s) not in the database</h3>
          {recoverable.length > 0 && <div className="issue info">
            <b>Some of these are in the database under another form</b>
            <div className="fix">{recoverable.map(([cause, items]) =>
              <div key={cause}><b>{cause}</b>: {items.length} -{" "}
                {(items[0] || {}).message}</div>)}
              They are left off the list below: computing them again would add a
              duplicate under a second name. Fix the input, or rely on the folding.</div>
          </div>}
          {g.absent.smiles_lines.length > 0 ? <>
            <p>{g.absent.smiles_lines.length} to compute, in the format of an
              orcadesc <code>smiles:</code> file - SMILES, then your name for it:</p>
            <pre className="cmd">{text}</pre>
            <div className="row">
              <button className="primary" onClick={download}>Download .txt</button>
              <button className="ghost" onClick={copy}>{copied ? "Copied" : "Copy"}</button>
              <button className="ghost" onClick={() => onRequest(null)}>
                Also record a calculation request</button>
            </div>
            <p style={{ marginTop: 12 }}><b>Then, on the cluster</b> (nothing here runs
              there):</p>
            <ol>
              <li>Add these lines to the SMILES file your library config names
                {rem.config ? <> (<code>{cfg}</code>)</> : ""}.</li>
              <li>Run the submit again. Finished molecules are skipped, so only the new
                ones are computed:
                <pre className="cmd">orcadesc submit {cfg}{"\n"}orcadesc status {cfg}</pre></li>
              <li>When the jobs have finished, come back and use <b>Sync and
                re-extract</b> below (or <i>Get a library from the cluster</i>).</li>
            </ol>
          </> : g.absent.n > 0 ? <p className="muted">None of them needs computing.</p>
            : <p className="muted">Every molecule of your table has a row.</p>}

          <h3 style={{ marginTop: 18 }}>{g.partial.n} molecule(s) with some
            descriptors blank</h3>
          {g.partial.n > 0 && <>
            <p className="muted">{g.partial.n_blank_columns} descriptor column(s) are
              blank for at least one of them. The pipeline leaves a value blank when a
              conformer could not be numbered or its ORCA job did not finish, and for
              sparse terms (a third NBO lone pair, say) that exist only in some
              conformers.</p>
            <details><summary>Which molecules, which columns, and why</summary>
              <pre className="cmd">{Object.entries(g.partial.molecules).slice(0, 60)
                .map(([lg, cols]) => {
                  const why = ((g.partial.pipeline_reasons || {}).by_molecule || {})[lg] || [];
                  return `${(g.absent.names || {})[lg] || lg}\n  blank: ${cols.slice(0, 8).join(", ")}`
                    + (cols.length > 8 ? `, and ${cols.length - 8} more` : "")
                    + (why.length ? `\n  pipeline: ${why.slice(0, 3).join("; ")}` : "");
                }).join("\n")}</pre>
            </details>
          </>}

          <h3 style={{ marginTop: 18 }}>Sync and re-extract</h3>
          {g.pipeline && g.pipeline.root
            ? <>
                <p className="muted">Copy the latest geometries from the cluster, run the
                  extraction again and reconnect - after new molecules have finished,
                  or after the spec gained descriptors.</p>
                {!resync && <button className="primary" onClick={() => setResync(true)}>
                  Sync and re-extract</button>}
                {resync && <ClusterSync setError={setError} onDone={onRefreshed}
                  preset={{ repo: rem.repo || g.pipeline.root,
                            spec: rem.spec || "", config: rem.config || "",
                            host: rem.host || "", library_dir: rem.library_dir || "",
                            python: rem.python || "", key: rem.key || setKey,
                            jobs: rem.jobs || 4 }} />}
              </>
            : <p className="muted">This database was not connected from a descriptor
                pipeline, so the app does not know how to re-extract it. Connect it with
                <i> Get a library from the cluster</i> or <i>Connect a descriptor
                pipeline</i>, or send the list above to whoever computes it.</p>}
        </>}
      </div>
    </div>
  );
}

function ConnectPipeline({ onDone, setError, startOpen = false }) {
  const [open, setOpen] = useState(startOpen);
  const [path, setPath] = useState("");
  const [roots, setRoots] = useState([]);
  const [found, setFound] = useState(null);
  const [busy, setBusy] = useState(false);
  const [names, setNames] = useState({});
  // What each Connect click produced. Without it a successful connect changed
  // nothing on screen - the panel stays open on the same row, and reconnecting
  // an existing name leaves the database list looking identical - so it read
  // as a button that did nothing.
  const [connecting, setConnecting] = useState(null);
  const [connected, setConnected] = useState({});

  useEffect(() => { let dead = false;
    api("/api/features/pipelines")
      .then(r => { if (!dead) { setRoots(r.roots || []);
                                if (!path && (r.roots || []).length) setPath(r.roots[0]); } })
      .catch(() => {});
    return () => { dead = true; }; }, []);

  const look = async (p) => {
    setBusy(true); setError(null); setFound(null);
    try {
      const r = await post("/api/features/pipelines/scan", { path: p || path });
      setFound(r);
      setRoots(await api("/api/features/pipelines").then(x => x.roots || []));
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  };

  const add = async (lib) => {
    setBusy(true); setError(null); setConnecting(lib.name);
    try {
      const r = await post("/api/features/pipelines/install",
                           { path: found.root, name: lib.name,
                             key: names[lib.name] || lib.name });
      setConnected({ ...connected, [lib.name]: r });
      onDone();
    } catch (e) { setError(e.message); }
    finally { setBusy(false); setConnecting(null); }
  };

  if (!open) return (
    <button className="ghost" onClick={() => setOpen(true)}>
      Connect a descriptor pipeline</button>
  );

  return (
    <div className="card" style={{ background: "#fbfcfe", width: "100%" }}>
      <Info title="Connect a descriptor pipeline"><p className="hint">Point at an <code>orca_descriptors</code> repository — the folder holding <code>specs/</code>, <code>desc_utils/</code> and <code>DATA/</code>. Each spec in it describes one library: where its table is, how its conformers were condensed, which atoms are labelled and where the geometries sit. Connecting one brings all of that in, so you do not fill in a metadata block by hand. Nothing is copied and nothing is written into the repository; the table is read where it is, and the metadata generated from the spec is kept in this project. The level of theory is <b>left blank</b> — the spec does not record it, and a guessed provenance is worse than an empty field.</p></Info>
      <label className="field">Repository folder</label>
      <input type="text" value={path} style={{ width: "100%" }}
             placeholder="/Users/you/Desktop/orca_descriptors_prod"
             onChange={e => setPath(e.target.value)} />
      {roots.length > 0 && <p className="muted" style={{ marginTop: 6 }}>
        {roots.map(r => <button key={r} type="button" className="link"
                                style={{ marginRight: 10 }}
                                onClick={() => { setPath(r); look(r); }}>{r}</button>)}
      </p>}
      <div className="row" style={{ marginTop: 10 }}>
        <button className="primary" onClick={() => look()} disabled={busy || !path}>
          {busy ? "Reading…" : "List its libraries"}</button>
        <button className="ghost" onClick={() => { setOpen(false); setFound(null); }}>
          Cancel</button>
      </div>

      {found && !found.ok && <p className="muted" style={{ marginTop: 10 }}>
        {found.reason}</p>}
      {found && found.ok && <table className="grid" style={{ marginTop: 10 }}>
        <thead><tr>
          <th>library</th><th>descriptors</th><th>geometries</th>
          <th>structures match</th><th>molecules</th><th>name it</th><th></th>
        </tr></thead>
        <tbody>
          {found.libraries.map((lib, i) => <tr key={lib.spec + i}>
            <td className="wrap">{lib.name}
              <div className="muted" style={{ fontSize: 11 }}>{lib.spec}
                {lib.date ? ` - ${lib.date}` : ""}</div>
              {lib.note && <div className="muted" style={{ fontSize: 11 }}>{lib.note}</div>}
            </td>
            <td>{lib.has_descriptors
              ? <span className="tag pass">yes</span>
              : <span className="tag untested">not yet</span>}</td>
            <td>{lib.has_geometries
              ? <span className="tag pass">yes</span>
              : <span className="tag untested">no 3D</span>}</td>
            <td>{!lib.structures || lib.structures.ok === null
              ? <span className="tag untested">not checked</span>
              : lib.structures.ok
                ? <span className="tag pass">yes</span>
                : <span className="tag fail">no</span>}
              {lib.structures && lib.structures.ok === false &&
                <div className="muted" style={{ fontSize: 11 }}>
                  {lib.structures.note}</div>}</td>
            <td>{lib.n_molecules_on_disk === null ? "-" : lib.n_molecules_on_disk}</td>
            <td><input type="text" style={{ width: 160 }}
                       value={names[lib.name] !== undefined ? names[lib.name] : lib.name}
                       onChange={e => setNames({ ...names, [lib.name]: e.target.value })} />
            </td>
            <td>{lib.has_descriptors &&
              <button className="ghost" disabled={busy}
                      onClick={() => add(lib)}>
                {connecting === lib.name ? "Connecting…"
                  : connected[lib.name] ? "Reconnect" : "Connect"}</button>}
              {connected[lib.name] && <div style={{ fontSize: 11, marginTop: 4 }}>
                <span className="tag pass">connected</span> as{" "}
                <b>{connected[lib.name].key}</b>: {connected[lib.name].n_ligands}{" "}
                molecules, {connected[lib.name].n_descriptors} descriptors,{" "}
                {connected[lib.name].geometries_connected
                  ? "3D structures linked" : "no 3D structures"}.</div>}</td>
          </tr>)}
        </tbody>
      </table>}
    </div>
  );
}

/* Take a descriptor database off the list. Connected ones lose only their
   pointer; local ones are moved to data/features/_removed/, not deleted. */
function RemoveSet({ fs, onDone, setError }) {
  const [busy, setBusy] = useState(false);
  const go = async (e) => {
    e.stopPropagation();
    const what = fs.external
      ? `Remove "${fs.label}" from the list? The files at ${fs.location} are not touched.`
      : `Remove "${fs.label}" from the list? Its folder is moved to data/features/_removed/, not deleted.`;
    if (!window.confirm(what)) return;
    setBusy(true); setError(null);
    try { await post(`/api/features/${fs.key}/remove`, {}); onDone(); }
    catch (err) { setError(err.message); } finally { setBusy(false); }
  };
  return <button className="ghost" style={{ marginTop: 10 }} onClick={go} disabled={busy}>
    {busy ? "Removing..." : "Remove"}</button>;
}

/* Appending new descriptor rows to an append-only database. */
function AddBatch({ fs, onDone, setError }) {
  const [open, setOpen] = useState(false);
  const [note, setNote] = useState("");
  const [who, setWho] = useState("");
  const [busy, setBusy] = useState(false);
  const fileRef = useRef();

  const upload = async (file) => {
    setBusy(true); setError(null);
    try {
      const fd = new FormData(); fd.append("file", file);
      const q = new URLSearchParams({ note: note || file.name, added_by: who });
      onDone(await api(`/api/features/${fs.key}/add-batch?${q.toString()}`,
        { method: "POST", body: fd }));
      setOpen(false); setNote("");
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  };

  if (fs.layout !== "append-only-batches") return null;
  if (!open) return (
    <button className="ghost" onClick={e => { e.stopPropagation(); setOpen(true); }}>
      Add new descriptors</button>
  );

  return (
    <div onClick={e => e.stopPropagation()} style={{ marginTop: 10 }}>
      <div className="row">
        <div style={{ flex: 1, minWidth: 300 }}>
          <label className="field">What is in this batch?</label>
          <input type="text" value={note} style={{ width: "100%" }}
            placeholder="e.g. phosphites from the September run"
            onChange={e => setNote(e.target.value)} />
        </div>
        <div>
          <label className="field">Who computed it</label>
          <input type="text" value={who} placeholder="your name"
            onChange={e => setWho(e.target.value)} />
        </div>
      </div>
      <p className="muted" style={{ marginTop: 6 }}>
        A CSV or Excel file with a SMILES column and the descriptor columns.
        It is stored as a new batch — nothing already in the database is rewritten.
        Where this batch gives a value for a molecule already present, that value
        wins; descriptors it does not mention keep what they had.
      </p>
      <div className="row" style={{ marginTop: 8 }}>
        <button className="primary" disabled={busy}
          onClick={() => fileRef.current.click()}>
          {busy ? "Adding…" : "Choose the file"}</button>
        <button className="ghost" onClick={() => setOpen(false)}>Cancel</button>
      </div>
      <input ref={fileRef} type="file" hidden accept=".csv,.tsv,.xlsx,.xls"
        onChange={e => e.target.files[0] && upload(e.target.files[0])} />
    </div>
  );
}

function BatchReport({ r }) {
  if (!r) return null;
  const warn = (r.columns_new_to_the_store || []).length
    || (r.columns_missing_from_this_batch || []).length
    || r.n_unreadable_structures || r.n_duplicate_rows_in_input;
  return (
    <div className={`issue ${warn ? "warning" : "info"}`}>
      <b>Batch {r.batch.n} added to {r.feature_set}: {r.n_rows_written} rows
        ({r.n_new_ligands} new molecules, {r.n_superseded_ligands} replaced).
        Store is now at version {r.version}.</b>
      <div className="fix">
        {r.n_unreadable_structures > 0 && <div>
          {r.n_unreadable_structures} row(s) had an unreadable structure and were
          skipped: {(r.unreadable_structures || []).join(", ")}</div>}
        {r.n_duplicate_rows_in_input > 0 && <div>
          {r.n_duplicate_rows_in_input} row(s) named the same molecule twice; the
          last one was kept.</div>}
        {(r.columns_new_to_the_store || []).length > 0 && <div>
          New descriptor columns: {r.columns_new_to_the_store.join(", ")}. Every
          molecule already in the database is blank for these, so they count as
          incomplete for this descriptor until you add a batch that fills it in.</div>}
        {(r.columns_missing_from_this_batch || []).length > 0 && <div>
          This batch says nothing about {r.columns_missing_from_this_batch.join(", ")}.
          Molecules it introduces are incomplete for those descriptors; molecules it
          corrects keep the values they already had.</div>}
        {!warn && <div>No column or structure problems.</div>}
      </div>
    </div>
  );
}

/* The first pass over the descriptor table, with the curve that makes the
   correlation threshold a decision rather than a convention. On BUNNY the count
   falls 512 -> 125 -> 38 across 0.2 of threshold, so picking 0.95 "because that
   is what people use" is picking a descriptor count blind. */
function PrefilterPanel({ session, featureSets, drop, dropCols, spec, setSpec,
                         setError }) {
  const [data, setData] = useState(null);
  const [busy, setBusy] = useState(false);
  const [typed, setTyped] = useState(null);   // what is in the box mid-edit
  const pf = spec.prefilter || null;
  const on = !!pf;
  const corr = pf ? pf.max_correlation : 0.95;
  const minVar = pf ? pf.min_variance : 1e-4;

  const load = async (over) => {
    setBusy(true); setError(null);
    try {
      setData(await post(`/api/sessions/${session.session_id}/prefilter`, {
        feature_sets: featureSets, drop_incomplete: drop,
      drop_incomplete_columns: !!dropCols,
        drop_incomplete_columns: !!dropCols,
        min_variance: (over && over.min_variance) ?? minVar,
        max_correlation: (over && over.max_correlation) ?? corr,
      }));
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  };

  const setPf = (patch) => setSpec({ ...spec,
    prefilter: { min_variance: minVar, max_correlation: corr, ...patch } });

  /* One threshold, three controls: the slider, the box and the plot. Whichever
     is used, the same function runs, so they cannot drift apart - which is how
     the plot came to be showing a different number from the control beside it. */
  const choose = (value, recount) => {
    const v = Math.min(1, Math.max(0.5, Math.round(value * 1000) / 1000));
    setTyped(null);
    setPf({ max_correlation: v });
    if (recount) load({ max_correlation: v });
    return v;
  };

  /* The embedded Bokeh script dispatches this on a tap; there is no Python
     callback to hook, because the figure is served as a script fragment. */
  useEffect(() => {
    if (!on) return;
    const onTap = (e) => choose(e.detail, true);
    window.addEventListener("prefilter-threshold", onTap);
    return () => window.removeEventListener("prefilter-threshold", onTap);
  }, [on, corr, minVar, featureSets.join("|"), drop, dropCols]);

  if (!featureSets.length) return null;
  const shownCorr = data && data.chosen !== null && data.chosen !== undefined
    ? data.chosen : null;
  const stale = shownCorr !== null && Math.abs(shownCorr - corr) > 1e-9;

  return (
    <div className="card">
      <div className="spread">
        <h2>First pass over the descriptor table</h2>
        <button className="ghost" onClick={() => load()} disabled={busy}>
          {busy ? "Counting..." : data ? "Recount" : "Show me the curve"}</button>
      </div>
      <Info><p className="hint">Optional, and it runs once over the whole table before any
        split. Both filters are unsupervised - neither looks at your ee or yield - so
        neither can invent a correlation. They do see the descriptor values of the
        molecules you will later hold out, which is the trade you are making here.
        The per-fold preprocessing afterwards is unchanged: still fitted on each
        fold&rsquo;s training rows only.</p></Info>

      <Pick on={on} label="Run the first pass"
        desc="Drop near-constant descriptors, then drop near-duplicates, before the
              modelling preprocessing sees the table."
        onClick={() => setSpec({ ...spec,
          prefilter: on ? null : { min_variance: 1e-4, max_correlation: 0.95 } })} />

      {on && <>
        <div className="row" style={{ marginTop: 12, alignItems: "flex-end" }}>
          <div style={{ flex: 1, minWidth: 260 }}>
            <label className="field">Drop descriptors correlated above |r|</label>
            {/* step 0.001, so the slider can show exactly what the box holds and
                what a click on the plot returned. At 0.005 a click at 0.631 left
                the slider reading 0.63 beside a box reading 0.631 - the same
                class of disagreement this panel exists to have fixed. */}
            <input type="range" min="0.50" max="1.00" step="0.001" value={corr}
              style={{ width: "100%" }}
              onChange={e => choose(+e.target.value, false)}
              onMouseUp={e => choose(+e.target.value, true)}
              onKeyUp={e => choose(+e.target.value, true)}
              onTouchEnd={e => choose(+e.target.value, true)} />
            <div className="muted">Independence required: {(1 - corr).toFixed(3)}.
              Click a point on the curve to set this, or type it.</div>
          </div>
          <div>
            <label className="field">|r| threshold</label>
            <input type="number" min="0.5" max="1" step="0.001"
              style={{ width: 100 }}
              value={typed ?? Number(corr).toFixed(3)}
              onChange={e => setTyped(e.target.value)}
              onBlur={e => { const v = parseFloat(e.target.value);
                             if (Number.isFinite(v)) choose(v, true);
                             else setTyped(null); }}
              onKeyDown={e => { if (e.key === "Enter") e.target.blur(); }} />
            <div className="muted">Between 0.5 and 1.</div>
          </div>
          <div>
            <label className="field">Near-zero variance below</label>
            <select value={String(minVar)}
                    onChange={e => { setPf({ min_variance: +e.target.value });
                                     load({ min_variance: +e.target.value }); }}>
              {[0, 1e-6, 1e-5, 1e-4, 1e-3, 0.01, 0.05].map(v =>
                <option key={v} value={v}>{v === 0 ? "keep everything" : v}</option>)}
            </select>
            <div className="muted">Variance after min-max scaling, so one number
              fits every unit. Output stays unscaled.</div>
          </div>
        </div>

        {/* A count from one threshold shown under a control set to another is the
            failure this whole panel had; say so rather than showing both. */}
        {stale && <div className="issue warning" style={{ marginTop: 10 }}>
          <b>The counts below are for |r| = {shownCorr.toFixed(3)}, not
            {" "}{Number(corr).toFixed(3)}.</b> Recount to bring them into line.
        </div>}

        {data && data.at_setting && <div className="metrics" style={{ marginTop: 12 }}>
          <div className="metric"><b>{data.at_setting.n_out}</b>
            <span>descriptors kept of {data.at_setting.n_in}</span></div>
          <div className="metric"><b>{data.at_setting.n_dropped_near_zero_variance}</b>
            <span>near-constant</span></div>
          <div className="metric"><b>{data.at_setting.n_dropped_correlated}</b>
            <span>near-duplicates</span></div>
          <div className="metric"><b>{data.at_setting.n_rows_used}</b>
            <span title={"One row per molecule. Both filters are estimates over "
              + "rows, and a molecule's replicate rows carry identical "
              + "descriptors - so keeping them would reweight every variance and "
              + "every correlation toward whichever molecules happened to be "
              + "repeated, without adding any information about the descriptors."
              + (data.n_rows > data.n_molecules
                 ? ` Your table has ${data.n_rows} rows for these `
                   + `${data.n_molecules} molecules.` : "")}>
              molecules it was computed on</span></div>
        </div>}

        {data && <BokehBox payload={data} />}
        {data && <p className="muted">The dashed line and the open circle are your
          current threshold, and the circle sits on the curve, so the count in it
          is the count in the boxes above. Click anywhere on the plot to move it.
          Descriptors dropped here are not lost to the run: descriptor swapping
          puts a discarded near-duplicate back if it fits better, which is exactly
          what it is for.</p>}
      </>}
    </div>
  );
}

/* Descriptor libraries that can be downloaded rather than found on disk.

   Shown as a list with a one-line description and a link to the publisher's own
   page, because that page is the better account of how the numbers were made.
   An entry that cannot be downloaded is listed WITH the reason rather than
   omitted - a chemist looking for anilines or Auto-QChem should learn what
   happened to it, not conclude the app never heard of it. */
function RemoteLibraries({ setError, onInstalled, startOpen = false }) {
  const [open, setOpen] = useState(startOpen);
  const [cat, setCat] = useState(null);
  const [busy, setBusy] = useState(null);
  const [done, setDone] = useState(null);
  const [prog, setProg] = useState(null);

  useEffect(() => {
    if (!open || cat) return;
    api("/api/features/remote").then(setCat).catch(e => setError(e.message));
  }, [open, cat]);

  /* Started, then polled. `acids` is 113 MB and a 113 MB xlsx also takes
     openpyxl a while, so the request returns at once and the progress comes
     from the status endpoint. */
  const install = async (lib) => {
    setBusy(lib.key); setError(null); setDone(null); setProg(null);
    try {
      await post(`/api/features/remote/${lib.key}/install`, {});
      for (;;) {
        await new Promise(r => setTimeout(r, 1200));
        const st = await api(`/api/features/remote/${lib.key}/install`);
        setProg(st);
        if (st.status === "done") {
          setDone(st.result);
          setCat(await api("/api/features/remote"));
          onInstalled && onInstalled();
          break;
        }
        if (st.status === "failed") { setError(st.error); break; }
      }
    } catch (e) { setError(e.message); } finally { setBusy(null); setProg(null); }
  };

  if (!open) return (
    <div className="row" style={{ marginTop: 10 }}>
      <button className="ghost" type="button" onClick={() => setOpen(true)}>
        Download a published library
      </button>
      <span className="muted">17 public libraries - phosphines, amines, aryl
        bromides, carboxylic acids and more</span>
    </div>
  );

  return (
    <div className="card" style={{ marginTop: 10 }}>
      <Info title="Published descriptor libraries you can download"><p className="hint">
        From the <a href="https://descriptor-libraries.molssi.org/"
                    target="_blank" rel="noreferrer">MolSSI Descriptor Libraries
        project</a>. Installing one fetches the publisher's own spreadsheet into
        this app and records the URL and its sha256 as the version &mdash; there
        is no version number to pin, so an edited file has to read as a different
        database. Open a library's page for the authors' account of how its
        numbers were produced.
      </p></Info>
      {cat && cat.libraries.some(l => l.available && l.identity_kind === "name") &&
        <div className="issue info">
          <b>Three of these carry no structure column.</b>
          <div className="fix">
            The BUNNY libraries ship a name column and no SMILES, so they are
            matched on the identifier as exact text and these are unavailable for
            them:{" "}
            {(cat.identity_cost || []).map(u =>
              u.capability.replace(/_/g, " ")).join(", ")}. The other thirteen do
            ship structures and keep all of it &mdash; the <i>key</i> column below
            says which.
          </div>
        </div>}
      {prog && prog.status === "running" && <div className="issue info">
        <b>{prog.message}</b>
        {prog.bytes_total ? <div className="fix">
          {(100 * prog.bytes_done / prog.bytes_total).toFixed(0)}% of
          {" "}{(prog.bytes_total / 1e6).toFixed(0)} MB
        </div> : null}
      </div>}
      {done && <div className="issue info">
        <b>Installed {done.key}</b>
        <div className="fix">
          {done.n_ligands} molecules, {done.n_descriptors} descriptors,
          {" "}{(done.bytes / 1e6).toFixed(1)} MB, sha256 {done.sha256_16},
          {" "}keyed on <code>{done.ligand_column}</code> ({done.identity_kind}).
          {(done.workbook || {}).descriptor_sheet &&
            (done.workbook.sheets || []).length > 1 &&
            <> Values from the <code>{done.workbook.descriptor_sheet}</code> sheet
              of {done.workbook.sheets.length};{" "}
              {(done.workbook.sheets_ignored || []).length} other sheet(s) left
              out (PCA and per-conformer blocks are derived from these values or
              are one row per conformer).</>}
          {(done.workbook || {}).identity_upgraded &&
            <> {done.workbook.identity_upgraded}</>}
          {done.metadata_problems && done.metadata_problems.length > 0 &&
            <> Metadata gaps: {done.metadata_problems.join(", ")}.</>}
          {" "}Tick it in the list above to use it.
        </div>
      </div>}
      {!cat ? <p className="muted">Loading the catalogue...</p> :
        <div className="scroll" style={{ maxHeight: 420 }}>
          <table className="grid">
            <thead><tr>
              <th>library</th><th>what it covers</th>
              <th>molecules</th>
              <th title="What the file holds. The publisher's page sometimes
states a different number - kraken's says 576 where its spreadsheet has 195 -
so this is the count an install actually delivers.">descriptors</th>
              <th title="The column molecules are matched on. A SMILES key keeps
enantiomer folding, the scaffold split and the structure drawings; a name key
does not.">key</th>
              <th>size</th><th></th>
            </tr></thead>
            <tbody>
              {cat.libraries.map(lib => (
                <tr key={lib.key}>
                  <td><a href={lib.page_url} target="_blank" rel="noreferrer">
                    {lib.label}</a></td>
                  <td className="muted">{lib.description}
                    {!lib.available && <div className="muted"
                      style={{ fontStyle: "italic", whiteSpace: "normal",
                               maxWidth: 380 }}>{lib.why_not}</div>}</td>
                  <td>{lib.n_molecules ? lib.n_molecules.toLocaleString() : "-"}</td>
                  <td title={lib.n_descriptors && lib.in_file_descriptors &&
                             lib.n_descriptors !== lib.in_file_descriptors
                    ? `the library page says ${lib.n_descriptors}` : ""}>
                    {lib.in_file_descriptors || lib.n_descriptors || "-"}
                    {lib.n_descriptors && lib.in_file_descriptors &&
                      lib.n_descriptors !== lib.in_file_descriptors &&
                      <span className="muted"> *</span>}</td>
                  <td className="muted">{lib.available
                    ? (lib.identity_kind === "smiles"
                        ? lib.ligand_column
                        : <span title="matched as exact text">{lib.ligand_column}</span>)
                    : "-"}</td>
                  <td>{lib.megabytes ? `${lib.megabytes} MB` : "-"}</td>
                  <td>
                    {lib.installed_as
                      ? <span className="tag" title={`version ${
                          (lib.installed || {}).version || ""}`}>
                          installed as {lib.installed_as}</span>
                      : !lib.available
                        ? <span className="muted">not downloadable</span>
                        : <button className="ghost" type="button"
                                  disabled={!!busy}
                                  onClick={() => install(lib)}>
                            {busy === lib.key ? "Downloading..." : "Install"}
                          </button>}
                  </td>
                </tr>))}
            </tbody>
          </table>
        </div>}
      <div className="row" style={{ marginTop: 10 }}>
        <button className="ghost" type="button" onClick={() => setOpen(false)}>
          Close
        </button>
      </div>
    </div>
  );
}

/* The fragment every molecule of a database shares, drawn beside it, so a
   chemist can see at a glance what kind of molecule the database is about. */
function LibraryCore({ fsKey }) {
  const [d, setD] = useState(null);
  useEffect(() => { let dead = false; setD(null);
    api(`/api/features/${fsKey}/core`)
      .then(r => { if (!dead) setD(r); })
      .catch(() => { if (!dead) setD({ svg: null, note: "Could not be drawn." }); });
    return () => { dead = true; }; }, [fsKey]);
  if (!d) return <div className="lib-core muted">drawing...</div>;
  if (!d.svg) return <div className="lib-core muted">
    {d.note || "No fragment is shared by every molecule."}</div>;
  return (
    <div className="lib-core">
      <div dangerouslySetInnerHTML={{ __html: d.svg }} />
      <div className="caption">Shared by all {d.n_molecules} molecules
        {Object.entries(d.variable || {}).map(([k, els]) =>
          <span key={k}> &middot; {k} = {els.join(" or ")}</span>)}
        {d.note && <div className="muted">{d.note}</div>}</div>
    </div>
  );
}

/* Everything about one database that is not needed to pick it: what it is, how
   it was computed, what its provenance is missing, how its descriptors vary
   across conformers. Shown behind the database's "i". */
function LibraryAbout({ fs, sessionId, setError, expert }) {
  return (
    <div onClick={e => e.stopPropagation()}>
      {fs.description && <p style={{ margin: "0 0 6px" }}>{fs.description}</p>}
      {!fs.metadata_ok && <p style={{ margin: "0 0 6px" }}>
        <b>Provenance incomplete:</b> {(fs.metadata_problems || []).join("; ")}.
        Models built on it are not fully reproducible until these are filled in.</p>}
      {/* Not a warning: a missing group map changes no number, only which
          swap sources are available. It used to be reported in the line
          above, which said every database the app generates was not
          reproducible. */}
      {(fs.capability_notes || []).length > 0 && <p style={{ margin: "0 0 6px" }}>
        <b>Not declared:</b> {fs.capability_notes.join("; ")}.</p>}
      <b>How these numbers were computed</b>
      <dl className="kv" style={{ marginTop: 6 }}>
        {Object.entries(fs.computation || {}).map(([k, v]) =>
          <React.Fragment key={k}><dt>{k}</dt><dd>{String(v)}</dd></React.Fragment>)}
        {Object.entries(fs.provenance || {}).map(([k, v]) =>
          <React.Fragment key={"p" + k}><dt>{k}</dt><dd>{String(v)}</dd></React.Fragment>)}
        {fs.citation && <><dt>citation</dt><dd>{fs.citation}</dd></>}
        {fs.external && <><dt>read from</dt><dd>{fs.location}</dd></>}
        <dt>groups</dt><dd>{Object.keys(fs.groups || {}).length}</dd>
        <dt>layout</dt><dd>{fs.layout}</dd>
      </dl>
      {fs.store && <dl className="kv" style={{ marginTop: 8 }}>
        <dt>version</dt><dd>{fs.store.version} ({fs.store.version_hash})</dd>
        {(fs.store.batches || []).slice(-6).reverse().map(b =>
          <React.Fragment key={b.n}>
            <dt>batch {b.n}</dt>
            <dd>{b.n_rows} rows, {(b.added_utc || "").slice(0, 10)}
              {b.note ? ` - ${b.note}` : ""}</dd>
          </React.Fragment>)}
      </dl>}
      {expert && <DescriptorSpreadStore fs={fs} sessionId={sessionId}
                                        setError={setError} />}
    </div>
  );
}

/* Where descriptors come from. One tab is open at a time: the four ways in
   used to be stacked down the page under the database list, which put the
   coverage check and its choices at the bottom of a long scroll. */
const DESCRIPTOR_SOURCES = [
  ["available", "Use available databases"],
  ["local", "Connect a local descriptor set"],
  ["cluster", "Connect a descriptor set from the cluster"],
  ["download", "Download a published library"],
];

function StepFeatures({ session, chosen, setChosen, setError, goNext,
                        spec, setSpec }) {
  const [sets, setSets] = useState([]);
  const [cov, setCov] = useState(null);
  // Descriptors the chemist chose from their own file on the Data step. Read
  // from the SESSION's confirmed mapping, not from local state, so it is the
  // list the run will actually use.
  const inFile = ((session && session.mapping) || {}).descriptor_columns || [];
  // One exclusive choice, not two booleans: "ligands" drops the ligands with a
  // gap, "columns" drops the descriptors with a gap and keeps the ligands,
  // "keep" keeps both and median-fills. Two booleans would allow a state whose
  // meaning nobody can state.
  const [gaps, setGaps] = useState("ligands");
  const drop = gaps === "ligands";
  const dropCols = gaps === "columns";
  const [vspace, setVspace] = useState(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState(null);
  const [batch, setBatch] = useState(null);
  const [gapsFor, setGapsFor] = useState(null);   // the library the gaps window is open on
  const expert = useUiMode() === "expert";
  const [source, setSource] = useState("available");

  const loadSets = useCallback(() => {
    api("/api/features").then(d => setSets(d.feature_sets))
      .catch(e => setError(e.message));
  }, []);
  useEffect(() => { loadSets(); }, []);

  // Molecules, not rows: the gate exists because you cannot model on too few
  // distinct structures, and eight rows of four molecules is four molecules.
  const keptMolecules = !cov ? 0
    : gaps === "ligands" ? cov.n_molecules_if_dropping_ligands
    : gaps === "columns" ? cov.n_molecules_if_dropping_columns
    : cov.n_molecules;
  const keptRows = !cov ? 0
    : gaps === "ligands" ? cov.n_ligands_if_dropping_ligands
    : gaps === "columns" ? cov.n_ligands_if_dropping_columns
    : cov.n_ligands;

  const toggle = (k) => { setCov(null);
    setChosen(chosen.includes(k) ? chosen.filter(x => x !== k) : [...chosen, k]); };

  const check = async () => {
    setBusy(true); setError(null);
    try {
      setCov(await post(`/api/sessions/${session.session_id}/coverage`,
        { feature_sets: chosen }));
      setVspace(await post("/api/features/virtual-space",
        { feature_sets: chosen, session_id: session.session_id }));
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  };

  /* Default mode checks coverage by itself whenever the ticked set changes, and
     takes the gap policy the backend chose (`workflows.choose_gap_policy`):
     whichever of "drop the molecules" and "drop the descriptors" keeps more
     molecules. Debounced, so ticking three databases is one request. */
  useEffect(() => {
    if (expert || !chosen.length) return;
    const t = setTimeout(() => { check(); }, 350);
    return () => clearTimeout(t);
  }, [chosen.join("|"), expert]);
  useEffect(() => {
    if (!expert && cov && cov.default_gap_policy) setGaps(cov.default_gap_policy.gaps);
  }, [cov, expert]);

  const requestCalc = async (setKey, ligands) => {
    setBusy(true);
    try {
      const r = await post("/api/features/request-calculation", {
        feature_set: setKey, ligands, session_id: session.session_id,
        note: "Requested from the interface because descriptors were missing.",
      });
      setMessage(`A job specification for ${r.n_ligands} molecules was written to ` +
        `${r.path}. It restates the exact protocol recorded in that database's ` +
        `metadata, so new numbers stay comparable with the existing rows.`);
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  };

  return (
    <>
      <div className="card">
        <Info title="Descriptor sets"><p className="hint">Each database holds
          computed descriptors and its own record of how they were produced. Tick
          one or several - their descriptors are used side by side.</p></Info>
        <div className="source-tabs" role="tablist">
          {DESCRIPTOR_SOURCES.map(([k, label]) =>
            <button type="button" key={k} role="tab" aria-selected={source === k}
                    className={source === k ? "on" : ""}
                    onClick={() => setSource(k)}>
              {label}{k === "available" && sets.length ? ` (${sets.length})` : ""}
            </button>)}
        </div>
        <div className="row" style={{ marginTop: 12 }}>
          {expert
            ? <button className="primary" onClick={check} disabled={!chosen.length || busy}>
                {busy ? "Checking..." : "Check my molecules against these"}
              </button>
            : <span className="muted">{busy ? "Checking your molecules..."
                : chosen.length ? "" : "Tick a database - your molecules are checked against it straight away."}</span>}
          <span className="muted">{chosen.length
            ? `Ticked: ${chosen.map(k => (sets.find(x => x.key === k) || {}).label || k).join(", ")}`
            : "Nothing ticked yet."}</span>
          {/* Beside the check, not at the bottom of the page: the coverage
              choices it acts on appear directly below this row. */}
          {cov && <span className="row" style={{ marginLeft: "auto", gap: 8 }}>
            {keptMolecules < 10 && <span className="issue warning">
              you lazy you have less than 10 datapoints!</span>}
            <button type="button" className="primary"
                    onClick={() => goNext(drop, dropCols)}
                    disabled={keptMolecules < 1}>
              Continue with {keptMolecules} molecule{keptMolecules === 1 ? "" : "s"}
              {keptRows > keptMolecules ? ` (${keptRows} rows)` : ""}
            </button>
          </span>}
        </div>
        {/* This whole step is optional when the descriptors are columns of the
            uploaded file. Without saying so, a chemist who ticked their own
            columns on the Data step is stuck here being asked to pick a
            database they do not need. */}
        {inFile.length > 0 &&
          <div className="issue info" style={{ marginTop: 12 }}>
            <b>You do not need a database for this run.</b>
            <div className="fix">
              You chose {inFile.length} descriptor column
              {inFile.length === 1 ? "" : "s"} from your own file on the Data
              step ({inFile.slice(0, 6).join(", ")}
              {inFile.length > 6 ? ", ..." : ""}), and the two sources are
              mutually exclusive &mdash; a library column is looked up by molecule
              identity while a file column is read off the row, so one matrix
              holding both would mix two provenance chains. Skip straight to
              Workflows, or clear your columns on the Data step to use a database
              instead.
              <div className="row" style={{ marginTop: 8 }}>
                {/* `() =>`, not a bare `onClick={goNext}`: goNext takes
                    (drop, dropCols), so passing it directly hands it the click
                    event as `drop`. That React event then went into state and
                    into the run body, where JSON.stringify hit its circular
                    `window` reference and blanked the whole page. */}
                <button className="primary" type="button"
                        onClick={() => goNext(drop, dropCols)}>
                  Continue with my own {inFile.length} descriptor
                  {inFile.length === 1 ? "" : "s"}
                </button>
              </div>
            </div>
          </div>}
      </div>

      {cov && <div className="card">
        <h2>Coverage{cov.on_row_key === false && <span className="muted"
          style={{ fontSize: 13, fontWeight: 400 }}> &mdash; of the <code>{cov.column}</code> column</span>}</h2>
        <p className="hint">{cov.n_complete_molecules} of {cov.n_molecules}
          {" "}molecule{cov.n_molecules === 1 ? "" : "s"} have every descriptor in
          every set you chose
          {cov.rows_exceed_molecules
            ? ` (${cov.n_complete} of ${cov.n_rows} rows - replicates are kept, so
                a molecule counts once here and its rows count once each below)`
            : ""}.
          {" "}{cov.total_descriptors} descriptors available in total.
          {cov.n_cells_missing > 0 && <> Overall <b>{cov.pct_cells_missing}%</b> of
            the {cov.n_cells.toLocaleString()} descriptor values are missing
            &mdash; {cov.n_cells_missing_absent_ligands.toLocaleString()} because a
            molecule is not in the database at all, and
            {" "}{cov.n_cells_missing_partial_ligands.toLocaleString()} because a
            descriptor is blank for a molecule that is. Those two need different
            remedies.</>}</p>
        {Object.entries(cov.per_set).map(([k, v]) => (
          <div key={k} style={{ marginBottom: 12 }}>
            <div className="spread">
              <div><b>{v.label}</b> <span className="tag">{v.n_covered} usable</span>
                {v.n_absent > 0 &&
                  <span className="tag fail">{v.n_absent} not in the database</span>}
                {v.n_partial > 0 &&
                  <span className="tag borderline">{v.n_partial} missing some descriptors</span>}
              </div>
              {v.n_missing > 0 && <div className="row">
                {expert && <button className="primary"
                  onClick={() => setGapsFor(k)}>Fill the gaps</button>}
                <button className="ghost"
                  onClick={() => requestCalc(k, v.missing_ligands)}>
                  Request these calculations</button></div>}
            </div>
            {v.n_partial > 0 && <div className="issue warning" style={{ marginTop: 6 }}>
              <b>{v.n_blank_columns} descriptor(s) are blank for some of these
                molecules</b>
              {/* Unbounded, this was one comma-joined string; with 48 handed
                  columns it was already unreadable. */}
              <div className="fix">Worst:{" "}
                {Object.entries(v.blank_columns || {}).slice(0, 6).map(([c, n]) =>
                  `${c} (${n} molecules)`).join(", ")}
                {v.n_blank_columns > 6
                  ? `, and ${v.n_blank_columns - 6} more - see below.`
                  : "."}
                {" "}Only those columns need computing &mdash; the rest of each
                molecule is already done, which is why dropping the columns is
                usually a better trade than dropping the molecules.</div>
            </div>}
            {v.n_missing > 0 && <details>
              <summary>Which molecules are affected</summary>
              <pre className="eq">
                {(v.absent_ligands || []).length > 0
                  ? "NOT IN THE DATABASE AT ALL\n" + v.absent_ligands.join("\n") + "\n\n"
                  : ""}
                {Object.keys(v.partial_ligands || {}).length > 0
                  ? "MISSING ONLY SOME DESCRIPTORS\n" +
                    Object.entries(v.partial_ligands)
                      .map(([lg, cols]) => `${lg}\n    needs: ${cols.join(", ")}`)
                      .join("\n")
                  : ""}
              </pre>
            </details>}
          </div>
        ))}
        {cov.n_incomplete > 0 && !expert && cov.default_gap_policy &&
          <div className="issue info">
            <b>{gaps === "columns"
              ? `The ${cov.n_incomplete_columns} descriptors with a gap are left out`
              : `The ${cov.n_incomplete_molecules} molecule(s) with a gap are left out`}</b>
            <div className="fix">Chosen because {cov.default_gap_policy.reason}.
              Nothing is filled in with a made-up value. Expert mode lets you choose
              differently.</div>
          </div>}
        {cov.n_incomplete > 0 && expert && <>
          <Info title="What to do about the gaps"><p className="hint">Three things, and they are exclusive. Dropping the
            <b> descriptors</b> is often the better trade and there used to be no
            way to ask for it: on these databases the commonest gap is the handed
            octant and quadrant columns, blank for a molecule that had to be matched
            to its mirror image &mdash; so a handful of columns costs you whole
            molecules.</p></Info>
          <Pick on={gaps === "ligands"} onClick={() => setGaps("ligands")}
            label={`Drop the ${cov.n_incomplete_molecules} molecule`
                   + `${cov.n_incomplete_molecules === 1 ? "" : "s"} that lack `
                   + `descriptors`}
            meta={`${cov.n_molecules_if_dropping_ligands} molecules`
                  + (cov.rows_exceed_molecules
                     ? ` (${cov.n_ligands_if_dropping_ligands} rows)` : "")
                  + `, ${cov.total_descriptors} descriptors`}
            desc="Loses the molecules entirely, including the descriptors they do
                  have." />
          <Pick on={gaps === "columns"} onClick={() => setGaps("columns")}
            label={`Drop the ${cov.n_incomplete_columns} descriptors that have a gap`}
            meta={`${cov.n_molecules_if_dropping_columns} molecules`
                  + (cov.rows_exceed_molecules
                     ? ` (${cov.n_ligands_if_dropping_columns} rows)` : "")
                  + `, ${cov.total_descriptors - cov.n_incomplete_columns} descriptors`}
            disabled={cov.n_incomplete_columns === 0
                      || cov.n_incomplete_columns >= cov.total_descriptors}
            desc="Keeps every molecule that has a row, at the cost of those columns
                  for all of them. Nothing is imputed." />
          <Pick on={gaps === "keep"} onClick={() => setGaps("keep")}
            label="Keep everything and fill the gaps"
            meta={`${cov.n_molecules} molecules`
                  + (cov.rows_exceed_molecules ? ` (${cov.n_rows} rows)` : "")
                  + `, ${cov.total_descriptors} descriptors, `
                  + `${cov.n_cells_missing.toLocaleString()} filled values`}
            desc="Each gap is filled with the median of that fold's training rows -
                  a made-up number the model treats as a measurement." />
          {gaps === "keep" && <div className="issue warning">
            <b>Keeping them means imputing them</b>
            <div className="fix">{cov.n_cells_missing.toLocaleString()} descriptor
              values across {cov.n_incomplete_molecules} molecule(s) will be
              median-filled. Any
              correlation involving those molecules is partly an artefact of that
              filling. The run records this either way.</div>
          </div>}
          {gaps === "columns" &&
           cov.n_molecules_if_dropping_columns < cov.n_molecules &&
            <div className="issue info">
              <b>Some molecules are missing from the database entirely</b>
              <div className="fix">{cov.n_molecules - cov.n_molecules_if_dropping_columns}
                {" "}molecule(s) are not in the database at all, so no column
                discard can rescue them &mdash; they are dropped either way.
                Request their calculations above.</div>
            </div>}
        </>}
        {vspace && vspace.n_candidates > 0 && <p className="muted">
          These databases also hold {vspace.n_candidates} molecules that are not in your
          table. That is the virtual screening space available once you save a model.</p>}
        {/* The gate has to count the ligands the CHOSEN option keeps: dropping
            columns instead of ligands makes previously-incomplete ligands
            complete, so `n_complete` is the wrong number for that option. */}
      </div>}
      <div className="card">
        {source === "available" && <>
          {sets.length === 0 && <p className="muted">
            No descriptor database yet - connect or download one from the tabs above.</p>}
          {sets.map(fs => (
            <div key={fs.key} className="lib-row">
              <div style={{ flex: 1, minWidth: 0 }}>
                <Pick on={chosen.includes(fs.key)} disabled={!fs.usable}
                      onClick={() => toggle(fs.key)} label={fs.label}
                      desc={fs.usable
                        ? <LibraryAbout fs={fs} sessionId={session.session_id}
                                        setError={setError} expert={expert} />
                        : fs.metadata_error}
                      meta={fs.usable
                        ? `${fs.n_ligands} molecules - ${fs.n_descriptors} descriptors`
                          + (fs.version ? ` - v${fs.version}` : "")
                        : fs.metadata_error}>
                  {fs.usable && (fs.store && fs.store.problems || []).length > 0 &&
                    <div className="issue warning" style={{ marginTop: 8 }}>
                      <b>Some batches are not readable right now</b>
                      <div className="fix">{fs.store.problems.join(" ")}</div>
                    </div>}
                  {!fs.usable && fs.layout === "append-only-batches" &&
                    <div className="muted" style={{ marginTop: 6 }}>
                      Connected, but empty so far - add a first batch under Manage.</div>}
                  {/* also offered for an empty store: the first batch has to get
                      in somehow, and that is exactly when the set is not yet usable */}
                  {expert && <details className="lib-manage">
                    <summary>Manage</summary>
                    <StructureStore fs={fs} setError={setError} />
                    <AddBatch fs={fs} setError={setError}
                      onDone={(r) => { setBatch(r); setCov(null); loadSets(); }} />
                    <RemoveSet fs={fs} setError={setError}
                      onDone={() => { setChosen(chosen.filter(k => k !== fs.key)); setCov(null); loadSets(); }} />
                  </details>}
                </Pick>
              </div>
              {fs.usable && <LibraryCore fsKey={fs.key} />}
            </div>
          ))}
        </>}
        {source === "local" && <>
          <ConnectStore startOpen setError={setError} onDone={() => { setCov(null); loadSets(); }} />
          <div style={{ marginTop: 12 }}>
            <ConnectPipeline startOpen setError={setError} onDone={() => { setCov(null); loadSets(); }} />
          </div>
        </>}
        {source === "cluster" && <ClusterSync startOpen setError={setError}
          onDone={() => { setCov(null); loadSets(); }} />}
        {source === "download" && <RemoteLibraries startOpen setError={setError}
          onInstalled={() => { setCov(null); loadSets(); }} />}
      </div>

      {batch && <div className="card"><BatchReport r={batch} /></div>}

      {expert
        ? <PrefilterPanel session={session} featureSets={chosen} drop={drop}
                          dropCols={dropCols}
            spec={spec} setSpec={setSpec} setError={setError} />
        : cov && <DefaultPrefilterLine session={session} featureSets={chosen}
                   drop={drop} dropCols={dropCols} spec={spec} />}

      {message && <div className="card"><div className="issue info">
        <b>Calculation requested</b><div className="fix">{message}</div></div></div>}

      {gapsFor && <GapsWindow setKey={gapsFor} session={session} cov={cov}
        setError={setError} onClose={() => setGapsFor(null)}
        onRequest={(ligs) => requestCalc(gapsFor, ligs)}
        onRefreshed={() => { setGapsFor(null); setCov(null); loadSets(); }} />}
    </>
  );
}

/* Default mode's first pass, stated rather than configured: the preset's
   threshold, and how many descriptors it leaves, counted by the same endpoint the
   Expert panel uses so the two modes cannot report different numbers. */
function DefaultPrefilterLine({ session, featureSets, drop, dropCols, spec }) {
  const [data, setData] = useState(null);
  const pf = spec.prefilter;
  useEffect(() => {
    if (!pf || !featureSets.length) return;
    setData(null);
    post(`/api/sessions/${session.session_id}/prefilter`, {
      feature_sets: featureSets, drop_incomplete: drop,
      drop_incomplete_columns: !!dropCols,
      min_variance: pf.min_variance, max_correlation: pf.max_correlation,
    }).then(setData).catch(() => setData({ failed: true }));
  }, [featureSets.join("|"), drop, dropCols, pf && pf.max_correlation]);
  if (!pf) return null;
  const at = data && data.at_setting;
  return (
    <div className="card">
      <Info title="First pass over the descriptors" level="h2"><p className="hint">Before any model is fitted,
          descriptors that barely vary are removed, then one of every pair correlated
          above |r|&nbsp;{pf.max_correlation} - two readings of the same property
          would otherwise each take a place in the search. It never looks at your
          outcome, so it cannot create a correlation. Expert mode draws how the count
          changes with the threshold.</p></Info>
      <p className="muted">{!data ? "Counting..."
        : data.failed || !at ? "Could not count them here; the run will report it."
        : <>{at.n_out} of {at.n_in} descriptors remain: {at.n_dropped_near_zero_variance}
            {" "}near-constant and {at.n_dropped_correlated} near-duplicate
            (|r|&nbsp;&gt;&nbsp;{pf.max_correlation}) removed.</>}</p>
    </div>
  );
}

/* ----------------------------------------------------- step 3: workflows --- */
/* Which options start ticked comes from the backend registries, so adding a
   strategy there needs no change here. */
/* Default mode vs Expert mode. Default hides every control a newcomer does not
   need and runs `catalog.default_preset`; Expert is the full interface. Read
   through a context, because the steps that change are several components deep
   and threading a prop through each would touch every signature. Named "uiMode"
   because ColumnRoles already has a `mode` - per-input vs whole-reaction. */
const UiModeCtx = React.createContext("expert");
const useUiMode = () => React.useContext(UiModeCtx);

/* The preset, translated into this interface's spec keys. Every value comes from
   the backend's `workflows.default_preset()`; nothing here restates one, so a
   change to the preset is a change in one place. A test scans this file for
   that. */
function presetSpec(catalog) {
  const p = (catalog && catalog.default_preset) || {};
  const keys = ["splits", "preprocessing", "selection", "models", "test_size",
                "prefilter", "max_descriptors", "n_best", "n_best_scope", "refine",
                "swap_source", "refine_rounds", "validate", "n_permutations",
                "n_validated", "cobra", "n_cobra", "metric", "cv_folds"];
  const out = { manual_features: [] };
  for (const k of keys) if (k in p) out[k] = p[k];
  return out;
}

function defaultsFrom(catalog) {
  const on = (list) => list.filter(x => x.default).map(x => x.key);
  return {
    splits: on(catalog.splits),
    preprocessing: on(catalog.preprocessing),
    selection: on(catalog.selection),
    models: catalog.default_models,
    test_size: (catalog.test_size || {}).default ?? 0.2,
  };
}

/* Leave-one-group-out needs to be told which column holds the group. There was
   no way to say so, so the split was always sent with an empty column and the run
   died partway through with "needs an existing group_column". */
function GroupColumnPicker({ session, spec, setSpec }) {
  const [info, setInfo] = useState(null);
  const [err, setErr] = useState(null);
  const id = session && session.session_id;
  const chosen = spec.leave_group_out || {};

  useEffect(() => {
    if (!id) return;
    api(`/api/sessions/${id}/group-columns`)
      .then(setInfo).catch(e => setErr(e.message));
  }, [id]);

  const set = (patch) => setSpec({ ...spec,
    leave_group_out: { ...chosen, ...patch } });

  if (err) return <div className="issue warning"><b>{err}</b></div>;
  if (!info) return <p className="muted" style={{ marginLeft: 30 }}>Looking for
    columns that could group the rows...</p>;

  if (!info.candidates.length) return (
    <div className="issue warning" style={{ marginLeft: 30 }}>
      <b>This table has no column that can group the rows.</b>
      <div className="fix">{info.advice} Columns examined:{" "}
        {info.columns_examined.join(", ") || "none"}. Until then, untick this
        split - leaving it ticked will stop the run.</div>
    </div>);

  const col = info.candidates.find(c => c.column === chosen.group_column);
  return (
    <div className="row" style={{ marginLeft: 30, marginBottom: 10 }}>
      <div><label className="field">Group by column</label>
        <select value={chosen.group_column || ""}
                onChange={e => set({ group_column: e.target.value,
                                     held_out_value: "" })}>
          <option value="">choose a column...</option>
          {info.candidates.map(c => (
            <option key={c.column} value={c.column}>
              {c.column} ({c.n_groups} groups)</option>))}
        </select>
      </div>
      <div><label className="field">Hold out which value</label>
        <select value={chosen.held_out_value || ""}
                onChange={e => set({ held_out_value: e.target.value })}
                disabled={!col}>
          <option value="">largest group{col ? ` (${col.largest_value})` : ""}</option>
          {(col ? col.values : []).map(v => (
            <option key={v.value} value={v.value}>
              {v.value} - {v.n_rows} row{v.n_rows === 1 ? "" : "s"}</option>))}
        </select>
      </div>
      <Info><p className="hint" style={{ flex: 1, minWidth: 240 }}>
        Every row with that value is held out. If the column varies within one
        key - the same molecule run in two experiments - that key appears on both
        sides. That is the intended question for leave-one-group-out, and the
        run records it, but the score is then not a test on unseen {rowNoun(session, 2)}.
      </p></Info>
    </div>
  );
}

/* (c) The chemist's own descriptor list. Every other selector answers "which
   descriptors correlate best here"; this one answers "does the model I already
   believe in hold up". Since nothing is searched, the cross-validated score
   carries no selection optimism - it is the one number in the app that means
   exactly what it says.

   Two rules about what is on offer. Only descriptors that survive the pruning are
   listed, because offering one that has already been removed is offering
   something the model cannot use. And for each of those, the descriptors that
   were discarded *for duplicating it* are offered as alternatives - a pruned twin
   measures the same property, so the question it poses is "which reading of this
   fits better", not "does anything else fit better". */
function DescriptorPicker({ session, featureSets, drop, dropCols, spec, setSpec }) {
  const [data, setData] = useState(null);
  const [q, setQ] = useState("");
  const [group, setGroup] = useState("");
  const [err, setErr] = useState(null);
  const [openAlt, setOpenAlt] = useState(null);
  const picked = spec.manual_features || [];
  const SHOW = 250;
  const pfKey = JSON.stringify(spec.prefilter || null);
  const recipes = (spec.preprocessing || []).join(",");

  useEffect(() => {
    setData(null); setErr(null);
    if (!featureSets.length) return;
    let dead = false;
    post(`/api/sessions/${session.session_id}/descriptor-choices`, {
      feature_sets: featureSets, drop_incomplete: drop,
      drop_incomplete_columns: !!dropCols,
      prefilter: spec.prefilter || null, preprocessing: spec.preprocessing || [],
    }).then(d => { if (!dead) setData(d); })
      .catch(e => { if (!dead) setErr(e.message); });
    return () => { dead = true; };
  }, [featureSets.join(","), drop, dropCols, pfKey, recipes]);

  const set = (list) => setSpec({ ...spec, manual_features: list });
  const toggle = (name) => set(picked.includes(name)
    ? picked.filter(x => x !== name) : [...picked, name]);
  /* Swapping a chosen descriptor for one of its twins keeps its position, so the
     order the chemist wrote the hypothesis in survives. */
  const swap = (from, to) => {
    set(picked.map(x => (x === from ? to : x)));
    setOpenAlt(null);
  };

  if (err) return <div className="issue warning"><b>{err}</b></div>;
  if (!featureSets.length) return <p className="muted" style={{ marginTop: 8 }}>
    Choose a descriptor database on step 2 first.</p>;
  if (!data) return <p className="muted" style={{ marginTop: 8 }}>
    Working out which descriptors survive the pruning...</p>;

  const needle = q.trim().toLowerCase();
  const shown = data.items.filter(it =>
    (!group || it.group === group) &&
    (!needle || it.descriptor.toLowerCase().includes(needle)));
  const groups = [...new Set(data.items.map(it => it.group))].sort();
  const nTrain = Math.max(1, Math.round(
    ((session.clean && session.clean.rows_out) || 12) * 0.8));
  const guard = Math.max(1, Math.floor(nTrain / 3));
  const byName = {};
  data.items.forEach(it => { byName[it.name] = it; });
  /* A chosen descriptor that is not a survivor is not necessarily a mistake: it
     may be a twin the chemist deliberately swapped in, in which case the run
     serves it. Only something in neither set is genuinely unavailable. */
  const parentOf = {};
  Object.entries(data.alternatives).forEach(([keeper, alts]) =>
    alts.forEach(a => { parentOf[a.name] = keeper; }));

  return (
    <div style={{ marginTop: 10 }}>
      {data.n_available < data.n_in && <p className="muted">
        <b>{data.n_available} of {data.n_in} descriptors are on offer.</b>{" "}
        {data.n_dropped_correlated} were pruned as near-duplicates at |r| &gt;{" "}
        {data.correlation_threshold}
        {data.n_dropped_near_zero_variance > 0 &&
          `, ${data.n_dropped_near_zero_variance} as near-constant`}
        {" "}by <b>{data.threshold_source}</b>. A pruned descriptor is not gone -
        it is offered below as an alternative to the one it duplicates.
        {!data.threshold_is_exact && <> Because that threshold comes from the
          preprocessing recipe, which is refitted inside every fold, this list is
          a close approximation rather than a promise; switch the first pass on to
          make it exact.</>}
      </p>}
      {data.n_available === data.n_in && <p className="muted">
        Nothing prunes descriptors in this plan, so all {data.n_in} are on offer
        and none has a discarded twin to offer as an alternative. Turn on the
        first pass, or use Standard preprocessing, if you want that comparison.
      </p>}

      <div className="row" style={{ alignItems: "flex-end" }}>
        <div style={{ flex: 1, minWidth: 220 }}>
          <label className="field">Search the {data.n_available} available</label>
          <input type="text" value={q} placeholder="sterimol, %Vbur, NMR, dipole..."
            onChange={e => setQ(e.target.value)} style={{ width: "100%" }} />
        </div>
        <div>
          <label className="field">Group</label>
          <select value={group} onChange={e => setGroup(e.target.value)}>
            <option value="">all groups</option>
            {groups.map(g => <option key={g} value={g}>{g}</option>)}
          </select>
        </div>
        <button className="ghost" disabled={!picked.length}
          onClick={() => set([])}>Clear the {picked.length} chosen</button>
      </div>

      {picked.length > 0 && <div style={{ marginTop: 10 }}>
        {picked.map(n => {
          const parent = parentOf[n];
          /* The alternatives on offer are the siblings under whichever descriptor
             this one belongs to - its own twins if it is a survivor, its parent's
             if it is itself a twin. So a swap can be undone or changed again. */
          const family = parent || n;
          const siblings = (data.alternatives[family] || [])
            .filter(a => a.name !== n);
          const canSwapBack = !!parent;
          const open = openAlt === n;
          const unavailable = !byName[n] && !parent;
          return (
            <div key={n} className="chosen">
              <div className="row" style={{ gap: 8, alignItems: "center" }}>
                <button className="chip" onClick={() => toggle(n)}
                  title={`${n} - click to remove`}>
                  {n.split("::").pop()} <span aria-hidden="true">x</span></button>
                {parent && <span className="tag" title={`Pruned as a duplicate of ${
                  parent}, and chosen deliberately in its place. The run serves it
on the same scale as the descriptors that survived.`}>
                  alternative to {parent.split("::").pop()}</span>}
                {unavailable && <span className="tag fail"
                  title="Not among the survivors and not a known duplicate of one -
this descriptor may belong to a database that is no longer ticked.">
                  not on offer</span>}
                {(siblings.length > 0 || canSwapBack)
                  ? <button className="link" onClick={() => setOpenAlt(open ? null : n)}>
                      {open ? "hide" : parent
                        ? `swap back, or try ${siblings.length} other reading${
                            siblings.length === 1 ? "" : "s"}`
                        : `${siblings.length} alternative${
                            siblings.length === 1 ? "" : "s"} pruned as duplicates`}
                    </button>
                  : <span className="muted">no discarded duplicates</span>}
              </div>
              {open && <div className="alts">
                <p className="muted">Each of these was removed for correlating with{" "}
                  <b>{family.split("::").pop()}</b> above the threshold, so it
                  measures much the same thing. Picking one replaces the current
                  descriptor in your list, keeping its position; the run serves it
                  on the same scale as the descriptors that survived.</p>
                {canSwapBack && <label>
                  <button className="ghost" style={{ padding: "2px 8px" }}
                    onClick={() => swap(n, family)}>use this</button>
                  <span className="dname" title={family}>
                    {family.split("::").pop()}</span>
                  <span className="tag">the one that survived</span>
                </label>}
                {siblings.map(a => (
                  <label key={a.name}>
                    <button className="ghost" style={{ padding: "2px 8px" }}
                      onClick={() => swap(n, a.name)}>use this</button>
                    <span className="dname" title={a.name}>{a.descriptor}</span>
                    <span className="tag">|r| {a.r.toFixed(3)}</span>
                  </label>))}
              </div>}
            </div>);
        })}
      </div>}

      <p className="muted" style={{ marginTop: 8 }}>
        {picked.length} chosen. With roughly {nTrain} training rows the usual
        guard is about {guard} descriptor{guard === 1 ? "" : "s"} - one per three
        rows. The exact figure depends on how many molecules have full descriptors,
        which the next screen reports.
        {picked.length > guard && <b> Your list looks {picked.length - guard} over
          that. It is kept as asked - an explicit choice is a hypothesis, not a
          search result - but the fit statistics get less trustworthy as you add
          more.</b>}
      </p>

      <div className="picklist">
        {shown.slice(0, SHOW).map(it => (
          <label key={it.name} className={picked.includes(it.name) ? "on" : ""}>
            <input type="checkbox" checked={picked.includes(it.name)}
              onChange={() => toggle(it.name)} />
            <span className="dname" title={it.name}>{it.descriptor}</span>
            {it.n_alternatives > 0 &&
              <span className="tag" title="Descriptors pruned for duplicating this
one. Choose it, then pick an alternative to try that reading instead.">
                {it.n_alternatives} alt</span>}
            <span className="tag">{it.group}</span>
          </label>))}
      </div>
      {shown.length > SHOW && <p className="muted">
        Showing {SHOW} of {shown.length} matches - narrow the search to see the rest.</p>}
      {shown.length === 0 && <p className="muted">Nothing matches "{q}".</p>}
    </div>
  );
}

/* Asked rather than decided. ΔΔG‡ is the target this literature models and the
   default here, but switching a chemist's stated outcome silently would be worse
   than leaving it wrong - so the question is put, with the reason, and the answer
   is remembered for the session. */
function DdgPrompt({ spec, setSpec, session, setSession, setError }) {
  const current = ((session && session.clean && session.clean.ddg_conversion) || {})
    .temperature_k ?? 298.15;
  const [temp, setTemp] = useState(String(current));
  const [busy, setBusy] = useState(false);
  if (spec.ddg_answered) return null;
  const changed = Number(temp) !== Number(current);
  const yes = async () => {
    // A new temperature re-derives ΔΔG‡ for the whole table, so the session is
    // re-confirmed with it; the mapping itself is unchanged.
    if (changed && session && setSession) {
      setBusy(true);
      try {
        setSession(await post(`/api/sessions/${session.session_id}/mapping`, {
          columns: session.mapping.columns,
          column_encoders: session.mapping.column_encoders,
          replicate_policy: session.replicate_policy || "mean",
          temperature_k: Number(temp) }));
      } catch (e) { setError && setError(e.message); setBusy(false); return; }
      setBusy(false);
    }
    setSpec({ ...spec, outcome: "ddg", ddg_answered: true });
  };
  return (
    <div className="issue info" style={{ marginBottom: 12 }}>
      <b>Model &Delta;&Delta;G&#8225; (derived from ee) rather than ee?</b>
      <div className="fix">
        <div className="row">
          <span>at</span>
          <input type="number" step="0.01" min="150" max="600" style={{ width: 90 }}
                 value={temp} onChange={e => setTemp(e.target.value)} />
          <span>K</span>
          <button className="primary" disabled={busy} onClick={yes}>
            {busy ? "Re-deriving..." : changed ? "Yes, at this temperature" : "Yes"}</button>
          <button className="ghost" onClick={() => setSpec({
            ...spec, outcome: "ee", ddg_answered: true })}>
            No, model ee</button>
          <Info>
            <p className="hint">
              &Delta;&Delta;G&#8225; = RT&#183;ln[(100&nbsp;+&nbsp;ee)/(100&nbsp;&minus;&nbsp;ee)]
              is the free-energy difference between the two transition states - the
              quantity the descriptors act on, roughly linearly. ee is a bounded ratio
              that compresses the region you care about: 90% and 98% ee look close
              while the selectivity differs by more than five-fold. Enter the reaction
              temperature; 298.15 K is 25 &deg;C. A measurement of exactly 100% ee is
              refused as a detection limit rather than a number.
            </p>
          </Info>
        </div>
      </div>
    </div>
  );
}

/* One hold-out fraction, said the way a chemist says it. The fraction is what
   travels to the backend; "80/20" is what appears on screen, because a run
   described as "test_size 0.2" is a run nobody reads. */
function holdOutLabel(testSize) {
  const t = Math.round(100 * (testSize ?? 0.2));
  if (t === 0) return "100/0";
  return `${100 - t}/${t}`;
}

function holdOutMeta(split, testSize) {
  if (split.honours_test_size === false)
    return `ignores the hold-out fraction - ${split.test_size_note}`;
  if (split.honours_test_size === "approximate")
    // The reason comes from the registry: "whole groups move together" was written
    // for the scaffold split and is simply untrue of the others.
    return `aims at ${holdOutLabel(testSize)}`
      + (split.test_size_note ? ` - ${split.test_size_note}` : "");
  return `holds out ${holdOutLabel(testSize)}`;
}

function ignoredSplits(catalog, spec) {
  return catalog.splits.filter(s => spec.splits.includes(s.key) &&
                                    s.honours_test_size === false);
}

const SELECTOR_KIND = {
  filter: "filter - ranks descriptors one at a time; refitted per fold",
  embedded: "embedded - one model fit ranks them all together; refitted per fold",
  wrapper: "search - tries combinations, judged by the model; refitted per fold",
  manual: "your hypothesis - nothing is searched",
  none: "no selection",
};

/* The one recipe/model pairing the run refuses: a model whose penalty, distance
   or kernel is computed on the descriptor values as they stand, handed a table
   that was never put on one scale. Mirrors workflows.unscaled_combinations. */
function unscaledClashes(catalog, spec) {
  const out = [];
  for (const p of catalog.preprocessing) {
    if (!spec.preprocessing.includes(p.key) || p.scales !== false) continue;
    for (const m of catalog.models)
      if (spec.models.includes(m.key) && m.needs_scaling)
        out.push({ recipe: p.label, model: m.label });
  }
  return out;
}

/* What the inner loop will actually do, said before the run rather than
   discovered on the results page. Two things made the automatic choice a surprise:
   it was only ever reported afterwards, and the figure reported was resolved from
   the whole dataset while the folds are clamped to the ligands left after the
   hold-out. Both numbers are computed here the way the backend computes them. */
function resolvedProtocol(nLigands, testSize, cvFolds, looMax, noun = "molecules") {
  if (!nLigands) return null;
  // The threshold comes from the backend (`catalog.loo_max_molecules`). It was
  // written in here as 25 while `modeling.LOO_MAX_LIGANDS` moved to 15, which is
  // exactly the drift the split notes had: the interface promising a protocol the
  // run does not use.
  const cut = looMax ?? 15;
  const trainLigands = Math.max(2, nLigands - Math.max(
    1, Math.round((testSize ?? 0.2) * nLigands)));
  let folds, repeats, why;
  if (cvFolds === "loo" || cvFolds === 0) {
    folds = trainLigands; repeats = 1; why = "as you asked";
  } else if (cvFolds === null || cvFolds === undefined || cvFolds === "") {
    if (nLigands <= cut) {
      folds = trainLigands; repeats = 1;
      why = `chosen for you: ${nLigands} ${noun} is at or below ${cut}, too few for k-fold`;
    } else { folds = 5; repeats = 5; why = `chosen for you: over ${cut} ${noun}`; }
  } else {
    folds = Math.max(2, Math.min(+cvFolds, trainLigands));
    repeats = folds >= trainLigands ? 1 : 5;
    why = folds === +cvFolds ? "as you asked"
      : `you asked for ${cvFolds}, clamped to the training set`;
  }
  return { trainLigands, folds, repeats, why,
           loo: folds >= trainLigands };
}

function StepWorkflows({ catalog, spec, setSpec, session, setSession, setError,
                        featureSets, drop, dropCols, goNext }) {
  const uiMode = useUiMode();
  if (!catalog) return <div className="card"><p className="muted">Loading options...</p></div>;
  if (uiMode === "default")
    return <DefaultWorkflows catalog={catalog} spec={spec} setSpec={setSpec}
             session={session} setSession={setSession} setError={setError}
             goNext={goNext} />;

  // How this session identifies a ligand. Read from the session, because it
  // decides which splits can run at all.
  const idKind = (session && session.identity_kind) || "smiles";

  const toggleList = (key, value) => {
    const cur = spec[key] || [];
    setSpec({ ...spec, [key]: cur.includes(value) ? cur.filter(v => v !== value)
      : [...cur, value] });
  };
  const combos = spec.splits.length * spec.preprocessing.length * spec.selection.length;
  const outcomes = (session.clean && session.clean.available_outcomes) || [];
  // Do not let the run start at all if leave-one-group-out has no column: it
  // would fail at the split, after the descriptor matrix had been built.
  const lgoIncomplete = spec.splits.includes("leave_group_out") &&
    !((spec.leave_group_out || {}).group_column || "");
  // Same reasoning for the chemist's list: with nothing ticked the run dies at
  // feature selection, after the descriptor matrix has been built.
  const manualEmpty = spec.selection.includes("manual") &&
    !(spec.manual_features || []).length;
  // The run refuses an unscaled penalty or distance, so stop here rather than
  // after the descriptor matrix has been built - same reasoning as the two above.
  const scalingClash = unscaledClashes(catalog, spec).length > 0;
  const kept = spec.n_best_scope === "per_workflow"
    ? spec.n_best * combos : spec.n_best;

  if (outcomes.length === 0) return (
    <div className="card">
      <h2>This table has no measured outcome</h2>
      <p className="hint">There is no yield or ee column, so there is nothing to fit a
        model to. That is a fine place to be — it is what virtual screening is for.</p>
      <div className="issue info">
        <b>What you can do instead</b>
        <div className="fix">Go to <b>Library</b> and screen these molecules with a model
          saved from an earlier run. If you did mean to train a model, go back to
          <b> Data</b> and map your outcome column.</div>
      </div>
    </div>
  );

  return (
    <>
      <div className="card">
        <div className="spread">
          <div>
            <h2>What to model, and how</h2>
            <p className="hint">Every combination you tick is run separately and compared.
              Ticking more is safer but slower.</p>
          </div>
          <button className="ghost" onClick={() => setSpec({ ...spec,
            ...defaultsFrom(catalog) })}>Reset to the defaults</button>
        </div>
        {outcomes.includes("ddg") && outcomes.includes("ee") &&
          <DdgPrompt spec={spec} setSpec={setSpec} session={session}
                   setSession={setSession} setError={setError} />}
        <div className="row">
          <div>
            <label className="field">Outcome to model</label>
            <select value={spec.outcome}
                    onChange={e => setSpec({ ...spec, outcome: e.target.value,
                                             ddg_answered: true })}>
              {outcomes.map(o => <option key={o} value={o}>
                {outcomeLabel(o)}{o === "ddg" ? " - derived from ee" : ""}</option>)}
            </select>
          </div>
          <div>
            <label className="field">Train / test hold-out</label>
            <select value={String(spec.test_size)}
                    onChange={e => setSpec({ ...spec, test_size: +e.target.value })}>
              <option value="0">100 / 0 - no hold-out</option>
              <option value="0.1">90 / 10</option>
              <option value="0.15">85 / 15</option>
              <option value="0.2">80 / 20</option>
              <option value="0.25">75 / 25</option>
              <option value="0.3">70 / 30</option>
              <option value="0.4">60 / 40</option>
            </select>
          </div>
          <div>
            <label className="field">Train / validation split</label>
            {/* "loo", not 0: `choose_cv` read 0 as *decide for me*, so below 26
                ligands the request was invisibly redundant and at 26 and above it
                silently returned 5-fold - the opposite of what was asked. */}
            <select value={spec.cv_folds === null ? "" : String(spec.cv_folds)}
                    onChange={e => setSpec({ ...spec,
                      cv_folds: e.target.value === "" ? null
                        : e.target.value === "loo" ? "loo"
                        : +e.target.value })}>
              <option value="">choose from the dataset size</option>
              <option value="loo">leave one out</option>
              <option value="3">3-fold</option>
              <option value="5">5-fold</option>
              <option value="10">10-fold</option>
            </select>
          </div>
          <div>
            {/* The number the inner loop DECIDES by. R2 is reported either way -
                see the hint below for what this does and does not change. */}
            <label className="field">Ranking / selection metric</label>
            <select value={spec.metric || catalog.metric_default || "rmse"}
                    onChange={e => setSpec({ ...spec, metric: e.target.value })}>
              {(catalog.metrics || []).map(m =>
                <option key={m.key} value={m.key}>{m.label}</option>)}
            </select>
          </div>
          <div>
            <label className="field">Models to keep</label>
            <input type="number" min="1" max="50" value={spec.n_best}
              onChange={e => setSpec({ ...spec, n_best: +e.target.value })} />
          </div>
          <div>
            <label className="field">Kept how</label>
            <select value={spec.n_best_scope}
                    onChange={e => setSpec({ ...spec, n_best_scope: e.target.value })}>
              <option value="per_workflow">per workflow</option>
              <option value="overall">best of the whole run</option>
            </select>
          </div>
          <div>
            <label className="field">Random seed</label>
            <input type="number" value={spec.seed}
              onChange={e => setSpec({ ...spec, seed: +e.target.value })} />
          </div>
        </div>
        {(() => {
          // Molecules, matching `pipeline.run`'s own `len(set(ligand_key))`.
          // Counting rows here made the preview promise 5-fold on a table the
          // run would give leave-one-molecule-out.
          const clean = session.clean || {};
          const nMol = clean.n_molecules
            || new Set(clean.ligands || []).size
            || (clean.ligands || []).length;
          const p = resolvedProtocol(nMol, spec.test_size, spec.cv_folds,
                                     catalog.loo_max_molecules, rowNoun(session, 2));
          if (!p) return null;
          return (
            <div className="row" style={{ marginTop: 10 }}>
              <span className="muted">Train / validation: <b>{p.loo
                ? `leave one out (${p.folds} folds)`
                : `${p.folds}-fold × ${p.repeats}`}</b>, over about {p.trainLigands} of
                the {nMol} {rowNoun(session, nMol)} after the {holdOutLabel(spec.test_size)} hold-out.</span>
              <Info>
                <p className="hint">{p.why.charAt(0).toUpperCase() + p.why.slice(1)}.
                  {clean.n_rows > nMol
                    ? ` Your table has ${clean.n_rows} rows for those ${nMol}
                        ${rowNoun(session, nMol)}; every split and every fold moves
                        one ${rowNoun(session, 1)}'s rows together.` : ""}
                  {" "}The run reports the count per workflow, because each splitting
                  strategy holds out a slightly different number.</p>
              </Info>
            </div>);
        })()}
        <Info><p className="hint" style={{ marginTop: 10 }}>
          The <b>train / validation</b> split is the inner loop - it scores
          candidate models and picks the descriptors. It is grouped by the row key and
          balanced on the outcome, and it is <b>not tuned</b>: choosing the fold
          assignment that scores best is how an optimistic number is made. At or
          below <b>{catalog.loo_max_molecules} {rowNoun(session, 2)}</b> it uses <b>leave
          one out</b>, because on 13 molecules the choice of 5-fold assignment
          moved CV R&sup2; from &minus;0.53 to +0.69 - more than the signal - while
          leave-one-out is unique and reproduces exactly. Above that it uses 5-fold
          averaged over 5 assignments, with the spread reported beside the mean.
          Either can be chosen explicitly above, at any dataset size.
        </p></Info>
      </div>

      <div className="card">
        <Info title="Train / test splitting"><p className="hint">The <b>{holdOutLabel(spec.test_size)}</b> hold-out you
          chose above is applied to every one of these that can act on it. Whole
          {rowNoun(session, 2)} move together, so the fraction is a target rather than a
          guarantee, and each run records the fraction it actually achieved.</p></Info>
        {catalog.splits.map(s => {
          // A split that needs a structure cannot run on an identifier-keyed
          // table. `pipeline` refuses it anyway, but a run that dies mid-way is
          // a worse way to learn that than a disabled option saying why.
          const blocked = s.needs_identity && s.needs_identity !== idKind;
          return (
          <React.Fragment key={s.key}>
            <Pick on={spec.splits.includes(s.key) && !blocked} label={s.label}
                  desc={s.description}
                  disabled={blocked}
                  meta={blocked
                    ? "unavailable - needs structures, and this table is "
                      + "identified by name"
                    : holdOutMeta(s, spec.test_size)}
                  onClick={() => { if (!blocked) toggleList("splits", s.key); }} />
            {s.key === "leave_group_out" && spec.splits.includes(s.key) &&
              <GroupColumnPicker session={session} spec={spec} setSpec={setSpec} />}
          </React.Fragment>);
        })}
        {spec.test_size === 0 && <div className="issue warning"
                                       style={{ marginTop: 8 }}>
          <b>No hold-out: every molecule is used for training.</b>
          <div className="fix">Every strategy above becomes the same thing, because
            there is nothing left to split. The only evidence about these models is
            then the cross-validation and the y-randomisation p-value &mdash; the
            external check is skipped rather than passed, and the verdict says
            so. Reasonable on a very small set, where a three-molecule hold-out
            measures almost nothing; not a substitute for one when you have the
            molecules to spare.</div>
        </div>}
        {/* Never let a chosen ratio read as universal. */}
        {ignoredSplits(catalog, spec).length > 0 &&
          <div className="issue info" style={{ marginTop: 8 }}>
            <b>{holdOutLabel(spec.test_size)} does not apply to
              {" "}{ignoredSplits(catalog, spec).map(s => s.label).join(" or ")}.</b>
            <div className="fix">{ignoredSplits(catalog, spec).map(s =>
              `${s.label}: ${s.test_size_note}.`).join(" ")} Their hold-out size is
              reported per workflow in the results.</div>
          </div>}
      </div>

      <div className="card">
        <Info title="Preprocessing"><p className="hint">Every recipe here <b>z-scores the descriptors</b> except
          &ldquo;No preprocessing&rdquo;, and the scaling is fitted on each
          fold&rsquo;s training rows only - never on the whole table. That is what
          ridge, LASSO, PLS, kNN, SVR and the Gaussian process need: their penalty,
          distance or kernel is computed on the descriptor values as they stand, so
          on an unscaled table the descriptor measured in the largest units decides
          the answer. Least squares and the tree models are unaffected.</p></Info>
        {catalog.preprocessing.map(s => (
          <Pick key={s.key} on={spec.preprocessing.includes(s.key)} label={s.label}
                desc={s.description}
                meta={s.scales === false ? "does not scale - tree models only"
                                         : "scales the descriptors"}
                onClick={() => toggleList("preprocessing", s.key)} />
        ))}
        {/* The one combination that would fit a penalty or a distance on raw
            descriptor values. The run refuses it, so say so here, while the boxes
            are still being ticked. */}
        {unscaledClashes(catalog, spec).length > 0 &&
          <div className="issue error" style={{ marginTop: 8 }}>
            <b>These will not run: {unscaledClashes(catalog, spec)
              .map(c => `${c.model} with ${c.recipe}`).join(", ")}.</b>
            <div className="fix">A penalty, a distance or a kernel computed on raw
              descriptor values is a different model from the one you ticked. Either
              add a recipe that scales, or untick &ldquo;No preprocessing&rdquo; and
              keep it for a run with the tree models alone.</div>
          </div>}
      </div>

      <div className="card">
        <Info title="Descriptor selection"><p className="hint">All of these belong here rather than in preprocessing for
          one reason: <b>they use your outcome</b>. An unsupervised step can be
          fitted once over the whole table - that is what the first pass on the
          previous page is - because it cannot manufacture a correlation. Anything
          that looks at ee or yield has to be refitted inside every
          cross-validation fold, or the score measures the search instead of the
          model. <b>Filters</b> rank descriptors one at a time and cut;
          <b> embedded</b> methods let one model fit rank them all together;
          <b> searches</b> try combinations, judged by the model itself.</p></Info>
        {catalog.selection.map(s => (
          <React.Fragment key={s.key}>
            <Pick on={spec.selection.includes(s.key)} label={s.label}
                  desc={s.description} meta={SELECTOR_KIND[s.kind]}
                  onClick={() => toggleList("selection", s.key)} />
            {s.key === "manual" && spec.selection.includes("manual") &&
              <DescriptorPicker session={session} featureSets={featureSets || []}
                                drop={drop} dropCols={dropCols}
                                spec={spec} setSpec={setSpec} />}
          </React.Fragment>
        ))}
      </div>

      <div className="card">
        <h3>Model families</h3>
        {catalog.models.map(m => (
          <Pick key={m.key} on={spec.models.includes(m.key)} label={m.label}
                desc={m.description}
                meta={`${m.n_settings} hyperparameter setting(s)` +
                      (m.needs_scaling ? " - needs scaled descriptors" : "")}
                onClick={() => toggleList("models", m.key)} />
        ))}
      </div>

      <div className="card">
        <h3>Refinement and statistical validity</h3>
        <Pick on={spec.refine} onClick={() => setSpec({ ...spec, refine: !spec.refine })}
          label="Fine-tune by swapping in the descriptors that were pruned"
          desc="For each kept model, try putting a discarded near-duplicate back in place
                of the descriptor it duplicated, and keep the swap only if
                cross-validation improves." />
        {spec.refine && <div className="row" style={{ marginTop: 10, alignItems: "flex-end" }}>
          <div>
            <label className="field">Alternatives to try</label>
            <select value={spec.swap_source}
                    onChange={e => setSpec({ ...spec, swap_source: e.target.value })}>
              <option value="correlated_twins">the near-duplicates it pruned</option>
              <option value="descriptor_group">every descriptor in the same group</option>
              <option value="both">both</option>
            </select>
          </div>
          <div>
            <label className="field">Rounds</label>
            <input type="number" min="1" max="10" style={{ width: 80 }}
              value={spec.refine_rounds}
              onChange={e => setSpec({ ...spec, refine_rounds: +e.target.value })} />
          </div>
          <Info><p className="hint" style={{ flex: 1, minWidth: 280 }}>
            <b>The near-duplicates it pruned</b> is both the meaningful comparison and
            the cheap one: those descriptors measure the same thing this one does, and
            there are a handful of them. On Case Study I that was 38 candidates against
            84 for the whole group, and 8 against 237 once the model settled - the group
            route asks &ldquo;does any other steric descriptor fit better&rdquo;, over
            all 348 of them, and is what made refinement take 99% of a run&rsquo;s time.
            {spec.prefilter ? " Your first pass does most of the pruning, so its" +
              " discards are the candidates here." : " With no pruning anywhere -" +
              " Minimal preprocessing and no first pass - there is nothing discarded" +
              " to put back, and this finds nothing."}
          </p></Info>
        </div>}
        <Pick on={spec.validate} onClick={() => setSpec({ ...spec, validate: !spec.validate })}
          label="Test against chance (y-randomisation)"
          desc="Shuffle the outcome, redo the whole descriptor search, and count how often
                chance does as well. This is what separates a real correlation from a
                lucky search." />
        <Pick on={spec.cobra} onClick={() => setSpec({ ...spec, cobra: !spec.cobra })}
          label="Run the COBRA battery (extrapolation and a simulated campaign)"
          desc="Leave-one-out Q2, scaled y-scrambling R2, bootstrap stability of both
                predictions and coefficients, prediction of the best few rows the
                model never saw, and a simulated optimisation campaign scored by
                precision and recall - twelve metrics in all. Cao & Cavallo, Cell
                Rep. Phys. Sci. 2024, 5, 102348." />
        {spec.cobra && <div className="row" style={{ marginTop: 10, alignItems: "flex-end" }}>
          <div>
            <label className="field">Models to characterise</label>
            <input type="number" min="0" max="500" placeholder="all"
              style={{ width: 100 }}
              value={spec.n_cobra ?? ""}
              onChange={e => setSpec({ ...spec,
                n_cobra: e.target.value === "" ? null : +e.target.value })} />
          </div>
          <Info><p className="hint" style={{ flex: 1, minWidth: 300 }}>
            Blank means <b>every kept model</b>, which is the default and can be
            the longest stage of the whole run: each model costs over a thousand
            fits at {spec.cobra_cycles} cycles, and with {kept} kept models that
            adds up. The next screen prices it exactly.
            {" "}Set it to <b>0</b> to skip the battery during the run and start it
            per model from the results table instead - which is where it earns its
            cost, when you are choosing between two or three finalists rather than
            characterising all {kept}.
          </p></Info>
        </div>}
        {spec.validate && <div className="row" style={{ marginTop: 10 }}>
          <div><label className="field">Permutations</label>
            <input type="number" min="10" max="1000" value={spec.n_permutations}
              onChange={e => setSpec({ ...spec, n_permutations: +e.target.value })} /></div>
          <div><label className="field">Models to test</label>
            <input type="number" min="1" max="20" value={spec.n_validated}
              onChange={e => setSpec({ ...spec, n_validated: +e.target.value })} /></div>
          <div><label className="field">Max p-value to pass</label>
            <input type="number" step="0.01" min="0.001" max="0.5"
              value={spec.thresholds.max_p_value}
              onChange={e => setSpec({ ...spec, thresholds: { ...spec.thresholds,
                max_p_value: +e.target.value } })} /></div>
          <div><label className="field">Min cross-validated R2</label>
            <input type="number" step="0.05" min="0" max="1"
              value={spec.thresholds.min_cv_r2}
              onChange={e => setSpec({ ...spec, thresholds: { ...spec.thresholds,
                min_cv_r2: +e.target.value } })} /></div>
        </div>}
        <div className="row" style={{ marginTop: 10 }}>
          <div><label className="field">Descriptors per model, at most</label>
            <input type="number" min="1" max="40" placeholder="auto"
              value={spec.max_descriptors ?? ""}
              onChange={e => setSpec({ ...spec,
                max_descriptors: e.target.value === "" ? null : +e.target.value })} />
          </div>
          <Info><p className="hint" style={{ flex: 1, minWidth: 260 }}>
            Leave blank for one descriptor per three training rows - the default
            guard against fitting noise. That guard is why every model tends to
            report the same number of descriptors: with 17 training molecules the
            limit is 5, and it overrides each selector&rsquo;s own setting. Raising
            it is allowed and recorded, but the fit statistics get less trustworthy
            as you do.
          </p></Info>
        </div>
        <Pick on={spec.use_cache}
          onClick={() => setSpec({ ...spec, use_cache: !spec.use_cache })}
          label="Reuse cached results"
          desc="Identical computations are never repeated. Change one setting and only the
                affected parts are recomputed." />
      </div>

      <div className="card">
        <div className="spread">
          <div className="muted">
            {lgoIncomplete && <div className="issue warning" style={{ marginBottom: 8 }}>
              <b>Leave a group out has no column chosen.</b>
              <div className="fix">Pick one above, or untick that split.</div>
            </div>}
            {manualEmpty && <div className="issue warning" style={{ marginBottom: 8 }}>
              <b>Chemist&rsquo;s choice is ticked but no descriptors are chosen.</b>
              <div className="fix">Pick them above, or untick that selection method.</div>
            </div>}
            {combos} workflow{combos === 1 ? "" : "s"} x {spec.models.length} model
            famil{spec.models.length === 1 ? "y" : "ies"} will be searched,{" "}
            {spec.n_best_scope === "per_workflow"
              ? <>keeping the best {spec.n_best} of <b>each</b> workflow
                  {" \u2014 "}<b>{kept} models</b></>
              : <>keeping the best <b>{kept}</b> of the whole run</>}
            {spec.refine && <> for descriptor swapping, which is usually the
              longest stage. The next screen times it.</>}
          </div>
          <button className="primary" onClick={goNext}
            disabled={!combos || !spec.models.length ||
                      !outcomes.includes(spec.outcome) || lgoIncomplete ||
                      manualEmpty || scalingClash}>
            Estimate the time
          </button>
        </div>
      </div>
    </>
  );
}

/* Default mode's Workflows step: one card that says what will run, asks the one
   question the preset cannot answer for you (how many descriptors a model may
   use), and shows the temperature the outcome was derived at. Every label is
   read from the catalog, so it describes the preset the run will use. */
function DefaultWorkflows({ catalog, spec, setSpec, session, setSession, setError,
                           goNext }) {
  const [changingT, setChangingT] = useState(false);
  const clean = (session && session.clean) || {};
  const outcomes = clean.available_outcomes || [];
  const tK = (clean.ddg_conversion || {}).temperature_k;
  const labelOf = (list, key) => ((list || []).find(x => x.key === key) || {}).label || key;
  const nMol = clean.n_molecules || clean.rows_out;
  const proto = resolvedProtocol(nMol, spec.test_size, spec.cv_folds,
                                 catalog.loo_max_molecules, rowNoun(session, 2));
  const nWf = spec.splits.length * spec.preprocessing.length * spec.selection.length;
  const kept = spec.n_best * nWf;
  const maxD = spec.max_descriptors;
  const maxOk = Number.isInteger(maxD) && maxD >= 1 && maxD <= 10;
  const blocked = !outcomes.includes(spec.outcome) || !maxOk ||
                  unscaledClashes(catalog, spec).length > 0;

  if (outcomes.length === 0) return (
    <div className="card"><h2>This table has no measured outcome</h2>
      <p className="hint">Mark the column holding ee, yield or another measurement as
        a <b>label</b> on the Data step.</p></div>);

  return (
    <div className="card">
      <h2>What will be run</h2>
      <p className="hint">Default mode chooses these settings for you. Switch to
        Expert mode at the top to change any of them.</p>

      <p><b>Outcome:</b>{" "}
        {spec.outcome === "ddg"
          ? <>&Delta;&Delta;G&#8225;, derived from ee at <b>{tK ?? 298.15} K</b>
              {" "}<button className="link" type="button"
                onClick={() => setChangingT(!changingT)}>change</button></>
          : <>{outcomeLabel(spec.outcome)}{outcomes.includes("ee") ? "" :
              " - there is no ee column, so this label is modelled as it is"}</>}
      </p>
      {changingT && <DdgPrompt spec={{ ...spec, ddg_answered: false }}
        setSpec={(s) => { setSpec({ ...s, outcome: "ddg" }); setChangingT(false); }}
        session={session} setSession={setSession} setError={setError} />}

      <div className="row" style={{ margin: "14px 0", alignItems: "center" }}>
        <label className="field" style={{ margin: 0 }}>
          How many descriptors may a model use?</label>
        <input type="number" min={1} max={10} step={1} style={{ width: 70 }}
               value={maxD ?? ""}
               onChange={e => setSpec({ ...spec,
                 max_descriptors: e.target.value === "" ? null : Math.round(+e.target.value) })} />
        <span className="muted">Start with 2: a two-descriptor model is one you can
          read and argue with. Raise it if no model passes.</span>
      </div>
      {!maxOk && <div className="issue warning"><b>Enter a whole number from 1 to 10.</b></div>}

      <table className="grid summary">
        <tbody>
          <tr><td>Hold-out</td><td>{holdOutLabel(spec.test_size)},{" "}
            {spec.splits.map(k => labelOf(catalog.splits, k)).join(", ")}</td></tr>
          <tr><td>Train / validation</td><td>{proto
            ? (proto.loo ? `leave one out over ${proto.trainLigands} training ${rowNoun(session, 2)}`
               : `${proto.folds}-fold, averaged over ${proto.repeats} fold assignments`)
              + ` - ${proto.why}` : "decided from the number of molecules"}</td></tr>
          <tr><td>First pass</td><td>{spec.prefilter
            ? `near-constant descriptors, and near-duplicates above |r| ${spec.prefilter.max_correlation}, removed`
            : "off"}</td></tr>
          <tr><td>Preprocessing</td><td>{spec.preprocessing.map(k =>
            labelOf(catalog.preprocessing, k)).join(", ")}</td></tr>
          <tr><td>Descriptor selection</td><td>{spec.selection.map(k =>
            labelOf(catalog.selection, k)).join("; ")}</td></tr>
          <tr><td>Models</td><td>{spec.models.map(k =>
            labelOf(catalog.models, k)).join(", ")}</td></tr>
          <tr><td>Kept</td><td>the best {spec.n_best} of each of the {nWf} workflows
            (up to {kept}), ranked by cross-validated {String(spec.metric || "rmse").toUpperCase()}</td></tr>
          <tr><td>Checked</td><td>{spec.refine ? "descriptor swaps among near-duplicates; " : ""}
            every kept model against {spec.n_permutations} shuffled outcomes.
            The COBRA battery runs from a model&rsquo;s card when you want it.</td></tr>
        </tbody>
      </table>

      <div className="row" style={{ marginTop: 16 }}>
        <button className="primary" onClick={goNext} disabled={blocked}>
          Estimate the time</button>
      </div>
    </div>
  );
}

/* ----------------------------------------------------------- step 4: run --- */
function expandWorkflows(spec) {
  const out = [];
  for (const s of spec.splits)
    for (const p of spec.preprocessing)
      for (const f of spec.selection)
        out.push({ split: s,
                   // per-split settings, not a shared blank: leave_group_out
                   // cannot run without being told its column
                   split_params: s === "leave_group_out"
                     ? { ...(spec.leave_group_out || {}) } : {},
                   preprocessing: p,
                   selection: f,
                   // same trap as split_params: an empty object here meant the
                   // chemist's descriptor list never left the browser
                   selection_params: f === "manual"
                     ? { features: [...(spec.manual_features || [])] } : {} });
  return out;
}

function toRunSpec(spec, featureSets, drop, dropCols) {
  return {
    outcome: spec.outcome, feature_sets: featureSets, drop_incomplete: drop,
    drop_incomplete_columns: !!dropCols,
    workflows: expandWorkflows(spec), models: spec.models,
    cv_folds: spec.cv_folds, cv_repeats: null, seed: spec.seed,
    test_size: spec.test_size,
    n_best: spec.n_best,
    refine: spec.refine, validate: spec.validate,
    n_best_scope: spec.n_best_scope,
    prefilter: spec.prefilter || null,
    swap_source: spec.swap_source, refine_rounds: spec.refine_rounds,
    cobra: spec.cobra, cobra_cycles: spec.cobra_cycles,
    n_cobra: spec.n_cobra,
    n_validated: spec.n_validated, n_permutations: spec.n_permutations,
    thresholds: spec.thresholds, use_cache: spec.use_cache,
    max_descriptors: spec.max_descriptors ?? null,
    // The number the train/validation loop DECIDES by. R2 is reported whatever
    // this is; see the METRICS registry for what it does and does not change.
    metric: spec.metric || "rmse",
    // Which screen built these settings. Recorded in the manifest only.
    interface_mode: spec.interface_mode || "expert",
    // `descriptor_columns`, `identity_kind` and `file_sha256_16` are deliberately
    // NOT sent: `main._session_identity` fills them from the session, for the
    // same reason `project_name` is read there - they are facts about the upload,
    // and a client sending the wrong ones would model different numbers than the
    // Data step showed.
  };
}

function StepRun({ session, spec, featureSets, drop, dropCols, setError,
                  onFinished }) {
  const [est, setEst] = useState(null);
  const [busy, setBusy] = useState(false);
  const [runId, setRunId] = useState(null);
  const [prog, setProg] = useState(null);

  useEffect(() => {
    setBusy(true);
    post(`/api/sessions/${session.session_id}/estimate`,
         toRunSpec(spec, featureSets, drop, dropCols))
      .then(setEst).catch(e => setError(e.message)).finally(() => setBusy(false));
  }, []);

  useEffect(() => {
    if (!runId) return;
    const t = setInterval(async () => {
      try {
        const p = await api(`/api/runs/${runId}/progress`);
        setProg(p);
        if (p.status === "completed") { clearInterval(t); onFinished(runId); }
        if (p.status === "failed") {
          clearInterval(t);
          setError(p.run_error || p.message || "The run failed. See the terminal "
            + "and data/runs/" + runId + "/error.txt for the traceback.");
        }
      } catch (e) { /* transient: keep polling */ }
    }, 1200);
    return () => clearInterval(t);
  }, [runId]);

  const start = async () => {
    setError(null);
    try {
      const r = await post(`/api/sessions/${session.session_id}/run`,
                           toRunSpec(spec, featureSets, drop, dropCols));
      setRunId(r.run_id);
    } catch (e) { setError(e.message); }
  };

  return (
    <div className="card">
      <h2>Time required</h2>
      {busy && <p className="muted">Timing one fit of each model family on your data...</p>}
      {est && <>
        <div className="metrics">
          <div className="metric"><b>{est.estimated_human}</b><span>on this laptop</span></div>
          <div className="metric"><b>{est.n_fits.total.toLocaleString()}</b>
            <span>model fits</span></div>
          <div className="metric"><b>{est.dominant_stage}</b>
            <span>the longest stage</span></div>
          <div className="metric">
            <b>{est.n_molecules_used ?? est.n_ligands_used}</b>
            <span title={est.rows_exceed_molecules
              ? `Distinct ${rowNoun(session, 2)}. Your table has ${est.n_rows_used} rows for `
                + `them, and every split and fold moves one ${rowNoun(session, 1)}'s rows together.`
              : `Distinct ${rowNoun(session, 2)}.`}>
              {rowNoun(session, 2)} used{est.rows_exceed_molecules
                ? ` (${est.n_rows_used} rows)` : ""}</span></div>
          <div className="metric"><b>{est.n_descriptors}</b><span>descriptors</span></div>
        </div>
        <p className="hint">{est.advice}</p>
        {est.estimated_seconds > 60 && est.dominant_stage !== "model search" &&
          <div className="issue info">
            <b>Most of this time is {est.dominant_stage}, not fitting models.</b>
            <div className="fix">
              {est.n_fits.refinement > 0 && <>
                {est.n_fits.n_models_kept} model(s) are kept, and each is refined
                by trying up to{" "}
                {est.n_fits.swap_trials_per_model.toLocaleString()} descriptor
                swaps - one cross-validation each. Keeping fewer models, or
                turning refinement off, changes this run far more than dropping a
                model family does.{" "}</>}
              {est.n_fits.permutations > 0 && <>The permutation test redoes the
                whole descriptor search once per shuffled outcome:{" "}
                {est.n_fits.permutations.toLocaleString()} fits. Fewer
                permutations, or fewer models tested, is the dial there.{" "}</>}
              {est.breakdown.selection_s > 1 && <>Descriptor selection is{" "}
                {est.breakdown.selection_s}s of this: the bidirectional stepwise
                search scores thousands of candidate subsets by leave-one-out
                Q&sup2;, and it runs once per fold <i>and</i> once per
                y-randomisation permutation -{" "}
                {est.selection.calls.toLocaleString()} calls. Its cost grows with
                the square of the descriptor count, so the first pass on the
                Descriptors step is the effective dial.{" "}</>}
              {est.n_fits.cobra > 0 && <>The COBRA battery runs on{" "}
                {est.cobra.n_models} model(s) at{" "}
                {est.cobra.fits_per_model.toLocaleString()} fits each -{" "}
                {est.n_fits.cobra.toLocaleString()} in all, about{" "}
                {est.cobra.seconds_per_model < 90
                  ? `${est.cobra.seconds_per_model.toFixed(0)} s`
                  : `${(est.cobra.seconds_per_model / 60).toFixed(1)} min`}{" "}
                per model. Set <b>Models to characterise</b> to 0 and run it from
                the results table for the models you are actually comparing.</>}
            </div>
          </div>}
        {/* The battery on every kept model is the one setting here that can turn
            a minutes-long run into a days-long one, and the count is not obvious
            from the screen where it is set. Say so before the run, not after. */}
        {est.n_fits.cobra > 0 && est.breakdown.cobra_s > 600 &&
          <div className="issue warning">
            <b>The COBRA battery alone is about{" "}
              {est.breakdown.cobra_s < 3600
                ? `${(est.breakdown.cobra_s / 60).toFixed(0)} minutes`
                : `${(est.breakdown.cobra_s / 3600).toFixed(1)} hours`}{" "}
              of this estimate.</b>
            <div className="fix">It is set to characterise{" "}
              {est.cobra.n_models} kept model(s), and each one costs{" "}
              {est.cobra.fits_per_model.toLocaleString()} fits. That is worth
              paying for a handful of finalists and rarely worth paying for a whole
              leaderboard. Go back to <b>Workflows</b> and set <b>Models to
              characterise</b> to 0 or a small number; the battery can then be run
              per model from the results table, and the result is recorded in the
              run&rsquo;s manifest either way.</div>
          </div>}
        <details>
          <summary>Where the time goes</summary>
          <dl className="kv" style={{ marginTop: 8 }}>
            <dt>model search</dt>
            <dd>{est.breakdown.model_search_s}s
              ({est.n_fits.search.toLocaleString()} fits)</dd>
            <dt>descriptor swapping</dt>
            <dd>{est.breakdown.refinement_s}s
              ({est.n_fits.refinement.toLocaleString()} fits) -{" "}
              {est.n_fits.n_models_kept} kept model(s) x{" "}
              {est.n_fits.swap_trials_per_model.toLocaleString()} swaps x{" "}
              {est.n_fits.fits_per_cross_validation} fits per CV</dd>
            <dt>y-randomisation</dt>
            <dd>{est.breakdown.validation_s}s
              ({est.n_fits.permutations.toLocaleString()} fits)</dd>
            <dt>COBRA battery</dt>
            <dd>{est.breakdown.cobra_s}s
              ({est.n_fits.cobra.toLocaleString()} fits) -{" "}
              {est.cobra.n_models} model(s) x{" "}
              {est.cobra.fits_per_model.toLocaleString()} fits each</dd>
            {est.selection && est.selection.calls > 0 && <>
              <dt>descriptor selection</dt>
              <dd>{est.breakdown.selection_s}s
                ({est.selection.calls.toLocaleString()} calls -{" "}
                {est.selection.per_fold.toLocaleString()} for the folds,{" "}
                {est.selection.for_permutations.toLocaleString()} for the
                permutation test)
                {Object.entries(est.selection.seconds_per_call).map(([k, v]) =>
                  <div key={k} className="muted">{k}: {v}s per call on{" "}
                    {est.selection.measured_on_descriptors} descriptors</div>)}</dd>
            </>}
            <dt>train / validation</dt>
            <dd>{est.n_fits.leave_one_ligand_out
              ? `leave one out - ${est.n_fits.cv_folds} fits per model`
              : `${est.n_fits.cv_folds}-fold x ${est.n_fits.cv_repeats} assignment(s)` +
                ` = ${est.n_fits.fits_per_cross_validation} fits per model`}</dd>
            <dt>cores assumed</dt><dd>{est.assumed_parallelism} of {est.cpu_count}</dd>
            {Object.entries(est.seconds_per_fit).map(([k, v]) =>
              <React.Fragment key={k}><dt>{k}</dt><dd>{v}s per fit</dd></React.Fragment>)}
          </dl>
          <p className="muted">{est.note}</p>
        </details>
        {est.n_molecules_absent > 0 && <div className="issue warning">
          <b>{est.n_molecules_absent} molecule(s) are not in the database and are
            left out</b>
          <div className="fix">Request calculations for these, then re-run to
            include them: {est.absent_molecules.join(", ")}</div></div>}
        {est.n_molecules_dropped > 0 && <p className="muted">
          {est.n_molecules_dropped} molecule(s) left out for missing descriptors.</p>}
        {est.n_molecules_imputed > 0 && <p className="muted">
          {est.n_molecules_imputed} molecule(s) kept with median-filled descriptors,
          as you chose in step 2.</p>}
      </>}

      {!runId && <div className="row" style={{ marginTop: 14 }}>
        <button className="primary" onClick={start} disabled={!est}>Run it now</button>
      </div>}

      {runId && <div style={{ marginTop: 18 }}>
        <div className="spread" style={{ marginBottom: 6 }}>
          <b>{(prog && prog.message) || "Starting..."}</b>
          <span className="muted">{(prog && prog.percent) || 0}%</span>
        </div>
        <div className="bar"><div style={{ width: `${(prog && prog.percent) || 0}%` }} /></div>
        <p className="muted" style={{ marginTop: 8 }}>
          Run {runId} - stage: {(prog && prog.stage) || "queued"}. You can leave this page;
          the run continues and will appear under Library.
        </p>
      </div>}
    </div>
  );
}

/* ------------------------------------------------------- step 5: results --- */
function PlotBox({ runId, kind, candidateId, workflowId, caption }) {
  const q = new URLSearchParams({ kind });
  if (candidateId) q.set("candidate_id", candidateId);
  if (workflowId) q.set("workflow_id", workflowId);
  // A plot the run cannot draw - `refinement_trials` where no swap was ever
  // tried, for instance - answers with a 500, and the browser's broken-image
  // icon says nothing about why. Say which plot and that the model is fine.
  const [failed, setFailed] = useState(false);
  useEffect(() => setFailed(false), [runId, kind, candidateId, workflowId]);
  if (failed) return (
    <p className="hint" style={{ marginTop: 10 }}>
      No <b>{(PLOT_KINDS.find(p => p[0] === kind) || [, kind])[1]}</b> plot for
      this model - there was nothing for it to draw.</p>
  );
  return (
    <div style={{ marginTop: 10 }}>
      <img className="plot" alt={kind} onError={() => setFailed(true)}
           src={`/api/runs/${runId}/plot?${q.toString()}`} />
      {caption && <div className="muted" style={{ marginTop: 4 }}>{caption}</div>}
    </div>
  );
}

/* The COBRA battery. Kept as its own block because it answers a different
   question from everything above it: not "does this model describe the ligands I
   measured" but "would it have found the good ones". */
/* The twelve metrics of COBRA's radar. All twelve were always computed; the panel
   used to show five, which is why the other seven looked as though they had not
   been. `direction` is not decoration: half of these are better when smaller, and
   a reader scanning a column of numbers cannot tell which half. */
const COBRA_METRICS = [
  ["adjusted_r2", "adjusted R\u00b2 (fit)", "higher",
   "How much of the training variance the model describes, penalised for the number of descriptors. A fit statistic, not a prediction statistic."],
  ["q2_loo", "Q\u00b2 leave-one-out", "higher",
   "Every molecule (or reaction) predicted once by a model that never saw it. The standard small-dataset statistic, and grouped by the row key here so replicates cannot leak."],
  ["mae_fit", "MAE (fit)", "lower",
   "Mean absolute error on the training rows, in the units of the outcome."],
  ["mae_loo", "MAE leave-one-out", "lower",
   "The same error for rows held out one at a time. The gap between this and MAE (fit) is how much of the fit was memorisation."],
  ["mae_extrapolated", "MAE on the best few", "lower",
   "Error when the top rows by measured outcome are held out and predicted. The question a catalyst optimisation actually asks, and the one a random hold-out cannot."],
  ["scaled_r2_max", "chance, best shuffle", "lower",
   "The best R\u00b2 reached on a shuffled outcome, as a fraction of this model's own. Near 1 means the procedure would have found this fit in noise."],
  ["scaled_r2_mean", "chance, mean shuffle", "lower",
   "The same, averaged over every shuffle."],
  ["mad_bootstrap_predictions", "prediction wander", "lower",
   "How far a held-out row's prediction moves between bootstrap refits, in the units of the outcome."],
  ["mad_bootstrap_coefficients", "coefficient wander", "lower",
   "How far each fitted coefficient moves. Large here with small prediction wander means the descriptors are interchangeable and the equation is not a physical claim."],
  ["campaign_precision", "campaign precision", "higher",
   "Of the candidates this model would have told you to make, the fraction that were actually good. This is what a screening budget is spent on, and it is not monotone in R\u00b2."],
  ["campaign_recall", "campaign recall", "higher",
   "The fraction of the genuinely good candidates the model would have found at all."],
  ["campaign_accuracy", "campaign accuracy", "higher",
   "Every good/not-good call it made, right or wrong, over a simulated campaign."],
];

/* Which test each metric comes from, so an absent value can say why rather than
   showing a dash that reads as zero. */
const COBRA_SOURCE = {
  adjusted_r2: "fit", mae_fit: "fit",
  q2_loo: "leave_one_out", mae_loo: "leave_one_out",
  mae_extrapolated: "extrapolate",
  scaled_r2_max: "y_scrambling", scaled_r2_mean: "y_scrambling",
  mad_bootstrap_predictions: "bootstrap", mad_bootstrap_coefficients: "bootstrap",
  campaign_precision: "optimisation_cycles",
  campaign_recall: "optimisation_cycles",
  campaign_accuracy: "optimisation_cycles",
};

function CobraPanel({ c, runId, candidateId }) {
  const e = c.extrapolate || {};
  const o = c.optimisation_cycles || {};
  const b = c.bootstrap || {};
  const ys = c.y_scrambling || {};
  const l = c.leave_one_out || {};
  const pcs = c.pcs || {};
  // Hidden behind a toggle on screen; always drawn on paper, where there is no
  // toggle to press and the twelve metrics are the point of the section.
  const [radar_, setRadar] = useState(false);
  const printing = useContext(PrintContext);
  const radar = radar_ || printing;
  const n_have = COBRA_METRICS.filter(([k]) =>
    pcs[k] !== null && pcs[k] !== undefined).length;

  return (
    <>
      <h3>COBRA battery</h3>
      <p className="muted">Cao &amp; Cavallo, <i>Cell Rep. Phys. Sci.</i> 2024, 5,
        102348. Reimplemented against this project&rsquo;s estimators - see
        backend/cobra.py.
        {c.ran_on === "demand" && " Run on demand after this run finished, and "
          + "appended to the run's manifest."}</p>

      <h4 style={{ margin: "14px 0 6px" }}>All twelve metrics
        {" "}<span className="muted" style={{ fontWeight: 400 }}>
          ({n_have} available)</span></h4>
      <div className="scroll">
        <table className="grid">
          <thead><tr><th>metric</th><th>value</th><th>better when</th>
            <th>what it means</th></tr></thead>
          <tbody>
            {COBRA_METRICS.map(([key, label, better, meaning]) => {
              const v = pcs[key];
              const src = c[COBRA_SOURCE[key]] || {};
              return (
                <tr key={key}>
                  <td>{label}</td>
                  <td>{v === null || v === undefined
                    ? <span className="muted" title={src.note || ""}>
                        {src.note ? "not run" : "-"}</span>
                    : <b>{num(v, 3)}</b>}</td>
                  <td className="muted">{better}</td>
                  <td className="muted" style={{ maxWidth: 420 }}>
                    {v === null || v === undefined
                      ? (src.note || meaning) : meaning}</td>
                </tr>);
            })}
          </tbody>
        </table>
      </div>

      {runId && candidateId && <div className="row noprint" style={{ marginTop: 10 }}>
        <button className="ghost" onClick={() => setRadar(!radar_)}>
          {radar_ ? "Hide the radar" : "Show COBRA's radar"}</button>
      </div>}
      {radar && runId && candidateId && <>
        <PlotBox runId={runId} kind="cobra_radar" candidateId={candidateId} />
        <Info><p className="hint">The twelve metrics are not on one scale - R&sup2; values
          live in [0, 1], MAE and the bootstrap spreads are in kcal/mol or percent,
          and the scaled-R&sup2; null is a fraction where <i>low</i> is good - so a
          radar has to normalise, and a normalisation nobody states is a picture
          that cannot be read. The rule: R&sup2;-like values are clipped to [0, 1];
          errors and spreads become 1 &minus; value/(range of the outcome); the
          chance metrics become 1 &minus; value. So <b>outward is better on every
          axis</b>, and the raw numbers stay in the table above.</p></Info>
      </>}

      {/* Two shuffling tests sit on this page and they do not measure the same
          thing. Saying which is which is the difference between a reader trusting
          the right number and averaging two incomparable ones. */}
      {ys.n_cycles > 0 && <div className="issue info">
        <b>What this scrambling measures{ys.selection_redone_each_cycle
          ? "" : ": this model, not the search that found it"}.</b>
        <div className="fix">The outcome is shuffled and the descriptor matrix left
          untouched - row <i>i</i> keeps its descriptors and is given some other
          row&rsquo;s measured value - so whatever R&sup2; is still reached comes
          from noise alone.{" "}
          {ys.selection_redone_each_cycle
            ? "The descriptor selection is redone on every shuffle, so this tests "
              + "the whole procedure."
            : <>The descriptors are held <b>fixed</b> at the ones this model ended
                up with, so this tests the model. The <i>p</i> vs chance figure
                above it is the other test: it redoes the whole descriptor search
                on every shuffled outcome, and is the one to read when asking
                whether the search itself found something real.</>}</div>
      </div>}

      {ys.scaled_r2_max > 0.5 && <div className="issue warning">
        <b>Chance got {(ys.scaled_r2_max * 100).toFixed(0)}% of the way to this fit.</b>
        <div className="fix">The best of {ys.n_cycles} shuffled outcomes reached R&sup2;{" "}
          {num(ys.null_max, 3)} against this model&rsquo;s {num(ys.observed_r2, 3)}.
          {ys.shuffle_pearson_max > 0.5 && ` One shuffle also happened to correlate ` +
            `${num(ys.shuffle_pearson_max, 2)} with the real outcome, which is what ` +
            `${ys.n_cycles} draws from ${c.n_rows} values will do - that draw is not ` +
            `evidence of anything.`}</div>
      </div>}

      {e.n_held_out > 0 && <div className={`issue ${e.mean_shortfall > 0 ? "warning" : "info"}`}>
        <b>Predicting the best {e.n_held_out} it never saw: MAE {num(e.mae, 2)}.</b>
        <div className="fix">
          Trained on the range [{num(e.training_range && e.training_range[0], 1)},{" "}
          {num(e.training_range && e.training_range[1], 1)}], asked for rows measured at{" "}
          {(e.measured || []).map(v => num(v, 1)).join(", ")}, predicted{" "}
          {(e.predicted || []).map(v => num(v, 1)).join(", ")}.
          {" "}{e.n_placed_outside_training_range} of {e.n_held_out} were placed above
          everything in the training set.
          {e.mean_shortfall > 0 && " " + e.note}
          {" "}This is the test a random hold-out cannot do, and the one that decides
          whether the model can point at something better than you already have.
        </div>
      </div>}

      {o.n_decisions > 0 && <div className="issue info">
        <b>Simulated campaign: precision {num(o.precision, 2)}, recall{" "}
          {num(o.recall, 2)}, accuracy {num(o.accuracy, 2)} over {o.n_decisions} calls.</b>
        <div className="fix">Of the candidates this model would have told you to make,{" "}
          {o.precision === null ? "it never recommended one"
            : `${(o.precision * 100).toFixed(0)}% were actually good`} - against a base
          rate of {(o.base_rate_good * 100).toFixed(0)}% if you had picked at random.
          Recall {num(o.recall, 2)} is the share of the good candidates it would have
          found at all. {o.note}</div>
      </div>}

      {b.mad_predictions !== null && b.mad_predictions !== undefined &&
        <div className="issue info">
          <b>Bootstrap stability over {b.n_cycles} refits, {b.n_ligands_out_per_cycle}{" "}
            held out each time.</b>
          <div className="fix">A held-out prediction wanders by{" "}
            {num(b.mad_predictions, 2)} on average -{" "}
            {b.mad_predictions_as_fraction_of_range === null ? "" :
              `${(b.mad_predictions_as_fraction_of_range * 100).toFixed(1)}% of the ` +
              `${num(b.outcome_range, 1)} range of the data. `}
            {b.mad_coefficients !== null && b.mad_coefficients !== undefined &&
              `Coefficients wander by ${num(b.mad_coefficients, 2)}; large swings mean ` +
              `the descriptors are interchangeable and the equation should not be read ` +
              `as a physical claim, however good its R2.`}</div>
        </div>}
    </>
  );
}

/* Running the battery after the fact, for the models you are actually choosing
   between. Synchronous on purpose: it takes seconds to a couple of minutes, and a
   background job for something this short would need its own progress plumbing
   for no gain. The cycle count is exposed because it is the whole cost. */
function CobraOnDemand({ runId, model, setError, compact }) {
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState(null);
  const [cycles, setCycles] = useState(200);

  const go = async () => {
    setBusy(true); setError && setError(null);
    try {
      setDone(await post(`/api/runs/${runId}/cobra`,
        { candidate_id: model.candidate_id, cycles }));
    } catch (e) { setError ? setError(e.message) : alert(e.message); }
    finally { setBusy(false); }
  };

  if (done) return <CobraPanel c={done} runId={runId}
                               candidateId={model.candidate_id} />;
  if (compact) return (
    <button type="button" className="link" disabled={busy} onClick={go}>
      {busy ? "running..." : "run COBRA"}</button>);

  return (
    <>
      <h3>COBRA battery</h3>
      <div className="issue info">
        <b>Not run for this model.</b>
        <div className="fix">
          <p style={{ margin: "0 0 8px" }}>The battery answers what nothing else
            here does: whether the model can point <i>above</i> its own training
            range, and whether a screening campaign driven by it would spend the
            budget well. It costs over a thousand fits, which is why it is not
            always run for every kept model - but it is worth paying for a model
            you are seriously considering. The result is written into this
            run&rsquo;s results and appended to its manifest, exactly as if it had
            run during the run.</p>
          <div className="row">
            <button className="primary" disabled={busy} onClick={go}>
              {busy ? "Running the battery..." : "Run it for this model"}</button>
            <div>
              <label className="field">Cycles</label>
              <input type="number" min="20" max="1000" style={{ width: 90 }}
                value={cycles} onChange={e => setCycles(+e.target.value)} />
            </div>
            <span className="muted">200 is COBRA&rsquo;s own default; fewer makes
              the chance and bootstrap spreads coarser.</span>
          </div>
        </div>
      </div>
    </>
  );
}

/* What the inner loop actually did. Shown once at the top of the results rather
   than per model, because it is a property of the run. */
function CrossValidationNote({ res }) {
  const cv = res.cross_validation;
  if (!cv) return null;
  // The folds that RAN, not the count chosen from the whole dataset. `choose_cv`
  // is asked about every ligand in the table; `cv_folds` then clamps to the
  // ligands left after the hold-out, so a 17-ligand dataset with 3 held out ran
  // 14 folds while this banner said 17.
  const ran = cv.folds_that_ran || [];
  const one = ran.length === 1 ? ran[0] : null;
  const shown = one !== null ? one : cv.folds;
  const g = res.grouping || {};
  return (
    <div className="issue info">
      <b>Train / validation: {cv.leave_one_ligand_out
        ? `leave one out (${shown} folds)`
        : `${shown}-fold` + (cv.repeats > 1
            ? `, averaged over ${cv.repeats} fold assignments` : "")}
        {ran.length > 1 ? ` (${ran.join(" and ")} folds, by workflow)` : ""}.</b>
      <div className="fix">{cv.reason}
        {ran.length > 0 && (one === null || one !== cv.folds) &&
          ` The ${cv.folds} folds were counted from the ${g.n_ligands} ${resNoun(res, g.n_ligands)} in
            the table; each workflow trains on fewer once its hold-out is taken, so
            the inner loop ran ${ran.join(" and ")} folds.`}
        {" "}The protocol was chosen once from the dataset size and not tuned -
        picking the split that scores best is how an optimistic number is made, so
        it is deliberately not an option.</div>
      {g.rows_exceed_ligands && <div className="fix" style={{ marginTop: 6 }}>
        <b>{g.n_rows} rows for {g.n_ligands} {resNoun(res, g.n_ligands)}</b> - replicates were kept, so
        grouping is load-bearing here rather than a formality: every split and
        every fold moves one key&rsquo;s rows together, and
        {g.inner_cv_grouped_by_ligand
          ? " the inner folds are confirmed grouped."
          : " the inner folds are NOT grouped, which makes this score optimistic."}
      </div>}
    </div>
  );
}

/* How correlated the descriptors of ONE model are with each other. Two questions,
   and the second is why this is a table and not only the heat map that was already
   available behind a dropdown:
     - pairwise R2, against the 0.5 intra-model limit the stepwise search enforces
     - VIF, which catches one descriptor predicted by the others *together* - a
       failure no pairwise number can show, and exactly when the coefficients must
       not be read as separate physical effects. */
/* Settle an "untested" model after the run. `n_validated` tests only the first
   few, and "untested" is deliberately ranked below "pass" - nobody testing it is
   not the same as it passing. A p-value changes the verdict and therefore the
   ranking of every row, so this asks the parent to reload rather than patching
   one cell the way the COBRA button can. */
function ValidateOnDemand({ res, runId, model, setError, onRefresh, onMoved,
                           compact }) {
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState(null);
  const cv = res.cross_validation || {};
  const perms = (res.spec || {}).n_permutations || 50;
  const fits = perms * (cv.folds || 5) * (cv.repeats || 1);

  const go = async () => {
    setBusy(true); setError && setError(null);
    try {
      const r = await post(`/api/runs/${runId}/validate`,
        { candidate_id: model.candidate_id, n_permutations: perms });
      setDone(r);
      // A p-value changes the verdict, and rank is verdict-first, so this row
      // usually MOVES - a tested #1 that comes back "fail" is re-inserted at the
      // bottom. Silently reordering under the cursor reads as "nothing happened",
      // because the slot the user was watching now holds a different model whose
      // cell still says "test it". Tell the parent where it went.
      onMoved && onMoved({
        candidateId: model.candidate_id,
        from: model.rank,
        to: r.rank,
        verdict: (r.validity || {}).verdict,
        pValue: (r.y_randomisation || {}).p_value,
      });
      // Await the refetch, so `busy` does not clear while the table is still the
      // old one.
      if (onRefresh) await onRefresh();
    } catch (e) { setError ? setError(e.message) : alert(e.message); }
    finally { setBusy(false); }
  };

  if (done) {
    const p = done.y_randomisation.p_value;
    // "ran, and still cannot be scored" is a different fact from "not run", and
    // the verdict stays `untested` in that case - say so, or the button invites
    // being clicked forever.
    if (p === null || p === undefined) return (
      <div className="issue warning">
        <b>The test ran and could not be scored.</b>
        <div className="fix">{done.y_randomisation.note} Nothing is claimed from an
          empty null distribution, so the verdict stays
          <b> untested</b>.</div>
      </div>);
    return <span title={`${done.y_randomisation.n_permutations} permutations, `
      + `searching ${done.y_randomisation.n_columns_searched} descriptors`}>
      {num(p, 3)}{" "}
      <span className={`tag ${done.validity.verdict}`}>{done.validity.verdict}</span>
    </span>;
  }
  if (compact) return (
    <button type="button" className="link" disabled={busy} onClick={go}
      title={`Runs the permutation test for this model now: ${perms} shuffles, `
        + `about ${fits.toLocaleString()} model fits. The whole descriptor search `
        + `is redone on each shuffle, which is what makes it expensive and what `
        + `makes it a test of the search rather than of one fitted model.`}>
      {busy ? "testing..." : "test it"}</button>);

  return (
    <>
      <h3>Test against chance</h3>
      <div className="issue info">
        <b>Not tested for this model.</b>
        <div className="fix">
          <p style={{ margin: "0 0 8px" }}>Only the best
            {" "}{(res.validation_scope || {}).n_requested ?? "few"} kept models get
            the permutation test during a run, because it redoes the whole
            descriptor search on every shuffle &mdash; about
            {" "}{fits.toLocaleString()} model fits at {perms} permutations. Until
            it has run, this model&rsquo;s verdict is <b>untested</b>, which is
            ranked below <b>pass</b> on purpose: nobody having tested it is not the
            same as it having passed. Running it can move this model up or down the
            table, so the whole ranking is recomputed.</p>
          <button type="button" className="primary" disabled={busy} onClick={go}>
            {busy ? "Running the permutation test..." : "Test this model now"}</button>
        </div>
      </div>
    </>
  );
}

function CollinearityPanel({ runId, model }) {
  const [data, setData] = useState(null);
  const [err, setErr] = useState(null);

  useEffect(() => {
    let dead = false;
    setData(null); setErr(null);
    api(`/api/runs/${runId}/collinearity?candidate_id=${model.candidate_id}`)
      .then(d => { if (!dead) setData(d); })
      .catch(e => { if (!dead) setErr(e.message); });
    return () => { dead = true; };
  }, [runId, model.candidate_id]);

  if (err) return (
    <><h3>Descriptor correlation</h3>
      <div className="issue warning"><b>{err}</b></div></>);
  if (!data) return (
    <><h3>Descriptor correlation</h3>
      <p className="muted">Checking&hellip;</p></>);

  const tone = data.verdict === "ok" ? "info" : "warning";
  const short = (c) => c.split("::").pop();
  return (
    <>
      <h3>Descriptor correlation</h3>
      <div className={`issue ${tone}`}>
        <b>{data.verdict === "ok" ? "The descriptors carry distinct information."
          : data.verdict === "inflated"
            ? "No pair is correlated, but one descriptor is explained by the others."
            : "These descriptors overlap."}</b>
        <div className="fix">{data.summary}</div>
      </div>
      <div className="metrics">
        <div className="metric"><b>{num(data.worst_pair_r2, 2)}</b>
          <span title={"The largest pairwise R2 among this model's descriptors. "
            + "The bidirectional stepwise search refuses any model with a pair "
            + `above ${data.pairwise_limit_r2}, so that is the limit used here `
            + "rather than a new one."}>
            worst pair R&sup2; (limit {data.pairwise_limit_r2})</span></div>
        <div className="metric"><b>{num(data.max_vif, 1)}</b>
          <span title={"Variance inflation factor: 1/(1 - R2) from regressing one "
            + `descriptor on all the others. Above ${data.vif_warn} the `
            + "coefficients start to trade off against each other; above "
            + `${data.vif_severe} they are not separately meaningful. This is the `
            + "only number here that can see a descriptor explained by several "
            + "others at once."}>largest VIF</span></div>
        <div className="metric"><b>{data.n_rows}</b>
          <span>training rows it was measured on</span></div>
      </div>
      {data.vif.length > 1 && <div className="scroll" style={{ marginTop: 8 }}>
        <table className="grid">
          <thead><tr>
            <th>descriptor</th><th>VIF</th><th>most correlated partner</th>
            <th>that pair&rsquo;s R&sup2;</th>
          </tr></thead>
          <tbody>
            {data.vif.map(v => {
              const partner = data.pairs.find(
                p => p.a === v.descriptor || p.b === v.descriptor);
              return (
                <tr key={v.descriptor}>
                  <td className="wrap">{short(v.descriptor)}</td>
                  <td>{num(v.vif, 1)}{v.over_warn ? " \u26a0" : ""}</td>
                  <td className="wrap">{partner
                    ? short(partner.a === v.descriptor ? partner.b : partner.a)
                    : "-"}</td>
                  <td>{partner ? num(partner.r2, 2) : "-"}</td>
                </tr>);
            })}
          </tbody>
        </table>
      </div>}
      <p className="muted">Measured on {data.fitted_on}. Pearson r is unchanged by
        the scaling, but pooling the held-out rows in &mdash; which the heat map
        used to do &mdash; is a different measurement.</p>
    </>
  );
}

/* What else could have stood in each descriptor's place.

   The question a chemist asks of a finished model, and the one the card could not
   answer: the near-duplicates preprocessing pruned are invisible here although
   they are often the easier property to measure. Listing them is free - it is a
   correlation over the training rows - so that happens on open; scoring the swaps
   costs one cross-validation each, so that is a second, counted click. */
function AlternativesPanel({ runId, model, setError, onRefresh }) {
  const [open, setOpen] = useState(false);
  const [data, setData] = useState(null);
  const [err, setErr] = useState(null);
  const [busy, setBusy] = useState(false);
  const [minR, setMinR] = useState(0.8);
  const [maxN, setMaxN] = useState(10);
  // The combination: {descriptor being replaced -> the one replacing it}. The
  // one-at-a-time table cannot say whether two swaps are worth having together,
  // so the chemist builds the set and it is fitted as one model.
  const [picks, setPicks] = useState({});
  const [combo, setCombo] = useState(null);
  const [adopted, setAdopted] = useState(null);

  const load = (score) => {
    setBusy(true); setErr(null);
    api(`/api/runs/${runId}/alternatives?candidate_id=${model.candidate_id}`
      + `&min_r=${minR}&max_candidates=${maxN}&score=${score ? "true" : "false"}`)
      .then(d => setData(d))
      .catch(e => setErr(e.message))
      .then(() => setBusy(false));
  };

  useEffect(() => {
    setData(null); setOpen(false); setErr(null);
    setPicks({}); setCombo(null); setAdopted(null);
  }, [runId, model.candidate_id]);

  // A pick is only as good as the listing it came from: widening |r| or
  // rescoring can remove the descriptor that was chosen, and a stale pick would
  // be sent to a backend that correctly refuses it.
  const choose = (out, into) => {
    setCombo(null); setAdopted(null);
    setPicks(p => {
      const next = { ...p };
      if (into) next[out] = into; else delete next[out];
      return next;
    });
  };
  const nPicked = Object.keys(picks).length;

  const testCombo = () => {
    setBusy(true); setErr(null); setAdopted(null);
    post(`/api/runs/${runId}/alternatives/combination`,
      { candidate_id: model.candidate_id, replacements: picks })
      .then(d => setCombo(d))
      .catch(e => setErr(e.message))
      .then(() => setBusy(false));
  };

  const adopt = () => {
    setBusy(true); setErr(null);
    post(`/api/runs/${runId}/alternatives/adopt`,
      { candidate_id: model.candidate_id, replacements: picks,
        n_combinations_scored: (data && data.n_scored) || null })
      .then(async d => { setAdopted(d); if (onRefresh) await onRefresh(); })
      .catch(e => setErr(e.message))
      .then(() => setBusy(false));
  };

  if (!open) return (
    <>
      <h3>Alternative descriptors</h3>
      <button type="button" onClick={() => { setOpen(true); load(false); }}>
        Find descriptors correlated with these</button>
      <p className="hint">The near-duplicates this run pruned, and anything else
        measuring much the same thing - with the model you would have if you
        swapped one in.</p>
    </>
  );

  const short = (c) => c.split("::").pop();
  const metric = (data && data.metric) || "rmse";
  const lower = data ? data.lower_is_better : true;

  return (
    <>
      <Info title="Alternative descriptors" level="h3"
        lead={data ? `${data.n_candidates_total} alternative(s) for `
          + `${data.descriptors.length} descriptor(s), correlated at |r| >= `
          + `${data.min_r} over ${data.n_train_rows} training rows.` : null}>
        <p>Preprocessing keeps one of each pair of near-duplicate descriptors and
          discards the other, so the discarded one never reaches the model card -
          although it measures the same property and is often the one you can
          measure or compute more easily. This lists them, plus any other
          descriptor in the run's pool correlated with one the model chose, and
          scores the model you would have with each put in its place.</p>
        <p>Correlation is measured on the training rows of the matrix this model
          was fitted on, so the held-out outcome has no influence on what is
          offered. Marked rows are <b>pruned twins</b>: descriptors this run threw
          away specifically because they duplicated the one they would replace.
          The rest survived pruning in their own right.</p>
        <p><b>Nothing here is adopted.</b> Scoring twenty swaps and reading the
          best one is a search, and its maximum is biased upward in exactly the
          way <i>refinement</i>'s optimised score is. A swap worth having should be
          re-run as a model of its own and judged on the hold-out and the
          permutation test.</p>
      </Info>

      <div className="row" style={{ gap: 12, alignItems: "flex-end" }}>
        <label>|r| at least
          <input type="number" min="0" max="1" step="0.05" value={minR}
            onChange={e => setMinR(e.target.value)} style={{ width: 80 }} /></label>
        <label>at most, per descriptor
          <input type="number" min="1" max="100" step="1" value={maxN}
            onChange={e => setMaxN(e.target.value)} style={{ width: 80 }} /></label>
        <button type="button" disabled={busy} onClick={() => load(false)}>
          {busy ? "Working…" : "List"}</button>
        <button type="button" disabled={busy || !data || !data.n_candidates_total}
          onClick={() => load(true)}>
          {data && data.n_candidates_total
            ? `Score these ${data.n_candidates_total} swap(s)` : "Score"}</button>
      </div>

      {err && <div className="issue warning"><b>{err}</b></div>}
      {busy && <p className="muted">Working&hellip;</p>}
      {data && data.note && <p className="hint">{data.note}</p>}

      {data && data.scored && <div className="metrics">
        <div className="metric"><b>{num(data.current[`cv_${metric}`], 3)}</b>
          <span>cross-validated {metric.toUpperCase()} as it stands</span></div>
        <div className="metric"><b>{data.n_better_beyond_noise}</b>
          <span title={data.min_gain_reason}>swap(s) better by more than the
            criterion&rsquo;s own noise ({num(data.min_gain_required, 3)})</span></div>
        <div className="metric"><b>{data.n_better} of {data.n_scored}</b>
          <span>better at all</span></div>
      </div>}

      {data && data.descriptors.map(d => (
        <div key={d.descriptor} style={{ marginTop: 12 }}>
          <h4 className="with-info">In place of {short(d.descriptor)}{" "}
            <SpreadBadge spread={d.spread} /></h4>
          <p className="hint">{d.n_correlated} descriptor(s) correlate at |r| &ge;{" "}
            {data.min_r}, {d.n_pruned_twins} of them pruned as its twin.
            {d.omitted_note ? ` ${d.omitted_note}` : ""}</p>
          {d.spread && d.spread.verdict !== "unavailable" &&
            <p className="hint">{d.spread.note}</p>}
          {!d.candidates.length && <p className="muted">Nothing is measuring the
            same thing as this descriptor, so there is no reading of it to
            substitute.</p>}
          {d.candidates.length > 0 && <label style={{ display: "block", marginBottom: 6 }}>
            Put in its place:{" "}
            <select value={picks[d.descriptor] || ""}
                    onChange={e => choose(d.descriptor, e.target.value)}>
              <option value="">keep {short(d.descriptor)}</option>
              {d.candidates.filter(c => !c.error).map(c =>
                <option key={c.descriptor} value={c.descriptor}>
                  {c.label} (r {num(c.r, 2)}
                  {c.delta === null || c.delta === undefined ? ""
                    : `, ${c.delta > 0 ? "+" : ""}${c.delta.toFixed(3)} alone`})
                </option>)}
            </select>
          </label>}
          {d.candidates.length > 0 && <div className="scroll">
            <table className="grid">
              <thead><tr>
                <th>alternative</th><th>r</th><th>source</th><th>conformers</th>
                {data.scored && <><th>CV {metric.toUpperCase()}</th>
                  <th>change</th><th>hold-out R&sup2;</th></>}
              </tr></thead>
              <tbody>
                {d.candidates.map(c => (
                  <tr key={c.descriptor}>
                    <td className="wrap">{c.label}</td>
                    <td>{num(c.r, 3)}</td>
                    <td>{c.pruned_twin ? "pruned as its twin"
                      : c.pruned_twin_of_another ? "pruned, as another's twin"
                        : "kept, correlated"}</td>
                    <td><SpreadBadge spread={c.spread} /></td>
                    {data.scored && <>
                      <td>{c.error ? "-" : num(c[`cv_${metric}`], 3)}</td>
                      <td>{c.error ? c.error : c.delta === null
                        || c.delta === undefined ? "-"
                        : `${c.delta > 0 ? "better" : c.delta < 0 ? "worse" : "same"}`
                        + ` by ${Math.abs(c.delta).toFixed(3)}`
                        + (c.delta_beyond_noise ? "" : " (within noise)")}</td>
                      <td>{num(c.test_r2, 2)}</td>
                    </>}
                  </tr>))}
              </tbody>
            </table>
          </div>}
        </div>))}

      {data && data.n_candidates_total > 0 && <div className="card"
           style={{ marginTop: 14, background: "#fff" }}>
        <Info title="Replace several at once" level="h4"
          lead={nPicked
            ? `${nPicked} replacement(s) chosen. Fit them together to see what `
              + `the combination is worth.`
            : "Choose a replacement above for one or more descriptors, then fit "
              + "them together."}>
          <p>The tables above move <b>one</b> descriptor at a time, which cannot
            answer &ldquo;are these two better together&rdquo;. Two swaps that each
            look neutral can be worth having jointly, and two that each look like
            gains can be measuring the same thing twice - only fitting the
            combination tells you which, and the panel shows each swap&rsquo;s
            value alone beside the joint one so the difference is visible.</p>
          <p><b>Adding it to the results re-runs it as a model of its own.</b>
            It is cross-validated on this run&rsquo;s folds, seed and repeats with
            the descriptors fixed, given its own permutation test, assessed and
            re-ranked with everything else - not a table cell promoted onto the
            leaderboard.</p>
          <p>What that cannot undo: you chose these descriptors by reading
            cross-validated scores, so the new model&rsquo;s own CV figure is
            post-selection and carries the same winner&rsquo;s curse a refined
            model&rsquo;s does. The permutation test holds the descriptors fixed,
            which is the right null for a model stated in advance and is not a
            test of the choosing. And if you picked by the <i>hold-out</i> column,
            the hold-out has informed the choice and is no longer an independent
            check of it.</p>
        </Info>

        <div className="row" style={{ gap: 12, alignItems: "flex-end" }}>
          <button type="button" disabled={busy || !nPicked} onClick={testCombo}>
            {busy ? "Working\u2026" : `Fit these ${nPicked || ""} together`.trim()}</button>
          <button type="button" disabled={busy || !nPicked || !combo}
                  onClick={adopt}>Add it to the results</button>
          {nPicked > 0 && <button type="button" className="link"
            onClick={() => { setPicks({}); setCombo(null); setAdopted(null); }}>
            clear</button>}
        </div>

        {nPicked > 0 && <ul className="muted" style={{ marginTop: 6 }}>
          {Object.entries(picks).map(([out, into]) =>
            <li key={out}>{short(out)} &rarr; <b>{short(into)}</b></li>)}
        </ul>}

        {combo && <>
          <div className="metrics">
            <div className="metric"><b>{num(combo.current[`cv_${metric}`], 3)}</b>
              <span>CV {metric.toUpperCase()} as it stands</span></div>
            <div className="metric"><b>{num(combo.proposed[`cv_${metric}`], 3)}</b>
              <span>with {combo.n_replaced} replaced</span></div>
            <div className="metric">
              <b>{combo.delta === null ? "-"
                : `${combo.delta > 0 ? "better" : combo.delta < 0 ? "worse" : "same"}`
                  + ` by ${Math.abs(combo.delta).toFixed(3)}`}</b>
              <span title={combo.min_gain_reason}>{combo.delta_beyond_noise
                ? "beyond the criterion's own noise"
                : `within the criterion's own noise (${num(combo.min_gain_required, 3)})`}</span></div>
            <div className="metric"><b>{num(combo.proposed.test_r2, 2)}</b>
              <span>hold-out R&sup2; (was {num(combo.current.test_r2, 2)})</span></div>
          </div>
          <table className="grid">
            <thead><tr><th>replaced</th><th>by</th>
              <th>worth alone</th><th>worth together</th></tr></thead>
            <tbody>
              {combo.replacements.map((r, i) =>
                <tr key={r.out}>
                  <td className="wrap">{r.out_label}</td>
                  <td className="wrap">{r.in_label}</td>
                  <td>{r.delta_alone === null || r.delta_alone === undefined ? "-"
                    : `${r.delta_alone > 0 ? "+" : ""}${r.delta_alone.toFixed(3)}`}</td>
                  {i === 0 && <td rowSpan={combo.replacements.length}>
                    {combo.delta === null ? "-"
                      : `${combo.delta > 0 ? "+" : ""}${combo.delta.toFixed(3)}`}</td>}
                </tr>)}
            </tbody>
          </table>
          <p className="muted">{combo.caveat}</p>
        </>}

        {adopted && <div className="issue info">
          <b>Added as model #{adopted.rank} of {adopted.n_models}</b>
          <div className="fix">Verdict{" "}
            <b>{(adopted.model.validity || {}).verdict}</b>, CV R&sup2;{" "}
            {num(adopted.model.cv_r2, 3)}, hold-out R&sup2;{" "}
            {num(adopted.model.test_r2, 2)}, p ={" "}
            {num((adopted.model.y_randomisation || {}).p_value, 4)} against a null
            that held these descriptors fixed. It is marked on the leaderboard as
            hand-picked after the run.</div>
        </div>}
      </div>}

      {data && data.scored && <p className="muted">{data.caveat}</p>}
      {data && !data.scored && data.n_candidates_total > 0 &&
        <p className="muted">Listed only. Scoring fits the model {data.n_candidates_total}{" "}
          more time(s), on the same folds as the leaderboard.</p>}
    </>
  );
}

/* Short names for a saved model, the way a chemist would abbreviate them on a
   slide. Kept here rather than in the registry labels because these are for a
   filename: "MVLR" not "Multivariate linear regression (MVLR)". */
const MODEL_ABBREV = {
  ols: "MVLR", ridge: "RR", lasso: "LASSO", elasticnet: "EN", pls: "PLS",
  random_forest: "RF", gradient_boosting: "GB", gaussian_process: "GP",
  svr: "SVR", knn: "kNN",
};
// ASCII for the outcome, because this becomes a folder name: `outcomeShort` gives
// the typographically right "\u0394\u0394G\u2021", which the slug would strip to nothing.
const OUTCOME_ABBREV = { ddg: "ddG", ee: "ee", yield: "yield" };
const SELECTION_ABBREV = {
  none: "all", correlation_top_k: "topk", forward_bic: "fBIC", lasso: "LASSOsel",
  random_forest: "RFimp", mutual_info: "MI",
  stepwise_bidirectional: "stepwise", manual: "manual",
};
const SPLIT_ABBREV = {
  random: "rand", y_equidistant: "yeq", stratified_outcome: "binned",
  scaffold: "scaf", cluster: "clust", leave_group_out: "LGO",
  all_train: "notest", kennard_stone: "KS",
};

/* A default name that identifies the model without being opened: the dataset, the
   model family, the descriptor selection, and whatever else actually distinguishes
   it from its neighbours in the table. Hyperparameters are in there because they
   are the field that made near-duplicates look identical, and the descriptor count
   because two runs of one configuration usually differ by nothing else. */
function defaultModelName(res, model) {
  const wf = (res.workflows || []).find(
    w => w.workflow_id === model.workflow_id) || {};
  const spec = wf.spec || {};
  const project = (res.spec || {}).project_name
    || ((res.dataset || {}).source_name) || "";
  const parts = [
    slugPart(project) || "run",
    OUTCOME_ABBREV[res.outcome] || res.outcome,
    MODEL_ABBREV[model.model] || model.model,
    // A model adopted from the alternatives table did not run its workflow's
    // selector - its descriptors were given - so naming it `fBIC` would put a
    // claim about how it was built into a filename.
    model.adopted_swap
      ? SELECTION_ABBREV.manual
      : SELECTION_ABBREV[spec.selection] || spec.selection || "",
    `${model.n_features}d`,
  ];
  // What distinguishes it from a near-twin: the hyperparameters, then the split.
  const hp = Object.entries(model.hyperparameters || {})
    .map(([k, v]) => `${String(k).slice(0, 3)}${v}`).join("");
  if (hp) parts.push(slugPart(hp));
  const strat = (wf.split || {}).strategy;
  if (strat) parts.push(SPLIT_ABBREV[strat] || slugPart(strat));
  return parts.filter(Boolean).join("_");
}

/* One piece of a filename. Truncation happens BEFORE the trailing separators are
   trimmed, or a long dataset name gets cut mid-word and leaves a dangling
   underscore - "hydride_modeling_properties__ddG" rather than
   "hydride_modeling_properties_ddG". */
function slugPart(t, max = 24) {
  return String(t || "").normalize("NFKD")
    .replace(/[^\w.-]+/g, "-")
    .replace(/-+/g, "-")
    .slice(0, max)
    .replace(/^[-_.]+|[-_.]+$/g, "");
}

/* One descriptor across the run's molecules, with its structure on hover, and
   where the numbers came from. The equation gives the slope; this shows what the
   slope was fitted on, and the library's own metadata says how it was computed. */
function DescriptorPanel({ runId, name, setError, onClose, bare }) {
  const [data, setData] = useState(null);
  useEffect(() => {
    setData(null);
    api(`/api/runs/${runId}/descriptor?name=${encodeURIComponent(name)}`)
      .then(setData).catch(e => setError(e.message));
  }, [runId, name]);
  if (!data) return <p className="muted">Loading {name.split("::").pop()}...</p>;
  const a = data.about || {};
  const st = data.stats || {};
  const comp = a.computation || {};
  const Shell = bare
    ? ({ children }) => <div>{children}</div>
    : ({ children }) => <div className="card" style={{ marginTop: 10, background: "#fafbfc" }}>{children}</div>;
  return (
    <Shell>
      {!bare && <div className="spread">
        <h3 style={{ margin: 0 }}>{a.column || name}</h3>
        <button className="link" type="button" onClick={onClose}>close</button>
      </div>}
      <p className="muted">
        {st.n} molecules, {num(st.min, 3)} to {num(st.max, 3)}
        {a.unit ? ` ${a.unit}` : ""}, mean {num(st.mean, 3)}, sd {num(st.sd, 3)}
        {st.n_missing ? ` - ${st.n_missing} molecule(s) have no value` : ""}.
        {" "}Coloured by {outcomeShort(data.outcome)}; hover a point for the structure.
      </p>
      <BokehBox payload={data} />
      <dl className="kv" style={{ marginTop: 8 }}>
        <dt>what it is</dt>
        <dd>{a.kind}{a.library_label ? ` from ${a.library_label}` : ""}
          {a.version ? ` (version ${a.version})` : ""}
          {a.groups && a.groups.length ? ` - group: ${a.groups.join(", ")}` : ""}.
          {a.explanation ? ` ${a.explanation}` : ""}</dd>
        {a.axes && a.axes.condensation && <>
          <dt>{a.axes.condensation}</dt>
          <dd>{a.condensation_meaning || "conformer condensation"}</dd></>}
        {a.axes && a.axes.site && <>
          <dt>site {a.axes.site}</dt>
          <dd>{a.site_convention}{a.site_exception ? ` ${a.site_exception}` : ""}</dd></>}
        {a.radius_meaning && <><dt>{a.axes.radius} Å</dt><dd>{a.radius_meaning}</dd></>}
        {comp.method && <>
          <dt>computed by</dt>
          <dd>{comp.method}{comp.level_of_theory ? ` - ${comp.level_of_theory}` : ""}
            {comp.software ? `; ${comp.software}` : ""}
            {comp.geometry ? <><br />{comp.geometry}</> : null}</dd></>}
        {a.provenance && a.provenance.computed_by && <>
          <dt>computed</dt>
          <dd>{a.provenance.computed_by}{a.provenance.computed_on ? `, ${a.provenance.computed_on}` : ""}
            {a.provenance.source ? <> - <a href={a.provenance.source} target="_blank"
              rel="noreferrer">{a.provenance.source}</a></> : null}</dd></>}
        {a.citation && <><dt>cite</dt><dd>{a.citation}</dd></>}
      </dl>
    </Shell>
  );
}

/* 3Dmol.js, loaded once and on demand - most sessions never open a 3D view, so
   it is not in index.html. Same shape as loadBokeh. */
let _mol3dPromise = null;
function load3Dmol() {
  if (window.$3Dmol) return Promise.resolve();
  if (_mol3dPromise) return _mol3dPromise;
  _mol3dPromise = new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = "https://3Dmol.org/build/3Dmol-min.js";
    s.onload = () => resolve();
    s.onerror = () => reject(new Error(
      "3Dmol.js could not be loaded, so the 3D structure cannot be shown. " +
      "It is fetched from 3Dmol.org, which needs a network connection."));
    document.head.appendChild(s);
  });
  return _mol3dPromise;
}

/* Geometry behind a condensed value, for one molecule or two side by side.

   Which conformer a value came from depends on the condensation and the backend
   decides it: _lowE and _min/_max name a real one, a _boltz value is an average
   no conformer carries and comes back marked as a placeholder. Everything
   stated here - the basis, the weight, why there is none - is the payload's own
   wording. */

/* --- overlaying two conformers ---------------------------------------------

   Two conformers of two different molecules share no atom ordering, so an
   overlay has to be TOLD which atoms correspond; the chemist picks them by
   clicking. Horn's quaternion method then gives the rotation taking one picked
   set onto the other in closed form, as the largest eigenvector of a 4x4
   symmetric matrix, which cyclic Jacobi finds without a linear-algebra
   dependency. Checked against a known rotation and translation of a random
   8-point set: rmsd 2e-15 over five trials. */

const PICK_COLOURS = ["0x2b7bba", "0x3fa34d", "0xb9770e", "0x7d3c98", "0xc0392b"];
// Six, because the overlay tells structures apart by colour alone and a
// seventh would have to repeat one. The gallery stops at six for that reason
// and says so rather than cycling the palette silently.
const OVERLAY_COLOURS = ["0x2b7bba", "0xcc7722", "0x3fa34d", "0x7d3c98",
                         "0xc0392b", "0x16a085"];
const MAX_3D = OVERLAY_COLOURS.length;
const OVERLAY_OPACITY = 0.55;      // the starting point, not a fixed value
// One pair fixes a position, two fix an axis, three fix an orientation. All
// three are useful answers to different questions - "put these two atoms on
// top of each other" is a perfectly good request - so each is computed with
// the right arithmetic and says what it leaves undetermined, rather than one
// of them being the price of entry.
const ALIGN_FIXES = {
  1: "position only: the structures are translated so the picked atoms "
     + "coincide, and each keeps whatever orientation it was computed in.",
  2: "position and one axis: the line through the two picked atoms is matched, "
     + "and the spin about that line is left as it was - two pairs cannot fix "
     + "it.",
  3: "position and orientation: three pairs are the fewest that fix a frame.",
};

/* Eigenvector of the largest eigenvalue of a symmetric matrix, by cyclic
   Jacobi. Only ever called on the 4x4 quaternion matrix below. */
function topEigenvector(A0) {
  const n = A0.length;
  const a = A0.map(r => r.slice());
  const v = A0.map((_, i) => A0.map((_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] * a[p][q];
    if (off < 1e-20) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (Math.abs(a[p][q]) < 1e-18) continue;
      const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = (theta >= 0 ? 1 : -1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1), sn = t * c;
      for (let k = 0; k < n; k++) {
        const akp = a[k][p], akq = a[k][q];
        a[k][p] = c * akp - sn * akq; a[k][q] = sn * akp + c * akq;
      }
      for (let k = 0; k < n; k++) {
        const apk = a[p][k], aqk = a[q][k];
        a[p][k] = c * apk - sn * aqk; a[q][k] = sn * apk + c * aqk;
      }
      for (let k = 0; k < n; k++) {
        const vkp = v[k][p], vkq = v[k][q];
        v[k][p] = c * vkp - sn * vkq; v[k][q] = sn * vkp + c * vkq;
      }
    }
  }
  let best = 0;
  for (let i = 1; i < n; i++) if (a[i][i] > a[best][best]) best = i;
  return v.map(row => row[best]);
}

function centroidOf(pts) {
  const c = [0, 0, 0];
  pts.forEach(p => { c[0] += p[0]; c[1] += p[1]; c[2] += p[2]; });
  return c.map(x => x / pts.length);
}

/* The rotation taking the centred `mov` points onto the centred `ref` ones. */
function rotationOnto(mov, ref) {
  const S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < mov.length; i++)
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) S[a][b] += mov[i][a] * ref[i][b];
  const [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = S;
  const [w, x, y, z] = topEigenvector([
    [xx + yy + zz, yz - zy,      zx - xz,       xy - yx],
    [yz - zy,      xx - yy - zz, xy + yx,       zx + xz],
    [zx - xz,      xy + yx,     -xx + yy - zz,  yz + zy],
    [xy - yx,      zx + xz,      yz + zy,      -xx - yy + zz],
  ]);
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
    [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)],
  ];
}

function parseXyz(text) {
  const lines = String(text).split(/\r?\n/);
  const n = parseInt(lines[0], 10);
  const atoms = [];
  for (let i = 0; i < n; i++) {
    const f = (lines[i + 2] || "").trim().split(/\s+/);
    atoms.push({ el: f[0], xyz: [+f[1], +f[2], +f[3]] });
  }
  return { comment: lines[1] || "", atoms };
}

function formatXyz(mol) {
  return [String(mol.atoms.length), mol.comment,
          ...mol.atoms.map(a => `${a.el} ${a.xyz.map(v => v.toFixed(6)).join(" ")}`)]
    .join("\n");
}

function cross3(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]];
}

function norm3(v) { return Math.sqrt(v.reduce((t, x) => t + x * x, 0)); }

function unit3(v) {
  const n = norm3(v);
  return n ? v.map(x => x / n) : null;
}

/* The rotation by `angle` about a unit axis, Rodrigues. Used for the two-pair
   case, where the answer is a specific minimal rotation rather than a fit. */
function rotationAbout(axis, angle) {
  const [x, y, z] = axis, c = Math.cos(angle), s = Math.sin(angle), t = 1 - c;
  return [
    [t * x * x + c,     t * x * y - s * z, t * x * z + s * y],
    [t * x * y + s * z, t * y * y + c,     t * y * z - s * x],
    [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
  ];
}

/* Move `movText` so its picked atoms sit on the reference's picked atoms.

   One, two and three pairs are three different problems and get three
   different answers. One is a translation. Two is a translation plus the
   minimal rotation carrying one inter-atom vector onto the other - NOT a
   least-squares fit, which is undetermined here: the spin about that vector is
   free, and Horn's method would return an arbitrary member of that family
   while looking like an optimum. Three or more is the quaternion fit.

   `place` is returned as well as the moved text, because everything drawn on
   the structure - the arrows, the plane, the perpendiculars - has to move with
   it or it ends up floating beside a molecule that is no longer there. */
function alignXyz(movText, movIdx, refText, refIdx) {
  const mov = parseXyz(movText), ref = parseXyz(refText);
  const n = Math.min(movIdx.length, refIdx.length);
  const mp = movIdx.slice(0, n).map(i => mov.atoms[i].xyz);
  const rp = refIdx.slice(0, n).map(i => ref.atoms[i].xyz);
  if (!n) throw new Error("no pairs of atoms were picked");

  let place;
  if (n === 1) {
    const t = [0, 1, 2].map(a => rp[0][a] - mp[0][a]);
    place = p => [0, 1, 2].map(a => p[a] + t[a]);
  } else if (n === 2) {
    const u = unit3([0, 1, 2].map(a => mp[1][a] - mp[0][a]));
    const v = unit3([0, 1, 2].map(a => rp[1][a] - rp[0][a]));
    if (!u || !v) throw new Error("the two picked atoms are at the same place");
    const axis = unit3(cross3(u, v));
    const dot = Math.max(-1, Math.min(1, u.reduce((t, x, i) => t + x * v[i], 0)));
    // Already parallel: nothing to rotate. Antiparallel: any perpendicular
    // axis turns one onto the other, so take one rather than divide by zero.
    const R = !axis
      ? (dot > 0 ? [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
                 : rotationAbout(unit3(cross3(u, Math.abs(u[0]) < 0.9
                     ? [1, 0, 0] : [0, 1, 0])), Math.PI))
      : rotationAbout(axis, Math.acos(dot));
    place = p => {
      const q = [0, 1, 2].map(a => p[a] - mp[0][a]);
      return [0, 1, 2].map(a =>
        R[a][0] * q[0] + R[a][1] * q[1] + R[a][2] * q[2] + rp[0][a]);
    };
  } else {
    const cm = centroidOf(mp), cr = centroidOf(rp);
    const R = rotationOnto(mp.map(p => p.map((v, i) => v - cm[i])),
                           rp.map(p => p.map((v, i) => v - cr[i])));
    place = p => {
      const q = p.map((v, i) => v - cm[i]);
      return [0, 1, 2].map(a =>
        R[a][0] * q[0] + R[a][1] * q[1] + R[a][2] * q[2] + cr[a]);
    };
  }

  let sse = 0;
  mp.forEach((p, i) => {
    const q = place(p);
    sse += [0, 1, 2].reduce((t, a) => t + (q[a] - rp[i][a]) ** 2, 0);
  });
  return {
    xyz: formatXyz({ comment: mov.comment,
                     atoms: mov.atoms.map(a => ({ el: a.el, xyz: place(a.xyz) })) }),
    rmsd: Math.sqrt(sse / mp.length),
    nPairs: n,
    fixes: ALIGN_FIXES[Math.min(n, 3)],
    place,
  };
}

/* Everything the backend drew in the structure's own frame, moved into the
   reference's. Written out field by field rather than by walking the payload
   for anything that looks like a point: `atoms` is a list of INDICES and an
   angle's is three numbers long, so a generic walk would silently "rotate" it. */
function moveGeometry(geom, place) {
  if (!geom || !place) return geom;
  const out = { ...geom };
  if (geom.arc) out.arc = geom.arc.map(place);
  if (geom.plane) out.plane = geom.plane.map(place);
  if (geom.foot) out.foot = place(geom.foot);
  if (geom.apex) out.apex = place(geom.apex);
  if (geom.sterimol && !geom.sterimol.error) {
    const st = { ...geom.sterimol };
    ["L", "B1", "B5"].forEach(k => {
      if (!st[k]) return;
      const r = { ...st[k], from: place(st[k].from), to: place(st[k].to) };
      if (st[k].drop) r.drop = { from: place(st[k].drop.from),
                                 to: place(st[k].drop.to) };
      st[k] = r;
    });
    const w = st.angle_wedge;
    if (w && w.rim) st.angle_wedge = { ...w, centre: place(w.centre),
                                       rim: w.rim.map(place) };
    out.sterimol = st;
  }
  return out;
}

/* --- drawing the construction behind a number ------------------------------

   Marking the site atom says WHERE a descriptor was measured; it does not say
   HOW. A distance is a line through two atoms, an angle two lines meeting at
   the middle one, a dihedral three, a Sterimol quantity an axis, a buried
   volume a sphere of a stated radius - so the construction is drawn on the
   geometry, with the value recomputed from the coordinates on screen (backend
   `conformers._construction`). Every atom the quantity uses is marked and
   labelled with the library's own name for it, not just the first. */

const SITE_COLOUR = "0xd85436";
const CONSTRUCTION_COLOUR = "0x1f6fb2";
// One colour per Sterimol arrow, because three arrows from nearly the same
// point are otherwise one shape: L along the axis, B5 the widest reach across
// it, B1 the narrowest.
const STERIMOL_COLOURS = { L: "0x2e8b57", B5: "0x7d3c98", B1: "0xb9770e" };
// The out-of-plane perpendicular, kept off the construction colour because it
// is the quantity itself rather than part of the scaffolding around it.
const PYRAMID_COLOUR = "0xd85436";
const WEDGE_COLOUR = "0x5d6d7e";
// The buried-volume sector a descriptor names, kept off the construction
// colour: the sphere is the scaffolding and the sector is the quantity.
const SECTOR_COLOUR = "0xd97706";
const PLANE_COLOUR = "0x5d6d7e";
// One colour per frame axis, because three arrows from the same point are
// otherwise one shape - the same reason the Sterimol arrows have three.
const FRAME_COLOURS = { x: "0xb9770e", y: "0x2e8b57", z: "0x7d3c98" };
// How the octant and quadrant labels in a column name map onto sign triples.
// The backend serves the same table (`vbur.OCTANT_SIGNS`); this one only says
// which patch of the sphere each belongs to.
const SECTOR_PARTITIONS = { hemisphere: 1, quadrant: 2, octant: 3 };
// Every kind drawn as a sphere with an occupancy inside it.
const BURIED_KINDS = { sphere: 1, ...SECTOR_PARTITIONS };

/* --- the reactivity map ----------------------------------------------------

   A condensed Fukui index is ONE NUMBER PER ATOM, so it is drawn as a coloured
   atom and never as a surface: a smooth isosurface would claim a resolution
   the number does not have, and there is no density in the file to make one
   from. The scale is diverging and symmetric about zero - white is zero, and
   the two signs are different colours - because the sign is the chemistry: a
   positive f+ is where the molecule accepts an electron and a negative value
   is the opposite behaviour, not merely a smaller one. Symmetric so that the
   colour of a value does not depend on how extreme the other end happens to
   be on this particular molecule. */
const FUKUI_KINDS = [["f_zero", "f\u2070"], ["f_plus", "f\u207a"], ["f_minus", "f\u207b"]];
/* Atomic charges of the neutral molecule, drawn on the same diverging scale as
   the Fukui indices. Keys are `q_` + the backend's charge-set name. */
const CHARGE_KINDS = [["q_mulliken", "Mulliken"], ["q_loewdin", "L\u00f6wdin"],
                      ["q_hirshfeld", "Hirshfeld"], ["q_chelpg", "CHELPG"],
                      ["q_nbo", "NPA"]];
/* Descriptors whose picture is a frontier orbital: the energies themselves and
   everything conceptual DFT builds from them. */
const ORBITAL_RE = /homo|lumo|gap|hardness|softness|electronegativ|electrophilic|chemical_potential|ionization|electron_affinity/i;
const ORBITAL_POS = "#2a6fdb", ORBITAL_NEG = "#e0662d";
/* A natural-bond-orbital column: its picture is that one NBO, from the
   conformer's singlepoint_nbo.json. Two namings - by rank
   (`nbo_hm2_C1_Cl_energy`) and chemical (`nbo_BD_sigma_H2_Ni_dxy_Ni_boltz`,
   `nbo_e2_LP_sp_N1_to_BDstar_sigma_Ni_H2`). Must accept exactly what
   `orbitals.is_nbo_column` accepts; a test compares the two. */
const NBO_RE = /^nbo_(?:(?:homo|hm\d*|lp\d*)_|(?:e2_)?(?:CR|LP|LV|LPstar|BD|BDstar|3C|3Cstar|3Cn)_)/;
const VIB_COLOUR = "#d97706";
const DIPOLE_COLOUR = "#7c3aed";
const DIPOLE_SCALE = 0.6;   // A of arrow per debye
const VIB_SCALE = 1.2;      // A of animated displacement per unit of the mode vector
const VIB_ARROW = 2.5;      // A of arrow per unit of the mode vector

/* The atom colouring that IS this descriptor, so a charge or Fukui column opens
   on its own map rather than on plain elements. */
function colourKindFor(name) {
  const n = String(name).split("::").pop().toLowerCase();
  if (n.startsWith("fplus")) return "f_plus";
  if (n.startsWith("fminus")) return "f_minus";
  if (n.startsWith("fzero")) return "f_zero";
  if (/^(cm5|hirshfeld)_/.test(n)) return "q_hirshfeld";
  if (/^mulliken_/.test(n)) return "q_mulliken";
  if (/^loewdin_/.test(n)) return "q_loewdin";
  if (/^chelpg_/.test(n)) return "q_chelpg";
  if (/^(npa_|charge_nbo)/.test(n)) return "q_nbo";
  return null;
}
function atomValues(d, kind) {
  const f = d && d.fukui;
  if (!f || !kind) return null;
  if (kind.startsWith("q_")) return (f.charges || {})[kind.slice(2)] || null;
  return f.ok ? f[kind] : null;
}

function fukuiColour(v, vmax) {
  if (v === null || v === undefined || !vmax) return "0xcccccc";
  const t = Math.max(-1, Math.min(1, v / vmax));
  // white -> red for positive, white -> blue for negative.
  const mix = (a, b) => Math.round(a + (b - a) * Math.abs(t));
  const [r, g, bl] = t >= 0
    ? [255, mix(255, 60), mix(255, 40)]
    : [mix(255, 40), mix(255, 90), 255];
  return "0x" + [r, g, bl].map(x => x.toString(16).padStart(2, "0")).join("");
}

function xyzCoords(text) {
  return parseXyz(text).atoms.map(a => ({ x: a.xyz[0], y: a.xyz[1], z: a.xyz[2] }));
}

function midpoint(a, b) {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, z: (a.z + b.z) / 2 };
}

/* --- the buried-volume sphere, what fills it, and its sectors ---------------

   Three things that are easy to conflate and are drawn differently on purpose.

   The SPHERE is the measurement's boundary: a wireframe, because a solid one
   of radius 5 A hides the molecule it is measured on.

   The HARD SURFACE is what the number counts - the van der Waals spheres of
   the atoms reaching into it, at the radii the calculation used, with the
   atoms it excluded simply not drawn. Off by default: it fills the sphere, so
   it is what you turn on to see the occupancy and off to see the structure.

   The SECTORS are the octants, quadrants and hemispheres the handed columns
   name. They need the calculation's own axis frame, which the backend serves
   or refuses - nothing here invents one, so an absent frame draws no sector
   rather than a plausible wrong one. */

function vcomb(origin, axes, a, b, c) {
  return { x: origin.x + a * axes.x[0] + b * axes.y[0] + c * axes.z[0],
           y: origin.y + a * axes.x[1] + b * axes.y[1] + c * axes.z[1],
           z: origin.z + a * axes.x[2] + b * axes.y[2] + c * axes.z[2] };
}

/* A point of the sphere's surface at polar angle `th` from +z and azimuth
   `ph` measured from +x towards +y - the frame the sign labels are signs in. */
function onSphere(origin, axes, R, th, ph) {
  return vcomb(origin, axes, R * Math.sin(th) * Math.cos(ph),
               R * Math.sin(th) * Math.sin(ph), R * Math.cos(th));
}

/* The angular range of one sector, as [phi0, phi1, theta0, theta1].
   `signs` is the column's own label: "+", "+,-" or "+,-,+". The azimuth
   quarters follow the sign of x then y, which is what makes quadrant "+,-"
   the one below "+,+" rather than beside it. */
function sectorRange(signs) {
  const p = String(signs).split(",");
  const HALF = Math.PI / 2;
  if (p.length === 1)                      // hemisphere: split on x alone
    return p[0] === "+" ? [-HALF, HALF, 0, Math.PI]
                        : [HALF, 3 * HALF, 0, Math.PI];
  const quarter = { "+,+": [0, HALF], "-,+": [HALF, Math.PI],
                    "-,-": [Math.PI, 3 * HALF], "+,-": [3 * HALF, 2 * Math.PI]
                  }[p[0] + "," + p[1]];
  if (!quarter) return null;
  if (p.length === 2) return [quarter[0], quarter[1], 0, Math.PI];
  return p[2] === "+" ? [quarter[0], quarter[1], 0, HALF]
                      : [quarter[0], quarter[1], HALF, Math.PI];
}

/* Every sector of a partition, in the spelling the columns use. */
function sectorsOf(partition) {
  if (partition === "hemisphere") return ["+", "-"];
  const q = ["+,+", "-,+", "-,-", "+,-"];
  if (partition === "quadrant") return q;
  return q.map(x => x + ",+").concat(q.map(x => x + ",-"));
}

/* The curved outer face of one sector, as a double-sided mesh plus the arcs
   of its boundary. The arcs matter: a translucent patch seen edge-on is a
   line, and a reader turning the molecule should not lose the sector. */
function drawSector(v, origin, axes, R, signs, colour, opacity) {
  const range = sectorRange(signs);
  if (!range) return null;
  const [p0, p1, t0, t1] = range;
  const N = 12;
  const verts = [], faces = [];
  for (let i = 0; i <= N; i++) {
    const th = t0 + (t1 - t0) * i / N;
    for (let j = 0; j <= N; j++)
      verts.push(onSphere(origin, axes, R, th, p0 + (p1 - p0) * j / N));
  }
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) {
      const a = i * (N + 1) + j, b = a + 1, c = a + N + 1, d = c + 1;
      // Both windings: a one-sided face vanishes as soon as the molecule is
      // turned over, which is exactly when the sector is being looked for.
      faces.push(a, b, d, a, d, b, a, d, c, a, c, d);
    }
  v.addCustom({ vertexArr: verts, faceArr: faces, color: colour,
                opacity: opacity });
  const arc = (fn) => {
    for (let i = 0; i < N; i++)
      v.addCylinder({ start: fn(i / N), end: fn((i + 1) / N), radius: 0.03,
                      color: colour, fromCap: 1, toCap: 1 });
  };
  arc(u => onSphere(origin, axes, R, t0 + (t1 - t0) * u, p0));
  arc(u => onSphere(origin, axes, R, t0 + (t1 - t0) * u, p1));
  if (t0 > 1e-6) arc(u => onSphere(origin, axes, R, t0, p0 + (p1 - p0) * u));
  if (t1 < Math.PI - 1e-6)
    arc(u => onSphere(origin, axes, R, t1, p0 + (p1 - p0) * u));
  // Where to put this sector's own percentage: out along the middle of it.
  return onSphere(origin, axes, 0.62 * R, (t0 + t1) / 2, (p0 + p1) / 2);
}

/* One dividing plane, as a translucent disc of the sphere's own radius: the
   plane spanned by two of the frame's axes. Drawn rather than left implicit
   because "which side of what" is the whole content of a sign label. */
function drawPlane(v, origin, axes, R, u, w, colour) {
  const N = 48;
  const verts = [origin], faces = [];
  for (let i = 0; i <= N; i++) {
    const a = 2 * Math.PI * i / N;
    verts.push(vcomb(origin, axes,
                     R * (u === "x" ? Math.cos(a) : w === "x" ? Math.sin(a) : 0),
                     R * (u === "y" ? Math.cos(a) : w === "y" ? Math.sin(a) : 0),
                     R * (u === "z" ? Math.cos(a) : w === "z" ? Math.sin(a) : 0)));
  }
  for (let i = 1; i <= N; i++) faces.push(0, i, i + 1, 0, i + 1, i);
  v.addCustom({ vertexArr: verts, faceArr: faces, color: colour, opacity: 0.12 });
}

/* One atom's van der Waals sphere, CUT OFF at the measured sphere.

   Clipped rather than drawn whole, because the quantity is the part of the
   measured sphere these fill: at radius 3 A on a donor atom almost every atom
   of the ligand reaches in, and drawing them entire buries the sphere in a
   blob of molecule - the picture then shows which atoms are near, which is
   not what the number counts.

   The cut is per triangle: a facet with any vertex outside the sphere is
   dropped, so the edge is ragged by at most one facet of the tessellation
   below, which at this resolution is well under the thickness of the
   wireframe it is cut against. */
function drawClipped(v, c, r, centre, R, colour) {
  const N = 16, verts = [], inside = [];
  for (let i = 0; i <= N; i++) {
    const th = Math.PI * i / N;
    for (let j = 0; j <= 2 * N; j++) {
      const ph = Math.PI * j / N;
      const p = { x: c.x + r * Math.sin(th) * Math.cos(ph),
                  y: c.y + r * Math.sin(th) * Math.sin(ph),
                  z: c.z + r * Math.cos(th) };
      const dx = p.x - centre.x, dy = p.y - centre.y, dz = p.z - centre.z;
      verts.push(p);
      inside.push(dx * dx + dy * dy + dz * dz <= R * R);
    }
  }
  const W = 2 * N + 1, faces = [];
  for (let i = 0; i < N; i++)
    for (let j = 0; j < 2 * N; j++) {
      const a = i * W + j, b = a + 1, d = a + W, e = d + 1;
      if (!(inside[a] && inside[b] && inside[d] && inside[e])) continue;
      // ONE winding, unlike the flat faces elsewhere here: duplicating a lit
      // opaque triangle puts two coincident surfaces in the depth buffer and
      // the sphere comes out speckled black where they fight.
      faces.push(a, b, e, a, e, d);
    }
  if (faces.length)
    v.addCustom({ vertexArr: verts, faceArr: faces, color: colour,
                  opacity: 0.95 });
}


function drawBuried(v, geom, centre, pts, show, label) {
  const R = geom.radius || 1;
  // The hard surface first, so the wireframe and the sectors sit on top of it
  // rather than inside it.
  if (show.vburSurface) {
    const el = window.$3Dmol && window.$3Dmol.elementColors
      ? window.$3Dmol.elementColors.Jmol : null;
    ((geom.occupancy || {}).atoms || []).forEach(a => {
      const p = pts[a.index];
      if (!p) return;
      drawClipped(v, p, a.radius, centre, R,
                  (el && el[a.element]) || "0x999999");
    });
  }
  v.addSphere({ center: centre, radius: R, color: CONSTRUCTION_COLOUR,
                opacity: 0.25, wireframe: true });
  const axes = geom.frame;
  const want = show.vburPartition
    || (SECTOR_PARTITIONS[geom.kind] ? geom.kind : null);
  if (!axes || !want) return;
  // The frame itself: three arrows, one per axis, so the signs in the column
  // name can be read off the picture. The z arrow points away from the atoms
  // that define it - the calculation's own convention, stated in the prose.
  if (show.vburAxes !== false) {
    ["x", "y", "z"].forEach(k => {
      const end = vcomb(centre, axes, k === "x" ? R : 0, k === "y" ? R : 0,
                        k === "z" ? R : 0);
      v.addArrow({ start: centre, end, radius: 0.05, radiusRatio: 2.5,
                   color: FRAME_COLOURS[k] });
      label(`+${k}`, end, FRAME_COLOURS[k]);
    });
  }
  const planes = [["y", "z"]];                       // x = 0, the hemispheres
  if (want !== "hemisphere") planes.push(["x", "z"]); // y = 0, the quadrants
  if (want === "octant") planes.push(["x", "y"]);     // z = 0, the octants
  planes.forEach(([u, w]) => drawPlane(v, centre, axes, R, u, w, PLANE_COLOUR));
  const values = ((geom.buried || {})[want + "s"]) || {};
  // The sectors nest: the octant `-,+,+` lies in quadrant `-,+` and in
  // hemisphere `-`. So switching an octant descriptor to quadrants fills in
  // the quadrant it belongs to, which is the whole content of the N1/N2
  // hemisphere rule. Going the other way names nothing - a quadrant is not
  // one octant - and nothing is filled.
  const parts = String(geom.signs || "").split(",").filter(Boolean);
  const depth = SECTOR_PARTITIONS[want];
  const named = parts.length >= depth ? parts.slice(0, depth).join(",") : null;
  sectorsOf(want).forEach(sig => {
    const isNamed = sig === named;
    // Only the sector the column names is filled in, so the picture answers
    // "which of these eight is my descriptor" at a glance. The other seven
    // are numbered only when the partition was ASKED for: eight boxes over
    // one molecule is unreadable, and on an octant column the default view
    // would always have shown them.
    const at = isNamed
      ? drawSector(v, centre, axes, R, sig, SECTOR_COLOUR, 0.45)
      : onSphereCentre(centre, axes, R, sig);
    const val = values[sig];
    if (!at || val === null || val === undefined) return;
    if (isNamed || show.vburPartition)
      label(`${sig}  ${val.toFixed(1)}%`, at,
            isNamed ? SECTOR_COLOUR : PLANE_COLOUR);
  });
}

/* Where an undrawn sector's label goes: the same place its patch would have
   put it, without the patch. */
function onSphereCentre(origin, axes, R, signs) {
  const range = sectorRange(signs);
  if (!range) return null;
  const [p0, p1, t0, t1] = range;
  return onSphere(origin, axes, 0.62 * R, (t0 + t1) / 2, (p0 + p1) / 2);
}

/* The cylinders, sphere and label of one geometry block, added to the viewer.
   Shapes belong to the viewer rather than to a model, so they are added where
   the viewer is built and go with it when it is cleared. */
function drawConstruction(v, geom, xyz, model, show) {
  if (!geom || !xyz) return;
  const label = (text, position, colour) => {
    if (!show.labels) return;
    v.addLabel(text, { position, fontSize: 11, fontColor: "white",
                       backgroundColor: colour, backgroundOpacity: 0.85,
                       inFront: true });
  };
  const pts = xyzCoords(xyz);
  const at = geom.atoms.map(i => pts[i]).filter(Boolean);
  if (at.length !== geom.atoms.length) return;
  if (geom.kind === "surface") {
    // 3Dmol rolls the probe itself. `allsel` is the whole molecule so the patch
    // of one atom is the part a solvent can REACH - computed on the atom alone
    // it would be a whole free sphere, which is a different quantity.
    const all = {};
    const done = () => v.render();
    if (at.length) {
      v.addSurface(window.$3Dmol.SurfaceType.SAS,
                   { opacity: 0.15, color: "0xbbbbbb" }, all, all);
      const one = v.addSurface(window.$3Dmol.SurfaceType.SAS,
                               { opacity: 0.9, color: CONSTRUCTION_COLOUR },
                               { index: geom.atoms[0] }, all);
      if (one && one.then) one.then(done);
    } else {
      const whole = v.addSurface(window.$3Dmol.SurfaceType.SAS,
                                 { opacity: 0.45, color: CONSTRUCTION_COLOUR },
                                 all, all);
      if (whole && whole.then) whole.then(done);
    }
    return;
  }
  if (geom.kind === "pyramid") {
    if (!geom.plane) return;          // not three neighbours; the note says why
    const P = geom.plane.map(q => ({ x: q[0], y: q[1], z: q[2] }));
    const apex = { x: geom.apex[0], y: geom.apex[1], z: geom.apex[2] };
    const foot = { x: geom.foot[0], y: geom.foot[1], z: geom.foot[2] };
    // The neighbours' plane, drawn from both sides: a one-sided face vanishes
    // as soon as the molecule is turned over, which is exactly when a reader is
    // trying to see which way the atom points.
    v.addCustom({ vertexArr: P, faceArr: [0, 1, 2, 0, 2, 1],
                  color: CONSTRUCTION_COLOUR, opacity: 0.35 });
    P.forEach(q => v.addCylinder({ start: apex, end: q, radius: 0.04,
                                   color: CONSTRUCTION_COLOUR,
                                   fromCap: 1, toCap: 1 }));
    // The perpendicular IS the pyramidalisation: zero length is a flat centre.
    v.addCylinder({ start: apex, end: foot, radius: 0.05, dashed: true,
                    color: PYRAMID_COLOUR, fromCap: 1, toCap: 1 });
    label(geom.text, foot, PYRAMID_COLOUR);
    return;
  }
  if (geom.kind === "sphere" || SECTOR_PARTITIONS[geom.kind]) {
    drawBuried(v, geom, at[0], pts, show, label);
  } else {
    for (let i = 0; i + 1 < at.length; i++)
      v.addCylinder({ start: at[i], end: at[i + 1], radius: 0.05,
                      color: CONSTRUCTION_COLOUR, dashed: geom.kind === "axis",
                      fromCap: 1, toCap: 1 });
  }
  // The arc is the angle itself: without it a three-atom angle is two lines and
  // the reader has to decide which of the two angles between them is meant.
  (geom.arc || []).forEach((pt, i, all) => {
    if (i + 1 >= all.length) return;
    v.addCylinder({ start: { x: pt[0], y: pt[1], z: pt[2] },
                    end: { x: all[i + 1][0], y: all[i + 1][1], z: all[i + 1][2] },
                    radius: 0.03, color: CONSTRUCTION_COLOUR, fromCap: 1, toCap: 1 });
  });
  const st = geom.sterimol;
  if (st && !st.error) {
    ["L", "B5", "B1"].forEach(k => {
      const r = st[k];
      if (!r) return;
      const a = { x: r.from[0], y: r.from[1], z: r.from[2] };
      const b = { x: r.to[0], y: r.to[1], z: r.to[2] };
      v.addArrow({ start: a, end: b, radius: 0.07, radiusRatio: 2.2,
                   color: STERIMOL_COLOURS[k] });
      label(`${k} ${r.value.toFixed(2)} \u00c5`, b, STERIMOL_COLOURS[k]);
      // The perpendicular from the axis to the atom that sets this value. The
      // arrow gives the magnitude; only this says whose magnitude it is.
      if (show.drops && r.drop) {
        const f = { x: r.drop.from[0], y: r.drop.from[1], z: r.drop.from[2] };
        const t = { x: r.drop.to[0], y: r.drop.to[1], z: r.drop.to[2] };
        v.addCylinder({ start: f, end: t, radius: 0.03, dashed: true,
                        color: STERIMOL_COLOURS[k], fromCap: 1, toCap: 1 });
        if (r.atom_label) label(`${k}: ${r.atom_label}`, t, STERIMOL_COLOURS[k]);
      }
    });
    const w = show.wedge ? st.angle_wedge : null;
    if (w && w.rim && w.rim.length > 2) {
      // A filled sector, so WHICH of the two angles between the arrows is
      // meant can be seen rather than inferred, drawn from both sides because
      // a one-sided face disappears as soon as the molecule is turned over.
      const pt = q => ({ x: q[0], y: q[1], z: q[2] });
      const verts = [pt(w.centre)].concat(w.rim.map(pt));
      const faces = [];
      for (let i = 1; i < verts.length - 1; i++)
        faces.push(0, i, i + 1, 0, i + 1, i);
      v.addCustom({ vertexArr: verts, faceArr: faces,
                    color: WEDGE_COLOUR, opacity: 0.45 });
      // The sector lies in the plane across the axis, so from the default view
      // it is often edge-on and reads as a sliver. The rim is drawn as a thin
      // arc as well, which stays visible whichever way the molecule is turned.
      w.rim.forEach((q, i) => {
        if (i + 1 >= w.rim.length) return;
        v.addCylinder({ start: pt(q), end: pt(w.rim[i + 1]), radius: 0.035,
                        color: WEDGE_COLOUR, fromCap: 1, toCap: 1 });
      });
      // Orientation: an arrowhead on the last step of the sweep, which runs
      // from B1 round to B5.
      const n = w.rim.length;
      v.addArrow({ start: pt(w.rim[n - 2]), end: pt(w.rim[n - 1]),
                   radius: 0.05, radiusRatio: 3, color: WEDGE_COLOUR });
      label(`B1\u2192B5 ${w.degrees.toFixed(0)}\u00b0 ${st.angle_sense}`,
            pt(w.rim[Math.floor(n / 2)]), WEDGE_COLOUR);
    }
  }
  // The label goes where the construction is not: on the midpoint of the arc
  // for an angle (pushed out past it), on the line for everything else. Put on
  // the chord instead it lands on top of the arc it is labelling.
  const arc = geom.arc || [];
  let anchor;
  if (geom.kind === "sphere" || SECTOR_PARTITIONS[geom.kind]) anchor = at[0];
  else if (arc.length) {
    const m = arc[Math.floor(arc.length / 2)], o = at[1];
    anchor = { x: o.x + 1.6 * (m[0] - o.x), y: o.y + 1.6 * (m[1] - o.y),
               z: o.z + 1.6 * (m[2] - o.z) };
  } else anchor = midpoint(at[0], at[at.length - 1]);
  if (geom.value !== null && geom.value !== undefined)
    label(geom.label || geom.text, anchor, CONSTRUCTION_COLOUR);
}

/* One 3Dmol canvas holding one model or two. A model is
   {xyz, colour, opacity, siteAtom, marks, geometry, picks, pickable};
   `onPick(modelIndex, atomIndex)` fires on a click when that model is
   pickable. Atoms are selected on `index` and not `serial`, because 3Dmol
   numbers an xyz model's atoms from 0 and the 1-based serial highlights the
   atom AFTER the one meant. */
const SHOW_ALL = { atoms: true, labels: true, drops: true, wedge: false,
                   vburSurface: false, vburPartition: null, vburAxes: true };

/* --- one camera over several canvases --------------------------------------

   Aligning the COORDINATES is only half of putting two structures in the same
   frame: each canvas is its own 3Dmol viewer with its own camera, and each
   `zoomTo` centres on that molecule's own bounding box. So two structures
   whose atoms genuinely coincide still came up framed differently, and turning
   one turned only that one - the alignment was real and invisible.

   3Dmol's own `linkViewer` carries a camera from one viewer to another, and
   its propagation is ONE HOP: `show(nolink)` pushes the view out with
   `setView(view, true)`, and the receiving viewer's `show(true)` does not push
   it on again. So a full mesh - every viewer linked to every other - is safe
   and makes any panel the one you can drag, which is what "move that one and
   the others move with it" asks for. A cycle would otherwise be an infinite
   loop, so this is load-bearing rather than incidental.

   The lead's camera is adopted rather than a fresh `zoomTo`: toggling the
   alignment on must not throw away the view the chemist had already set up on
   the structure everything is being aligned to. */
function makeViewLink() {
  const state = { viewers: new Map(), linked: false, lead: null };
  state.relink = () => {
    const vs = [...state.viewers.values()].filter(Boolean);
    // Always cleared first: the viewers are rebuilt whenever the drawing
    // changes, and a stale link points at a viewer that no longer exists.
    vs.forEach(v => { v.linkedViewers = []; });
    if (!state.linked || vs.length < 2) return;
    vs.forEach(v => vs.forEach(o => { if (o !== v) v.linkViewer(o); }));
    const lead = state.viewers.get(state.lead) || vs[0];
    if (!lead) return;
    const view = lead.getView();
    vs.forEach(v => { if (v !== lead) v.setView(view); });
  };
  state.register = (id, v) => { state.viewers.set(id, v); state.relink(); };
  state.unregister = id => { state.viewers.delete(id); state.relink(); };
  state.setLinked = (on, lead) => {
    state.linked = !!on; state.lead = lead; state.relink();
  };
  return state;
}

function MolCanvas({ models, height = 250, onPick, show = SHOW_ALL,
                    link = null, linkId = null }) {
  const box = useRef(null);
  const viewer = useRef(null);
  const built = useRef([]);
  const pick = useRef(onPick);
  pick.current = onPick;
  const [err, setErr] = useState(null);
  // Two signatures and two effects, because picking an atom must not move the
  // camera: the geometry decides when the viewer is rebuilt (and zoomed), the
  // marking decides only which atoms are recoloured. Built as one effect, every
  // click re-ran zoomTo and threw away the rotation the chemist had just set up
  // to see the atom they were aiming at.
  // Opacity is in the SECOND signature on purpose. It is a style, and a style
  // change restyles; putting it in the first would rebuild the viewer and
  // zoomTo on every step of the transparency slider, throwing away the view
  // the chemist is dragging the slider to look at.
  const marks = JSON.stringify([models.map(m => [m.siteAtom, m.marks || [],
                                                 m.picks || [], m.fukui || null,
                                                 m.opacity]), show]);
  // An animated mode is a set of frames copied from the styled atoms, so a
  // restyle cannot reach them: while one plays, the marking rebuilds instead.
  const animating = !!show.vibAnimate && models.some(m => m.vibration);
  const shape = JSON.stringify([models.map(m => [m.xyz, m.colour,
                                                 !!m.pickable, m.geometry || null,
                                                 m.marks || null, m.cubeKey || null,
                                                 m.vibration ? m.vibration.length : 0,
                                                 m.dipole ? m.dipole.vector : null]),
                                show, animating ? marks : null]);

  const styleFor = (m, i) => {
    const op = m.opacity === undefined ? 1 : m.opacity;
    const base = { stick: { radius: 0.12, opacity: op },
                   sphere: { scale: 0.22, opacity: op } };
    // A flat colour per model, overriding the element colouring: overlaid, two
    // CPK-coloured molecules are one picture of two carbons.
    if (m.colour) { base.stick.color = m.colour; base.sphere.color = m.colour; }
    const gm = built.current[i];
    if (!gm) return;
    gm.setStyle({}, base);
    // Atoms are selected on `index` and not `serial`: 3Dmol numbers an xyz
    // model's atoms from 0, so the 1-based serial marks the atom AFTER the one
    // meant.
    // The reactivity map colours EVERY atom, so it goes on before the site
    // marking: the site is still the thing the descriptor names and must stay
    // the largest sphere on the picture.
    if (m.fukui) m.fukui.values.forEach((v, ai) => gm.setStyle({ index: ai },
      { ...base, sphere: { ...base.sphere, scale: 0.3,
                           color: fukuiColour(v, m.fukui.max) } }));
    // Every atom the quantity is measured on, not only the first: an angle is
    // three atoms and marking one of them describes a different descriptor.
    const sites = !show.atoms ? []
      : (m.marks && m.marks.length)
        ? m.marks.map(x => x.index)
        : ((m.siteAtom === null || m.siteAtom === undefined) ? [] : [m.siteAtom]);
    sites.forEach(ai => gm.setStyle({ index: ai },
      { ...base, sphere: { ...base.sphere, scale: 0.42, color: SITE_COLOUR } }));
    // The atoms that SET a Sterimol value are part of the descriptor too, and
    // are coloured with their own arrow so the pairing can be read without
    // following the dashed line.
    const stm = (m.geometry || {}).sterimol;
    if (show.atoms && stm && !stm.error) ["L", "B5", "B1"].forEach(k => {
      const ai = (stm[k] || {}).atom;
      if (ai === null || ai === undefined) return;
      gm.setStyle({ index: ai }, { ...base, sphere: { ...base.sphere,
        scale: 0.34, color: STERIMOL_COLOURS[k] } });
    });
    (m.picks || []).forEach((ai, k) => gm.setStyle({ index: ai },
      { ...base, sphere: { ...base.sphere, scale: 0.5,
                           color: PICK_COLOURS[k % PICK_COLOURS.length] } }));
  };

  useEffect(() => {
    if (!box.current) return;
    let dead = false;
    load3Dmol().then(() => {
      if (dead || !box.current) return;
      box.current.innerHTML = "";
      const v = window.$3Dmol.createViewer(box.current, { backgroundColor: "white" });
      viewer.current = v;
      built.current = models.map((m, i) => {
        const gm = v.addModel(m.xyz, "xyz");
        if (m.pickable) gm.setClickable({}, true, atom => {
          if (pick.current) pick.current(i, atom.index);
        });
        return gm;
      });
      models.forEach(styleFor);
      models.forEach((m, i) => {
        drawConstruction(v, m.geometry, m.xyz, built.current[i], show);
        if (show.labels) (m.marks || []).forEach(x => {
          const pt = xyzCoords(m.xyz)[x.index];
          if (pt) v.addLabel(x.label, { position: pt, fontSize: 11,
                                        fontColor: "white", inFront: true,
                                        backgroundColor: SITE_COLOUR,
                                        backgroundOpacity: 0.85 });
        });
      });
      let anim = false;
      models.forEach((m, i) => {
        const gm = built.current[i];
        if (m.dipole) {
          const [ox, oy, oz] = m.dipole.origin, [vx, vy, vz] = m.dipole.vector;
          v.addArrow({ start: { x: ox, y: oy, z: oz },
                       end: { x: ox + vx * DIPOLE_SCALE, y: oy + vy * DIPOLE_SCALE,
                              z: oz + vz * DIPOLE_SCALE },
                       radius: 0.08, color: DIPOLE_COLOUR });
          v.addLabel(`${m.dipole.total.toFixed(2)} D`, {
            position: { x: ox + vx * DIPOLE_SCALE, y: oy + vy * DIPOLE_SCALE,
                        z: oz + vz * DIPOLE_SCALE },
            fontSize: 11, fontColor: "white", backgroundColor: DIPOLE_COLOUR,
            backgroundOpacity: 0.85, inFront: true });
        }
        if (m.cube) [[m.iso, ORBITAL_POS], [-m.iso, ORBITAL_NEG]].forEach(([iv, col]) =>
          v.addVolumetricData(m.cube, "cube", { isoval: iv, color: col, opacity: 0.75 }));
        if (!m.vibration) return;
        const atoms = gm.selectedAtoms({});
        m.vibration.forEach((dv, ai) => {
          const at = atoms[ai];
          if (!at) return;
          at.dx = dv[0] * VIB_SCALE; at.dy = dv[1] * VIB_SCALE; at.dz = dv[2] * VIB_SCALE;
          if (show.vibArrows && Math.hypot(dv[0], dv[1], dv[2]) > 0.03)
            v.addArrow({ start: { x: at.x, y: at.y, z: at.z },
                         end: { x: at.x + dv[0] * VIB_ARROW, y: at.y + dv[1] * VIB_ARROW,
                                z: at.z + dv[2] * VIB_ARROW },
                         radius: 0.05, color: VIB_COLOUR });
        });
        if (show.vibAnimate) { gm.vibrate(10, 1, true); anim = true; }
      });
      v.zoomTo();
      v.render();
      if (anim) v.animate({ loop: "backAndForth", reps: 0, interval: 60 });
      // After zoomTo, so that a linked viewer's adopted camera wins over its
      // own framing rather than the other way round.
      if (link && linkId) link.register(linkId, v);
    }).catch(e => setErr(e.message));
    return () => {
      dead = true;
      if (link && linkId) link.unregister(linkId);
      if (viewer.current) {
        if (viewer.current.stopAnimate) viewer.current.stopAnimate();
        viewer.current.clear(); viewer.current = null;
      }
      built.current = [];
    };
  }, [shape]);

  useEffect(() => {
    if (!viewer.current || built.current.length !== models.length) return;
    models.forEach(styleFor);
    viewer.current.render();
  }, [marks]);

  if (err) return <p className="muted" style={{ fontSize: 11 }}>{err}</p>;
  return <div ref={box} style={{ width: "100%", height, position: "relative" }} />;
}

/* What the payload says about one conformer, in one line. */
/* What the payload says about one conformer.

   `verbose` is off by default and hides the explanation: how the construction
   is built, which conformer this is and what the Sterimol convention was. It
   does NOT hide the two warnings below, and that is deliberate. "This is not
   the structure the number came from" and the population note are not
   explanations of the picture, they are the reasons the picture would be
   misread without them - a Boltzmann value has no structure and a min or max
   is often reached in a conformer nothing populates. Hiding those by default
   would put the app back where `conformers.py` was written to stop it being.
   A refusal always shows, since there is nothing else on screen then. */
function ConformerNote({ d, verbose = false }) {
  if (d.status !== "ok") return <p className="muted" style={{ fontSize: 11 }}>{d.reason}</p>;
  return (
    <>
      {verbose && <p className="muted" style={{ fontSize: 11, marginTop: 4 }}>
        Showing {d.basis}.{" "}
        {d.n_conformers} conformer{d.n_conformers === 1 ? "" : "s"};
        this one carries {num(100 * (d.weight || 0), 0)}% of the Boltzmann weight
        {d.relative_energy_kcal > 0.001
          ? `, ${num(d.relative_energy_kcal, 2)} kcal/mol above the lowest`
          : ""}
        {d.n_for_90_percent ? `; ${d.n_for_90_percent} of them carry 90%` : ""}.
        {(d.site_atoms || []).length
          ? ` The ${(d.site_atoms || []).length === 1 ? "site atom is the large red one" : "site atoms are the large red ones"}, labelled ${(d.site_atoms || []).map(x => x.label).join(", ")}, taken from the numbering the descriptors were computed against.`
          : ""}
      </p>}
      {verbose && d.geometry && <p className="muted" style={{ fontSize: 11 }}>
        {BURIED_KINDS[d.geometry.kind]
          ? <>The blue wireframe is the sphere the buried volume is the
              fraction of; drawn on it, {d.geometry.text}, recomputed from the
              coordinates shown rather than read off the table, so a
              disagreement with the value on the card means this is not the
              conformer that value came from.{" "}
              {(d.geometry.occupancy || {}).note}{" "}
              {d.geometry.buried ? `The percentage is ${d.geometry.buried.method}.` : ""}
              {(d.geometry.frame || {}).note ? " " + d.geometry.frame.note : ""}
              {(d.geometry.frame || {}).source
                ? ` The frame comes from ${d.geometry.frame.source}.` : ""}</>
          // A surface carries no recomputed number, so it must not borrow the
          // sentence that promises one: its own note says why.
          : d.geometry.kind === "surface"
            ? <>Drawn in blue: {d.geometry.text}.</>
            : d.geometry.value === null || d.geometry.value === undefined
              ? <>{d.geometry.text}.</>
              : <>In blue, how the number is constructed: <b>{d.geometry.text}</b>,
                  recomputed from the coordinates shown rather than read off the
                  table, so a disagreement with the value on the card means this is
                  not the conformer that value came from.</>}
        {d.geometry.note ? ` ${d.geometry.note}` : ""}
        {d.geometry.sign_note ? ` ${d.geometry.sign_note}` : ""}
      </p>}
      {verbose && d.geometry && d.geometry.sterimol && !d.geometry.sterimol.error &&
        <p className="muted" style={{ fontSize: 11 }}>
          <span style={{ color: "#2e8b57" }}>&#9632;</span> L{" "}
          {num(d.geometry.sterimol.L.value, 2)} &#8491;{" "}
          <span style={{ color: "#7d3c98" }}>&#9632;</span> B5{" "}
          {num(d.geometry.sterimol.B5.value, 2)} &#8491;{" "}
          <span style={{ color: "#b9770e" }}>&#9632;</span> B1{" "}
          {num(d.geometry.sterimol.B1.value, 2)} &#8491;; the two cross arrows
          are {num(d.geometry.sterimol.b1_b5_angle, 0)}&#176; apart, over{" "}
          {d.geometry.sterimol.n_substituent_atoms} substituent atoms
          ({d.geometry.sterimol.convention}).{" "}
          <Info title="These arrows are a construction, not the column">
            <p className="hint">{d.geometry.sterimol.caveat}</p></Info>
        </p>}
      {verbose && d.geometry_note && <p className="muted" style={{ fontSize: 11 }}>
        {d.geometry_note}</p>}
      {d.match_note && <p className="muted" style={{ fontSize: 11 }}>
        {d.match_note}</p>}
      {d.population_note && <p className="muted" style={{ fontSize: 11 }}>
        {d.population_note}</p>}
      {d.is_placeholder && <p className="muted" style={{ fontSize: 11 }}>
        <b>This is not the structure the number came from</b> - there is no such
        structure for an ensemble average. It is the lowest-energy conformer,
        shown so the molecule can be looked at.</p>}
    </>
  );
}

/* The 3D view of the one or two molecules chosen in the gallery: side by side,
   or overlaid once the chemist has said which atoms correspond. */
function ConformerCompare({ runId, name, chosen, onRemove, onClear }) {
  const [data, setData] = useState({});
  const [mode, setMode] = useState("side");
  const [picks, setPicks] = useState({});
  // Off by default: the map recolours every atom, so leaving it on would hide
  // the element colouring a chemist reads the structure by.
  const [fukuiKind, setFukuiKind] = useState(colourKindFor(name));
  // Which orbital to draw, opened on the one the descriptor names: the NBO
  // an `nbo_*` column is about, else the frontier orbital it names.
  const [orb, setOrb] = useState(NBO_RE.test(String(name).split("::").pop()) ? "nbo"
    : /homo/i.test(String(name).split("::").pop()) ? "homo"
    : /lumo/i.test(String(name).split("::").pop()) ? "lumo" : "");
  const [orbData, setOrbData] = useState({});
  const [iso, setIso] = useState(0.04);
  // What to draw on top of the molecule. All four are the chemist's call: a
  // marked atom and a label box are help on a first look and clutter on a
  // tenth, and the wedge is only meaningful when the descriptor IS an angle,
  // so it starts on for one and off for the rest rather than always.
  const [show, setShow] = useState({
    atoms: true, labels: true, drops: true,
    wedge: /angle/i.test(String(name).split("::").pop()),
    // The van der Waals spheres that fill the buried-volume sphere. Off: they
    // are the quantity, and they also hide the molecule underneath, so it is
    // the one thing here that is turned on to answer a question and off again.
    vburSurface: false,
    // Which partition of the sphere to draw. `null` means "whatever the
    // descriptor is" - a plain %Vbur gets none, an octant column gets its
    // octants - so the control only has to be touched to ask for a partition
    // the descriptor did not name.
    vburPartition: null,
    vburAxes: true,
    // The explanation of the picture, off by default: it is several
    // paragraphs under every structure and with six of them on screen it is
    // most of the page. The warnings that stop the picture being misread are
    // not part of it and stay - see ConformerNote.
    notes: false,
    // Overlay only: each structure's own construction rather than the first
    // one's alone. On, because it is the comparison the overlay is for.
    allConstructions: true,
    // A vibrational descriptor's normal mode: moving, and as arrows.
    vibAnimate: true, vibArrows: true,
  });
  const toggle = k => setShow(p => ({ ...p, [k]: !p[k] }));
  // Side by side the alignment is opt-in: it is applied to the drawing, so
  // leaving it always on would shift a structure under the pointer with every
  // atom picked. The overlay is meaningless unaligned, so it always applies it.
  const [aligned, setAligned] = useState(false);
  // One camera over every side-by-side panel while the alignment is on, so the
  // structures are framed the same way and turning one turns them all. Without
  // it the coordinates agree and the pictures still do not.
  const link = useRef(makeViewLink()).current;
  // How see-through the overlaid structures are. Worth a control rather than a
  // constant: two structures want something quite different from six, and the
  // right value also depends on whether you are looking for where they agree
  // or for the one place they do not.
  const [opacity, setOpacity] = useState(OVERLAY_OPACITY);
  const key = chosen.join("|");

  useEffect(() => {
    let dead = false;
    chosen.forEach(smi => {
      if (data[smi]) return;
      api(`/api/runs/${runId}/conformer?name=${encodeURIComponent(name)}`
          + `&smiles=${encodeURIComponent(smi)}`)
        .then(r => { if (!dead) setData(p => ({ ...p, [smi]: r })); })
        .catch(e => { if (!dead) setData(p => ({ ...p, [smi]: { status: "error", reason: e.message } })); });
    });
    return () => { dead = true; };
  }, [runId, name, key]);

  // The orbitals are a few megabytes of cube per structure, so they are
  // fetched only once asked for, and only where a wavefunction is there.
  useEffect(() => {
    if (!orb) return;
    let dead = false;
    chosen.forEach(smi => {
      const d = data[smi];
      const which = orb === "nbo" ? "nbo" : "frontier", ck = `${which}|${smi}`;
      const have = which === "nbo" ? (d || {}).orbitals && d.orbitals.nbo_available
        : (d || {}).orbitals && d.orbitals.available;
      if (!have || orbData[ck]) return;
      setOrbData(p => ({ ...p, [ck]: { loading: true } }));
      api(`/api/runs/${runId}/orbitals?name=${encodeURIComponent(name)}`
          + `&smiles=${encodeURIComponent(smi)}&which=${which}`)
        .then(r => { if (!dead) setOrbData(p => ({ ...p, [ck]: r })); })
        .catch(e => { if (!dead) setOrbData(p => ({ ...p, [ck]: { ok: false, reason: e.message } })); });
    });
    return () => { dead = true; };
  }, [orb, runId, name, key, Object.keys(data).length]);

  // Above the early return below, because a hook cannot be conditional. The
  // lead is the first structure chosen; if it failed to load, `relink` falls
  // back to whichever viewer is there.
  useEffect(() => {
    link.setLinked(aligned && mode === "side" && chosen.length > 1, chosen[0]);
  }, [aligned, mode, key, link]);

  const loaded = chosen.map(smi => data[smi]);
  if (loaded.some(d => !d))
    return <p className="muted" style={{ fontSize: 12 }}>Loading geometry...</p>;

  const shown = chosen.filter((_, i) => loaded[i].status === "ok" && loaded[i].xyz);
  const pickOf = smi => picks[smi] || [];
  const addPick = (smi, ai) => setPicks(p => {
    const cur = p[smi] || [];
    return { ...p, [smi]: cur.includes(ai) ? cur.filter(x => x !== ai) : [...cur, ai] };
  });

  // The pairs are formed in the order the atoms were clicked: the nth pick on
  // one structure is matched with the nth on the reference, so an unequal
  // count leaves the extra picks unpaired rather than guessing a partner.
  // Everything is aligned onto the FIRST structure chosen, which is therefore
  // the one whose frame the others are read in.
  const ref = shown[0];
  const fits = {};
  const fitNotes = {};
  shown.slice(1).forEach(smi => {
    const n = Math.min(pickOf(ref).length, pickOf(smi).length);
    if (!n) {
      fitNotes[smi] = "no pairs of atoms picked yet, so this one is in its own "
        + "frame - click the same atom on it and on the first structure.";
      return;
    }
    try {
      fits[smi] = alignXyz(data[smi].xyz, pickOf(smi).slice(0, n),
                           data[ref].xyz, pickOf(ref).slice(0, n));
    } catch (e) { fitNotes[smi] = `The alignment could not be computed: ${e.message}`; }
  });
  const anyFit = Object.keys(fits).length > 0;
  // Once the alignment is applied the picked atoms have done their job, and
  // their markers are the largest spheres on the picture - sitting on exactly
  // the atoms the alignment was made to let you look at. So they stop being
  // drawn while it is on. The list of them stays in words underneath, and
  // switching the alignment off brings the markers back to be changed.
  const hidePicks = anyFit && (mode === "overlay" || aligned);
  // The frame each structure is drawn in: aligned when asked for, its own
  // otherwise. Side by side it is a choice, because re-fitting on every click
  // would move the structure a chemist is in the middle of picking atoms on.
  const useFit = smi => (smi !== ref && fits[smi]
                         && (mode === "overlay" || aligned)) ? fits[smi] : null;
  const xyzOf = smi => { const f = useFit(smi); return f ? f.xyz : data[smi].xyz; };
  const geomOf = smi => {
    const f = useFit(smi);
    return f ? moveGeometry(data[smi].geometry, f.place) : data[smi].geometry;
  };

  // One scale for both structures, so two molecules side by side are
  // comparable: a per-molecule maximum would colour a flat molecule as
  // strongly as a reactive one.
  const fukuiMax = (() => {
    if (!fukuiKind) return 0;
    let m = 0;
    shown.forEach(smi => (atomValues(data[smi], fukuiKind) || [])
      .forEach(v => { if (Math.abs(v) > m) m = Math.abs(v); }));
    return m;
  })();
  const fukuiFor = smi => {
    const values = atomValues(data[smi], fukuiKind);
    if (!values || !fukuiMax) return null;
    return { values, max: fukuiMax, kind: fukuiKind };
  };
  const anyFukui = shown.some(smi => (data[smi].fukui || {}).ok);
  const chargeKinds = CHARGE_KINDS.filter(([k]) =>
    shown.some(smi => atomValues(data[smi], k)));
  const anyVib = shown.some(smi => data[smi].vibration);
  const vibOf = smi => {
    const v = data[smi].vibration;
    return (v && v.ok && !useFit(smi)) ? v.displacements : null;
  };
  const isNbo = NBO_RE.test(String(name).split("::").pop());
  const wantsOrbitals = isNbo || ORBITAL_RE.test(String(name).split("::").pop())
    || shown.some(smi => (data[smi].orbitals || {}).available);
  const frontierAvailable = shown.some(smi => (data[smi].orbitals || {}).available);
  const nboAvailable = shown.some(smi => (data[smi].orbitals || {}).nbo_available);
  const canDraw = k => !k || (k === "nbo" ? nboAvailable : frontierAvailable);
  const orbAvailable = !!orb && canDraw(orb);
  const orbKey = smi => `${orb === "nbo" ? "nbo" : "frontier"}|${smi}`;
  const cubeOf = smi => {
    const o = orbData[orbKey(smi)];
    if (!orb || useFit(smi) || !o || !o.ok) return null;
    return ((o.orbitals || {})[orb] || {}).cube || null;
  };
  // The buried-volume controls are offered only for a buried-volume
  // descriptor, and the sector buttons only where a frame actually resolved:
  // a disabled button with a reason beats one that draws invented axes.
  const anyBuried = shown.some(smi => BURIED_KINDS[
    ((data[smi].geometry || {}).kind)]);
  const anyFrame = shown.some(smi => (data[smi].geometry || {}).frame);
  const frameNote = shown.map(smi => data[smi].vbur_frame_note).find(Boolean);
  const fukuiReason = shown.map(smi => (data[smi].fukui || {}).reason)
    .find(Boolean);

  const atomLabel = (smi, ai) => {
    const at = parseXyz(data[smi].xyz).atoms[ai];
    return at ? `${at.el}${ai + 1}` : `#${ai + 1}`;
  };

  return (
    <div className="card" style={{ marginBottom: 10, background: "#fff" }}>
      <div className="spread">
        <div style={{ fontSize: 12 }}>
          <b>3D structures</b>{" "}
          {chosen.map((smi, i) =>
            <span key={smi} className="tag" style={{ marginRight: 4 }}>
              {(data[smi] || {}).conformer || `structure ${i + 1}`}{" "}
              <button type="button" className="link" style={{ fontSize: 11 }}
                      onClick={() => onRemove(smi)}>remove</button>
            </span>)}
        </div>
        <button className="link" type="button" onClick={onClear}>close</button>
      </div>

      {shown.length >= 2 &&
        <div style={{ margin: "6px 0" }}>
          {[["side", "Side by side"], ["overlay", "Overlaid"]].map(([k, label]) =>
            <button type="button" key={k} onClick={() => setMode(k)}
                    className={`tag ${mode === k ? "blue" : ""}`}
                    style={{ cursor: "pointer", border: 0, marginRight: 4 }}>
              {label}</button>)}
          {mode === "side" &&
            <button type="button" onClick={() => setAligned(!aligned)}
                    disabled={!anyFit}
                    className={`tag ${aligned && anyFit ? "blue" : ""}`}
                    style={{ cursor: anyFit ? "pointer" : "default", border: 0,
                             marginLeft: 8, opacity: anyFit ? 1 : 0.5 }}
                    title={anyFit
                      ? "Puts the others in this structure's frame, locks the views together, and stops marking the picked atoms so the geometry can be seen."
                      : "Pick the same atom on two structures first."}>
              aligned to {(data[shown[0]] || {}).conformer || "the first"}</button>}
          {mode === "side" && aligned && anyFit &&
            <span className="muted" style={{ fontSize: 11, marginLeft: 8 }}>
              one camera over every panel - drag any of them and the rest
              follow, and the picked atoms are no longer marked so the geometry
              on them can be seen. Switch this off to change them.</span>}
          {mode === "overlay" &&
            <span style={{ marginLeft: 8, fontSize: 12, whiteSpace: "nowrap" }}>
              see-through{" "}
              <input type="range" min="10" max="100" step="5"
                     value={Math.round(100 * opacity)}
                     onChange={e => setOpacity(Number(e.target.value) / 100)}
                     style={{ verticalAlign: "middle", width: 110 }} />{" "}
              <span className="muted">{num(100 * opacity, 0)}%</span>
            </span>}
        </div>}
      {shown.length === 1 &&
        <p className="muted" style={{ fontSize: 11 }}>
          Add more molecules from the gallery below - up to {MAX_3D} - to compare
          them side by side or overlaid.</p>}

      {shown.length > 0 &&
        <div style={{ margin: "6px 0" }}>
          <span style={{ fontSize: 12, marginRight: 6 }}>Show:</span>
          {[["atoms", "atoms involved"], ["labels", "labels"],
            ["drops", "perpendiculars"], ["wedge", "angle between axes"],
            ["notes", "explanation"]]
            .concat(mode === "overlay" ? [["allConstructions", "every structure's construction"]] : [])
            .map(([k, text]) =>
              <button type="button" key={k} onClick={() => toggle(k)}
                      className={`tag ${show[k] ? "blue" : ""}`}
                      style={{ cursor: "pointer", border: 0, marginRight: 4 }}>
                {text}</button>)}
          <Info title="What is drawn on the structure">
            <p className="hint">
              <b>Atoms involved</b> marks the site the descriptor names in red,
              and for a Sterimol quantity the atom that sets each of L, B5 and
              B1 in that arrow's own colour.{" "}
              <b>Labels</b> are the boxes naming the atoms and the values.{" "}
              <b>Perpendiculars</b> drops a dashed line from the axis to the
              atom responsible for each width - the arrow gives the magnitude,
              this says whose it is.{" "}
              <b>Angle between axes</b> fills the sector between the B1 and B5
              arrows, with an arrowhead showing which way the sweep runs, so
              which of the two angles between them is meant can be seen rather
              than assumed. It starts on only for a descriptor that is itself
              an angle. The sector lies in the plane across the axis, so from
              the opening view it is often edge-on and reads as a line: turn
              the molecule to look down the axis and it opens out.{" "}
              <b>Explanation</b> is the prose under each structure - which
              conformer it is, how the construction is built, what the Sterimol
              convention was. It is off to start with. The two warnings stay
              whatever this is set to: that an ensemble average has no structure
              and this is a stand-in, and that a min or max can come from a
              conformer nothing populates. Those are not explanations of the
              picture, they are what stops it being read as something it is not.{" "}
              <b>Every structure's construction</b> is overlay-only: with it
              off, only the first structure's arrows are drawn.
            </p></Info>
        </div>}

      {anyBuried &&
        <div style={{ margin: "6px 0" }}>
          <span style={{ fontSize: 12, marginRight: 6 }}>Buried volume:</span>
          <button type="button" onClick={() => toggle("vburSurface")}
                  className={`tag ${show.vburSurface ? "blue" : ""}`}
                  style={{ cursor: "pointer", border: 0, marginRight: 4 }}>
            solid atoms inside the sphere</button>
          {[["", "as measured"], ["hemisphere", "hemispheres"],
            ["quadrant", "quadrants"], ["octant", "octants"]].map(([k, text]) =>
            <button type="button" key={k || "as"} disabled={!!k && !anyFrame}
                    onClick={() => setShow(p => ({ ...p, vburPartition: k || null }))}
                    className={`tag ${(show.vburPartition || "") === k ? "blue" : ""}`}
                    style={{ cursor: (!k || anyFrame) ? "pointer" : "default",
                             border: 0, marginRight: 4,
                             opacity: (!k || anyFrame) ? 1 : 0.5 }}>
              {text}</button>)}
          {anyFrame &&
            <button type="button" onClick={() => toggle("vburAxes")}
                    className={`tag ${show.vburAxes ? "blue" : ""}`}
                    style={{ cursor: "pointer", border: 0, marginRight: 4 }}>
              frame axes</button>}
          <Info title="The sphere, what fills it, and its sectors">
            <p className="hint">
              <b>Solid atoms inside the sphere</b> draws the van der Waals
              sphere of every atom that reaches into the measured one, at the
              radii the calculation itself used - so the buried fraction is
              the part of the wireframe these fill. Atoms the calculation
              excluded are not drawn at all, and the note under the structure
              names them. It is off to start with because it hides the
              molecule.{" "}
              <b>As measured</b> draws whatever the descriptor is: nothing for
              a plain %Vbur, its own octant for an octant column. The other
              three draw that partition of the same sphere whatever the
              descriptor is, with every sector's percentage recomputed from
              the geometry on screen - the sector the column names is filled
              in, the rest are numbers only.{" "}
              <b>Frame axes</b> are the x, y and z the sign labels are signs
              in. They are the calculation's own setting, not something that
              can be read off a structure, so where a library does not record
              them the three sector buttons are disabled and the note says
              what to add.
            </p></Info>
          {!anyFrame && frameNote &&
            <p className="muted" style={{ fontSize: 11, marginTop: 4 }}>
              {frameNote}</p>}
        </div>}

      {(anyFukui || fukuiReason || chargeKinds.length > 0) &&
        <div style={{ margin: "6px 0" }}>
          <span style={{ fontSize: 12, marginRight: 6 }}>Colour atoms by:</span>
          {[["", "off"]].concat(FUKUI_KINDS).concat(chargeKinds.map(([k, l]) => [k, `${l} q`]))
            .map(([k, label]) =>
            <button type="button" key={k || "off"}
                    disabled={!!k && !k.startsWith("q_") && !anyFukui}
                    onClick={() => setFukuiKind(k || null)}
                    className={`tag ${(fukuiKind || "") === k ? "blue" : ""}`}
                    style={{ cursor: "pointer", border: 0, marginRight: 4 }}>
              {label}</button>)}
          <Info title="Condensed Fukui indices">
            <p className="hint">
              Where the molecule reacts, one number per atom:
              f&#8314; where it accepts an electron (the electrophilic site),
              f&#8315; where it gives one up (the nucleophilic site),
              f&#8304; their mean (the radical site).
              {anyFukui ? ` ${(data[shown[0]].fukui || {}).definition}` : ""}
              {" "}They are drawn as coloured atoms and not as a surface,
              because a condensed index is a per-atom number: an isosurface
              would show a resolution the data does not have. The scale is
              symmetric about zero and shared by both structures, so a colour
              means the same thing on each.
              {anyFukui && (data[shown[0]].fukui || {}).alternative
                ? ` ${(data[shown[0]].fukui || {}).alternative.note}` : ""}
              {" "}The charge buttons colour the neutral molecule's atomic
              charges under each scheme the calculation wrote, on the same
              scale. The map opens on whichever one the descriptor itself is.
            </p></Info>
          {fukuiKind && fukuiMax
            ? <div className="muted" style={{ fontSize: 11, marginTop: 4 }}>
                <span style={{ display: "inline-block", width: 120, height: 10,
                               verticalAlign: "middle", marginRight: 6,
                               background: "linear-gradient(to right, #285afa, #fff, #e63c28)",
                               border: "1px solid #ddd" }} />
                {num(-fukuiMax, 3)} &#8230; 0 &#8230; {num(fukuiMax, 3)} e,
                over every atom of {shown.length === 1 ? "this structure" : "both structures"}.
              </div>
            : null}
          {!anyFukui && fukuiReason
            ? <div className="muted" style={{ fontSize: 11, marginTop: 4 }}>{fukuiReason}</div>
            : null}
        </div>}

      {anyVib &&
        <div style={{ margin: "6px 0" }}>
          <span style={{ fontSize: 12, marginRight: 6 }}>Normal mode:</span>
          {[["vibAnimate", "animate"], ["vibArrows", "displacement arrows"]].map(([k, text]) =>
            <button type="button" key={k} onClick={() => toggle(k)}
                    className={`tag ${show[k] ? "blue" : ""}`}
                    style={{ cursor: "pointer", border: 0, marginRight: 4 }}>
              {text}</button>)}
          <Info title="Which vibration this is">
            <p className="hint">The descriptor is the frequency (or amplitude)
              of one normal mode: among the modes in a frequency window, the one
              that moves this pair of atoms the most. The column records only the
              frequency, so the mode is found again by matching this conformer's
              own value against its frequency calculation - to within 1 cm&#8315;&#185;,
              or nothing is shown. Arrows are the mass-weighted mode vector, so a
              hydrogen moves further than the carbon it is on. Not drawn on a
              structure aligned onto another, whose frame has been turned.</p></Info>
          {shown.map(smi => {
            const v = data[smi].vibration;
            if (!v) return null;
            return <div key={smi} className="muted" style={{ fontSize: 11, marginTop: 2 }}>
              {data[smi].conformer}:{" "}
              {v.ok
                ? <>mode at <b>{num(v.frequency_cm, 1)} cm&#8315;&#185;</b>
                    {v.ir_intensity_km_mol !== null && v.ir_intensity_km_mol !== undefined
                      ? `, IR ${num(v.ir_intensity_km_mol, 1)} km/mol` : ""}
                    {" "}(this conformer's own {v.frequency_column})</>
                : v.reason}</div>;
          })}
        </div>}

      {shown.some(smi => data[smi].dipole) &&
        <div className="muted" style={{ fontSize: 11, margin: "6px 0" }}>
          <span style={{ color: DIPOLE_COLOUR }}>&#9632;</span> Dipole moment of the
          whole molecule, drawn from its centre of mass, pointing from the negative
          end to the positive one (physics convention), {DIPOLE_SCALE} &#8491; per
          debye.{" "}
          {shown.map(smi => {
            const dp = data[smi].dipole;
            return dp ? <span key={smi}>{data[smi].conformer}:{" "}
              {dp.ok ? `${num(dp.total, 2)} D` : dp.reason}{" "}</span> : null;
          })}
          A column such as dipole_x_C1-Cl-C2 is one component of it in a frame
          built on the three marked atoms.</div>}

      {wantsOrbitals && shown.length > 0 &&
        <div style={{ margin: "6px 0" }}>
          <span style={{ fontSize: 12, marginRight: 6 }}>Orbital:</span>
          {[["", "off"], ...(isNbo ? [["nbo", "this NBO"]] : []),
            ["homo", "HOMO"], ["lumo", "LUMO"]].map(([k, label]) =>
            <button type="button" key={k || "off"} disabled={!canDraw(k)}
                    onClick={() => setOrb(k)}
                    className={`tag ${orb === k && canDraw(k) ? "blue" : ""}`}
                    style={{ cursor: canDraw(k) ? "pointer" : "default",
                             border: 0, marginRight: 4,
                             opacity: canDraw(k) ? 1 : 0.5 }}>
              {label}</button>)}
          {orb && orbAvailable &&
            <span style={{ marginLeft: 8, fontSize: 12, whiteSpace: "nowrap" }}>
              isovalue{" "}
              <input type="range" min="0.01" max="0.10" step="0.005" value={iso}
                     onChange={e => setIso(Number(e.target.value))}
                     style={{ verticalAlign: "middle", width: 110 }} />{" "}
              <span className="muted">{num(iso, 3)} a.u.</span>
            </span>}
          <Info title="How the orbital is drawn">
            <p className="hint">The surface where the orbital equals plus (blue)
              and minus (orange) the isovalue. It comes from the conformer's own
              wavefunction: cube files the calculation wrote, or ORCA's JSON
              wavefunction (singlepoint.json) or a Molden file evaluated here.
              The NBO comes from singlepoint_nbo.json, ORCA's stored NBOs, and
              is the one the column names on this conformer: its rank counted
              from the highest occupied NBO, on the column's atoms. An
              evaluated orbital is only drawn after a check that the
              conventions were read right - with the basis as built, it and
              its neighbours in the same set must each have norm 1 and be
              orthogonal - so a convention mistake is refused with the numbers
              instead of drawn as a plausible wrong surface. A core (CR) NBO is
              tighter than the 0.21 Å grid, so its surface is coarse or
              absent.</p>
            <p className="hint">An NBO column is named by a position in the NBO
              list (hm = below, lp = above the highest-numbered NBO with
              occupancy of at least 0.1), not by a chemical orbital. NBO numbers
              are not in energy order, and that reference NBO can itself be an
              antibond, so one column can name different kinds of orbital in
              different molecules. The line under the structures counts the
              kinds it holds across the library.</p></Info>
          {!canDraw(orb || (isNbo ? "nbo" : "homo")) &&
            <div className="muted" style={{ fontSize: 11, marginTop: 4 }}>
              {(orb || (isNbo ? "nbo" : "homo")) === "nbo"
                ? (data[shown[0]].orbitals || {}).nbo_note
                : (data[shown[0]].orbitals || {}).note}</div>}
          {isNbo && shown.map(smi => {
            const nb = data[smi].nbo;
            if (!nb) return null;
            return <div key={`nbo-${smi}`} style={{ fontSize: 12, marginTop: 4 }}>
              <b>{data[smi].conformer}:</b>{" "}
              {nb.label ? <>{nb.label}, {num(nb.energy_hartree, 5)} Eh</> : nb.reason}</div>;
          })}
          {isNbo && shown.length > 0 && ((data[shown[0]].nbo || {}).library || {}).sentence &&
            <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>
              {data[shown[0]].nbo.library.sentence}</div>}
          {orb && shown.map(smi => {
            const o = orbData[orbKey(smi)];
            if (!o) return null;
            // Already said on the NBO line above.
            if (orb === "nbo" && !o.ok && data[smi].nbo && !data[smi].nbo.label) return null;
            const one = (o.orbitals || {})[orb] || {};
            return <div key={smi} className="muted" style={{ fontSize: 11, marginTop: 2 }}>
              {data[smi].conformer}:{" "}
              {o.loading ? "computing the orbital..."
                : o.ok ? <>{orb === "nbo" ? one.label : orb.toUpperCase()}
                    {one.energy_hartree !== null && one.energy_hartree !== undefined
                      ? ` at ${num(27.211386 * one.energy_hartree, 2)} eV` : ""}
                    , {o.source}</>
                : o.reason}</div>;
          })}
        </div>}

      {mode === "overlay" && shown.length >= 2
        ? <>
            <MolCanvas height={340} show={show} models={shown.map((smi, i) => ({
              xyz: xyzOf(smi),
              colour: OVERLAY_COLOURS[i % OVERLAY_COLOURS.length],
              opacity,
              siteAtom: data[smi].site_atom,
              // Only the reference's construction is drawn: one set of arrows
              // is the point of comparison, and six overlaid would be a mess.
              // Every structure's own construction, each already moved into
              // the frame its own coordinates are drawn in by `geomOf`, so an
              // arrow always belongs to the molecule it is sitting on. Before
              // `moveGeometry` existed only the reference could be drawn,
              // because the others' arrows would have been left in the frame
              // the structure no longer had.
              marks: (show.allConstructions || smi === ref) ? data[smi].site_atoms : null,
              geometry: (show.allConstructions || smi === ref) ? geomOf(smi) : null,
              picks: hidePicks ? []
                : pickOf(smi).slice(0, (fits[smi] || {}).nPairs
                                       || pickOf(ref).length),
            }))} />
            <p className="muted" style={{ fontSize: 11 }}>
              {shown.map((smi, i) =>
                <span key={smi} style={{ marginRight: 10 }}>
                  <span style={{ color: "#" + OVERLAY_COLOURS[i % OVERLAY_COLOURS.length].slice(2) }}>
                    &#9632;</span>{" "}{data[smi].conformer}
                  {smi === ref ? " (the frame)" : ""}</span>)}
              {" "}Drawn at {num(100 * opacity, 0)}% so the ones behind stay
              visible.{" "}
              {show.allConstructions
                ? <>Every structure's own construction is drawn, each in the
                    frame that structure is drawn in; the arrows keep their own
                    colours (L, B5, B1) rather than the molecule's, so read
                    which molecule an arrow belongs to from where it starts.</>
                : <>Only the first structure's construction is drawn.</>}
              {" "}The reactivity map is not drawn here: the flat colour per
              molecule is what tells them apart, and a per-atom colour would
              take it away. It is on each structure under "Side by side".
            </p>
            {show.notes && shown.slice(1).map(smi => {
              const f = fits[smi];
              return <p key={smi} className="muted" style={{ fontSize: 11 }}>
                {data[smi].conformer}:{" "}
                {f
                  ? <>{f.nPairs} pair{f.nPairs === 1 ? "" : "s"} of atoms, which
                      fix {f.fixes} The picked atoms sit {num(f.rmsd, 3)} &#8491;
                      apart on average after the fit - over those atoms alone,
                      saying nothing about the rest of the molecule, so a large
                      value means they were paired with atoms that do not
                      correspond.</>
                  : fitNotes[smi]}</p>;
            })}
          </>
        : <div style={{ display: "flex", flexWrap: "wrap", gap: 12 }}>
            {chosen.map(smi => {
              const d = data[smi];
              return (
                <div key={smi} style={{ flex: "1 1 300px", minWidth: 280 }}>
                  <div style={{ fontSize: 12 }}>
                    <b>{d.conformer || "3D structure"}</b>
                    {shown.length > 1 && smi === ref
                      ? <span className="muted"> - the frame the others are put in</span>
                      : null}
                    {useFit(smi)
                      ? <span className="muted"> - aligned on {useFit(smi).nPairs}{" "}
                          pair{useFit(smi).nPairs === 1 ? "" : "s"}</span>
                      : null}
                  </div>
                  {d.status === "ok" && d.xyz
                    ? <>
                        <MolCanvas models={[{ xyz: xyzOf(smi), siteAtom: d.site_atom,
                                              marks: d.site_atoms, geometry: geomOf(smi),
                                              fukui: fukuiFor(smi),
                                              vibration: vibOf(smi),
                                              dipole: (d.dipole && d.dipole.ok && !useFit(smi)) ? d.dipole : null,
                                              cube: cubeOf(smi), iso,
                                              cubeKey: cubeOf(smi) ? `${smi}|${orb}|${iso}` : null,
                                              picks: hidePicks ? [] : pickOf(smi),
                                              pickable: true }]}
                                   show={show} link={link} linkId={smi}
                                   onPick={(_, ai) => addPick(smi, ai)} />
                        {useFit(smi) && show.notes &&
                          <div className="muted" style={{ fontSize: 11 }}>
                            Drawn in {(data[ref] || {}).conformer || "the first"}'s
                            frame, and turned with it: {useFit(smi).fixes}{" "}
                            The picked atoms sit {num(useFit(smi).rmsd, 3)} &#8491;
                            apart after the fit.
                          </div>}
                        {(show.notes || pickOf(smi).length > 0) &&
                        <div className="muted" style={{ fontSize: 11 }}>
                          Alignment atoms, in the order picked:{" "}
                          {pickOf(smi).length
                            ? pickOf(smi).map((ai, k) =>
                                <span key={ai} style={{ marginRight: 6 }}>
                                  {k + 1}. {atomLabel(smi, ai)}</span>)
                            : <>none yet - click an atom to add it, and again to take it off.</>}
                          {pickOf(smi).length
                            ? <> <button type="button" className="link"
                                         onClick={() => setPicks(p => ({ ...p, [smi]: [] }))}>
                                  clear</button>
                                {hidePicks
                                  ? <span className="muted"> - not marked on the
                                      structure while the alignment is on</span>
                                  : null}</>
                            : null}
                        </div>}
                      </>
                    : null}
                  <ConformerNote d={d} verbose={show.notes} />
                </div>
              );
            })}
          </div>}
    </div>
  );
}

/* Where on the molecules the descriptor is measured.

   Three things, in the order the question is asked: a schematic of what the
   quantity IS, the common core the run's molecules share, then every train and
   hold-out molecule with the site marked and its value shown.

   Every caveat here comes from the payload - which library recorded the site,
   why an atom could not be marked, which molecules the core does not match -
   because the backend is the only place that knows which branch ran. */
function DescriptorStructures({ runId, name, candidateId, setError }) {
  const [d, setD] = useState(null);
  // Several molecules at a time, up to the number of colours the overlay can
  // tell apart: the question a gallery raises is "how do these differ", and a
  // pair is only the smallest version of it.
  const [chosen3D, setChosen3D] = useState([]);
  useEffect(() => {
    let dead = false;
    setD(null);
    setChosen3D([]);
    api(`/api/runs/${runId}/descriptor-map?name=${encodeURIComponent(name)}`
        + (candidateId ? `&candidate_id=${encodeURIComponent(candidateId)}` : ""))
      .then(r => { if (!dead) setD(r); })
      .catch(e => { if (!dead) setError(e.message); });
    return () => { dead = true; };
  }, [runId, name, candidateId]);
  if (!d) return <p className="muted">Drawing {name.split("::").pop()}...</p>;

  const site = d.site || {};
  const core = d.core || {};
  const sch = d.schematic;
  const conf = d.conformers || {};
  const canShow3D = !!conf.ok;
  const marked = {
    resolved: "marked in red on every structure",
    ambiguous: "the library's pattern matches more than one atom, so every match is marked in pale orange",
    absent: "no atom to mark on these structures",
    unreadable: "could not be marked",
    unmapped: "not marked",
  }[site.status] || "not marked";

  return (
    <div style={{ marginTop: 6 }}>
      {/* Both explanations are closed on arrival: a chemist opening the
          Structures tab is after the gallery, and a schematic plus a common
          core pushed it below the fold every time. */}
      <details style={{ marginBottom: 14 }}>
        <summary>What this quantity is</summary>
        {sch
          ? <div style={{ marginTop: 6 }}>
              <img src={sch.url} alt={sch.caption} style={{ maxWidth: "100%",
                   border: "1px solid #e4e8ee", borderRadius: 4, background: "#fff" }} />
              <p className="muted" style={{ marginTop: 4 }}>
                {sch.caption} <span style={{ opacity: 0.75 }}>Figure: {sch.source}.</span></p>
            </div>
          : <p className="muted">
              There is no schematic for this descriptor family yet, so the
              description above is all there is to say about the quantity
              itself.</p>}
      </details>

      <details style={{ marginBottom: 14 }}>
        <summary>What the molecules have in common</summary>
        {core.svg && <div style={{ marginTop: 6 }}>
          <div style={{ border: "1px solid #e4e8ee", borderRadius: 4, background: "#fff",
                        display: "inline-block" }}
               dangerouslySetInnerHTML={{ __html: core.svg }} />
          <p className="muted">
            {core.n_atoms} atoms, shared by {core.n_matched} of {core.n_molecules}{" "}
            {core.n_molecules === 1 ? "molecule" : "molecules"} in this model's
            training and hold-out sets. Every structure below is drawn in this frame,
            with the core shaded blue, so the site sits in the same place on each.
            {core.note ? ` ${core.note}` : ""}</p>
          {(core.unmatched || []).length > 0 && <p className="muted">
            Not matched by it: {core.unmatched.join(", ")}.</p>}
        </div>}

        {!core.svg && <p className="muted" style={{ marginTop: 6 }}>
          <b>No common core.</b> {core.note || ""} Each structure below is therefore
          laid out on its own, so the site is not in the same place on every
          card.</p>}
      </details>

      <h4 style={{ margin: "0 0 4px" }}>
        {d.n_train_molecules} training and {d.n_test_molecules} hold-out{" "}
        {d.n_total_molecules === 1 ? "molecule" : "molecules"}</h4>
      <p className="muted">
        {site.token
          ? <>Site <b>{site.token}</b>: {marked}.{site.map_source
              ? ` Which atom that is comes from ${site.map_source}.` : ""}</>
          : "This descriptor's name carries no site, so nothing is marked on the structures."}
        {site.note ? ` ${site.note}` : ""}
        {d.truncated ? ` Only the first ${(d.molecules || []).length} are drawn.` : ""}
        {d.used_by_this_model === false
          ? " The split marked below is that of the best-ranked model, which does not itself use this descriptor."
          : ""}
      </p>
      {canShow3D
        ? <p className="muted">
            {conf.n_conformers} conformers over {conf.n_molecules} molecules are
            connected, so the geometry behind each value can be opened.
            {conf.pruning_note ? ` ${conf.pruning_note}` : ""}
            {conf.per_conformer_note ? ` ${conf.per_conformer_note}` : ""}</p>
        : conf.reason
          ? <p className="muted">{conf.reason}</p>
          : null}
      {chosen3D.length > 0 &&
        <ConformerCompare runId={runId} name={name} chosen={chosen3D}
                          onRemove={smi => setChosen3D(chosen3D.filter(s => s !== smi))}
                          onClear={() => setChosen3D([])} />}
      <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
        {(d.molecules || []).map(m =>
          <div key={m.smiles} style={{
                 border: "1px solid " + (m.split === "hold-out" ? "#d85436" : "#e4e8ee"),
                 borderRadius: 4, padding: 6, background: "#fff", width: 252 }}>
            <div dangerouslySetInnerHTML={{ __html: m.svg }} />
            <div className="spread" style={{ fontSize: 12 }}>
              <span>{m.value === null || m.value === undefined
                ? <span className="muted">no value</span>
                : <b>{num(m.value, 4)}</b>}</span>
              <span className={m.split === "hold-out" ? "tag fail" : "muted"}>
                {m.split}</span>
            </div>
            {m.site_status !== "resolved" && m.site_reason &&
              <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>
                {m.site_reason}</div>}
            {canShow3D && m.conformer_key && (() => {
              const on = chosen3D.includes(m.smiles);
              const full = !on && chosen3D.length >= MAX_3D;
              return <button type="button" className="link"
                             style={{ fontSize: 11, opacity: full ? 0.5 : 1 }}
                             disabled={full}
                             title={full ? `${MAX_3D} structures are already shown; remove one first. The overlay tells them apart by colour and there are ${MAX_3D} colours.` : ""}
                             onClick={() => setChosen3D(on
                               ? chosen3D.filter(s => s !== m.smiles)
                               : [...chosen3D, m.smiles])}>
                {on ? "remove from the 3D view"
                    : full ? `${MAX_3D} already shown`
                    : chosen3D.length >= 1 ? "add to the 3D view"
                    : "show the 3D structure"}</button>;
            })()}
          </div>)}
      </div>
    </div>
  );
}

/* How much of a descriptor's variation across molecules is the molecules, and
   how much is which conformer the search happened to find. The band comes from
   the backend's ICC; the wording does too, so the interface cannot describe a
   verdict the decomposition did not reach. */
const SPREAD_BAND = {
  resolved: { cls: "pass", label: "varies between molecules" },
  marginal: { cls: "borderline", label: "part conformer noise" },
  conformer_dominated: { cls: "fail", label: "conformer-dominated" },
  unavailable: { cls: "untested", label: "no conformer data" },
};

function SpreadBadge({ spread, withIcc = true }) {
  if (!spread) return null;
  const band = SPREAD_BAND[spread.verdict] || SPREAD_BAND.unavailable;
  return (
    <span className={`tag ${band.cls}`} title={spread.note || ""}>
      {band.label}
      {withIcc && spread.icc != null ? ` - ICC ${num(spread.icc, 2)}` : ""}
    </span>
  );
}

/* The conformer view of one of a model's descriptors. One strip per molecule,
   so the ICC above it is readable rather than taken on trust. */
function ConformerSpread({ runId, name, setError }) {
  const [data, setData] = useState(null);
  useEffect(() => {
    setData(null);
    api(`/api/runs/${runId}/descriptor-spread?name=${encodeURIComponent(name)}`)
      .then(setData).catch(e => setError(e.message));
  }, [runId, name]);
  if (!data) return <p className="muted">Measuring the conformer spread of {name.split("::").pop()}...</p>;
  if (!data.ok) return <p className="muted">{data.reason}</p>;
  const p = data.profile || {};
  const plot = data.plot || {};
  return (
    <div>
      <div className="spread" style={{ alignItems: "baseline" }}>
        <h4 style={{ margin: "4px 0" }}>{name.split("::").pop()}</h4>
        <SpreadBadge spread={p} />
      </div>
      <p className="muted">{p.note}</p>
      {p.search_size_note && <p className="muted"><b>Also:</b> {p.search_size_note}</p>}
      <Info lead={`Measured over ${data.n_molecules} molecule(s) of this run and ${data.n_conformers} conformer(s) of theirs.`}>
        <p>A condensed descriptor is one number standing in for a whole conformer
          ensemble. Two spreads compete inside it: how far apart different
          molecules sit (the part a model can learn from) and how far one
          molecule's own conformers scatter (a property of the conformer search).
          Their ratio is the intraclass correlation,
          ICC = s&sup2;<sub>between</sub> / (s&sup2;<sub>between</sub> + s&sup2;<sub>within</sub>).
          At or above {num(data.thresholds.resolved, 2)} the condensed value is a
          property of the molecule; below {num(data.thresholds.marginal, 2)} it
          says more about which conformers were found.</p>
        <p>This is a flag, not a verdict on the model. A conformer-dominated
          descriptor that still survives the permutation test is a finding - it
          is a reason to look here first, not a reason to delete it.</p>
      </Info>
      {plot.script
        ? <>
            <BokehBox payload={plot} />
            <p className="muted">
              Each row is one molecule: the bar is the full range its conformers
              span, each dot is one conformer with its area set by Boltzmann
              weight, and the red diamond is the _{p.condensation} value the
              database ships. If the bars are longer than the staircase the
              diamonds climb, the condensation is mostly conformer noise.
              {plot.omitted_note ? ` ${plot.omitted_note}` : ""}
            </p>
          </>
        : <p className="muted">{plot.reason}</p>}
    </div>
  );
}

/* The three views of one descriptor, behind one click on its name: the numbers
   (where the molecules sit along it), the chemistry (what it is and where on
   the molecule it is measured), and the conformers (how much of the first view
   is the molecules rather than the ensemble each point was condensed from). */
function DescriptorView({ runId, name, candidateId, setError, onClose }) {
  const [tab, setTab] = useState("distribution");
  return (
    <div className="card" style={{ marginTop: 10, background: "#fafbfc" }}>
      <div className="spread">
        <div>
          {[["distribution", "Distribution"], ["structures", "Structures"],
            ["conformers", "Conformers"]].map(([k, label]) =>
            <button type="button" key={k} onClick={() => setTab(k)}
                    className={`tag ${tab === k ? "blue" : ""}`}
                    style={{ cursor: "pointer", border: 0, marginRight: 4 }}>
              {label}</button>)}
        </div>
        <button className="link" type="button" onClick={onClose}>close</button>
      </div>
      {tab === "distribution"
        ? <DescriptorPanel runId={runId} name={name} setError={setError} bare />
        : tab === "conformers"
        ? <ConformerSpread runId={runId} name={name} setError={setError} />
        : <DescriptorStructures runId={runId} name={name} candidateId={candidateId}
                                setError={setError} />}
    </div>
  );
}

// The settings the estimator itself was given, which until now appeared only
// inside the equation caption - so a model family with no equation (kNN, a
// tree, a Gaussian process) showed its hyperparameters nowhere on this card.
function ModelSettings({ model, metric }) {
  const chosen = Object.entries(model.hyperparameters || {});
  const also = model.hyperparameters_also_tried || [];
  return (
    <>
      <Info title="Settings" level="h3"
            lead={chosen.length
              ? `${chosen.length} setting(s) on the estimator itself.`
              : null}>
        <p>These are the estimator&rsquo;s own hyperparameters, not the
          descriptors and not the workflow. They are not tuned in an inner loop:
          the whole grid is scored and then ranked by the same cross-validated
          figure it reports, so the winning setting carries a winner&rsquo;s
          curse. Judge the model on the hold-out and the p-value, and treat a
          grid whose members score far apart as a sign the setting matters more
          than the chemistry.</p>
        <p>Scaling is not one of these. It belongs to the preprocessing recipe
          and is fitted inside each fold; a model that needs it cannot be run
          with the &ldquo;no preprocessing&rdquo; recipe at all.</p>
      </Info>
      {chosen.length > 0
        ? <table className="grid"><tbody>
            {chosen.map(([k, v]) => <tr key={k}>
              <td>{k}</td><td><b>{String(v)}</b></td></tr>)}
          </tbody></table>
        : <p className="muted">None - {model.model_label} is fitted directly, so
          nothing here was tuned and nothing could have been chosen
          differently.</p>}
      {also.length > 0 && <>
        <p className="hint">The rest of the grid: same family and the same
          descriptors, other settings, each scored and folded into this one.</p>
        <table className="grid">
          <thead><tr><th>settings</th><th>CV R&sup2;</th>
            <th title="Negative means this setting scored worse than the one kept.">
              against the one kept</th></tr></thead>
          <tbody>{also.map((h, i) => {
            const d = (h.cv_r2 !== undefined && h.cv_r2 !== null
                       && model.cv_r2 !== undefined && model.cv_r2 !== null)
              ? h.cv_r2 - model.cv_r2 : null;
            return <tr key={i}>
              <td>{Object.entries(h.hyperparameters || {})
                     .map(([k, v]) => `${k}=${v}`).join(", ") || "defaults"}</td>
              <td>{h.cv_r2 !== undefined && h.cv_r2 !== null
                     ? num(h.cv_r2, 3) : <span className="muted">unscored</span>}</td>
              <td className="muted">{d === null ? "-"
                : `${d >= 0 ? "+" : "−"}${Math.abs(d).toFixed(3)}`}</td>
            </tr>;
          })}</tbody>
        </table>
        <p className="hint">Ranked on {metric}; the CV R&sup2; is shown beside it
          because that is the figure the rest of this card reports.</p>
      </>}
    </>
  );
}

const PLOT_KINDS = [
  ["parity", "predicted vs measured"],
  ["residuals", "residuals"],
  ["permutation_null", "y-randomisation"],
  ["descriptor_correlation", "descriptor correlation"],
  ["refinement_trials", "descriptor swaps"],
];

function ModelCard({ res, model, runId, onSaved, setError, startOpen,
                    onRefresh }) {
  // Closed unless the page is about this one model: the detail of the
  // top-ranked model used to be open on arrival, which is the one thing on the
  // results page a chemist had not asked to see.
  const [open, setOpen] = useState(!!startOpen);
  const [plot, setPlot] = useState("parity");
  const [interactive, setInteractive] = useState(false);
  const printing = useContext(PrintContext);
  // Pre-filled, not forced: the placeholder used to be an example nobody could
  // act on, so every saved model was called whatever was quickest to type.
  const suggested = defaultModelName(res, model);
  const [name, setName] = useState(suggested);
  useEffect(() => { setName(suggested); }, [model.candidate_id]);
  const v = model.validity;
  const eq = model.coefficients;
  const [desc, setDesc] = useState(null);
  // the selection record for the workflow this candidate came from, so the card
  // can explain its own descriptor count rather than leaving it a mystery
  const sel = ((res.workflows || []).find(w => w.workflow_id === model.workflow_id)
               || {}).selection;

  const save = async () => {
    try {
      onSaved(await post(`/api/runs/${runId}/save-model`, {
        candidate_id: model.candidate_id,
        name: name || `${res.outcome}-${model.model}-rank${model.rank}`,
      }));
    } catch (e) { setError(e.message); }
  };

  // Every linear estimator has coefficients, so every one can be written as an
  // equation - but only MVLR's are least-squares estimates. Ridge, LASSO and the
  // elastic net shrink theirs toward zero by the penalty, and PLS projects onto
  // latent components first, so the same line means a different thing under
  // each and the caption says which.
  const EQ_NOTE = {
    ols: "Least-squares fit (MVLR).",
    ridge: "Ridge coefficients: shrunk toward zero by the L2 penalty, so they are NOT least-squares estimates.",
    lasso: "LASSO coefficients: shrunk and sparsified by the L1 penalty, so they are NOT least-squares estimates.",
    elasticnet: "Elastic-net coefficients: shrunk by the mixed penalty, so they are NOT least-squares estimates.",
    pls: "PLS regression coefficients, via latent components, not a least-squares fit on these descriptors.",
  };
  const equation = eq ? `${res.outcome} = ${num(eq.intercept, 3)}` +
    Object.entries(eq.terms).map(([k, c]) =>
      ` ${c >= 0 ? "+" : "-"} ${Math.abs(c).toFixed(3)}*${k.split("::").pop()}`).join("") +
    `\n\n${EQ_NOTE[model.model] || "Linear coefficients."}` +
    (Object.keys(model.hyperparameters || {}).length
      ? ` (${Object.entries(model.hyperparameters).map(([k, v]) => `${k}=${v}`).join(", ")}).`
      : "") +
    " On standardised descriptors, so the coefficients are comparable with each other" +
    " and cannot be applied to raw values." : null;

  return (
    <div className={`model ${model.rank === 1 ? "top" : ""}`}>
      <div className="spread">
        <div>
          <b>#{model.rank} {model.model_label}</b>{" "}
          <span className={`tag ${v.verdict}`}>{v.verdict}</span>
          <span className="tag blue">{model.n_features} descriptors</span>
          <div className="muted">{model.workflow_label}</div>
        </div>
        <button className="ghost" onClick={() => setOpen(!open)}>
          {open ? "Hide detail" : "Show detail"}</button>
      </div>

      {open && <>
        <h3>Look at it</h3>
        {/* On screen one plot at a time, chosen; on paper all of them, because a
            PDF cannot be re-pointed at the others later. The interactive parity
            plot is a canvas and prints unreliably, so print takes the static
            one the run already wrote. */}
        {printing
          ? PLOT_KINDS.map(([k, label]) => <div key={k} className="printplot">
              <p className="hint">{label}</p>
              <PlotBox runId={runId} kind={k} candidateId={model.candidate_id} />
            </div>)
          : <>
        <div className="row">
          <select value={plot} onChange={e => setPlot(e.target.value)}>
            {PLOT_KINDS.map(([k, label]) =>
              <option key={k} value={k}>{label}</option>)}
          </select>
          {plot === "parity" &&
            <Pick on={interactive} onClick={() => setInteractive(!interactive)}
              label="Interactive"
              desc="Hover a point to see which molecule it is, with its structure.
                    Click a legend entry to hide that set." />}
        </div>
        {plot === "parity" && interactive
          ? <BokehBox path={`/api/runs/${runId}/interactive?candidate_id=${model.candidate_id}`}
              caption="Hover for the molecule and its structure; the legend toggles each set." />
          : <PlotBox runId={runId} kind={plot} candidateId={model.candidate_id} />}
        </>}

        <div className="metrics">
          {/* Lead with the honest number. Where descriptor swapping fired, the
              model's own cv_r2 is the maximum of the swaps it tried, so the
              procedure-level estimate from before refinement is the one to read. */}
          <div className="metric">
            <b>{num(model.cv_r2, 2)}
              {model.cv_r2_is_optimised &&
                <span className="muted" title={CV_OPTIMISED_TIP}> *</span>}</b>
            <span title={CV_NESTED_TIP + (model.cv_r2_is_optimised
              ? " " + CV_OPTIMISED_TIP : "")}>
              cross-validated R2 (nested){model.cv_r2_is_optimised
                ? ", after swaps" : ""}</span></div>
          {(model.cv || {}).n_repeats > 1 && model.cv_r2_std > 0 &&
            <div className="metric"><b>&plusmn;{num(model.cv_r2_std, 2)}</b>
              <span title="Standard deviation of the cross-validated R2 across fold
  assignments. The assignment is arbitrary, so this is the uncertainty the headline
  number carries before anything about the model is considered.">
                over {model.cv.n_repeats} fold assignments</span></div>}
          {(model.cv || {}).folds >= model.n_train &&
            <div className="metric"><b>LOO</b>
              <span title="Leave one out: every molecule or reaction is predicted once by a
  model that never saw it. There is no fold assignment to choose, so this number
  reproduces exactly and carries no arbitrary component.">
                one at a time</span></div>}
          {model.cv_r2_selection_outside !== null &&
           model.cv_r2_selection_outside !== undefined &&
            <div className="metric">
              <b>{num(model.cv_r2_selection_outside, 2)}</b>
              <span title={CV_OUTSIDE_TIP}>
                CV R2 if selection sat outside</span></div>}
          <div className="metric">
            <b>{num(model.test ? (model.test.q2_external ?? model.test.r2) : null, 2)}</b>
            <span title="R2 on the held-out rows referenced to the TRAINING mean
  (external Q2). This is the statistic the verdict uses.">hold-out Q2 (vs training mean)</span></div>
          {/* Both, side by side, because on real data they have differed by 0.63 -
              one saying the model explains 40% of the variance and the other that it
              is worse than predicting the average. Showing one and plotting the other
              is how that went unnoticed. This is also the one comparable with a
              published R2_test, since sklearn's r2_score references the test mean. */}
          <div className="metric">
            <b>{num(model.test ? model.test.r2 : null, 2)}</b>
            <span title="R2 on the held-out rows referenced to the TEST SET's own
  mean - what sklearn's r2_score reports, so this is the number comparable with a
  published R2_test. It is usually the harsher of the two.">hold-out R2 (vs test mean)</span></div>
          <div className="metric"><b>{num(model.cv && model.cv.rmse, 1)}</b>
            <span title="Root mean squared error of the same pooled out-of-fold
  predictions, averaged over the same fold assignments as the R2 beside it. It used
  to come from the first assignment only, so a single-assignment error sat next to a
  many-assignment R2.">CV RMSE</span></div>
          <div className="metric">
            <b>{model.y_randomisation ? num(model.y_randomisation.p_value, 3) : "-"}</b>
            <span>p vs chance</span></div>
          <div className="metric"><b>{num(model.samples_per_feature, 1)}</b>
            <span title={`Distinct training ${resNoun(res, 2)} per retained descriptor - the `
              + "guard against a model with enough freedom to fit noise. Counted in "
              + `${resNoun(res, 2)}, not rows: replicate rows of one ${resNoun(res, 1)} carry identical `
              + "descriptors and add no degrees of freedom."
              + (model.rows_per_feature && model.rows_per_feature !== model.samples_per_feature
                 ? ` This model trains on ${model.n_molecules_train} ${resNoun(res, 2)} over `
                   + `${model.n_train} rows, so the row figure would read `
                   + `${model.rows_per_feature}.` : "")}>
              {resNoun(res, 2)} per descriptor</span></div>
        </div>
        <p className="hint">{v.summary}</p>
        {model.adopted_swap &&
          <div className="issue info">
            <b>These descriptors were chosen by hand after the run.</b>
            <div className="fix">
              {model.adopted_swap.n_replaced} descriptor(s) were replaced in
              model {model.adopted_swap.parent_candidate_id.slice(0, 8)}
              {model.adopted_swap.parent_cv_r2 !== null &&
               model.adopted_swap.parent_cv_r2 !== undefined
                ? ` (CV R2 ${num(model.adopted_swap.parent_cv_r2, 3)})` : ""}:{" "}
              {model.adopted_swap.replacements.map(r =>
                `${r.out_label} \u2192 ${r.in_label}`).join("; ")}. The model was
              then re-fitted and re-tested in its own right on this run&rsquo;s
              folds, seed and repeats.{" "}
              {model.adopted_swap.n_combinations_scored
                ? `The combination was picked after scoring ${model.adopted_swap.n_combinations_scored} swap(s), so `
                : "The combination was picked by reading cross-validated scores, so "}
              this model&rsquo;s own CV figure is post-selection and carries the
              same winner&rsquo;s curse a refined model&rsquo;s does. Its
              permutation test held these descriptors fixed - the right null for a
              model stated in advance, and not a test of the choosing.</div>
          </div>}
        {model.cv_r2_is_optimised && !model.adopted_swap &&
          <div className="issue info">
            <b>Descriptor swapping raised this model&rsquo;s CV R2 from
              {" "}{num(model.cv_r2_nested_before_refinement, 3)} to
              {" "}{num(model.cv_r2, 3)}.</b>
            <div className="fix">That search chooses among descriptor combinations
              using cross-validated R2, from outside the cross-validation loop, so
              the higher figure is an optimum and not an estimate of accuracy.
              Nesting the folds cannot fix a search that sits outside them. Judge
              this model on the hold-out and the y-randomisation p-value.</div>
          </div>}
        {model.cv && model.cv.grouped_by_ligand === false && res.grouping &&
         res.grouping.n_ligands < res.grouping.n_rows &&
          <div className="issue warning">
            <b>The cross-validation folds are not grouped by the row key.</b>
            <div className="fix">This dataset has {res.grouping.n_rows} rows for
              {" "}{res.grouping.n_ligands} {resNoun(res, res.grouping.n_ligands)}, so a fold can hold out one row
              of a molecule while training on another - identical descriptors, so the
              model is partly recalling an answer. Average the replicates, or report
              this score as optimistic.</div>
          </div>}
        {model.test && model.test.q2_external !== null &&
         model.test.q2_external !== undefined && model.test.r2 !== null &&
         Math.abs(model.test.q2_external - model.test.r2) > 0.1 &&
          <div className="issue warning">
            <b>The two hold-out figures disagree by
              {" "}{num(Math.abs(model.test.q2_external - model.test.r2), 2)}.</b>
            <div className="fix">Both are legitimate and both are shown above.
              Q2 is referenced to the training mean and is what the verdict uses;
              R2 is referenced to the held-out set&rsquo;s own mean, which is what
              <code>r2_score</code> reports and therefore what a published
              R2_test is. A gap this size means the held-out rows are not
              centred like the training set - usually too few of them, or a split
              that put the extremes on one side. Judge the model on the harsher
              number.</div>
          </div>}

        <h3>Descriptors used</h3>
        <div>{model.features.map(f =>
          <button type="button" key={f} onClick={() => setDesc(desc === f ? null : f)}
                  className={`tag ${desc === f ? "blue" : ""}`}
                  style={{ cursor: "pointer", border: 0, marginRight: 4 }}
                  title="Where the molecules sit along this descriptor, and how it was computed">
            {f.split("::").pop()}</button>)}</div>
        {desc && <DescriptorView runId={runId} name={desc} setError={setError}
                                 candidateId={model.candidate_id}
                                 onClose={() => setDesc(null)} />}
        {sel && sel.warning && <div className="issue warning">
          <b>Not the descriptor list you ticked.</b>
          <div className="fix">{sel.warning}</div>
        </div>}
        {sel && sel.max_descriptors !== undefined &&
          <p className="hint">{model.n_features} of at most {sel.max_descriptors}
            {" "}allowed - {sel.max_descriptors_reason}.
            {(sel.dropped_to_respect_cap || []).length > 0 &&
              ` ${sel.dropped_to_respect_cap.length} descriptor(s) the selector
                would have kept were dropped to respect it.`}
            {" "}Change it on the Workflows step.</p>}
        {equation && <pre className="eq">{equation}</pre>}
        {model.importances && <pre className="eq">{Object.entries(model.importances)
          .slice(0, 12).map(([k, w]) => `${(w * 100).toFixed(1)}%  ${k.split("::").pop()}`)
          .join("\n")}</pre>}

        <ModelSettings model={model} metric={res.metric_label || res.metric} />

        <h3>Checks</h3>
        {v.checks.map((c, i) => (
          <div key={i} className={`issue ${c.passed === false ? "warning" : "info"}`}>
            <b>{c.check.replace(/_/g, " ")}: {num(c.value, 3)}{" "}
              {c.passed === false ? `(below the ${c.threshold} threshold)`
                : c.passed === null ? "(not applicable)" : "ok"}</b>
            <div className="fix">{c.explanation}</div>
          </div>
        ))}

        <CollinearityPanel runId={runId} model={model} />

        {model.refinement && model.refinement.performed && <>
          <h3>Descriptor swapping</h3>
          <p className="muted">{model.refinement.n_trials} swaps tried,{" "}
            {model.refinement.n_swaps_accepted} kept
            {model.refinement.n_swaps_accepted > 0 &&
              ` (CV R2 ${num(model.refinement.cv_r2_before, 3)} to ` +
              `${num(model.refinement.cv_r2_after, 3)})`}.
            {model.refinement.swap_source &&
              ` Alternatives came from ${model.refinement.swap_source ===
                "correlated_twins" ? "the near-duplicates preprocessing pruned"
                : model.refinement.swap_source === "both"
                ? "both the pruned near-duplicates and the declared groups"
                : "the declared descriptor groups"}` +
              ` - ${model.refinement.n_if_correlated_twins} available that way,` +
              ` ${model.refinement.n_if_descriptor_group} by group.`}</p>
          {model.refinement.note &&
            <div className="issue info">
              <b>Nothing to swap &mdash; {model.refinement.nothing_to_swap_because
                === "this model's descriptors have no twin"
                ? "but plenty was pruned"
                : "nothing was pruned"}.</b>
              <div className="fix">{model.refinement.note}</div></div>}
          {/* Why a swap was rejected, when trials did run. All three of these
              were computed and none of them shown, and they are the whole answer
              to "it tried 90 and kept none". */}
          {model.refinement.n_trials > 0 &&
           model.refinement.n_swaps_accepted === 0 &&
            <div className="issue info">
              <b>{model.refinement.n_trials} swaps tried, none accepted.</b>
              <div className="fix">A swap had to improve the cross-validated R2 by
                at least {num(model.refinement.min_gain_required, 4)} to be kept.
                {model.refinement.min_gain_reason
                  ? ` ${model.refinement.min_gain_reason}`
                  : ""}
                {model.refinement.criterion_noise_std !== undefined &&
                  ` The criterion's own spread across fold assignments was ` +
                  `${num(model.refinement.criterion_noise_std, 4)}, so a smaller ` +
                  `gain than that would be indistinguishable from the arbitrary ` +
                  `choice of folds.`}</div>
            </div>}
          {(model.refinement.swaps || []).map((s, i) => <div key={i} className="muted">
            {s.replaced.split("::").pop()} to {s.with.split("::").pop()}{" "}
            ({num(s.cv_r2_before, 3)} to {num(s.cv_r2_after, 3)})</div>)}
        </>}

        {!model.y_randomisation &&
          <ValidateOnDemand res={res} runId={runId} model={model}
                            setError={setError} onRefresh={onRefresh} />}

        {model.cobra
          ? <CobraPanel c={model.cobra} runId={runId}
                        candidateId={model.candidate_id} />
          : <CobraOnDemand runId={runId} model={model} setError={setError} />}

        <AlternativesPanel runId={runId} model={model} setError={setError}
                           onRefresh={onRefresh} />

        <h3>Take it elsewhere</h3>
        <div className="row">
          <a className="link"
             href={`/api/runs/${runId}/model-table?candidate_id=${model.candidate_id}`}>
            download this model's table (CSV)</a>
        </div>
        <p className="muted">One row per modelled row: a name, the SMILES, the
          {" "}{outcomeLabel(res.outcome)} being modelled, and the{" "}
          {model.n_features} descriptors this model uses &mdash; nothing else.
          Ready for ROBERT/CheckML as <code>--names name --y {res.outcome}</code>.
          The descriptor values are raw, before this run's preprocessing, so the
          other tool scales them itself; the headers are the descriptor names made
          ASCII-safe, since a real one contains commas. Training and hold-out rows
          are both here, in the run's own order.</p>

        <h3>Keep this model</h3>
        <div className="row">
          <input type="text" placeholder={suggested}
            value={name} onChange={e => setName(e.target.value)}
            style={{ minWidth: 380 }} />
          <button type="button" className="primary" onClick={save}>
            Save with full metadata</button>
          {name !== suggested &&
            <button type="button" className="ghost" onClick={() => setName(suggested)}>
              Reset the name</button>}
        </div>
        <p className="muted">Dataset, outcome, model, descriptor selection,
          descriptor count, hyperparameters and split &mdash; enough to tell it from
          its neighbours in the screening table without opening it. Edit it freely;
          the folder is derived from whatever you type, and a clash gets a
          numeric suffix rather than overwriting anything.</p>
      </>}
    </div>
  );
}

/* The results board. One row per kept model, scannable side by side - which the
   stack of prose cards it replaces was not: comparing the hold-out Q2 of model 3
   with model 11 meant scrolling past two screens of explanation each. The
   explanation still exists, one click away and in its own tab. */
function ResultsTable({ res, runId, setError, onRefresh }) {
  // What this run ranked and refined by. Read off the results rather than
  // assumed: an older run has no `metric` field and was ranked by R2.
  const rankedBy = res.metric || "r2";
  const models = res.models || [];
  // Where a just-tested model ended up. `rank` is verdict-first, so testing a row
  // usually moves it - and a silent reorder under the cursor reads as "nothing
  // happened", because the slot being watched now holds a different model.
  const [moved, setMoved] = useState(null);
  const rowRef = useRef(null);

  useEffect(() => {
    if (moved && rowRef.current)
      rowRef.current.scrollIntoView({ block: "center", behavior: "smooth" });
  }, [moved, res]);

  const wfOf = (m) => (res.workflows || []).find(
    w => w.workflow_id === m.workflow_id) || {};
  const label = (reg, key) => {
    const s = wfOf(reg).spec || {};
    return s[key] || "";
  };
  const openDetail = (m) => window.open(
    `${location.pathname}#/run/${runId}/model/${m.candidate_id}`, "_blank");

  const cob = (m, key) => {
    const v = ((m.cobra || {}).pcs || {})[key];
    return v === null || v === undefined ? null : v;
  };

  return (
    <>
    {moved && <div className={`issue ${moved.verdict === "pass" ? "info" : "warning"}`}>
      <b>Tested: p = {num(moved.pValue, 3)}, verdict {moved.verdict}.</b>
      <div className="fix">
        {moved.from === moved.to
          ? `That model stays at #${moved.to}.`
          : `That model moved from #${moved.from} to #${moved.to} - the ranking is `
            + `verdict first, so a new p-value reorders the table. It is `
            + `highlighted below.`}
        {" "}<button type="button" className="link"
                     onClick={() => setMoved(null)}>dismiss</button>
      </div>
    </div>}
    <div className="scroll">
      <table className="grid">
        <thead>
          <tr>
            <th colSpan="5" style={{ borderRight: "2px solid #dfe3e8" }}>
              the model</th>
            <th colSpan="7" style={{ borderRight: "2px solid #dfe3e8" }}>
              how well it predicts</th>
            <th colSpan="6">COBRA battery</th>
            <th></th>
          </tr>
          <tr>
            <th>#</th><th>model</th><th>selection</th><th>preprocessing</th>
            <th style={{ borderRight: "2px solid #dfe3e8" }}>descriptors</th>
            <th title={CV_NESTED_TIP + " " + CV_OPTIMISED_TIP}>
              CV R&sup2;{rankedBy === "r2" && <span className="muted"> \u25c0 ranked</span>}</th>
            <th title={"The same figure before descriptor swapping - unsearched, "
              + "so it is an estimate rather than an optimum. A wide gap means "
              + "the swap search did most of the work. " + CV_NESTED_TIP}>
              before swaps</th>
            <th title="R2 on the held-out rows referenced to the TRAINING mean.
This is the statistic the verdict uses.">hold-out Q&sup2;</th>
            <th title="R2 on the held-out rows referenced to the held-out set's
own mean - what sklearn's r2_score reports, so this is the one comparable with a
published R2_test.">hold-out R&sup2;</th>
            {/* The criterion the run ranked by is marked, because otherwise the
                row order looks wrong to anyone reading the R2 column. */}
            <th title={"Root mean squared error from the same cross-validation, "
              + "in the outcome's own units - so it can be compared with your "
              + "experimental error."}>
              CV RMSE{rankedBy === "rmse" && <span className="muted"> \u25c0 ranked</span>}</th>
            <th title={"Mean absolute error from the same cross-validation. Does "
              + "not square the residuals, so one badly predicted row does not "
              + "dominate."}>
              CV MAE{rankedBy === "mae" && <span className="muted"> \u25c0 ranked</span>}</th>
            <th style={{ borderRight: "2px solid #dfe3e8" }}
                title="y-randomisation: how often the whole descriptor search does
this well on a shuffled outcome.">p vs chance</th>
            <th title="Q2 with one held out at a time.">LOO Q&sup2;</th>
            <th title="Best R2 reached on a shuffled outcome as a fraction of this
model's own. Lower is better.">chance</th>
            <th title="How far a held-out prediction moves between bootstrap refits.
Lower is better.">pred. wander</th>
            <th title="How far each coefficient moves between bootstrap refits. Large
here means the descriptors are interchangeable. Lower is better.">coef. wander</th>
            <th title="Error on the best rows by measured outcome, held out.
Lower is better.">MAE best few</th>
            <th title="Of the candidates it would have told you to make, the fraction
that were good. Higher is better.">precision</th>
            <th>verdict</th>
          </tr>
        </thead>
        <tbody>
          {models.map(m => {
            const t = m.test || {};
            const w = wfOf(m);
            return (
              <tr key={m.candidate_id}
                  ref={moved && moved.candidateId === m.candidate_id
                    ? rowRef : undefined}
                  className={[moved && moved.candidateId === m.candidate_id
                    ? "movedrow" : "",
                    m.rank === 1 ? "toprow" : ""].filter(Boolean).join(" ")}>
                <td>{m.rank}</td>
                <td>{m.model_label}</td>
                <td>{(w.selection || {}).method || "-"}</td>
                <td>{((w.spec || {}).preprocessing) || "-"}</td>
                {/* One descriptor per line. Every grid cell is nowrap/ellipsis
                    by default, which here pushed the right-hand columns out of
                    the window instead of truncating. */}
                <td className="wrap" style={{ borderRight: "2px solid #dfe3e8" }}
                    title={(m.features || []).join("\n")}>
                  {(m.features || []).map(f =>
                    <span className="one" key={f}>{f.split("::").pop()}</span>)}
                  <span className="muted">({m.n_features})</span>
                </td>
                {/* The refined figure is the headline, because it belongs to the
                    model that was kept, saved and screened - and to the verdict
                    at the end of this row. Marked as an optimum, with the
                    unsearched number in the next column. */}
                <td><b>{num(m.cv_r2, 2)}</b>
                  {m.cv_r2_is_optimised &&
                    <span className="muted" title={CV_OPTIMISED_TIP}> *</span>}</td>
                <td className="muted">
                  {m.cv_r2_is_optimised
                    ? num(m.cv_r2_nested_before_refinement, 2)
                    : <span title="No swap was accepted, so this is the same
number as the column to the left.">same</span>}</td>
                <td>{num(t.q2_external ?? t.r2, 2)}</td>
                <td>{num(t.r2, 2)}</td>
                <td>{num(m.cv_rmse ?? (m.cv && m.cv.rmse), 2)}</td>
                <td>{num(m.cv_mae ?? (m.cv && m.cv.mae), 2)}</td>
                <td style={{ borderRight: "2px solid #dfe3e8" }}>
                  {m.y_randomisation
                    ? num(m.y_randomisation.p_value, 3)
                    : <ValidateOnDemand res={res} runId={runId} model={m}
                                        setError={setError}
                                        onRefresh={onRefresh} onMoved={setMoved}
                                        compact />}</td>
                {m.cobra ? <>
                  <td>{num(cob(m, "q2_loo"), 2)}</td>
                  <td>{num(cob(m, "scaled_r2_max"), 2)}</td>
                  <td>{num(cob(m, "mad_bootstrap_predictions"), 2)}</td>
                  <td>{num(cob(m, "mad_bootstrap_coefficients"), 2)}</td>
                  <td>{num(cob(m, "mae_extrapolated"), 2)}</td>
                  <td>{num(cob(m, "campaign_precision"), 2)}</td>
                </> : <td colSpan="6" className="muted">
                  not run -{" "}
                  <CobraOnDemand runId={runId} model={m} setError={setError}
                                 compact />
                </td>}
                <td><span className={`tag ${(m.validity || {}).verdict}`}>
                  {(m.validity || {}).verdict}</span></td>
                <td><button className="link" onClick={() => openDetail(m)}>
                  detail &#8599;</button></td>
              </tr>);
          })}
        </tbody>
      </table>
    </div>
    </>
  );
}

/* A hold-out fraction is a request. Whole ligands move together, three of the
   strategies cannot act on a fraction at all, and the two group-based ones only
   aim at it - so a run configured at 80/20 has to be able to show where it
   landed, per workflow, rather than leaving the reader to divide n_test by n. */
function HoldOutNote({ res }) {
  const h = res.hold_out;
  if (!h) return null;
  const off = h.per_split.filter(p => p.honours_test_size === false ||
    (p.achieved !== null && Math.abs(p.achieved - h.requested_test_size) > 0.02));
  // One line per *split*, not per workflow: a run with three selections over one
  // split reported the same sentence three times, which reads as a fault.
  const bySplit = new Map();
  for (const p of off) {
    const seen = bySplit.get(p.strategy);
    if (seen) seen.n += 1; else bySplit.set(p.strategy, { ...p, n: 1 });
  }
  return (
    <div className="issue info" style={{ marginTop: 8 }}>
      <b>Hold-out: you asked for {h.requested_label}.</b>
      <div className="fix">
        {bySplit.size === 0
          ? "Every workflow held out within two points of that."
          : [...bySplit.values()].map(p => <div key={p.strategy}>
              <b>{p.label || p.strategy}{p.n > 1 ? ` (${p.n} workflows)` : ""}</b>
              {`: ${p.n_train} train / ${p.n_test} test, ` +
               `${Math.round(100 * p.achieved)}% held out` +
               (p.reason ? ` - ${p.reason}.` : ".")}
            </div>)}
      </div>
    </div>
  );
}

/* The runs on disk, for a Results tab opened before any run in this session. */
function RunPicker({ openRun, setError }) {
  const [runs, setRuns] = useState(null);
  useEffect(() => {
    api("/api/runs").then(setRuns).catch(e => setError(e.message));
  }, []);
  const done = (runs || []).filter(r => r.status === "completed");
  return (
    <div className="card">
      <h2>Results</h2>
      {runs === null ? <p className="muted">Loading runs...</p>
        : !done.length ? <p className="muted">No completed run yet. Run one from the
            Run step, and its results appear here.</p>
        : <>
          <p className="muted">No run is open in this session. Open one:</p>
          <table className="grid"><tbody>
            {done.slice(0, 30).map(r => <tr key={r.run_id}>
              <td><b>{r.project_name || <span className="muted">unnamed</span>}</b>
                <div className="muted">{r.run_id}
                  {r.outcome ? ` - ${outcomeShort(r.outcome)}` : ""}</div></td>
              <td className="muted">{r.finished_utc || r.started_utc || ""}</td>
              <td><button className="link" onClick={() => openRun(r.run_id)}>open</button></td>
            </tr>)}
          </tbody></table>
        </>}
    </div>
  );
}

function StepResults({ runId, setError, openRun }) {
  const [res, setRes] = useState(null);
  const [saved, setSaved] = useState(null);
  const [wfPlot, setWfPlot] = useState("outcome_distribution");
  const [wfId, setWfId] = useState(null);

  // Returns its promise: an on-demand test awaits this before clearing its
  // spinner, so the button never goes idle while the table is still the old one.
  const reload = useCallback(() => {
    return api(`/api/runs/${runId}`).then(r => {
      setRes(r); setWfId(w => w || (r.workflows[0] && r.workflows[0].workflow_id));
    }).catch(e => setError(e.message));
  }, [runId]);
  useEffect(() => { if (!runId) return; setRes(null); reload(); }, [runId]);

  if (!runId) return <RunPicker openRun={openRun} setError={setError} />;
  if (!res) return <div className="card"><p className="muted">Loading results...</p></div>;

  // Distinct train/test partitions, keyed on the held-out rows themselves.
  const partitions = {};
  for (const w of res.workflows) {
    const key = JSON.stringify([...(w.split.test_index || [])].sort((a, b) => a - b));
    if (!partitions[key]) partitions[key] = { workflow_id: w.workflow_id, n: 0,
      label: (w.label || "").split(" / ")[0], ids: [] };
    partitions[key].n += 1; partitions[key].ids.push(w.workflow_id);
  }
  const distinctSplits = Object.values(partitions);
  const splitGroupOf = (id) =>
    (distinctSplits.find(g => g.ids.includes(id)) || distinctSplits[0] || {}).workflow_id;

  return (
    <>
      <div className="card">
        <div className="spread">
          <div>
            {/* Opening a run from the picker replaced it with no way back, so
                the only route to another run was reloading the page. */}
            <p className="muted" style={{ margin: "0 0 4px" }}>
              <button className="link" onClick={() => openRun(null)}>
                &larr; all runs</button>
              {" "}&middot; {res.run_id}
            </p>
            <h2>{res.models.length} models kept out of {res.n_candidates} tried</h2>
            <p className="hint">Modelling {outcomeLabel(res.outcome)} for
              {" "}{res.dataset.n_ligands} {resNoun(res, res.dataset.n_ligands)}
              {res.dataset.n_rows > res.dataset.n_ligands
                ? ` over ${res.dataset.n_rows} rows` : ""}
              with {res.dataset.n_descriptors} descriptors from{" "}
              {res.spec.feature_sets.join(", ")}. Ranked by cross-validated{" "}
              {/* The run's own metric, not a fixed phrase: this read "R2" while
                  the default ranking metric was RMSE. */}
              {({ rmse: "RMSE", mae: "MAE", r2: "R2" })[(res.spec || {}).metric || "rmse"]
                || (res.spec || {}).metric}, with any
              model that fails — or was never given — a statistical check pushed down.</p>
            {res.dataset.small_dataset_warning &&
              <div className="issue warning">{res.dataset.small_dataset_warning}</div>}
            {res.feature_provenance.n_incomplete > 0 &&
              <div className="issue warning">
                <b>{res.feature_provenance.n_incomplete} row(s) had missing
                  descriptors</b>
                <div className="fix">{res.feature_provenance.drop_incomplete
                  ? "They were left out of this run entirely."
                  : "They were kept, with their gaps filled by the training-set median."}</div>
              </div>}
            <CrossValidationNote res={res} />
            <HoldOutNote res={res} />
          </div>
          <a className="ghost" style={{ textDecoration: "none", padding: "7px 14px" }}
             href={`/api/runs/${runId}/manifest`} target="_blank">Full provenance record</a>
        </div>
        <div className="row">
          <a className="link" href={`/api/runs/${runId}/table?which=modelling_table`}>
            download the table that was modelled</a>
          <a className="link" href={`/api/runs/${runId}/table?which=descriptor_matrix`}>
            download the descriptor matrix</a>
        </div>
      </div>

      {saved && <div className="card"><div className="issue info">
        <b>Saved as "{saved.metadata.name}"</b>
        <div className="fix">In data/saved_models/{saved.folder}/ with the fitted
          estimator, the fitted preprocessing, and a metadata file naming the run,
          the dataset and the database versions behind it. It is now available under
          Library for screening.</div>
      </div></div>}

      <div className="card">
        <h2>Look back at any stage</h2>
        <div className="row">
          <select value={wfPlot} onChange={e => setWfPlot(e.target.value)}>
            <option value="outcome_distribution">the data you gave</option>
            <option value="split_composition">how it was split</option>
            <option value="selection_scores">which descriptors scored well</option>
            <option value="leaderboard">every candidate model</option>
          </select>
          {/* The split is decided by the splitting strategy alone: three
              selections over one y-equidistant split are three workflows and ONE
              partition, so the split plot is offered once per distinct partition
              rather than once per workflow. Selection scores really do differ per
              workflow and keep the full list. */}
          {wfPlot === "split_composition" &&
            <select value={splitGroupOf(wfId) || ""} onChange={e => setWfId(e.target.value)}>
              {distinctSplits.map(g => <option key={g.workflow_id} value={g.workflow_id}>
                {g.label}{g.n > 1 ? ` (shared by ${g.n} workflows)` : ""}</option>)}
            </select>}
          {wfPlot === "selection_scores" &&
            <select value={wfId || ""} onChange={e => setWfId(e.target.value)}>
              {res.workflows.map(w => <option key={w.workflow_id} value={w.workflow_id}>
                {w.label}</option>)}
            </select>}
        </div>
        {/* The split is the one stage where "which molecules" is the question,
            so it gets the interactive version with the structure on hover. */}
        {wfPlot === "split_composition"
          ? <BokehBox path={`/api/runs/${runId}/interactive-split`
              + (wfId ? `?workflow_id=${wfId}` : "")}
              reloadKey={`${runId}-${wfId}`}
              caption="Hover a point for the molecule, its structure and how many
                       measurements of it are in the table. Click a legend entry to
                       hide that set. The orange line is each side's median." />
          : <PlotBox runId={runId} kind={wfPlot}
              workflowId={wfPlot === "selection_scores" ? wfId : null} />}
      </div>

      <div className="card">
        <div className="spread">
          <div>
            <h2>Results</h2>
            <p className="hint">One row per kept model. <b>detail &#8599;</b> opens
              that model on its own page in a new tab - the equation, the checks,
              the plots, the descriptor swaps and the full COBRA battery - so you
              can keep this table open beside it.</p>
          </div>
          <button className="ghost" onClick={reload}>Refresh</button>
        </div>
        {res.validation_scope && <p className="hint">
          <b>Tested against chance:</b> {res.validation_scope.n_tested} of{" "}
          {res.validation_scope.n_kept} kept model(s)
          {res.validation_scope.n_tested_on_demand > 0 &&
            ` (${res.validation_scope.n_tested_on_demand} of them on demand)`}
          {" - "}{res.validation_scope.reason}. An <b>untested</b> verdict is not a
          pass; use <b>test it</b> in the p-value column to settle one.</p>}
        {res.cobra_scope && <p className="hint">
          <b>COBRA battery:</b> ran on {res.cobra_scope.n_run} of{" "}
          {res.cobra_scope.n_kept} kept model(s)
          {res.cobra_scope.n_run_on_demand > 0 &&
            ` (${res.cobra_scope.n_run_on_demand} of them on demand)`}
          {" - "}{res.cobra_scope.reason}. Where the columns are empty you can run
          it per model from the table.</p>}
        {/* `onRefresh` was declared and never passed. A new p-value changes the
            verdict and so the rank of every row, which no single cell can patch. */}
        <ResultsTable res={res} runId={runId} setError={setError}
                      onRefresh={reload} />
      </div>

      <div className="card">
        <h2>Every workflow that ran</h2>
        {res.workflows.map(w => (
          <details key={w.workflow_id}>
            <summary>{w.label}</summary>
            <dl className="kv" style={{ marginTop: 8 }}>
              <dt>split</dt><dd>{w.split.n_train} train / {w.split.n_test} test</dd>
              <dt>preprocessing</dt>
              <dd>{w.preprocessing.n_in} to {w.preprocessing.n_out} descriptors</dd>
              <dt>selection</dt>
              <dd>{w.selection.method}, kept {w.selection.n_selected}</dd>
              <dt>selected</dt>
              <dd>{w.selection.selected.map(s => s.split("::").pop()).join(", ")}</dd>
            </dl>
          </details>
        ))}
      </div>
    </>
  );
}

/* --------------------------------------------------------- screening --- */
/* Its own step, not a button at the bottom of Library. Screening several models
   at once is the point: "these two disagree about that ligand" is the useful
   observation and it is invisible when each model is screened on its own page. */
/* A null-safe comparator, used by every sortable table here. Many of the columns
   are legitimately absent - COBRA runs on some models, the permutation test on a
   few - and `null` must sort last in BOTH directions, or descending order fills
   the top of the table with blanks. */
/* The same order `pipeline.VERDICT_ORDER` uses, so the screening table and the
   results ranking cannot disagree about which model is better. "untested" sits
   second, not last: nobody having tested a model must not promote it above a
   tested pass, but it is not a measured failure either. Alphabetical sorting -
   what a plain string comparator gives - put borderline first and pass third. */
const VERDICT_ORDER = { pass: 0, untested: 1, borderline: 2, fail: 3 };

function bySortKey(key, dir) {
  return (a, b) => {
    if (key === "verdict") {
      const rx = VERDICT_ORDER[a.verdict] ?? 4;
      const ry = VERDICT_ORDER[b.verdict] ?? 4;
      if (rx !== ry) return dir === "asc" ? rx - ry : ry - rx;
      return 0;
    }
    const x = a[key], y = b[key];
    const xn = x === null || x === undefined || x === "";
    const yn = y === null || y === undefined || y === "";
    if (xn && yn) return 0;
    if (xn) return 1;            // nulls last, whichever way we are sorting
    if (yn) return -1;
    if (typeof x === "number" && typeof y === "number")
      return dir === "asc" ? x - y : y - x;
    const c = String(x).localeCompare(String(y));
    return dir === "asc" ? c : -c;
  };
}

/* A clickable header. One click sorts ascending, a second descending - the arrow
   says which. There was no sortable table anywhere in this app before, so this is
   the whole mechanism. */
function SortTh({ label, k, sort, setSort, title, style }) {
  const active = sort.key === k;
  return (
    <th className={`sortable ${active ? "active" : ""}`} style={style} title={title}
        onClick={() => setSort(active && sort.dir === "asc"
          ? { key: k, dir: "desc" } : { key: k, dir: "asc" })}>
      {label}<span className="arrow">{active ? (sort.dir === "asc" ? "▲" : "▼") : "⇅"}</span>
    </th>
  );
}

/* Testing an untested model from the screening table. `ValidateOnDemand` needs the
   run's own `res` for its cost estimate and its scope text; here we have only a
   flattened row, so this is the minimal version - same endpoint, same effect. */
function ScreeningValidate({ model, setError, onDone }) {
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState(null);
  const go = async () => {
    setBusy(true); setError && setError(null);
    try {
      const r = await post(`/api/runs/${model.run_id}/validate`,
                           { candidate_id: model.candidate_id });
      setDone(r);
      if (onDone) await onDone();
    } catch (e) { setError ? setError(e.message) : alert(e.message); }
    finally { setBusy(false); }
  };
  if (done) {
    const p = done.y_randomisation.p_value;
    return p === null || p === undefined
      ? <span className="muted" title={done.y_randomisation.note}>
          ran, unscorable</span>
      : <span>{num(p, 3)}</span>;
  }
  return <button type="button" className="link" disabled={busy} onClick={go}
    title="Runs the permutation test for this model now. It redoes the whole
descriptor search on every shuffle, so it takes a while - and it can change this
model's verdict and therefore its place in the table.">
    {busy ? "testing..." : "test it"}</button>;
}

function Screening({ session, setError, catalog }) {
  const [origins, setOrigins] = useState(null);
  const [origin, setOrigin] = useState("");
  const [sets, setSets] = useState([]);
  const [outcome, setOutcome] = useState("");
  const [list, setList] = useState(null);
  const [picked, setPicked] = useState([]);
  const [sort, setSort] = useState({ key: "cv_r2", dir: "desc" });
  const [res, setRes] = useState(null);
  const [busy, setBusy] = useState(false);
  const [drawn, setDrawn] = useState(false);
  const [mapKey, setMapKey] = useState(null);
  const [useSession, setUseSession] = useState(false);
  const [averaged, setAveraged] = useState(true);
  const [collapse, setCollapse] = useState(false);
  const [ligSort, setLigSort] = useState({ key: "mean_prediction", dir: "desc" });
  const [proj, setProj] = useState(null);
  const [showCorr, setShowCorr] = useState(false);
  // How to SHOW a modelled value, not what to model. "native" is whatever the
  // run used; "ee" re-expresses a ddG prediction in the unit that goes in a
  // paper. The models are untouched either way.
  const [showAs, setShowAs] = useState("native");

  useEffect(() => {
    api("/api/screening/origins").then(d => {
      setOrigins(d.origins);
      if (d.origins.length) setOrigin(d.origins[0].file_sha256_16);
    }).catch(e => setError(e.message));
  }, []);

  const chosenOrigin = (origins || []).find(o => o.file_sha256_16 === origin);
  // Reloaded rather than regrouped client-side: the grouping needs the code
  // fingerprint and the table hash, which only the backend has.
  useEffect(() => { if (list) load(); }, [collapse]);

  // Reset the downstream choices when the origin changes: a descriptor set or an
  // outcome from another file is meaningless here.
  useEffect(() => {
    if (!chosenOrigin) return;
    setSets([]); setPicked([]); setList(null); setRes(null);
    setOutcome(chosenOrigin.outcomes.includes("ddg") ? "ddg"
      : (chosenOrigin.outcomes[0] || ""));
  }, [origin]);

  const load = async () => {
    setBusy(true); setError(null); setRes(null);
    try {
      setList(await post("/api/screening/models", {
        file_sha256_16: origin, feature_sets: sets, outcome, collapse }));
      setPicked([]);
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  };

  const toggle = (k) => setPicked(
    p => p.includes(k) ? p.filter(x => x !== k) : [...p, k]);

  const rows = list ? [...list.models].sort(bySortKey(sort.key, sort.dir)) : [];
  const chosenRows = rows.filter(r => picked.includes(r.key));

  // A per-model prediction lives under `predictions[key].value`, which the flat
  // comparator cannot reach - so flatten it to `p_<key>` first. Sorting happens
  // over ALL the predicted ligands and the first hundred are then shown, rather
  // than sorting the hundred that happened to be on screen.
  const sortedLigands = !res ? [] : [...res.ligands]
    .map(r => {
      const flat = { ...r };
      for (const m of res.models)
        flat[`p_${m.key}`] = (r.predictions[m.key] || {}).value ?? null;
      return flat;
    })
    .sort(bySortKey(ligSort.key, ligSort.dir));

  const screen = async () => {
    setBusy(true); setRes(null); setMapKey(null); setProj(null); setError(null);
    try {
      const r = await post("/api/screening", {
        models: chosenRows.map(m => m.saved_folder
          ? { folder: m.saved_folder }
          : { run_id: m.run_id, candidate_id: m.candidate_id }),
        session_id: useSession && session ? session.session_id : null,
      });
      setRes(r);
      setMapKey((r.models.find(m => m.folder) || {}).folder || null);
      // One map over the union of the chosen models' descriptors, which is the
      // picture a screening decision is actually made on.
      setProj(await post("/api/screening/projection", {
        models: chosenRows.map(m => m.saved_folder
          ? { folder: m.saved_folder }
          : { run_id: m.run_id, candidate_id: m.candidate_id }),
        ligands: (r.ligands || []).map(l => l.ligand_smiles),
      }).catch(() => null));
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  };

  const download = async (folder) => {
    setBusy(true);
    try {
      const r = await post(`/api/models/${folder}/predict-export`,
        { use_virtual_space: !useSession, with_structures: true,
          ligands: useSession && session ? undefined : undefined });
      window.location = `/api/download?path=${encodeURIComponent(r.path)}`;
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  };

  if (!origins) return <div className="card"><p className="muted">Looking for
    finished runs...</p></div>;
  if (!origins.length) return (
    <div className="card">
      <h2>Nothing to screen with yet</h2>
      <p className="hint">Screening applies a model you have already fitted to
        every molecule in the descriptor databases. Run a pipeline first; every kept
        model of every finished run then appears here, saved or not.</p>
    </div>);

  return (
    <>
      <div className="card">
        <Info title="Which data, and which descriptors" level="h2"><p className="hint">Pick the file the models were fitted on and the
          descriptor databases they must use. A file is identified by its own
          contents, not by its project name &mdash; the same spreadsheet uploaded
          twice is one origin here, however it was labelled each time.</p></Info>
        <div className="row">
          <div style={{ minWidth: 280 }}>
            <label className="field">Data origin</label>
            <select value={origin} onChange={e => setOrigin(e.target.value)}>
              {origins.map(o => <option key={o.file_sha256_16} value={o.file_sha256_16}>
                {o.label} &mdash; {o.n_runs} run{o.n_runs === 1 ? "" : "s"}
              </option>)}
            </select>
            {chosenOrigin && <div className="muted">
              {chosenOrigin.files.join(", ") || "file unknown"}
              {chosenOrigin.n_sessions > 1 &&
                ` - uploaded ${chosenOrigin.n_sessions} times`}
            </div>}
          </div>
          <div>
            <label className="field">Outcome</label>
            <select value={outcome} onChange={e => setOutcome(e.target.value)}>
              {(chosenOrigin ? chosenOrigin.outcomes : []).map(o =>
                <option key={o} value={o}>{outcomeLabel(o)}</option>)}
            </select>
            {/* Not a column: CV R2 for an ee model and a ddG model are not
                comparable, and this table is ranked by CV R2. Filtering here
                catches that before any box is ticked. */}
            <div className="muted">One at a time &mdash; the scores are not
              comparable across outcomes.</div>
          </div>
          <button className="primary" onClick={load} disabled={busy || !origin}>
            {busy ? "Looking..." : "Show the models"}</button>
        </div>
        {chosenOrigin && <div style={{ marginTop: 10 }}>
          <label className="field">Descriptor databases the model must use
            {" "}<span className="muted">(none ticked = any)</span></label>
          {chosenOrigin.feature_sets.map(fs => (
            <Pick key={fs} on={sets.includes(fs)} label={fs}
                  onClick={() => setSets(s => s.includes(fs)
                    ? s.filter(x => x !== fs) : [...s, fs])} />
          ))}
        </div>}
      </div>

      {list && <div className="card">
        <div className="spread">
          <div>
            <h2>{list.n_models} model{list.n_models === 1 ? "" : "s"} fitted on
              this data</h2>
            <Info><p className="hint">Every kept model of every matching run, plus every
              saved model &mdash; nothing is left out, so the ordering is a
              statement about all of them. Click a column heading to sort by it;
              click again to reverse. {list.n_saved} of these are saved to disk;
              the rest are refitted from their run when you screen, which gives
              the same prediction.</p></Info>
          </div>
          <button type="button" className="ghost"
                  onClick={() => setPicked([])}>Clear</button>
        </div>
        <Pick on={collapse} onClick={() => setCollapse(!collapse)}
          label="Collapse repeated runs of the same configuration"
          meta={list.collapsed
            ? `${list.collapsed.n_groups_merged} group(s) merged, `
              + `${list.collapsed.n_rows_merged} rows into `
              + `${list.collapsed.n_groups_merged}`
            : undefined}
          desc="Groups rows only where the model, its hyperparameters, the
                selection, the preprocessing, the descriptors, the split, the
                folds, the modelling table AND the code that produced them all
                match - so a merged group is one configuration run more than once,
                not two different models that happen to look alike in the visible
                columns." />
        {list.table_hashes.length > 1 && <div className="issue info">
          <b>These models were not all fitted on the same rows.</b>
          <div className="fix">{list.table_hashes.length} different modelling
            tables appear here &mdash; a different outcome column, a different
            replicate policy or a different set of dropped rows. Their
            cross-validated scores are not strictly comparable with each other,
            even though the file is the same.</div>
        </div>}
        {list.skipped_runs.length > 0 && <p className="muted">
          {list.skipped_runs.length} run(s) left out: {list.skipped_runs[0].reason}.
        </p>}
        <div className="scroll">
          <table className="grid">
            <thead>
              <tr>
                <th style={{ width: 28 }}></th>
                <SortTh label="model" k="model_label" sort={sort} setSort={setSort} />
                <SortTh label="settings" k="hyperparameters_label" sort={sort}
                        setSort={setSort}
                        title="The model's hyperparameters. Without this column two
rows can look identical and score very differently: on this data ridge alpha over
0.01 to 100 spans CV R2 0.076 to 0.430 with the same descriptors, the same split
and the same folds." />
                <SortTh label="selection" k="selection" sort={sort} setSort={setSort} />
                <SortTh label="preprocessing" k="preprocessing" sort={sort} setSort={setSort} />
                <th style={{ borderRight: "2px solid #dfe3e8" }}>descriptors</th>
                <SortTh label="CV R2" k="cv_r2" sort={sort} setSort={setSort}
                        title={CV_NESTED_TIP} />
                <SortTh label="hold-out Q2" k="test_q2" sort={sort} setSort={setSort}
                        title="R2 on the held-out rows against the TRAINING mean." />
                <SortTh label="hold-out R2" k="test_r2" sort={sort} setSort={setSort}
                        title="R2 against the held-out set's own mean - comparable with a published R2_test." />
                <SortTh label="CV RMSE" k="cv_rmse" sort={sort} setSort={setSort} />
                <SortTh label="p vs chance" k="p_value" sort={sort} setSort={setSort}
                        style={{ borderRight: "2px solid #dfe3e8" }} />
                <SortTh label="split" k="split_strategy" sort={sort} setSort={setSort}
                        title="The train/test hold-out this model was judged on." />
                <SortTh label="train / test" k="split_n_train" sort={sort} setSort={setSort} />
                <SortTh label="held out" k="split_achieved" sort={sort} setSort={setSort}
                        title="The fraction actually held out, which is not always the fraction requested." />
                <SortTh label="folds" k="cv_folds" sort={sort} setSort={setSort}
                        style={{ borderRight: "2px solid #dfe3e8" }}
                        title="Inner train/validation folds that ran." />
                <SortTh label="verdict" k="verdict" sort={sort} setSort={setSort}
                        title="pass, then untested, then borderline, then fail -
the same order the results page ranks by. Untested is not last: nobody having
tested a model does not make it worse than one that measurably failed." />
                <SortTh label="labels" k="labels" sort={sort} setSort={setSort}
                        title="How the outcome column was preprocessed - whether
repeated measurements of one molecule were collapsed or every row kept. Read from
the run's own record, so it cannot change after the fact." />
                <SortTh label="fitted on" k="fitted_on" sort={sort} setSort={setSort}
                        title="What the estimator that PREDICTS was fitted on.
Screening refits on every measured row; the scores in this table were measured on
the training split alone." />
                <SortTh label="saved" k="saved" sort={sort} setSort={setSort} />
                <SortTh label="code" k="code" sort={sort} setSort={setSort}
                        title="Fingerprint of the code that produced the run. Two
runs can differ only in this: one model's CV R2 stepped 0.840 to 0.779 across 39
runs while its hold-out numbers never moved, and the first of those steps happened
under the same git commit." />
                <SortTh label="run" k="created_utc" sort={sort} setSort={setSort} />
              </tr>
            </thead>
            <tbody>
              {rows.map(m => (
                <tr key={m.key} className={picked.includes(m.key) ? "toprow" : ""}>
                  <td><input type="checkbox" checked={picked.includes(m.key)}
                             onChange={() => toggle(m.key)} /></td>
                  <td>{m.model_label}
                    {m.n_repeats > 1 && <span className="muted"
                      title={m.note}> x{m.n_repeats}</span>}</td>
                  <td className="muted">{m.hyperparameters_label || "none"}</td>
                  <td>{m.selection || "-"}</td>
                  <td>{m.preprocessing || "-"}</td>
                  <td className="wrap" style={{ borderRight: "2px solid #dfe3e8" }}
                      title={(m.features || []).join("\n")}>
                    {(m.features || []).map(f =>
                      <span className="one" key={f}>{f.split("::").pop()}</span>)}
                    <span className="muted">({m.n_features})</span></td>
                  <td><b>{num(m.cv_r2, 2)}</b>
                    {m.cv_r2_is_optimised &&
                      <span className="muted" title={CV_OPTIMISED_TIP}> *</span>}
                    {m.cv_r2_spread ? <span className="muted"
                      title={`spread across ${m.n_repeats} identical runs`}>
                      {" "}&plusmn;{num(m.cv_r2_spread, 2)}</span> : null}</td>
                  <td>{num(m.test_q2, 2)}</td>
                  <td>{num(m.test_r2, 2)}</td>
                  <td>{num(m.cv_rmse, 2)}</td>
                  <td style={{ borderRight: "2px solid #dfe3e8" }}>
                    {m.p_value === null || m.p_value === undefined
                      ? (m.run_id && m.candidate_id
                        ? <ScreeningValidate model={m} setError={setError}
                                             onDone={load} />
                        : <span className="muted">not tested</span>)
                      : num(m.p_value, 3)}</td>
                  <td>{(m.split || {}).strategy || "-"}</td>
                  <td>{(m.split || {}).n_train ?? "-"} / {(m.split || {}).n_test ?? "-"}</td>
                  <td title={(m.split || {}).test_size_reason || ""}>
                    {(m.split || {}).achieved_test_fraction === null ||
                     (m.split || {}).achieved_test_fraction === undefined
                      ? "-"
                      : `${Math.round(100 * m.split.achieved_test_fraction)}%`}
                    {(m.split || {}).requested_test_size !== null &&
                     (m.split || {}).requested_test_size !== undefined &&
                     Math.abs((m.split.achieved_test_fraction ?? 0)
                              - m.split.requested_test_size) > 0.02 &&
                      <span className="muted"
                            title={`asked for ${Math.round(100 * m.split.requested_test_size)}%`}> !</span>}
                  </td>
                  <td style={{ borderRight: "2px solid #dfe3e8" }}>{m.cv_folds ?? "-"}</td>
                  <td><span className={`tag ${m.verdict || "untested"}`}>
                    {m.verdict || "untested"}</span></td>
                  <td className="muted">{m.labels || "-"}</td>
                  <td className="muted"
                      title={m.fitted_on === "train+test"
                        ? "Refitted on every measured row before predicting."
                        : "Fitted on the training split only."}>
                    {m.fitted_on || "-"}</td>
                  <td>{m.saved ? <span className="tag">saved</span>
                    : <span className="muted">no</span>}</td>
                  <td className="muted" title={m.git_commit
                    ? `git ${m.git_commit}` : "no code fingerprint recorded"}>
                    {(m.code || "-").slice(0, 8)}</td>
                  <td className="muted" title={m.repeat_runs
                    ? m.repeat_runs.join("\n") : (m.run_id || "")}>
                    {(m.created_utc || "").slice(0, 16).replace("T", " ")}</td>
                </tr>))}
            </tbody>
          </table>
        </div>

        <div className="row" style={{ marginTop: 12 }}>
          <button className="primary" disabled={busy || !chosenRows.length}
                  onClick={screen}>
            {busy ? "Predicting..."
              : `Screen the library with ${chosenRows.length || "no"} model`
                + (chosenRows.length === 1 ? "" : "s")}</button>
          {chosenRows.length > 1 &&
            <Pick on={averaged} onClick={() => setAveraged(!averaged)}
              label="Show the average across the chosen models"
              desc="Each model keeps its own column either way. The average is
                    unweighted, and the spread beside it is the models'
                    disagreement - which is not any one model's own uncertainty." />}
          {session && session.clean &&
            <Pick on={useSession} onClick={() => setUseSession(!useSession)}
              label="Only the molecules in the current table"
              desc="Otherwise every molecule in the descriptor databases that none of
                    these models already has a measurement for - screening your own
                    training set is not screening." />}
        </div>
      </div>}

      {res && <div className="card">
        <div className="spread">
          <div>
            <h2>{res.n_predicted} molecules scored</h2>
            <p className="hint">Predicting {outcomeLabel(res.outcome)} from{" "}
              {res.candidate_source}. {res.note}</p>
          </div>
        </div>
        {res.fit_note && <div className="issue info">
          <b>These predictions are not from the fit the scores describe.</b>
          <div className="fix">{res.fit_note}</div>
        </div>}
        {res.models.map((m) => (
          <React.Fragment key={m.key}>
            {m.message && <div className="issue info"><b>{m.name}:</b>{" "}
              {m.message}</div>}
            {m.n_skipped_no_descriptors > 0 && <p className="muted">
              {m.name}: {m.n_skipped_no_descriptors} molecule(s) skipped for missing
              descriptors.</p>}
            {(m.database_drift || []).map((d, j) => (
              <div key={j} className={`issue ${d.provenance_intact ? "info" : "warning"}`}>
                <b>{m.name} - {d.feature_set}: version {d.saved_version} when
                  saved, {d.current_version} now</b>
                <div className="fix">{d.message}</div>
              </div>))}
          </React.Fragment>
        ))}

        <div className="row" style={{ margin: "10px 0" }}>
          <button className="ghost" onClick={() => setDrawn(!drawn)}>
            {drawn ? "Hide the structures" : "Draw the structures"}</button>
          {/* Display only. Offered for ddG runs alone, because for an ee or a
              yield run there is nothing to convert to. */}
          {res.outcome === "ddg" && <button className="ghost"
            title={"Re-express every predicted value as % ee. The models and the "
              + "predictions are unchanged - this is the same number in the other "
              + "unit, and the transform is monotone so the ranking does not move."}
            onClick={() => setShowAs(showAs === "ee" ? "native" : "ee")}>
            {showAs === "ee" ? "Show \u0394\u0394G\u2021 (kcal/mol)" : "Show as % ee"}</button>}
          {res.models.filter(m => m.folder).map(m => (
            <button key={m.key} className="ghost" disabled={busy}
                    onClick={() => download(m.folder)}>
              Excel: {m.name}</button>))}
          {res.models.some(m => !m.folder) && <span className="muted">
            The Excel export needs a saved model; save one from its detail page to
            download its full table.</span>}
        </div>

        {showAs === "ee" && <Info><p className="hint">
          Predicted values are shown as <b>% ee</b>, converted from the
          {" "}&Delta;&Delta;G&Dagger; the models predict. Nothing about the models
          or the predictions changed &mdash; the transform is monotone, so this
          ordering is the ordering the models produced. Values marked
          {" "}&asymp; have saturated: past about 3 kcal/mol, ee cannot
          distinguish predictions that the free energy still separates, so read
          those in kcal/mol. Hover any cell for its underlying value.</p></Info>}
        <div className="scroll">
          <table className="grid">
            <thead><tr>
              <th>#</th>{drawn && <th>structure</th>}
              <SortTh label="ligand" k="ligand_smiles" sort={ligSort}
                      setSort={setLigSort} />
              {res.models.map(m => <SortTh key={m.key} label={m.name}
                k={`p_${m.key}`} sort={ligSort} setSort={setLigSort}
                title={`${m.model_label} - sort the table by this model alone.`} />)}
              {res.models.length > 1 && averaged && <>
                <SortTh label="mean" k="mean_prediction" sort={ligSort}
                        setSort={setLigSort}
                        title="Unweighted mean of the models' predictions for this molecule." />
                <SortTh label="of" k="n_models" sort={ligSort} setSort={setLigSort}
                        title="How many of the chosen models produced a value for this
molecule. Not always all of them - one may lack a descriptor the others have - so a
mean over two is not the same claim as a mean over five." />
                <SortTh label="spread" k="spread_across_models" sort={ligSort}
                        setSort={setLigSort}
                        title="The disagreement between the models for this molecule. A
large spread on a high mean is a molecule worth measuring precisely because the
models cannot agree about it." /></>}
              <SortTh label="already tested" k="already_measured" sort={ligSort}
                      setSort={setLigSort} />
            </tr></thead>
            <tbody>{sortedLigands.slice(0, 100).map((r, i) => (
              <tr key={r.ligand_smiles}>
                <td>{i + 1}</td>
                {drawn && <td><Structure smiles={r.ligand_smiles} size={90} /></td>}
                <td className="smiles">{r.ligand_smiles}</td>
                {res.models.map(m => {
                  const p = r.predictions[m.key] || {};
                  const sh = showOutcome(p.value, res.outcome, showAs,
                                         (catalog || {}).thermo);
                  return <td key={m.key}
                    title={[
                      p.within_training_range === false
                        ? "Outside the range this model was trained on - an extrapolation."
                        : "",
                      showAs === "ee" && p.value !== null && p.value !== undefined
                        ? `${(+p.value).toFixed(3)} kcal/mol` : "",
                      sh.saturated
                        ? "Saturated: this is past the point where ee can "
                          + "distinguish values, so the underlying free energy is "
                          + "the informative number."
                        : "",
                    ].filter(Boolean).join(" ")}>
                    {sh.text}
                    {sh.saturated && <span className="muted"> \u2248</span>}
                    {p.within_training_range === false &&
                      <span className="muted"> \u2191</span>}</td>;
                })}
                {res.models.length > 1 && averaged && <>
                  {/* The mean is averaged in the MODELLED unit and then converted,
                      which is the right order: ddG is what the descriptors act on
                      and is roughly linear in them, so the mean of several ddG
                      predictions is meaningful where a mean of ee values would
                      average a bounded ratio. */}
                  <td><b>{showOutcome(r.mean_prediction, res.outcome, showAs,
                                      (catalog || {}).thermo).text}</b></td>
                  <td className="muted">{r.n_models}</td>
                  {/* A spread is a DIFFERENCE, and ee is non-linear, so a spread
                      in ee has no single value - it depends where on the curve it
                      sits. Left in the modelled unit, and labelled. */}
                  <td title={showAs === "ee"
                    ? "Kept in kcal/mol: the ee transform is non-linear, so a "
                      + "spread converts differently depending on where it sits."
                    : ""}>{num(r.spread_across_models, 2)}
                    {showAs === "ee" && <span className="muted"> kcal</span>}</td></>}
                <td>{r.in_training_set
                  ? <span className="tag">trained on it</span>
                  : r.already_measured
                    ? <span className="tag">held out, measured</span> : "no"}</td>
              </tr>))}</tbody>
          </table>
        </div>
        {res.ligands.length > 100 && <p className="muted">
          Showing the first 100 of {res.ligands.length} in the current sort order.
          The Excel download has all of them, and sorting here reorders all
          {" "}{res.ligands.length} before the cut &mdash; it is not a sort of the
          hundred on screen.</p>}
      </div>}

      {res && proj && <div className="card">
        <Info title="The molecule space, over every descriptor these models use" level="h2"><p className="hint">One map for the whole selection, projected over the
          {" "}<b>{proj.n_descriptors}</b> descriptors your {proj.n_models} chosen
          model{proj.n_models === 1 ? "" : "s"} use between them, and coloured by
          their mean prediction. Squares are the molecules already measured, at
          their <i>measured</i> value on the same scale; circles are library
          candidates at their predicted value.</p></Info>
        <div className="metrics">
          {proj.measured_summary && <div className="metric">
            <b>{showOutcome(proj.measured_summary.min, res.outcome, showAs,
                            (catalog || {}).thermo).text} to {
                showOutcome(proj.measured_summary.max, res.outcome, showAs,
                            (catalog || {}).thermo).text}</b>
            <span>measured, over {proj.measured_summary.n} molecules
              {showAs === "ee" ? " (% ee)" : ""}</span></div>}
          {proj.prediction_summary && <div className="metric">
            <b>{showOutcome(proj.prediction_summary.min, res.outcome, showAs,
                            (catalog || {}).thermo).text} to {
                showOutcome(proj.prediction_summary.max, res.outcome, showAs,
                            (catalog || {}).thermo).text}</b>
            <span>predicted, over {proj.prediction_summary.n} candidates
              {showAs === "ee" ? " (% ee)" : ""}</span></div>}
          {proj.prediction_summary && <div className="metric">
            <b>{proj.prediction_summary.median}</b>
            <span>median prediction (measured
              {" "}{proj.measured_summary && proj.measured_summary.median})</span></div>}
        </div>
        {/* The comparison worth making, and the one that catches a linear model
            walking off the end of its training range. */}
        {proj.prediction_summary && proj.measured_summary &&
         (proj.prediction_summary.min < proj.measured_summary.min - 2 * (proj.measured_summary.sd || 0) ||
          proj.prediction_summary.max > proj.measured_summary.max + 2 * (proj.measured_summary.sd || 0)) &&
          <div className="issue warning">
            <b>The predictions run well outside the measured range.</b>
            <div className="fix">Measured {proj.measured_summary.min} to
              {" "}{proj.measured_summary.max}; predicted
              {" "}{proj.prediction_summary.min} to {proj.prediction_summary.max}.
              A linear model has no ceiling, so a candidate far from every square
              on this map can be assigned a value no chemistry supports. Treat the
              extremes as "worth measuring", not as measurements.</div>
          </div>}
        {proj.models_not_fully_placed.length > 0 && <div className="issue warning">
          <b>{proj.models_not_fully_placed.length} model(s) are not fully
            represented.</b>
          <div className="fix">Some of their descriptors could not be rebuilt from
            {" "}{proj.feature_sets.join(", ")}, so those axes are missing from this
            projection: {proj.descriptors_dropped.slice(0, 4)
              .map(d => d.split("::").pop()).join(", ")}
            {proj.descriptors_dropped.length > 4
              ? ` and ${proj.descriptors_dropped.length - 4} more` : ""}.</div>
        </div>}
        {proj.table_hashes.length > 1 && <div className="issue info">
          <b>These models were not all fitted on the same rows.</b>
          <div className="fix">{proj.table_hashes.length} different modelling
            tables, so the measured set drawn here is not the one any single model
            saw on its own.</div>
        </div>}
        <BokehBox payload={proj} caption={proj.note} />

        {/* The descriptors the map is drawn over, named. "9 descriptors" is not
            enough to know what the axes mean. */}
        <details style={{ marginTop: 8 }}>
          <summary>The {proj.n_descriptors} descriptors on this map, and which
            model uses each</summary>
          <div className="scroll" style={{ marginTop: 8 }}>
            <table className="grid">
              <thead><tr><th>descriptor</th>
                {proj.descriptors_by_model.map(m =>
                  <th key={m.key} title={m.key}>{m.name}</th>)}</tr></thead>
              <tbody>
                {proj.descriptors.map(d => (
                  <tr key={d}>
                    <td className="wrap">{d.split("::").pop()}
                      <span className="muted"> {d.split("::")[0]}</span></td>
                    {proj.descriptors_by_model.map(m => (
                      <td key={m.key}>{m.features.includes(d)
                        ? <span className="tag">yes</span>
                        : <span className="muted">-</span>}</td>))}
                  </tr>))}
              </tbody>
            </table>
          </div>
        </details>

        {/* A PCA answers "how much of the spread do two axes carry"; it does not
            answer "do two of these descriptors say the same thing". Different
            question, so a different plot rather than a re-reading of this one. */}
        {proj.correlation && <>
          <div className="row" style={{ marginTop: 10 }}>
            <button type="button" className="ghost"
                    onClick={() => setShowCorr(!showCorr)}>
              {showCorr ? "Hide the descriptor correlation"
                        : "Show how these descriptors correlate"}</button>
            {proj.correlation.worst_pair && <span className="muted">
              worst pair: {proj.correlation.worst_pair.a} /{" "}
              {proj.correlation.worst_pair.b} at R&sup2;{" "}
              {num(proj.correlation.worst_pair.r2, 2)}</span>}
          </div>
          {showCorr && (proj.correlation.error
            ? <div className="issue warning"><b>{proj.correlation.error}</b></div>
            : <BokehBox payload={proj.correlation}
                caption={`Signed Pearson r over the ${proj.correlation.n_rows} `
                  + `measured molecules that have all `
                  + `${proj.correlation.n_descriptors} descriptors. The number is `
                  + `in each cell: colour tells you "quite correlated", only the `
                  + `figure tells you whether a pair is past the R2 = 0.5 limit `
                  + `the stepwise search enforces.`} />)}
        </>}
      </div>}

      {res && mapKey && <div className="card">
        <div className="spread">
          <div>
            <Info title="One model at a time, for comparison" level="h2"><p className="hint">Squares outlined in black are the molecules already
              measured, shown at their <i>measured</i> value; circles are library
              candidates at their predicted value, on the same colour scale. A
              bright circle far from every square is the interesting case - and the
              one the model is extrapolating hardest to.</p></Info>
          </div>
          {res.models.filter(m => m.folder).length > 1 &&
            <div>
              <label className="field">Model</label>
              <select value={mapKey} onChange={e => setMapKey(e.target.value)}>
                {res.models.filter(m => m.folder).map(m =>
                  <option key={m.key} value={m.folder}>{m.name}</option>)}
              </select>
            </div>}
        </div>
        <p className="muted">One map per model, not one combined: the axes are a
          projection of <i>that</i> model&rsquo;s own descriptors, so two
          models&rsquo; maps have different axes and overlaying them would be
          meaningless. Only saved models can be mapped.</p>
        <BokehBox path={`/api/models/${mapKey}/projection`}
          body={{ colour_by: "prediction" }} reloadKey={mapKey}
          caption="Hover a point for its structure and its value." />
      </div>}
    </>
  );
}
/* ------------------------------------------------- one model, own tab --- */
/* Opened by the results table with window.open on a hash URL, so it is a genuine
   second browser tab loading this same file - no router, no build step. The card
   itself is the one the results screen used to render inline, unchanged. */
function ModelDetailPage({ runId, candidateId }) {
  const [res, setRes] = useState(null);
  const [error, setError] = useState(null);
  const [saved, setSaved] = useState(null);

  // Awaitable and reusable: an on-demand test changes this model's verdict and
  // rank, and without a refetch the detail page kept showing the stale ones.
  const reload = useCallback(() => {
    return api(`/api/runs/${runId}`).then(setRes)
      .catch(e => setError(e.message));
  }, [runId]);
  useEffect(() => { reload(); }, [runId]);

  const model = res && (res.models || []).find(
    m => m.candidate_id === candidateId);

  useEffect(() => {
    if (model) document.title =
      `#${model.rank} ${model.model_label} - ${runId}`;
  }, [model]);

  // Printing is a render, not a stylesheet trick: every explanation has to be
  // in the DOM before the dialog opens, and the browser prints whatever is
  // there when `print()` returns. The wait is a timeout rather than two
  // animation frames because a background or hidden tab is not given frames at
  // all - there the dialog simply never opened. `afterprint` puts the page back
  // however the dialog ended, including Cancel.
  const [printing, setPrinting] = useState(false);
  useEffect(() => {
    const done = () => setPrinting(false);
    window.addEventListener("afterprint", done);
    return () => window.removeEventListener("afterprint", done);
  }, []);
  const toPdf = () => {
    setPrinting(true);
    // The plots are <img>s the server draws on request, and printing before one
    // has decoded puts a blank where a figure should be - measured here: four
    // of the five were ready at 120 ms and the fifth was not. So wait for them,
    // with a ceiling, because one plot that never arrives must not cost the
    // whole document.
    // Count the blocks, not the images: a plot that failed renders a line of
    // text and no <img> at all, so waiting for five images waited for ever.
    // Then wait for every figure on the page, not only those five - the COBRA
    // radar is drawn by the same print pass and is fetched from the server like
    // the rest, so leaving it out of the wait is how it would arrive blank.
    const ready = () => {
      const blocks = [...document.querySelectorAll(".printplot")];
      if (blocks.length < PLOT_KINDS.length) return false;
      return [...document.querySelectorAll("img.plot")].every(i => i.complete);
    };
    const t0 = Date.now();
    const poll = () => {
      if (ready() || Date.now() - t0 > 8000) window.print();
      else setTimeout(poll, 120);
    };
    setTimeout(poll, 120);
  };

  return (
    <PrintContext.Provider value={printing}>
      <header className="top">
        <h1>{model ? `#${model.rank} ${model.model_label}` : "Model detail"}</h1>
        <span className="muted">
          {res ? `${outcomeLabel(res.outcome)} - ${res.spec.project_name || runId}`
               : runId}</span>
        <div className="env">
          <button className="link noprint" onClick={toPdf}
                  title="Opens the browser's own dialog. Set the destination to
'Save as PDF' and it writes a file; a printer is only involved if you choose one
there. A page cannot write the file without this dialog - the destination is
yours to pick, not the page's. Every explanation here is expanded first and all
five plots are included, so the PDF carries the caveats and not only the
numbers.">
            save as PDF&hellip;</button>
          {" · "}
          <a className="link" href={`/api/runs/${runId}/manifest`} target="_blank">
            full provenance record</a>
        </div>
      </header>
      <main>
        <Err e={error} onClose={() => setError(null)} />
        {!res && !error && <div className="card">
          <p className="muted">Loading this model...</p></div>}
        {res && !model && <div className="card">
          <h2>No such model in this run</h2>
          <p className="hint">Run {runId} has {(res.models || []).length} kept
            model(s), and none of them is <code>{candidateId}</code>. The run may
            have been re-run since this tab was opened.</p>
        </div>}
        {model && <>
          {saved && <div className="card"><div className="issue info">
            <b>Saved as "{saved.metadata.name}"</b>
            <div className="fix">In data/saved_models/{saved.folder}/. It is now
              available under Screening.</div>
          </div></div>}
          <div className="card">
            <CrossValidationNote res={res} />
            <ModelCard res={res} model={model} runId={runId}
                       onSaved={setSaved} setError={setError} startOpen
                       onRefresh={reload} />
          </div>
        </>}
      </main>
    </PrintContext.Provider>
  );
}

/* ------------------------------------------------------------- library --- */
function Library({ setError, openRun, goScreening }) {
  const [runs, setRuns] = useState([]);
  const [models, setModels] = useState([]);
  const [cacheInfo, setCacheInfo] = useState(null);

  const load = useCallback(() => {
    api("/api/runs").then(setRuns).catch(e => setError(e.message));
    api("/api/models").then(setModels).catch(e => setError(e.message));
    api("/api/cache").then(setCacheInfo).catch(() => {});
  }, []);
  useEffect(() => { load(); }, []);

  /* A design list is one to three strategy names, and occasionally twenty. Show
     them when they fit and a count when they do not, with the full list on hover -
     a cell that wraps to five lines makes the whole table unreadable. */
  const design = (list) => {
    const items = list || [];
    if (items.length === 0) return <span className="muted">-</span>;
    if (items.length <= 2) return <span title={items.join(", ")}>
      {items.join(", ")}</span>;
    return <span title={items.join(", ")}>{items.length} designs</span>;
  };

  return (
    <>
      <div className="card">
        <div className="spread">
          <div>
            <h2>Past runs</h2>
            <p className="hint">Listed by project and by what was actually tried.
              Hover a cell showing a count to see the full list; the run id is under
              the project name.</p>
          </div>
          <button className="ghost" onClick={load}>Refresh</button>
        </div>
        {runs.length === 0 && <p className="muted">Nothing yet.</p>}
        {runs.length > 0 && <div className="scroll">
          <table className="grid">
            <thead><tr>
              <th>project</th><th>descriptor</th><th>splitting</th>
              <th>preprocessing</th><th>feature selection</th>
              <th title="Descriptors allowed per model. 'auto' is one per three
training rows, the default guard against fitting noise.">max descriptors</th>
              <th>best CV R2</th><th>verdict</th><th>status</th><th>when</th><th></th>
            </tr></thead>
            <tbody>{runs.map(r => (
              <tr key={r.run_id}>
                <td>
                  <b>{r.project_name || <span className="muted">unnamed</span>}</b>
                  <div className="muted" style={{ fontSize: 11 }}>
                    {r.run_id}
                    {r.outcome ? ` - ${outcomeShort(r.outcome)}` : ""}</div>
                </td>
                <td>{design(r.feature_sets)}</td>
                <td>{design(r.design && r.design.splitting)}</td>
                <td>{design(r.design && r.design.preprocessing)}</td>
                <td>{design(r.design && r.design.selection)}</td>
                <td>{(r.design && r.design.max_descriptors) || "-"}</td>
                <td>{num(r.best_cv_r2, 3)}</td>
                <td>{r.best_verdict &&
                  <span className={`tag ${r.best_verdict}`}>{r.best_verdict}</span>}</td>
                <td>{r.status}{r.status === "running" &&
                  ` (${(r.progress && r.progress.percent) || 0}%)`}</td>
                <td className="muted">
                  {(r.created_utc || "").replace("T", " ").slice(0, 16)}</td>
                <td>{r.status === "completed" &&
                  <button className="link" onClick={() => openRun(r.run_id)}>open</button>}</td>
              </tr>))}</tbody>
          </table>
        </div>}
      </div>

      <div className="card">
        <div className="spread">
          <div>
            <h2>Saved models</h2>
            <p className="hint">{models.length === 0
              ? "Save a model from a run's results to reuse it here."
              : "Use these under Screening to predict new molecules."}</p>
          </div>
          {models.length > 0 &&
            <button className="ghost" onClick={goScreening}>Go to Screening</button>}
        </div>
        {models.map(m => (
          <div className="model" key={m.folder}>
            <div>
              <b>{m.name}</b> <span className={`tag ${m.verdict || "untested"}`}>
                {m.verdict || "no verdict recorded"}</span>
              <div className="muted">{m.model_label} - {outcomeLabel(m.outcome)} -{" "}
                {m.n_features} descriptors - CV R2 {num(m.cv_r2, 2)} -{" "}
                from {m.run_id}</div>
            </div>
          </div>
        ))}
      </div>

      {cacheInfo && <div className="card">
        <h2>Cache</h2>
        <p className="hint">{cacheInfo.entries} stored computations, {cacheInfo.size_mb} MB.
          Identical work is never repeated; clearing it costs time, never results.</p>
        <button className="ghost" onClick={async () => {
          await api("/api/cache", { method: "DELETE" }); load();
        }}>Clear the cache</button>
      </div>}
    </>
  );
}

/* ------------------------------------------------------------------ app --- */
const STEPS = ["Data", "Descriptors", "Workflows", "Run", "Results",
               "Screening", "Library"];
const N_NUMBERED = 5;   // Screening and Library are places, not stages

/* `#/run/<run_id>/model/<candidate_id>` renders one model on its own page. The
   results table opens it with window.open, so this is a real second tab loading
   this same file - the cheapest possible router, and no build step. */
function parseHash() {
  const m = /^#\/run\/([A-Za-z0-9_.-]+)\/model\/([A-Za-z0-9_.-]+)$/
    .exec(window.location.hash || "");
  return m ? { runId: m[1], candidateId: m[2] } : null;
}

function App() {
  const [route, setRoute] = useState(parseHash);
  useEffect(() => {
    const on = () => setRoute(parseHash());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);

  const [step, setStep] = useState(0);
  const [error, setError] = useState(null);
  const [status, setStatus] = useState(null);
  const [session, setSession] = useState(null);
  const [featureSets, setFeatureSets] = useState([]);
  const [drop, setDrop] = useState(true);
  const [dropCols, setDropCols] = useState(false);
  const [catalog, setCatalog] = useState(null);
  const [runId, setRunId] = useState(null);
  const [spec, setSpec] = useState({
    outcome: "ee", splits: [], preprocessing: [], selection: [],
    models: [], cv_folds: null, seed: 0, n_best: 10, n_best_scope: "per_workflow",
    manual_features: [], prefilter: null, refine: true,
    // One hold-out fraction for the whole run. 80/20 unless changed, applied to
    // every split that can act on it and reported per workflow where it cannot.
    test_size: 0.2,
    swap_source: "correlated_twins", refine_rounds: 3,
    cobra: true, cobra_cycles: 200, n_cobra: null, validate: true,
    ddg_answered: false,
    n_validated: 5, n_permutations: 50, use_cache: true,
    max_descriptors: null,
    leave_group_out: { group_column: "", held_out_value: "" },
    thresholds: { min_cv_r2: 0.4, min_test_r2: 0.3, max_p_value: 0.05,
                  min_samples_per_feature: 5 },
  });

  /* Fetched once at boot and never again, which is why the header looked frozen
     at "0 cached steps" - the cache genuinely was empty when the page loaded and
     nothing ever asked a second time. */
  const refreshStatus = useCallback(() => {
    api("/api/status").then(setStatus).catch(() => {});
  }, []);
  useEffect(() => { refreshStatus(); }, []);
  useEffect(() => {
    // Only while something is running; a permanent timer on an idle page is noise.
    if (step !== 3) return;
    const t = setInterval(refreshStatus, 60000);
    return () => clearInterval(t);
  }, [step]);
  /* Default or Expert. Remembered per browser, because it is a preference about
     the person rather than about the data; a blocked store (private window)
     simply starts in Default every time. */
  const [uiMode, setUiModeState] = useState(() => {
    try { return localStorage.getItem("workbench-mode") === "expert" ? "expert" : "default"; }
    catch (e) { return "default"; }
  });
  const setUiMode = (m) => {
    if (m === uiMode) return;
    // Going to Expert keeps every setting - Expert simply shows them. Coming back
    // to Default replaces them with the preset, which can undo choices, so ask.
    if (m === "default" && catalog &&
        !window.confirm("Default mode uses its own settings for the run. "
          + "Replace the workflow settings you chose in Expert mode?")) return;
    try { localStorage.setItem("workbench-mode", m); } catch (e) {}
    setUiModeState(m);
    if (m === "default" && catalog)
      setSpec(s => ({ ...s, ...presetSpec(catalog), interface_mode: "default" }));
    else setSpec(s => ({ ...s, interface_mode: m }));
  };

  useEffect(() => {
    api("/api/workflows").then(c => {
      setCatalog(c);
      setSpec(s => ({ ...s, ...defaultsFrom(c),
        ...(uiMode === "default" ? presetSpec(c) : {}),
        interface_mode: uiMode,
        thresholds: { ...s.thresholds, ...c.default_thresholds } }));
    }).catch(e => setError(e.message));
  }, []);

  /* ΔΔG‡ becomes the outcome as soon as it exists, because it is the target this
     literature models - not merely a valid option. Two conditions, and both
     matter: only until the question has been answered (`ddg_answered`), so a
     deliberate choice of ee is never overridden; and the DdgPrompt still puts the
     question on the Workflows step, so the default is stated rather than slipped
     in. Without the first clause the old effect only fired when the current
     outcome had vanished, so ee - which is always present - stayed selected and
     the recommendation was cosmetic. */
  useEffect(() => {
    const outs = session && session.clean && session.clean.available_outcomes;
    if (!outs || !outs.length) return;
    if (!outs.includes(spec.outcome))
      setSpec(s => ({ ...s, outcome: outs.includes("ddg") ? "ddg" : outs[0] }));
    else if (outs.includes("ddg") && !spec.ddg_answered && spec.outcome !== "ddg")
      setSpec(s => ({ ...s, outcome: "ddg" }));
  }, [session]);

  const ready = !!(session && session.clean);
  // Descriptors come from a database OR from the chemist's own columns. Requiring
  // a ticked database left the Run step permanently unreachable for an in-file
  // run - the plan was complete and the gate said "nothing to run yet".
  const inFileCols = ((session && session.mapping) || {}).descriptor_columns || [];
  const configured = ready && (featureSets.length > 0 || inFileCols.length > 0);
  // Step 4 must not be reachable with an empty plan: the backend would fill in
  // its own defaults and the manifest would record choices nobody made.
  const planned = configured && spec.models.length > 0 &&
    expandWorkflows(spec).length > 0 &&
    // The run refuses to fit a penalty, a distance or a kernel on unscaled
    // descriptors, so do not let the Run step be reached in that state.
    (!catalog || unscaledClashes(catalog, spec).length === 0) &&
    ((session.clean.available_outcomes || []).includes(spec.outcome));
  // Results is a place as much as a stage: with no current run it lists the
  // runs on disk to open, instead of being greyed out until Library is visited.
  const canGo = [true, ready, configured, configured, true, true, true];

  if (route) return <ModelDetailPage runId={route.runId}
                                    candidateId={route.candidateId} />;

  return (
    <UiModeCtx.Provider value={uiMode}>
      <header className="top">
        <h1>Reaction correlation workbench</h1>
        <span className="muted">data - descriptors - workflows - models - provenance</span>
        <div className="mode-switch" role="group" aria-label="Interface mode"
             title="Default: load your data, tick a database, and get a set of models with settings chosen for you. Expert: every control.">
          <button className={uiMode === "default" ? "on" : ""}
                  onClick={() => setUiMode("default")}>Default</button>
          <button className={uiMode === "expert" ? "on" : ""}
                  onClick={() => setUiMode("expert")}>Expert</button>
        </div>
        <div className="env">
          {status && <>
            <span title={status.rdkit
              ? "Structures are identified by their RDKit canonical SMILES, so the "
                + "same structure written two ways is one molecule. Without RDKit "
                + "they are matched as text, and a missed match presents as "
                + "'molecule absent from the library' rather than as an error."
              : "Structures are being matched as TEXT. c1ccncc1 and C1=CC=CN=C1 "
                + "are the same pyridine and will not be recognised as such. "
                + "Install rdkit before trusting any coverage report."}>
              {status.rdkit
                ? `RDKit ${status.rdkit_version || "ready"}`
                : "no RDKit: structures matched as text"}</span>
            {" \u00b7 "}
            <span title="Descriptor databases connected to this project.">
              {status.n_feature_sets} descriptor databases</span>
            {" \u00b7 "}
            <span title="Completed computations stored on disk and reused when an
identical step recurs. Clearing it costs time, never results.">
              cache {status.cache.entries} steps
              {status.cache.size_mb ? ` (${status.cache.size_mb} MB)` : ""}</span>
          </>}
        </div>
      </header>
      <nav className="steps">
        {STEPS.map((s, i) => (
          <button key={s} className={i === step ? "active" : canGo[i] ? "done" : ""}
                  disabled={!canGo[i]} onClick={() => setStep(i)}>
            {i < N_NUMBERED ? `${i + 1}. ` : ""}{s}
          </button>
        ))}
      </nav>
      <main>
        <Err e={error} onClose={() => setError(null)} />
        {step === 0 && <StepData session={session}
          setSession={s => { setSession(s); if (s && s.clean) setStep(1); }}
          setSessionStay={setSession}
          setError={setError} catalog={catalog} featureSets={featureSets} />}
        {step === 1 && <StepFeatures session={session} chosen={featureSets}
          setChosen={setFeatureSets} setError={setError}
          spec={spec} setSpec={setSpec}
          goNext={(d, dc) => { setDrop(d); setDropCols(!!dc); setStep(2); }} />}
        {step === 2 && <StepWorkflows catalog={catalog} setSession={setSession} setError={setError} spec={spec} setSpec={setSpec}
          session={session} featureSets={featureSets} drop={drop}
          dropCols={dropCols}
          goNext={() => setStep(3)} />}
        {step === 3 && (planned
          ? <StepRun session={session} spec={spec} featureSets={featureSets}
              drop={drop} dropCols={dropCols} setError={setError}
              onFinished={(id) => { setRunId(id); setStep(4); refreshStatus(); }} />
          : <div className="card">
              <h2>Nothing to run yet</h2>
              <p className="hint">Go back to <b>Workflows</b> and tick at least one
                splitting strategy, one preprocessing recipe, one selection method and
                one model family, with an outcome this table actually contains.
                {catalog && unscaledClashes(catalog, spec).length > 0 &&
                  <> One of your models needs scaled descriptors and one of your
                  recipes provides none - the Workflows step names the pair.</>}</p>
              <button className="primary" onClick={() => setStep(2)}>
                Back to Workflows</button>
            </div>)}
        {step === 4 && <StepResults runId={runId} setError={setError}
                       openRun={(id) => setRunId(id)} />}
        {step === 5 && <Screening session={session} setError={setError}
                                  catalog={catalog} />}
        {step === 6 && <Library setError={setError}
          openRun={(id) => { setRunId(id); setStep(4); }}
          goScreening={() => setStep(5)} />}
      </main>
    </UiModeCtx.Provider>
  );
}

const root = document.getElementById("root");
root.dataset.started = "1";   // tells index.html the boot watchdog can stand down
ReactDOM.createRoot(root).render(<App />);
