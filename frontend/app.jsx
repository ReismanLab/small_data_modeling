/* Ligand correlation workbench - single-file interface, no build step. */
const { useState, useEffect, useRef, useCallback } = React;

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

function StructureGrid({ items, note }) {
  if (!items) return null;
  return (
    <>
      {note && <p className="muted">{note}</p>}
      <div className="sgrid">
        {items.map((it, i) => (
          <figure key={i} className={it.canonical ? "" : "unreadable"}>
            <img src={`data:image/svg+xml;utf8,${encodeURIComponent(it.svg)}`}
              alt={it.smiles} />
            <figcaption title={it.smiles}>
              {it.label || it.smiles}
              {!it.canonical && <span className="tag fail">unreadable</span>}
            </figcaption>
          </figure>))}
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
    if (!d || !host.current) return;
    host.current.innerHTML = d.div;
    const sc = document.createElement("script");
    sc.type = "text/javascript";
    sc.text = d.script.replace(/<\/?script[^>]*>/g, "");
    host.current.appendChild(sc);
  }, [state.payload]);

  if (state.error) return <div className="issue warning"><b>{state.error}</b></div>;
  if (state.loading) return <p className="muted">Building the interactive plot...</p>;
  return (
    <div style={{ marginTop: 10 }}>
      <div ref={host} />
      {caption && <div className="muted" style={{ marginTop: 4 }}>{caption}</div>}
      {state.payload && state.payload.variance_explained &&
        <div className="muted">
          Projection fitted on the {state.payload.n_measured} measured ligands only,
          using {state.payload.descriptors.length} descriptor(s) from the model;
          the {state.payload.n_candidates} library candidates are pushed through it.
          A candidate far from the squares is a ligand the model must extrapolate to.
        </div>}
    </div>
  );
}

function Err({ e, onClose }) {
  if (!e) return null;
  return <div className="err"><b>Something went wrong.</b> {String(e)}
    {onClose && <> <button className="link" onClick={onClose}>dismiss</button></>}</div>;
}

function Pick({ on, disabled, label, desc, meta, children, onClick }) {
  return (
    <div className={`pick ${on ? "on" : ""} ${disabled ? "bad" : ""}`}
         onClick={disabled ? undefined : onClick}>
      <input type="checkbox" checked={!!on} disabled={disabled} readOnly />
      <div style={{ flex: 1 }}>
        <div className="label">{label}</div>
        {desc && <div className="desc">{desc}</div>}
        {meta && <div className="meta">{meta}</div>}
        {children}
      </div>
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
function SessionStructures({ session, column, setError }) {
  const [gal, setGal] = useState(null);
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const id = session && session.session_id;
  const hash = session && session.table_hash;
  const confirmed = !!(session && session.clean);

  /* A new file, a re-read at a different header row, or a different ligand
     column all invalidate what is on screen. */
  useEffect(() => { setGal(null); setOpen(false); }, [id, hash, column, confirmed]);

  const show = async () => {
    setOpen(true); setBusy(true);
    /* Before the mapping is confirmed there is no tidy table, so draw the column
       that is selected right now - which is exactly when a wrong header row or a
       wrong column shows itself. */
    const q = confirmed ? "" : `&column=${encodeURIComponent(column || "")}`;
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
          disabled={!confirmed && !column}>Draw the ligands</button>}
      </div>
      <p className="hint">Every ligand in the table, drawn from its SMILES with
        (R)/(S) labels. Check these before anything else: the sign of ee depends on
        the configuration, so a stereocentre lost in transcription changes the
        answer rather than breaking the run.</p>
      {!confirmed && !column &&
        <p className="muted">Choose the ligand column above first.</p>}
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
          {" "}{gal.n_total} ligands.</p>}
        <StructureGrid items={gal.items} />
      </>}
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
        {f.header_row_source === "detected" ? "Detected: " : ""}
        {f.header_row_reason || `row ${(f.header_row || 0) + 1}`}.
        {changed && " Re-read to apply the change - the column mapping is redone."}
      </span>
    </div>
  );
}

function StepData({ session, setSession, setError }) {
  const [over, setOver] = useState(false);
  const [busy, setBusy] = useState(false);
  const [map, setMap] = useState(session ? { ...session.mapping } : null);
  const [policy, setPolicy] = useState("mean");
  const fileRef = useRef();

  /* Re-reading the file at a different header row re-detects the columns, so the
     dropdowns must follow the new detection rather than keep names that may no
     longer exist. Keyed on the table hash: that is what changed. */
  const hash = session && session.table_hash;
  useEffect(() => {
    if (session) setMap({ ...session.mapping });
  }, [session && session.session_id, hash]);

  const upload = async (file) => {
    setBusy(true); setError(null);
    try {
      const fd = new FormData(); fd.append("file", file);
      const s = await api("/api/upload", { method: "POST", body: fd });
      setMap({ ...s.mapping }); setSession(s);
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  };

  const confirm = async () => {
    setBusy(true); setError(null);
    try {
      setSession(await post(`/api/sessions/${session.session_id}/mapping`,
        { ...map, replicate_policy: policy }));
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  };

  if (!session) return (
    <div className="card">
      <h2>Start with your table</h2>
      <p className="hint">An Excel or CSV file with one row per experiment. It needs a
        column of ligand SMILES; yield and ee columns are found automatically if present.
        A table of ligands only is fine too - you can screen those with a saved model.</p>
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
    </div>
  );

  const cols = session.detected.all_columns;
  const opt = (v) => <option key={v || "-none-"} value={v || ""}>{v || "- none -"}</option>;
  const single = (key, title, help) => (
    <div>
      <label className="field">{title}</label>
      <select value={(map && map[key]) || ""}
              onChange={e => setMap({ ...map, [key]: e.target.value || null })}>
        {[null, ...cols].map(opt)}
      </select>
      {help && <div className="muted" style={{ marginTop: 4 }}>{help}</div>}
    </div>
  );

  return (
    <>
      <div className="card">
        <div className="spread">
          <div>
            <h2>{session.file.original_name}</h2>
            <p className="hint">{session.file.n_rows} rows, {session.file.n_columns} columns
              {session.file.sheet_used ? ` - sheet "${session.file.sheet_used}"` : ""}
              {` - names from row ${(session.file.header_row || 0) + 1}`}
              {" - fingerprint "}{session.file.sha256_16}</p>
          </div>
          <button className="ghost" onClick={() => { setMap(null); setSession(null); }}>
            Use a different file
          </button>
        </div>
        <ReadOptions session={session} setSession={setSession} setError={setError} />
        <Table columns={session.preview.columns} rows={session.preview.rows} />
      </div>

      <div className="card">
        <h2>Which column is which</h2>
        <p className="hint">These were detected from the file. Correct anything that is
          wrong, then confirm.</p>
        <div className="grid2">
          {single("ligand", "Ligand structure (SMILES)", session.detected.evidence.ligand)}
          {single("ee", "Enantiomeric excess", session.detected.evidence.ee)}
          {single("yield", "Yield", session.detected.evidence.yield)}
          {single("ligand_name", "Ligand name or code (optional)")}
          <div>
            <label className="field">Repeated ligands</label>
            <select value={policy} onChange={e => setPolicy(e.target.value)}>
              <option value="mean">average the replicates</option>
              <option value="median">take the median</option>
              <option value="first">keep the first row</option>
              <option value="none">keep every row separately</option>
            </select>
          </div>
        </div>
        {((session.detected.reference || []).length > 0 ||
          (session.detected.notes || []).length > 0) &&
          <p className="muted" style={{ marginTop: 12 }}>
            Carried through untouched for traceability:{" "}
            {[...(session.detected.reference || []),
              ...(session.detected.notes || [])].join(", ")}
          </p>}
      </div>

      <div className="card">
        <h2>Checks</h2>
        {session.issues.length === 0
          ? <div className="issue info"><b>No problems found.</b></div>
          : <Issues items={session.issues} />}
        <div className="row" style={{ marginTop: 14 }}>
          <button className="primary" onClick={confirm}
                  disabled={busy || !(map && map.ligand)}>
            {busy ? "Checking..." : "Confirm and continue"}
          </button>
          {session.clean && <span className="muted">
            Ready: {session.clean.rows_out} ligands
            {session.clean.rows_dropped_invalid_smiles ?
              ` - ${session.clean.rows_dropped_invalid_smiles} dropped (unreadable structure)` : ""}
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

      <SessionStructures session={session} column={map && map.ligand}
                         setError={setError} />
    </>
  );
}

/* --------------------------------------------------- step 2: descriptors --- */
/* Connecting a database that lives elsewhere - typically a synced group folder.
   Only the path is stored; no descriptor value is copied into the project. */
function ConnectStore({ onDone, setError }) {
  const [open, setOpen] = useState(false);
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
      <h3>Connect a database</h3>
      <p className="hint">Point at the folder holding <code>metadata.json</code>.
        It can sit in Box, SharePoint, Drive or on a network share — anywhere this
        Mac can see it. Nothing is copied: the app reads it in place, so when the
        folder syncs, the app sees the new data.</p>
      <div className="row">
        <div>
          <label className="field">Name it (shown in the list)</label>
          <input type="text" value={key} placeholder="NiH2"
            onChange={e => setKey(e.target.value)} />
        </div>
        <div style={{ flex: 1, minWidth: 320 }}>
          <label className="field">Folder path</label>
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
        A CSV or Excel file with a ligand SMILES column and the descriptor columns.
        It is stored as a new batch — nothing already in the database is rewritten.
        Where this batch gives a value for a ligand already present, that value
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
        ({r.n_new_ligands} new ligands, {r.n_superseded_ligands} replaced).
        Store is now at version {r.version}.</b>
      <div className="fix">
        {r.n_unreadable_structures > 0 && <div>
          {r.n_unreadable_structures} row(s) had an unreadable structure and were
          skipped: {(r.unreadable_structures || []).join(", ")}</div>}
        {r.n_duplicate_rows_in_input > 0 && <div>
          {r.n_duplicate_rows_in_input} row(s) named the same ligand twice; the
          last one was kept.</div>}
        {(r.columns_new_to_the_store || []).length > 0 && <div>
          New descriptor columns: {r.columns_new_to_the_store.join(", ")}. Every
          ligand already in the database is blank for these, so they count as
          incomplete for this descriptor until you add a batch that fills it in.</div>}
        {(r.columns_missing_from_this_batch || []).length > 0 && <div>
          This batch says nothing about {r.columns_missing_from_this_batch.join(", ")}.
          Ligands it introduces are incomplete for those descriptors; ligands it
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
function PrefilterPanel({ session, featureSets, drop, spec, setSpec, setError }) {
  const [data, setData] = useState(null);
  const [busy, setBusy] = useState(false);
  const pf = spec.prefilter || null;
  const on = !!pf;
  const corr = pf ? pf.max_correlation : 0.95;
  const minVar = pf ? pf.min_variance : 1e-4;

  const load = async (over) => {
    setBusy(true); setError(null);
    try {
      setData(await post(`/api/sessions/${session.session_id}/prefilter`, {
        feature_sets: featureSets, drop_incomplete: drop,
        min_variance: (over && over.min_variance) ?? minVar,
        max_correlation: (over && over.max_correlation) ?? corr,
      }));
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  };

  const setPf = (patch) => setSpec({ ...spec,
    prefilter: { min_variance: minVar, max_correlation: corr, ...patch } });

  if (!featureSets.length) return null;
  return (
    <div className="card">
      <div className="spread">
        <h2>First pass over the descriptor table</h2>
        <button className="ghost" onClick={() => load()} disabled={busy}>
          {busy ? "Counting..." : data ? "Recount" : "Show me the curve"}</button>
      </div>
      <p className="hint">Optional, and it runs once over the whole table before any
        split. Both filters are unsupervised - neither looks at your ee or yield - so
        neither can invent a correlation. They do see the descriptor values of the
        ligands you will later hold out, which is the trade you are making here.
        The per-fold preprocessing afterwards is unchanged: still fitted on each
        fold&rsquo;s training rows only.</p>

      <Pick on={on} label="Run the first pass"
        desc="Drop near-constant descriptors, then drop near-duplicates, before the
              modelling preprocessing sees the table."
        onClick={() => setSpec({ ...spec,
          prefilter: on ? null : { min_variance: 1e-4, max_correlation: 0.95 } })} />

      {on && <>
        <div className="row" style={{ marginTop: 12, alignItems: "flex-end" }}>
          <div style={{ flex: 1, minWidth: 260 }}>
            <label className="field">Drop descriptors correlated above |r| ={" "}
              {Number(corr).toFixed(3)}</label>
            <input type="range" min="0.50" max="1.00" step="0.005" value={corr}
              style={{ width: "100%" }}
              onChange={e => setPf({ max_correlation: +e.target.value })}
              onMouseUp={e => load({ max_correlation: +e.target.value })}
              onTouchEnd={e => load({ max_correlation: +e.target.value })} />
            <div className="muted">Independence required: {(1 - corr).toFixed(3)}</div>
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

        {data && data.at_setting && <div className="metrics" style={{ marginTop: 12 }}>
          <div className="metric"><b>{data.at_setting.n_out}</b>
            <span>descriptors kept of {data.at_setting.n_in}</span></div>
          <div className="metric"><b>{data.at_setting.n_dropped_near_zero_variance}</b>
            <span>near-constant</span></div>
          <div className="metric"><b>{data.at_setting.n_dropped_correlated}</b>
            <span>near-duplicates</span></div>
          <div className="metric"><b>{data.at_setting.n_rows_used}</b>
            <span>ligands it was computed on</span></div>
        </div>}

        {data && <BokehBox payload={data} />}
        {data && <p className="muted">The dashed line is your current threshold.
          Descriptors dropped here are not lost to the run: descriptor swapping
          puts a discarded near-duplicate back if it fits better, which is exactly
          what it is for.</p>}
      </>}
    </div>
  );
}

function StepFeatures({ session, chosen, setChosen, setError, goNext,
                        spec, setSpec }) {
  const [sets, setSets] = useState([]);
  const [cov, setCov] = useState(null);
  const [drop, setDrop] = useState(true);
  const [vspace, setVspace] = useState(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState(null);
  const [batch, setBatch] = useState(null);

  const loadSets = useCallback(() => {
    api("/api/features").then(d => setSets(d.feature_sets))
      .catch(e => setError(e.message));
  }, []);
  useEffect(() => { loadSets(); }, []);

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

  const requestCalc = async (setKey, ligands) => {
    setBusy(true);
    try {
      const r = await post("/api/features/request-calculation", {
        feature_set: setKey, ligands, session_id: session.session_id,
        note: "Requested from the interface because descriptors were missing.",
      });
      setMessage(`A job specification for ${r.n_ligands} ligands was written to ` +
        `${r.path}. It restates the exact protocol recorded in that database's ` +
        `metadata, so new numbers stay comparable with the existing rows.`);
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  };

  return (
    <>
      <div className="card">
        <h2>Descriptor sets</h2>
        <p className="hint">Each of these is a database of computed descriptors carrying
          its own record of how it was produced. Pick one or several - descriptors from
          several sets are simply used side by side.</p>
        {sets.length === 0 && <p className="muted">
          No descriptor database yet. Connect one below, or see the README in
          data/features/ for the two files each database needs.</p>}
        {sets.map(fs => (
          <Pick key={fs.key} on={chosen.includes(fs.key)} disabled={!fs.usable}
                onClick={() => toggle(fs.key)} label={fs.label}
                desc={fs.description || fs.metadata_error}
                meta={fs.usable
                  ? `${fs.n_ligands} ligands - ${fs.n_descriptors} descriptors - ` +
                    `${Object.keys(fs.groups || {}).length} groups - version ${fs.version || "?"}` +
                    (fs.store ? ` - ${fs.store.n_batches} batches, last added ` +
                      `${(fs.store.last_added || "").slice(0, 10)}` : "") +
                    (fs.external ? ` - ${fs.location}` : "")
                  : fs.metadata_error}>
            {fs.usable && <>
              {!fs.metadata_ok && <div className="issue warning" style={{ marginTop: 8 }}>
                <b>Incomplete provenance metadata</b>
                <div className="fix">{(fs.metadata_problems || []).join("; ")}. Models
                  built on this database will not be fully reproducible until these are
                  filled in.</div>
              </div>}
              {(fs.store && fs.store.problems || []).length > 0 &&
                <div className="issue warning" style={{ marginTop: 8 }}>
                  <b>Some batches are not readable right now</b>
                  <div className="fix">{fs.store.problems.join(" ")}</div>
                </div>}
              <details onClick={e => e.stopPropagation()}>
                <summary>How these numbers were computed</summary>
                <dl className="kv" style={{ marginTop: 8 }}>
                  {Object.entries(fs.computation || {}).map(([k, v]) =>
                    <React.Fragment key={k}><dt>{k}</dt><dd>{String(v)}</dd></React.Fragment>)}
                  {Object.entries(fs.provenance || {}).map(([k, v]) =>
                    <React.Fragment key={"p" + k}><dt>{k}</dt><dd>{String(v)}</dd></React.Fragment>)}
                  {fs.citation && <><dt>citation</dt><dd>{fs.citation}</dd></>}
                  {fs.external && <><dt>read from</dt><dd>{fs.location}</dd></>}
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
              </details>
            </>}
            {/* also offered for an empty store: the first batch has to get in
                somehow, and that is exactly when the set is not yet usable */}
            <AddBatch fs={fs} setError={setError}
              onDone={(r) => { setBatch(r); setCov(null); loadSets(); }} />
            {!fs.usable && fs.layout === "append-only-batches" &&
              <div className="muted" style={{ marginTop: 6 }}>
                Connected, but empty so far — add a first batch of descriptors.</div>}
          </Pick>
        ))}
        <div className="row" style={{ marginTop: 12 }}>
          <button className="primary" onClick={check} disabled={!chosen.length || busy}>
            {busy ? "Checking..." : "Check my ligands against these"}
          </button>
          <ConnectStore setError={setError}
            onDone={() => { setCov(null); loadSets(); }} />
        </div>
      </div>

      {batch && <div className="card"><BatchReport r={batch} /></div>}

      <PrefilterPanel session={session} featureSets={chosen} drop={drop}
        spec={spec} setSpec={setSpec} setError={setError} />

      {message && <div className="card"><div className="issue info">
        <b>Calculation requested</b><div className="fix">{message}</div></div></div>}

      {cov && <div className="card">
        <h2>Coverage</h2>
        <p className="hint">{cov.n_complete} of {cov.n_ligands} ligands have every
          descriptor in every set you chose. {cov.total_descriptors} descriptors available
          in total.</p>
        {Object.entries(cov.per_set).map(([k, v]) => (
          <div key={k} style={{ marginBottom: 12 }}>
            <div className="spread">
              <div><b>{v.label}</b> <span className="tag">{v.n_covered} usable</span>
                {v.n_absent > 0 &&
                  <span className="tag fail">{v.n_absent} not in the database</span>}
                {v.n_partial > 0 &&
                  <span className="tag borderline">{v.n_partial} missing some descriptors</span>}
              </div>
              {v.n_missing > 0 && <button className="ghost"
                onClick={() => requestCalc(k, v.missing_ligands)}>
                Request these calculations</button>}
            </div>
            {v.n_partial > 0 && <div className="issue warning" style={{ marginTop: 6 }}>
              <b>Some descriptors were added to this database after these ligands</b>
              <div className="fix">Blank for:{" "}
                {Object.entries(v.blank_columns || {}).map(([c, n]) =>
                  `${c} (${n} ligands)`).join(", ")}. Only those columns need
                computing — the rest of each ligand is already done.</div>
            </div>}
            {v.n_missing > 0 && <details>
              <summary>Which ligands are affected</summary>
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
        {cov.n_incomplete > 0 && <>
          <Pick on={drop} onClick={() => setDrop(!drop)}
            label={`Drop the ${cov.n_incomplete} ligands that lack descriptors`}
            desc="Recommended. The alternative is to keep them, and their missing
                  descriptors are then filled with the training-set median - a made-up
                  number that the model will treat as a measurement." />
          {!drop && <div className="issue warning">
            <b>Keeping them means imputing them</b>
            <div className="fix">{cov.n_incomplete} ligands will enter the model with
              median-filled descriptors. Any correlation involving those ligands is
              partly an artefact of that filling. The run records this either way.</div>
          </div>}
        </>}
        {vspace && vspace.n_candidates > 0 && <p className="muted">
          These databases also hold {vspace.n_candidates} ligands that are not in your
          table. That is the virtual screening space available once you save a model.</p>}
        <div className="row" style={{ marginTop: 12 }}>
          <button className="primary" onClick={() => goNext(drop)}
                  disabled={cov.n_complete < 8}>
            Continue with {drop ? cov.n_complete : cov.n_ligands} ligands
          </button>
          {cov.n_complete < 8 && <span className="muted">
            At least 8 ligands with complete descriptors are needed to model anything.</span>}
        </div>
      </div>}
    </>
  );
}

/* ----------------------------------------------------- step 3: workflows --- */
/* Which options start ticked comes from the backend registries, so adding a
   strategy there needs no change here. */
function defaultsFrom(catalog) {
  const on = (list) => list.filter(x => x.default).map(x => x.key);
  return {
    splits: on(catalog.splits),
    preprocessing: on(catalog.preprocessing),
    selection: on(catalog.selection),
    models: catalog.default_models,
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
      <p className="hint" style={{ flex: 1, minWidth: 240 }}>
        Every row with that value is held out. If the column varies within a
        ligand - a ligand run in two reactions - that ligand appears on both
        sides. That is the intended question for leave-one-reaction-out, and the
        run records it, but the score is then not a test on unseen ligands.
      </p>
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
function DescriptorPicker({ session, featureSets, drop, spec, setSpec }) {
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
      prefilter: spec.prefilter || null, preprocessing: spec.preprocessing || [],
    }).then(d => { if (!dead) setData(d); })
      .catch(e => { if (!dead) setErr(e.message); });
    return () => { dead = true; };
  }, [featureSets.join(","), drop, pfKey, recipes]);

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
        {picked.length} chosen. With roughly {nTrain} training ligands the usual
        guard is about {guard} descriptor{guard === 1 ? "" : "s"} - one per three
        rows. The exact figure depends on how many ligands have full descriptors,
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

function StepWorkflows({ catalog, spec, setSpec, session, featureSets, drop,
                        goNext }) {
  if (!catalog) return <div className="card"><p className="muted">Loading options...</p></div>;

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
  const kept = spec.n_best_scope === "per_workflow"
    ? spec.n_best * combos : spec.n_best;

  if (outcomes.length === 0) return (
    <div className="card">
      <h2>This table has no measured outcome</h2>
      <p className="hint">There is no yield or ee column, so there is nothing to fit a
        model to. That is a fine place to be — it is what virtual screening is for.</p>
      <div className="issue info">
        <b>What you can do instead</b>
        <div className="fix">Go to <b>Library</b> and screen these ligands with a model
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
        <div className="row">
          <div>
            <label className="field">Outcome to model</label>
            <select value={spec.outcome}
                    onChange={e => setSpec({ ...spec, outcome: e.target.value })}>
              {outcomes.map(o => <option key={o} value={o}>{o}</option>)}
            </select>
          </div>
          <div>
            <label className="field">Train / validation split</label>
            <select value={spec.cv_folds === null ? "" : String(spec.cv_folds)}
                    onChange={e => setSpec({ ...spec,
                      cv_folds: e.target.value === "" ? null : +e.target.value })}>
              <option value="">choose from the dataset size</option>
              <option value="0">leave one ligand out</option>
              <option value="3">3-fold</option>
              <option value="5">5-fold</option>
              <option value="10">10-fold</option>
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
        <p className="hint" style={{ marginTop: 10 }}>
          The <b>train / validation</b> split is the inner loop - it scores
          candidate models and picks the descriptors. It is grouped by ligand and
          balanced on the outcome, and it is <b>not tuned</b>: choosing the fold
          assignment that scores best is how an optimistic number is made. Below
          26 ligands it uses <b>leave one ligand out</b>, because on 13 ligands the
          choice of 5-fold assignment moved CV R&sup2; from &minus;0.53 to +0.69 -
          more than the signal - while leave-one-out is unique and reproduces
          exactly. Above that it uses 5-fold averaged over 5 assignments, with the
          spread reported beside the mean.
        </p>
      </div>

      <div className="card">
        <h3>Train / test splitting</h3>
        {catalog.splits.map(s => (
          <React.Fragment key={s.key}>
            <Pick on={spec.splits.includes(s.key)} label={s.label}
                  desc={s.description} onClick={() => toggleList("splits", s.key)} />
            {s.key === "leave_group_out" && spec.splits.includes(s.key) &&
              <GroupColumnPicker session={session} spec={spec} setSpec={setSpec} />}
          </React.Fragment>
        ))}
      </div>

      <div className="card">
        <h3>Preprocessing</h3>
        {catalog.preprocessing.map(s => (
          <Pick key={s.key} on={spec.preprocessing.includes(s.key)} label={s.label}
                desc={s.description} onClick={() => toggleList("preprocessing", s.key)} />
        ))}
      </div>

      <div className="card">
        <h3>Descriptor selection</h3>
        {catalog.selection.map(s => (
          <React.Fragment key={s.key}>
            <Pick on={spec.selection.includes(s.key)} label={s.label}
                  desc={s.description} onClick={() => toggleList("selection", s.key)} />
            {s.key === "manual" && spec.selection.includes("manual") &&
              <DescriptorPicker session={session} featureSets={featureSets || []}
                                drop={drop} spec={spec} setSpec={setSpec} />}
          </React.Fragment>
        ))}
      </div>

      <div className="card">
        <h3>Model families</h3>
        {catalog.models.map(m => (
          <Pick key={m.key} on={spec.models.includes(m.key)} label={m.label}
                desc={m.description} meta={`${m.n_settings} hyperparameter setting(s)`}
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
          <p className="hint" style={{ flex: 1, minWidth: 280 }}>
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
          </p>
        </div>}
        <Pick on={spec.validate} onClick={() => setSpec({ ...spec, validate: !spec.validate })}
          label="Test against chance (y-randomisation)"
          desc="Shuffle the outcome, redo the whole descriptor search, and count how often
                chance does as well. This is what separates a real correlation from a
                lucky search." />
        <Pick on={spec.cobra} onClick={() => setSpec({ ...spec, cobra: !spec.cobra })}
          label="Run the COBRA battery (extrapolation and a simulated campaign)"
          desc="Leave-one-out Q2, scaled y-scrambling R2, bootstrap stability of both
                predictions and coefficients, prediction of the best few ligands the
                model never saw, and a simulated optimisation campaign scored by
                precision and recall. Cao & Cavallo, Cell Rep. Phys. Sci. 2024, 5,
                102348. Runs on the same models as the permutation test." />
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
          <p className="hint" style={{ flex: 1, minWidth: 260 }}>
            Leave blank for one descriptor per three training rows - the default
            guard against fitting noise. That guard is why every model tends to
            report the same number of descriptors: with 17 training ligands the
            limit is 5, and it overrides each selector&rsquo;s own setting. Raising
            it is allowed and recorded, but the fit statistics get less trustworthy
            as you do.
          </p>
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
                      manualEmpty}>
            Estimate the time
          </button>
        </div>
      </div>
    </>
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

function toRunSpec(spec, featureSets, drop) {
  return {
    outcome: spec.outcome, feature_sets: featureSets, drop_incomplete: drop,
    workflows: expandWorkflows(spec), models: spec.models,
    cv_folds: spec.cv_folds, cv_repeats: null, seed: spec.seed,
    n_best: spec.n_best,
    refine: spec.refine, validate: spec.validate,
    n_best_scope: spec.n_best_scope,
    prefilter: spec.prefilter || null,
    swap_source: spec.swap_source, refine_rounds: spec.refine_rounds,
    cobra: spec.cobra, cobra_cycles: spec.cobra_cycles,
    n_validated: spec.n_validated, n_permutations: spec.n_permutations,
    thresholds: spec.thresholds, use_cache: spec.use_cache,
    max_descriptors: spec.max_descriptors ?? null,
  };
}

function StepRun({ session, spec, featureSets, drop, setError, onFinished }) {
  const [est, setEst] = useState(null);
  const [busy, setBusy] = useState(false);
  const [runId, setRunId] = useState(null);
  const [prog, setProg] = useState(null);

  useEffect(() => {
    setBusy(true);
    post(`/api/sessions/${session.session_id}/estimate`,
         toRunSpec(spec, featureSets, drop))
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
                           toRunSpec(spec, featureSets, drop));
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
          <div className="metric"><b>{est.n_ligands_used}</b><span>ligands used</span></div>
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
                permutations, or fewer models tested, is the dial there.</>}
            </div>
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
            <dt>train / validation</dt>
            <dd>{est.n_fits.leave_one_ligand_out
              ? `leave one ligand out - ${est.n_fits.cv_folds} fits per model`
              : `${est.n_fits.cv_folds}-fold x ${est.n_fits.cv_repeats} assignment(s)` +
                ` = ${est.n_fits.fits_per_cross_validation} fits per model`}</dd>
            <dt>cores assumed</dt><dd>{est.assumed_parallelism} of {est.cpu_count}</dd>
            {Object.entries(est.seconds_per_fit).map(([k, v]) =>
              <React.Fragment key={k}><dt>{k}</dt><dd>{v}s per fit</dd></React.Fragment>)}
          </dl>
          <p className="muted">{est.note}</p>
        </details>
        {est.n_ligands_dropped > 0 && <p className="muted">
          {est.n_ligands_dropped} ligand(s) left out for missing descriptors.</p>}
        {est.n_ligands_imputed > 0 && <p className="muted">
          {est.n_ligands_imputed} ligand(s) kept with median-filled descriptors,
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
  return (
    <div style={{ marginTop: 10 }}>
      <img className="plot" alt={kind} src={`/api/runs/${runId}/plot?${q.toString()}`} />
      {caption && <div className="muted" style={{ marginTop: 4 }}>{caption}</div>}
    </div>
  );
}

/* The COBRA battery. Kept as its own block because it answers a different
   question from everything above it: not "does this model describe the ligands I
   measured" but "would it have found the good ones". */
function CobraPanel({ c }) {
  const e = c.extrapolate || {};
  const o = c.optimisation_cycles || {};
  const b = c.bootstrap || {};
  const ys = c.y_scrambling || {};
  const l = c.leave_one_out || {};
  return (
    <>
      <h3>COBRA battery</h3>
      <p className="muted">Cao &amp; Cavallo, <i>Cell Rep. Phys. Sci.</i> 2024, 5,
        102348. Reimplemented against this project&rsquo;s estimators - see
        backend/cobra.py.</p>

      <div className="metrics">
        <div className="metric"><b>{num(l.q2, 2)}</b><span>Q&sup2; leave-one-ligand-out</span></div>
        <div className="metric"><b>{num(ys.scaled_r2_max, 2)}</b><span>scaled R&sup2;, best shuffle</span></div>
        <div className="metric"><b>{num(b.mad_coefficients, 2)}</b><span>coefficient wander</span></div>
        <div className="metric"><b>{num(e.mae, 2)}</b><span>MAE on the best {e.n_held_out}</span></div>
        <div className="metric"><b>{o.precision === null || o.precision === undefined
          ? "-" : num(o.precision, 2)}</b><span>campaign precision</span></div>
      </div>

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
        <b>Predicting the best {e.n_held_out} ligand(s) it never saw: MAE {num(e.mae, 2)}.</b>
        <div className="fix">
          Trained on the range [{num(e.training_range && e.training_range[0], 1)},{" "}
          {num(e.training_range && e.training_range[1], 1)}], asked for ligands measured at{" "}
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
        <div className="fix">Of the ligands this model would have told you to make,{" "}
          {o.precision === null ? "it never recommended one"
            : `${(o.precision * 100).toFixed(0)}% were actually good`} - against a base
          rate of {(o.base_rate_good * 100).toFixed(0)}% if you had picked at random.
          Recall {num(o.recall, 2)} is the share of the good ligands it would have
          found at all. {o.note}</div>
      </div>}

      {b.mad_predictions !== null && b.mad_predictions !== undefined &&
        <div className="issue info">
          <b>Bootstrap stability over {b.n_cycles} refits, {b.n_ligands_out_per_cycle}{" "}
            ligand(s) held out each time.</b>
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

/* What the inner loop actually did. Shown once at the top of the results rather
   than per model, because it is a property of the run. */
function CrossValidationNote({ res }) {
  const cv = res.cross_validation;
  if (!cv) return null;
  return (
    <div className="issue info">
      <b>Train / validation: {cv.leave_one_ligand_out
        ? `leave one ligand out (${cv.folds} folds)`
        : `${cv.folds}-fold` + (cv.repeats > 1
            ? `, averaged over ${cv.repeats} fold assignments` : "")}.</b>
      <div className="fix">{cv.reason} The protocol was chosen once from the
        dataset size and not tuned - picking the split that scores best is how an
        optimistic number is made, so it is deliberately not an option.</div>
    </div>
  );
}

function ModelCard({ res, model, runId, onSaved, setError }) {
  const [open, setOpen] = useState(model.rank === 1);
  const [plot, setPlot] = useState("parity");
  const [interactive, setInteractive] = useState(false);
  const [name, setName] = useState("");
  const v = model.validity;
  const eq = model.coefficients;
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

  const equation = eq ? `${res.outcome} = ${num(eq.intercept, 3)}` +
    Object.entries(eq.terms).map(([k, c]) =>
      ` ${c >= 0 ? "+" : "-"} ${Math.abs(c).toFixed(3)}*${k.split("::").pop()}`).join("") +
    "\n\n(descriptors are standardised, so coefficients are directly comparable)" : null;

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

      <div className="metrics">
        {/* Lead with the honest number. Where descriptor swapping fired, the
            model's own cv_r2 is the maximum of the swaps it tried, so the
            procedure-level estimate from before refinement is the one to read. */}
        <div className="metric">
          <b>{num(model.cv_r2_nested_before_refinement ?? model.cv_r2, 2)}</b>
          <span title="Out-of-fold R2 with folds grouped by ligand and the
preprocessing and descriptor selection refitted inside every fold. Choosing
descriptors once on the whole training set and then cross-validating those same
rows scored a pure-noise outcome at about +0.5, so that shortcut is gone.">
            cross-validated R2 (nested)</span></div>
        {(model.cv || {}).n_repeats > 1 && model.cv_r2_std > 0 &&
          <div className="metric"><b>&plusmn;{num(model.cv_r2_std, 2)}</b>
            <span title="Standard deviation of the cross-validated R2 across fold
assignments. The assignment is arbitrary, so this is the uncertainty the headline
number carries before anything about the model is considered.">
              over {model.cv.n_repeats} fold assignments</span></div>}
        {(model.cv || {}).folds >= model.n_train &&
          <div className="metric"><b>LOO</b>
            <span title="Leave one ligand out: every ligand is predicted once by a
model that never saw it. There is no fold assignment to choose, so this number
reproduces exactly and carries no arbitrary component.">
              one ligand at a time</span></div>}
        {model.cv_r2_is_optimised &&
          <div className="metric"><b>{num(model.cv_r2, 2)}</b>
            <span title="After descriptor swapping. The swap search picks the best
of many combinations by this very score, from outside the cross-validation loop,
so it is an optimum rather than an estimate of accuracy.">
              after swaps (optimised)</span></div>}
        {model.cv_r2_selection_outside !== null &&
         model.cv_r2_selection_outside !== undefined &&
          <div className="metric">
            <b>{num(model.cv_r2_selection_outside, 2)}</b>
            <span title="The same folds, but scored on descriptors chosen using
every training row - what this app reported before, and what most published CV
numbers are. Kept so older runs stay comparable; the gap is the cost of the
shortcut.">CV R2 if selection sat outside</span></div>}
        <div className="metric">
          <b>{num(model.test ? (model.test.q2_external ?? model.test.r2) : null, 2)}</b>
          <span title="R2 on the held-out ligands referenced to the TRAINING mean
(external Q2). This is the statistic the verdict uses.">hold-out Q2 (vs training mean)</span></div>
        {/* Both, side by side, because on real data they have differed by 0.63 -
            one saying the model explains 40% of the variance and the other that it
            is worse than predicting the average. Showing one and plotting the other
            is how that went unnoticed. This is also the one comparable with a
            published R2_test, since sklearn's r2_score references the test mean. */}
        <div className="metric">
          <b>{num(model.test ? model.test.r2 : null, 2)}</b>
          <span title="R2 on the held-out ligands referenced to the TEST SET's own
mean - what sklearn's r2_score reports, so this is the number comparable with a
published R2_test. It is usually the harsher of the two.">hold-out R2 (vs test mean)</span></div>
        <div className="metric"><b>{num(model.cv && model.cv.rmse, 1)}</b>
          <span>CV RMSE</span></div>
        <div className="metric">
          <b>{model.y_randomisation ? num(model.y_randomisation.p_value, 3) : "-"}</b>
          <span>p vs chance</span></div>
        <div className="metric"><b>{num(model.samples_per_feature, 1)}</b>
          <span>ligands per descriptor</span></div>
      </div>
      <p className="hint">{v.summary}</p>
      {model.cv_r2_is_optimised &&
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
          <b>The cross-validation folds are not grouped by ligand.</b>
          <div className="fix">This dataset has {res.grouping.n_rows} rows for
            {" "}{res.grouping.n_ligands} ligands, so a fold can hold out one row
            of a ligand while training on another - identical descriptors, so the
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
            R2_test is. A gap this size means the held-out ligands are not
            centred like the training set - usually too few of them, or a split
            that put the extremes on one side. Judge the model on the harsher
            number.</div>
        </div>}

      {open && <>
        <h3>Descriptors used</h3>
        <div>{model.features.map(f =>
          <span className="tag" key={f}>{f.split("::").pop()}</span>)}</div>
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

        <h3>Checks</h3>
        {v.checks.map((c, i) => (
          <div key={i} className={`issue ${c.passed === false ? "warning" : "info"}`}>
            <b>{c.check.replace(/_/g, " ")}: {num(c.value, 3)}{" "}
              {c.passed === false ? `(below the ${c.threshold} threshold)`
                : c.passed === null ? "(not applicable)" : "ok"}</b>
            <div className="fix">{c.explanation}</div>
          </div>
        ))}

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
            <div className="issue info"><b>Nothing to swap.</b>
              <div className="fix">{model.refinement.note}</div></div>}
          {(model.refinement.swaps || []).map((s, i) => <div key={i} className="muted">
            {s.replaced.split("::").pop()} to {s.with.split("::").pop()}{" "}
            ({num(s.cv_r2_before, 3)} to {num(s.cv_r2_after, 3)})</div>)}
        </>}

        {model.cobra && <CobraPanel c={model.cobra} />}

        <h3>Look at it</h3>
        <div className="row">
          <select value={plot} onChange={e => setPlot(e.target.value)}>
            <option value="parity">predicted vs measured</option>
            <option value="residuals">residuals</option>
            <option value="permutation_null">y-randomisation</option>
            <option value="descriptor_correlation">descriptor correlation</option>
            <option value="refinement_trials">descriptor swaps</option>
          </select>
          {plot === "parity" &&
            <Pick on={interactive} onClick={() => setInteractive(!interactive)}
              label="Interactive"
              desc="Hover a point to see which ligand it is, with its structure.
                    Click a legend entry to hide that set." />}
        </div>
        {plot === "parity" && interactive
          ? <BokehBox path={`/api/runs/${runId}/interactive?candidate_id=${model.candidate_id}`}
              caption="Hover for the ligand and its structure; the legend toggles each set." />
          : <PlotBox runId={runId} kind={plot} candidateId={model.candidate_id} />}

        <h3>Keep this model</h3>
        <div className="row">
          <input type="text" placeholder="name it, e.g. ee-NiH2-forward-bic"
            value={name} onChange={e => setName(e.target.value)}
            style={{ minWidth: 280 }} />
          <button className="primary" onClick={save}>Save with full metadata</button>
        </div>
      </>}
    </div>
  );
}

function StepResults({ runId, setError }) {
  const [res, setRes] = useState(null);
  const [saved, setSaved] = useState(null);
  const [wfPlot, setWfPlot] = useState("outcome_distribution");
  const [wfId, setWfId] = useState(null);

  useEffect(() => { setRes(null); api(`/api/runs/${runId}`).then(r => {
    setRes(r); setWfId(r.workflows[0] && r.workflows[0].workflow_id);
  }).catch(e => setError(e.message)); }, [runId]);

  if (!res) return <div className="card"><p className="muted">Loading results...</p></div>;

  return (
    <>
      <div className="card">
        <div className="spread">
          <div>
            <h2>{res.models.length} models kept out of {res.n_candidates} tried</h2>
            <p className="hint">Modelling {res.outcome} for {res.dataset.n_ligands} ligands
              with {res.dataset.n_descriptors} descriptors from{" "}
              {res.spec.feature_sets.join(", ")}. Ranked by cross-validated R2, with any
              model that fails — or was never given — a statistical check pushed down.</p>
            {res.feature_provenance.n_incomplete > 0 &&
              <div className="issue warning">
                <b>{res.feature_provenance.n_incomplete} ligand(s) had missing descriptors</b>
                <div className="fix">{res.feature_provenance.drop_incomplete
                  ? "They were left out of this run entirely."
                  : "They were kept, with their gaps filled by the training-set median."}</div>
              </div>}
            <CrossValidationNote res={res} />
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
          {(wfPlot === "split_composition" || wfPlot === "selection_scores") &&
            <select value={wfId || ""} onChange={e => setWfId(e.target.value)}>
              {res.workflows.map(w => <option key={w.workflow_id} value={w.workflow_id}>
                {w.label}</option>)}
            </select>}
        </div>
        <PlotBox runId={runId} kind={wfPlot}
          workflowId={wfPlot === "split_composition" || wfPlot === "selection_scores"
            ? wfId : null} />
      </div>

      <div className="card">
        <h2>Models</h2>
        {res.models.map(m => <ModelCard key={m.candidate_id} res={res} model={m}
          runId={runId} onSaved={setSaved} setError={setError} />)}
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

/* ------------------------------------------------------------- library --- */
function Library({ setError, openRun }) {
  const [runs, setRuns] = useState([]);
  const [models, setModels] = useState([]);
  const [cacheInfo, setCacheInfo] = useState(null);
  const [pred, setPred] = useState(null);
  const [screened, setScreened] = useState(null);
  const [projecting, setProjecting] = useState(null);
  const [drawn, setDrawn] = useState(false);
  const [busy, setBusy] = useState(false);

  const load = useCallback(() => {
    api("/api/runs").then(setRuns).catch(e => setError(e.message));
    api("/api/models").then(setModels).catch(e => setError(e.message));
    api("/api/cache").then(setCacheInfo).catch(() => {});
  }, []);
  useEffect(() => { load(); }, []);

  const screen = async (folder) => {
    setBusy(true); setPred(null); setProjecting(null); setScreened(folder);
    try { setPred(await post(`/api/models/${folder}/predict`,
      { use_virtual_space: true })); }
    catch (e) { setError(e.message); } finally { setBusy(false); }
  };

  /* The workbook is a file, not JSON, so it cannot go through api(). */
  const download = async (folder) => {
    setBusy(true);
    try {
      const res = await fetch(`/api/models/${folder}/predict-export`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ use_virtual_space: true, with_structures: true }),
      });
      if (!res.ok) {
        const d = await res.json().catch(() => ({}));
        throw new Error(d.error || d.detail || `HTTP ${res.status}`);
      }
      const blob = await res.blob();
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${folder}_predictions.xlsx`;
      document.body.appendChild(a); a.click(); a.remove();
      URL.revokeObjectURL(a.href);
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  };

  return (
    <>
      <div className="card">
        <h2>Past runs</h2>
        {runs.length === 0 && <p className="muted">Nothing yet.</p>}
        {runs.length > 0 && <div className="scroll">
          <table className="grid">
            <thead><tr><th>run</th><th>when</th><th>outcome</th><th>descriptor sets</th>
              <th>status</th><th>best CV R2</th><th>verdict</th><th></th></tr></thead>
            <tbody>{runs.map(r => (
              <tr key={r.run_id}>
                <td>{r.run_id}</td>
                <td>{(r.created_utc || "").replace("T", " ").slice(0, 16)}</td>
                <td>{r.outcome}</td>
                <td>{(r.feature_sets || []).join(", ")}</td>
                <td>{r.status}{r.status === "running" &&
                  ` (${(r.progress && r.progress.percent) || 0}%)`}</td>
                <td>{num(r.best_cv_r2, 3)}</td>
                <td>{r.best_verdict &&
                  <span className={`tag ${r.best_verdict}`}>{r.best_verdict}</span>}</td>
                <td>{r.status === "completed" &&
                  <button className="link" onClick={() => openRun(r.run_id)}>open</button>}</td>
              </tr>))}</tbody>
          </table>
        </div>}
        <div className="row" style={{ marginTop: 10 }}>
          <button className="ghost" onClick={load}>Refresh</button>
        </div>
      </div>

      <div className="card">
        <h2>Saved models</h2>
        {models.length === 0 && <p className="muted">
          Save a model from a run's results to reuse it here.</p>}
        {models.map(m => (
          <div className="model" key={m.folder}>
            <div className="spread">
              <div>
                <b>{m.name}</b> <span className={`tag ${m.verdict || "untested"}`}>
                  {m.verdict || "no verdict recorded"}</span>
                <div className="muted">{m.model_label} - {m.outcome} - {m.n_features}{" "}
                  descriptors - CV R2 {num(m.cv_r2, 2)} - from {m.run_id}</div>
              </div>
              <button className="ghost" disabled={busy} onClick={() => screen(m.folder)}>
                Screen the virtual space</button>
            </div>
          </div>
        ))}
        {pred && <>
          <h3>Predictions</h3>
          <p className="muted">{pred.n_predicted} ligands scored with {pred.model.name}
            {pred.n_skipped_no_descriptors > 0 &&
              `, ${pred.n_skipped_no_descriptors} skipped for missing descriptors`}.
            Ligands this model already has a measurement for are excluded.</p>
          {pred.message && <div className="issue info"><b>{pred.message}</b></div>}
          {pred.database_drift.map((d, i) => (
            <div key={i} className={`issue ${d.provenance_intact ? "info" : "warning"}`}>
              <b>{d.feature_set}: version {d.saved_version} when saved,
                {" "}{d.current_version} now</b>
              <div className="fix">{d.message}</div>
            </div>))}
          <div className="row" style={{ margin: "10px 0" }}>
            <button className="ghost" onClick={() => setDrawn(!drawn)}>
              {drawn ? "Hide the structures" : "Draw the structures"}</button>
            <button className="ghost" disabled={busy}
              onClick={() => download(screened)}>
              Download as Excel, with its provenance</button>
            <button className="ghost"
              onClick={() => setProjecting(projecting ? null : screened)}>
              {projecting ? "Hide the ligand space" : "Project the ligand space in 2D"}
            </button>
          </div>
          <p className="hint">The workbook carries four sheets: the predictions with
            each structure drawn, a <i>how_it_was_made</i> sheet naming the model, the
            split, the descriptor databases and their versions, the fitted equation,
            and the descriptor values themselves. It is meant to still make sense to
            someone reading it a year from now without this app.</p>
          <div className="scroll">
            <table className="grid">
              <thead><tr><th>#</th>{drawn && <th>structure</th>}<th>ligand</th>
                <th>predicted {pred.model.outcome}</th>
                <th>uncertainty</th><th>inside the training range</th>
                <th>already tested</th></tr></thead>
              <tbody>{pred.predictions.slice(0, 100).map((p, i) => (
                <tr key={p.ligand_smiles}>
                  <td>{i + 1}</td>
                  {drawn && <td><Structure smiles={p.ligand_smiles}
                    width={150} height={110} /></td>}
                  <td className="smiles">{p.ligand_smiles}</td>
                  <td>{num(p.prediction, 1)}</td>
                  <td>{p.uncertainty === null ? "-" : num(p.uncertainty, 1)}</td>
                  <td>{p.within_training_range ? "yes"
                    : <span className="tag fail">extrapolating</span>}</td>
                  <td>{p.in_training_set
                    ? <span className="tag">trained on it</span>
                    : p.already_measured
                      ? <span className="tag">held out, measured</span> : "no"}</td>
                </tr>))}</tbody>
            </table>
          </div>
          {pred.predictions.length > 100 &&
            <p className="muted">Showing the first 100 of
              {" "}{pred.predictions.length}. The Excel download has all of them.</p>}
          {projecting && <>
            <h3>The ligand space this model sees</h3>
            <BokehBox path={`/api/models/${projecting}/projection`} body={{}}
              caption="Opaque squares are the ligands you have measured; lighter
                       circles are library ligands you could measure next." />
          </>}
        </>}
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
const STEPS = ["Data", "Descriptors", "Workflows", "Run", "Results", "Library"];

function App() {
  const [step, setStep] = useState(0);
  const [error, setError] = useState(null);
  const [status, setStatus] = useState(null);
  const [session, setSession] = useState(null);
  const [featureSets, setFeatureSets] = useState([]);
  const [drop, setDrop] = useState(true);
  const [catalog, setCatalog] = useState(null);
  const [runId, setRunId] = useState(null);
  const [spec, setSpec] = useState({
    outcome: "ee", splits: [], preprocessing: [], selection: [],
    models: [], cv_folds: null, seed: 0, n_best: 10, n_best_scope: "per_workflow",
    manual_features: [], prefilter: null, refine: true,
    swap_source: "correlated_twins", refine_rounds: 3,
    cobra: true, cobra_cycles: 200, validate: true,
    n_validated: 5, n_permutations: 50, use_cache: true,
    max_descriptors: null,
    leave_group_out: { group_column: "", held_out_value: "" },
    thresholds: { min_cv_r2: 0.4, min_test_r2: 0.3, max_p_value: 0.05,
                  min_samples_per_feature: 5 },
  });

  useEffect(() => {
    api("/api/status").then(setStatus).catch(() => {});
    api("/api/workflows").then(c => {
      setCatalog(c);
      setSpec(s => ({ ...s, ...defaultsFrom(c),
        thresholds: { ...s.thresholds, ...c.default_thresholds } }));
    }).catch(e => setError(e.message));
  }, []);

  useEffect(() => {
    const outs = session && session.clean && session.clean.available_outcomes;
    if (outs && outs.length && !outs.includes(spec.outcome))
      setSpec(s => ({ ...s, outcome: outs[0] }));
  }, [session]);

  const ready = !!(session && session.clean);
  const configured = ready && featureSets.length > 0;
  // Step 4 must not be reachable with an empty plan: the backend would fill in
  // its own defaults and the manifest would record choices nobody made.
  const planned = configured && spec.models.length > 0 &&
    expandWorkflows(spec).length > 0 &&
    ((session.clean.available_outcomes || []).includes(spec.outcome));
  const canGo = [true, ready, configured, configured, !!runId, true];

  return (
    <>
      <header className="top">
        <h1>Ligand correlation workbench</h1>
        <span className="muted">data - descriptors - workflows - models - provenance</span>
        <div className="env">
          {status && <>
            {status.rdkit ? "RDKit ready" : "RDKit missing: structures matched as text"}
            {" - "}{status.n_feature_sets} descriptor sets
            {" - "}{status.cache.entries} cached steps
          </>}
        </div>
      </header>
      <nav className="steps">
        {STEPS.map((s, i) => (
          <button key={s} className={i === step ? "active" : canGo[i] ? "done" : ""}
                  disabled={!canGo[i]} onClick={() => setStep(i)}>
            {i < 5 ? `${i + 1}. ` : ""}{s}
          </button>
        ))}
      </nav>
      <main>
        <Err e={error} onClose={() => setError(null)} />
        {step === 0 && <StepData session={session}
          setSession={s => { setSession(s); if (s && s.clean) setStep(1); }}
          setError={setError} />}
        {step === 1 && <StepFeatures session={session} chosen={featureSets}
          setChosen={setFeatureSets} setError={setError}
          spec={spec} setSpec={setSpec}
          goNext={(d) => { setDrop(d); setStep(2); }} />}
        {step === 2 && <StepWorkflows catalog={catalog} spec={spec} setSpec={setSpec}
          session={session} featureSets={featureSets} drop={drop}
          goNext={() => setStep(3)} />}
        {step === 3 && (planned
          ? <StepRun session={session} spec={spec} featureSets={featureSets}
              drop={drop} setError={setError}
              onFinished={(id) => { setRunId(id); setStep(4); }} />
          : <div className="card">
              <h2>Nothing to run yet</h2>
              <p className="hint">Go back to <b>Workflows</b> and tick at least one
                splitting strategy, one preprocessing recipe, one selection method and
                one model family, with an outcome this table actually contains.</p>
              <button className="primary" onClick={() => setStep(2)}>
                Back to Workflows</button>
            </div>)}
        {step === 4 && runId && <StepResults runId={runId} setError={setError} />}
        {step === 5 && <Library setError={setError}
          openRun={(id) => { setRunId(id); setStep(4); }} />}
      </main>
    </>
  );
}

const root = document.getElementById("root");
root.dataset.started = "1";   // tells index.html the boot watchdog can stand down
ReactDOM.createRoot(root).render(<App />);
