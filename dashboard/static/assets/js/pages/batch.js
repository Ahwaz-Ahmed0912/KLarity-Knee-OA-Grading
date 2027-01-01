K.ready(async () => {
  const { $, $$, api, fmt, esc, icon, KL, klBadge, label, table, toast } = K;
  const page = $("#page");
  page.innerHTML = `
    <div class="page-head"><div><h1>Batch prediction</h1><p>Grade many radiographs in one go. Images are processed one after another on this computer; failed or out-of-scope images are reported, not guessed.</p></div></div>
    <div class="grid g-1-2">
      <div class="stack">
        <div class="card"><div class="card-head"><div><h2>${icon("upload")}Add images</h2><p>Select several files or a whole folder.</p></div></div>
          <div class="dropzone" id="drop">${icon("layers")}<h3>Drop X-rays here</h3><p>PNG / JPG · up to 500 per batch</p></div>
          <div class="row mt12"><button class="btn sm" id="pick-folder">${icon("folder")}Choose a folder</button><button class="btn sm ghost" id="clear">${icon("trash")}Clear queue</button></div>
          <input type="file" id="folder-input" webkitdirectory multiple hidden></div>
        <div class="card"><div class="card-head"><div><h2>${icon("sliders")}Options</h2></div></div>
          <div class="stack"><label class="field">Model<select class="input" id="model-sel"></select></label>
          <label class="row small"><input type="checkbox" id="opt-cam"> Compute Grad-CAM for each image (slower, enables previews)</label>
          <button class="btn primary" id="run" disabled>${icon("play")}Run batch</button>
          <div><div class="row between small"><span id="prog-text" class="dim">Queue empty</span><span id="prog-pct" class="dim"></span></div><div class="progress mt8"><div id="prog" style="width:0%"></div></div></div></div></div>
        <div class="card"><div class="card-head"><div><h2>${icon("activity")}Batch summary</h2></div></div><div id="sum">${K.empty("No results yet", "", "layers")}</div></div>
      </div>
      <div class="stack">
        <div class="card"><div class="card-head"><div><h2>${icon("grid")}Results</h2><p>Click a row to preview. Sort by any column.</p></div>
          <div class="card-tools"><select class="input" id="f-grade"><option value="">All grades</option>${KL.map((k) => `<option value="${k.g}">${k.name}</option>`).join("")}<option value="err">Errors only</option></select>
          <input class="input" id="f-q" placeholder="Filter by file name" style="width:170px"><button class="btn sm" id="csv" disabled>${icon("download")}CSV</button><button class="btn sm" id="json" disabled>${icon("download")}JSON</button></div></div>
          <div id="tbl"></div></div>
        <div class="grid g2"><div class="card"><h3>Grade distribution</h3><div id="ch-grade" class="plot sm"></div></div><div class="card"><h3>Confidence distribution</h3><div id="ch-conf" class="plot sm"></div></div></div>
      </div>
    </div>`;

  let QUEUE = []; // {id, file, name, status, res}
  let running = false;
  try {
    const reg = await api.get("registry");
    $("#model-sel").innerHTML = reg.models.filter((m) => m.bundle || m.deployable).map((m) => `<option value="${m.model}" ${m.active ? "selected" : ""}>${esc(label(m.model))}${m.active ? " (active)" : ""}</option>`).join("");
  } catch (e) { $("#model-sel").innerHTML = `<option>${esc(e.message)}</option>`; }

  const add = (files) => {
    const imgs = files.filter((f) => /\.(png|jpe?g|bmp|tiff?)$/i.test(f.name)).slice(0, 500 - QUEUE.length);
    imgs.forEach((f) => QUEUE.push({ id: QUEUE.length + 1, file: f, name: f.webkitRelativePath || f.name, status: "queued" }));
    if (files.length && !imgs.length) toast("No image files found in that selection.", "err");
    refresh();
  };
  K.dropzone($("#drop"), { multiple: true, onFiles: add });
  $("#pick-folder").addEventListener("click", () => $("#folder-input").click());
  $("#folder-input").addEventListener("change", (e) => { add(Array.from(e.target.files)); e.target.value = ""; });
  $("#clear").addEventListener("click", () => { if (running) return; QUEUE = []; refresh(); });
  ["#f-grade", "#f-q"].forEach((s) => $(s).addEventListener("input", refresh));

  const statusBadge = (s) => ({ queued: '<span class="badge">queued</span>', processing: '<span class="badge cyan"><span class="spinner" style="width:10px;height:10px;border-width:2px"></span> processing</span>', done: '<span class="badge green">done</span>', error: '<span class="badge red">error</span>' }[s]);
  const T = table($("#tbl"), {
    rows: [], maxHeight: 520, sortKey: "id", sortDir: "asc", emptyTitle: "Queue is empty", emptyText: "Add images on the left to start.", emptyIcon: "layers",
    columns: [
      { key: "id", label: "#", num: true },
      { key: "name", label: "File", render: (r) => `<span title="${esc(r.name)}">${esc(r.name.length > 38 ? "…" + r.name.slice(-37) : r.name)}</span>` },
      { key: "status", label: "Status", fmt: (v) => statusBadge(v) },
      { key: "grade", label: "KL grade", sortValue: (r) => (r.res && r.res.ok ? r.res.grade : null), render: (r) => (r.res && r.res.ok ? klBadge(r.res.grade) : r.status === "error" ? `<span class="small" style="color:#FCA5A5" title="${esc(r.err || "")}">${esc((r.err || "").slice(0, 46))}</span>` : "-") },
      { key: "conf", label: "Confidence", num: true, sortValue: (r) => (r.res && r.res.ok ? r.res.confidence : null), render: (r) => (r.res && r.res.ok ? `${fmt.pct(r.res.confidence)}${r.res.confidence < 0.4 ? ' <span class="badge amber">low</span>' : ""}` : "-") },
      { key: "ms", label: "Time", num: true, sortValue: (r) => r.res && r.res.latency_ms, render: (r) => (r.res ? fmt.ms(r.res.latency_ms) : "-") },
    ],
    onRowClick: (r) => preview(r),
  });

  function filtered() {
    const g = $("#f-grade").value, q = $("#f-q").value.toLowerCase();
    return QUEUE.filter((r) => (!q || r.name.toLowerCase().includes(q)) && (g === "" || (g === "err" ? r.status === "error" : r.res && r.res.ok && r.res.grade === +g)));
  }
  function refresh() {
    T.update(filtered());
    const done = QUEUE.filter((r) => r.status === "done" || r.status === "error").length;
    $("#run").disabled = running || !QUEUE.some((r) => r.status === "queued");
    $("#prog").style.width = QUEUE.length ? `${(100 * done) / QUEUE.length}%` : "0%";
    $("#prog-text").textContent = QUEUE.length ? `${done} of ${QUEUE.length} processed${running ? " · running..." : ""}` : "Queue empty";
    $("#prog-pct").textContent = QUEUE.length ? `${Math.round((100 * done) / QUEUE.length)}%` : "";
    const ok = QUEUE.filter((r) => r.res && r.res.ok);
    $("#csv").disabled = $("#json").disabled = !done;
    const grades = KL.map((k) => ok.filter((r) => r.res.grade === k.g).length);
    if (done) {
      const lat = ok.map((r) => r.res.latency_ms);
      $("#sum").innerHTML = `<dl class="kv"><dt>Processed</dt><dd>${done} / ${QUEUE.length}</dd><dt>Successful</dt><dd>${ok.length}</dd><dt>Rejected / failed</dt><dd>${done - ok.length}</dd>
        <dt>Low confidence (&lt;40%)</dt><dd>${ok.filter((r) => r.res.confidence < 0.4).length}</dd><dt>Mean time / image</dt><dd>${fmt.ms(lat.reduce((a, b) => a + b, 0) / Math.max(lat.length, 1))}</dd>
        <dt>Most common grade</dt><dd>${ok.length ? klBadge(grades.indexOf(Math.max(...grades))) : "-"}</dd></dl>`;
      K.plot("#ch-grade", [{ type: "bar", x: KL.map((k) => k.name), y: grades, marker: { color: K.KL_COLORS }, hovertemplate: "%{x}: %{y}<extra></extra>" }], { height: 240, margin: { t: 6, b: 30 }, yaxis: { title: "Images" } });
      K.plot("#ch-conf", [{ type: "histogram", x: ok.map((r) => r.res.confidence), xbins: { start: 0, end: 1, size: 0.05 }, marker: { color: "#8B5CF6" }, hovertemplate: "%{x}: %{y}<extra></extra>" }], { height: 240, margin: { t: 6, b: 34 }, xaxis: { tickformat: ".0%", range: [0, 1], title: "Confidence" }, yaxis: { title: "Images" } });
    }
  }

  $("#run").addEventListener("click", async () => {
    running = true;
    const model = $("#model-sel").value, cam = $("#opt-cam").checked;
    try { if (model !== K.activeModel) await api.post("registry/activate", { model }); } catch (e) { toast(e.message, "err"); running = false; return refresh(); }
    for (const item of QUEUE.filter((r) => r.status === "queued")) {
      item.status = "processing"; refresh();
      try {
        const data = await K.fileToDataURL(item.file);
        const res = await api.post("predict", { image: data, filename: item.name, source: "batch", model, cam });
        item.res = res;
        item.status = res.ok ? "done" : "error";
        if (!res.ok) item.err = (res.problems || []).join("; ");
        if (res.ok && !cam) { delete res.image; }
      } catch (e) { item.status = "error"; item.err = e.message; }
      refresh();
    }
    running = false; refresh();
    toast(`Batch finished: ${QUEUE.filter((r) => r.status === "done").length} graded, ${QUEUE.filter((r) => r.status === "error").length} rejected.`, "ok");
  });

  const rowsOut = () => QUEUE.filter((r) => r.res || r.status === "error").map((r) => ({ index: r.id, file: r.name, status: r.status, grade: r.res && r.res.ok ? `KL${r.res.grade}` : "", confidence: r.res && r.res.ok ? r.res.confidence.toFixed(4) : "",
    ...Object.fromEntries(KL.map((k) => [k.name, r.res && r.res.ok ? r.res.proba[k.g].toFixed(4) : ""])), latency_ms: r.res ? r.res.latency_ms.toFixed(1) : "", model: r.res ? r.res.model : "", error: r.err || "" }));
  $("#csv").addEventListener("click", () => K.download(`klarity_batch_${Date.now()}.csv`, K.toCSV(rowsOut(), ["index", "file", "status", "grade", "confidence", "KL0", "KL1", "KL2", "KL3", "KL4", "latency_ms", "model", "error"].map((k) => ({ key: k }))), "text/csv"));
  $("#json").addEventListener("click", () => K.download(`klarity_batch_${Date.now()}.json`, JSON.stringify(rowsOut(), null, 2), "application/json"));

  async function preview(r) {
    if (!r.res || !r.res.ok) { if (r.err) K.modal({ title: esc(r.name), size: "sm", body: K.callout("err", esc(r.err)) }); return; }
    const m = K.modal({ title: esc(r.name), body: `<div class="grid g2"><div id="pv"></div><div><div class="row">${klBadge(r.res.grade)}<b>${KL[r.res.grade].title}</b><span class="badge">${fmt.pct(r.res.confidence)}</span></div><div class="mt12">${K.probBars(r.res.proba, { highlight: r.res.grade })}</div></div></div>` });
    if (r.res.image) K.camViewer(K.$("#pv", m.el), { image: r.res.image, heat: r.res.heat });
    else K.$("#pv", m.el).innerHTML = `<div class="viewer"><img src="${URL.createObjectURL(r.file)}" alt=""></div><div class="tiny dim mt8">Original upload (Grad-CAM was off for this batch).</div>`;
  }
  refresh();
});
