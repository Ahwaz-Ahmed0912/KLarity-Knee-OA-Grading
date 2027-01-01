K.ready(async () => {
  const { $, $$, api, fmt, esc, icon, plot, KL, KL_COLORS, klBadge, callout, toast } = K;
  const page = $("#page");
  page.innerHTML = `<div class="page-head"><div><h1>Dataset management</h1><p>The two open datasets behind the project, how they were split, their KL-grade distribution and quality checks — plus a browser for the preprocessed images and your own image collection.</p></div></div><div id="body">${K.loading()}</div>`;
  let d;
  try { d = await api.get("datasets"); } catch (e) { $("#body").innerHTML = K.errorBox(e.message); return; }
  const S = d.splits;
  $("#body").innerHTML = `
    <div class="grid g3" id="ds-cards"></div>
    <div class="grid g-2-1">
      <div class="card"><div class="card-head"><div><h2>${icon("split")}Splits</h2><p>Frozen split file <code>splits/P2.json</code> · checksum <span class="mono">${esc((d.split_checksum || "").slice(0, 12))}</span></p></div></div>
        <div class="grid g4" id="split-kpis"></div><div id="split-plot" class="plot mt12"></div></div>
      <div class="card"><div class="card-head"><div><h2>${icon("shield")}Quality & missing data</h2></div></div><div id="quality"></div></div>
    </div>
    <div class="card"><div class="card-head"><div><h2>${icon("images")}Image browser</h2><p>Preprocessed 224 × 224 images exactly as the models see them.</p></div>
      <div class="card-tools"><select class="input" id="b-part">${d.cache_parts.map((p) => `<option value="${p}" ${p === "test" ? "selected" : ""}>${{ train: "Train (K3)", val: "Validation (K3)", test: "Test (K3, locked)", external: "External (K4)" }[p]}</option>`).join("")}</select>
      <select class="input" id="b-grade"><option value="all">All grades</option>${KL.map((k) => `<option value="${k.g}">${k.name}</option>`).join("")}</select>
      <input class="input" id="b-q" placeholder="Search file name" style="width:170px"></div></div>
      <div class="thumbs" id="b-grid"></div><div class="row between mt12"><span class="small dim" id="b-info"></span><div class="row"><button class="btn sm" id="b-prev">Previous</button><button class="btn sm" id="b-next">Next</button></div></div></div>
    <div class="card"><div class="card-head"><div><h2>${icon("folder")}User collection</h2><p>Your own images, stored in <code>artifacts/dashboard/uploads</code>. They are <b>not</b> used for training and never change the benchmark.</p></div>
      <div class="card-tools"><input class="input" id="u-q" placeholder="Search" style="width:150px"><select class="input" id="u-label"><option value="">No label</option>${KL.map((k) => `<option value="${k.g}">label ${k.name}</option>`).join("")}</select></div></div>
      <div class="dropzone" id="u-drop" style="padding:18px">${icon("upload")}<h3>Add images to the collection</h3><p>Optional: choose a known KL label first</p></div><div id="u-list" class="mt12"></div></div>`;

  const card = (ds, tone) => `<div class="card"><div class="card-head"><div><h2>${icon("database")}${esc(ds.id)}</h2><p>${esc(ds.title)}</p></div><span class="badge ${tone}">${ds.id === "K4" ? "external test only" : "train / val / test"}</span></div>
    <p class="small muted">${esc(ds.description)}</p>
    <dl class="kv mt12"><dt>Files</dt><dd>${fmt.int(ds.n_files)}</dd><dt>Readable</dt><dd>${fmt.int(ds.readable)} (${fmt.pct(ds.readable / ds.n_files)})</dd>
    <dt>Image size (median)</dt><dd>${ds.size_median ? `${ds.size_median[0]} × ${ds.size_median[1]} px` : "-"}</dd><dt>Licence</dt><dd>CC BY 4.0 · <a href="${ds.url}" target="_blank" rel="noopener">source ${icon("external")}</a></dd></dl>
    <div id="dist-${ds.id}" class="plot sm"></div></div>`;
  const nUp = (await api.get("uploads").catch(() => ({ items: [] }))).items.length;
  $("#ds-cards").innerHTML = d.datasets.map((ds, i) => card(ds, i ? "amber" : "cyan")).join("") +
    `<div class="card"><div class="card-head"><div><h2>${icon("folder")}User collection</h2><p>Images you added in KLarity</p></div><span class="badge purple">not for training</span></div>
     <div class="kpi-value" id="u-count">${nUp}</div><div class="muted small">images stored locally</div><div class="mt12">${callout("info", "Use it to keep images you want to re-check, compare or batch-grade later. Manage it at the bottom of this page.")}</div></div>`;
  d.datasets.forEach((ds) => plot(`#dist-${ds.id}`, [{ type: "bar", x: KL.map((k) => k.name), y: ds.by_grade, marker: { color: KL_COLORS }, text: ds.by_grade.map(fmt.int), textposition: "outside", cliponaxis: false, hovertemplate: "%{x}: %{y}<extra></extra>" }], { height: 220, margin: { t: 18, b: 28 }, yaxis: { title: "Images" } }));

  const names = { train: "Train", val: "Validation", test: "Test (locked)", external: "External (K4)" };
  $("#split-kpis").innerHTML = Object.entries(S).map(([k, v]) => `<div class="card flat" style="padding:12px"><div class="small dim">${names[k]}</div><div class="kpi-value" style="font-size:22px">${fmt.int(v)}</div></div>`).join("");
  const rows = [["K3", "train"], ["K3", "val"], ["K3", "test"], ["K4", "external"]].map(([ds, s]) => [names[s], (d.datasets.find((x) => x.id === ds) || { by_split: {} }).by_split[s] || [0, 0, 0, 0, 0]]);
  plot("#split-plot", KL.map((k, g) => ({ type: "bar", orientation: "h", name: k.name, y: rows.map((r) => r[0]), x: rows.map((r) => r[1][g] / Math.max(1, r[1].reduce((a, b) => a + b, 0))), marker: { color: KL_COLORS[g] }, customdata: rows.map((r) => r[1][g]), hovertemplate: `%{y}<br>${k.name}: %{x:.1%} (%{customdata})<extra></extra>` })),
    { barmode: "stack", xaxis: { tickformat: ".0%", title: "Share of images per grade" }, height: 250, margin: { t: 6 } });

  const total = d.datasets.reduce((a, x) => a + x.n_files, 0);
  const q = (title, val, ok, note) => `<div class="list-item"><div class="list-ico ${ok ? "green" : "amber"}">${icon(ok ? "check" : "alert")}</div><div class="list-main"><b>${title}</b><span style="white-space:normal">${note}</span></div><div class="list-time"><b style="color:var(--text)">${val}</b></div></div>`;
  $("#quality").innerHTML = `<div class="list">
    ${q("Unreadable files", fmt.int(total - d.datasets.reduce((a, x) => a + x.readable, 0)), true, "every image opened without errors")}
    ${q("Missing labels", fmt.int(d.datasets.reduce((a, x) => a + x.parse_problems, 0)), true, "a label the parser cannot read is listed, never guessed")}
    ${q("K4 images excluded", fmt.int(d.datasets.reduce((a, x) => a + x.excluded, 0)), false, "bilateral images (one grade for two knees) and exact duplicates")}
    ${Object.entries(d.near_duplicates).map(([k, v]) => q("Near-duplicates flagged", fmt.int(v), !v, `${k} — checked with perceptual hashing to avoid test leakage`)).join("")}
    ${q("Subject-level split", d.grouped_by_subject ? "yes" : "no", !!d.grouped_by_subject, "both knees of a subject stay in the same split")}
    ${q("Class imbalance", `KL4 ${fmt.pct((d.datasets[0] || {}).by_grade ? d.datasets[0].by_grade[4] / d.datasets[0].n_files : null)}`, false, "KL4 is rare; macro-F1 and class weights are used so it still counts")}</div>`;

  // browser
  let page_ = 0;
  const SIZE = 36;
  async function browse() {
    const part = $("#b-part").value, g = $("#b-grade").value, qq = $("#b-q").value.trim();
    $("#b-grid").innerHTML = K.loading();
    try {
      const r = await api.get(`samples?part=${part}&grade=${g}&q=${encodeURIComponent(qq)}&page=${page_}&size=${SIZE}`);
      $("#b-grid").innerHTML = r.items.length ? r.items.map((it) => `<div class="thumb" data-part="${it.part}" data-idx="${it.idx}" data-key="${esc(it.key)}" data-g="${it.grade}"><img loading="lazy" src="${it.thumb}" alt="">${klBadge(it.grade)}<div class="cap">${esc(it.key)}</div></div>`).join("") : K.empty("No images match", "", "filter");
      $("#b-info").textContent = r.total ? `${fmt.int(page_ * SIZE + 1)}–${fmt.int(Math.min(r.total, (page_ + 1) * SIZE))} of ${fmt.int(r.total)} images` : "";
      $("#b-prev").disabled = page_ === 0;
      $("#b-next").disabled = (page_ + 1) * SIZE >= r.total;
      $$("#b-grid .thumb").forEach((t) => t.addEventListener("click", () => openImg(t.dataset)));
    } catch (e) { $("#b-grid").innerHTML = K.errorBox(e.message); }
  }
  ["#b-part", "#b-grade"].forEach((s) => $(s).addEventListener("input", () => { page_ = 0; browse(); }));
  let tmo; $("#b-q").addEventListener("input", () => { clearTimeout(tmo); tmo = setTimeout(() => { page_ = 0; browse(); }, 300); });
  $("#b-prev").addEventListener("click", () => { page_ = Math.max(0, page_ - 1); browse(); });
  $("#b-next").addEventListener("click", () => { page_++; browse(); });
  browse();

  async function openImg(ds) {
    const m = K.modal({ title: `${esc(ds.key)} <span class="dim small">· ${ds.part}</span>`, body: `<div class="grid g2"><div class="viewer"><img src="/api/img/${ds.part}/${ds.idx}.png" alt=""></div><div id="pi" class="stack">
      <dl class="kv"><dt>Expert grade</dt><dd>${klBadge(+ds.g)} ${KL[+ds.g].title}</dd><dt>Split</dt><dd>${ds.part}</dd><dt>File</dt><dd>${esc(ds.key)}</dd></dl>
      <p class="small muted">${KL[+ds.g].desc}</p><button class="btn primary" id="pi-run">${icon("scan")}Predict with active model</button><div id="pi-out"></div></div></div>` });
    K.$("#pi-run", m.el).addEventListener("click", async () => {
      K.$("#pi-out", m.el).innerHTML = K.loading();
      try {
        const r = await api.post("predict/ref", { part: ds.part, idx: +ds.idx, source: "dataset-browser", cam: true });
        K.$("#pi-out", m.el).innerHTML = r.ok ? `<div class="row">${klBadge(r.grade)} <b>${fmt.pct(r.confidence)}</b> ${r.grade === r.true_grade ? '<span class="badge green">correct</span>' : '<span class="badge amber">differs from expert</span>'}</div><div class="mt8">${K.probBars(r.proba, { highlight: r.grade })}</div>${r.heat ? '<div id="pi-cam" class="mt12"></div>' : ""}` : K.callout("err", esc((r.problems || []).join("; ")));
        if (r.heat) K.camViewer(K.$("#pi-cam", m.el), { image: r.image, heat: r.heat });
      } catch (e) { K.$("#pi-out", m.el).innerHTML = K.errorBox(e.message); }
    });
  }

  // user collection
  async function loadUploads() {
    let items = [];
    try { items = (await api.get("uploads")).items; } catch (e) { $("#u-list").innerHTML = K.errorBox(e.message); return; }
    $("#u-count").textContent = items.length;
    const qq = $("#u-q").value.toLowerCase();
    items = items.filter((i) => !qq || i.name.toLowerCase().includes(qq)).reverse();
    if (!items.length) { $("#u-list").innerHTML = K.empty("Collection is empty", "Drop images above to add them.", "folder"); return; }
    $("#u-list").innerHTML = `<div class="table-wrap"><table class="tbl"><thead><tr><th></th><th>Name</th><th>Size</th><th>Label</th><th>Quality</th><th>Added</th><th></th></tr></thead><tbody>${items.map((i) => `<tr>
      <td><img src="/api/uploads/${i.id}/image" alt="" style="width:44px;height:44px;object-fit:cover;border-radius:7px"></td><td>${esc(i.name)}</td><td class="nowrap">${i.width} × ${i.height}</td>
      <td>${i.label !== null && i.label !== undefined && i.label !== "" ? klBadge(+i.label) : '<span class="dim">-</span>'}</td>
      <td>${i.quality === "ok" ? '<span class="badge green">ok</span>' : `<span class="badge amber" title="${esc((i.problems || []).join("; "))}">check</span>`}</td><td class="nowrap">${fmt.ago(i.added)}</td>
      <td class="nowrap"><button class="btn sm" data-a="${i.id}">${icon("scan")}Analyse</button> <button class="btn sm danger" data-d="${i.id}" title="Delete">${icon("trash")}</button></td></tr>`).join("")}</tbody></table></div>`;
    $$("#u-list [data-d]").forEach((b) => b.addEventListener("click", async () => {
      if (!confirm("Delete this image from the collection? This cannot be undone.")) return;
      try { await api.del("uploads/" + b.dataset.d); toast("Image deleted.", "ok"); loadUploads(); } catch (e) { toast(e.message, "err"); }
    }));
    $$("#u-list [data-a]").forEach((b) => b.addEventListener("click", async () => {
      const m = K.modal({ title: "Analysis", body: K.loading() });
      try {
        const r = await api.post("predict/upload", { id: b.dataset.a });
        if (!r.ok) { m.body.innerHTML = K.callout("err", esc((r.problems || []).join("; "))); return; }
        m.body.innerHTML = `<div class="grid g2"><div id="ua"></div><div><div class="row">${klBadge(r.grade)}<b>${KL[r.grade].title}</b><span class="badge">${fmt.pct(r.confidence)}</span></div><div class="mt12">${K.probBars(r.proba, { highlight: r.grade })}</div></div></div>`;
        K.camViewer(K.$("#ua", m.el), { image: r.image, heat: r.heat });
      } catch (e) { m.body.innerHTML = K.errorBox(e.message); }
    }));
  }
  $("#u-q").addEventListener("input", loadUploads);
  K.dropzone($("#u-drop"), { multiple: true, onFiles: async (files) => {
    try {
      const lab = $("#u-label").value;
      const payload = await Promise.all(files.slice(0, 100).map(async (f) => ({ name: f.name, data: await K.fileToDataURL(f), label: lab === "" ? null : +lab })));
      const r = await api.post("uploads", { files: payload });
      toast(`Added ${r.added.length} image(s)${r.rejected.length ? `, ${r.rejected.length} rejected` : ""}.`, r.rejected.length ? "err" : "ok");
      loadUploads();
    } catch (e) { toast(e.message, "err"); }
  } });
  loadUploads();
});
