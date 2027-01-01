K.ready(async () => {
  const { $, api, fmt, esc, icon, kpi, label, plot, table, KL, KL_COLORS } = K;
  const page = $("#page");
  page.innerHTML = `
    <div class="page-head"><div><h1>Knee osteoarthritis severity grading</h1>
      <p>Research dashboard for the CS446 Machine Learning CCP — problem <b>P2: label-efficient Kellgren–Lawrence (KL) grading from knee radiographs</b>. Everything below is read from the project's saved results.</p></div>
      <div class="row"><a class="btn" href="reports.html">${icon("file")}Reports</a><a class="btn primary" href="predict.html">${icon("scan")}Grade an X-ray</a></div></div>
    <div class="grid g6" id="kpis">${'<div class="card skeleton" style="height:124px"></div>'.repeat(6)}</div>
    <div class="grid g-2-1">
      <div class="card"><div class="card-head"><div><h2>${icon("trophy")}Model performance</h2><p>Top 12 models ranked by cross-validated macro-F1 (the selection rule), with locked-test scores beside them.</p></div>
        <div class="card-tools"><div class="seg" id="perf-metric"><button data-m="f1" class="on">Macro-F1</button><button data-m="acc">Accuracy</button><button data-m="qwk">QWK</button></div></div></div>
        <div id="perf" class="plot lg"></div></div>
      <div class="card"><div class="card-head"><div><h2>${icon("activity")}Recent activity</h2><p>Training runs, predictions and dataset changes.</p></div></div><div id="activity" class="list" style="max-height:440px;overflow:auto"></div></div>
    </div>
    <div class="grid g-2-1">
      <div class="card"><div class="card-head"><div><h2>${icon("database")}Dataset distribution</h2><p>Images per KL grade in each split. Train/val/test come from K3; external is K4 (never trained on).</p></div></div><div id="dist" class="plot"></div></div>
      <div class="card"><div class="card-head"><div><h2>${icon("shield")}Data quality</h2><p>Checks recorded in the manifests.</p></div></div><div id="quality"></div></div>
    </div>
    <div class="card"><div class="card-head"><div><h2>${icon("flask")}Recent experiments</h2><p>Latest rows of <code>artifacts/runs.csv</code>.</p></div><a class="btn sm" href="training.html">All experiments</a></div><div id="recent"></div></div>
    <div class="card"><div class="card-head"><div><h2>${icon("grid")}Quick navigation</h2><p>Every module of KLarity.</p></div></div><div class="tiles" id="tiles"></div></div>`;

  $("#tiles").innerHTML = K.PAGES.filter((p) => p.id !== "overview").map((p) => `<a class="tile" href="${p.href}">${icon(p.icon)}<div><b>${esc(p.title)}</b><span>${esc(p.sub)}</span></div></a>`).join("");

  let d;
  try { d = await api.get("overview"); } catch (e) { $("#kpis").innerHTML = `<div class="span-all">${K.errorBox(e.message)}</div>`; return; }
  const k = d.kpis;
  $("#kpis").innerHTML = [
    kpi({ label: "Datasets", value: k.datasets, sub: `K3 + K4${k.user_collection ? ` · <b>${k.user_collection}</b> in user collection` : ""}`, ic: "database" }),
    kpi({ label: "Images", value: fmt.int(k.images_total), sub: `<b>${fmt.int(k.images_used)}</b> used in train/val/test/external`, ic: "images", tone: "purple" }),
    kpi({ label: "Trained models", value: k.models, sub: "classical, neural, CNN and hybrid", ic: "cube", tone: "green" }),
    kpi({ label: "Best model accuracy", value: fmt.pct(k.best_test_accuracy), sub: `<b>${esc(label(k.best_model))}</b> · test F1 ${fmt.n(k.best_test_f1)} · QWK ${fmt.n(k.best_test_qwk)}`, ic: "trophy", tone: "amber" }),
    kpi({ label: "Experiments", value: fmt.int(k.experiments), sub: "logged training / evaluation runs", ic: "flask", tone: "purple" }),
    kpi({ label: "Inferences (24 h)", value: fmt.int(k.inferences_24h), sub: `<b>${fmt.int(k.inferences_total)}</b> all-time · model ${esc(label(k.active_model) || "-")}`, ic: "zap" }),
  ].join("");

  const drawPerf = (m) => {
    const rows = d.top_models.slice().reverse();
    const key = { f1: ["cv_f1", "test_f1", "Macro-F1"], acc: [null, "test_accuracy", "Accuracy"], qwk: [null, "test_qwk", "QWK"] }[m];
    const traces = [];
    if (key[0]) traces.push({ type: "bar", orientation: "h", name: "Cross-validation", y: rows.map((r) => label(r.model)), x: rows.map((r) => r[key[0]]), marker: { color: "#8B5CF6" }, hovertemplate: "%{y}<br>CV: %{x:.3f}<extra></extra>" });
    traces.push({ type: "bar", orientation: "h", name: "Locked test", y: rows.map((r) => label(r.model)), x: rows.map((r) => r[key[1]]), marker: { color: "#13D5E8" }, hovertemplate: "%{y}<br>Test: %{x:.3f}<extra></extra>" });
    plot("#perf", traces, { barmode: "group", xaxis: { title: key[2], range: [0, 1] }, margin: { l: 10, r: 10, t: 6, b: 40 }, height: 430, legend: { y: -0.12 } });
  };
  drawPerf("f1");
  K.$$("#perf-metric button").forEach((b) => b.addEventListener("click", () => { K.$$("#perf-metric button").forEach((x) => x.classList.remove("on")); b.classList.add("on"); drawPerf(b.dataset.m); }));

  // dataset distribution
  const splitsOrder = [["K3", "train", "Train"], ["K3", "val", "Validation"], ["K3", "test", "Test (locked)"], ["K4", "external", "External (K4)"]];
  const dsById = Object.fromEntries(d.datasets.datasets.map((x) => [x.id, x]));
  const xs = splitsOrder.filter(([ds, s]) => dsById[ds] && dsById[ds].by_split[s]).map((x) => x[2]);
  plot("#dist", KL.map((kk, g) => ({ type: "bar", name: kk.name, x: xs, marker: { color: KL_COLORS[g] },
    y: splitsOrder.filter(([ds, s]) => dsById[ds] && dsById[ds].by_split[s]).map(([ds, s]) => dsById[ds].by_split[s][g]), hovertemplate: `%{x}<br>${kk.name}: %{y}<extra></extra>` })),
    { barmode: "stack", yaxis: { title: "Images" }, height: 330, margin: { t: 6 } });

  const q = d.datasets;
  const qRow = (title, val, tone, note) => `<div class="list-item"><div class="list-ico ${tone}">${icon(tone === "green" ? "check" : tone === "amber" ? "alert" : "info")}</div><div class="list-main"><b>${title}</b><span>${note}</span></div><div class="list-time"><b style="color:var(--text)">${val}</b></div></div>`;
  const readable = q.datasets.reduce((a, x) => a + x.readable, 0), files = q.datasets.reduce((a, x) => a + x.n_files, 0);
  const excluded = q.datasets.reduce((a, x) => a + x.excluded, 0), problems = q.datasets.reduce((a, x) => a + x.parse_problems, 0);
  $("#quality").innerHTML = `<div class="list">
    ${qRow("Readable images", fmt.pct(readable / files), readable === files ? "green" : "amber", `${fmt.int(readable)} of ${fmt.int(files)} files opened without errors`)}
    ${qRow("Missing / unparsed labels", fmt.int(problems), problems ? "amber" : "green", "labels are never guessed by the pipeline")}
    ${qRow("Excluded from K4", fmt.int(excluded), "amber", "bilateral images (two knees, one grade) and exact duplicates")}
    ${Object.entries(q.near_duplicates).map(([k2, v]) => qRow("Near-duplicates flagged", fmt.int(v), v ? "amber" : "green", k2 + " (perceptual hash)")).join("")}
    ${qRow("Subject-grouped split", q.grouped_by_subject ? "Yes" : "No", q.grouped_by_subject ? "green" : "amber", "a subject's knees never appear in two splits")}
  </div>`;

  table($("#recent"), {
    rows: d.recent_runs, maxHeight: 360,
    columns: [
      { key: "timestamp", label: "When", fmt: (v) => `<span class="nowrap">${fmt.date(v)}</span>` },
      { key: "stage", label: "Stage", fmt: (v) => `<span class="badge ${v === "cnn" ? "purple" : v === "semi" ? "amber" : "cyan"}">${esc(v)}</span>` },
      { key: "fold", label: "Scope", fmt: (v) => `<span class="dim">${esc(v || "-")}</span>` },
      { key: "model", label: "Model", render: (r) => `<b>${esc(label(r.model))}</b><div class="tiny dim">${esc(r.variant)}</div>` },
      { key: "f1", label: "Macro-F1", num: true, sortValue: (r) => r.metrics.f1_macro, render: (r) => fmt.n(r.metrics.f1_macro) },
      { key: "qwk", label: "QWK", num: true, sortValue: (r) => r.metrics.qwk, render: (r) => fmt.n(r.metrics.qwk) },
    ],
  });

  const iconFor = { experiment: ["flask", "purple"], inference: ["zap", ""], error: ["alert", "red"], dataset: ["database", "green"] };
  $("#activity").innerHTML = d.activity.length ? d.activity.map((a) => {
    const [ic, tone] = iconFor[a.type] || ["info", ""];
    return `<a class="list-item" href="${a.link}" style="text-decoration:none;color:inherit"><div class="list-ico ${tone}">${icon(ic)}</div><div class="list-main"><b>${esc(a.title)}</b><span>${esc(a.detail || "")}</span></div><div class="list-time">${fmt.ago(a.ts)}</div></a>`;
  }).join("") : K.empty("No activity yet");
});
