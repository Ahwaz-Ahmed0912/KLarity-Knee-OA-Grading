K.ready(async () => {
  const { $, $$, api, fmt, esc, icon, plot, KL, KL_COLORS, klBadge, label, table } = K;
  const page = $("#page");
  page.innerHTML = `<div class="page-head"><div><h1>Inference monitoring</h1><p>Every prediction made through KLarity is logged locally (<code>artifacts/dashboard/inference_log.jsonl</code>): requests, failures, latency, grades and confidence.</p></div>
    <div class="row"><div class="seg" id="range"><button data-d="1">24 h</button><button data-d="7" class="on">7 days</button><button data-d="30">30 days</button><button data-d="0">All</button></div>
    <input class="input" type="date" id="from"><input class="input" type="date" id="to"><button class="btn" id="refresh">${icon("refresh")}</button><a class="btn" href="/api/export/inferences.csv">${icon("download")}CSV</a></div></div>
    <div id="body">${K.loading()}</div>`;
  const iso = (d) => d.toISOString().slice(0, 10);
  const setRange = (days) => { $("#to").value = days ? iso(new Date()) : ""; $("#from").value = days ? iso(new Date(Date.now() - (days - 1) * 86400000)) : ""; };
  setRange(7);
  $$("#range button").forEach((b) => b.addEventListener("click", () => { $$("#range button").forEach((x) => x.classList.remove("on")); b.classList.add("on"); setRange(+b.dataset.d); load(); }));
  ["#from", "#to"].forEach((s) => $(s).addEventListener("input", () => { $$("#range button").forEach((x) => x.classList.remove("on")); load(); }));
  $("#refresh").addEventListener("click", load);

  async function load() {
    let d;
    try { d = await api.get(`monitoring?from=${$("#from").value}&to=${$("#to").value}`); } catch (e) { $("#body").innerHTML = K.errorBox(e.message); return; }
    if (!d.all_time_total) {
      $("#body").innerHTML = `<div class="card">${K.empty("No inferences yet", `Make a prediction on the <a href="predict.html">Prediction</a> or <a href="batch.html">Batch</a> page and it will show up here.`, "monitor")}</div>`;
      return;
    }
    const rate = d.total ? d.ok / d.total : null;
    $("#body").innerHTML = `
      <div class="grid g6">
        ${K.kpi({ label: "Requests", value: fmt.int(d.total), sub: `${fmt.int(d.all_time_total)} all-time · ${fmt.int(d.last24h)} in 24 h`, ic: "activity" })}
        ${K.kpi({ label: "Successful", value: fmt.int(d.ok), sub: `success rate <b>${fmt.pct(rate)}</b>`, ic: "check", tone: "green" })}
        ${K.kpi({ label: "Failed / rejected", value: fmt.int(d.failed), sub: "out-of-scope or unreadable images", ic: "alert", tone: d.failed ? "red" : "green" })}
        ${K.kpi({ label: "Avg latency", value: fmt.ms(d.avg_latency_ms), sub: `p95 ${fmt.ms(d.p95_latency_ms)} · CPU, incl. Grad-CAM`, ic: "clock", tone: "purple" })}
        ${K.kpi({ label: "Mean confidence", value: fmt.pct(d.confidences.length ? d.confidences.reduce((a, b) => a + b, 0) / d.confidences.length : null), sub: `${d.confidences.filter((c) => c < 0.4).length} below 40%`, ic: "target", tone: "amber" })}
        ${K.kpi({ label: "Active model", value: esc(label(d.active_model) || "-"), small: true, sub: `${Object.keys(d.by_model).length} model(s) used in range`, ic: "cube" })}
      </div>
      <div class="grid g-2-1"><div class="card"><h3>Requests over time</h3><div id="c-day" class="plot"></div></div><div class="card"><h3>Prediction distribution</h3><div id="c-grade" class="plot"></div></div></div>
      <div class="grid g3"><div class="card"><h3>Confidence distribution</h3><div id="c-conf" class="plot sm"></div></div><div class="card"><h3>Latency distribution</h3><div id="c-lat" class="plot sm"></div></div><div class="card"><h3>By source & model</h3><div id="c-src" class="plot sm"></div></div></div>
      <div class="card"><div class="card-head"><div><h2>${icon("clock")}Recent inference history</h2><p>Newest first (up to 200 in range).</p></div><div class="card-tools"><select class="input" id="h-st"><option value="">All</option><option value="ok">Successful</option><option value="fail">Failed</option></select><input class="input" id="h-q" placeholder="File or model" style="width:160px"></div></div><div id="hist"></div></div>`;
    const days = Object.keys(d.by_day).sort();
    plot("#c-day", [{ type: "bar", name: "successful", x: days, y: days.map((x) => d.by_day[x].ok), marker: { color: "#22C55E" } }, { type: "bar", name: "failed", x: days, y: days.map((x) => d.by_day[x].failed), marker: { color: "#EF4444" } }],
      { barmode: "stack", height: 300, yaxis: { title: "Requests" }, xaxis: { type: "category" }, margin: { t: 6 } });
    plot("#c-grade", [{ type: "pie", labels: KL.map((k) => k.name), values: d.grades, marker: { colors: KL_COLORS, line: { color: "#071426", width: 2 } }, hole: 0.55, textinfo: "label+percent", sort: false }], { height: 300, margin: { t: 6, b: 6, l: 6, r: 6 }, showlegend: false });
    plot("#c-conf", [{ type: "histogram", x: d.confidences, xbins: { start: 0, end: 1, size: 0.05 }, marker: { color: "#8B5CF6" } }], { height: 240, xaxis: { tickformat: ".0%", title: "Confidence", range: [0, 1] }, yaxis: { title: "Count" }, margin: { t: 6 },
      shapes: [{ type: "line", x0: 0.4, x1: 0.4, y0: 0, y1: 1, yref: "paper", line: { color: "#F59E0B", dash: "dot" } }] });
    plot("#c-lat", [{ type: "histogram", x: d.latencies, marker: { color: "#13D5E8" }, nbinsx: 30 }], { height: 240, xaxis: { title: "Latency (ms)" }, yaxis: { title: "Count" }, margin: { t: 6 } });
    const src = Object.entries(d.by_source), mdl = Object.entries(d.by_model);
    plot("#c-src", [{ type: "bar", name: "source", y: src.map((x) => x[0]), x: src.map((x) => x[1]), orientation: "h", marker: { color: "#13D5E8" } }, { type: "bar", name: "model", y: mdl.map((x) => label(x[0])), x: mdl.map((x) => x[1]), orientation: "h", marker: { color: "#8B5CF6" } }],
      { height: 240, margin: { l: 10, t: 6 }, legend: { y: -0.3 } });
    const T = table($("#hist"), { rows: d.recent, sortKey: "ts", maxHeight: 460,
      columns: [{ key: "ts", label: "Time", fmt: (v) => `<span class="nowrap">${fmt.date(v)}</span>` }, { key: "source", label: "Source", fmt: (v) => `<span class="badge">${esc(v)}</span>` },
        { key: "filename", label: "File", fmt: (v) => esc(v) }, { key: "model", label: "Model", fmt: (v) => `<span class="small">${esc(label(v))}</span>` },
        { key: "ok", label: "Status", fmt: (v, r) => (v ? '<span class="badge green">ok</span>' : `<span class="badge red" title="${esc(r.error || "")}">failed</span>`) },
        { key: "grade", label: "Grade", render: (r) => (r.ok ? klBadge(r.grade) : `<span class="small" style="color:#FCA5A5">${esc((r.error || "").slice(0, 50))}</span>`) },
        { key: "confidence", label: "Confidence", num: true, fmt: (v) => fmt.pct(v) }, { key: "latency_ms", label: "Latency", num: true, fmt: (v) => fmt.ms(v) }] });
    const filt = () => { const s = $("#h-st").value, q = $("#h-q").value.toLowerCase(); T.update(d.recent.filter((r) => (!s || (s === "ok" ? r.ok : !r.ok)) && (!q || ((r.filename || "") + (r.model || "")).toLowerCase().includes(q)))); };
    $("#h-st").addEventListener("input", filt); $("#h-q").addEventListener("input", filt);
  }
  load();
});
