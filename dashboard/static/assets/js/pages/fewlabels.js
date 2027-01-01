K.ready(async () => {
  const { $, $$, api, fmt, esc, icon, plot, table, callout } = K;
  const page = $("#page");
  page.innerHTML = `<div class="page-head"><div><h1>Few-labels study <span class="badge purple" style="vertical-align:middle">P2 research question</span></h1>
    <p>How well can KL grades be learned when only 5%, 10% or 25% of the training images are labelled? Each method sees a stratified labelled subset (3 repeats per fraction) plus, for semi-supervised methods, the unlabelled rest. All scores are on the locked test set.</p></div>
    <div class="row"><a class="btn" href="/api/export/fewlabels.csv">${icon("download")}CSV</a><a class="btn" href="reports.html?type=fewlabels">${icon("printer")}PDF report</a></div></div>
    <div id="body">${K.loading()}</div>`;
  let d;
  try { d = await api.get("fewlabels"); } catch (e) { $("#body").innerHTML = K.errorBox(e.message); return; }
  if (!d.rows.length) { $("#body").innerHTML = K.empty("No few-labels results yet", "Run: knee-ccp --stage semi --with-cnn --arch resnet18", "tags"); return; }

  const NAMES = { supervised_softmax: "Softmax (labelled only)", supervised_svm: "SVM (labelled only)", supervised_knn: "KNN (labelled only)", self_training_softmax: "Self-training softmax",
    self_training_svm: "Self-training SVM", label_spreading_knn_graph: "Label spreading (kNN graph)", cluster_then_label_kmeans: "Cluster-then-label (k-means)",
    cnn_supervised_resnet18: "ResNet18 (labelled only)", cnn_pseudo_label_resnet18: "ResNet18 + pseudo-labels" };
  const KIND = (m) => (m.startsWith("cnn") ? "CNN" : m.startsWith("supervised") ? "Supervised baseline" : "Semi-supervised");
  const COL = { cnn_supervised_resnet18: "#13D5E8", cnn_pseudo_label_resnet18: "#22C55E", supervised_softmax: "#8B5CF6", self_training_softmax: "#C4B5FD", supervised_svm: "#F59E0B",
    self_training_svm: "#FCD34D", supervised_knn: "#F472B6", label_spreading_knn_graph: "#FB7185", cluster_then_label_kmeans: "#60A5FA" };
  const name = (m) => NAMES[m] || m;
  const methods = [...new Set(d.rows.map((r) => r.method))];
  const fracs = [...new Set(d.rows.map((r) => r.fraction))].sort((a, b) => a - b);
  const agg = (metric) => {
    const out = {};
    methods.forEach((m) => {
      out[m] = fracs.map((f) => {
        const v = d.rows.filter((r) => r.method === m && r.fraction === f).map((r) => r[metric]).filter((x) => typeof x === "number");
        if (!v.length) return null;
        const mean = v.reduce((a, b) => a + b, 0) / v.length;
        const sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / v.length);
        const n = d.rows.find((r) => r.method === m && r.fraction === f).n_labelled;
        return { mean, sd, n, k: v.length };
      });
    });
    return out;
  };

  $("#body").innerHTML = `
    <div class="grid g4" id="best-cards"></div>
    <div class="card"><div class="card-head"><div><h2>${icon("activity")}Score vs. percentage of labels</h2><p>Mean ± standard deviation over 3 stratified repeats (100% has a single run). Log-scaled x-axis.</p></div>
      <div class="card-tools"><select class="input" id="metric"><option value="qwk">Quadratic weighted kappa</option><option value="f1_macro">Macro-F1</option><option value="mcc">MCC</option></select>
      <div class="seg" id="kind"><button data-k="all" class="on">All</button><button data-k="CNN">CNN</button><button data-k="Semi-supervised">Semi-supervised</button><button data-k="Supervised baseline">Baselines</button></div></div></div>
      <div id="curves" class="plot lg"></div><div class="chips mt8" id="meths"></div></div>
    <div class="grid g2">
      <div class="card"><div class="card-head"><div><h2>${icon("trophy")}Degradation from full labels</h2><p>How much of the 100%-label score each method keeps (methods that have a 100% run).</p></div></div><div id="keep" class="plot"></div></div>
      <div class="card"><div class="card-head"><div><h2>${icon("tags")}Labelled images per fraction</h2></div></div><div id="nlab" class="plot"></div>
        ${callout("info", "Semi-supervised methods also see the remaining images <b>without</b> their labels. True labels of unlabelled images are never used.")}</div></div>
    <div class="card"><div class="card-head"><div><h2>${icon("grid")}Results table</h2><p>Mean over repeats. ★ marks the best method at each label fraction; the last column shows how much of its 100%-label score a method keeps with 5% of labels.</p></div></div><div id="tbl"></div></div>`;

  const sel = new Set(methods);
  $("#meths").innerHTML = methods.map((m) => `<button class="chip on" data-m="${m}" style="border-color:${COL[m] || "#6F86A6"}55"><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${COL[m]};margin-right:6px"></span>${esc(name(m))}</button>`).join("");
  $$("#meths .chip").forEach((c) => c.addEventListener("click", () => { c.classList.toggle("on"); c.classList.contains("on") ? sel.add(c.dataset.m) : sel.delete(c.dataset.m); draw(); }));
  $$("#kind button").forEach((b) => b.addEventListener("click", () => {
    $$("#kind button").forEach((x) => x.classList.remove("on")); b.classList.add("on");
    $$("#meths .chip").forEach((c) => { const on = b.dataset.k === "all" || KIND(c.dataset.m) === b.dataset.k; c.classList.toggle("on", on); on ? sel.add(c.dataset.m) : sel.delete(c.dataset.m); });
    draw();
  }));
  $("#metric").addEventListener("input", draw);

  function draw() {
    const metric = $("#metric").value, A = agg(metric), mlabel = $("#metric").selectedOptions[0].text;
    const traces = methods.filter((m) => sel.has(m)).map((m) => {
      const pts = A[m].map((v, i) => (v ? { x: fracs[i] * 100, ...v } : null)).filter(Boolean);
      return { type: "scatter", mode: "lines+markers", name: name(m), x: pts.map((p) => p.x), y: pts.map((p) => p.mean), error_y: { type: "data", array: pts.map((p) => p.sd), thickness: 1.2, width: 4, color: COL[m] },
        line: { color: COL[m], width: m.startsWith("cnn") ? 3 : 2, dash: m.startsWith("supervised") || m === "cnn_supervised_resnet18" ? "dot" : "solid" }, marker: { size: 8, color: COL[m] },
        customdata: pts.map((p) => [p.n, p.sd]), hovertemplate: `${esc(name(m))}<br>%{x}% labels (%{customdata[0]} images)<br>${mlabel}: %{y:.3f} ± %{customdata[1]:.3f}<extra></extra>` };
    });
    plot("#curves", traces, { xaxis: { type: "log", title: "% of training labels used", tickvals: fracs.map((f) => f * 100), ticktext: fracs.map((f) => `${f * 100}%`) }, yaxis: { title: mlabel }, height: 460, legend: { y: -0.22 }, margin: { t: 10 } });

    // best per fraction
    $("#best-cards").innerHTML = fracs.map((f, i) => {
      const cand = methods.map((m) => [m, A[m][i]]).filter(([, v]) => v).sort((a, b) => b[1].mean - a[1].mean);
      const [bm, bv] = cand[0];
      const second = cand[1];
      return K.kpi({ label: `${f * 100}% labels`, value: fmt.n(bv.mean), small: false, ic: "trophy", tone: i === 0 ? "amber" : i === fracs.length - 1 ? "green" : "",
        sub: `best: <b>${esc(name(bm))}</b> · ${fmt.int(bv.n)} labelled images${second ? `<br>runner-up ${esc(name(second[0]))} (${fmt.n(second[1].mean)})` : ""}` });
    }).join("");

    // keep ratio
    const full = fracs.length - 1;
    const keepM = methods.filter((m) => A[m][full]);
    plot("#keep", keepM.map((m) => ({ type: "bar", name: name(m), x: fracs.slice(0, full).map((f) => `${f * 100}%`), y: fracs.slice(0, full).map((f, i) => (A[m][i] ? A[m][i].mean / A[m][full].mean : null)), marker: { color: COL[m] },
      hovertemplate: `${esc(name(m))}: %{y:.1%} of its 100%-label score<extra></extra>` })), { barmode: "group", xaxis: { type: "category", title: "% of labels" }, yaxis: { tickformat: ".0%", title: `share of 100%-label score` }, height: 330, legend: { y: -0.3 }, margin: { t: 6 } });

    // table: one row per method, one column per label fraction; best per fraction starred
    const best = fracs.map((f, i) => methods.filter((m) => A[m][i]).sort((a, b) => A[b][i].mean - A[a][i].mean)[0]);
    const rows = methods.map((m) => ({ method: m, kind: KIND(m), ...Object.fromEntries(fracs.map((f, i) => [`f${i}`, A[m][i] ? A[m][i].mean : null])), keep: A[m][full] && A[m][0] ? A[m][0].mean / A[m][full].mean : null }));
    K.table($("#tbl"), { rows, sortKey: "f0",
      columns: [{ key: "method", label: "Method", render: (r) => `<span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:${COL[r.method]};margin-right:8px"></span><b>${esc(name(r.method))}</b>` },
        { key: "kind", label: "Type", fmt: (v) => `<span class="badge ${v === "CNN" ? "cyan" : v === "Semi-supervised" ? "purple" : ""}">${esc(v)}</span>` },
        ...fracs.map((f, i) => ({ key: `f${i}`, label: `${f * 100}% labels`, num: true, render: (r) => (r[`f${i}`] === null ? '<span class="dim">-</span>' : best[i] === r.method ? `<b style="color:var(--green)">${fmt.n(r[`f${i}`])} ★</b>` : fmt.n(r[`f${i}`])) })),
        { key: "keep", label: "5% vs 100%", num: true, fmt: (v) => (v === null ? '<span class="dim">-</span>' : fmt.pct(v, 0)) }] });
  }
  draw();
  const nl = fracs.map((f) => d.rows.find((r) => r.fraction === f).n_labelled);
  plot("#nlab", [{ type: "bar", x: fracs.map((f) => `${f * 100}%`), y: nl, text: nl.map(fmt.int), textposition: "outside", marker: { color: ["#F59E0B", "#13D5E8", "#8B5CF6", "#22C55E"] }, cliponaxis: false }], { xaxis: { type: "category" }, yaxis: { title: "Labelled training images" }, height: 260, margin: { t: 16 } });
});
