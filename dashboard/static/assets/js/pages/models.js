K.ready(async () => {
  const { $, $$, api, fmt, esc, icon, KL, label, table, plot, heatmap, callout } = K;
  const page = $("#page");
  page.innerHTML = `<div class="page-head"><div><h1>Model comparison</h1><p>Interactive benchmark of every trained model. Models are ranked by <b>cross-validated</b> macro-F1 (the selection rule); locked-test and external (K4) scores are reported but never used to choose.</p></div>
    <div class="row"><a class="btn" href="/api/export/benchmark.csv">${icon("download")}Benchmark CSV</a><a class="btn" href="reports.html?type=models">${icon("printer")}PDF report</a></div></div>
    <div id="body">${K.loading("Loading the benchmark...")}</div>`;
  let B, S;
  try { [B, S] = await Promise.all([api.get("benchmark"), api.get("stats")]); } catch (e) { $("#body").innerHTML = K.errorBox(e.message); return; }
  const rows = B.rows;
  const best = rows.find((r) => r.model === B.best) || rows[0];
  const famShort = (f) => String(f || "").replace(/ \(.*\)/, "");
  const families = [...new Set(rows.map((r) => famShort(r.family)))];

  const METRICS = { accuracy: "Accuracy", precision_macro: "Precision (macro)", recall_macro: "Recall (macro)", f1_macro: "F1 (macro)", roc_auc_ovr: "AUC (one-vs-rest)", qwk: "Quadratic weighted kappa", mcc: "MCC", balanced_accuracy: "Balanced accuracy" };
  const val = (r, split, m) => split === "cv" ? r[`cv_${m}_mean`] : split === "test" ? r[`test_${m}`] : r[`ext_${m}`];

  $("#body").innerHTML = `
    <div class="grid g4" id="kpis"></div>
    <div class="card"><div class="card-head"><div><h2>${icon("filter")}Filters</h2></div>
      <div class="card-tools"><input class="input" id="q" placeholder="Search model" style="width:180px">
        <select class="input" id="split"><option value="cv">Cross-validation (5 folds)</option><option value="test" selected>Locked test (K3)</option><option value="ext">External (K4)</option></select>
        <select class="input" id="metric">${Object.entries(METRICS).map(([k, v]) => `<option value="${k}" ${k === "f1_macro" ? "selected" : ""}>${v}</option>`).join("")}</select></div></div>
      <div class="chips" id="fam">${families.map((f) => `<button class="chip on" data-f="${esc(f)}">${esc(f)}</button>`).join("")}</div></div>
    <div class="grid g-2-1"><div class="card"><div class="card-head"><div><h2>${icon("trophy")}Ranking</h2><p id="rank-sub"></p></div></div><div id="bar" class="plot lg"></div></div>
      <div class="card"><div class="card-head"><div><h2>${icon("zap")}Accuracy vs. cost</h2><p>Test macro-F1 against CPU inference time per image (log scale).</p></div></div><div id="scatter" class="plot lg"></div></div></div>
    <div class="card"><div class="card-head"><div><h2>${icon("grid")}All models</h2><p>Click a model to inspect its confusion matrix, ROC curves and per-class metrics.</p></div></div><div id="tbl"></div></div>
    <div class="card" id="detail"></div>
    <div class="card"><div class="tabs" id="stat-tabs"><button class="on" data-t="cd">Critical difference</button><button data-t="nemenyi">Nemenyi post-hoc</button><button data-t="mcnemar">McNemar (test)</button><button data-t="5x2">5×2-cv t-tests</button><button data-t="ci">Bootstrap CIs</button><button data-t="external" id="external">External validation</button><button data-t="calib">Calibration</button></div><div id="stat-body"></div></div>`;

  $("#kpis").innerHTML = [
    K.kpi({ label: "Best model (CV F1)", value: esc(label(best.model)), small: true, sub: `${esc(best.family)} · CV F1 <b>${fmt.n(best.cv_f1_macro_mean)}</b> ± ${fmt.n(best.cv_f1_macro_sd)}`, ic: "trophy", tone: "amber" }),
    K.kpi({ label: "Best test accuracy", value: fmt.pct(Math.max(...rows.map((r) => r.test_accuracy || 0))), sub: label(rows.slice().sort((a, b) => (b.test_accuracy || 0) - (a.test_accuracy || 0))[0].model), ic: "target", tone: "green" }),
    K.kpi({ label: "Best test AUC", value: fmt.n(Math.max(...rows.map((r) => r.test_roc_auc_ovr || 0))), sub: "one-vs-rest, macro", ic: "activity" }),
    K.kpi({ label: "Models compared", value: rows.length, sub: `${families.length} families · Friedman p = ${fmt.p(S.statistics.friedman && S.statistics.friedman.p_value)}`, ic: "cube", tone: "purple" }),
  ].join("");

  let selected = best.model;
  const T = table($("#tbl"), {
    rows: [], sortKey: "cv_f1_macro_mean", maxHeight: 560, rowId: (r) => r.model, selected,
    rowClass: (r) => (r.model === B.best ? "best" : ""),
    columns: [
      { key: "rank_cv", label: "Rank", num: true },
      { key: "model", label: "Model", render: (r) => `<b>${esc(label(r.model))}</b>${r.model === B.best ? ' <span class="badge green">best</span>' : ""}<div class="tiny dim">${esc(r.model)}</div>` },
      { key: "family", label: "Family", fmt: (v) => `<span class="badge" title="${esc(v)}">${esc(String(v || "").split(" ")[0] === "Ordinal" ? "Ordinal" : String(v || "").split(" ")[0])}</span>` },
      { key: "cv_f1_macro_mean", label: "CV F1", num: true, bar: true, fmt: (v, r) => `${fmt.n(v)}<span class="tiny dim"> ±${fmt.n(r.cv_f1_macro_sd, 2)}</span>` },
      { key: "test_accuracy", label: "Accuracy", num: true, fmt: (v) => fmt.n(v) },
      { key: "test_precision_macro", label: "Precision", num: true, fmt: (v) => fmt.n(v) },
      { key: "test_recall_macro", label: "Recall", num: true, fmt: (v) => fmt.n(v) },
      { key: "test_f1_macro", label: "F1", num: true, bar: true, fmt: (v) => fmt.n(v) },
      { key: "test_roc_auc_ovr", label: "AUC", num: true, fmt: (v) => fmt.n(v) },
      { key: "test_qwk", label: "QWK", num: true, fmt: (v) => fmt.n(v) },
      { key: "ext_f1_macro", label: "Ext F1", num: true, fmt: (v) => fmt.n(v) },
      { key: "infer_ms_per_sample", label: "ms/img", num: true, fmt: (v) => (v ? fmt.n(v, 2) : "-") },
    ],
    onRowClick: (r) => { selected = r.model; showDetail(r.model); $("#detail").scrollIntoView({ behavior: "smooth", block: "start" }); },
  });

  function filteredRows() {
    const fams = new Set($$("#fam .chip.on").map((c) => c.dataset.f));
    const q = $("#q").value.toLowerCase();
    return rows.filter((r) => fams.has(famShort(r.family)) && (!q || (r.model + " " + label(r.model)).toLowerCase().includes(q)));
  }
  function draw() {
    const split = $("#split").value, m = $("#metric").value;
    const rs = filteredRows();
    T.update(rs);
    const withV = rs.filter((r) => typeof val(r, split, m) === "number").sort((a, b) => val(a, split, m) - val(b, split, m));
    $("#rank-sub").textContent = `${METRICS[m]} on ${{ cv: "5-fold cross-validation", test: "the locked K3 test set (1,656 images)", ext: "the external K4 set (1,449 images)" }[split]} · ${withV.length} models`;
    plot("#bar", [{ type: "bar", orientation: "h", y: withV.map((r) => label(r.model)), x: withV.map((r) => val(r, split, m)),
      error_x: split === "cv" ? { type: "data", array: withV.map((r) => r[`cv_${m}_sd`] || 0), color: "#A9BBD3", thickness: 1 } : undefined,
      marker: { color: withV.map((r) => (r.model === B.best ? "#22C55E" : r.kind === "cnn" || r.kind === "m9" ? "#13D5E8" : "#8B5CF6")) }, hovertemplate: "%{y}: %{x:.3f}<extra></extra>" }],
      { height: Math.max(380, withV.length * 22 + 60), margin: { l: 10, r: 20, t: 6, b: 40 }, xaxis: { title: METRICS[m] } });
    if (!withV.length) $("#bar").innerHTML = K.empty("No values for this metric/split", "Some metrics are only computed on certain splits (e.g. precision on test).", "filter");
    const sc = rs.filter((r) => r.test_f1_macro && r.infer_ms_per_sample);
    plot("#scatter", [{ type: "scatter", mode: "markers+text", x: sc.map((r) => r.infer_ms_per_sample), y: sc.map((r) => r.test_f1_macro), text: sc.map((r) => (r.rank_cv <= 5 ? label(r.model) : "")), textposition: "top center", textfont: { size: 10, color: "#A9BBD3" },
      marker: { size: sc.map((r) => 8 + Math.min(18, Math.sqrt(r.size_mb || 0.1) * 3)), color: sc.map((r) => (r.kind === "cnn" ? "#13D5E8" : r.kind === "neural" ? "#F59E0B" : "#8B5CF6")), line: { width: 1, color: "#071426" }, opacity: 0.9 },
      customdata: sc.map((r) => [label(r.model), r.size_mb]), hovertemplate: "%{customdata[0]}<br>F1 %{y:.3f} · %{x:.2f} ms/img · %{customdata[1]:.1f} MB<extra></extra>" }],
      { xaxis: { type: "log", title: "Inference time per image (ms, CPU)" }, yaxis: { title: "Test macro-F1" }, height: 420, margin: { t: 6, r: 40 } });
    if (!sc.length) $("#scatter").innerHTML = K.empty("No timing data for these models");
  }
  ["#split", "#metric", "#q"].forEach((s) => $(s).addEventListener("input", draw));
  $$("#fam .chip").forEach((c) => c.addEventListener("click", () => { c.classList.toggle("on"); draw(); }));
  draw();

  async function showDetail(model) {
    const det = $("#detail");
    det.innerHTML = K.loading("Loading " + label(model) + "...");
    let d;
    try { d = await api.get("model/" + model); } catch (e) { det.innerHTML = K.errorBox(e.message); return; }
    const parts = ["test", "oof", "external"].filter((p) => d[p]);
    const r = rows.find((x) => x.model === model) || {};
    det.innerHTML = `<div class="card-head"><div><h2>${icon("cube")}${esc(label(model))} <span class="dim small" style="font-weight:500">${esc(model)}</span></h2><p>${esc(r.family || "")} · ${esc(d.meta.kind || "")}${d.meta.arch ? " · " + esc(d.meta.arch) : ""}${d.meta.params ? " · params " + esc(JSON.stringify(d.meta.params)) : ""}</p></div>
      <div class="card-tools"><div class="seg" id="dpart">${parts.map((p, i) => `<button data-p="${p}" class="${i === 0 ? "on" : ""}">${{ test: "Locked test", oof: "CV (out-of-fold)", external: "External K4" }[p]}</button>`).join("")}</div>
      <div class="seg" id="dnorm"><button data-n="0" class="on">Counts</button><button data-n="1">Row %</button></div></div></div>
      <div class="grid g3"><div><h3>Confusion matrix</h3><div id="cm" class="plot"></div></div><div><h3>ROC curves (one-vs-rest)</h3><div id="roc" class="plot"></div></div><div><h3>Per-class metrics</h3><div id="pc"></div></div></div>`;
    let part = parts[0], norm = false;
    const drawD = () => {
      const p = d[part];
      const z = norm ? p.confusion.map((row) => { const s = row.reduce((a, b) => a + b, 0) || 1; return row.map((v) => v / s); }) : p.confusion;
      heatmap("#cm", z, KL.map((k) => "pred " + k.name), KL.map((k) => "true " + k.name), { fmtCell: (v) => (norm ? (v * 100).toFixed(0) + "%" : v), height: 330, hover: norm ? "%{y} → %{x}: %{z:.1%}<extra></extra>" : "%{y} → %{x}: %{z}<extra></extra>",
        colorscale: [[0, "#0D2238"], [0.35, "#3B2E86"], [0.7, "#8B5CF6"], [1, "#13D5E8"]] });
      plot("#roc", [...p.roc.map((c, i) => (c ? { type: "scatter", mode: "lines", name: `KL${i} (AUC ${c.auc.toFixed(3)})`, x: c.fpr, y: c.tpr, line: { color: K.KL_COLORS[i], width: 2 } } : null)).filter(Boolean),
        { type: "scatter", mode: "lines", x: [0, 1], y: [0, 1], line: { dash: "dot", color: "#6F86A6", width: 1 }, showlegend: false, hoverinfo: "skip" }],
        { xaxis: { title: "False positive rate", range: [0, 1] }, yaxis: { title: "True positive rate", range: [0, 1.02] }, height: 330, legend: { y: -0.3 }, margin: { t: 6 } });
      K.$("#pc").innerHTML = `<div class="table-wrap"><table class="tbl"><thead><tr><th>Grade</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th><th class="num">n</th></tr></thead><tbody>
        ${KL.map((k, i) => `<tr><td>${K.klBadge(i)}</td><td class="num">${fmt.n(p.precision[i])}</td><td class="num">${fmt.n(p.recall[i])}</td><td class="num">${fmt.n(p.f1[i])}</td><td class="num">${p.support[i]}</td></tr>`).join("")}
        </tbody></table></div><dl class="kv mt12"><dt>Accuracy</dt><dd>${fmt.pct(p.accuracy)}</dd><dt>Images</dt><dd>${fmt.int(p.n)}</dd><dt>Mean confidence</dt><dd>${fmt.pct(p.confidence_mean)}</dd></dl>`;
    };
    $$("#dpart button").forEach((b) => b.addEventListener("click", () => { $$("#dpart button").forEach((x) => x.classList.remove("on")); b.classList.add("on"); part = b.dataset.p; drawD(); }));
    $$("#dnorm button").forEach((b) => b.addEventListener("click", () => { $$("#dnorm button").forEach((x) => x.classList.remove("on")); b.classList.add("on"); norm = b.dataset.n === "1"; drawD(); }));
    drawD();
  }
  showDetail(selected);

  // statistics
  const st = S.statistics || {};
  const shortM = (m) => label(m).replace(" features", "").replace("(fine-tuned)", "");
  const STAT = {
    cd() {
      const fr = st.friedman;
      if (!fr) return K.empty("No Friedman test saved", "Run the evaluate stage.");
      const ranks = Object.entries(fr.avg_ranks).sort((a, b) => a[1] - b[1]);
      $("#stat-body").innerHTML = `<div class="grid g-2-1"><div><div id="cdplot" class="plot"></div></div><div class="stack">
        ${callout("info", `Friedman test across the ${fr.k} best-per-family models on ${fr.n_blocks} CV folds: χ² = <b>${fmt.n(fr.chi2, 2)}</b>, p = <b>${fmt.p(fr.p_value)}</b>. Critical difference (Nemenyi, α = 0.05): <b>${fmt.n(fr.cd, 2)}</b> ranks. Models whose average ranks differ by less than the CD are not significantly different.`)}
        ${S.figures.critical_difference_diagram ? `<div class="img-frame"><img src="${S.figures.critical_difference_diagram}" alt="critical difference diagram"></div><div class="tiny dim">Saved diagram from the evaluate stage.</div>` : ""}</div></div>`;
      const top = ranks[0][1];
      plot("#cdplot", [{ type: "scatter", mode: "markers+text", x: ranks.map((r) => r[1]), y: ranks.map((r) => shortM(r[0])), text: ranks.map((r) => r[1].toFixed(1)), textposition: "middle right", marker: { size: 12, color: ranks.map((r) => (r[1] - top <= fr.cd ? "#22C55E" : "#8B5CF6")) }, hovertemplate: "%{y}: average rank %{x:.2f}<extra></extra>" }],
        { xaxis: { title: "Average rank (lower is better)", range: [0.5, fr.k + 0.5] }, yaxis: { autorange: "reversed" }, height: 380, margin: { l: 10, t: 30 },
          shapes: [{ type: "rect", x0: top, x1: top + fr.cd, y0: -0.5, y1: ranks.length - 0.5, fillcolor: "rgba(34,197,94,0.07)", line: { width: 0 } }],
          annotations: [{ x: top + fr.cd / 2, y: -0.9, text: `within CD of the best (${fmt.n(fr.cd, 2)})`, showarrow: false, font: { size: 11, color: "#86EFAC" } }] });
    },
    nemenyi() { pmat(S.nemenyi, "Nemenyi post-hoc p-values on CV fold ranks (p < 0.05 = significant difference)."); },
    mcnemar() { pmat(S.mcnemar, "McNemar p-values on the locked test set (paired correct/incorrect decisions)."); },
    "5x2"() {
      const t = st.five_by_two_cv || [];
      $("#stat-body").innerHTML = callout("info", "Dietterich's 5×2-cv paired t-test on the top classical models (each refitted 10 times). The statistic compares error rates (positive = model A makes more errors). p &lt; 0.05 means a real difference.") + `<div class="table-wrap mt12"><table class="tbl"><thead><tr><th>Model A</th><th>Model B</th><th class="num">Mean error-rate diff (A − B)</th><th class="num">t</th><th class="num">p</th><th>Verdict</th></tr></thead><tbody>
        ${t.map((r) => `<tr><td>${esc(label(r.model_a))}</td><td>${esc(label(r.model_b))}</td><td class="num">${fmt.n(r.mean_diff)}</td><td class="num">${fmt.n(r.t, 2)}</td><td class="num">${fmt.p(r.p_value)}</td><td>${r.p_value < 0.05 ? '<span class="badge green">significant</span>' : '<span class="badge">not significant</span>'}</td></tr>`).join("")}</tbody></table></div>`;
    },
    ci() {
      const b = S.bootstrap || {};
      const ms = Object.keys(b);
      if (!ms.length) return ($("#stat-body").innerHTML = K.empty("No bootstrap intervals saved"));
      const mets = ["accuracy", "f1_macro", "mcc", "qwk"].filter((m) => b[ms[0]][m]);
      $("#stat-body").innerHTML = `<p class="muted small">95% bootstrap confidence intervals on the locked test set (1,000 resamples).</p><div id="ciplot" class="plot"></div>`;
      plot("#ciplot", mets.map((m, i) => ({ type: "scatter", mode: "markers", name: m, x: ms.map((x) => label(x)), y: ms.map((x) => b[x][m].point),
        error_y: { type: "data", symmetric: false, array: ms.map((x) => b[x][m].high - b[x][m].point), arrayminus: ms.map((x) => b[x][m].point - b[x][m].low), thickness: 1.5, width: 6 }, marker: { size: 10 } })),
        { yaxis: { range: [0, 1], title: "Score" }, height: 380, scattermode: "group", margin: { t: 10 } });
    },
    external() {
      const e = S.external || [];
      $("#stat-body").innerHTML = callout("warn", `<b>Dataset shift.</b> On the external K4 set (different hospital, scanner and graders) performance drops sharply for every model. This is an honest limitation: the models learned K3/OAI-specific appearance and need re-calibration or fine-tuning before use on other sources.`) +
        `<div class="grid g2 mt12"><div id="extplot" class="plot"></div><div class="table-wrap"><table class="tbl"><thead><tr><th>Model</th><th class="num">Test F1</th><th class="num">K4 F1</th><th class="num">K4 accuracy</th><th class="num">K4 AUC</th><th class="num">Accuracy drop</th></tr></thead><tbody>
        ${e.map((r) => `<tr><td>${esc(label(r.model))}</td><td class="num">${fmt.n(r.test_f1_macro)}</td><td class="num">${fmt.n(r.ext_f1_macro)}</td><td class="num">${fmt.n(r.ext_accuracy)}</td><td class="num">${fmt.n(r.ext_roc_auc_ovr)}</td><td class="num" style="color:#FCA5A5">−${fmt.n(r.drop_accuracy)}</td></tr>`).join("")}</tbody></table></div></div>`;
      plot("#extplot", [{ type: "bar", name: "Locked test (K3)", x: e.map((r) => label(r.model)), y: e.map((r) => r.test_f1_macro), marker: { color: "#13D5E8" } },
        { type: "bar", name: "External (K4)", x: e.map((r) => label(r.model)), y: e.map((r) => r.ext_f1_macro), marker: { color: "#F59E0B" } }], { barmode: "group", yaxis: { title: "Macro-F1", range: [0, 1] }, height: 340, margin: { t: 6 } });
    },
    calib() {
      const c = S.calibration || [];
      $("#stat-body").innerHTML = `<div class="grid g2"><div class="table-wrap"><table class="tbl"><thead><tr><th>Model</th><th class="num">Temperature</th><th class="num">ECE before</th><th class="num">ECE after</th><th class="num">Brier before</th><th class="num">Brier after</th></tr></thead><tbody>
        ${c.map((r) => `<tr><td>${esc(label(r.model))}</td><td class="num">${fmt.n(r.temperature, 2)}</td><td class="num">${fmt.n(r.ece_before)}</td><td class="num">${fmt.n(r.ece_after)}</td><td class="num">${fmt.n(r.brier_before)}</td><td class="num">${fmt.n(r.brier_after)}</td></tr>`).join("")}</tbody></table></div>
        <div>${S.figures.reliability_diagram ? `<div class="img-frame"><img src="${S.figures.reliability_diagram}" alt="reliability diagram"></div>` : ""}</div></div>
        <div class="mt12">${callout("info", "Temperature scaling was fitted on out-of-fold training predictions and evaluated on the locked test set. Where ECE <i>rises</i> after scaling, the out-of-fold and test distributions differ — report it as a finding, not a fix.")}</div>`;
    },
  };
  function pmat(m, note) {
    if (!m) return ($("#stat-body").innerHTML = K.empty("Not available"));
    $("#stat-body").innerHTML = `<p class="muted small">${note}</p><div id="pm" class="plot lg"></div>`;
    const z = m.values.map((row) => row.map((v) => (v === null || v === undefined ? null : v)));
    heatmap("#pm", z, m.models.map(shortM), m.rows.map(shortM), { zmin: 0, zmax: 0.1, fmtCell: (v) => (v < 0.001 ? "<.001" : v.toFixed(3)), height: 520,
      colorscale: [[0, "#22C55E"], [0.5, "#0F766E"], [0.5001, "#1E3A5F"], [1, "#0D2238"]], hover: "%{y} vs %{x}: p = %{z:.2e}<extra></extra>" });
  }
  const showStat = (t) => { $$("#stat-tabs button").forEach((b) => b.classList.toggle("on", b.dataset.t === t)); STAT[t](); };
  $$("#stat-tabs button").forEach((b) => b.addEventListener("click", () => showStat(b.dataset.t)));
  showStat(location.hash === "#external" ? "external" : "cd");
  if (location.hash === "#external") setTimeout(() => $("#stat-tabs").scrollIntoView({ behavior: "smooth" }), 300);
});
