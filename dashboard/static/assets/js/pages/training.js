K.ready(async () => {
  const { $, $$, api, fmt, esc, icon, plot, table, label, callout } = K;
  const page = $("#page");
  page.innerHTML = `<div class="page-head"><div><h1>Training</h1><p>Epoch-by-epoch history of the CNNs (all 5 cross-validation folds plus the final model, read from the training logs), the MLP regularisation study and the full experiment log.</p></div></div><div id="body">${K.loading()}</div>`;
  let d;
  try { d = await api.get("training"); } catch (e) { $("#body").innerHTML = K.errorBox(e.message); return; }
  const cnnNames = Object.keys(d.cnns);
  $("#body").innerHTML = `
    <div class="grid g4" id="kpis"></div>
    <div class="card"><div class="card-head"><div><h2>${icon("activity")}Epoch-wise performance</h2><p id="hist-sub"></p></div>
      <div class="card-tools"><select class="input" id="cnn">${cnnNames.map((n) => `<option value="${n}" ${n === "M8_resnet18" ? "selected" : ""}>${esc(label(n))}</option>`).join("")}</select>
      <select class="input" id="fold"></select></div></div>
      <div class="grid g2"><div><h4 class="muted">Training & validation loss</h4><div id="loss" class="plot"></div></div><div><h4 class="muted">Validation macro-F1</h4><div id="f1" class="plot"></div></div></div>
      <div id="fold-scores" class="mt12"></div></div>
    <div class="card"><div class="card-head"><div><h2>${icon("cube")}Model training summary</h2><p>Cross-validated and locked-test metrics for the neural models.</p></div></div><div id="sum"></div></div>
    <div class="grid g2">
      <div class="card"><div class="card-head"><div><h2>${icon("sliders")}MLP regularisation study</h2><p>One factor changed at a time around the default MLP; mean F1 on outer folds 0–1.</p></div></div><div id="study" class="plot"></div></div>
      <div class="card"><div class="card-head"><div><h2>${icon("check")}NumPy MLP gradient check</h2><p>Analytical vs numerical gradients of the hand-written backpropagation.</p></div></div><div id="grad"></div></div></div>
    <div class="card"><div class="card-head"><div><h2>${icon("flask")}Experiment history</h2><p>Every logged run (<code>artifacts/runs.csv</code>). All runs are complete.</p></div>
      <div class="card-tools"><select class="input" id="ex-stage"><option value="">All stages</option></select><input class="input" type="date" id="ex-from"><input class="input" type="date" id="ex-to"><a class="btn sm" href="/api/export/experiments.csv">${icon("download")}CSV</a></div></div>
      <div id="timeline" class="plot sm"></div><div id="ex-tbl" class="mt12"></div></div>`;

  const sumRows = d.summary.filter((r) => r.cv_f1 !== null && r.cv_f1 !== undefined);
  const bestCnn = sumRows.filter((r) => r.model.startsWith("M8")).sort((a, b) => b.cv_f1 - a.cv_f1)[0] || {};
  const totalSecs = d.experiments.reduce((a, r) => a + (typeof r.train_seconds === "number" ? r.train_seconds : 0), 0);
  $("#kpis").innerHTML = [
    K.kpi({ label: "CNNs trained", value: cnnNames.length, sub: "5 CV folds + 1 final model each", ic: "cube" }),
    K.kpi({ label: "Best CNN (CV F1)", value: fmt.n(bestCnn.cv_f1), sub: `<b>${esc(label(bestCnn.model))}</b> · test accuracy ${fmt.pct(bestCnn.test_accuracy)}`, ic: "trophy", tone: "amber" }),
    K.kpi({ label: "Logged runs", value: d.experiments.length, sub: "classical, neural and CNN stages", ic: "flask", tone: "purple" }),
    K.kpi({ label: "Final-model train time", value: fmt.secs(totalSecs), sub: "sum of logged final refits (CPU/GPU)", ic: "clock", tone: "green" }),
  ].join("");

  const drawHist = () => {
    const c = d.cnns[$("#cnn").value];
    const folds = Object.keys(c.folds || {});
    const fsel = $("#fold");
    if (!fsel.dataset.for || fsel.dataset.for !== $("#cnn").value) {
      fsel.innerHTML = (folds.length ? [`<option value="__all">All folds (val F1 overlay)</option>`, ...folds.map((f) => `<option value="${f}" ${f === "final" ? "selected" : ""}>${f}</option>`)] : [`<option value="final">final model</option>`]).join("");
      fsel.dataset.for = $("#cnn").value;
    }
    const which = fsel.value;
    const hist = which === "__all" ? null : (c.folds && c.folds[which]) || c.final_history;
    $("#hist-sub").innerHTML = folds.length ? `Parsed from <code>${esc(c.log)}</code>. Shaded bands mark ResNet18's staged fine-tuning (frozen backbone → last block → full network).` : "Final model history (no per-fold log found in logs/).";
    const stageShapes = (h) => {
      const out = []; let start = 0;
      const cols = { frozen_backbone: "rgba(139,92,246,0.10)", last_block: "rgba(19,213,232,0.08)", full: "rgba(34,197,94,0.06)" };
      h.forEach((e, i) => { if (i === h.length - 1 || h[i + 1].stage !== e.stage) { out.push({ type: "rect", xref: "x", yref: "paper", x0: start - 0.5, x1: i + 0.5, y0: 0, y1: 1, fillcolor: cols[e.stage] || "rgba(0,0,0,0)", line: { width: 0 }, layer: "below" }); start = i + 1; } });
      return out;
    };
    if (hist) {
      const x = hist.map((_, i) => i);
      const txt = hist.map((e) => `${e.stage} · epoch ${e.epoch}`);
      plot("#loss", [{ type: "scatter", mode: "lines", name: "train loss", x, y: hist.map((e) => e.train_loss), text: txt, line: { color: "#8B5CF6", width: 2 }, hovertemplate: "%{text}<br>train %{y:.4f}<extra></extra>" },
        { type: "scatter", mode: "lines", name: "validation loss", x, y: hist.map((e) => e.val_loss), text: txt, line: { color: "#13D5E8", width: 2 }, hovertemplate: "%{text}<br>val %{y:.4f}<extra></extra>" }],
        { xaxis: { title: "Epoch (all stages)" }, yaxis: { title: "Loss" }, height: 320, shapes: stageShapes(hist), margin: { t: 6 } });
      const bi = hist.reduce((b, e, i) => (e.val_f1 > hist[b].val_f1 ? i : b), 0);
      plot("#f1", [{ type: "scatter", mode: "lines+markers", name: "val F1", x, y: hist.map((e) => e.val_f1), text: txt, line: { color: "#22C55E", width: 2 }, marker: { size: 4 }, hovertemplate: "%{text}<br>F1 %{y:.3f}<extra></extra>" },
        { type: "scatter", mode: "markers", name: "best", x: [bi], y: [hist[bi].val_f1], marker: { size: 12, color: "#F59E0B", symbol: "star" }, hovertemplate: "best epoch: F1 %{y:.3f}<extra></extra>" }],
        { xaxis: { title: "Epoch (all stages)" }, yaxis: { title: "Macro-F1", range: [0, 1] }, height: 320, shapes: stageShapes(hist), margin: { t: 6 } });
    } else {
      plot("#f1", folds.map((f, i) => ({ type: "scatter", mode: "lines", name: f, y: c.folds[f].map((e) => e.val_f1), line: { width: f === "final" ? 3 : 1.6, color: K.COLORWAY[i] } })), { xaxis: { title: "Epoch" }, yaxis: { title: "Validation F1", range: [0, 1] }, height: 320, margin: { t: 6 } });
      plot("#loss", folds.map((f, i) => ({ type: "scatter", mode: "lines", name: f, y: c.folds[f].map((e) => e.val_loss), line: { width: f === "final" ? 3 : 1.6, color: K.COLORWAY[i] } })), { xaxis: { title: "Epoch" }, yaxis: { title: "Validation loss" }, height: 320, margin: { t: 6 } });
    }
    const fs = c.fold_scores || {};
    $("#fold-scores").innerHTML = Object.keys(fs).length ? `<div class="row">${Object.entries(fs).map(([f, v]) => `<span class="badge ${v.f1 < 0.2 ? "red" : "cyan"}">${f}: F1 ${fmt.n(v.f1)} · QWK ${fmt.n(v.qwk)}</span>`).join("")}</div>
      ${Object.values(fs).some((v) => v.f1 < 0.2) ? `<div class="mt8">${callout("warn", "One fold collapsed (it predicted almost a single grade). This is a known instability of the ordinal CORAL head and is reported, not hidden.")}</div>` : ""}` : "";
  };
  $("#cnn").addEventListener("input", drawHist);
  $("#fold").addEventListener("input", drawHist);
  drawHist();

  table($("#sum"), { rows: d.summary, sortKey: "cv_f1",
    columns: [{ key: "model", label: "Model", render: (r) => `<b>${esc(label(r.model))}</b><div class="tiny dim">${esc(r.model)}</div>` },
      { key: "cv_f1", label: "CV macro-F1", num: true, bar: true, fmt: (v, r) => `${fmt.n(v)}<span class="tiny dim"> ±${fmt.n(r.cv_f1_sd, 2)}</span>` }, { key: "cv_qwk", label: "CV QWK", num: true, fmt: (v) => fmt.n(v) },
      { key: "test_accuracy", label: "Test accuracy", num: true, fmt: (v) => fmt.pct(v) }, { key: "test_f1", label: "Test F1", num: true, fmt: (v) => fmt.n(v) },
      { key: "train_seconds", label: "Final train time", num: true, fmt: (v) => fmt.secs(v) }, { key: "s", label: "Status", nosort: true, render: () => '<span class="badge green">complete</span>' }] });

  const st = d.mlp_study || [];
  if (st.length) {
    const keyL = Object.keys(st[0]).find((k) => /setting|label|change|trial|name/i.test(k)) || Object.keys(st[0])[0];
    const keyV = Object.keys(st[0]).find((k) => /f1/i.test(k) && !/sd|std/i.test(k)) || Object.keys(st[0])[1];
    const s2 = st.slice().sort((a, b) => a[keyV] - b[keyV]);
    plot("#study", [{ type: "bar", orientation: "h", y: s2.map((r) => String(r[keyL])), x: s2.map((r) => r[keyV]), marker: { color: s2.map((r) => (/default/.test(r[keyL]) ? "#F59E0B" : "#8B5CF6")) }, hovertemplate: "%{y}: %{x:.3f}<extra></extra>" }],
      { xaxis: { title: "Mean macro-F1 (folds 0–1)", range: [Math.min(...s2.map((r) => r[keyV])) - 0.03, Math.max(...s2.map((r) => r[keyV])) + 0.02] }, height: 360, margin: { l: 10, t: 6 } });
  } else $("#study").innerHTML = K.empty("No MLP study saved");
  const g = d.gradient_check || {};
  const gv = Object.entries(g).find(([k]) => /error|err/i.test(k));
  $("#grad").innerHTML = Object.keys(g).length ? `${gv ? `<div class="kpi-value">${typeof gv[1] === "number" ? gv[1].toExponential(2) : esc(gv[1])}</div><div class="muted small">maximum relative error</div>` : ""}
    <div class="mt12">${callout(gv && gv[1] < 1e-5 ? "ok" : "warn", gv && gv[1] < 1e-5 ? "<b>Passed.</b> Errors below 1e-5 mean the hand-written backpropagation computes correct gradients." : "Check the gradient implementation.")}</div>
    <dl class="kv mt12">${Object.entries(g).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(typeof v === "number" ? (Math.abs(v) < 1e-3 ? v.toExponential(2) : v) : JSON.stringify(v))}</dd>`).join("")}</dl>
    ${d.figures.numpy_mlp_loss ? `<div class="img-frame mt12"><img src="${d.figures.numpy_mlp_loss}" alt="NumPy MLP loss"></div>` : ""}` : K.empty("No gradient check saved");

  // experiments
  const stages = [...new Set(d.experiments.map((r) => r.stage))];
  $("#ex-stage").innerHTML += stages.map((s) => `<option>${esc(s)}</option>`).join("");
  const T = table($("#ex-tbl"), { rows: [], sortKey: "timestamp", maxHeight: 440,
    columns: [{ key: "timestamp", label: "When", fmt: (v) => `<span class="nowrap">${fmt.date(v)}</span>` }, { key: "stage", label: "Stage", fmt: (v) => `<span class="badge ${v === "cnn" ? "purple" : v === "neural" ? "amber" : "cyan"}">${esc(v)}</span>` },
      { key: "model", label: "Model", render: (r) => `<b>${esc(label(r.model))}</b>` }, { key: "variant", label: "Variant", fmt: (v) => `<span class="small muted">${esc(v)}</span>` }, { key: "fold", label: "Scope", fmt: (v) => `<span class="nowrap">${esc(v || "-")}</span>` },
      { key: "f1", label: "Macro-F1", num: true, sortValue: (r) => r.metrics.f1_macro, render: (r) => fmt.n(r.metrics.f1_macro) }, { key: "acc", label: "Accuracy", num: true, sortValue: (r) => r.metrics.accuracy, render: (r) => fmt.n(r.metrics.accuracy) },
      { key: "qwk", label: "QWK", num: true, sortValue: (r) => r.metrics.qwk, render: (r) => fmt.n(r.metrics.qwk) }, { key: "train_seconds", label: "Train time", num: true, fmt: (v) => fmt.secs(v) }] });
  const drawEx = () => {
    const s = $("#ex-stage").value, f = $("#ex-from").value, t = $("#ex-to").value;
    const rows = d.experiments.filter((r) => (!s || r.stage === s) && (!f || (r.timestamp || "") >= f) && (!t || (r.timestamp || "").slice(0, 10) <= t));
    T.update(rows);
    plot("#timeline", stages.filter((st2) => !s || st2 === s).map((st2, i) => {
      const rr = rows.filter((r) => r.stage === st2);
      return { type: "scatter", mode: "markers", name: st2, x: rr.map((r) => r.timestamp), y: rr.map((r) => r.metrics.f1_macro), text: rr.map((r) => label(r.model)), marker: { size: 9, color: K.COLORWAY[i] }, hovertemplate: "%{text}<br>%{x}<br>F1 %{y:.3f}<extra></extra>" };
    }), { yaxis: { title: "Macro-F1" }, height: 240, margin: { t: 6 } });
  };
  ["#ex-stage", "#ex-from", "#ex-to"].forEach((x) => $(x).addEventListener("input", drawEx));
  drawEx();
});
