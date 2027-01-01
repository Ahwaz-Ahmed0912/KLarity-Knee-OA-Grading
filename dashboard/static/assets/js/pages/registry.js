K.ready(async () => {
  const { $, $$, api, fmt, esc, icon, label, table, toast, callout } = K;
  const page = $("#page");
  page.innerHTML = `<div class="page-head"><div><h1>Model registry</h1><p>Every trained model with its architecture, version, status, metrics and history. Choose which deployable model powers Prediction, Batch Prediction and the Datasets browser.</p></div>
    <div class="row"><a class="btn" href="/api/export/registry.csv">${icon("download")}Registry CSV</a></div></div><div id="body">${K.loading()}</div>`;
  let R;
  async function load() {
    try { R = await api.get("registry"); } catch (e) { $("#body").innerHTML = K.errorBox(e.message); return; }
    render();
  }
  const statusBadge = (s) => ({ Active: '<span class="badge green">● Active</span>', Ready: '<span class="badge cyan">Ready</span>', Deployable: '<span class="badge purple">Deployable</span>', "Evaluation only": '<span class="badge">Evaluation only</span>' }[s] || esc(s));

  function render() {
    const ms = R.models;
    const best = ms.find((m) => m.best) || {};
    const active = ms.find((m) => m.active) || {};
    const bestDeploy = ms.filter((m) => m.deployable).sort((a, b) => (b.cv_f1 || 0) - (a.cv_f1 || 0))[0] || {};
    $("#body").innerHTML = `
      <div class="grid g4">
        ${K.kpi({ label: "Registered models", value: ms.length, sub: `${ms.filter((m) => m.deployable).length} deployable · ${ms.filter((m) => !m.deployable).length} evaluation-only`, ic: "cube" })}
        ${K.kpi({ label: "Active for inference", value: esc(label(active.model) || "none"), small: true, sub: active.model ? `CV F1 <b>${fmt.n(active.cv_f1)}</b> · test acc ${fmt.pct(active.test_accuracy)}` : "activate a model below", ic: "zap", tone: "green" })}
        ${K.kpi({ label: "Best overall (CV F1)", value: esc(label(best.model)), small: true, sub: `CV F1 <b>${fmt.n(best.cv_f1)}</b> · ${best.deployable ? "deployable" : "evaluation only (no standalone weights)"}`, ic: "trophy", tone: "amber" })}
        ${K.kpi({ label: "Best deployable", value: esc(label(bestDeploy.model)), small: true, sub: `CV F1 <b>${fmt.n(bestDeploy.cv_f1)}</b> · ${fmt.ms(bestDeploy.infer_ms)} / image`, ic: "star", tone: "purple" })}
      </div>
      ${callout("info", esc(R.note) + " The best overall model (ResNet18 features + SVM) is a two-step pipeline saved only as predictions, so the dashboard serves its strongest single-file model, ResNet18, by default.")}
      <div class="card"><div class="card-head"><div><h2>${icon("cube")}All models</h2><p>Click a row for details and experiment history.</p></div>
        <div class="card-tools"><input class="input" id="q" placeholder="Search" style="width:160px"><select class="input" id="st"><option value="">All statuses</option><option>Active</option><option>Ready</option><option>Deployable</option><option>Evaluation only</option></select></div></div>
        <div id="tbl"></div></div>
      <div class="card" id="det">${K.empty("Select a model", "Details, parameters and history appear here.", "cube")}</div>`;
    const T = table($("#tbl"), { rows: ms, sortKey: "cv_f1", maxHeight: 620, rowId: (r) => r.model, rowClass: (r) => (r.best ? "best" : ""),
      columns: [
        { key: "model", label: "Model", render: (r) => `<b>${esc(label(r.model))}</b> ${r.best ? '<span class="badge amber">★ best</span>' : ""}<div class="tiny dim">${esc(r.model)}</div>` },
        { key: "architecture", label: "Architecture", fmt: (v, r) => `<span class="small">${esc(v)}${r.kind === "cnn" && r.head && r.head !== "ce" ? ` · ${esc(r.head)} head` : ""}</span>` },
        { key: "version", label: "Ver.", fmt: (v) => `<span class="mono">${esc(v)}</span>` },
        { key: "status", label: "Status", fmt: (v) => statusBadge(v) },
        { key: "trained", label: "Trained", fmt: (v) => `<span class="nowrap small">${fmt.day(v)}</span>` },
        { key: "cv_f1", label: "CV F1", num: true, bar: true, fmt: (v) => fmt.n(v) },
        { key: "test_accuracy", label: "Test acc.", num: true, fmt: (v) => fmt.pct(v) },
        { key: "test_auc", label: "AUC", num: true, fmt: (v) => fmt.n(v) },
        { key: "size_mb", label: "Size", num: true, fmt: (v) => fmt.mb(v) },
        { key: "act", label: "", nosort: true, render: (r) => (r.active ? '<span class="badge green">in use</span>' : r.deployable ? `<button class="btn sm" data-act="${r.model}">${icon("zap")}Use for prediction</button>` : "") },
      ],
      onRowClick: (r) => detail(r),
      afterRender: (host) => $$("[data-act]", host).forEach((b) => b.addEventListener("click", () => activate(b.dataset.act, b))),
    });
    const filt = () => { const q = $("#q").value.toLowerCase(), s = $("#st").value; T.update(ms.filter((m) => (!s || m.status === s) && (!q || (m.model + label(m.model) + m.family).toLowerCase().includes(q)))); };
    $("#q").addEventListener("input", filt); $("#st").addEventListener("input", filt);
    const hash = decodeURIComponent(location.hash.slice(1));
    const pre = ms.find((m) => m.model === hash);
    if (pre) { T.select(pre.model); detail(pre); }
  }

  function detail(r) {
    $("#det").innerHTML = `<div class="card-head"><div><h2>${icon("cube")}${esc(label(r.model))}</h2><p>${esc(r.model)} · ${esc(r.family)}</p></div><div class="row">${statusBadge(r.status)}${r.deployable && !r.active ? `<button class="btn primary sm" id="d-act">${icon("zap")}Use for prediction</button>` : ""}<a class="btn sm" href="models.html">${icon("trophy")}Benchmark</a></div></div>
      <div class="grid g3"><div><h4>Model card</h4><dl class="kv mt8"><dt>Kind</dt><dd>${esc(r.kind)}</dd><dt>Architecture</dt><dd>${esc(r.architecture)}</dd><dt>Version</dt><dd>${esc(r.version)}</dd><dt>Trained</dt><dd>${fmt.date(r.trained)}</dd>
        <dt>Parameters</dt><dd>${r.n_params ? fmt.int(r.n_params) : "-"}</dd><dt>Size</dt><dd>${fmt.mb(r.size_mb)}</dd><dt>Training time</dt><dd>${fmt.secs(r.train_seconds)}</dd><dt>Inference</dt><dd>${fmt.ms(r.infer_ms)} / image (CPU)</dd>
        <dt>Weights</dt><dd>${r.deployable ? (r.bundle ? "packaged bundle" : "saved (packaged on first use)") : "not saved (evaluation only)"}</dd></dl></div>
      <div><h4>Performance</h4><dl class="kv mt8"><dt>CV macro-F1</dt><dd>${fmt.n(r.cv_f1)}</dd><dt>CV QWK</dt><dd>${fmt.n(r.cv_qwk)}</dd><dt>Test accuracy</dt><dd>${fmt.pct(r.test_accuracy)}</dd><dt>Test macro-F1</dt><dd>${fmt.n(r.test_f1)}</dd><dt>Test QWK</dt><dd>${fmt.n(r.test_qwk)}</dd><dt>Test AUC</dt><dd>${fmt.n(r.test_auc)}</dd></dl>
        <h4 class="mt16">Hyper-parameters</h4><pre class="rules" style="max-height:160px">${esc(r.params ? JSON.stringify(r.params, null, 2) : "-")}</pre></div>
      <div><h4>Experiment history</h4>${r.runs.length ? `<div class="list mt8">${r.runs.slice().reverse().map((x) => `<div class="list-item"><div class="list-ico purple">${icon("flask")}</div><div class="list-main"><b>${esc(x.stage)} · ${esc(x.variant)}</b><span>${esc(x.fold || "")} · F1 ${fmt.n(x.f1)} · QWK ${fmt.n(x.qwk)}</span></div><div class="list-time">${fmt.day(x.timestamp)}</div></div>`).join("")}</div>` : '<p class="dim small mt8">No logged runs for this model (its predictions were produced inside another stage).</p>'}</div></div>`;
    const b = $("#d-act"); if (b) b.addEventListener("click", () => activate(r.model, b));
  }

  async function activate(model, btn) {
    btn.disabled = true; btn.innerHTML = '<span class="spinner"></span> Activating...';
    try { await api.post("registry/activate", { model }); toast(`${label(model)} is now used for prediction.`, "ok"); await load(); document.dispatchEvent(new Event("klarity:model")); }
    catch (e) { toast(e.message, "err"); btn.disabled = false; btn.textContent = "Use for prediction"; }
  }
  load();
});
