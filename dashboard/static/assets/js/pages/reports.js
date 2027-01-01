K.ready(async () => {
  const { $, $$, api, fmt, esc, icon, label, KL, klBadge, callout } = K;
  const page = $("#page");
  const params = new URLSearchParams(location.search);
  const TYPES = { summary: "Project summary", models: "Model comparison report", fewlabels: "Few-labels study report (P2)", prediction: "Prediction report" };
  page.innerHTML = `<div class="page-head no-print"><div><h1>Reports & analytics</h1><p>Generate printable reports from the saved results and export experiment data. <b>Download PDF</b> opens your browser's print dialog — choose <i>Save as PDF</i>.</p></div></div>
    <div class="grid g-1-2 no-print">
      <div class="card"><div class="card-head"><div><h2>${icon("file")}Report builder</h2></div></div>
        <div class="stack"><label class="field">Report type<select class="input" id="type">${Object.entries(TYPES).map(([k, v]) => `<option value="${k}">${v}</option>`).join("")}</select></label>
        <label class="field">Prepared by (optional)<input class="input" id="author" placeholder="e.g. your group name" value="${esc(K.store.get("reportAuthor", ""))}"></label>
        <label class="row small"><input type="checkbox" id="incl-fig" checked> Include saved figures</label>
        <div class="row"><button class="btn primary" id="pdf">${icon("printer")}Download PDF</button><button class="btn" id="regen">${icon("refresh")}Regenerate</button></div></div></div>
      <div class="card"><div class="card-head"><div><h2>${icon("download")}CSV & data exports</h2><p>Raw numbers for your report, spreadsheets or LaTeX.</p></div></div>
        <div class="tiles">
          <a class="tile" href="/api/export/benchmark.csv">${icon("trophy")}<div><b>Benchmark (all models)</b><span>CV, test & external metrics</span></div></a>
          <a class="tile" href="/api/export/experiments.csv">${icon("flask")}<div><b>Experiment log</b><span>every training run</span></div></a>
          <a class="tile" href="/api/export/fewlabels.csv">${icon("tags")}<div><b>Few-labels results</b><span>P2 label-efficiency study</span></div></a>
          <a class="tile" href="/api/export/registry.csv">${icon("cube")}<div><b>Model registry</b><span>status, versions, metrics</span></div></a>
          <a class="tile" href="/api/export/inferences.csv">${icon("monitor")}<div><b>Inference log</b><span>all predictions made here</span></div></a>
          <a class="tile" href="/api/export/stats_pvalues.csv">${icon("activity")}<div><b>McNemar p-values</b><span>pairwise significance</span></div></a>
          <a class="tile" href="/files/taskD/benchmark_table.tex?download=1">${icon("file")}<div><b>LaTeX benchmark table</b><span>for the IEEE report</span></div></a>
          <a class="tile" href="/files/p1/p1_summary.md?download=1">${icon("book")}<div><b>P1 summary (Markdown)</b><span>auto-generated analysis</span></div></a>
        </div></div>
    </div>
    <div id="paper-wrap">${K.loading("Building report...")}</div>`;
  if (TYPES[params.get("type")]) $("#type").value = params.get("type");
  $("#author").addEventListener("input", (e) => K.store.set("reportAuthor", e.target.value));

  let cache = {};
  const get = async (k) => (cache[k] = cache[k] || (await api.get(k)));
  const T = (rows, cols) => `<table><thead><tr>${cols.map((c) => `<th class="${c.num ? "num" : ""}">${c.label}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${cols.map((c) => `<td class="${c.num ? "num" : ""}">${c.f ? c.f(r) : esc(r[c.key] ?? "-")}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  const head = (title) => `<div class="rp-head"><div><div class="rp-brand">KL<b>arity</b></div><div style="font-size:12px;color:#5B6B80">Knee OA KL-grading research dashboard · CS446 CCP (P2)</div></div>
    <div class="rp-meta">${esc(title)}<br>Generated ${new Date().toLocaleString()}${$("#author").value ? `<br>Prepared by ${esc($("#author").value)}` : ""}</div></div>`;
  const disc = `<div class="rp-disc"><b>Disclaimer.</b> KLarity is an academic research prototype for the CS446 Machine Learning CCP. It is not a medical device and must not be used for clinical decisions. All results require professional clinical interpretation.</div>`;
  const figs = () => $("#incl-fig").checked;

  const BUILD = {
    async summary() {
      const o = await get("overview"), b = await get("benchmark"), fl = await get("fewlabels"), rs = await get("research");
      const k = o.kpis;
      const top = b.rows.filter((r) => r.cv_f1_macro_mean !== null).slice(0, 10);
      return `${head(TYPES.summary)}<h1>Project summary</h1>
        <p>Problem P2 asks how well Kellgren–Lawrence (KL) osteoarthritis grades can be predicted from knee radiographs when only a fraction of the training images are labelled. Models were trained on the K3 dataset with subject-level splits, selected by 5-fold cross-validation, and evaluated once on a locked test set and on the external K4 dataset.</p>
        <div class="rp-kpis"><div class="rp-kpi"><span>Images</span><b>${fmt.int(k.images_total)}</b></div><div class="rp-kpi"><span>Models trained</span><b>${k.models}</b></div><div class="rp-kpi"><span>Experiments</span><b>${fmt.int(k.experiments)}</b></div><div class="rp-kpi"><span>Best test accuracy</span><b>${fmt.pct(k.best_test_accuracy)}</b></div></div>
        <h2>Top models (ranked by cross-validated macro-F1)</h2>${T(top, [{ label: "#", num: true, f: (r) => r.rank_cv }, { label: "Model", f: (r) => esc(label(r.model)) }, { label: "Family", f: (r) => esc(r.family) }, { label: "CV F1", num: true, f: (r) => fmt.n(r.cv_f1_macro_mean) }, { label: "Test acc.", num: true, f: (r) => fmt.n(r.test_accuracy) }, { label: "Test F1", num: true, f: (r) => fmt.n(r.test_f1_macro) }, { label: "QWK", num: true, f: (r) => fmt.n(r.test_qwk) }, { label: "AUC", num: true, f: (r) => fmt.n(r.test_roc_auc_ovr) }])}
        <h2>Few-labels study (P2)</h2>${fewTable(fl)}
        <h2>Additional P1 findings</h2><ul>
          <li>Deep features beat handcrafted features: best CNN route test F1 ${fmt.n(Math.max(...rs.handcrafted_vs_deep.map((r) => r.test_f1_macro)))} vs ${fmt.n(Math.min(...rs.handcrafted_vs_deep.map((r) => r.test_f1_macro)))} (McNemar p &lt; 0.001).</li>
          <li>KL-1 is the hardest grade (recall ${rs.kl1_kl2.map((r) => fmt.pct(r["KL1 recall"], 0)).join(", ")} across models); most errors are between adjacent grades.</li>
          <li>As a yes/no OA (KL ≥ 2) detector the best model reaches AUC ${fmt.n(Math.max(...rs.binary_oa.map((r) => r["OA AUC"])))}.</li>
          <li>Ordinal treatment helped the SVR and the custom CNN (CORAL) but not the linear model, and CORAL failed to train well on the pretrained ResNet18 (test F1 0.19).</li></ul>
        <h2>Limitations</h2><ul><li>Performance drops strongly on the external K4 dataset (dataset shift).</li><li>No sex/age metadata is available, so fairness by subgroup could not be assessed.</li><li>Grad-CAM heat maps show model attention, not clinical reasoning.</li></ul>
        ${figs() ? `<div class="rp-block"><h3>Few-labels curves</h3><img src="/files/taskP2/label_efficiency_curves.png" alt=""></div>` : ""}${disc}`;
    },
    async models() {
      const b = await get("benchmark"), s = await get("stats");
      const rows = b.rows;
      const fr = s.statistics.friedman || {};
      return `${head(TYPES.models)}<h1>Model comparison report</h1><p>${rows.length} models. Selection rule: cross-validated macro-F1 (5 outer folds, nested search). Test = locked K3 test set (1,656 images); external = K4 (1,449 images).</p>
        <h2>Benchmark</h2>${T(rows, [{ label: "#", num: true, f: (r) => r.rank_cv }, { label: "Model", f: (r) => esc(label(r.model)) }, { label: "CV F1", num: true, f: (r) => fmt.n(r.cv_f1_macro_mean) }, { label: "Acc.", num: true, f: (r) => fmt.n(r.test_accuracy) }, { label: "Prec.", num: true, f: (r) => fmt.n(r.test_precision_macro) }, { label: "Rec.", num: true, f: (r) => fmt.n(r.test_recall_macro) }, { label: "F1", num: true, f: (r) => fmt.n(r.test_f1_macro) }, { label: "AUC", num: true, f: (r) => fmt.n(r.test_roc_auc_ovr) }, { label: "QWK", num: true, f: (r) => fmt.n(r.test_qwk) }, { label: "Ext F1", num: true, f: (r) => fmt.n(r.ext_f1_macro) }])}
        <h2>Statistical tests</h2><p>Friedman test over the ${fr.k} best-per-family models: χ² = ${fmt.n(fr.chi2, 2)}, p = ${fmt.p(fr.p_value)}; Nemenyi critical difference = ${fmt.n(fr.cd, 2)} ranks.</p>
        ${T(s.statistics.five_by_two_cv || [], [{ label: "Model A", f: (r) => esc(label(r.model_a)) }, { label: "Model B", f: (r) => esc(label(r.model_b)) }, { label: "Error-rate diff", num: true, f: (r) => fmt.n(r.mean_diff) }, { label: "t", num: true, f: (r) => fmt.n(r.t, 2) }, { label: "p (5×2-cv)", num: true, f: (r) => fmt.p(r.p_value) }])}
        ${figs() && s.figures.critical_difference_diagram ? `<div class="rp-block"><h3>Critical-difference diagram</h3><img src="${s.figures.critical_difference_diagram}" alt=""></div>` : ""}
        <h2>External validation (K4)</h2>${T(s.external || [], [{ label: "Model", f: (r) => esc(label(r.model)) }, { label: "Test F1", num: true, f: (r) => fmt.n(r.test_f1_macro) }, { label: "K4 F1", num: true, f: (r) => fmt.n(r.ext_f1_macro) }, { label: "K4 acc.", num: true, f: (r) => fmt.n(r.ext_accuracy) }, { label: "Acc. drop", num: true, f: (r) => fmt.n(r.drop_accuracy) }])}
        ${figs() ? `<div class="rp-block"><h3>Confusion matrices (top models, test set)</h3><div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px">${["M9_resnet18_emb_svm", "M8_resnet18", "M1_softmax_l1"].map((m) => `<img src="/files/taskD/confusion_${m}.png" alt="" onerror="this.remove()">`).join("")}</div></div>
          <div class="rp-block"><h3>ROC / PR curves</h3><img src="/files/taskD/roc_pr_top_models.png" alt="" onerror="this.remove()"></div>` : ""}${disc}`;
    },
    async fewlabels() {
      const fl = await get("fewlabels");
      return `${head(TYPES.fewlabels)}<h1>Few-labels study (P2)</h1><p>Each method was trained with 5%, 10%, 25% and 100% of the training labels (3 stratified repeats below 100%). Scores are quadratic weighted kappa (QWK) on the locked test set, mean over repeats.</p>
        ${fewTable(fl)}${figs() && fl.figure ? `<div class="rp-block"><img src="${fl.figure}" alt=""></div>` : ""}
        <h2>Answer to the research question</h2><p>The pretrained CNN (ResNet18) degrades least as labels shrink and stays ahead of every classical method at every fraction. Pseudo-labelling adds a small, consistent gain at the lowest label fractions. Graph-based label spreading performs worst, consistent with the weak results of nearest-neighbour methods on the handcrafted features.</p>${disc}`;
    },
    async prediction() {
      const p = K.session.get("lastPrediction", null);
      if (!p) return `${head(TYPES.prediction)}${callout("info", 'No prediction in this browser session yet. Make one on the <a href="predict.html">Prediction</a> page, then click <b>PDF report</b>.')}`;
      const k = KL[p.grade];
      return `${head(TYPES.prediction)}<h1>Prediction report</h1>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;align-items:start"><div><img src="${p.overlay || p.image}" alt="" style="border-radius:8px;border:1px solid #D5DEEA"><div style="font-size:11px;color:#5B6B80">${p.overlay ? "Grad-CAM overlay (model attention, not clinical reasoning)" : "Model input"}</div></div>
        <div><h2 style="margin-top:0">Predicted grade: KL${p.grade} — ${k.title}</h2><p>${k.desc}</p>
        <table><tbody><tr><td>File</td><td>${esc(p.file)}</td></tr><tr><td>Model</td><td>${esc(p.model_label)}</td></tr><tr><td>Confidence</td><td>${fmt.pct(p.confidence)}${p.uncertain ? " (uncertain)" : p.borderline ? " (borderline)" : ""}</td></tr>
        ${p.expert_grade ? `<tr><td>Expert grade</td><td>${esc(p.expert_grade)}</td></tr>` : ""}<tr><td>Time</td><td>${fmt.date(p.timestamp)}</td></tr><tr><td>Log ID</td><td>${esc(p.id)}</td></tr></tbody></table></div></div>
        <h2>Probability distribution</h2>${T(KL.map((x) => ({ g: x.g, name: x.name, title: x.title, p: p.proba[x.g] })), [{ label: "Grade", f: (r) => r.name }, { label: "Meaning", f: (r) => r.title }, { label: "Probability", num: true, f: (r) => fmt.pct(r.p) }])}
        ${p.attention_regions ? `<p>Highest model attention: ${esc(p.attention_regions.join(", "))}.</p>` : ""}${disc}`;
    },
  };
  function fewTable(fl) {
    const rows = fl.rows || [];
    const fr = [...new Set(rows.map((r) => r.fraction))].sort((a, b) => a - b);
    const ms = [...new Set(rows.map((r) => r.method))];
    const mean = (m, f) => { const v = rows.filter((r) => r.method === m && r.fraction === f).map((r) => r.qwk); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };
    return `<table><thead><tr><th>Method</th>${fr.map((f) => `<th class="num">${f * 100}%</th>`).join("")}</tr></thead><tbody>${ms.map((m) => `<tr><td>${esc(m.replace(/_/g, " "))}</td>${fr.map((f) => `<td class="num">${fmt.n(mean(m, f))}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  }
  async function build() {
    $("#paper-wrap").innerHTML = K.loading("Building report...");
    try { $("#paper-wrap").innerHTML = `<div class="report-paper">${await BUILD[$("#type").value]()}</div>`; }
    catch (e) { $("#paper-wrap").innerHTML = K.errorBox(e.message); }
  }
  $("#type").addEventListener("input", build);
  $("#incl-fig").addEventListener("change", build);
  $("#regen").addEventListener("click", () => { cache = {}; build(); });
  $("#pdf").addEventListener("click", async () => {
    const imgs = $$("#paper-wrap img");
    await Promise.all(imgs.map((im) => (im.complete ? 1 : new Promise((r) => { im.onload = im.onerror = r; }))));
    document.title = `KLarity - ${TYPES[$("#type").value]}`;
    window.print();
  });
  build();
});
