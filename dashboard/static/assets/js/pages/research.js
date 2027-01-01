K.ready(async () => {
  const { $, $$, api, fmt, esc, icon, plot, label, callout, klBadge } = K;
  const page = $("#page");
  page.innerHTML = `<div class="page-head"><div><h1>Additional P1 research analysis</h1><p>P2 builds on P1 (same images, grades and splits). These analyses answer P1's questions using the models already trained: handcrafted vs deep features, ordinal vs nominal grading, the KL-1/KL-2 confusion, and the yes/no OA view. All numbers are on the locked test set.</p></div></div>
    <div class="card"><div class="tabs" id="tabs"><button class="on" data-t="hvd">Handcrafted vs deep</button><button data-t="ovn">Ordinal vs nominal</button><button data-t="kl">KL-1 / KL-2 confusion</button><button data-t="bin">Yes/No OA</button><button data-t="md">Full summary</button></div><div id="tb">${K.loading()}</div></div>`;
  let d;
  try { d = await api.get("research"); } catch (e) { $("#tb").innerHTML = K.errorBox(e.message); return; }
  const routes = d.handcrafted_vs_deep;
  const routeShort = (s) => ({ "Handcrafted features + classical": "Handcrafted + classical", "Handcrafted features + MLP": "Handcrafted + MLP", "End-to-end CNN": "End-to-end CNN", "CNN embeddings + classical": "CNN features + classical" })[String(s).replace(/ \(M-[^)]*\)/, "")] || String(s).replace(/ \(M-[^)]*\)/, "");
  // McNemar file: new format has route_a/route_b; older files lost route_b (overwritten by a count) -> infer it from pair order
  const routeNames = routes.map((r) => r.route);
  const pairs = [];
  routeNames.forEach((a, i) => routeNames.slice(i + 1).forEach((b) => pairs.push([a, b])));
  const tests = (Array.isArray(d.handcrafted_vs_deep_mcnemar) ? d.handcrafted_vs_deep_mcnemar : []).map((t, i) => ({
    a: t.route_a || t.a, b: t.route_b || (pairs[i] ? pairs[i][1] : "?"), p: t.p_value, nab: t.a_right_b_wrong ?? null, nba: t.a_wrong_b_right ?? t.c ?? null, method: t.method }));

  const TABS = {
    hvd() {
      $("#tb").innerHTML = `<div class="grid g2"><div><h3>Best model per route</h3><div id="hvd-plot" class="plot"></div></div>
        <div><h3>Accuracy vs cost</h3><div class="table-wrap"><table class="tbl"><thead><tr><th>Route</th><th>Best model (CV F1)</th><th class="num">Test F1</th><th class="num">QWK</th><th class="num">Mean grade error</th><th class="num">ms/img</th></tr></thead><tbody>
        ${routes.map((r) => `<tr><td>${esc(routeShort(r.route))}</td><td><b>${esc(label(r["best_model (by CV F1)"]))}</b></td><td class="num">${fmt.n(r.test_f1_macro)}</td><td class="num">${fmt.n(r.test_qwk)}</td><td class="num">${fmt.n(r.test_mae_grade)}</td><td class="num">${r.infer_ms ? fmt.n(r.infer_ms, 2) : "-"}</td></tr>`).join("")}</tbody></table></div>
        <h3 class="mt16">McNemar tests between routes</h3><div class="table-wrap"><table class="tbl"><thead><tr><th>Route A</th><th>Route B</th><th class="num">p-value</th><th>Verdict</th></tr></thead><tbody>
        ${tests.map((t) => `<tr><td>${esc(routeShort(t.a))}</td><td>${esc(routeShort(t.b))}</td><td class="num">${fmt.p(t.p)}</td><td>${t.p < 0.05 ? '<span class="badge green">significant</span>' : '<span class="badge">no difference</span>'}</td></tr>`).join("")}</tbody></table></div></div></div>
        <div class="mt16">${callout("info", "<b>Finding.</b> Deep features (end-to-end CNN or CNN embeddings + a classical head) clearly beat handcrafted HOG/LBP/GLCM/joint-space features, and the difference is highly significant. Handcrafted features with a classical model vs with an MLP are statistically tied — the features, not the classifier, are the bottleneck.")}</div>`;
      plot("#hvd-plot", ["test_f1_macro", "test_qwk", "test_accuracy"].map((m, i) => ({ type: "bar", name: { test_f1_macro: "Macro-F1", test_qwk: "QWK", test_accuracy: "Accuracy" }[m], x: routes.map((r) => routeShort(r.route)), y: routes.map((r) => r[m]), marker: { color: K.COLORWAY[i] } })),
        { barmode: "group", yaxis: { range: [0, 1] }, height: 360, margin: { t: 6 } });
    },
    ovn() {
      const o = d.ordinal_vs_nominal;
      const fams = [...new Set(o.map((r) => r.family))];
      $("#tb").innerHTML = `<div class="row"><div class="seg" id="ovn-m"><button data-m="test_qwk" class="on">QWK</button><button data-m="test_f1_macro">Macro-F1</button><button data-m="test_far_error_rate">Far errors (≥2 grades)</button><button data-m="test_mae_grade">Mean grade error</button></div></div>
        <div class="grid g2 mt12"><div id="ovn-plot" class="plot"></div><div class="table-wrap"><table class="tbl"><thead><tr><th>Family</th><th>Treatment</th><th>Model</th><th class="num">QWK</th><th class="num">F1</th><th class="num">Far errors</th></tr></thead><tbody>
        ${o.map((r) => `<tr><td>${esc(r.family)}</td><td><span class="badge ${r.treatment === "ordinal" ? "purple" : "cyan"}">${r.treatment}</span></td><td>${esc(label(r.model))}</td><td class="num">${fmt.n(r.test_qwk)}</td><td class="num">${fmt.n(r.test_f1_macro)}</td><td class="num">${fmt.pct(r.test_far_error_rate)}</td></tr>`).join("")}</tbody></table></div></div>
        <div class="mt16">${callout("info", "<b>Finding — mixed, and honest about it.</b> Treating grades as <i>ordered</i> helped the kernel model (SVR + thresholds: test QWK 0.605 → 0.653, errors of 2+ grades 18.8% → 5.9%) and the custom CNN (CORAL: QWK 0.673 → 0.729), but not the linear model (Frank-Hall: QWK 0.640 → 0.618) and it failed badly with the pretrained ResNet18 under the same staged fine-tuning recipe (QWK 0.787 → 0.518, F1 0.641 → 0.193). Where it helps, ordinal methods make <i>closer</i> mistakes rather than fewer exact hits (F1 often drops). The CORAL head was also unstable — one CV fold collapsed (see Training).")}</div>`;
      const draw = (m) => plot("#ovn-plot", ["nominal", "ordinal"].map((t) => ({ type: "bar", name: t, x: fams, y: fams.map((f) => (o.find((r) => r.family === f && r.treatment === t) || {})[m]), marker: { color: t === "ordinal" ? "#8B5CF6" : "#13D5E8" } })),
        { barmode: "group", height: 340, yaxis: { tickformat: /rate/.test(m) ? ".0%" : "" }, margin: { t: 6 } });
      draw("test_qwk");
      $$("#ovn-m button").forEach((b) => b.addEventListener("click", () => { $$("#ovn-m button").forEach((x) => x.classList.remove("on")); b.classList.add("on"); draw(b.dataset.m); }));
    },
    kl() {
      const k = d.kl1_kl2;
      $("#tb").innerHTML = `<div class="grid g2"><div><h3>Where true KL-1 knees go</h3><div id="kl1" class="plot"></div></div><div><h3>Where true KL-2 knees go</h3><div id="kl2" class="plot"></div></div></div>
        <div class="grid g2 mt12"><div>${callout("warn", "<b>Finding.</b> KL-1 (doubtful) is the hardest grade for every model: only 18–31% of true KL-1 knees are graded KL-1; most go to KL-0 (39–51%) or KL-2 (23–30%). 55–69% of all errors involve KL-1 and 72–81% of errors are between adjacent grades — mirroring the known disagreement between expert readers on KL-1.")}</div>
        <div>${d.figures.kl1_kl2 ? `<div class="img-frame"><img src="${d.figures.kl1_kl2}" alt="KL1/KL2 confusion"></div>` : ""}</div></div>
        <div class="table-wrap mt12"><table class="tbl"><thead><tr><th>Model</th><th class="num">KL1 recall</th><th class="num">KL2 recall</th><th class="num">Errors that are adjacent</th><th class="num">Errors involving KL1</th></tr></thead><tbody>
        ${k.map((r) => `<tr><td>${esc(label(r.model))}</td><td class="num">${fmt.pct(r["KL1 recall"])}</td><td class="num">${fmt.pct(r["KL2 recall"])}</td><td class="num">${fmt.pct(r["share of all errors that are adjacent"])}</td><td class="num">${fmt.pct(r["share of all errors involving KL1"])}</td></tr>`).join("")}</tbody></table></div>`;
      const models = k.map((r) => label(r.model));
      plot("#kl1", [["KL1 -> KL0", "→ KL0", "#22C55E"], ["KL1 recall", "stays KL1 (correct)", "#13D5E8"], ["KL1 -> KL2", "→ KL2", "#8B5CF6"], ["KL1 -> KL3/4", "→ KL3/4", "#EF4444"]].map(([c, n, col]) => ({ type: "bar", orientation: "h", name: n, y: models, x: k.map((r) => r[c]), marker: { color: col }, hovertemplate: `%{y}<br>${n}: %{x:.1%}<extra></extra>` })),
        { barmode: "stack", xaxis: { tickformat: ".0%", range: [0, 1] }, height: 320, margin: { l: 10, t: 6 } });
      plot("#kl2", [["KL2 -> KL0", "→ KL0", "#22C55E"], ["KL2 -> KL1", "→ KL1", "#13D5E8"], ["KL2 recall", "stays KL2 (correct)", "#8B5CF6"], ["KL2 -> KL3", "→ KL3", "#F59E0B"]].map(([c, n, col]) => ({ type: "bar", orientation: "h", name: n, y: models, x: k.map((r) => r[c]), marker: { color: col }, hovertemplate: `%{y}<br>${n}: %{x:.1%}<extra></extra>` })),
        { barmode: "stack", xaxis: { tickformat: ".0%", range: [0, 1] }, height: 320, margin: { l: 10, t: 6 } });
    },
    bin() {
      const b = d.binary_oa;
      $("#tb").innerHTML = `<p class="muted">Collapsing the five grades into a clinical yes/no question: does the knee show radiographic osteoarthritis (KL ≥ 2)?</p>
        <div class="grid g2"><div id="bin-plot" class="plot"></div><div class="table-wrap"><table class="tbl"><thead><tr><th>Model</th><th class="num">Sensitivity</th><th class="num">Specificity</th><th class="num">AUC</th></tr></thead><tbody>
        ${b.map((r) => `<tr><td>${esc(label(r.model))}</td><td class="num">${fmt.pct(r["OA sensitivity (KL>=2)"])}</td><td class="num">${fmt.pct(r["OA specificity"])}</td><td class="num">${fmt.n(r["OA AUC"])}</td></tr>`).join("")}</tbody></table></div></div>
        <div class="mt12">${callout("info", "<b>Finding.</b> As a yes/no OA detector (KL ≥ 2) the models reach AUC 0.85–0.92 and the best (ResNet18 features + SVM) 82% sensitivity at 86% specificity — much stronger than their five-grade macro-F1 (0.47–0.65), because most mistakes are between neighbouring grades.")}</div>`;
      plot("#bin-plot", [["OA sensitivity (KL>=2)", "Sensitivity"], ["OA specificity", "Specificity"], ["OA AUC", "AUC"]].map(([c, n], i) => ({ type: "bar", name: n, x: b.map((r) => label(r.model)), y: b.map((r) => r[c]), marker: { color: K.COLORWAY[i] } })),
        { barmode: "group", yaxis: { range: [0, 1] }, height: 340, margin: { t: 6 } });
    },
    md() { $("#tb").innerHTML = `<div class="md">${K.md(d.summary_md)}</div><div class="tiny dim">Source: artifacts/p1/p1_summary.md</div>`; },
  };
  const show = (t) => { $$("#tabs button").forEach((b) => b.classList.toggle("on", b.dataset.t === t)); TABS[t](); };
  $$("#tabs button").forEach((b) => b.addEventListener("click", () => show(b.dataset.t)));
  show("hvd");
});
