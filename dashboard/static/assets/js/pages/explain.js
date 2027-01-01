K.ready(async () => {
  const { $, $$, api, fmt, esc, icon, plot, label, KL, klBadge, camViewer, regionGrid, regionText, callout } = K;
  const page = $("#page");
  page.innerHTML = `<div class="page-head"><div><h1>Explainability</h1><p>Why the models decide what they do: Grad-CAM heat maps for the CNNs, SHAP and permutation importance for the handcrafted-feature models, and the decision tree's rules.</p></div></div>
    ${callout("info", "Grad-CAM shows where the gradient signal concentrates in the image. It is a useful sanity check (does the model look at the joint?) but it does <b>not</b> prove clinical reasoning.")}
    <div class="card"><div class="card-head"><div><h2>${icon("eye")}Interactive Grad-CAM explorer</h2><p>Pick a KL grade to load locked-test examples, then click one to compute its heat map.</p></div>
      <div class="card-tools"><select class="input" id="cam-model"></select><div class="chips" id="grades">${KL.map((k) => `<button class="chip ${k.g === 2 ? "on" : ""}" data-g="${k.g}">${k.name}</button>`).join("")}</div><button class="btn sm" id="more">${icon("refresh")}More</button></div></div>
      <div class="grid g-1-2"><div><div class="thumbs" id="samples"></div></div><div id="cam-out">${K.empty("Choose an example", "", "eye")}</div></div></div>
    <div class="card"><div class="card-head"><div><h2>${icon("grid")}Explainability results per KL grade</h2><p>Grad-CAM grids saved by the explain stage for each CNN.</p></div><div class="seg" id="grid-sel"></div></div><div id="grid-img"></div></div>
    <div class="grid g2">
      <div class="card"><div class="card-head"><div><h2>${icon("sliders")}SHAP — XGBoost</h2><p>Mean |SHAP| per feature group and top individual features.</p></div><div class="seg" id="shap-mode"><button class="on" data-m="g">Groups</button><button data-m="f">Top features</button></div></div><div id="shap" class="plot"></div></div>
      <div class="card"><div class="card-head"><div><h2>${icon("target")}Permutation importance — Softmax (L1)</h2><p>Drop in macro-F1 when a whole feature group is shuffled.</p></div></div><div id="perm" class="plot"></div></div>
    </div>
    <div class="grid g2">
      <div class="card"><div class="card-head"><div><h2>${icon("book")}Feature groups</h2></div></div><div id="groups"></div></div>
      <div class="card"><div class="card-head"><div><h2>${icon("layers")}Random-forest importance & softmax coefficients</h2></div></div><div id="rf" class="plot sm"></div><div id="coef" class="mt12"></div></div>
    </div>
    <div class="card"><div class="card-head"><div><h2>${icon("file")}Decision tree rules</h2><p>The pruned tree's top decision rules (from Task B).</p></div></div><div class="grid g2"><pre class="rules" id="rules"></pre><div id="tree-img"></div></div></div>
    <div class="card"><div class="card-head"><div><h2>${icon("images")}Model behaviour figures</h2><p>Saved by the behaviour stage.</p></div></div><div class="grid g2" id="figs"></div></div>`;

  let d, reg;
  try { [d, reg] = await Promise.all([api.get("explain"), api.get("registry")]); } catch (e) { page.insertAdjacentHTML("beforeend", K.errorBox(e.message)); return; }
  const cnns = reg.models.filter((m) => m.kind === "cnn" && (m.bundle || m.deployable));
  $("#cam-model").innerHTML = cnns.map((m) => `<option value="${m.model}" ${m.model === "M8_resnet18" ? "selected" : ""}>${esc(label(m.model))}</option>`).join("");

  let grade = 2;
  const loadSamples = async () => {
    $("#samples").innerHTML = K.loading();
    try {
      const s = await api.get(`explain/samples?grade=${grade}&n=9`);
      $("#samples").innerHTML = s.items.map((it) => `<div class="thumb" data-i="${it.idx}"><img src="${it.thumb}" alt="">${klBadge(it.grade)}<div class="cap">${esc(it.key)}</div></div>`).join("");
      $$("#samples .thumb").forEach((t) => t.addEventListener("click", () => { $$("#samples .thumb").forEach((x) => x.classList.remove("on")); t.classList.add("on"); cam(+t.dataset.i); }));
    } catch (e) { $("#samples").innerHTML = K.errorBox(e.message); }
  };
  async function cam(idx) {
    $("#cam-out").innerHTML = K.loading("Computing Grad-CAM...");
    let r;
    try { r = await api.get(`explain/cam?part=test&idx=${idx}&model=${$("#cam-model").value}`); } catch (e) { $("#cam-out").innerHTML = K.errorBox(e.message); return; }
    const ok = r.grade_pred === r.grade_true;
    $("#cam-out").innerHTML = `<div class="grid g2"><div id="cv"></div><div class="stack"><div class="row">${klBadge(r.grade_pred)} predicted <span class="dim">·</span> expert ${klBadge(r.grade_true)} ${ok ? '<span class="badge green">correct</span>' : '<span class="badge amber">mismatch</span>'}</div>
      <div>${K.probBars(r.proba, { highlight: r.grade_pred })}</div><div><h4>Attention</h4><p class="small muted">Highest in the <b>${esc(regionText(r.regions))}</b> region.</p>${regionGrid(r.regions)}</div>
      <div class="tiny dim">${esc(r.key)} · ${esc(label(r.model))}</div></div></div>`;
    camViewer($("#cv"), { image: r.image, heat: r.heat });
  }
  $$("#grades .chip").forEach((c) => c.addEventListener("click", () => { $$("#grades .chip").forEach((x) => x.classList.remove("on")); c.classList.add("on"); grade = +c.dataset.g; loadSamples(); }));
  $("#more").addEventListener("click", loadSamples);
  loadSamples();

  // saved grids
  if (d.gradcam_grids.length) {
    $("#grid-sel").innerHTML = d.gradcam_grids.map((g, i) => `<button class="${i === d.gradcam_grids.length - 1 ? "on" : ""}" data-s="${g.src}">${esc(label(g.model))}</button>`).join("");
    const showG = (src) => ($("#grid-img").innerHTML = `<div class="img-frame"><img src="${src}" alt="Grad-CAM grid"></div>`);
    $$("#grid-sel button").forEach((b) => b.addEventListener("click", () => { $$("#grid-sel button").forEach((x) => x.classList.remove("on")); b.classList.add("on"); showG(b.dataset.s); }));
    showG(d.gradcam_grids[d.gradcam_grids.length - 1].src);
  } else $("#grid-img").innerHTML = K.empty("No Grad-CAM grids saved", "Run knee-ccp --stage explain");

  const gname = (g) => (d.feature_groups[g] ? `${g.toUpperCase()}` : g);
  const drawShap = (m) => {
    if (m === "g") {
      const s = d.shap_groups.slice().sort((a, b) => a.value - b.value);
      plot("#shap", [{ type: "bar", orientation: "h", y: s.map((x) => gname(x.group)), x: s.map((x) => x.value), marker: { color: "#13D5E8" }, text: s.map((x) => x.value.toFixed(2)), textposition: "outside", cliponaxis: false, customdata: s.map((x) => d.feature_groups[x.group] || ""), hovertemplate: "%{y}: %{x:.3f}<br>%{customdata}<extra></extra>" }], { xaxis: { title: "Mean |SHAP| (summed over the group)" }, height: 320, margin: { t: 6, r: 40 } });
    } else {
      const s = d.shap_top.slice(0, 20).reverse();
      plot("#shap", [{ type: "bar", orientation: "h", y: s.map((x) => x.feature), x: s.map((x) => x.value), marker: { color: "#8B5CF6" }, hovertemplate: "%{y}: %{x:.4f}<extra></extra>" }], { xaxis: { title: "Mean |SHAP|" }, height: 420, margin: { t: 6 } });
    }
  };
  $$("#shap-mode button").forEach((b) => b.addEventListener("click", () => { $$("#shap-mode button").forEach((x) => x.classList.remove("on")); b.classList.add("on"); drawShap(b.dataset.m); }));
  if (d.shap_groups.length) drawShap("g"); else $("#shap").innerHTML = K.empty("No SHAP results saved");
  const pm = d.permutation.slice().sort((a, b) => a.f1_drop_mean - b.f1_drop_mean);
  if (pm.length) plot("#perm", [{ type: "bar", orientation: "h", y: pm.map((x) => gname(x.group)), x: pm.map((x) => x.f1_drop_mean), error_x: { type: "data", array: pm.map((x) => x.f1_drop_sd), color: "#A9BBD3" }, marker: { color: "#F59E0B" }, customdata: pm.map((x) => d.feature_groups[x.group] || ""), hovertemplate: "%{y}: −%{x:.3f} F1<br>%{customdata}<extra></extra>" }], { xaxis: { title: "Drop in macro-F1 when shuffled" }, height: 320, margin: { t: 6 } });
  $("#groups").innerHTML = `<div class="list">${Object.entries(d.feature_groups).map(([g, txt]) => `<div class="list-item"><div class="list-ico">${icon("tags")}</div><div class="list-main"><b>${g.toUpperCase()}</b><span style="white-space:normal">${esc(txt)}</span></div></div>`).join("")}</div>
    <div class="mt12">${callout("info", "<b>Finding.</b> HOG (edge / shape) features carry almost all the signal for the handcrafted models: shuffling them costs about 0.25 F1, every other group less than 0.02. The joint-space profile contributes the strongest single features in XGBoost.")}</div>`;
  const rf = d.rf_groups.map((r) => ({ g: r.name, v: r.importance })).sort((a, b) => a.v - b.v);
  if (rf.length) plot("#rf", [{ type: "bar", orientation: "h", y: rf.map((x) => gname(x.g)), x: rf.map((x) => x.v), marker: { color: "#22C55E" }, hovertemplate: "%{y}: %{x:.3f}<extra></extra>" }], { xaxis: { title: "Random-forest importance (share)", tickformat: ".0%" }, height: 240, margin: { t: 6 } });
  const co = d.softmax_coefficients;
  $("#coef").innerHTML = co.length ? `<h4>Largest softmax coefficients per grade</h4><div class="table-wrap" style="max-height:220px"><table class="tbl"><thead><tr><th>Grade</th><th>Feature</th><th class="num">Coefficient</th></tr></thead><tbody>${co.map((r) => `<tr><td>${esc(r.class)}</td><td class="mono">${esc(r.feature)}</td><td class="num" style="color:${r.coef > 0 ? "#86EFAC" : "#FCA5A5"}">${fmt.n(r.coef)}</td></tr>`).join("")}</tbody></table></div>` : "";
  $("#rules").textContent = d.tree_rules || "No rules saved.";
  $("#tree-img").innerHTML = d.figures["taskB/decision_tree"] ? `<div class="img-frame"><img src="${d.figures["taskB/decision_tree"]}" alt="decision tree"></div>` : "";
  const figTitles = { "taskB/learning_curves": "Learning curves", "taskB/validation_curves": "Validation curves", "taskB/decision_boundaries_pca2d": "Decision boundaries (PCA 2-D)", "taskB/knn_curse_of_dimensionality": "KNN and the curse of dimensionality", "explain/shap_top20_M6_xgboost": "SHAP summary (XGBoost)" };
  $("#figs").innerHTML = Object.entries(figTitles).filter(([k]) => d.figures[k]).map(([k, t]) => `<div><h4 class="muted">${t}</h4><div class="img-frame mt8"><img loading="lazy" src="${d.figures[k]}" alt="${t}"></div></div>`).join("");
});
