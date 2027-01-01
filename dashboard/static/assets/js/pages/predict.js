K.ready(async () => {
  const { $, $$, api, fmt, esc, icon, KL, klBadge, label, camViewer, probBars, gauge, toast, regionGrid, regionText } = K;
  const page = $("#page");
  page.innerHTML = `
    <div class="page-head"><div><h1>Prediction</h1><p>Upload a cropped, single-knee AP radiograph (or pick one from the locked test set) to get a KL grade, calibrated probabilities and a Grad-CAM attention map.</p></div>
      <div class="row"><label class="field" style="min-width:250px">Inference model<select class="input" id="model-sel"><option>Loading...</option></select></label></div></div>
    <div class="grid g-1-2">
      <div class="stack">
        <div class="card"><div class="card-head"><div><h2>${icon("upload")}Upload X-ray</h2><p>PNG or JPG · processed in memory, not stored.</p></div></div>
          <div class="dropzone" id="drop">${icon("upload")}<h3>Drop an X-ray here</h3><p>or click to browse · cropped single knee, greyscale</p></div></div>
        <div class="card"><div class="card-head"><div><h2>${icon("images")}Sample gallery</h2><p>Locked-test images the models never trained on. The badge is the expert KL grade.</p></div>
          <button class="btn sm ghost" id="shuffle" title="Show different samples">${icon("refresh")}</button></div><div class="thumbs" id="gallery">${K.loading()}</div></div>
        <div class="card" id="summary-card"><div class="card-head"><div><h2>${icon("file")}Prediction summary</h2></div></div><div id="summary">${K.empty("No prediction yet", "Upload an image or choose a sample.", "scan")}</div></div>
      </div>
      <div class="stack" id="results">
        <div class="card"><div class="empty" style="padding:90px 20px">${icon("scan")}<h3>Results appear here</h3><p class="small">Predicted KL grade, confidence gauge, probability distribution and Grad-CAM heat map.</p></div></div>
      </div>
    </div>
    <div class="card"><div class="card-head"><div><h2>${icon("book")}What the KL grades mean</h2><p>Kellgren–Lawrence radiographic grading of knee osteoarthritis.</p></div></div><div class="grid g-5-cols" id="kl-guide"></div></div>`;
  $("#kl-guide").style.gridTemplateColumns = "repeat(auto-fit,minmax(190px,1fr))";

  const drawGuide = (pred) => {
    $("#kl-guide").innerHTML = KL.map((k) => `<div class="card flat" style="padding:14px;${pred === k.g ? `border-color:${k.color};box-shadow:0 0 0 1px ${k.color} inset` : ""}">
      <div class="row between">${klBadge(k.g)}<b>${k.title}</b></div><p class="small muted mt8">${k.desc}</p>
      <ul class="small dim" style="padding-left:16px;margin:6px 0">${k.features.map((f) => `<li>${f}</li>`).join("")}</ul>
      ${pred === k.g ? `<span class="badge cyan">Predicted grade</span>` : ""}</div>`).join("");
  };
  drawGuide(null);

  // models
  let REG = null;
  try {
    REG = await api.get("registry");
    const usable = REG.models.filter((m) => m.bundle || m.deployable);
    $("#model-sel").innerHTML = usable.map((m) => `<option value="${m.model}" ${m.active ? "selected" : ""}>${esc(label(m.model))}${m.active ? " (active)" : m.bundle ? "" : " — will be packaged"}${m.best ? " ★" : ""}</option>`).join("");
  } catch (e) { $("#model-sel").innerHTML = `<option>${esc(e.message)}</option>`; }

  // gallery
  let GAL = [];
  const drawGallery = async (shuffle) => {
    if (!GAL.length) { try { GAL = (await api.get("gallery")).items; } catch (e) { $("#gallery").innerHTML = K.errorBox(e.message); return; } }
    let items = GAL;
    if (shuffle) {
      const per = {};
      try {
        for (let g = 0; g < 5; g++) {
          const r = await api.get(`samples?part=test&grade=${g}&size=200`);
          per[g] = r.items.sort(() => Math.random() - 0.5).slice(0, 3);
        }
        items = Object.values(per).flat();
      } catch (e) { /* keep default */ }
    }
    $("#gallery").innerHTML = items.map((it) => `<div class="thumb" data-part="${it.part}" data-idx="${it.idx}" title="${esc(it.key)} — expert grade ${it.label}"><img loading="lazy" src="${it.thumb}" alt="">${klBadge(it.grade)}<div class="cap">${esc(it.key)}</div></div>`).join("");
    $$("#gallery .thumb").forEach((t) => t.addEventListener("click", () => {
      $$("#gallery .thumb").forEach((x) => x.classList.remove("on")); t.classList.add("on");
      run({ ref: { part: t.dataset.part, idx: +t.dataset.idx } });
    }));
  };
  drawGallery(false);
  $("#shuffle").addEventListener("click", () => drawGallery(true));

  K.dropzone($("#drop"), { onFiles: async (files) => run({ file: files[0] }) });

  async function ensureModel() {
    const sel = $("#model-sel").value;
    const m = REG && REG.models.find((x) => x.model === sel);
    if (m && !m.active) {
      await api.post("registry/activate", { model: sel });
      REG = await api.get("registry");
      toast(`${label(sel)} is now the active model.`, "ok");
    }
    return sel;
  }

  async function run({ file, ref }) {
    $("#results").innerHTML = `<div class="card">${K.loading("Running the model and computing Grad-CAM...")}</div>`;
    let res;
    try {
      const model = await ensureModel();
      if (file) {
        const dataUrl = await K.fileToDataURL(file);
        res = await api.post("predict", { image: dataUrl, filename: file.name, source: "single", model });
      } else {
        res = await api.post("predict/ref", { ...ref, source: "gallery", model });
      }
    } catch (e) { $("#results").innerHTML = `<div class="card">${K.errorBox(e.message)}</div>`; return; }
    if (!res.ok) {
      $("#results").innerHTML = `<div class="card">${K.callout("err", `<b>Out of scope — no prediction made.</b><ul style="margin:6px 0 0;padding-left:18px">${(res.problems || []).map((p) => `<li>${esc(p)}</li>`).join("")}</ul><div class="small mt8">KLarity only grades cropped, single-knee, greyscale AP radiographs.</div>`)}</div>`;
      return;
    }
    render(res);
  }

  function render(r) {
    const k = KL[r.grade];
    const sorted = r.proba.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
    const runner = sorted[1];
    const uncertain = r.confidence < 0.4;
    const borderline = !uncertain && sorted[0][0] - runner[0] < 0.12;
    const truth = r.true_grade !== undefined && r.true_grade !== null;
    $("#results").innerHTML = `
      <div class="card glow"><div class="grid g2" style="align-items:center">
        <div class="grade-hero"><div class="grade-big" style="background:${k.color};${r.grade === 2 || r.grade === 4 ? "color:#fff" : ""}">KL${r.grade}</div>
          <div><div class="dim small">Predicted Kellgren–Lawrence grade</div><h1 style="font-size:26px">${k.title} <span class="muted" style="font-weight:500;font-size:16px">(KL${r.grade})</span></h1>
          <p class="muted small mt8" style="max-width:420px">${k.desc}</p>
          <div class="row mt8">${truth ? (r.true_grade === r.grade ? `<span class="badge green">${icon("check")} matches expert grade KL${r.true_grade}</span>` : `<span class="badge amber">expert grade: KL${r.true_grade}</span>`) : ""}
          ${uncertain ? `<span class="badge amber">${icon("alert")} uncertain</span>` : borderline ? `<span class="badge amber">borderline KL${sorted[0][1]} / KL${runner[1]}</span>` : `<span class="badge green">clear call</span>`}</div></div></div>
        <div><div id="gauge"></div><div class="center small dim" style="margin-top:-8px">Calibrated confidence · ${uncertain ? "below 40% — treat as <b>no confident grade</b>" : "temperature-scaled on out-of-fold predictions"}</div></div>
      </div></div>
      <div class="grid g2">
        <div class="card"><div class="card-head"><div><h2>${icon("eye")}X-ray & Grad-CAM</h2><p>${esc(r.filename)} · model input (224 × 224, preprocessed)</p></div></div><div id="viewer"></div></div>
        <div class="stack">
          <div class="card"><div class="card-head"><div><h2>${icon("sliders")}Probability distribution</h2><p>All five KL grades.</p></div></div><div id="probs">${probBars(r.proba, { highlight: r.grade })}</div><div id="prob-plot" class="plot sm"></div></div>
          ${r.cam_regions ? `<div class="card"><div class="card-head"><div><h2>${icon("target")}Where the model looked</h2><p>Highest attention: <b>${esc(regionText(r.cam_regions))}</b>.</p></div></div>${regionGrid(r.cam_regions)}</div>` : ""}
        </div>
      </div>`;
    gauge($("#gauge"), r.confidence);
    camViewer($("#viewer"), { image: r.image, heat: r.heat, note: r.kind === "classical" ? "This classical model uses handcrafted features (HOG, LBP, joint-space profile), so it has no Grad-CAM. Switch to a CNN for heat maps." : "" });
    K.plot("#prob-plot", [{ type: "bar", x: KL.map((x) => x.name), y: r.proba, marker: { color: K.KL_COLORS }, text: r.proba.map((p) => (p * 100).toFixed(1) + "%"), textposition: "outside", hovertemplate: "%{x}: %{y:.3f}<extra></extra>", cliponaxis: false }],
      { yaxis: { range: [0, 1.08], tickformat: ".0%" }, height: 230, margin: { t: 14, b: 30 } });
    drawGuide(r.grade);

    // summary + downloads
    const summary = { id: r.id, timestamp: r.ts, file: r.filename, model: r.model, model_label: label(r.model), predicted_grade: `KL${r.grade}`, grade_name: k.title,
      confidence: +r.confidence.toFixed(4), probabilities: Object.fromEntries(r.proba.map((p, i) => [`KL${i}`, +p.toFixed(4)])), expert_grade: truth ? `KL${r.true_grade}` : null,
      uncertain, borderline, latency_ms: +r.latency_ms.toFixed(1), temperature: r.temperature, attention_regions: r.cam_regions ? r.cam_regions.top : null,
      disclaimer: "Research prototype, not a medical device. Requires professional clinical interpretation." };
    K.session.set("lastPrediction", { ...summary, image: r.image, overlay: r.overlay || null, proba: r.proba, grade: r.grade });
    $("#summary").innerHTML = `<dl class="kv">
      <dt>File</dt><dd>${esc(r.filename)}</dd><dt>Model</dt><dd>${esc(label(r.model))}</dd><dt>Prediction</dt><dd>${klBadge(r.grade)} ${k.title}</dd>
      <dt>Confidence</dt><dd>${fmt.pct(r.confidence)}</dd><dt>Runner-up</dt><dd>KL${runner[1]} (${fmt.pct(runner[0])})</dd>
      ${truth ? `<dt>Expert grade</dt><dd>${klBadge(r.true_grade)}</dd>` : ""}<dt>Latency</dt><dd>${fmt.ms(r.latency_ms)} (CPU)</dd><dt>Time</dt><dd>${fmt.date(r.ts)}</dd><dt>Log ID</dt><dd class="mono">${esc(r.id)}</dd></dl>
      <div class="row mt16"><button class="btn sm" id="dl-json">${icon("download")}JSON</button><button class="btn sm" id="dl-csv">${icon("download")}CSV</button>
      ${r.overlay ? `<button class="btn sm" id="dl-img">${icon("image")}Overlay PNG</button>` : ""}<a class="btn sm primary" href="reports.html?type=prediction">${icon("printer")}PDF report</a></div>
      <div class="tiny dim mt12">Research use only — results need professional clinical interpretation.</div>`;
    $("#dl-json").onclick = () => K.download(`klarity_prediction_${r.id}.json`, JSON.stringify(summary, null, 2), "application/json");
    $("#dl-csv").onclick = () => K.download(`klarity_prediction_${r.id}.csv`, K.toCSV([{ ...summary, ...summary.probabilities, probabilities: "" }],
      ["id", "timestamp", "file", "model", "predicted_grade", "confidence", "KL0", "KL1", "KL2", "KL3", "KL4", "expert_grade", "latency_ms"].map((c) => ({ key: c }))), "text/csv");
    if (r.overlay) $("#dl-img").onclick = () => K.downloadDataUrl(`klarity_gradcam_${r.id}.png`, r.overlay);
  }
});
