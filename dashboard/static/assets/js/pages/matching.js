K.ready(async () => {
  const { $, $$, api, fmt, esc, icon, KL, klBadge, label, camViewer, probBars, regionGrid, regionText, callout } = K;
  const page = $("#page");
  page.innerHTML = `
    <div class="page-head"><div><h1>Image Matching & Differential Analysis</h1>
      <p>Finds the most similar radiographs in the reference set (6,604 expert-graded K3 train + validation images) using ResNet18 image embeddings, and lists the KL grades worth considering. Model prediction, image similarity and differential grades are shown separately.</p></div></div>
    ${callout("warn", `<b>Research assistance only.</b> Image similarity is <b>not</b> a diagnosis, and neither is the model prediction. The model was trained only on KL grades 0–4, so it cannot recognise other knee conditions (fractures, tumours, inflammatory arthritis, implants...). Every result needs professional clinical interpretation.`)}
    <div class="grid g-1-2">
      <div class="stack">
        <div class="card"><div class="card-head"><div><h2>${icon("upload")}Query X-ray</h2><p>Cropped single-knee AP radiograph.</p></div></div>
          <div class="dropzone" id="drop">${icon("upload")}<h3>Drop an X-ray to match</h3><p>or click to browse</p></div>
          <div class="row mt12"><label class="field" style="flex:1">Matches to retrieve<select class="input" id="k"><option>8</option><option selected>12</option><option>24</option><option>36</option></select></label></div></div>
        <div class="card"><div class="card-head"><div><h2>${icon("images")}Or try a sample</h2><p>Locked test (K3) and external (K4) images.</p></div><div class="seg" id="src"><button class="on" data-s="test">K3 test</button><button data-s="external">K4 external</button></div></div><div class="thumbs" id="gallery">${K.loading()}</div></div>
      </div>
      <div class="stack" id="out"><div class="card"><div class="empty" style="padding:90px 20px">${icon("match")}<h3>No query yet</h3><p class="small">Upload an X-ray or pick a sample to see similar reference images, similarity scores and differential KL grades.</p></div></div></div>
    </div>`;

  let QUERY = null, RES = null;

  async function loadGallery(part) {
    $("#gallery").innerHTML = K.loading();
    try {
      const items = [];
      for (let g = 0; g < 5; g++) {
        const r = await api.get(`samples?part=${part}&grade=${g}&size=60`);
        items.push(...r.items.sort(() => Math.random() - 0.5).slice(0, 2));
      }
      $("#gallery").innerHTML = items.map((it) => `<div class="thumb" data-u="${it.thumb}" data-n="${esc(it.key)}" title="${esc(it.key)}"><img loading="lazy" src="${it.thumb}" alt="">${klBadge(it.grade)}<div class="cap">${esc(it.key)}</div></div>`).join("");
      $$("#gallery .thumb").forEach((t) => t.addEventListener("click", async () => {
        $$("#gallery .thumb").forEach((x) => x.classList.remove("on")); t.classList.add("on");
        run(await K.urlToDataURL(t.dataset.u), t.dataset.n);
      }));
    } catch (e) { $("#gallery").innerHTML = K.errorBox(e.message); }
  }
  loadGallery("test");
  $$("#src button").forEach((b) => b.addEventListener("click", () => { $$("#src button").forEach((x) => x.classList.remove("on")); b.classList.add("on"); loadGallery(b.dataset.s); }));
  K.dropzone($("#drop"), { onFiles: async (files) => run(await K.fileToDataURL(files[0]), files[0].name) });

  async function run(dataUrl, name) {
    QUERY = { image: dataUrl, name };
    $("#out").innerHTML = `<div class="card">${K.loading("Embedding the image and searching 6,604 reference radiographs...")}</div>`;
    try { RES = await api.post("match", { image: dataUrl, filename: name, k: +$("#k").value }); }
    catch (e) { $("#out").innerHTML = `<div class="card">${K.errorBox(e.message)}</div>`; return; }
    if (!RES.ok) { $("#out").innerHTML = `<div class="card">${callout("err", `<b>Out of scope.</b> ${esc((RES.problems || []).join("; "))}`)}</div>`; return; }
    render();
  }

  function differential(r) {
    // grades worth considering: model probability >= 10% or >= 15% of the weighted neighbour votes
    const items = KL.map((k, g) => ({ g, k, p: r.prediction.proba[g], v: r.neighbour_grade_share[g] }))
      .filter((x) => x.p >= 0.10 || x.v >= 0.15).sort((a, b) => (b.p + b.v) - (a.p + a.v));
    return items;
  }

  function render() {
    const r = RES, rel = r.reliability, pr = r.prediction;
    const diff = differential(r);
    $("#out").innerHTML = `
      <div class="grid g2">
        <div class="card"><div class="card-head"><div><h2>${icon("cpu")}1 · Model prediction</h2><p>ResNet18 classifier output for the query (calibrated).</p></div><span class="badge purple">model</span></div>
          <div class="grade-hero"><div class="grade-big" style="width:70px;height:70px;flex-basis:70px;font-size:22px;border-radius:18px;background:${KL[pr.grade].color};${pr.grade === 2 || pr.grade === 4 ? "color:#fff" : ""}">KL${pr.grade}</div>
            <div><h2>${KL[pr.grade].title}</h2><div class="muted small">confidence ${fmt.pct(pr.confidence)}</div></div></div>
          <div class="mt12">${probBars(pr.proba, { highlight: pr.grade })}</div></div>
        <div class="card"><div class="card-head"><div><h2>${icon("match")}2 · Image similarity</h2><p>How close the nearest reference images are.</p></div><span class="badge cyan">similarity</span></div>
          ${rel.reliable ? callout("ok", `<b>Reliable match found.</b> Closest reference: <b>${fmt.pct(rel.top1)}</b> similar (threshold ${fmt.pct(rel.threshold_reliable)}).`)
            : callout("warn", `<b>No reliable match found.</b> The closest reference is only ${fmt.pct(rel.top1)} similar, below the ${fmt.pct(rel.threshold_reliable)} that 95% of real test radiographs reach. This image may come from a different scanner, dataset or crop, or may not be a standard knee radiograph.`)}
          <dl class="kv mt12"><dt>Top-1 similarity</dt><dd>${fmt.pct(rel.top1)}</dd><dt>vs. test images</dt><dd>higher than ${fmt.pct(rel.percentile_vs_test, 0)} of real test queries</dd>
          <dt>Reference set</dt><dd>${fmt.int(r.reference_set.size)} K3 train + validation images</dd><dt>Neighbour grades</dt><dd>${r.neighbour_grade_share.map((v, g) => (v > 0 ? `${klBadge(g)} ${fmt.pct(v, 0)}` : "")).join(" ")}</dd></dl>
          <div class="tiny dim mt8">${esc(rel.explanation)}</div></div>
      </div>
      <div class="card"><div class="card-head"><div><h2>${icon("images")}Matching image gallery</h2><p>Click a match for a side-by-side comparison. Badges show the <b>expert</b> KL grade of each reference image.</p></div>
        <div class="card-tools"><div class="chips" id="f-grade">${KL.map((k) => `<button class="chip on" data-g="${k.g}">${k.name}</button>`).join("")}</div>
        <label class="row small dim" style="gap:6px">Min similarity <input type="range" id="f-sim" min="0" max="100" value="0" style="width:110px"><b id="f-simv">0%</b></label>
        <label class="row small dim" style="gap:6px"><input type="checkbox" id="f-show" ${rel.reliable ? "checked" : ""}>show unreliable</label></div></div>
        <div id="matches"></div></div>
      <div class="grid g2">
        <div class="card"><div class="card-head"><div><h2>${icon("tags")}3 · Differential KL grades</h2><p>Grades with at least 10% model probability or 15% of the neighbours' weighted votes.</p></div><span class="badge amber">differential</span></div>
          <div class="stack" id="diff">${diff.map((x) => `<div class="card flat" style="padding:13px;border-left:3px solid ${x.k.color}">
            <div class="row between"><div class="row">${klBadge(x.g)}<b>${x.k.title}</b></div><div class="row small"><span class="badge purple">model ${fmt.pct(x.p, 0)}</span><span class="badge cyan">neighbours ${fmt.pct(x.v, 0)}</span></div></div>
            <p class="small muted mt8">${x.k.desc}</p><div class="small"><b>Distinguishing features:</b> <span class="muted">${x.k.distinguish}</span></div></div>`).join("") || K.empty("No competing grades")}</div>
          <div class="tiny dim mt12">Only KL grades 0–4 can appear here: the model and the reference set contain no other conditions.</div></div>
        <div class="card"><div class="card-head"><div><h2>${icon("target")}Relevant anatomical regions</h2><p>Grad-CAM for the query — highest attention: <b>${esc(regionText(r.cam_regions))}</b>.</p></div></div>
          <div id="qviewer"></div><div class="mt12">${regionGrid(r.cam_regions)}</div></div>
      </div>`;
    camViewer($("#qviewer"), { image: r.image, heat: r.heat });
    const draw = () => {
      const grades = new Set($$("#f-grade .chip.on").map((c) => +c.dataset.g));
      const minSim = +$("#f-sim").value / 100;
      const show = $("#f-show").checked;
      const list = r.matches.filter((m) => grades.has(m.grade) && m.similarity >= minSim);
      if (!rel.reliable && !show) { $("#matches").innerHTML = K.empty("No reliable match found", "Tick “show unreliable” to see the closest references anyway — treat them with caution.", "match"); return; }
      $("#matches").innerHTML = list.length ? `<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:12px">${list.map((m) => `
        <div class="match-card" data-part="${m.part}" data-idx="${m.idx}"><div class="thumb"><img loading="lazy" src="${m.thumb}" alt="">${klBadge(m.grade)}</div>
          <div class="row between small"><b>#${m.rank}</b><b style="color:${m.similarity >= rel.threshold_strong ? "var(--green)" : m.similarity >= rel.threshold_reliable ? "var(--cyan)" : "var(--amber)"}">${fmt.pct(m.similarity)}</b></div>
          <div class="sim-bar"><div style="width:${Math.max(0, m.similarity * 100)}%"></div></div><div class="tiny dim" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(m.key)} · ${m.part}</div></div>`).join("")}</div>`
        : K.empty("No matches with these filters", "Lower the similarity threshold or enable more grades.", "filter");
      $$(".match-card").forEach((c) => c.addEventListener("click", () => openDetail(c.dataset.part, +c.dataset.idx)));
    };
    $$("#f-grade .chip").forEach((c) => c.addEventListener("click", () => { c.classList.toggle("on"); draw(); }));
    $("#f-sim").addEventListener("input", (e) => { $("#f-simv").textContent = e.target.value + "%"; draw(); });
    $("#f-show").addEventListener("change", draw);
    draw();
  }

  async function openDetail(part, idx) {
    const m = K.modal({ title: "Detailed comparison", body: K.loading("Computing Grad-CAM for both images...") });
    let d;
    try { d = await api.post("match/detail", { image: QUERY.image, part, idx }); } catch (e) { m.body.innerHTML = K.errorBox(e.message); return; }
    const q = d.query, rf = d.reference;
    m.body.innerHTML = `
      <div class="row" style="margin-bottom:14px"><span class="badge cyan">similarity ${fmt.pct(d.similarity)}</span><span class="badge purple">attention overlap ${fmt.pct(d.cam_overlap)}</span>
        <span class="badge">reference ${esc(rf.key)} (${rf.part})</span><span class="badge">expert grade ${klBadge(rf.grade_true)}</span></div>
      <div class="grid g2"><div><h3 class="mt0">Query <span class="dim small">· predicted KL${q.grade}</span></h3><div id="dq" class="mt8"></div></div>
        <div><h3 class="mt0">Reference <span class="dim small">· expert KL${rf.grade_true}, model KL${rf.grade_pred}</span></h3><div id="dr" class="mt8"></div></div></div>
      <div class="grid g3 mt16">
        <div class="card flat"><h4>Predicted feature profile</h4><div class="tiny dim">Model probabilities for both images.</div><div id="dprof" class="plot sm"></div></div>
        <div class="card flat"><h4>Attention regions</h4><div class="grid g2 mt8"><div><div class="tiny dim">Query</div>${regionGrid(q.regions).split('<div class="tiny dim mt8">')[0]}</div><div><div class="tiny dim">Reference</div>${regionGrid(rf.regions).split('<div class="tiny dim mt8">')[0]}</div></div></div>
        <div class="card flat"><h4>Pixel difference</h4><div class="tiny dim">Brighter = larger intensity difference after preprocessing.</div><div class="img-frame dark mt8" style="max-width:240px"><img src="${d.pixel_difference}" alt="difference"></div></div>
      </div>
      <div class="tiny dim mt12">Similarity is a property of the images and the network's features, not a statement about the patient's condition.</div>`;
    camViewer($("#dq", m.el), { image: q.image, heat: q.heat });
    camViewer($("#dr", m.el), { image: rf.image, heat: rf.heat });
    K.plot($("#dprof", m.el), [
      { type: "bar", name: "Query", x: KL.map((k) => k.name), y: q.proba, marker: { color: "#13D5E8" } },
      { type: "bar", name: "Reference", x: KL.map((k) => k.name), y: rf.proba, marker: { color: "#8B5CF6" } }],
      { barmode: "group", yaxis: { tickformat: ".0%", range: [0, 1] }, height: 230, margin: { t: 6, b: 30 } });
  }
});
