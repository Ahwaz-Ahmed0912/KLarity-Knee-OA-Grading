/* KLarity core: app shell, API client, shared components and chart theme. Every page loads this file. */
(function () {
  "use strict";

  // ------------------------------------------------------------------ icons (stroke icons, 24x24)
  const P = {
    dashboard: '<rect x="3" y="3" width="7" height="9" rx="1.5"/><rect x="14" y="3" width="7" height="5" rx="1.5"/><rect x="14" y="12" width="7" height="9" rx="1.5"/><rect x="3" y="16" width="7" height="5" rx="1.5"/>',
    scan: '<path d="M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2"/><path d="M8 12h8M12 8v8"/>',
    match: '<rect x="3" y="3" width="8" height="8" rx="1.5"/><rect x="13" y="13" width="8" height="8" rx="1.5"/><path d="M15 3h4a2 2 0 0 1 2 2v4M9 21H5a2 2 0 0 1-2-2v-4"/>',
    layers: '<path d="m12 3 9 5-9 5-9-5 9-5Z"/><path d="m3 13 9 5 9-5"/>',
    trophy: '<path d="M8 21h8M12 17v4M7 4h10v5a5 5 0 0 1-10 0V4Z"/><path d="M17 5h3v2a3 3 0 0 1-3 3M7 5H4v2a3 3 0 0 0 3 3"/>',
    tags: '<path d="M3 12V4a1 1 0 0 1 1-1h8l9 9-9 9-9-9Z"/><circle cx="8" cy="8" r="1.5"/>',
    activity: '<path d="M3 12h4l3-8 4 16 3-8h4"/>',
    flask: '<path d="M9 3h6M10 3v6l-5.5 9.5A2 2 0 0 0 6.2 21h11.6a2 2 0 0 0 1.7-2.5L14 9V3"/><path d="M7.5 15h9"/>',
    database: '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
    cube: '<path d="m12 3 8 4.5v9L12 21l-8-4.5v-9L12 3Z"/><path d="m4 7.5 8 4.5 8-4.5M12 12v9"/>',
    eye: '<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12Z"/><circle cx="12" cy="12" r="3"/>',
    monitor: '<rect x="3" y="4" width="18" height="12" rx="2"/><path d="M8 20h8M12 16v4"/><path d="m7 11 2.5-2.5 2.5 2 3-3.5"/>',
    file: '<path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9l-6-6Z"/><path d="M14 3v6h6M8 13h8M8 17h5"/>',
    info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>',
    search: '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/>',
    bell: '<path d="M6 8a6 6 0 0 1 12 0c0 7 3 8 3 8H3s3-1 3-8"/><path d="M10.3 21a1.9 1.9 0 0 0 3.4 0"/>',
    menu: '<path d="M4 6h16M4 12h16M4 18h16"/>',
    chevron: '<path d="m15 18-6-6 6-6"/>',
    upload: '<path d="M12 15V3M7 8l5-5 5 5"/><path d="M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/>',
    download: '<path d="M12 3v12M7 10l5 5 5-5"/><path d="M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/>',
    image: '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-5-5L5 21"/>',
    images: '<rect x="7" y="7" width="14" height="14" rx="2"/><path d="M3 17V5a2 2 0 0 1 2-2h12"/><path d="m21 16-4-4-7 7"/>',
    check: '<path d="M20 6 9 17l-5-5"/>',
    x: '<path d="M18 6 6 18M6 6l12 12"/>',
    alert: '<path d="M12 9v4M12 17h.01"/><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z"/>',
    shield: '<path d="M12 3 4 6v6c0 5 3.4 8.6 8 9 4.6-.4 8-4 8-9V6l-8-3Z"/><path d="m9 12 2 2 4-4"/>',
    zap: '<path d="M13 2 3 14h9l-1 8 10-12h-9l1-8Z"/>',
    clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    target: '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
    grid: '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
    play: '<path d="M6 4v16l14-8L6 4Z"/>',
    trash: '<path d="M4 7h16M10 11v6M14 11v6M6 7l1 13a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-13M9 7V4h6v3"/>',
    star: '<path d="m12 3 2.8 5.7 6.2.9-4.5 4.4 1 6.2L12 17.3 6.5 20.2l1-6.2L3 9.6l6.2-.9L12 3Z"/>',
    sliders: '<path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"/>',
    filter: '<path d="M3 4h18l-7 9v6l-4 2v-8L3 4Z"/>',
    printer: '<path d="M6 9V3h12v6"/><rect x="3" y="9" width="18" height="8" rx="2"/><path d="M6 14h12v7H6z"/>',
    link: '<path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1"/><path d="M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1"/>',
    cpu: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
    book: '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20V3H6.5A2.5 2.5 0 0 0 4 5.5v14Z"/><path d="M4 19.5A2.5 2.5 0 0 0 6.5 22H20v-5"/>',
    folder: '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7Z"/>',
    split: '<path d="M12 3v18"/><rect x="3" y="5" width="18" height="14" rx="2"/>',
    brain: '<path d="M9 4a3 3 0 0 0-3 3 3 3 0 0 0-2 5 3 3 0 0 0 2 5 3 3 0 0 0 6 1V5a2 2 0 0 0-3-1Z"/><path d="M15 4a3 3 0 0 1 3 3 3 3 0 0 1 2 5 3 3 0 0 1-2 5 3 3 0 0 1-6 1"/>',
    refresh: '<path d="M21 12a9 9 0 1 1-3-6.7L21 8"/><path d="M21 3v5h-5"/>',
    external: '<path d="M14 3h7v7M21 3l-9 9"/><path d="M19 14v5a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2h5"/>',
  };
  const icon = (name, cls = "") =>
    `<svg class="${cls}" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${P[name] || P.info}</svg>`;

  const LOGO = `<svg class="brand-mark" viewBox="0 0 40 40" aria-hidden="true"><defs><linearGradient id="klg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#13D5E8"/><stop offset="1" stop-color="#8B5CF6"/></linearGradient></defs>
    <rect x="1" y="1" width="38" height="38" rx="11" fill="#0D2238" stroke="url(#klg)" stroke-width="1.6"/>
    <path d="M13 8c0 6 3 8 7 9 4-1 7-3 7-9" fill="none" stroke="url(#klg)" stroke-width="2.4" stroke-linecap="round"/>
    <path d="M13 32c0-6 3-8 7-9 4 1 7 3 7 9" fill="none" stroke="url(#klg)" stroke-width="2.4" stroke-linecap="round"/>
    <path d="M14.5 20h11" stroke="#E6EEF8" stroke-width="1.4" stroke-dasharray="2 2.2" stroke-linecap="round"/></svg>`;

  // ------------------------------------------------------------------ navigation
  const NAV = [
    { group: "Overview", items: [{ id: "overview", href: "index.html", title: "Dashboard", icon: "dashboard", sub: "Project overview" }] },
    { group: "Inference", items: [
      { id: "predict", href: "predict.html", title: "Prediction", icon: "scan", sub: "Grade a single X-ray" },
      { id: "matching", href: "matching.html", title: "Image Matching", icon: "match", sub: "Image Matching & Differential Analysis" },
      { id: "batch", href: "batch.html", title: "Batch Prediction", icon: "layers", sub: "Grade many X-rays at once" } ] },
    { group: "Research", items: [
      { id: "models", href: "models.html", title: "Model Comparison", icon: "trophy", sub: "Benchmark of all models" },
      { id: "fewlabels", href: "fewlabels.html", title: "Few-Labels Study", icon: "tags", sub: "P2 research question", pill: "P2" },
      { id: "training", href: "training.html", title: "Training", icon: "activity", sub: "Training history" },
      { id: "research", href: "research.html", title: "P1 Analysis", icon: "flask", sub: "Additional P1 research analysis" },
      { id: "explain", href: "explain.html", title: "Explainability", icon: "eye", sub: "Grad-CAM, SHAP and feature importance" } ] },
    { group: "Data & Models", items: [
      { id: "datasets", href: "datasets.html", title: "Datasets", icon: "database", sub: "Dataset management" },
      { id: "registry", href: "registry.html", title: "Model Registry", icon: "cube", sub: "Trained models" },
      { id: "monitoring", href: "monitoring.html", title: "Inference Monitoring", icon: "monitor", sub: "Usage and performance" } ] },
    { group: "Output", items: [
      { id: "reports", href: "reports.html", title: "Reports & Analytics", icon: "file", sub: "PDF reports and CSV exports" },
      { id: "about", href: "about.html", title: "About & Docs", icon: "book", sub: "Project documentation" } ] },
  ];
  const PAGES = NAV.flatMap((g) => g.items);

  // ------------------------------------------------------------------ KL grade knowledge (standard Kellgren-Lawrence definitions)
  const KL = [
    { g: 0, name: "KL0", title: "No OA", color: "#22C55E",
      desc: "No radiographic features of osteoarthritis.",
      features: ["Normal joint-space width", "No osteophytes", "Smooth bone margins"],
      distinguish: "Versus KL1: no doubtful narrowing and no possible osteophytic lipping." },
    { g: 1, name: "KL1", title: "Doubtful", color: "#13D5E8",
      desc: "Doubtful joint-space narrowing and possible osteophytic lipping.",
      features: ["Possible tiny osteophyte (lipping)", "Doubtful joint-space narrowing", "Bone ends otherwise normal"],
      distinguish: "Versus KL0: possible lipping is present. Versus KL2: no definite osteophyte. The hardest grade to call, even for expert readers." },
    { g: 2, name: "KL2", title: "Minimal", color: "#8B5CF6",
      desc: "Definite osteophytes and possible joint-space narrowing.",
      features: ["Definite osteophytes", "Possible joint-space narrowing", "No marked sclerosis"],
      distinguish: "Versus KL1: osteophytes are definite. Versus KL3: narrowing is only possible, not definite; few or small osteophytes." },
    { g: 3, name: "KL3", title: "Moderate", color: "#F59E0B",
      desc: "Moderate multiple osteophytes, definite joint-space narrowing, some sclerosis, possible bone-end deformity.",
      features: ["Multiple moderate osteophytes", "Definite joint-space narrowing", "Some subchondral sclerosis"],
      distinguish: "Versus KL2: narrowing is definite. Versus KL4: narrowing is not marked; deformity only possible." },
    { g: 4, name: "KL4", title: "Severe", color: "#EF4444",
      desc: "Large osteophytes, marked joint-space narrowing, severe sclerosis and definite bone-end deformity.",
      features: ["Large osteophytes", "Marked narrowing (may be bone-on-bone)", "Severe sclerosis, definite deformity"],
      distinguish: "Versus KL3: narrowing is marked and the bone ends are clearly deformed." },
  ];
  const KL_COLORS = KL.map((k) => k.color);
  const klBadge = (g, extra = "") => (g === null || g === undefined || g === "" ? "<span class='dim'>-</span>" :
    `<span class="kl kl${g}" ${extra}>KL${g}</span>`);

  // ------------------------------------------------------------------ formatting
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const isNum = (v) => typeof v === "number" && isFinite(v);
  const fmt = {
    n: (v, d = 3) => (isNum(v) ? v.toFixed(d) : "-"),
    pct: (v, d = 1) => (isNum(v) ? (v * 100).toFixed(d) + "%" : "-"),
    int: (v) => (isNum(v) ? Math.round(v).toLocaleString() : "-"),
    ms: (v) => (isNum(v) ? (v >= 1000 ? (v / 1000).toFixed(2) + " s" : v.toFixed(v < 10 ? 2 : 0) + " ms") : "-"),
    secs: (v) => (isNum(v) ? (v >= 3600 ? (v / 3600).toFixed(1) + " h" : v >= 60 ? (v / 60).toFixed(1) + " min" : v.toFixed(1) + " s") : "-"),
    mb: (v) => (isNum(v) ? (v < 1 ? (v * 1024).toFixed(0) + " KB" : v.toFixed(1) + " MB") : "-"),
    p: (v) => (isNum(v) ? (v < 0.001 ? v.toExponential(1) : v.toFixed(3)) : "-"),
    date: (s) => (s ? new Date(s).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) : "-"),
    day: (s) => (s ? new Date(s).toLocaleDateString(undefined, { dateStyle: "medium" }) : "-"),
    ago(s) {
      if (!s) return "";
      const d = (Date.now() - new Date(s).getTime()) / 1000;
      if (d < 60) return "just now";
      if (d < 3600) return Math.floor(d / 60) + " min ago";
      if (d < 86400) return Math.floor(d / 3600) + " h ago";
      if (d < 86400 * 30) return Math.floor(d / 86400) + " d ago";
      return fmt.day(s);
    },
    model: (s) => String(s || "").replace(/_/g, " "),
  };
  const MODEL_LABELS = {
    M9_resnet18_emb_svm: "ResNet18 features + SVM", M9_resnet18_emb_knn: "ResNet18 features + KNN", M9_resnet18_emb_softmax: "ResNet18 features + Softmax",
    M9_custom_emb_svm: "Custom-CNN features + SVM", M9_custom_emb_knn: "Custom-CNN features + KNN", M9_custom_emb_softmax: "Custom-CNN features + Softmax",
    M8_resnet18: "ResNet18 (fine-tuned)", M8_custom_cnn: "Custom CNN", M8_custom_cnn_coral: "Custom CNN + CORAL (ordinal)",
    M7_torch_mlp: "MLP (PyTorch)", M7_numpy_mlp: "MLP (NumPy, from scratch)",
    M1_softmax_l1: "Softmax (L1)", M1_softmax_l2: "Softmax (L2)", M1_softmax_elasticnet: "Softmax (elastic-net)",
    M2_knn_euclidean: "KNN (euclidean)", M2_knn_manhattan: "KNN (manhattan)", M2_knn_cosine: "KNN (cosine)",
    M3_tree_gini: "Decision tree (gini)", M3_tree_entropy: "Decision tree (entropy)",
    M4_svm_linear: "SVM (linear)", M4_svm_poly: "SVM (polynomial)", M4_svm_rbf: "SVM (RBF)", M4_svm_rbf_ovo: "SVM (RBF, one-vs-one)",
    M5_pca_softmax: "PCA + Softmax", M5_pca_knn: "PCA + KNN", M5_pca_svm: "PCA + SVM",
    M6_random_forest: "Random forest", M6_xgboost: "XGBoost",
    ORD_frank_hall_softmax: "Ordinal Frank-Hall (softmax)", ORD_regression_threshold_svr: "Ordinal SVR + thresholds",
  };
  const label = (m) => MODEL_LABELS[m] || fmt.model(m);

  // ------------------------------------------------------------------ API
  async function request(method, url, body) {
    const opt = { method, headers: {} };
    if (body !== undefined) { opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
    let res;
    try { res = await fetch(url, opt); } catch (e) { throw new Error("Cannot reach the KLarity server. Is 'python dashboard/server.py' still running?"); }
    let data = null;
    try { data = await res.json(); } catch (e) { /* not json */ }
    if (!res.ok || (data && data.ok === false && data.error)) throw new Error((data && data.error) || `HTTP ${res.status}`);
    return data;
  }
  const api = { get: (u) => request("GET", "/api/" + u), post: (u, b) => request("POST", "/api/" + u, b || {}), del: (u) => request("DELETE", "/api/" + u) };

  // ------------------------------------------------------------------ DOM helpers
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const loading = (txt = "Loading...") => `<div class="loading-block"><span class="spinner"></span>${esc(txt)}</div>`;
  const empty = (title, text = "", ic = "image") => `<div class="empty">${icon(ic)}<h3>${esc(title)}</h3><p class="small">${text}</p></div>`;
  const errorBox = (msg) => `<div class="callout err">${icon("alert")}<div><b>Something went wrong.</b> ${esc(msg)}</div></div>`;
  const callout = (kind, html, ic) => `<div class="callout ${kind}">${icon(ic || { warn: "alert", info: "info", ok: "check", err: "alert" }[kind])}<div>${html}</div></div>`;

  function kpi({ label: l, value, sub = "", ic = "info", tone = "", small = false }) {
    return `<div class="card kpi"><div class="kpi-top"><span>${esc(l)}</span><span class="kpi-icon ${tone}">${icon(ic)}</span></div>
      <div class="kpi-value ${small ? "sm" : ""}">${value}</div><div class="kpi-sub">${sub}</div></div>`;
  }

  function toast(msg, kind = "info", ms = 3800) {
    let box = $(".toasts");
    if (!box) { box = document.createElement("div"); box.className = "toasts"; document.body.appendChild(box); }
    const t = document.createElement("div");
    t.className = `toast ${kind}`;
    t.innerHTML = icon(kind === "ok" ? "check" : kind === "err" ? "alert" : "info") + `<div>${esc(msg)}</div>`;
    box.appendChild(t);
    setTimeout(() => t.remove(), ms);
  }

  function modal({ title, body, size = "", onClose }) {
    const back = document.createElement("div");
    back.className = "modal-back";
    back.innerHTML = `<div class="modal ${size}" role="dialog" aria-modal="true"><div class="modal-head"><h2>${title}</h2>
      <button class="icon-btn" data-close aria-label="Close">${icon("x")}</button></div><div class="modal-body">${body}</div></div>`;
    const close = () => { back.remove(); document.removeEventListener("keydown", onKey); onClose && onClose(); };
    const onKey = (e) => { if (e.key === "Escape") close(); };
    back.addEventListener("click", (e) => { if (e.target === back || e.target.closest("[data-close]")) close(); });
    document.addEventListener("keydown", onKey);
    document.body.appendChild(back);
    return { el: back, body: $(".modal-body", back), close };
  }

  function download(name, content, type = "text/plain") {
    const blob = content instanceof Blob ? content : new Blob([content], { type });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
  }
  function downloadDataUrl(name, url) { const a = document.createElement("a"); a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove(); }
  function toCSV(rows, cols) {
    const q = (v) => { const s = v === null || v === undefined ? "" : String(v); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
    return [cols.map((c) => q(c.label || c.key)).join(","), ...rows.map((r) => cols.map((c) => q(c.csv ? c.csv(r) : r[c.key])).join(","))].join("\n");
  }

  const fileToDataURL = (file) => new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result);
    r.onerror = () => reject(new Error("Could not read " + file.name));
    r.readAsDataURL(file);
  });
  async function urlToDataURL(url) {
    const res = await fetch(url);
    const b = await res.blob();
    return fileToDataURL(b);
  }

  function dropzone(el, { multiple = false, onFiles, accept = "image/png,image/jpeg,image/bmp,image/tiff" }) {
    const input = document.createElement("input");
    input.type = "file"; input.accept = accept; input.multiple = multiple; input.hidden = true;
    el.appendChild(input);
    el.addEventListener("click", (e) => { if (!e.target.closest("button,a,label")) input.click(); });
    input.addEventListener("change", () => { if (input.files.length) onFiles(Array.from(input.files)); input.value = ""; });
    ["dragenter", "dragover"].forEach((ev) => el.addEventListener(ev, (e) => { e.preventDefault(); el.classList.add("drag"); }));
    ["dragleave", "drop"].forEach((ev) => el.addEventListener(ev, (e) => { e.preventDefault(); el.classList.remove("drag"); }));
    el.addEventListener("drop", (e) => {
      const files = Array.from(e.dataTransfer.files || []).filter((f) => f.type.startsWith("image/") || /\.(png|jpe?g|bmp|tiff?)$/i.test(f.name));
      if (files.length) onFiles(multiple ? files : [files[0]]);
    });
    return input;
  }

  // ------------------------------------------------------------------ sortable table
  function table(host, opts) {
    const state = { rows: opts.rows || [], key: opts.sortKey || null, dir: opts.sortDir || "desc", selected: opts.selected || null };
    function render() {
      let rows = state.rows.slice();
      if (state.key) {
        const col = opts.columns.find((c) => c.key === state.key) || {};
        const get = col.sortValue || ((r) => r[state.key]);
        rows.sort((a, b) => {
          const x = get(a), y = get(b);
          if (x === y) return 0;
          if (x === null || x === undefined || x === "") return 1;
          if (y === null || y === undefined || y === "") return -1;
          const s = typeof x === "number" && typeof y === "number" ? x - y : String(x).localeCompare(String(y));
          return state.dir === "asc" ? s : -s;
        });
      }
      const maxes = {};
      opts.columns.filter((c) => c.bar).forEach((c) => { maxes[c.key] = Math.max(...rows.map((r) => (isNum(r[c.key]) ? r[c.key] : 0)), 1e-9); });
      const head = opts.columns.map((c) => `<th class="${c.num ? "num" : ""} ${c.nosort ? "" : "sortable"}" data-k="${c.key}">${esc(c.label)}${state.key === c.key ? `<span class="arrow">${state.dir === "asc" ? "▲" : "▼"}</span>` : ""}</th>`).join("");
      const body = rows.length ? rows.map((r, i) => {
        const cls = [opts.onRowClick ? "clickable" : "", opts.rowClass ? opts.rowClass(r) : "", state.selected && opts.rowId && opts.rowId(r) === state.selected ? "sel" : ""].join(" ");
        return `<tr class="${cls}" data-i="${i}">` + opts.columns.map((c) => {
          const v = c.render ? c.render(r) : c.fmt ? c.fmt(r[c.key], r) : esc(r[c.key] ?? "-");
          if (c.bar && isNum(r[c.key])) return `<td class="num bar-cell"><div class="bar" style="width:${Math.max(0, (r[c.key] / maxes[c.key]) * 100)}%"></div><span>${v}</span></td>`;
          return `<td class="${c.num ? "num" : ""} ${c.cls || ""}">${v}</td>`;
        }).join("") + "</tr>";
      }).join("") : `<tr><td colspan="${opts.columns.length}">${empty(opts.emptyTitle || "Nothing to show", opts.emptyText || "", opts.emptyIcon || "filter")}</td></tr>`;
      host.innerHTML = `<div class="table-wrap" style="${opts.maxHeight ? `max-height:${opts.maxHeight}px` : ""}"><table class="tbl"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
      $$("th.sortable", host).forEach((th) => th.addEventListener("click", () => {
        const k = th.dataset.k;
        if (state.key === k) state.dir = state.dir === "asc" ? "desc" : "asc"; else { state.key = k; state.dir = "desc"; }
        render();
      }));
      if (opts.onRowClick) $$("tbody tr[data-i]", host).forEach((tr) => tr.addEventListener("click", (e) => {
        if (e.target.closest("button,a,input,select")) return;
        const r = rows[+tr.dataset.i];
        if (opts.rowId) state.selected = opts.rowId(r);
        opts.onRowClick(r, e);
        if (opts.rowId) render();
      }));
      opts.afterRender && opts.afterRender(host, rows);
    }
    render();
    return { update(rows) { state.rows = rows; render(); }, select(id) { state.selected = id; render(); }, get rows() { return state.rows; } };
  }

  // ------------------------------------------------------------------ charts
  const COLORWAY = ["#13D5E8", "#8B5CF6", "#22C55E", "#F59E0B", "#F472B6", "#60A5FA", "#FB7185", "#A3E635", "#FCD34D", "#C4B5FD", "#2DD4BF", "#F97316"];
  function baseLayout(extra = {}) {
    const ax = { gridcolor: "rgba(148,178,222,0.09)", zerolinecolor: "rgba(148,178,222,0.18)", linecolor: "rgba(148,178,222,0.2)", tickfont: { size: 11, color: "#A9BBD3" }, title: { font: { size: 12, color: "#A9BBD3" } }, automargin: true };
    const lay = {
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: { family: "Segoe UI, Inter, system-ui, sans-serif", color: "#C9D6E6", size: 12 },
      colorway: COLORWAY, margin: { l: 50, r: 18, t: 18, b: 44 }, hoverlabel: { bgcolor: "#0D2238", bordercolor: "#13D5E8", font: { color: "#E6EEF8", size: 12 } },
      legend: { orientation: "h", y: -0.18, x: 0, font: { size: 11, color: "#A9BBD3" }, bgcolor: "rgba(0,0,0,0)" },
      xaxis: { ...ax }, yaxis: { ...ax }, bargap: 0.25,
    };
    for (const k of Object.keys(extra)) {
      if (/^[xy]axis\d*$/.test(k)) lay[k] = { ...ax, ...(lay[k] || {}), ...extra[k], title: { ...ax.title, ...(typeof extra[k].title === "string" ? { text: extra[k].title } : (extra[k].title || {})) } };
      else if (k === "legend" || k === "hoverlabel" || k === "font") lay[k] = { ...lay[k], ...extra[k] };
      else lay[k] = extra[k];
    }
    // keep a bottom legend clear of an x-axis title
    if (lay.xaxis && lay.xaxis.title && lay.xaxis.title.text && !(extra.legend && "y" in extra.legend)) lay.legend = { ...lay.legend, y: -0.32 };
    return lay;
  }
  function plot(el, data, layout = {}, config = {}) {
    if (typeof el === "string") el = $(el);
    if (!el) return;
    if (!window.Plotly) { el.innerHTML = errorBox("Chart library failed to load."); return; }
    const cfg = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"], toImageButtonOptions: { format: "png", scale: 2, filename: "klarity_chart" }, ...config };
    // re-use a live chart; if the element was overwritten (loading text, empty state) start a fresh plot
    if (el._fullLayout && el.querySelector(".plot-container")) return Plotly.react(el, data, baseLayout(layout), cfg);
    if (el._fullLayout) Plotly.purge(el);
    el.innerHTML = "";
    return Plotly.newPlot(el, data, baseLayout(layout), cfg);
  }
  function heatmap(el, z, x, y, { colorscale, zmin, zmax, text, hover, annotate = true, fmtCell = (v) => v, height, title } = {}) {
    const ann = [];
    if (annotate) y.forEach((yy, i) => x.forEach((xx, j) => {
      const v = z[i][j];
      if (v === null || v === undefined) return;
      ann.push({ x: xx, y: yy, text: fmtCell(v, i, j), showarrow: false, font: { size: 11, color: "#fff" } });
    }));
    return plot(el, [{ type: "heatmap", z, x, y, text, hovertemplate: hover || "%{y} vs %{x}: %{z}<extra></extra>", colorscale: colorscale || [[0, "#0D2238"], [0.5, "#5B3FBF"], [1, "#13D5E8"]], zmin, zmax, xgap: 2, ygap: 2, showscale: true, colorbar: { thickness: 10, tickfont: { size: 10 } } }],
      { annotations: ann, xaxis: { side: "bottom", tickangle: -35, automargin: true }, yaxis: { autorange: "reversed", automargin: true }, margin: { l: 60, r: 10, t: title ? 30 : 10, b: 60 }, height, title });
  }

  // ------------------------------------------------------------------ tiny markdown (for the saved p1 summary)
  function md(src) {
    const lines = String(src || "").split(/\r?\n/);
    let out = "", i = 0;
    const inline = (s) => esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/`([^`]+)`/g, "<code>$1</code>");
    while (i < lines.length) {
      const l = lines[i];
      if (/^\s*\|/.test(l)) {
        const rows = [];
        while (i < lines.length && /^\s*\|/.test(lines[i])) { rows.push(lines[i]); i++; }
        const cells = (r) => r.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
        const body = rows.filter((r, k) => k !== 1 || !/^\s*\|?\s*:?-/.test(r));
        out += "<table><thead><tr>" + cells(body[0]).map((c) => `<th>${inline(c)}</th>`).join("") + "</tr></thead><tbody>" +
          body.slice(1).map((r) => "<tr>" + cells(r).map((c) => `<td>${inline(c)}</td>`).join("") + "</tr>").join("") + "</tbody></table>";
        continue;
      }
      const h = l.match(/^(#{1,3})\s+(.*)/);
      if (h) { out += `<h${h[1].length}>${inline(h[2])}</h${h[1].length}>`; i++; continue; }
      if (/^\s*[-*]\s+/.test(l)) {
        out += "<ul>";
        while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) { out += `<li>${inline(lines[i].replace(/^\s*[-*]\s+/, ""))}</li>`; i++; }
        out += "</ul>"; continue;
      }
      if (l.trim()) out += `<p>${inline(l)}</p>`;
      i++;
    }
    return out;
  }

  // ------------------------------------------------------------------ shell
  const store = {
    get(k, d) { try { const v = localStorage.getItem("klarity." + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
    set(k, v) { try { localStorage.setItem("klarity." + k, JSON.stringify(v)); } catch (e) { /* storage unavailable */ } },
  };
  const session = {
    get(k, d) { try { const v = sessionStorage.getItem("klarity." + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
    set(k, v) { try { sessionStorage.setItem("klarity." + k, JSON.stringify(v)); return true; } catch (e) { return false; } },
  };

  function buildShell() {
    const pageId = document.body.dataset.page || "overview";
    const page = PAGES.find((p) => p.id === pageId) || { title: document.title, sub: "" };
    const content = $("#page");
    const app = document.createElement("div");
    app.className = "app" + (store.get("collapsed", false) ? " collapsed" : "");
    const navHtml = NAV.map((g) => `<div class="nav-group"><div class="nav-label">${g.group}</div>${g.items.map((it) =>
      `<a href="${it.href}" class="${it.id === pageId ? "active" : ""}" title="${esc(it.title)}">${icon(it.icon)}<span>${esc(it.title)}</span>${it.pill ? `<em class="pill">${it.pill}</em>` : ""}</a>`).join("")}</div>`).join("");
    app.innerHTML = `
      <aside class="sidebar" aria-label="Main navigation">
        <a class="brand" href="index.html" style="text-decoration:none;color:inherit">${LOGO}<div class="brand-text"><div class="brand-name">KL<b>arity</b></div><div class="brand-sub">Knee OA · KL grading</div></div></a>
        <nav class="nav">${navHtml}</nav>
        <div class="side-foot">
          <a class="model-chip" href="registry.html" style="text-decoration:none;color:inherit" title="Active inference model"><span class="dot" id="srv-dot"></span><div class="mc-text"><small>Active model</small><strong id="active-model">connecting...</strong></div></a>
          <button class="collapse-btn" id="collapse-btn">${icon("chevron")}<span>Collapse sidebar</span></button>
        </div>
      </aside>
      <div class="scrim"></div>
      <div class="main">
        <header class="topbar">
          <button class="icon-btn hamburger" id="hamburger" aria-label="Open navigation">${icon("menu")}</button>
          <div class="crumbs"><small>KLarity / ${esc(NAV.find((g) => g.items.includes(page))?.group || "")}</small><h1>${esc(page.sub || page.title)}</h1></div>
          <div class="top-actions">
            <button class="search-trigger" id="search-btn">${icon("search")}<span>Search models, datasets, experiments</span><kbd>Ctrl K</kbd></button>
            <div style="position:relative"><button class="icon-btn" id="bell" aria-label="Notifications">${icon("bell")}<span class="badge-dot hidden" id="bell-dot"></span></button><div id="notif-host"></div></div>
            <span class="ruo" title="Not a medical device">Research use only</span>
          </div>
        </header>
        <div id="page-slot"></div>
        <footer class="footer"><span>KLarity · CS446 Machine Learning CCP (P2) · UMT Lahore</span><span>Research prototype — not a medical device. Results need professional clinical interpretation.</span></footer>
      </div>`;
    document.body.prepend(app);
    $("#page-slot", app).replaceWith(content);
    document.title = `${page.title} · KLarity`;

    $("#collapse-btn").addEventListener("click", () => { app.classList.toggle("collapsed"); store.set("collapsed", app.classList.contains("collapsed")); setTimeout(() => window.dispatchEvent(new Event("resize")), 220); });
    $("#hamburger").addEventListener("click", () => app.classList.add("mobile-open"));
    $(".scrim", app).addEventListener("click", () => app.classList.remove("mobile-open"));
    $("#search-btn").addEventListener("click", openSearch);
    document.addEventListener("keydown", (e) => { if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); openSearch(); } });
    $("#bell").addEventListener("click", toggleNotifs);
    heartbeat();
    setInterval(heartbeat, 30000);
    loadNotifs();
  }

  async function heartbeat() {
    try {
      const h = await api.get("health");
      $("#srv-dot").classList.remove("off");
      $("#active-model").textContent = h.active_model ? label(h.active_model) : "none (open registry)";
      K.activeModel = h.active_model;
    } catch (e) {
      $("#srv-dot").classList.add("off");
      $("#active-model").textContent = "server offline";
    }
  }

  // notifications
  let NOTIFS = [];
  async function loadNotifs() {
    try { NOTIFS = (await api.get("notifications")).items || []; } catch (e) { NOTIFS = []; }
    const read = new Set(store.get("readNotifs", []));
    $("#bell-dot").classList.toggle("hidden", !NOTIFS.some((n) => !read.has(n.id)));
  }
  function toggleNotifs(e) {
    e.stopPropagation();
    const host = $("#notif-host");
    if (host.innerHTML) { host.innerHTML = ""; return; }
    const read = new Set(store.get("readNotifs", []));
    const col = { success: "var(--green)", warning: "var(--amber)", error: "var(--red)", info: "var(--cyan)" };
    host.innerHTML = `<div class="dropdown"><div class="dropdown-head"><b>Notifications</b><button class="btn ghost sm" id="mark-read">Mark all read</button></div>
      <div class="dropdown-body">${NOTIFS.length ? NOTIFS.map((n) => `<a class="notif ${read.has(n.id) ? "" : "unread"}" href="${n.link || "#"}" style="text-decoration:none"><span class="ndot" style="background:${col[n.level] || col.info}"></span><div>${esc(n.text)}${n.ts ? `<div class="tiny dim">${fmt.ago(n.ts)}</div>` : ""}</div></a>`).join("") : empty("All caught up", "", "bell")}</div></div>`;
    $("#mark-read").addEventListener("click", () => { store.set("readNotifs", NOTIFS.map((n) => n.id)); host.innerHTML = ""; $("#bell-dot").classList.add("hidden"); });
    const off = (ev) => { if (!host.contains(ev.target)) { host.innerHTML = ""; document.removeEventListener("click", off); } };
    setTimeout(() => document.addEventListener("click", off), 0);
  }

  // global search
  let SEARCH = null;
  async function openSearch() {
    const m = modal({ title: "", body: "", size: "search-modal" });
    $(".modal-head", m.el).remove();
    m.body.style.padding = "0";
    m.body.innerHTML = `<div class="search-input-row">${icon("search")}<input id="gs-in" placeholder="Search pages, models, datasets, experiments..." autocomplete="off"><kbd>Esc</kbd></div><div class="search-results" id="gs-res">${loading()}</div>`;
    const input = $("#gs-in", m.el);
    input.focus();
    if (!SEARCH) { try { SEARCH = (await api.get("search")).items; } catch (e) { SEARCH = []; } }
    const pages = PAGES.map((p) => ({ type: "Page", title: p.title, subtitle: p.sub, link: p.href, ic: p.icon }));
    let sel = 0, flat = [];
    const draw = () => {
      const q = input.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
      const match = (it) => q.every((w) => (it.title + " " + (it.subtitle || "") + " " + it.type + " " + label(it.title)).toLowerCase().includes(w));
      const all = [...pages, ...SEARCH].filter(match);
      const groups = {};
      all.forEach((it) => (groups[it.type] = groups[it.type] || []).push(it));
      flat = [];
      let html = "";
      for (const [g, items] of Object.entries(groups)) {
        html += `<div class="search-group">${g}s</div>`;
        items.slice(0, q.length ? 12 : 6).forEach((it) => {
          const i = flat.length; flat.push(it);
          html += `<a class="search-item ${i === sel ? "on" : ""}" href="${it.link}">${icon(it.ic || { Model: "cube", Dataset: "database", Experiment: "flask" }[it.type] || "info")}<div><div>${esc(it.type === "Model" ? `${label(it.title)}` : it.title)}</div><small>${esc(it.type === "Model" ? it.title + " · " + it.subtitle : it.subtitle || "")}</small></div></a>`;
        });
      }
      $("#gs-res", m.el).innerHTML = html || empty("No results", "Try a model name (e.g. resnet), a family (SVM) or a page.", "search");
    };
    input.addEventListener("input", () => { sel = 0; draw(); });
    input.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") { sel = Math.min(sel + 1, flat.length - 1); draw(); e.preventDefault(); }
      if (e.key === "ArrowUp") { sel = Math.max(sel - 1, 0); draw(); e.preventDefault(); }
      if (e.key === "Enter" && flat[sel]) location.href = flat[sel].link;
    });
    draw();
  }

  // ------------------------------------------------------------------ shared widgets
  function probBars(proba, { highlight = null, labels = KL.map((k) => k.name) } = {}) {
    return proba.map((p, i) => `<div class="prob-row"><span>${klBadge(i)}</span><div class="track"><div class="fill" style="width:${(p * 100).toFixed(1)}%;background:${KL_COLORS[i]};${highlight === i ? "" : "opacity:.75"}"></div></div><span class="right ${highlight === i ? "" : "muted"}">${(p * 100).toFixed(1)}%</span></div>`).join("");
  }

  function gauge(el, value, { title = "Confidence" } = {}) {
    const color = value >= 0.6 ? "#22C55E" : value >= 0.4 ? "#13D5E8" : "#F59E0B";
    return plot(el, [{ type: "indicator", mode: "gauge+number", value: value * 100, number: { suffix: "%", font: { size: 34, color: "#E6EEF8" }, valueformat: ".1f" },
      gauge: { axis: { range: [0, 100], tickwidth: 1, tickcolor: "#6F86A6", tickfont: { size: 10 } }, bar: { color, thickness: 0.32 }, bgcolor: "rgba(255,255,255,0.04)", borderwidth: 0,
        steps: [{ range: [0, 40], color: "rgba(245,158,11,0.12)" }, { range: [40, 60], color: "rgba(19,213,232,0.10)" }, { range: [60, 100], color: "rgba(34,197,94,0.10)" }],
        threshold: { line: { color: "#F59E0B", width: 2 }, thickness: 0.8, value: 40 } } }],
      { margin: { l: 22, r: 22, t: 10, b: 0 }, height: 190 }, { displayModeBar: false });
  }

  /** Image viewer with original / overlay / side-by-side modes and a heat-map opacity slider. */
  function camViewer(host, { image, heat, title = "", note = "" }) {
    const id = "cv" + Math.random().toString(36).slice(2, 8);
    const hasHeat = !!heat;
    host.innerHTML = `<div class="stack">
      <div class="row between"><div class="seg" id="${id}-mode">${hasHeat ? `<button data-m="overlay" class="on">Overlay</button><button data-m="original">Original</button><button data-m="side">Side by side</button>` : `<button class="on">Original</button>`}</div>
      ${hasHeat ? `<label class="row small dim" style="gap:8px;min-width:180px">Heat-map opacity <input type="range" min="0" max="100" value="${store.get("camOpacity", 70)}" id="${id}-op" style="width:110px"> <b id="${id}-opv" class="muted">${store.get("camOpacity", 70)}%</b></label>` : ""}</div>
      <div id="${id}-stage"></div>
      ${hasHeat ? `<div class="row between tiny dim"><span>Colour scale: <span style="color:#3B82F6">low</span> → <span style="color:#22C55E">medium</span> → <span style="color:#EF4444">high</span> model attention</span><span>Grad-CAM shows where the gradient concentrates — not proof of clinical reasoning.</span></div>` : `<div class="tiny dim">${note || "This model works on handcrafted features, so no Grad-CAM map is available."}</div>`}
    </div>`;
    const stage = $(`#${id}-stage`, host);
    let mode = hasHeat ? "overlay" : "original";
    const op = () => (hasHeat ? +$(`#${id}-op`, host).value / 100 : 0);
    const draw = () => {
      if (mode === "side") {
        stage.innerHTML = `<div class="split-view"><div class="viewer"><span class="viewer-tag badge">Original</span><img src="${image}" alt="original"></div>
          <div class="viewer"><span class="viewer-tag badge cyan">Grad-CAM</span><img src="${image}" alt=""><img class="heat" src="${heat}" style="opacity:${op()}" alt="heat map"></div></div>`;
      } else {
        stage.innerHTML = `<div class="viewer" style="max-width:520px;margin:0 auto">${title ? `<span class="viewer-tag badge">${esc(title)}</span>` : ""}<img src="${image}" alt="X-ray">${mode === "overlay" ? `<img class="heat" src="${heat}" style="opacity:${op()}" alt="heat map">` : ""}</div>`;
      }
    };
    if (hasHeat) {
      $$(`#${id}-mode button`, host).forEach((b) => b.addEventListener("click", () => { $$(`#${id}-mode button`, host).forEach((x) => x.classList.remove("on")); b.classList.add("on"); mode = b.dataset.m; draw(); }));
      $(`#${id}-op`, host).addEventListener("input", (e) => { $(`#${id}-opv`, host).textContent = e.target.value + "%"; store.set("camOpacity", +e.target.value); $$(".heat", stage).forEach((im) => (im.style.opacity = op())); });
    }
    draw();
  }

  function regionGrid(regions) {
    if (!regions || !regions.grid) return "";
    const flat = regions.grid.flat();
    const mx = Math.max(...flat, 1e-6);
    const names = [["upper left", "upper centre", "upper right"], ["joint left", "joint centre", "joint right"], ["lower left", "lower centre", "lower right"]];
    return `<div class="region-grid">${regions.grid.map((row, i) => row.map((v, j) => `<div title="${names[i][j]}: ${(v * 100).toFixed(1)}% of attention" style="background:rgba(19,213,232,${(0.08 + 0.75 * v / mx).toFixed(2)})">${(v * 100).toFixed(0)}%</div>`).join("")).join("")}</div>
      <div class="tiny dim mt8">Share of Grad-CAM attention in a 3×3 grid of the image. The middle row covers the joint space on a centred knee crop.</div>`;
  }

  function regionText(regions) {
    if (!regions || !regions.top) return "";
    const map = (s) => s.replace("middle", "joint-level").replace("upper", "upper (femoral)").replace("lower", "lower (tibial)");
    return regions.top.map(map).join(" and ");
  }

  // ------------------------------------------------------------------ bootstrap
  const readyFns = [];
  const K = {
    api, icon, esc, fmt, KL, KL_COLORS, klBadge, label, MODEL_LABELS, $, $$, loading, empty, errorBox, callout, kpi, toast, modal, download, downloadDataUrl,
    toCSV, fileToDataURL, urlToDataURL, dropzone, table, plot, heatmap, baseLayout, COLORWAY, md, store, session, probBars, gauge, camViewer, regionGrid, regionText,
    NAV, PAGES, activeModel: null,
    ready(fn) { if (K._booted) fn(); else readyFns.push(fn); },
    _booted: false,
  };
  window.K = K;
  document.addEventListener("DOMContentLoaded", () => {
    if (document.body.dataset.shell !== "none") buildShell();
    K._booted = true;
    readyFns.forEach((fn) => { try { fn(); } catch (e) { console.error(e); } });
  });
})();
