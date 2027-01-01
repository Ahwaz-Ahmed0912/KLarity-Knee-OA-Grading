K.ready(async () => {
  const { $, api, fmt, esc, icon, KL, klBadge, callout, label } = K;
  const page = $("#page");
  let o = null;
  try { o = await api.get("overview"); } catch (e) { /* page still works without live numbers */ }
  const k = o ? o.kpis : {};
  const step = (x, y, w, title, sub, col) => `<g><rect x="${x}" y="${y}" width="${w}" height="62" rx="12" fill="#0D2238" stroke="${col}" stroke-width="1.4"/><text x="${x + w / 2}" y="${y + 27}" text-anchor="middle" fill="#E6EEF8" font-size="13" font-weight="650">${title}</text><text x="${x + w / 2}" y="${y + 46}" text-anchor="middle" fill="#A9BBD3" font-size="11">${sub}</text></g>`;
  const arrow = (x1, y1, x2, y2) => `<path d="M${x1} ${y1} L${x2} ${y2}" stroke="#6F86A6" stroke-width="1.6" marker-end="url(#ah)"/>`;
  const diagram = `<svg viewBox="0 0 1100 300" style="width:100%;height:auto" role="img" aria-label="KLarity pipeline">
    <defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#6F86A6"/></marker></defs>
    ${step(10, 20, 170, "K3 + K4 radiographs", "Mendeley, CC BY 4.0", "#13D5E8")}${arrow(180, 51, 215, 51)}
    ${step(215, 20, 180, "Manifest & audit", "labels, duplicates, quality", "#13D5E8")}${arrow(395, 51, 430, 51)}
    ${step(430, 20, 190, "Subject-level splits", "train / val / test / external", "#13D5E8")}${arrow(620, 51, 655, 51)}
    ${step(655, 20, 200, "Preprocess 224 × 224", "pad-to-square, resize", "#13D5E8")}${arrow(855, 51, 890, 51)}
    ${step(890, 20, 200, "Handcrafted features", "HOG · LBP · GLCM · JSP · shape", "#13D5E8")}
    ${arrow(990, 82, 990, 120)}${arrow(755, 82, 755, 120)}
    ${step(10, 120, 250, "Classical M-1…M-6 + ordinal", "softmax, KNN, tree, SVM, PCA, RF, XGB", "#8B5CF6")}
    ${step(285, 120, 190, "MLP M-7", "NumPy (from scratch) + PyTorch", "#8B5CF6")}
    ${step(500, 120, 270, "CNN M-8 / M-9", "custom CNN, ResNet18, CORAL, embeddings", "#8B5CF6")}
    ${step(795, 120, 295, "Few-labels study (P2)", "5/10/25/100% labels, self-training, pseudo-labels", "#F59E0B")}
    ${arrow(135, 182, 135, 218)}${arrow(380, 182, 380, 218)}${arrow(635, 182, 635, 218)}${arrow(942, 182, 942, 218)}
    ${step(10, 218, 1080, "Nested cross-validation → locked test → external K4 → statistics (Friedman, Nemenyi, McNemar, 5×2-cv) → calibration → explainability → KLarity", "every number in this dashboard is read from the saved predictions and logs", "#22C55E")}
  </svg>`;
  page.innerHTML = `
    <div class="page-head"><div><h1>About KLarity</h1><p>Documentation for the dashboard and the research behind it.</p></div></div>
    ${callout("warn", "<b>Medical disclaimer.</b> KLarity is an academic research prototype built for the CS446 Machine Learning complex computing problem (CCP). It is <b>not a medical device</b>, has not been clinically validated, and must not be used to diagnose, treat or make decisions about any patient. All outputs — grades, probabilities, heat maps and similar images — are research assistance only and require interpretation by a qualified clinician.")}
    <div class="grid g2">
      <div class="card"><div class="card-head"><div><h2>${icon("target")}Introduction & objectives</h2></div></div>
        <p class="muted">Knee osteoarthritis (OA) is graded on radiographs with the five-level Kellgren–Lawrence (KL) scale. Expert grading is slow and readers often disagree, especially between KL-1 and KL-2. This project studies how well machine-learning models can grade KL from a single knee radiograph.</p>
        <p class="muted"><b>Problem P2 — label-efficient grading:</b> labels are expensive, so the central question is how performance changes when only 5%, 10% or 25% of the training images are labelled, and which methods degrade least.</p>
        <ul class="muted small"><li>Build a leakage-free data pipeline with subject-level splits.</li><li>Compare a full suite of classical, neural and CNN models fairly (nested CV, locked test, external set).</li><li>Answer the few-labels question with supervised, semi-supervised and pseudo-labelling methods.</li><li>Explain the models and report limitations honestly.</li></ul></div>
      <div class="card"><div class="card-head"><div><h2>${icon("database")}Datasets</h2></div></div>
        <dl class="kv"><dt>K3</dt><dd>Knee Osteoarthritis Severity Grading Dataset (Chen et al., 2019), single-knee crops derived from the Osteoarthritis Initiative. Used for training, validation and the locked test set.</dd>
        <dt>K4</dt><dd>Digital Knee X-ray Images (Gornale & Patravali, 2020), graded by two medical experts. Used only as an external test set.</dd>
        <dt>Size</dt><dd>${o ? `${fmt.int(k.images_total)} images in the manifests, ${fmt.int(k.images_used)} used across the four splits.` : "-"}</dd><dt>Licence</dt><dd>Both open, CC BY 4.0. Raw images are never redistributed.</dd></dl>
        <div class="row mt12">${KL.map((x) => `<span title="${esc(x.desc)}">${klBadge(x.g)} <span class="small muted">${x.title}</span></span>`).join(" ")}</div></div>
    </div>
    <div class="card"><div class="card-head"><div><h2>${icon("layers")}ML / DL pipeline</h2><p>From raw radiographs to the dashboard.</p></div></div>${diagram}</div>
    <div class="grid g2">
      <div class="card"><div class="card-head"><div><h2>${icon("cube")}Model descriptions</h2></div></div><div class="list">
        ${[["M-1 Softmax regression", "Multinomial logistic regression with L2, L1 or elastic-net penalties on handcrafted features."],
           ["M-2 K-nearest neighbours", "Euclidean, Manhattan and cosine distances; uniform or distance weighting."],
           ["M-3 Decision tree", "Gini and entropy splits with cost-complexity pruning; rules are readable."],
           ["M-4 Support vector machines", "Linear, polynomial and RBF kernels (one-vs-rest and one-vs-one)."],
           ["M-5 PCA pipelines", "Principal components (90–99% variance) before softmax, KNN or SVM."],
           ["M-6 Ensembles", "Random forest and XGBoost gradient boosting."],
           ["M-7 Multilayer perceptrons", "A NumPy MLP written from scratch (with a gradient check) and a PyTorch MLP with a regularisation study."],
           ["M-8 CNNs", "A custom 4-block CNN (cross-entropy or ordinal CORAL head) and an ImageNet-pretrained ResNet18 fine-tuned in three stages."],
           ["M-9 Deep features + classical", "Embeddings from the trained CNNs fed to softmax, KNN or SVM heads — the overall best model is ResNet18 features + SVM."],
           ["Ordinal study", "Frank-Hall cumulative logits and SVR with learned thresholds, which respect the order of KL grades."]]
          .map(([t, s]) => `<div class="list-item"><div class="list-ico purple">${icon("cube")}</div><div class="list-main"><b>${t}</b><span style="white-space:normal">${s}</span></div></div>`).join("")}</div></div>
      <div class="stack">
        <div class="card"><div class="card-head"><div><h2>${icon("flask")}Research methodology</h2></div></div><ul class="muted small" style="padding-left:18px">
          <li><b>Leakage control:</b> subject-level splits, perceptual-hash duplicate checks, and a frozen split file with a checksum.</li>
          <li><b>Model selection:</b> nested cross-validation (5 outer × 3 inner folds) with macro-F1; the locked test set is used once, only to report.</li>
          <li><b>Metrics:</b> accuracy, balanced accuracy, precision, recall, specificity, macro/weighted F1, MCC, ROC-AUC, PR-AUC, quadratic weighted kappa, plus cost (training time, latency, size).</li>
          <li><b>Statistics:</b> bootstrap confidence intervals, Friedman + Nemenyi with a critical-difference diagram, McNemar on the test set, Dietterich's 5×2-cv t-test.</li>
          <li><b>Generalisation:</b> external validation on K4 and temperature-scaling calibration (ECE, Brier).</li>
          <li><b>Explainability:</b> Grad-CAM, SHAP, permutation importance, tree rules, softmax coefficients.</li></ul></div>
        <div class="card"><div class="card-head"><div><h2>${icon("alert")}System limitations</h2></div></div><ul class="muted small" style="padding-left:18px">
          <li>Large performance drop on the external K4 set — the models are not robust to a different scanner, hospital and grading team.</li>
          <li>Only KL grades 0–4 are modelled; other knee conditions cannot be recognised, and image matching only searches the K3 reference set.</li>
          <li>No sex or age metadata is available, so fairness across subgroups could not be evaluated.</li>
          <li>KL-1 is predicted poorly, as it is by human readers; most errors are between adjacent grades.</li>
          <li>Calibration fitted on training predictions did not transfer perfectly to the test set.</li>
          <li>Grad-CAM shows model attention, not clinical reasoning. Inference runs on a laptop CPU.</li></ul></div>
      </div>
    </div>
    <div class="grid g2">
      <div class="card"><div class="card-head"><div><h2>${icon("book")}Using the dashboard</h2></div></div><ol class="muted small" style="padding-left:18px">
        <li>Start the server from the project folder: <code>python dashboard\\server.py</code>, then open <code>http://localhost:8000</code>.</li>
        <li><b>Prediction</b> grades one X-ray; <b>Batch Prediction</b> grades many; <b>Image Matching</b> retrieves similar reference radiographs.</li>
        <li><b>Model Registry</b> chooses which deployable model is used for inference.</li>
        <li><b>Reports & Analytics</b> prints PDF reports and exports CSV files.</li>
        <li>Press <kbd>Ctrl</kbd> + <kbd>K</kbd> anywhere to search models, datasets and experiments.</li></ol></div>
      <div class="card"><div class="card-head"><div><h2>${icon("link")}References & acknowledgements</h2></div></div><ul class="muted small" style="padding-left:18px">
        <li>Kellgren J. H., Lawrence J. S. Radiological assessment of osteo-arthrosis. <i>Ann. Rheum. Dis.</i>, 1957.</li>
        <li>Chen P. <i>et al.</i> Knee Osteoarthritis Severity Grading Dataset. Mendeley Data, 2019.</li>
        <li>Gornale S. S., Patravali P. U. Digital Knee X-ray Images. Mendeley Data, 2020.</li>
        <li>He K. <i>et al.</i> Deep residual learning for image recognition (ResNet). CVPR 2016.</li>
        <li>Selvaraju R. R. <i>et al.</i> Grad-CAM. ICCV 2017.</li>
        <li>Cao W. <i>et al.</i> Rank consistent ordinal regression (CORAL). Pattern Recognition Letters, 2020.</li>
        <li>Demšar J. Statistical comparisons of classifiers over multiple data sets. JMLR, 2006.</li>
        <li>Dietterich T. G. Approximate statistical tests for comparing supervised learning algorithms. Neural Computation, 1998.</li></ul>
        <p class="small muted mt12">Built for CS446 Machine Learning (Fall 2026), University of Management and Technology, Lahore, supervised by Dr. Jameel Ahmad. Team: Ahwaz Ahmad (F2023266455), Yasir Naeem (F2023266425), Javeria Ajmal (F20242661064). Code written with Claude (Anthropic) under Ahwaz Ahmad's direction — see docs/LLM_USE.md. Charts by Plotly.js (MIT licence). The Osteoarthritis Initiative is acknowledged as the source of the K3 images.</p></div>
    </div>`;
});
