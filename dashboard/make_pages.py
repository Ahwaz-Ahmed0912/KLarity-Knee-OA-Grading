"""Regenerates the HTML page shells in static/ (each page's content is rendered by assets/js/pages/<id>.js).
Run once after adding a page: python dashboard/make_pages.py"""
from pathlib import Path

STATIC = Path(__file__).resolve().parent / "static"
PAGES = {
    "index": ("overview", "Dashboard"),
    "predict": ("predict", "Prediction"),
    "matching": ("matching", "Image Matching & Differential Analysis"),
    "batch": ("batch", "Batch Prediction"),
    "models": ("models", "Model Comparison"),
    "fewlabels": ("fewlabels", "Few-Labels Study"),
    "training": ("training", "Training"),
    "research": ("research", "P1 Research Analysis"),
    "explain": ("explain", "Explainability"),
    "datasets": ("datasets", "Datasets"),
    "registry": ("registry", "Model Registry"),
    "monitoring": ("monitoring", "Inference Monitoring"),
    "reports": ("reports", "Reports & Analytics"),
    "about": ("about", "About & Documentation"),
}
TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title} · KLarity</title>
  <meta name="description" content="KLarity: knee osteoarthritis KL-grading research dashboard (CS446 CCP).">
  <link rel="icon" href="assets/img/favicon.svg" type="image/svg+xml">
  <link rel="stylesheet" href="assets/css/klarity.css">
  <script defer src="assets/vendor/plotly.min.js"></script>
  <script defer src="assets/js/klarity.js"></script>
  <script defer src="assets/js/pages/{script}.js"></script>
</head>
<body data-page="{page}">
  <main id="page" class="content">
    <div class="loading-block"><span class="spinner"></span>Loading {title}...</div>
    <noscript>KLarity needs JavaScript enabled.</noscript>
  </main>
</body>
</html>
"""

if __name__ == "__main__":
    for fname, (pid, title) in PAGES.items():
        (STATIC / f"{fname}.html").write_text(TEMPLATE.format(title=title, script=pid, page=pid), encoding="utf-8")
    (STATIC / "404.html").write_text("""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Not found · KLarity</title>
<link rel="stylesheet" href="/assets/css/klarity.css"></head><body><div class="empty" style="margin-top:15vh">
<h1>Page not found</h1><p class="muted">That page does not exist in KLarity.</p><p><a class="btn primary" href="/index.html">Back to the dashboard</a></p></div></body></html>""", encoding="utf-8")
    print(f"wrote {len(PAGES)} pages + 404.html")
