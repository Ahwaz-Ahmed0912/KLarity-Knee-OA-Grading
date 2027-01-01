"""Single entry point:  python -m knee_ccp.run --stage <stage> [options]   (or: knee-ccp --stage ...)

Stages, in order:
  verify     scan data/raw/K3, K4 -> manifests/*.csv + reports/data_audit.md
  split      freeze splits/<P>.json (+ P2 label fractions)
  cache      preprocess images into data/processed/*.npz
  features   handcrafted features (HOG, LBP, GLCM, intensity, joint-space, shape)
  taskA      scaling + feature-selection studies, PCA, t-SNE, clustering
  classical  M-1..M-6 + ordinal variants with nested CV   [--variants ... --selected --fast]
  behaviour  learning/validation curves, decision boundaries, tree rules, curse of dimensionality
  mlp        NumPy MLP (+ gradient check) and PyTorch MLP (+ study)
  cnn        custom CNN or ResNet + M-9 heads               [--arch custom|resnet18|resnet50 --folds 0 1 ...]
  semi       P2 label-efficiency study                       [--with-cnn]
  evaluate   benchmark table, CIs, McNemar, 5x2cv, Friedman/Nemenyi + CD diagram, calibration, external
  explain    SHAP, grouped permutation importance, Grad-CAM
  p1         P1 must-explores from the same models: handcrafted vs deep, ordinal vs nominal,
             KL-1/KL-2 confusion, binary KL>=2 view
  bundle     package a model for the demo                    [--model <name>]
  dashboard  start the KLarity web dashboard on http://localhost:8000
  data       verify + split + cache + features
"""
from __future__ import annotations

import argparse
from pathlib import Path

from knee_ccp.core.config import load_config


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--problem", default=None, help="P1 | P2 (default: configs/project.yaml)")
    ap.add_argument("--root", default=None, help="project root (tests use a temporary root)")
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--selected", action="store_true", help="classical: use ANOVA-selected features")
    ap.add_argument("--fast", action="store_true", help="classical: randomized search, 6 candidates")
    ap.add_argument("--fresh", action="store_true",
                    help="classical: ignore saved checkpoints and retrain every model (default: resume)")
    ap.add_argument("--arch", default="custom")
    ap.add_argument("--head", default=None, help="cnn: ce | coral (overrides config)")
    ap.add_argument("--folds", nargs="*", type=int, default=None, help="cnn: outer folds to run (default all)")
    ap.add_argument("--epoch-scale", type=float, default=1.0, help="cnn: multiply epochs (smoke tests: 0.05)")
    ap.add_argument("--with-cnn", action="store_true")
    ap.add_argument("--no-study", action="store_true", help="mlp: skip the regularisation study")
    ap.add_argument("--model", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.problem, Path(a.root) if a.root else None)
    st = a.stage
    if st in ("verify", "data"):
        from knee_ccp.data.manifest import build_manifests
        from knee_ccp.data.verify import audit
        print(audit(cfg, build_manifests(cfg)))
    if st in ("split", "data"):
        from knee_ccp.data.manifest import load_manifest
        from knee_ccp.data.splits import check_no_overlap, make_splits
        s = make_splits(cfg)
        check_no_overlap(s, load_manifest(cfg, "K3"))
        print(f"[split] train {len(s['train'])} | val {len(s['val'])} | test {len(s['test'])} | "
              f"external {len(s['external'])} | grouped by subject: {s['grouped_by_subject']} | {s['checksum'][:12]}")
    if st in ("cache", "data"):
        from knee_ccp.data.images import build_cache
        print(build_cache(cfg))
    if st in ("features", "data"):
        from knee_ccp.features.store import build_features
        build_features(cfg)
    if st == "taskA":
        from knee_ccp.selection.task_a import run_task_a
        print(run_task_a(cfg))
    if st == "classical":
        from knee_ccp.classical.nested_cv import default_variants, run_variant
        for v in a.variants or default_variants(cfg):
            run_variant(cfg, v, selected=a.selected, fast=a.fast, resume=not a.fresh)
    if st == "behaviour":
        from knee_ccp.classical.behaviour import run_behaviour
        run_behaviour(cfg)
    if st == "mlp":
        from knee_ccp.neural.mlp_runner import run_mlps
        run_mlps(cfg, study=not a.no_study)
    if st == "cnn":
        if a.head:
            cfg.neural["cnn_custom" if a.arch == "custom" else "cnn_pretrained"]["head"] = a.head
        if a.arch != "custom":
            cfg.neural["cnn_pretrained"]["arch"] = a.arch
        from knee_ccp.neural.cnn import run_cnn
        run_cnn(cfg, a.arch, a.folds, a.epoch_scale)
    if st == "semi":
        from knee_ccp.semi.label_efficiency import run_label_efficiency
        run_label_efficiency(cfg, include_cnn=a.with_cnn, cnn_arch=a.arch if a.arch != "custom" else "custom",
                             epoch_scale=a.epoch_scale)
    if st == "evaluate":
        from knee_ccp.evaluation.benchmark import run_evaluation
        run_evaluation(cfg)
    if st == "explain":
        from knee_ccp.explain.run_explain import run_explain
        run_explain(cfg)
    if st == "p1":
        from knee_ccp.reporting.p1_analysis import run_p1_analysis
        run_p1_analysis(cfg)
    if st == "dashboard":   # KLarity web dashboard (same as: python dashboard/server.py)
        import runpy
        import sys as _sys
        _sys.argv = [str(cfg.root / "dashboard" / "server.py")]
        runpy.run_path(str(cfg.root / "dashboard" / "server.py"), run_name="__main__")
        return
    if st == "bundle":
        if not a.model:
            raise SystemExit("--model <prediction name> is required (see artifacts/predictions/<P>/)")
        from knee_ccp.reporting.bundle import make_bundle
        make_bundle(cfg, a.model)


if __name__ == "__main__":
    main()
