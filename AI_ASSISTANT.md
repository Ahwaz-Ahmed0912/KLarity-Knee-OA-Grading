# Instructions for AI assistants working in this repo

- Source of truth: `reference/CS446_CCP_Knee_ML_Fall2026.pdf`. Problem is **P2** (see DECISIONS.md).
- Never fabricate data, labels, metrics or citations. Synthetic data only inside `tests/` and `scripts/make_synthetic.py`.
- Never commit or upload anything under `data/`. Manifests and split files hold relative paths only.
- Every learned transform (scaler, selector, PCA, SMOTE) stays inside a Pipeline / training fold.
- Model selection uses CV (out-of-fold) results only. Log each look at test/K4 in DECISIONS.md.
- Every reported number must come from `artifacts/runs.csv` or `artifacts/predictions/`.
- Update PROGRESS.md and DECISIONS.md at each phase boundary; log AI-written code in docs/LLM_USE.md.
- Ask before large downloads, deleting files, or pushing to GitHub.
