# Progress

## 2026-12-02: Phase 0-1 (audit, scaffold, full codebase)
- Read brief, selection form (blank), master prompt, reading list, Kwon et al. 2020.
- Built the full pipeline: data verification/manifests/splits, Task A features + analyses, Task B classical suite
  with nested CV, Task C NumPy MLP (gradient check passes, max relative error ~2e-7), PyTorch MLP, custom CNN,
  ResNet staged fine-tuning, CORAL ordinal head, M-9 heads, P2 semi-supervised study, Task D evaluation/stats/
  calibration/explainability, Streamlit demo.
- End-to-end smoke test on SYNTHETIC data (not results) passes; see `tests/`.

- K3 and K4 downloaded by the group; moved into `data/raw/K3/KneeXrayData/` and `data/raw/K4/MedicalExpert-I|II/`.
  K3 filenames carry OAI participant IDs + side (e.g. `9000099R.png`), so splits are checked per participant.
- `pytest`: 19 tests pass (synthetic data).

## 2026-12-18
- Trained so far (from artifacts/): M1_softmax_l2; custom CNN and ResNet-18 with their M-9 heads.
- Added `--stage p1`: handcrafted vs deep (with McNemar), ordinal vs nominal pairs, KL-1/KL-2 confusion
  breakdown + figure, binary KL>=2 view. New metrics: mean absolute grade error, 2+-grade error rate,
  OA sensitivity/specificity/AUC.

## Next
1. Windows setup + `python scripts/gpu_check.py` + `pytest`.
3. `knee-ccp --stage data` → review `reports/data_audit.md` together; sign off labels and split.

## Plan to 5 Jan 2027
| Week | Dates | Work |
|---|---|---|
| 1 | 2-8 Dec | Setup, data audit, splits, features, Task A |
| 2 | 9-15 Dec | Classical suite (full nested CV), behaviour figures |
| 3 | 16-22 Dec | MLPs, custom CNN, ResNet-18 (+ CORAL), M-9 |
| 4 | 23-29 Dec | P2 label-efficiency study, evaluation, statistics, explainability, demo |
| 5 | 30 Dec-5 Jan | Report (your own writing), video, README, clean-clone reproduction, tag v1.0-final |
