# Decisions

| Date | Decision | Why | By |
|---|---|---|---|
| 2026-12-02 | Problem **P2** (label-efficient OA grading, three-star, bonus-eligible) | Group free to choose; same open data as P1 (K3 + K4 external test); 2-D CNN + ResNet + Grad-CAM fit an 8 GB GPU; P1 pipeline is a subset, so P1's must-explore items are covered too | Group |
| 2026-12-02 | Deadline 5 Jan 2027; 3 members, M4 duties shared | Group size per brief's 3-member rule; contribution statement must say who did what | Group |
| 2026-12-02 | Train/dev K3, external test K4 (never used for selection) | Brief: two datasets, external OOD test | Plan |
| 2026-12-02 | PyTorch only, cu128 build (RTX 5050, driver CUDA 13.3) | One framework for MLP, CNNs, Grad-CAM, embeddings | Plan |
| 2026-12-02 | Primary metrics macro-F1 (model selection), QWK and MCC (reported) | Imbalanced ordinal labels | Plan |
| 2026-12-02 | Final model chosen on CV evidence + cost/explainability; test and K4 scored once | Avoid test-set selection bias | Plan |
| 2026-12-02 | CNNs: outer-fold CV with fixed hyper-parameters (no inner loop) | Full nested CV for CNNs not affordable; disclosed | Plan |
| 2026-12-02 | Friedman/Nemenyi blocks = outer folds, one model per family | Single train dataset; limitation disclosed (Demšar intends datasets) | Plan |

| 2026-12-02 | Keep K3's published train/val/test split | Audit: 0 participants shared across train/val/test (the 811 overlaps are auto_test vs test; auto_test is excluded). 152 pHash look-alike pairs inspected: different patients | Data audit |
| 2026-12-02 | K4 external set: drop 17 exact-duplicate files; exclude 181 bilateral 640x161 images | Bilateral images carry one grade for two knees (ambiguous label) | Data audit |
| 2026-12-02 | K4 single-knee crops (300x162) are padded to square, not stretched | Preserves anatomy; the K3-vs-K4 crop difference is a real dataset shift, reported in external validation | Plan |
| 2026-12-18 | Add P1's must-explore analyses to the P2 project (`--stage p1`) | P2 inherits P1's task; answering P1's questions too adds depth. Submission stays one problem (P2) | Group |

## Open
- [ ] Assign M1 / M2 / M3 leads.
- [x] K3 published split has no participant overlap across train/val/test (audit 2026-12-02).
- [ ] K4 label policy: agreement (default) vs one expert.

## Test-set log (every time the locked test or K4 results are looked at)
| Date | What was looked at | Why |
|---|---|---|
