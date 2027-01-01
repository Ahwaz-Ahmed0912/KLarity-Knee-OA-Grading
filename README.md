# Knee OA KL grading with few labels: CS446 CCP (Fall 2026), problem P2

Leakage-free benchmark of the CCP's mandatory classifier suite (M-1 softmax ... M-9 CNN features + classical) for
**Kellgren-Lawrence (KL 0-4) grading of knee radiographs**, plus the P2 label-efficiency study (5 / 10 / 25 / 100 %
of training labels). Because P2 is P1's task with fewer labels, the project also answers P1's three
must-explore questions (handcrafted vs deep features, ordinal vs nominal grades, the KL-1/KL-2 confusion) from the
same trained models (`--stage p1`). Train/dev data: **K3** (Chen et al., OAI-derived crops). External test: **K4** (Gornale &
Patravali). Instructor: Dr. Jameel Ahmad, UMT Lahore.

> Academic ML prototype. Not a medical device and not for clinical use.

**Links**

| | |
|---|---|
| Code repository | https://github.com/Ahwaz-Ahmed0912/KLarity-Knee-OA-Grading |
| Walkthrough video (7 min) | [Google Drive](https://drive.google.com/file/d/18eK6Zydf_2Tyra4Arfwhp1yf7d9duXBb/view?usp=sharing) |
| Trained model weights (1.1 GB ZIP) | [Google Drive](https://drive.google.com/file/d/1rfEqAPq2ImqrmV6h8zzpydoCeDm5HQbb/view?usp=sharing) |
| Shared folder (video + weights) | [Google Drive](https://drive.google.com/drive/folders/1PrcuglnS2gnZZtYZifE0v-aRR5aiPyC_?usp=sharing) |
| Report (IEEE format, PDF) | [`reports/report/main.pdf`](reports/report/main.pdf) |

## Results at a glance

Locked K3 test set (1,656 images, participant-disjoint from training), used only for final scoring, never for choosing models.
Full tables: `artifacts/taskD/benchmark.md`; report: `reports/report/main.pdf`.

| Model (best per family) | Test acc. | Test macro-F1 | Test QWK | K4 external QWK |
|---|---|---|---|---|
| ResNet-18 embeddings + SVM (M-9), **chosen model** | 0.672 | 0.654 | 0.813 | 0.301 |
| ResNet-18 fine-tuned (M-8) | 0.626 | 0.641 | 0.787 | 0.275 |
| Softmax, L1 (M-1), best handcrafted model | 0.496 | 0.472 | 0.650 | 0.001 |

P2 label-efficiency (test QWK, mean of 3 repeats): ResNet-18 0.529 / 0.609 / 0.726 / 0.801 at 5 / 10 / 25 / 100 %
labels; pseudo-labelling adds at most 0.016; softmax keeps the largest share of its full-label score (77 % at 5 %).

## 1. Setup (Windows, Python 3.11, NVIDIA RTX 50-series)

```powershell
cd "D:\Semester 7\Machine Learning\CCP\Ahwaz Project\Project"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # GPU build (RTX 50xx needs cu128+)
pip install -r requirements.txt
pip install -e .
python scripts/gpu_check.py          # must print "GPU ready."
pytest                               # all tests green before touching real data
```
No GPU? Use `--index-url https://download.pytorch.org/whl/cpu` instead; everything except CNN training is fast on CPU.

## 2. Data (never committed: see `docs/DATA_DOWNLOAD.md`)

| Code | Dataset | Link | Put it in |
|---|---|---|---|
| K3 | Knee Osteoarthritis Severity Grading (Chen et al., 2019), CC BY 4.0 | https://data.mendeley.com/datasets/56rmx5bjcr/1 | `data/raw/K3/` |
| K4 | Digital Knee X-ray Images (Gornale & Patravali, 2020), CC BY 4.0 | https://data.mendeley.com/datasets/t9ndx37v5h/1 | `data/raw/K4/` |

Zips can stay zipped; `verify` extracts them to `data/interim/`.

## 3. Pipeline (one command per stage, in order)

```powershell
knee-ccp --stage data                     # verify -> split -> cache -> features   (reports/data_audit.md)
knee-ccp --stage taskA                    # scaling, feature selection, PCA, t-SNE, clustering
knee-ccp --stage classical                # M-1..M-6 + ordinal, nested CV (add --fast for a quick pass)
knee-ccp --stage classical --selected     # same on ANOVA-selected features (raw vs selected, B.1)
knee-ccp --stage behaviour                # learning/validation curves, decision boundaries, tree, KNN vs dims
knee-ccp --stage mlp                      # NumPy MLP + gradient check, PyTorch MLP + study
knee-ccp --stage cnn --arch custom        # custom 4-block CNN + M-9 heads
knee-ccp --stage cnn --arch resnet18      # ResNet-18, staged fine-tuning + M-9 heads
knee-ccp --stage cnn --arch custom --head coral   # ordinal (CORAL) head: ordinal vs nominal
knee-ccp --stage semi --with-cnn --arch resnet18  # P2: label-efficiency curves
knee-ccp --stage evaluate                 # benchmark table, CIs, McNemar, 5x2cv, Friedman/Nemenyi, CD, calibration, K4
knee-ccp --stage explain                  # SHAP, grouped permutation importance, Grad-CAM
knee-ccp --stage p1                       # P1 must-explores: handcrafted vs deep, ordinal vs nominal, KL1/KL2
knee-ccp --stage bundle --model <name>    # package the chosen model (name from artifacts/predictions/P2/)
python dashboard/server.py               # KLarity dashboard -> http://localhost:8000 (or: knee-ccp --stage dashboard)
streamlit run app/streamlit_app.py        # minimal single-page demo (kept for reference)
```
Every number in the report comes from `artifacts/runs.csv` or `artifacts/predictions/P2/*.npz`.

Approximate run times on the reference laptop (RTX 5050 8 GB, 24 GB RAM): `data` 15-20 min, `taskA` 30-60 min
(recursive feature elimination is the slow part), `classical` one night (full nested CV; every finished outer fold is
checkpointed in `artifacts/resume/`, so after a power cut just rerun the same command; `--fresh` retrains from
scratch), `mlp` ~10 min, each `cnn` run 1-3 h, `semi --with-cnn` ~3 h, `evaluate`/`explain`/`p1` a few minutes each.
Seeds are fixed (`configs/project.yaml: seed: 42`).

### Building the report

```powershell
cd reports\report
pdflatex main; bibtex main; pdflatex main; pdflatex main      # needs the IEEEtran class (TeX Live / MiKTeX)
```
Figures are read from `reports/report/figs/` and `artifacts/`.

### KLarity dashboard

`dashboard/` is a multi-page HTML/CSS/JavaScript dashboard served by a small standard-library Python server
(`dashboard/server.py`, no extra packages). It reads only the saved results and model files and covers:
overview, single and batch prediction with Grad-CAM, image matching & differential analysis (ResNet18
embeddings over the K3 train+val reference set), model comparison and statistics, the P2 few-labels study,
training history (parsed from `logs/cnn_*.txt`), P1 analyses, explainability, datasets, model registry,
inference monitoring, printable PDF reports / CSV exports, and documentation. Run it from the project folder
with the venv active; add `--port 8080` if 8000 is busy. Things it creates (inference log, user image
collection, active-model setting) live in `artifacts/dashboard/` (git-ignored).

## 4. Splits (subject-level, frozen)

`splits/P2.json` lists file keys (relative paths, no identifiers) for train / val / test / external plus the outer
CV fold of each pool image and a SHA-256 checksum. K3 filenames carry OAI participant IDs, so the audit checks
that no participant appears in more than one split; if any does, set `k3.use_published_split: false` in
`configs/problems/P1.yaml` and the split is redone grouped by participant. K4 is never used for training, tuning or
thresholds.

## 5. Layout

```
configs/      project, problem (P1/P2) and model search spaces
src/knee_ccp/ data, features, selection (Task A), classical (B), neural + semi (C, P2), evaluation + explain (D)
app/          Streamlit demo        tests/   pytest suite (synthetic data only)
dashboard/    KLarity web dashboard (server.py + static HTML/CSS/JS, Plotly vendored)
artifacts/    figures, predictions, runs.csv, checkpoints (git-ignored), bundles
reports/      data audit, LaTeX report
```

## 6. Model weights
K3/K4 are CC BY 4.0, so trained weights may be shared. They are too large for Git and are not committed.
Download: **[KLarity_model_weights.zip](https://drive.google.com/file/d/1rfEqAPq2ImqrmV6h8zzpydoCeDm5HQbb/view?usp=sharing)** (1.1 GB, Google Drive). It contains:

| Folder in the ZIP | What it holds |
|---|---|
| `checkpoints/` | the four CNN checkpoints (custom CNN and ResNet-18, each with softmax and CORAL heads) |
| `bundles/M8_resnet18/` | the packaged ResNet-18 model served by the KLarity dashboard |
| `models/P2/` | all 19 trained classical models (softmax, KNN, trees, SVMs, PCA pipelines, random forest, XGBoost, ordinal) |

Unzip it into `artifacts/` so the folders land at `artifacts/checkpoints/`, `artifacts/bundles/` and `artifacts/models/`:

```powershell
Expand-Archive KLarity_model_weights.zip -DestinationPath artifacts
```

Without the weights, every stage above retrains them from the data.

### Running KLarity from a fresh clone
1. Set up the environment as in section 1. `requirements.txt` pins scikit-learn 1.9.1 and XGBoost 3.2.0: the saved
   models only load with those versions (with scikit-learn 1.10 the tree and random-forest models fail).
2. Download the weights ZIP above and unzip it into `artifacts/`.
3. Download K3 and K4 (section 2), then build the image cache. Do **not** rerun `split`: the split files are frozen.
   ```powershell
   knee-ccp --stage verify
   knee-ccp --stage cache
   ```
4. `knee-ccp --stage dashboard` and open http://localhost:8000.

Prediction on an uploaded X-ray works after step 2. The sample X-ray gallery, image matching and Grad-CAM on dataset
images also need the image cache from step 3, because the X-rays themselves are never shared through GitHub or Drive.

## 7. Team (3 members; M4 duties shared, per the brief)
CS446 Machine Learning, Fall 2026 — Dr. Jameel Ahmad, University of Management and Technology, Lahore.

| Member | Roll no. | Contribution |
|---|---|---|
| Ahwaz Ahmad | F2023266455 | Model research; directed the implementation (written with an AI assistant) and set its design; reviewed and tested the code; ran and debugged all training and evaluation; KLarity design; demo-video narration (pipeline and live demo) |
| Yasir Naeem | F2023266425 | Planning discussion and choice of P2; helped identify and locate the K3 and K4 datasets; demo-video narration (introduction) |
| Javeria Ajmal | F20242661064 | Planning discussion and choice of P2; helped identify and locate the K3 and K4 datasets; demo-video narration (results) |

All three members discussed the problem and approach before any code was written. M4 duties are shared.
LLM use (code written with an AI assistant under Ahwaz Ahmad's direction; report and README drafted with an AI assistant) is disclosed
in `docs/LLM_USE.md` and the report appendix.
