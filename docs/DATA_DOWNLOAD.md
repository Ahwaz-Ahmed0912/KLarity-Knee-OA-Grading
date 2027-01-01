# Downloading the data (manual, in a browser)

Both datasets are open (CC BY 4.0, no account). Raw data is git-ignored and must never be uploaded anywhere.

1. **K3: Knee Osteoarthritis Severity Grading Dataset** (Chen et al., 2019; crops derived from the OAI)
   - https://data.mendeley.com/datasets/56rmx5bjcr/1 → **Download All**
   - Unzip into `data/raw/K3/` (inner zips may stay zipped).
   - Expected inside: folders `train/ val/ test/ auto_test/`, each with `0..4` sub-folders. Some releases hold the
     same crops at two sizes (e.g. 224 and 299): the pipeline keeps the 224 variant only.
2. **K4: Digital Knee X-ray Images** (Gornale & Patravali, 2020): 1,650 images graded by two medical experts
   - https://data.mendeley.com/datasets/t9ndx37v5h/1 → **Download All**
   - Unzip into `data/raw/K4/`.
   - Label policy (`configs/problems/P1.yaml → k4.label_policy`): `agreement` keeps only images both experts
     graded the same (default); `expert1` / `expert2` use one expert.

Then run `knee-ccp --stage verify` and read `reports/data_audit.md`. Anything the parser cannot read is listed
there; labels are never guessed.
