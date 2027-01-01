# Data audit

## K3

- files scanned: 9786
- unreadable: 0
- unparsed (label/split): 0
- variants found: ['KneeXrayData/ClsKLData/kneeKL224']; selected: ['KneeXrayData/ClsKLData/kneeKL224']
- usable images: 9786

Images per split x KL grade:

| split     |    0 |    1 |    2 |    3 |   4 |   All |
|:----------|-----:|-----:|-----:|-----:|----:|------:|
| auto_test |  604 |  275 |  403 |  200 |  44 |  1526 |
| test      |  639 |  296 |  447 |  223 |  51 |  1656 |
| train     | 2286 | 1046 | 1516 |  757 | 173 |  5778 |
| val       |  328 |  153 |  212 |  106 |  27 |   826 |
| All       | 3857 | 1770 | 2578 | 1286 | 295 |  9786 |

- most common sizes (w, h): {(224, 224): np.int64(9786)}
- exact duplicate files (sha256): 0
- filenames carrying an OAI-style subject ID: 100%
- participants in more than one of the splits used for modelling: 0 of 4130  <-- must be 0; else set k3.use_published_split: false
- (auto_test re-crops the test knees and is excluded from modelling)

## K4

- files scanned: 1639
- unreadable: 0
- unparsed (label/split): 0
- K4 label policy: agreement: 1639/1661 images where both experts gave the same grade
- excluded (bilateral (two knees, one grade)): 173
- excluded (exact duplicate): 17
- usable images: 1449

Images per split x KL grade:

| split    |   0 |   1 |   2 |   3 |   4 |   All |
|:---------|----:|----:|----:|----:|----:|------:|
| external | 445 | 438 | 188 | 172 | 206 |  1449 |
| All      | 445 | 438 | 188 | 172 | 206 |  1449 |

- most common sizes (w, h): {(300, 162): np.int64(1449)}
- exact duplicate files (sha256): 0
- filenames carrying an OAI-style subject ID: 0%

## Cross-split near duplicates

- K3 test vs train/val pairs with pHash Hamming <= 4: 152 (look-alike candidates; inspect a few -- the patient-ID check above is the hard test)
- K4 vs K3 pairs with pHash Hamming <= 4: 5 (should be ~0: K4 must be independent)