# Task A results (auto-generated)

Samples: 6604 | features: 1979

## Class distribution
|    |    n |
|---:|-----:|
|  0 | 2614 |
|  1 | 1199 |
|  2 | 1728 |
|  3 |  863 |
|  4 |  200 |

## Scaling study (macro-F1, outer folds)
| model     | scaling   |   f1_macro_mean |   f1_macro_sd |
|:----------|:----------|----------------:|--------------:|
| KNN (k=9) | none      |           0.231 |         0.011 |
| KNN (k=9) | standard  |           0.227 |         0.007 |
| KNN (k=9) | minmax    |           0.226 |         0.005 |
| SVM-RBF   | none      |           0.292 |         0.004 |
| SVM-RBF   | standard  |           0.451 |         0.021 |
| SVM-RBF   | minmax    |           0.477 |         0.017 |
| MLP       | none      |           0.278 |         0.066 |
| MLP       | standard  |           0.437 |         0.033 |
| MLP       | minmax    |           0.412 |         0.037 |

## Feature selection
| method                     |   n_features |   f1_macro_mean |   f1_macro_sd | groups_selected                            |
|:---------------------------|-------------:|----------------:|--------------:|:-------------------------------------------|
| all features               |         1979 |           0.423 |         0.010 | nan                                        |
| filter: ANOVA F            |          100 |           0.411 |         0.008 | hog:97, lbp:2, jsp:1                       |
| filter: mutual information |          100 |           0.435 |         0.012 | hog:85, lbp:8, glcm:1, int:1, jsp:1, shp:4 |
| wrapper: RFE (linear SVM)  |          100 |           0.434 |         0.017 | hog:48, lbp:9, glcm:28, int:1, jsp:14      |
| embedded: L1 softmax       |          100 |           0.438 |         0.015 | hog:80, lbp:12, int:3, jsp:3, shp:2        |
| embedded: random forest    |          100 |           0.401 |         0.014 | hog:95, jsp:1, shp:4                       |

## PCA
Components needed: {'90%': 328, '95%': 465, '99%': 786}

## Clustering (k = number of KL grades shown)
| algorithm   |   k |   silhouette |   ARI_vs_KL |   NMI_vs_KL |
|:------------|----:|-------------:|------------:|------------:|
| k-means     |   5 |        0.081 |       0.001 |       0.002 |
| GMM (diag)  |   5 |        0.050 |       0.010 |       0.020 |

_Feature selection, PCA and clustering were run on 2026-12-23 with `selection/task_a.py` (same seed and folds); see docs/LLM_USE.md._