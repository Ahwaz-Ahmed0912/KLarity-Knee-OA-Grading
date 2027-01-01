# P1 analyses (auto-generated from saved predictions; test numbers reported, not used to choose)

## 1. Handcrafted vs deep features (best model per route, chosen by CV macro-F1)
| route                                       | best_model (by CV F1)   |   cv_f1_macro |   cv_qwk |   test_f1_macro |   test_qwk |   test_mcc |   test_accuracy |   test_mae_grade |   test_far_error_rate |   infer_ms |
|:--------------------------------------------|:------------------------|--------------:|---------:|----------------:|-----------:|-----------:|----------------:|-----------------:|----------------------:|-----------:|
| Handcrafted features + classical (M-1..M-6) | M1_softmax_l1           |         0.465 |    0.618 |           0.472 |      0.650 |      0.318 |           0.496 |            0.665 |                 0.141 |      0.006 |
| Handcrafted features + MLP (M-7)            | M7_torch_mlp            |         0.450 |    0.612 |           0.485 |      0.658 |      0.326 |           0.501 |            0.649 |                 0.133 |      0.039 |
| End-to-end CNN (M-8)                        | M8_resnet18             |         0.647 |    0.779 |           0.641 |      0.787 |      0.482 |           0.626 |            0.447 |                 0.072 |     41.680 |
| CNN embeddings + classical (M-9)            | M9_resnet18_emb_softmax |         0.533 |    0.681 |           0.560 |      0.731 |      0.381 |           0.540 |            0.553 |                 0.089 |    nan     |

McNemar (test set) between routes:
- Handcrafted features + classical (M-1..M-6) vs Handcrafted features + MLP (M-7): p = 0.7091 (chi-square, continuity-corrected)
- Handcrafted features + classical (M-1..M-6) vs End-to-end CNN (M-8): p = 2.537e-19 (chi-square, continuity-corrected)
- Handcrafted features + classical (M-1..M-6) vs CNN embeddings + classical (M-9): p = 0.002961 (chi-square, continuity-corrected)
- Handcrafted features + MLP (M-7) vs End-to-end CNN (M-8): p = 5.097e-18 (chi-square, continuity-corrected)
- Handcrafted features + MLP (M-7) vs CNN embeddings + classical (M-9): p = 0.006693 (chi-square, continuity-corrected)
- End-to-end CNN (M-8) vs CNN embeddings + classical (M-9): p = 2.446e-11 (chi-square, continuity-corrected)

## 2. Ordinal vs nominal treatment of KL grades
| family     | comparison                              | treatment   | model                        |   cv_f1_macro |   cv_qwk |   test_f1_macro |   test_qwk |   test_mcc |   test_accuracy |   test_mae_grade |   test_far_error_rate |
|:-----------|:----------------------------------------|:------------|:-----------------------------|--------------:|---------:|----------------:|-----------:|-----------:|----------------:|-----------------:|----------------------:|
| Linear     | softmax vs Frank-Hall cumulative logits | nominal     | M1_softmax_l2                |         0.456 |    0.608 |           0.465 |      0.640 |      0.302 |           0.483 |            0.680 |                 0.144 |
| Linear     | softmax vs Frank-Hall cumulative logits | ordinal     | ORD_frank_hall_softmax       |         0.459 |    0.622 |           0.449 |      0.618 |      0.304 |           0.502 |            0.706 |                 0.181 |
| Kernel     | SVM classifier vs SVR + rounding        | nominal     | M4_svm_rbf                   |         0.435 |    0.592 |           0.438 |      0.605 |      0.324 |           0.527 |            0.686 |                 0.188 |
| Kernel     | SVM classifier vs SVR + rounding        | ordinal     | ORD_regression_threshold_svr |         0.397 |    0.631 |           0.394 |      0.653 |      0.266 |           0.420 |            0.639 |                 0.059 |
| Custom CNN | cross-entropy vs CORAL head             | nominal     | M8_custom_cnn                |         0.579 |    0.710 |           0.575 |      0.673 |      0.394 |           0.556 |            0.609 |                 0.158 |
| Custom CNN | cross-entropy vs CORAL head             | ordinal     | M8_custom_cnn_coral          |         0.316 |    0.562 |           0.467 |      0.729 |      0.383 |           0.558 |            0.579 |                 0.131 |
| ResNet-18  | cross-entropy vs CORAL head             | nominal     | M8_resnet18                  |         0.647 |    0.779 |           0.641 |      0.787 |      0.482 |           0.626 |            0.447 |                 0.072 |
| ResNet-18  | cross-entropy vs CORAL head             | ordinal     | M8_resnet18_coral            |         0.205 |    0.463 |           0.193 |      0.518 |      0.193 |           0.416 |            0.969 |                 0.327 |

## 3. The KL-1 / KL-2 confusion (test set)
| model                   |   KL1 recall |   KL1 -> KL0 |   KL1 -> KL2 |   KL1 -> KL3/4 |   KL2 recall |   KL2 -> KL1 |   KL2 -> KL3 |   KL2 -> KL0 |   share of all errors that are adjacent |   share of all errors involving KL1 |
|:------------------------|-------------:|-------------:|-------------:|---------------:|-------------:|-------------:|-------------:|-------------:|----------------------------------------:|------------------------------------:|
| M1_softmax_l1           |        0.287 |        0.392 |        0.233 |          0.088 |        0.378 |        0.183 |        0.237 |        0.188 |                                   0.719 |                               0.550 |
| M7_torch_mlp            |        0.307 |        0.399 |        0.230 |          0.064 |        0.394 |        0.204 |        0.204 |        0.186 |                                   0.734 |                               0.581 |
| M8_resnet18             |        0.270 |        0.436 |        0.284 |          0.010 |        0.579 |        0.215 |        0.054 |        0.152 |                                   0.806 |                               0.690 |
| M9_resnet18_emb_softmax |        0.341 |        0.375 |        0.267 |          0.017 |        0.454 |        0.242 |        0.170 |        0.134 |                                   0.806 |                               0.647 |

Figure: `kl1_kl2_confusion.png`

## Binary clinical view: KL >= 2 = radiographic OA
| model                   |   OA sensitivity (KL>=2) |   OA specificity |   OA AUC |
|:------------------------|-------------------------:|-----------------:|---------:|
| M1_softmax_l1           |                    0.727 |            0.810 |    0.858 |
| M7_torch_mlp            |                    0.713 |            0.825 |    0.848 |
| M8_resnet18             |                    0.757 |            0.866 |    0.908 |
| M9_resnet18_emb_softmax |                    0.745 |            0.839 |    0.886 |