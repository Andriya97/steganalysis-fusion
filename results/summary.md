# Results summary

All numerical statements below are computed from the saved evaluation CSVs.

## Mean ROC-AUC across reported domain and payload slices

| Detector | Mean ROC-AUC |
|---|---:|
| fusion_gboost | 0.9968 |
| fusion_logreg | 0.9950 |
| svm_score | 0.9766 |
| fusion_majority | 0.9722 |
| fusion_mean | 0.9499 |
| fusion_max | 0.8888 |
| spa_est | 0.7588 |
| rs_est | 0.7379 |

## Highest observed detector per slice

- dct, 10% payload: svm_score had the highest observed AUC (0.9822).
- dct, 20% payload: fusion_gboost had the highest observed AUC (0.9988).
- dct, 30% payload: fusion_gboost had the highest observed AUC (0.9993).
- dct, 40% payload: fusion_gboost had the highest observed AUC (0.9993).
- spatial, 10% payload: fusion_gboost had the highest observed AUC (0.9965).
- spatial, 20% payload: fusion_gboost had the highest observed AUC (1.0000).
- spatial, 30% payload: fusion_gboost had the highest observed AUC (1.0000).
- spatial, 40% payload: fusion_mean had the highest observed AUC (1.0000).

## T3_generalization.csv

Rows generated: 8.

## T4_ablation.csv

Rows generated: 32.

## T5_runtime.csv

Rows generated: 26.

## T6_robustness.csv

Rows generated: 240.

## T7_slices.csv

Rows generated: 320.

## Statistical detector validity

RS undefined estimates: 0.000%; SPA undefined estimates: 0.000% across 20000 processed images.

## Reproducibility note

This summary does not insert expected values or fill missing experiments. See `docs/ASSUMPTIONS.md` and the tables in `results/` for sample counts and experiment limits.
