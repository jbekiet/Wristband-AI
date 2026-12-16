# How the study evaluated fall detection

[Overview](../README.md) · [Study history](history.md) · [Phase 7.1 results](phase-7-1.md)

## What counts as a detection?

The main unit is a presegmented recording. For a streaming procedure, an alarm anywhere in a staged fall recording counts as a true positive. Any alarm in a daily activity counts as a false positive. A crossing may occur outside the actual fall. Overlapping windows provide inputs, never independent test cases. Phase 5B used recording endpoints, so its decision timing differs from later streaming procedures.

Sensitivity is TP / (TP + FN), specificity is TN / (TN + FP), and F1 is 2TP / (2TP + FP + FN). The recording FPR equals one minus specificity. The study's joint targets were at least 90% sensitivity and 95% specificity. F1 depends on the mix of falls and daily activities in these datasets.

## From recordings to folds

| Source | Wrist recordings | Reserved daily activities | Scored recordings |
| --- | ---: | ---: | ---: |
| WEDA-FALL | 969 | 217 | 752 |
| FallAllD | 2,515 | 383 | 2,132 |

WEDA-FALL reserved first-repetition daily activities. Exact segment matching linked some FallAllD recordings, so the entire connected group of each enrollment candidate was reserved. Only 89 FallAllD representatives were offered for enrollment. Rejected examples stayed reserved. The 306 total offers and the 600 total exclusions count different things.

The remaining 2,884 recordings form 1,952 connected groups. The [overlap audit](../phase4/overlap.py) checks shared samples. Later checks also screened for near copies. Neither check establishes that all transformed duplicates were found. Identities across sources are assumed distinct.

## Five-fold pooled procedure

1. Hold out every recording from the wearers in outer fold k. Reserve the next fold cyclically for calibration.
2. Rotate fit, calibration and validation roles among the remaining three folds. Select configurations using inner results. Keep connected groups intact. Fit normalization and learned parameters only on fitting data.
3. For Phase 7, refit the selected configuration on the three development folds. Set its cutoff with the reserved calibration fold. In Phase 7.1, reuse historical fold networks and inner fits. Rank temporal rules using inner validation and check feasibility before outer scoring.
4. Pool predictions from the five disjoint outer evaluations. Each eligible recording contributes once per procedure. The final candidate selection uses a separate development fit and calibration split. It has no untouched test fold.

Identity, source, activity, recording duration and outcome labels are excluded from the neural inputs. Source and participant information support grouping and weighting. WEDA annotations restrict training windows. FallAllD provides weaker recording labels, so high-motion windows can be imperfect training examples. Later models balance contribution across sources, wearers and overlap groups.

## Interpreting comparisons

- **Operating point** measures the cutoff available before outer evaluation. Calibration targets a weighted normal-recording FPR. Unweighted outer FPR can differ.
- **Matched FPR** shifts pooled peak-minus-cut margins retrospectively with ties intact. This uses outcome labels. It compares ranking under a common budget and cannot supply an operational threshold.
- **Low impact** uses the lower third of maximum filtered acceleration in training falls to define each fold's boundary. Across held-out folds, 296 falls met the low criterion.
- **Uncertainty** resamples whole participants within source. Paired comparisons retain the same resampled people across procedures. These intervals condition on fitted models and omit retraining variability.

See the original [Phase 5B](../phase5b/PROTOCOL.md), [Phase 5C](../phase5c/PROTOCOL.md), [Phase 7](../phase7/PROTOCOL.md) and [Phase 7.1](../phase7_1/PROTOCOL.md) protocols for phase-specific exceptions.
