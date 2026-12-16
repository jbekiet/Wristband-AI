# Phase 7.1 · Reliability of compact wrist detectors

[Study design](methods.md) · [Frozen protocol](../phase7_1/PROTOCOL.md) · [Candidate definitions](models.md)

**Question.** Can calibration safeguards, bounded temporal rules and consistent arithmetic improve two existing network families without redesigning their architectures?

The historical evaluation reused fold-specific networks and inner fits. Ten temporal policies were examined, including a maximum-only diagnostic. The final Phase 6-based configuration required one additional development fit in the original study. The results below concern the nested procedures. The two separately frozen candidates await independent evaluation.

## Paired recording outcomes

| Procedure | Detected / missed falls | Quiet / flagged daily activities | Low-impact detections out of 296 | Low-impact temporal rejections |
| --- | ---: | ---: | ---: | ---: |
| 6 MLP | 778 / 95 | 1,886 / 125 | 222 | 36 |
| 7 | 753 / 120 | 1,904 / 107 | 211 | 58 |
| 7.1 from 6 | 784 / 89 | 1,877 / 134 | 225 | 26 |
| 7.1 from 7 | 751 / 122 | 1,904 / 107 | 209 | 43 |

A temporal rejection means a raw score reached the applicable threshold but the confirmation rule did not produce an alarm. Thresholds also changed, so fewer rejections need not mean better detection. At matched empirical specificity of 95.03%, both corrections reached 68.58% low-impact sensitivity.

## How uncertain are the changes?

Five thousand paired resamples of participants within source used seed 710. Changes are percentage points relative to each parent. Bonferroni adjustment covers six primary contrasts.

| Parent and outcome | Change | 95% interval | Adjusted interval |
| --- | ---: | ---: | ---: |
| 6 sensitivity | +0.69 | +0.13 to +1.29 | 0 to +1.54 |
| 6 specificity | −0.45 | −0.97 to −0.05 | −1.20 to 0 |
| 6 low-impact sensitivity | +1.01 | −0.57 to +2.59 | −1.06 to +3.06 |
| 7 sensitivity | −0.23 | −1.35 to +0.60 | −1.81 to +0.82 |
| 7 specificity | 0 | −0.25 to +0.23 | −0.33 to +0.32 |
| 7 low-impact sensitivity | −0.68 | −3.61 to +1.58 | −4.63 to +2.23 |

Every adjusted interval includes zero. This does not establish equivalence.

## Three reliability findings

**Calibration.** A clipped accumulator saturated at one for 18.45% of weighted normal calibration mass. Its next representable cutoff exceeded the score ceiling. The detector missed all 350 WEDA falls in a source-transfer diagnostic. A source-selected exponential rule restored 242 detections but flagged 61 of 402 daily activities. Detecting calibration failure is useful even when the replacement still misses the target.

**Gaps.** A causal hold reuses the last real sample once. At 1% simulated random loss, sensitivity with reset versus hold was 44.33% versus 89.12% for the 6-based folds and 36.43% versus 85.45% for the 7-based folds. For the latter, hold added 75 false positives and removed nine. At 75 missing ticks, both 7-based alternatives reached only 67.58%. Unscorable recordings count as no detection, which can inflate specificity. These are controlled alternatives. All ten pooled selections retained reset. Only the separately frozen 7-based candidate qualified for hold.

**Arithmetic.** A boundary decision in historical replay depended on reduction order and precision. Ordered float32 operations and consistent recalibration resolved the discrepancy in software. Across 94,888 eligible windows, retaining the original rules and cuts gave zero window or recording decision changes in the precision comparison. The final fixed-cut replay also found zero precision-only changes across 17,596 calibration windows. This does not establish compiler or processor parity.

The [implementation](../phase7_1/core.py) and [selection logic](../phase7_1/select.py) are public source. Individual traces, fold assignments, fitted parameters and full delivery files remain private. [Reproduction boundaries](reproduction.md) explain what can be checked independently.
