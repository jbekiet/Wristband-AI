# Comparative benchmarks

[Study methods](methods.md) · [Literature review](literature-review.md) · [Scientific references](../references.bib)

**No directly comparable external configuration was identified.** A direct comparison would require aligned wrist signals, eligibility, wearer separation, calibration access, decision timing, treatment of missing outputs and alarm definitions. Five-fold validation alone does not establish wearer separation. The review supports no statistical ranking across studies.

## External evidence

| Comparison | Reported result | What limits the comparison |
| --- | --- | --- |
| Partial · [SmartFall, §5, Table 3](https://doi.org/10.3390/s18103363) | Online neural model, 86% fall recall and 70% accuracy | Five new volunteers, scripted activities, acceleration only and different alert matching |
| Context · [WEDA-FALL, Table 8](https://doi.org/10.3390/s23031146) | Accelerometer 3-nearest-neighbor model, 98.249% sensitivity and 97.842% specificity | Nine-second windows, wearer separation unconfirmed |
| Context · [FallAllD wrist random forest, Table 2](https://doi.org/10.1049/ell2.13086) | 86.36% sensitivity, 94.23% specificity and 0.93 weighted F1 | Selected segments and uncertain wearer separation. Weighted F1 combines classes |
| Context · [MicroFallNet, abstract](https://doi.org/10.1016/j.pmcj.2025.102046) | 97.86% geometric mean on FallAllD | A geometric mean cannot be read as accuracy or either class rate |

## Archived Phase 7.1 stress experiments

Each row uses the same 873 staged fall and 2,011 daily-activity recordings across nested development folds. An alarm anywhere in a recording counts. FPR means the proportion of daily-activity recordings with an alarm. Silent recordings stay in the denominators. These comparisons use the original fold thresholds and do not match FPR.

| Procedure family | Simulated loss | Policy | Detected falls | Sensitivity | Flagged activities | FPR |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Based on 6 | None | Clean | 784 | 89.81% | 134 | 6.66% |
| Based on 6 | 1% random | Reset | 387 | 44.33% | 54 | 2.69% |
| Based on 6 | 1% random | Hold once | 778 | 89.12% | 130 | 6.46% |
| Based on 7 | None | Clean | 751 | 86.03% | 107 | 5.32% |
| Based on 7 | 1% random | Reset | 318 | 36.43% | 38 | 1.89% |
| Based on 7 | 1% random | Hold once | 746 | 85.45% | 104 | 5.17% |
| Based on 7 | 75 consecutive ticks | Reset | 590 | 67.58% | 79 | 3.93% |
| Based on 7 | 75 consecutive ticks | Hold once | 590 | 67.58% | 80 | 3.98% |

Under 1% loss the 7-based hold recovered 437 detections and lost nine relative to reset. It added 75 false positives and removed nine. That is a net gain of 428 detections at a cost of 66 more flagged activities. The [Phase 7.1 report](phase-7-1.md) describes selection and uncertainty. All ten outer selections retained reset. These exploratory alternatives do not measure the final weights.

For comparison, the original Phase 6 MLP achieved 88.09% sensitivity at a retrospective 5% recording FPR ceiling on clean data. The two Phase 7.1 procedures reached 85.57% and 85.34%. Lower-impact sensitivity was 72.97% for Phase 6 and 68.58% for both corrections at that ceiling. [Full progression](../README.md) · [Stress protocol](../phase7_1/PROTOCOL.md) · [Evaluation code](../phase7_1/evaluate.py)

## Computational evidence

The [frozen 6-based and 7-based designs](models.md) respectively require 1,096 and 1,952 dense multiply–accumulates per inference. Estimated packed storage is 5,476 and 8,932 bytes. Estimated working RAM is 5,624 and 5,752 bytes. These estimates exclude complete firmware and board-level measurements.

[MicroFallNet](https://doi.org/10.1016/j.pmcj.2025.102046) reports 30.3 ms mean inference on ESP32. The [TinyML study](https://doi.org/10.1109/ATiGB63471.2024.10717707) reports a 9,623-byte quantized model and 14 ms per two-second input on ESP32-S3. The abstracts do not establish identical timing or memory boundaries. Model size, working memory and firmware footprint measure different things. Wristband-AI has no measured latency or energy baseline.
