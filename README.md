# Wristband-AI — Computationally Efficient Neural Networks for Accessible Wrist-Based Fall Detection

Can a small wrist-worn detector recognize falls across different wearers while limiting false alarms and fitting the memory and computation budget of a microcontroller?

This project was motivated by my grandmother's repeated falls and my interest in how technology could help older adults maintain their independence. The research investigates whether inexpensive sensors and computationally efficient, offline machine learning could make wearable fall detection more accessible. Affordability, usability, and reliability in daily life remain open research questions.

**Research status.** This repository documents a Python study of staged falls and recorded daily activities. Two compact networks are frozen locally for future testing. Neither has an independent performance estimate. No clinical validation or physical implementation is claimed. Do not rely on this research software for emergency alerts.

## From personal baselines to compact networks

The original hypothesis was that learning a wearer's usual movements would distinguish unusual but harmless activity from falls. An Isolation Forest modeled departures from normal motion. Supervised Random Forest experiments then tested whether labeled examples and personal thresholds could separate the classes more reliably. Transfer to another dataset exposed substantial errors. Later experiments tested short sequences of motion features and compact multilayer perceptrons (MLPs) under memory and timing constraints.

At the Phase 5C operating points, personalization detected 12 additional falls but flagged nine additional daily activities. At a common 5% false-positive rate (FPR) ceiling, sensitivity was 75.37% for the general procedure and 75.14% for the personal one. The paired difference was −0.23 percentage points (95% interval −0.69 to +1.20). The evidence did not establish a personalization advantage at comparable false-alarm rates.

## Evaluation

| Development source | Wearers | Eligible staged falls | Eligible daily activities |
| --- | ---: | ---: | ---: |
| WEDA-FALL, Fitbit Sense wrist recordings | 25 | 350 | 402 |
| FallAllD, wrist subset of a multi-sensor study | 13 | 523 | 1,609 |
| Combined | 38 | 873 | 2,011 |

WEDA-FALL includes daily activities from older adults, while younger participants performed the staged falls. These data cannot establish performance on falls among older adults.

The pooled study used five outer folds. Each held out complete wearers for evaluation, reserved a separate fold for calibration and rotated development roles within the remaining three. Recordings sharing sensor segments stayed together. Enrollment data were excluded from scored outcomes. Both datasets influenced research choices over time. [Methods and exclusions](docs/methods.md)

## What the procedures achieved

Each row summarizes held-out **recordings across nested development folds**. Different folds could select different models or policies. These numbers do not measure either final frozen network on new people.

| Procedure | Sensitivity | Specificity | F1 | Low-impact sensitivity | Sensitivity at ≤5% FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5C personalized forest | 74.80% | 95.03% | 0.8032 | 44.93% | 75.14% |
| 6 MLP | 89.12% | 93.78% | 0.8761 | 75.00% | 88.09% |
| 7 selected | 86.25% | 94.68% | 0.8690 | 71.28% | 85.57% |
| 7.1 based on 6 | 89.81% | 93.34% | 0.8755 | 76.01% | 85.57% |
| 7.1 based on 7 | 86.03% | 94.68% | 0.8677 | 70.61% | 85.34% |

Sensitivity counts falls detected. Specificity counts daily activities without an alarm. F1 balances precision and sensitivity. The last column uses labels retrospectively to compare false-alarm budgets. It cannot set a deployment threshold or estimate alerts per hour.

**Low-impact falls remained difficult.** The lower training-defined wrist acceleration group contained 296 falls. At the same retrospective 5% FPR ceiling, both 7.1 procedures detected 68.58% of that group, versus 72.97% for the Phase 6 MLP and 70.27% for Phase 7. Wrist impact is a motion measure, not a clinical severity rating.

**Phase 7.1 addressed reliability.** A calibration check caught an unattainable threshold that had silenced a source-transfer detector. In a paired simulation with 1% random sample loss, holding the last reading for one tick raised Phase 7-based sensitivity from 36.43% to 85.45% but also increased false alarms. The pooled selections retained reset. Ordered float32 calculations made software replay repeatable. No primary correction showed a clear gain after adjustment for six comparisons. [Phase 7.1 report](docs/phase-7-1.md)

## Frozen designs for independent testing

| Phase 7.1 candidate | Dense layer widths | Gap policy | Storage | Working RAM | Neural MACs per inference |
| --- | --- | --- | ---: | ---: | ---: |
| Based on 6 | 60 → 16 → 8 → 1 | Reset | 5,476 B | 5,624 B | 1,096 |
| Based on 7 | 60 → 32 → 1 | Hold one tick | 8,932 B | 5,752 B | 1,952 |

These are estimates for two inferences per second. Multiply–accumulate counts exclude filtering and feature extraction. Memory estimates exclude the operating system, stack and drivers. [Feature definitions and decision rules](docs/models.md)

The proposed prototype pairs an ESP32 with an MPU6050 accelerometer and gyroscope. Future work should benchmark both candidates against fixed baselines, measure memory, latency, power and sensor timing on the board, then evaluate locked procedures on independent wearers and continuous daily activity. [Limitations and validation plan](docs/limitations.md)

## Phase 7.2 · What happens when sensor samples go missing?

The [literature review](docs/literature-review.md) and [comparative benchmarks](docs/benchmarking.md) found no directly comparable external evaluation. Other teams have already demonstrated compact wrist detectors and on-device inference. The originality of the proposed study remains open.

Under 1% random sample loss, holding one sample instead of resetting raised sensitivity from **36.43% to 85.45%** and recording FPR from **1.89% to 5.17%** in the 7-based development folds. The [research gap](docs/research-gap.md) is whether reset leaves the detector silent during a fall or changes how it classifies the motion it still sees. The [proposed validation study](docs/future-validation.md) would test both frozen designs on independent wrist recordings under random and consecutive losses. Its acceptance criteria are provisional. Phase 7.2 adds a review and study design only.

[Scientific references](references.bib) · [AI assistance disclosure](docs/governance.md)

## Navigate and reproduce

- [Study progression and unsuccessful approaches](docs/history.md) covers the baseline through Phase 7.
- [Data acquisition and attribution](docs/data.md) explains the local directory layout and unresolved redistribution questions.
- [Reproduction guide](docs/reproduction.md) lists dependency sets, historical stages and unavailable inputs.
- [Research transparency](docs/governance.md) covers Codex assistance, citation and licensing decisions.
- [Publication checksums](PUBLICATION.sha256) cover this source and documentation snapshot.

With Python 3.14 and the dependencies in [phase5b/requirements.txt](phase5b/requirements.txt), run the following from the repository root.

```sh
python -B publication/check.py --tests
```

The check runs six synthetic tests without datasets or weights. The public selection contains source, protocols and aggregate narrative findings. It omits research deliveries, raw data, participant records, model binaries and parameter exports. Full experimental replay requires additional authorized materials.

Please cite the revision used according to [CITATION.cff](CITATION.cff) and credit each dataset separately. No source-code license has been selected.
