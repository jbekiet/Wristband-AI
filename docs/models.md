# Frozen candidate and feature reference

[Phase 7.1 study](phase-7-1.md) · [Feature construction](../phase5d/features.py) · [Float32 replay](../phase7_1/core.py)

The private freeze contains two parameter sets. This document describes their design without distributing fitted weights, calibration values or scaling arrays. Implementing the architecture alone cannot reproduce those detectors.

## Signal path

Each tick carries three acceleration axes in m/s² including gravity and three angular-velocity axes in rad/s. The reference expects regular 20 ms ticks. WEDA's historical adapter reconstructs half-second receipt blocks. FallAllD uses anti-alias filtering at 238 Hz before conversion to 50 Hz. Both paths use a causal tenth-order 12 Hz low-pass at 50 Hz. Initialize filter state from the first real reading, keep 100 trailing ticks and advance 25 ticks per score. No endpoint padding is used.

Within each window multiply acceleration by 9.81 divided by its vector RMS magnitude, floored at 1e−9 in the denominator. This can attenuate large impacts. Let m denote the resulting acceleration magnitude and g the unscaled angular-speed magnitude. All variance terms use population denominators. The first maximum of m defines the peak. Quarters q0 through q3 are consecutive groups of 25 samples.

## Input order

| Positions | Definition in order |
| --- | --- |
| 1–4 | Minimum, maximum and standard deviation of m, then RMS adjacent change in m |
| 5–8 | Mean, maximum and standard deviation of g, then RMS adjacent change in g |
| 9–10 | 50 times RMS vector acceleration change, then one minus cosine between first and last quarter mean acceleration vectors |
| 11–12 | Largest normalized similarity of centered m at lags 14 through 38 in steps of four, then zero-based peak index divided by 99 |
| 13–16 | First and last quarter variance of m, seconds above 19.62 m/s², last-quarter mean squared deviation from 9.81 |
| 17–20 | Variance before and after the peak, post-peak mean squared deviation from 9.81, maximum minus mean m. Exclude the peak from either side and return zero for empty sides |
| 21–48 | Seven values for each quarter in time order. Minimum, maximum and standard deviation of m, mean and maximum g, seconds above 14.715 m/s², mean absolute adjacent change in m |
| 49–53 | One minus cosine between quarter mean acceleration vectors for pairs 0–1, 1–2, 2–3, 1–3 and 0–3 |
| 54–57 | Mean g changes q2−q1 and q3−q2, then the same two changes in standard deviation of m |
| 58–60 | Difference divided by sum for q2 maximum versus minimum, q3 versus q1 spread, and q1 versus q2 minimum |

Use the [shared signal definitions](../phase2/signal.py), [representation dispatch](../phase6/stream.py) and Phase 7.1 arithmetic for denominator guards and exact precision. Standardization uses training-only means and scales. Dense layers add weights in ascending input order starting at the bias. Hidden units use ReLU and the final scalar uses a sigmoid.

## From scores to alarms

- **6-based candidate** uses 60 → 16 → 8 → 1. Evidence is the greater of 0.85 times the current score and the second largest of the current and two previous scores. Missing votes start at zero. A missing tick resets history.
- **7-based candidate** uses 60 → 32 → 1. Evidence is 0.68 times the maximum plus 0.32 times the mean of up to three available scores. One missing tick may reuse the last real sample. A second consecutive loss clears history. Clock errors and absent startup data cannot supply valid scores.

At 50 Hz a fresh window requires two seconds of usable input. Lack of a score indicates unavailable sensing. For calibration, balance normal maxima by source, wearer and component. Use the next float32 above the weighted 95th percentile with a 0.40 floor. Reject invalid evidence or weights, missing classes, negligible normal range, over 5% weighted saturation, an impossible cutoff, calibration FPR above 5% or calibration fall recall below 10%. Positive examples check feasibility without determining the quantile.

## Preliminary compute budget

| Design | MAC calculation per hop | MACs/s | Storage | Working RAM |
| --- | --- | ---: | ---: | ---: |
| 6-based | 60×16 + 16×8 + 8 | 2,192 | 5,476 bytes | 5,624 bytes |
| 7-based | 60×32 + 32 | 3,904 | 8,932 bytes | 5,752 bytes |

These are software estimates. Filtering adds roughly 7,500 multiplies/s and the feature budget assumes roughly 25,000 operations per hop. Operation counts do not predict board latency or battery life. Firmware, drivers, stack, runtime and operating-system overhead require measurement.
