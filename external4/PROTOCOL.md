# FallAllD external transfer | locked before inference

Compare matched WEDA-FALL fits 1 and 4 individually, then average the two
fold-specific metrics. They score the same recordings. Never pool them as
independent trials or vote. The 5-fold development results are not a comparator
with an identical endpoint. No optimization, fit, evaluation-time calibration,
selection or exclusion by outcome. This is external simulated activity evidence.

## Eligibility and blinding
D2 only. Using all 1,680 audited matches (including the short boundary matches),
reserve the entire connected component for every first available trial per wearer
of A002, A013, A014, A020, A022, A028, A030, A033 in this order. Only the first
candidate per reserved component is offered for enrollment, in this order. No
backfill or release after rejection. Require 99 candidates, 89 unique enrollment
groups, 383 total reserved ADLs, and 2,132 test recordings including 523 falls
and 1,609 ADLs in 1,200 disjoint test components. Retain the previously noted
D2 gyro range warning without clipping. Stop for integrity discrepancies.
The custodian verifies checksums and keys, then prepares separate enrollment
and evaluation arrays. Sort evaluation by SHA-256 of raw six-axis int16 data.
Supply no labels, trial IDs, group keys, activity codes or filenames to predictors.
Opaque wearer IDs address profiles only. Lock predictions before joining labels.

## Input and models
Use nominal time n/238 for n starting at one. Convert raw triples using
0.000244 x 9.81 m/s^2 and 0.07 x pi/180 rad/s per count. Use float64 causal
10th-order Butterworth low-pass at 14 Hz on 238 Hz streams and interpolate
at k/50, k starting at one, inside completed half-second blocks. Both neighboring
samples have arrived by decision time. No forward-backward filtering or backdating.
Keep the existing 10th-order 8 Hz low-pass at 50 Hz, keep even zero-based indices,
and use the unchanged 20 V2 float32 features on 50 trailing samples. Initialize
both filters to the first input scaled by steady-state section states per
recording. Never cross trial boundaries. Use the identical 37 endpoints from
2.0 through 20.0 s in 0.5 s increments, no warmup exclusion.

Use V2 RF with its stored threshold, V3 depth-seven RF at its original control
threshold (q=.925), and V3 direct personal threshold on the same V2 scores.
Use exact constants, coefficients, artifact hashes and software from freeze.json.
Create 13 empty profiles per fold, using only WEDA reference centers. Keep V3
commit safeguards. Independently labeled enrollment ADLs simulate normal
verification, firmware clear and event resolved. No update if the entire trial
fails either global or personal gate, or is invalid, suspected or unresolved.
Existing firmware alerts remain independent. Freeze all resulting cutoffs before
test scoring. No test feedback. No manipulation of evaluation-time labels.

## Outcomes
Any score >= its cutoff in a full recording triggers one positive recording.
Compute sensitivity, specificity, precision, F1, F2 and FPR and confusion counts.
Secondary: weight each recording by reciprocal test component size so a component
contributes one total unit. Use weighted counts in the same formulas. This is
not an any-positive group vote. Report each numeric activity, wearer and fold.
Unavailable rates are undefined. Include all activities even when no trials remain.
Diagnostic: any positive endpoint from 7.5 through 12.5 s inclusive, both classes,
without cropping the input. Count contiguous positive endpoint runs as alarm
episodes per nominal ADL recording hour, resetting at trial boundaries. This is
lab exposure only. No verified fall timestamps, no onset or latency estimates.

95% percentile intervals from 5,000 paired participant bootstrap draws, numpy
default_rng(42), stratified by fall contributors (9) and ADL-only wearers (4).
Keep each sampled participant's entire history together, with the same draws for
both folds and all methods. Recompute each metric per fold before averaging.
Report paired Personal minus V2 and Depth7 minus V2 intervals for both weighting
schemes. Omit undefined ratios and report valid draw counts. These intervals
condition on the fitted models, enrollment histories and observed cohort mix.
