# Experimental progression and negative findings

[Overview](../README.md) · [Methods](methods.md) · [Phase 7.1](phase-7-1.md)

These summaries replace private reports in the public reading path. Early phases used different eligibility rules and datasets. Only paired rows on the same recordings support direct comparisons.

## Baseline through Phase 3 · Does personalization help?

The [Isolation Forest baseline](../fallband/model.py) treated unusual motion as a possible fall. Personalization missed 201 of 350 staged falls. An unusual movement is not necessarily a fall, and a fall need not be unusual at the wrist.

In [Phase 2](../phase2/PROTOCOL.md), a compact supervised Random Forest detected 305 of 350 falls with 35 false alarms. The personalized hybrid detected 261 with 42 false alarms. In [Phase 3](../phase3/PROTOCOL.md), personalizing the forest directly recovered six misses, lost six other detections and added three false alarms. The unchanged forest remained the reference.

## Phases 4 and 5A · Transfer exposed a distribution shift

The [frozen external replay](../external4/PROTOCOL.md) tested WEDA-developed procedures on FallAllD. Mean sensitivity ranged from 37.19% to 40.34% across the three approaches. Holding overlap groups together and comparing common activities did not eliminate the gap. [Phase 5A diagnostics](../phase5a/analyze.py) examined signal distributions, sampling, activity mix and source distinguishability. The analysis could not isolate a single cause. Once those results influenced development, FallAllD could no longer serve as an independent test for later designs.

## Phases 5B to 5E · From recording summaries to causal decisions

- [5B](../phase5b/PROTOCOL.md) pooled both datasets. The initial enrollment filter admitted exact-zero probabilities. A rerun after outcomes were visible enforced the strict lower bound. Selected configurations changed in three folds. The corrected procedure reached 74.23% sensitivity and 93.04% specificity. The earlier run remains in the private archive.
- [5C](../phase5c/PROTOCOL.md) used streaming triggers and confirmation. The personalized forest detected 653 falls and flagged 100 daily activities. At a retrospective 5% FPR ceiling, general and personal sensitivity were 75.37% and 75.14%. At 10% they were 84.77% and 84.65%. Neither paired interval excluded zero. The analysis used 2,000 participant resamples.
- [5D](../phase5d/PROTOCOL.md) explored event features and confirmation. The personal procedure missed 107 more falls than 5C while preventing six false alarms. Low-impact sensitivity fell from 44.93% to 37.16%. A second high score was often absent.
- [5E](../phase5e/PROTOCOL.md) changed temporal decisions. The generalized procedure detected 706 of 873 falls but raised 123 false positives, a 6.12% FPR. Reducing confirmation losses alone did not meet the joint targets.

## Phases 6 and 7 · Compact neural networks

[Phase 6](../phase6/PROTOCOL.md) compared constrained forests and alternative classifiers. Its MLP comparator detected 778 falls with 125 false positives. The separate primary Phase 6 selection reached 86.25% sensitivity and 94.08% specificity. The MLP benchmark should not be confused with that primary selection.

[Phase 7](../phase7/PROTOCOL.md) explored compact networks, feature representations and temporal aggregation. Its selected procedure detected 753 falls and produced 107 false positives. It traded 25 detections for 18 fewer false alarms relative to the Phase 6 MLP. Low-impact sensitivity declined from 75.00% to 71.28%. A training pilot lacking enough positive examples for mining used a documented motion-based fallback. The final refit retained mining.

A silent transfer detector, loss of history after missing samples and a rounding-sensitive decision motivated the [reliability study](phase-7-1.md). No retrospective winner was promoted to independently validated status.
