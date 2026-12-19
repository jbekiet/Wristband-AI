# Proposed validation under sensor-data loss

[Research question](research-gap.md) · [Candidate designs](models.md) · [Study limitations](limitations.md)

**Protocol proposal only.** Neither frozen candidate has an independent performance estimate. No new performance experiment or hardware implementation was part of Phase 7.2.

## Independent evidence first

Exclude WEDA-FALL and FallAllD, which influenced development. Before scoring, verify authorization, provenance, participant separation, duplicate segments, clock quality and original sensor channels. Require synchronized wrist acceleration including gravity and angular velocity at 50 Hz or higher. Lock causal rate conversion, model hashes, thresholds, software checks, masks, exclusions and statistical decisions in advance. Keep any pilot or impact-reference wearers separate from the test cohort.

[UP-Fall, Table 6 and §3.5](https://doi.org/10.3390/s19091988) describes 100 Hz wrist acceleration and gyroscope acquisition, followed by consolidation at about 18.4 Hz. Eligibility depends on obtaining suitable original streams and independent event timing. Upsampling the consolidated files cannot restore missing observations. No candidate cohort has cleared all eligibility checks.

Use clean staged trials for controlled loss injection. Analyze natural outages, adjudicated accidental falls and continuous daily wear separately. Report exclusions and uncertain annotations. Missing real signals have no observable clean counterpart.

## Paired replay

1. Use the 7-based candidate as primary and the 6-based candidate for replication. Preserve each network, preprocessing, decision rule and cutoff. The native policies are hold once for the 7-based design and reset for the 6-based design. Switching policies creates a diagnostic variant.
2. Compare clean replay with immediate reset and one-sample hold under identical whole-sample masks. Start with 1% independent random loss. Add 0.1% and 5%, consecutive blocks of 1, 2, 5, 25 and 75 samples, and blocks matched to random draws by missing count. Examine outages around onset and impact separately.
3. Use 100 seeded draws per randomized condition. Average within each recording before comparing policies. Retain silent intervals and restart delays. Never treat repeated masks as additional people.

## Endpoints and attribution

Count any positive decision in the first three seconds from independently annotated fall onset. Require three seconds of clean prehistory and complete follow-up before injecting loss. Compare with prespecified three-second nonfall intervals from the same cohort. Report whole-recording outcomes separately for continuity with the [archived study](benchmarking.md).

- **Sensitivity and FPR.** Use all eligible falls and nonfall intervals. A silent interval contributes no positive. Show unavailable counts and conditional rates alongside inclusive rates. Keep fixed cutoffs primary. Compare sensitivity secondarily at a retrospective 5% interval FPR ceiling with ties preserved and actual FPR shown. Never use this analysis to recalibrate the models.
- **Coverage and timing.** Count occupied half-second bins, complete outages and time to the next score. Report cumulative detection by deadline and mean delay capped at three seconds, assigning misses the full three seconds. Count adjudicated false alert episodes per verified nonfall wear-hour and per scorable hour separately.
- **Mechanism.** Remove clean decisions in empty bins, then evaluate clean signals at the impaired decision times. Next impose the impaired temporal history on clean scores, then compare with actual impaired output. These successive paired differences separate unavailable bins, timing, history and signal effects. Report losses and gains at each step. Check sensitivity to bin alignment.
- **Lower impact and workload.** Define the lower third of clean wrist acceleration peaks around impact using separate reference wearers. Keep strata fixed across masks. Report subgroup sensitivity and delay. Count extra copies, resets, filter updates and inferences per monitored hour and per decision. Measure device time, memory and energy in a later hardware study.

## Provisional decision criteria

All margins require expert review before evaluation. They have no established clinical interpretation.

| Proposed comparison | Planning target |
| --- | --- |
| Hold versus reset at 1% random loss | At least 5 percentage points higher timely sensitivity **and** at most 1 point higher nonfall interval FPR |
| Hold versus clean | At most 0.5 seconds additional capped delay and at most 5 points lower sensitivity for lower-impact falls |

Plan sample size around independent wearers and paired disagreements before scoring. Use 5,000 paired whole-wearer bootstrap resamples within site and 95% intervals. Require the lower sensitivity-gain bound and upper FPR-increase bound to meet both primary targets. An interval spanning a decision boundary leaves that condition unresolved. Treat other loss patterns and subgroup findings as exploratory.

For the mechanism analysis, first require a positive lower confidence bound for the clean-to-reset loss. Test whether the combined availability and timing contribution exceeds half that loss using a paired interval for the contribution minus half the total. Require separate evidence before attributing a majority to empty bins alone. Report mixed or uncertain results when the components offset or depend on bin placement.

Short-interval FPR cannot establish daily alarm burden. Absolute alarm limits, acceptable coverage and device budgets remain open. Staged trials alone cannot establish safety or effectiveness in everyday wear.
