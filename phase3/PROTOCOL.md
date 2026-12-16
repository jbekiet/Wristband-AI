# Phase 3 protocol recorded before outer evaluation

These are development experiments on previously examined WEDA-FALL participants.
The saved Version 2 RF is the primary reference. All primary V3 classifiers use only
RF scores and the same low25 two-second trailing windows. No changes to V1/V2.

Use the same 5 outer groups, cyclic calibration group and four inner rotations as V2.
R01 ADLs enroll only when held out. Preserve strict annotation endpoints, trial units
and enrollment ordering. Calibration normal peaks set the population threshold and
eligible reference locations. No fitting or adaptation on test outcomes for frozen runs.

1. Direct isolation of threshold effects: keep the exact V2 RF architecture and
quantile per outer fold from V2 inner selections. Evaluate four methods independently
and choose a pooled inner winner at the 10% FPR objective. Always compare to unchanged V2.
2. On low25, examine 16-tree depth 6 full as a control. Vary one factor at a time:
12 or 24 trees, depth 4, 5 or 7, remove difference or sequence features, positive
weight 0.75 or 1.5. Use the V2 recording-balanced training weights and seed.
Test ADL peak quantiles .80/.85/.90/.925/.95/.975/.99. Select population RF first.
On the selected RF compare personal settings using the same threshold. Repeat for
5% and 10% FPR caps and a 90% sensitivity floor. Primary V3 budget is 5% FPR.
3. Inner-only profile grid: mean, median, upper percentile (75th or 90th), mean by
low/high window gyro context (1 or 2 assumed rad/s). Two shrinkage presets
(prior 4, cap .04) or (prior 10, cap .08). Bounded 16-episode histories.
For FPR objectives minimize excess, then maximize sensitivity, then minimize FPR.
For sensitivity minimize deficit, then FPR, then maximize sensitivity. Break ties
by smaller tree payload then stable candidate order. Keep missed targets as observed.
4. Report descriptive frozen-margin ROC interpolation at fixed FPR .05, .10 and
sensitivity .90 plus the V2 reference coordinates. Never feed interpolations back
to settings. Paired wearer-cluster bootstrap, 5000 draws, conditional on fitted folds.
5. Simulate predictions before feedback for the V2 direct winner and V3 5% winner
in 20 deterministic shuffled within-wearer orders, seeds 0..19. Use seed 0 in primary
tables. Only resolved, verified, alarm-free normal episodes may update after prediction.
6. Diagnostic comparisons only: ablate IF contribution and personalization on the
exact V2 hybrid folds with recalibrated same-quantile cutoffs. Examine jogging,
jumping, seated falls, receipt-rate strata and deterministic 20% ADL thinning.
All diagnostics excluded from selection. No firmware integration or final validation.
For interpretable one-factor outer comparisons report all ten prespecified RFs at a common calibration quantile .925, with no personalization or selection on these controls.
