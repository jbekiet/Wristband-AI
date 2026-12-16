# Phase 2 protocol, fixed before outer scoring

WEDA-FALL is development evidence throughout. No final validation claim.
Use V1 participant groups. For outer group k, calibrate on k+1 and fit on the other three.
Inside the four non-test groups rotate each as validation, the following available
one as calibration and the two others as training. Refit independently per split.
Use V1 enrollment and scoring definitions. Strict endpoints are primary. Report diagnostic
credit to end+1s and whole-trial positives separately without optimizing on these criteria.
Use event/non-event recording peaks for curves. Evaluate alerts at actual block availability.
Select each family and a personalized hybrid candidate using only pooled inner predictions.
Maximize sensitivity under 10% empirical ADL FPR, then lower FPR then smaller model.
If infeasible choose lowest FPR then sensitivity. No outer recalibration.
Thresholds use calibration ADL peak quantiles .85/.90/.925/.95/.975/.99. V1 controls stay fixed.
Compare fixed logistic controls across offline V1 and causal timestamp 50 and filtered 25 Hz,
one/two/three seconds and feature ablations. Only causal candidates eligible for selection.
Train logistic regression (C=.1 or 1), RF (16 trees depth 4 or 6), 32-tree V1 IF and
logistic plus personalized IF margin (fixed weight 8). Use 2s full features for RF and hybrid.
Compare mean, median and activity-context shifts on IF and hybrid. Include all three in inner
hybrid selection. Reserve R01 ADLs for simulated verified enrollment on held-out wearers,
freeze profiles during scoring. Never ingest an unresolved alert. No firmware interface.
No predictive clock, participant, rate, recording position, label, duration or annotation inputs.
Report resource estimates for compact arrays, not sklearn object sizes. Budgets 65536/8192 bytes.
