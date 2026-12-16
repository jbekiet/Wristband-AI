# Limits of the evidence and next experiments

[Results](../README.md) · [Reliability study](phase-7-1.md)

## What the study cannot establish

**Population.** Thirty-eight wearers provide limited diversity. Staged movements differ from unexpected falls. WEDA-FALL's older participants did not perform the falls. Wrist acceleration does not establish injury severity or clinical need.

**Study design.** Both sources shaped repeated research decisions. Nested folds reduce within-experiment leakage but cannot undo that reuse. Small inner fits, ambiguous training windows, sensor differences, unequal sampling rates, correlated recordings and undetected copies can affect estimates. Bootstrap intervals omit variation from retraining.

**Exposure.** Trial-level sensitivity can include an alarm unrelated to the fall. Specificity on short daily activities does not determine alerts per day. The experimental fall prevalence makes precision and F1 difficult to transfer to daily life. Missing sensing time can suppress true and false alarms together.

**Implementation.** Simulated losses do not reproduce every clock, motion or sensor fault. A Python replay cannot establish ESP32 numerical parity. Board memory, latency, energy, component costs, comfort, accessibility and long-term adherence remain unmeasured. There is no head-to-head commercial comparison or clinical evidence.

## Proposed independent benchmark

1. Before collecting evaluation data, lock candidate hashes, calibration, gap behavior, baseline thresholds and primary comparisons. Include a simple motion threshold, the forest and the Phase 6 MLP where permitted. Give each the same evaluation periods and false-alarm budget.
2. Obtain appropriate research review and consent. Recruit new wearers with representative daily activity and document sensor placement, mobility and exposure. Use independently annotated events with synchronized timestamps. Keep evaluation identities and outcomes separate from development.
3. Report event sensitivity, detection delay, false alerts per monitored hour, unscorable time, subgroup uncertainty and performance under measured sample loss. Count repeated alarms consistently. Report failures and uncertainty even when a target is missed.
4. Compare the ESP32 and MPU6050 prototype with the reference on synchronized inputs. Check axis mapping, SI units, clipping, timing, filter initialization and float32 decisions. Measure peak RAM, flash, stack, latency, dropped ticks and power under realistic load.
5. Record the bill of materials, assembly and upkeep costs. Assess usability and acceptability with intended users before making accessibility or affordability claims. Any change informed by independent outcomes starts a new development cycle.
