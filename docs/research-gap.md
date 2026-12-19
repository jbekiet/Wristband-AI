# Did the detector miss the fall or miss the chance to decide?

[Archived benchmarks](benchmarking.md) · [Proposed validation](future-validation.md) · [References](../references.bib)

## Why the distinction matters

The [signal pipeline](models.md) needs 100 usable samples before it can issue a decision, then advances 25 samples at a time. At 50 Hz, resetting after one missing sample requires about two seconds of new history. The first new decision may also arrive at a different point in the movement.

The bounded alternative reuses the previous genuine six-axis sample once at the missed deadline. It cannot know whether another miss will follow. A second consecutive miss clears the state. This rule can preserve a decision during a brief interruption but cannot reconstruct the motion during a sustained outage.

In the [7-based development replay](benchmarking.md), 1% random loss with reset reduced detections from 751 to 318. Only 25 of 2,884 recordings across both classes had no prediction at all. Even if all 25 were previously detected falls, complete silence could account for at most **25 of the 433 net lost detections (5.8%)**. At least 408 net losses occurred in recordings with some output.

A score before or after a fall could conceal a gap during the fall itself. The archived recording totals cannot distinguish missing opportunities near impact, shifted decision times, lost temporal history and changed classification scores. They also cannot tell us how frequently real devices encounter these losses.

## Prior work and the proposed contribution

[Fafoutis and Marchegiani](https://doi.org/10.1109/iThings/GreenCom/CPSCom/SmartData.2019.00189) studied random and burst packet loss in inertial activity recognition. [Rivas-Caicedo et al., §2.3](https://doi.org/10.3390/electronics15163714) retained the last available probability vector during communication loss. Wristband-AI instead holds one raw input before filtering. [Broadley et al.](https://doi.org/10.3390/s18072060) explain why monitored time matters for estimating false alarms.

**Novelty remains unresolved.** The proposed contribution is a paired test of whether bounded input recovery preserves timely wrist fall detection at a tolerable false-positive cost, with explicit accounting for the decisions each policy could make. It should also test lower-impact events and the workload restored when the detector stays active.

The [calibration safeguards and repeatable software arithmetic](phase-7-1.md) provide controls for this comparison. Independent recordings are the priority. More tuning on the same development cohorts would leave the central question open.
