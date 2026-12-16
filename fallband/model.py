"""Bounded, per-wearer calibration. Higher scores are more anomalous."""
from collections import deque
from dataclasses import dataclass, field
import numpy as np
from sklearn.ensemble import IsolationForest

from .data import YOUNG, ELDER


def group(user):
    return sorted(YOUNG | ELDER).index(user) % 5


def role(row, fold):
    cohort = group(row["user"])
    if cohort == fold:
        if not row["fall"] and row["rep"] == 1:
            return "enroll"
        return "test"
    if row["fall"]:
        return "unused"
    return "calibrate" if cohort == (fold + 1) % 5 else "train"


def train(x):
    return IsolationForest(n_estimators=32, max_samples=64, random_state=42,
                           n_jobs=1).fit(x)


@dataclass
class Profile:
    baseline: float
    center: float
    history: deque = field(default_factory=lambda: deque(maxlen=16), init=False)

    @property
    def threshold(self):
        n = len(self.history)
        shift = (sum(self.history) - n * self.center) / (n + 5)
        return self.baseline + max(-0.03, min(0.03, shift))

    def observe(self, peak, *, verified_normal=False, suspected_fall=True):
        """One complete episode. Never feed partial windows from a pending alarm."""
        if (verified_normal is not True or suspected_fall is not False
                or not 0 < peak < min(self.threshold, self.baseline)):
            return False
        self.history.append(float(peak))
        return True


def metrics(y, alarms):
    y, alarms = np.asarray(y, bool), np.asarray(alarms, bool)
    tn, fp, fn, tp = map(int, np.bincount(y.astype(int)*2 + alarms, minlength=4))

    def ratio(a, b):
        return a/b if b else None
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, sensitivity=ratio(tp, tp+fn),
                specificity=ratio(tn, tn+fp), precision=ratio(tp, tp+fp),
                f1=ratio(2*tp, 2*tp+fp+fn), fpr=ratio(fp, tn+fp))
