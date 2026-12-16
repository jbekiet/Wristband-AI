"""One profile per wearer. Commit only completed, independently cleared episodes."""
from collections import deque
from statistics import median
import math


def alert(firmware, addon):
    return bool(firmware or addon)


class Personal:
    def __init__(self, method, baseline, centers):
        self.method = method
        self.baseline = baseline
        self.centers = centers
        self.history = [deque(maxlen=16) for _ in centers]

    def threshold(self, context=0):
        c = context if self.method == "context" else 0
        h = self.history[c]
        n = len(h)
        if not n:
            return self.baseline
        total = n*median(h) if self.method == "median" else sum(h)
        return self.baseline + max(-.03, min(.03,(total-n*self.centers[c])/(n+5)))

    def commit(self, peak, context=0, *, verified=False, suspected=True,
               firmware=True, pending=True):
        c = context if self.method == "context" else 0
        if (verified is not True or suspected is not False or firmware is not False
                or pending is not False or not math.isfinite(peak)
                or not 0 < peak < min(self.baseline,self.threshold(c))):
            return False
        self.history[c].append(float(peak))
        return True

