"""Streaming Python reference for aligned, calibrated 50 Hz samples."""
import json
from pathlib import Path
import joblib
import numpy as np

from .data import features
from .model import Profile


class Detector:
    def __init__(self, directory=Path("results")):
        # Load only files from a trusted training run.
        self.model = joblib.load(directory / "forest.joblib")
        meta = json.loads((directory / "forest.json").read_text())
        self.profile = Profile(meta["baseline"], meta["center"])
        self.reset()

    def reset(self):
        """Clear movement history at a recording boundary or sampling gap."""
        self.buffer = np.empty((2, 100), dtype="f4")
        self.count = 0

    def push(self, accel, gyro):
        sample = np.asarray([accel, gyro], dtype=float)
        if sample.shape != (2, 3) or not np.isfinite(sample).all():
            self.reset()
            raise ValueError("Expected two finite SI triples")
        self.buffer[:, self.count % 100] = np.linalg.norm(sample, axis=1)
        self.count += 1
        if self.count < 100 or self.count % 25:
            return None
        a, g = np.roll(self.buffer, -self.count % 100, axis=1).astype(float)
        peak = float(-self.model.score_samples(features(a[None], g[None]))[0])
        return peak, peak >= self.profile.threshold
