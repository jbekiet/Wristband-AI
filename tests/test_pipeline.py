import tempfile
import unittest
from pathlib import Path
import numpy as np
from fallband.data import load, read_sensor, features
from fallband.model import Profile, role, metrics, train
from fallband.export import pack, replay
from fallband.stream import Detector


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.x, cls.times = load()

    def test_inventory(self):
        self.assertEqual(len(self.rows), 969)
        self.assertEqual(sum(r["fall"] for r in self.rows), 350)
        self.assertEqual(sum(r["user"] >= 21 for r in self.rows), 157)
        for r, x, t in zip(self.rows, self.x, self.times):
            self.assertEqual(x.shape, (len(t), 8))
            self.assertTrue(np.isfinite(x).all())
            self.assertTrue(np.allclose(np.diff(t), .5))
            self.assertTrue(np.any((t >= r["start"]) & (t <= r["end"])))

    def test_bad_data(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "a.csv"
            for step, v in [(.02, 1), (.02, "nan"), (.1, 9.8)]:
                p.write_text("accel_time_list,accel_x_list,accel_y_list,accel_z_list\n"
                             f"0,0,0,{v}\n{step},0,0,{v}\n")
                with self.assertRaises(ValueError):
                    read_sensor(p, "accel")

    def test_splits(self):
        evaluated = []
        for fold in range(5):
            users = {k: set() for k in ("train", "calibrate", "enroll", "test")}
            for r in self.rows:
                k = role(r, fold)
                if k == "unused":
                    continue
                users[k].add(r["user"])
                if k == "test":
                    evaluated.append(r["key"])
                    self.assertTrue(r["fall"] or r["rep"] > 1)
                else:
                    self.assertFalse(r["fall"])
                    if k == "enroll":
                        self.assertEqual(r["rep"], 1)
            self.assertEqual(users["enroll"], users["test"])
            self.assertFalse(users["train"] & users["calibrate"])
            self.assertFalse((users["train"] | users["calibrate"]) & users["test"])
        self.assertEqual(len(evaluated), 752)
        self.assertEqual(len(set(evaluated)), 752)

    def test_fail_closed(self):
        p = Profile(.65, .5)
        self.assertFalse(p.observe(.4))
        self.assertFalse(p.observe(.4, verified_normal=True, suspected_fall=True))
        self.assertFalse(p.observe(.4, suspected_fall=False))
        for v in (.65, .8, float("nan"), -1):
            self.assertFalse(p.observe(v, verified_normal=True, suspected_fall=False))
        self.assertEqual(len(p.history), 0)
        for _ in range(30):
            self.assertTrue(p.observe(.35, verified_normal=True, suspected_fall=False))
        self.assertEqual(len(p.history), 16)
        self.assertAlmostEqual(p.threshold, .62)
        self.assertFalse(p.observe(.63, verified_normal=True, suspected_fall=False))
        self.assertEqual(Profile(.65, .5).threshold, .65)

    def test_features(self):
        a = np.arange(100)[None]
        np.testing.assert_allclose(features(a, a), [[0, 99, np.std(a), 1, 49.5, 99, np.std(a), 1]])

    def test_binary(self):
        x = np.vstack(self.x[:10])
        m = train(x)
        np.testing.assert_allclose(replay(pack(m), x), -m.score_samples(x), atol=1e-7)

    def test_metrics(self):
        m = metrics([1, 1, 0, 0, 0], [1, 0, 1, 0, 0])
        self.assertEqual(m["specificity"], 2/3)
        self.assertEqual(m["fpr"], 1/3)
        self.assertEqual(m["f1"], .5)
        self.assertIsNone(metrics([0], [0])["sensitivity"])

    @unittest.skipUnless(Path("results/forest.joblib").exists(), "Run pipeline first")
    def test_stream(self):
        d = Detector()
        out = [d.push([0, 0, 9.8], [0, 0, 0]) for _ in range(125)]
        self.assertEqual([i for i, v in enumerate(out) if v], [99, 124])
        self.assertEqual(out[99], out[124])
        self.assertFalse(d.profile.history)
        d.reset()
        self.assertIsNone(d.push([0, 0, 9.8], [0, 0, 0]))
