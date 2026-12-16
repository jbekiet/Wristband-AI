import unittest
from zipfile import ZipFile
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from scipy.signal import freqz_sos
from .experiments import splits, Fold, Spec
from .signal import reconstruct, filtered, extract, FILTER, NAMES
from .profiles import Personal, alert
from .prepare import CACHE, OUT
from .select import select
from .report import summary


class V2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.b = joblib.load(CACHE)

    def test_original(self):
        with ZipFile("baseline_v1/v1.zip") as z:
            for p in z.namelist():
                self.assertEqual(z.read(p),Path(p).read_bytes(),p)

    def test_partitions(self):
        for o in range(5):
            seen = []
            for training,cal,val in splits(o):
                seen.append(val)
                self.assertEqual(len(set([o,cal,val,*training])),5)
                f = Fold(self.b,training,cal,val)
                b = self.b["low25",2]
                self.assertFalse(np.any((f.use|f.train)&(b.groups==o)))
                self.assertFalse(np.any(b.fall & (f.cal|f.enroll)))
                self.assertFalse(np.any(f.valid & f.enroll))
                self.assertFalse(set(b.user[f.train]) & set(b.user[f.use]))
                self.assertFalse(set(b.user[f.cal]) & set(b.user[f.valid]))
            self.assertEqual(set(seen),set(range(5))-{o})

    def test_causal_prefix(self):
        rng = np.random.default_rng(42)
        raw = np.column_stack((np.arange(201)/50,rng.normal(size=(201,3))))
        raw[103,0] = .4  # late row with an old timestamp
        prefix = reconstruct(raw[:101],4)[0]
        full = reconstruct(raw,8)[0]
        np.testing.assert_array_equal(prefix,full[:100])
        for hz,fn in [(50,lambda x:x),(25,filtered)]:
            x = fn(np.column_stack([prefix,prefix]))
            y = fn(np.column_stack([full,full]))
            np.testing.assert_allclose(extract(x[None],hz),extract(y[None,:2*hz],hz))

    def test_feature_physics(self):
        for hz in [25,50]:
            x = np.zeros((1,2*hz,6))
            x[:,:,2] = 9.81
            f = extract(x,hz)[0]
            self.assertEqual(len(f),len(NAMES))
            np.testing.assert_allclose(f[8:11],0,atol=1e-6)
            x[0,:,0] = np.arange(2*hz)/hz
            self.assertAlmostEqual(extract(x,hz)[0,8],1.)
        _,response = freqz_sos(FILTER,worN=[3,12.5,18],fs=50)
        self.assertGreater(abs(response[0]),.99)
        self.assertLess(abs(response[1]),.01)

    def test_guard(self):
        clear = dict(verified=True,firmware=False,suspected=False,pending=False)
        for method in ["mean","median","context"]:
            p = Personal(method,.65,[.5,.45] if method=="context" else [.5])
            self.assertFalse(p.commit(.4))
            for key,value in clear.items():
                self.assertFalse(p.commit(.4,**{**clear,key:not value}))
            for value in [np.nan,np.inf,-1,.65,.9]:
                self.assertFalse(p.commit(value,**clear))
            for _ in range(24):
                self.assertTrue(p.commit(.3,**clear))
            self.assertEqual(len(p.history[0]),16)
            self.assertAlmostEqual(p.threshold(),.62)
            self.assertFalse(p.commit(.63,**clear))
            if method=="context":
                self.assertEqual(p.threshold(1),.65)
        self.assertTrue(alert(True,False))
        self.assertTrue(alert(False,True))
        self.assertFalse(alert(False,False))

    def test_unseen_no_effect(self):
        # Perturb outer test windows only. Training, calibration and enrollment must agree.
        b = self.b["low25",2]
        s = Spec("low25",2,"full","hybrid",.1,"median")
        def fit():
            f = Fold(self.b,[2,3,4],1,0)
            _,_,thresholds,bundle = f.predict(s)
            return thresholds, bundle["models"]["LR"][-1].coef_, [p.threshold() for p in bundle["profiles"].values()]
        original = fit()
        mask = ((b.groups==0)&~b.enroll)[b.idx]
        saved = b.x[mask].copy()
        try:
            b.x[mask] = 0
            other = fit()
            for v,w in zip(original,other):
                np.testing.assert_allclose(v,w)
        finally:
            b.x[mask] = saved

    def test_annotations(self):
        for b in self.b.values():
            self.assertTrue(b.maxima(b.strict).all())
            self.assertTrue((b.late | ~b.strict).all())
            self.assertTrue(np.all(b.t <= np.array([min(r["accel_seconds"], r["gyro_seconds"]) for r in self.rows])[b.idx]+1e-8))
            self.assertTrue(b.strict[~b.fall[b.idx]].all())

    def test_selection(self):
        _,picked = select(pd.read_csv(OUT/"inner.csv"))
        locked = pd.read_csv(OUT/"locked.csv")
        for frame in [picked,locked]:
            self.assertFalse(frame.name.str.contains("legacy").any())
        cols = ["outer","family","name","q"]
        pd.testing.assert_frame_equal(picked[cols].reset_index(drop=True),locked[cols])
        s = pd.read_csv(OUT/"settings.csv")
        self.assertTrue((s.model_bytes<=65536).all() and (s.ram_bytes<=8192).all())
        for r in locked.itertuples():
            item = s[(s.fold==r.outer)&(s.run==r.family)].iloc[0]
            self.assertEqual((item["name"],item.q),(r.name,r.q))

    def test_evaluation(self):
        pred = pd.read_csv(OUT/"predictions.csv")
        v1 = pd.read_csv("results/predictions.csv").set_index("key")
        for run,d in pred.groupby("run"):
            self.assertEqual(set(d.key),set(v1.index))
            self.assertEqual(len(d),752)
            self.assertTrue((d.alarm==(d.margin>=0)).all())
            self.assertTrue(((d.fall&d.alarm)==d.latency.notna()).all())
            self.assertTrue((d.latency.dropna()>=0).all())
            self.assertTrue((~d.alarm|d.extended).all())
            if run.startswith("V1-"):
                col = "generalized" if run=="V1-IF" else "personalized"
                self.assertTrue((d.set_index("key").loc[v1.index].alarm==v1[col]).all())
        m = summary(pred[pred.run=="V1-personal"])
        self.assertAlmostEqual(m["f2"],5*149/(5*149+4*201+36))

