from pathlib import Path
from zipfile import ZipFile
import unittest
import pandas as pd
import numpy as np
from phase2.experiments import splits
from .core import OUT,V2,POLICIES,Profile,combined_alert,Replay,data
from .select import choose_models,locks
from .report import at,bootstrap


class PhaseThree(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pred = pd.read_csv(OUT/"predictions.csv")

    def test_prior_artifacts(self):
        with ZipFile("baseline_v2/v2.zip") as z:
            for path in z.namelist():
                self.assertEqual(z.read(path),Path(path).read_bytes(),path)

    def test_reference(self):
        original = pd.read_csv(V2/"predictions.csv")
        for old,new in [("RF","direct_general"),("hybrid","hyb_personal")]:
            ref = original[original.run==old].set_index("key")
            d = self.pred[self.pred.run==new].set_index("key").loc[ref.index]
            self.assertTrue((d.alarm==ref.alarm).all())
            np.testing.assert_allclose(d.margin,ref.margin,atol=1e-7)
            np.testing.assert_allclose(d.latency,ref.latency,equal_nan=True)

    def test_nested_groups_and_locks(self):
        g = pd.read_csv(OUT/"inner_rf.csv")
        p = pd.read_csv(OUT/"inner_profiles.csv")
        saved = pd.read_csv(OUT/"locked.csv")
        for o in range(5):
            for j,(train,c,v) in enumerate(splits(o)):
                self.assertEqual(len(set([*train,c,v,o])),5)
                for frame in (g,p):
                    sub = frame[(frame.outer==o)&(frame.inner==j)]
                    self.assertTrue(len(sub)>0 and (sub.training==str(train)).all())
                    self.assertTrue((sub.cal==c).all() and (sub.val==v).all())
            expected = pd.DataFrame(locks(g,p,o,choose_models(g,o)))
            pd.testing.assert_frame_equal(saved[saved.outer==o].reset_index(drop=True),expected)

    def test_guards(self):
        normal = dict(verified=True,firmware=False,suspected=False,pending=False)
        for name,method in POLICIES.items():
            if name=="general":
                continue
            p = Profile(method,.8,[.5,.5])
            v,g = np.array([.3,.1]),np.array([0.,3.])
            self.assertFalse(p.commit(v,g))
            for k,flag in normal.items():
                self.assertFalse(p.commit(v,g,**{**normal,k:not flag}))
            for invalid in [np.nan,np.inf,.8,.9,-.4]:
                self.assertFalse(p.commit(np.array([invalid,.2]),g,**normal))
            self.assertFalse(p.accepted)
            for _ in range(19):
                self.assertTrue(p.commit(v,g,**normal))
            self.assertEqual(len(p.history[0]),16)
            self.assertAlmostEqual(p.cut(0),.8-method.cap)
            self.assertFalse(p.commit(np.array([.795,.2]),g,**normal))
            if method.kind=="context":
                self.assertEqual(p.cut(1),.8)
                # Lower personal alarm before a larger, otherwise safe active peak.
                self.assertFalse(p.commit(np.array([.79,.799]),g,**normal))
        self.assertTrue(combined_alert(True,False))
        self.assertTrue(combined_alert(False,True))

    def test_sequential(self):
        d = pd.read_csv(OUT/"feedback.csv").sort_values(["run","seed","user","step"])
        s = pd.read_csv(OUT/"sequential.csv")
        keys = ["run","seed","key"]
        paired = d.merge(s,on=keys,validate="one_to_one",suffixes=("","_eval"))
        self.assertEqual(len(paired),2*20*752)
        self.assertFalse((paired.accepted & (paired.alarm|paired.fall|~paired.verified|
                         (paired.peak>=paired.base))).any())
        self.assertFalse((paired.alarm_eval & ~paired.alarm).any())
        self.assertFalse((paired.verified==paired.fall).any())
        for col in ("quiet","active"):
            after = d["next_"+col]
            self.assertTrue((after[~d.accepted]==d.loc[~d.accepted,col]).all())
            prior = d.groupby(["run","seed","user"])["next_"+col].shift()
            mask = prior.notna()
            np.testing.assert_allclose(prior[mask],d.loc[mask,col])
        self.assertTrue((s.groupby(keys[:2]).size()==752).all())

    def test_feedback_cannot_affect_current_prediction(self):
        # Change only the verification for the first trial, keeping its window data.
        from types import SimpleNamespace
        mock = Replay.__new__(Replay)
        mock.valid = np.ones(2,bool)
        mock.b = SimpleNamespace(user=np.array([1,1]),fall=np.array([False,False]),
                                 begin=np.array([0,1]),count=np.array([1,1]))
        mock.scores = np.array([.3,.3])
        mock.gyro = np.array([.1,.1])
        def simulate():
            return mock.sequential({1:Profile(POLICIES["mean-0-4"],.8,[.5,.5])},0)
        m,log = simulate()
        i = log[0]["trial"]
        mock.b.fall[i] = True
        changed,_ = simulate()
        self.assertEqual(m[i],changed[i])
        self.assertNotEqual(m[1-i],changed[1-i])

    def test_trials_and_storage(self):
        rows,b = data()
        keys = {r["key"] for i,r in enumerate(rows) if not b.enroll[i]}
        for _,g in self.pred.groupby("run"):
            self.assertEqual(len(g),752)
            self.assertEqual(set(g.key),keys)
            self.assertTrue(((g.margin>=0)==g.alarm).all())
        s = pd.read_csv(OUT/"settings.csv")
        self.assertTrue((s.storage<=65536).all() and (s.ram<=8192).all())
        self.assertTrue((s.ram>0).all() and (s.nodes>0).all())

    def test_curve_and_cluster_estimates(self):
        x,y = np.array([0,.2,.2,1]),np.array([0,.3,.5,1])
        self.assertEqual(at(x,y,.2),.5)
        self.assertEqual(at(y,x,.5,True),.2)
        self.assertAlmostEqual(at(x,y,.1),.15)
        d = self.pred[self.pred.run=="direct_general"]
        users = np.sort(d.user.unique())
        calc = bootstrap(d,users,np.ones((1,len(users)),int))
        metrics = pd.read_csv(OUT/"metrics.csv").set_index("run").loc["direct_general"]
        for name,num in calc.items():
            self.assertAlmostEqual(metrics[name],num[0])

