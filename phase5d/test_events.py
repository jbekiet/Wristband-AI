"""Reproducibility, partition isolation, event inputs and safeguards."""
import unittest
import json
import joblib
import pandas as pd
import numpy as np
from phase5c.prepare import native,PRIOR
from phase5c.stream import SampleFeed,weda_blocks,Ring
from phase5b.core import Inputs,admissible
from phase5b.run import inner
from phase5c.run import calibrate
from external4.frozen import digest
from .features import OUT,OLD,check,event,Live
from .train import Events,Bags,halves,activity
from .run import choose


def read(name):
    return pd.read_csv(OUT/(name+'.csv'))


class EventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = Inputs()
        cls.r = Events(cls.d)
        cls.c = read('config')
        cls.p = read('predictions')

    def test_freeze_splits(self):
        check()
        d = self.d
        self.assertTrue(d.m.key.is_unique)
        self.assertTrue(set(d.m.component[d.trial]).isdisjoint(d.m.component[~d.trial]))
        for k in range(5):
            c = (k+1)%5
            d.check(d.fold==k,d.fold==c,(d.fold!=k)&(d.fold!=c))
            for masks in inner(d,d.fold!=k,c):
                d.check(*masks,d.fold==k,d.fold==c)
            self.assertEqual(choose(read(f'inner_{k}')),self.c.query('fold==@k and selected').cell.item())

    def test_mining_isolation(self):
        d = self.d
        logs = read('mining')
        for (k,j,kind),g in logs.groupby(['outer','stage','kind']):
            cf = (k+1)%5
            fit = (d.fold!=k)&(d.fold!=cf) if j==3 else list(inner(d,d.fold!=k,cf))[j][0]
            self.assertTrue((fit & d.trial)[g.id].all())
            a,b = halves(d,fit)
            d.check(a,b)
            for part,held in [(0,b),(1,a)]:
                self.assertTrue(held[g.id[g.half==part]].all())
            pos = g.category=='fall'
            self.assertEqual(set(g.id[pos]),set(d.ids(fit & d.y & (d.ds=='F'))))
            self.assertFalse(d.y[g.id[~pos]].any())
            self.assertTrue((g.hop.to_numpy()<self.r.n[g.id]).all())
            for cat in ['jump','jog','shake','table']:
                group = g[g.category==cat]
                self.assertEqual(group.used.sum(),(len(group)+1)//2)
                self.assertTrue(all(activity(d.m.key[i])==cat for i in group.id))

    def test_intensity(self):
        d = self.d
        groups = read('strata')
        for k,g in groups.groupby('fold'):
            fit = (d.fold!=k)&(d.fold!=(k+1)%5)
            lo,hi = self.r.bounds(fit)
            np.testing.assert_allclose(g.lower,lo)
            np.testing.assert_allclose(g.upper,hi)
            self.assertTrue((g[g.impact=='low'].peak<=lo+1e-5).all())
        self.assertEqual(groups.groupby('user').motion.nunique().max(),1)

    def test_live_causality(self):
        rng = np.random.default_rng(55)
        blocks = rng.normal(size=(9,25,6))
        blocks[:,:,2] += 9.81
        def stream(q):
            ring = Ring('wide50')
            w = np.stack([x for b in q if (x:=ring.push(b)) is not None])
            return event(w)[0]
        z = stream(blocks)
        blocks[6:] *= 3
        np.testing.assert_array_equal(z[:3],stream(blocks[:6]))
        np.testing.assert_array_equal(z[:3],stream(blocks)[:3])
        w = blocks[:4].reshape(1,100,6)
        a = event(w,True)[0]
        w[:,:,:3] *= 2
        np.testing.assert_allclose(a,event(w,True)[0],atol=1e-6)
        self.assertEqual(a.shape,(1,60))

    def test_model_bundles(self):
        d,r = self.d,self.r
        self.assertEqual(len(self.c),70)
        for c in self.c.itertuples():
            self.assertEqual(digest(c.model),c.sha256)
            b = joblib.load(c.model)
            self.assertEqual(b['protocol'],digest('phase5d/PROTOCOL.md'))
            self.assertLessEqual(c.storage,65536)
            self.assertLessEqual(c.max_checks,96)
            cal = d.fold==(c.fold+1)%5
            scores = r.infer(b['model'],b['kind'],cal&~d.y&d.trial)
            self.assertAlmostEqual(c.cut,calibrate(r,scores,c.cell.split('-')[1],cal))

    def test_firmware_and_no_peak_veto(self):
        class Tiny:
            def predict_proba(self,x):
                return np.array([[.2,.8]])
        detector = SampleFeed(Live(dict(model=Tiny(),kind='sequence',confirm=True,cut=.7)))
        q = np.array([0,0,9.81,0,0,0])
        for i in range(99):
            self.assertTrue(detector.push(q,firmware=True)['issued'])
        self.assertFalse(detector.push(q)['issued'])
        for i in range(24):
            self.assertFalse(detector.push(q)['edge'])
        self.assertTrue(detector.push(q)['edge'])

    def test_enrollment(self):
        e = read('enrollment')
        self.assertTrue(set(e.key).isdisjoint(self.p.key))
        self.assertFalse(e.duplicated(['variant','user','category']).any())
        np.testing.assert_array_equal(e.accepted,e.physical_ok & admissible(e.score,e.score))
        self.assertTrue(e['shift'].between(0,.020001).all())
        g = self.p.pivot(index=['id','cell'],columns='rule',values='cut')
        self.assertTrue(((g.P<=g.G)&(g.P>.35)).all())

    def test_outcomes(self):
        p = self.p
        self.assertEqual(len(p),2884*28)
        self.assertEqual(p.groupby('key').selected.sum().min(),2)
        self.assertEqual(p.groupby('key').selected.sum().max(),2)
        ref = pd.read_csv(OLD/'metrics.csv').query("cell=='selected' and unit=='record'")
        new = read('metrics').query("cell=='5C' and unit=='record'")
        cols = ['sens','spec','f1','f2','auc','ap','tpr05']
        for name,g in ref.groupby(['source','rule']):
            a,b = name
            np.testing.assert_allclose(g[cols],new.query('source==@a and rule==@b')[cols])
        v = json.loads((OUT/'verification.json').read_text())
        self.assertEqual((v['trials'],v['mismatches'],v['hops']),(2884,0,94888))

