"""Unit and end-to-end checks, including all archived outer models."""
import unittest
import joblib
import numpy as np
import pandas as pd
from external4.frozen import digest
from phase5a.build import integrity
from .core import Inputs,Cell,admissible,eligible,balanced,global_cut,personal_shift
from .prepare import lock,metadata,process
from .audit_w import OUT,shared,components
from .run import experiments,inner,choose
from .metrics import metrics,samples


class TestStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = Inputs()

    def test_lock(self):
        integrity()
        lock()

    def test_audit(self):
        raw = np.arange(110*6,dtype='<i2').reshape(-1,6)
        s = dict(a=raw[:60].tobytes(),b=raw[35:90].tobytes(),c=raw[89:].tobytes())
        edges = shared(s)
        self.assertEqual(sorted(edges.rows),[1,25])
        self.assertEqual(len(set(components(s,edges))),1)
        self.assertEqual(len(pd.read_csv(OUT/'weda_edges.csv')),0)
        self.assertEqual(len(metadata()),3190)

    def test_splits(self):
        d = self.d
        for scenario,k,dev,test,cf in experiments(d):
            d.check(dev,test)
            for fit,cal,val in inner(d,dev,cf):
                d.check(fit,cal,val,test,dev&(d.fold==cf))
                self.assertTrue(np.array_equal(fit|cal|val,dev&(d.fold!=cf)))
            if k==-1:
                self.assertFalse(set(d.ds[dev])&set(d.ds[test]))

    def test_weights(self):
        m = self.d.m[self.d.trial].copy()
        m['w'] = balanced(m)
        self.assertAlmostEqual(*m.groupby('ds').w.sum())
        for _,g in m.groupby('ds'):
            self.assertLess(g.groupby('user').w.sum().std(),1e-10)
        for _,g in m.groupby(['user','fall']):
            a = g.groupby('component').w.sum()
            self.assertAlmostEqual(a.max(),a.min())

    def test_gate(self):
        good = dict(verified=True,firmware=False,suspected=False,pending=False)
        self.assertTrue(eligible(10,1,**good))
        self.assertFalse(eligible(10,1))
        for key in good:
            self.assertFalse(eligible(10,1,**{**good,key:not good[key]}))
        for a,g in [(np.nan,1),(25,1),(10,8),(10,np.inf)]:
            self.assertFalse(eligible(a,g,**good))
        for score in [-1,0,.35,.8,np.inf,np.nan]:
            self.assertFalse(admissible(score,.1))
            self.assertFalse(admissible(.1,score))
        self.assertTrue(admissible(.1,.2))
        self.assertEqual(personal_shift([]),0)
        self.assertTrue(0<personal_shift([.05]*8)<.04)
        self.assertEqual(global_cut(np.zeros(4),np.ones(4)),.4)
        self.assertGreater(global_cut(np.ones(30)*.5,np.ones(30)),.5)

    def test_streaming(self):
        x = np.random.default_rng(505).normal(size=(250,6))
        x[:,2] += 9.81
        x[38,2] += 80
        for mode in ['low25','wide50']:
            first = process(x[:175],mode)
            later = process(x,mode)
            np.testing.assert_array_equal(first[0],later[0])
            scaled = process(x*np.array([2]*3+[.5]*3),mode)
            np.testing.assert_allclose(later[0][20:],scaled[0][20:],rtol=1e-5,atol=1e-6)
            self.assertEqual(len(first[1]),40)

    def test_saved_models(self):
        d = self.d
        p = pd.read_csv(OUT/'predictions.csv')
        sizes = pd.read_csv(OUT/'resources.csv')
        self.assertEqual(len(sizes),84)
        self.assertTrue((sizes.ram<=8192).all() and (sizes.storage<=65536).all())
        self.assertEqual(len(p),2884*2*24)
        for sc,k,dev,test,cf in experiments(d):
            h = p[(p.scenario==sc)&(p.outer==k)]
            self.assertTrue((h.groupby('key').primary.sum()==1).all())
            self.assertTrue((h.groupby('key').chosen.sum()==4).all())
            table = pd.read_csv(OUT/f'{sc}_{k}_inner.csv')
            self.assertEqual(set(h[h.primary].cell),{choose(table)})
            for r in sizes[(sizes.scenario==sc)&(sizes.outer==k)].itertuples():
                path = OUT/'models'/f'{sc}_{k}_{r.cell}.joblib'
                self.assertEqual(digest(path),r.sha256)
                bundle = joblib.load(path)
                self.assertEqual(bundle['protocol'],digest('phase5b/PROTOCOL.md'))
                c = Cell(d,*r.cell.split('-'))
                rf,cut = bundle['model'],bundle['cut']
                self.assertAlmostEqual(c.calibrate(rf,dev&(d.fold==cf)),cut)
                ids,s,change,med,idx,accepted = c.predict(rf,cut,test)
                self.assertTrue(np.all(admissible(accepted,rf.predict_proba(c.vector(idx))[:,1]))
                                if len(idx) else True)
                self.assertFalse(set(idx)&set(ids))
                for rule in 'GP':
                    g = h[h.cell==r.cell+'-'+rule]
                    np.testing.assert_array_equal(g.key,d.m.key.iloc[ids])
                    np.testing.assert_allclose(g.score,s,atol=1e-12)
                    np.testing.assert_allclose(g.cut,cut-(change if rule=='P' else 0))
                    np.testing.assert_array_equal(g.margin>=0,s>=cut-(change if rule=='P' else 0))

    def test_bootstrap(self):
        g = pd.DataFrame(dict(user=['W1','W1','S1','S1'],fall=[True,False,True,False],
                              margin=[.1,.1,-.2,-.2]))
        people,w = samples(g)
        result = metrics(g,people,w[:2])
        np.testing.assert_allclose(result[:,10],.5)
        np.testing.assert_allclose(result[:,11],.5)

