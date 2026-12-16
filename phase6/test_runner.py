"""Artifact-level invariants plus incremental equivalence tests."""
import unittest
from .search import *
from .stream import Stream,rounded,vectors,history,filter_grid
from .data import names,REPS
from phase5e.temporal import RULES,release
from phase5b.core import admissible


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = dataset()
        cls.grid = joblib.load(E/'grid.bin',mmap_mode='r')
        cls.cfg = pd.read_csv(S/'finalists.csv')

    def test_integrity(self):
        check()
        self.assertEqual(len(grid()),78)
        self.assertEqual(len(self.cfg),77)

    def test_partitions(self):
        d = self.r.d
        self.assertEqual(d.m.groupby('component').fold.nunique().max(),1)
        self.assertTrue(set(d.m.component[d.trial]).isdisjoint(d.m.component[~d.trial]))
        for tag,(dev,test,cf) in cases(d).items():
            cal = dev&(d.fold==cf)
            d.check(test,cal,dev&~cal)
            for fit,c,v in inner(d,dev,cf):
                d.check(fit,c,v,test,cal)
                plan = get_plan(self.r,fit)
                for selected in plan[1].values():
                    self.assertTrue((fit&d.trial)[list(selected)].all())

    def test_temporal_prefix_reset(self):
        rng = np.random.default_rng(1)
        x,y = rng.random(21),rng.random(11)
        for rule in RULES:
            def values(s,n):
                return next(temporal(s,np.array(n),[rule]))[1]
            z = values(np.r_[x,y],[21,11])
            np.testing.assert_allclose(z[:10],values(x[:10],[10]),atol=1e-12)
            np.testing.assert_allclose(z[21:],values(y,[11]),atol=1e-12)
        for step in [100,250,500]:
            k = 500//step
            z,n = release(np.arange(2*(1+3*k)),np.array([1+3*k]*2),step)
            np.testing.assert_array_equal(n,[4,4])
            np.testing.assert_array_equal(z[:4],np.arange(4)*k)

    def test_robust_gate(self):
        for tag in cases(self.r.d):
            p = pd.read_csv(S/tag/'enrollment.csv')
            self.assertTrue(set(p.key).isdisjoint(self.r.d.m.key[self.r.d.trial]))
            self.assertTrue((p.robust<=p.personal+1e-9).all())
            a = p[p.accepted]
            self.assertTrue((admissible(a.raw,a.raw)&(a.evidence<.35)).all())

    def test_bundle(self):
        for row in self.cfg.drop_duplicates('file').itertuples():
            self.assertEqual(row.sha256,digest(row.file))
            b = joblib.load(row.file)
            self.assertEqual(b['order'],names(row.rep))
            self.assertTrue(row.storage<65536 and row.ram<8192)
            idx = np.flatnonzero(self.r.tick>=2)[:10]
            x = self.r.x[row.rep][idx]
            np.testing.assert_array_equal(predict(b,x),predict(joblib.load(row.file),x))
            with self.assertRaises(ValueError):
                predict(b,x*np.nan)
            self.assertTrue(np.isfinite(predict(rounded(b),x)).all())

    def test_live(self):
        for row in self.cfg.query("cell=='primary'").itertuples():
            b = joblib.load(row.file)
            feed = Stream(b)
            ids,n,s,ev = joblib.load(S/row.tag/'scores'/(row.choice+'.bin'))
            trace = [feed.push(x) for x in self.grid[ids[0]]]
            a = [q for q in trace if q['status']=='ready']
            self.assertEqual(len(a),n[0])
            np.testing.assert_allclose([q['evidence'] for q in a],ev[:n[0]],atol=1e-6)
            self.assertEqual([q['decision'] for q in a],(ev[:n[0]]>=b['cut']).tolist())
            self.assertTrue(feed.push(None,True)['issued'])
            self.assertEqual(feed.push(np.full(6,np.nan))['status'],'invalid')
            for x in self.grid[ids[0]][:history(row.rep)-1]:
                self.assertIsNone(feed.push(x)['decision'])

    def test_shapes(self):
        for rep in REPS:
            w = filter_grid(self.grid[0])
            n = history(rep)
            x = vectors(w[np.arange(n,len(w)+1,25)[:,None]+np.arange(-n,0)],rep)
            idx,_ = self.r.segment(rep,np.array([0]))
            np.testing.assert_allclose(x,self.r.x[rep][idx],atol=1e-5)

    def test_decisions(self):
        for f in [S/'pred.csv',E/'predictions.csv']:
            p = pd.read_csv(f)
            self.assertTrue((p.alarm==(p.margin>=0)).all())
            self.assertTrue((p.alarm==(p.episodes>0)).all())
        for k in range(5):
            f = pd.read_csv(E/f'inner{k}.csv')
            self.assertEqual(select(f),json.loads((E/f'choices{k}.json').read_text())['selected'])



    def test_live_coverage(self):
        t = pd.read_csv(S/'live.csv')
        self.assertEqual(t.changed.sum(),0)
        self.assertEqual(t.trials.sum(),5768)
        self.assertLess(t.max_error.max(),1e-5)

    def test_enrollment_and_roc(self):
        a = pd.read_csv(S/'pooled/metrics.csv')
        q = a[['tpr01','tpr025','tpr05','tpr075','tpr10']].to_numpy()
        self.assertTrue((np.diff(q,axis=1)>=0).all())
        self.assertTrue((a.tp+a.fp+a.tn+a.fn==a.recordings).all())
        self.assertEqual(set(pd.read_csv(S/'arithmetic.csv').query("cell=='primary'").changed),{0})

    def test_circular_and_invalid(self):
        x = self.grid[0]
        for row in self.cfg.drop_duplicates('rep').itertuples():
            b = joblib.load(row.file)
            feed = Stream(b)
            n = feed.n
            y = filter_grid(x)
            for i,u in enumerate(x):
                q = feed.push(u)
                if q['status']=='ready':
                    np.testing.assert_allclose(feed.buffer[(np.arange(n)+feed.head)%n],y[i+1-n:i+1])
            for bad in [None,np.zeros(5),np.full(6,np.inf),np.full(6,np.nan)]:
                self.assertEqual(feed.push(bad)['status'],'invalid')
                self.assertEqual(feed.seen,0)
                self.assertTrue(feed.push(bad,True)['issued'])

