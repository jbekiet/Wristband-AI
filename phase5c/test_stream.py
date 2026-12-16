"""Run after preparation, nested execution and independent verification."""
import json
import unittest
import joblib
import numpy as np
import pandas as pd
from phase5b.core import Inputs,admissible
from phase5b.run import inner,choose
from external4.frozen import to50
from phase2.signal import reconstruct
from .prepare import OUT,PRIOR,snapshots,check
from .run import Replay,candidates
from .stream import Detector,SampleFeed,RATES,PATHS,Native238,weda_blocks,top3


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = Inputs()
        cls.config = pd.read_csv(OUT/'config.csv')
        cls.pred = pd.read_csv(OUT/'predictions.csv')

    def test_locks_and_splits(self):
        check()
        d = self.data
        self.assertEqual(d.m.groupby('component').fold.nunique().max(),1)
        self.assertTrue(set(d.m.component[d.trial]).isdisjoint(d.m.component[~d.trial]))
        for k in range(5):
            cal = (k+1)%5
            test = d.fold==k
            for masks in inner(d,~test,cal):
                d.check(*masks,test,d.fold==cal)
            chosen = choose(pd.read_csv(OUT/f'inner_{k}.csv'))
            self.assertEqual(chosen,self.config.query('selected and fold==@k').cell.item())

    def test_native_prefix(self):
        rng = np.random.default_rng(6)
        x = rng.integers(-8000,8000,(1190,6))
        state = Native238()
        blocks = []
        for i,b in enumerate(x.reshape(-1,119,6),1):
            blocks.append(state.push(b))
            np.testing.assert_allclose(np.vstack(blocks),to50(x[:119*i]),atol=1e-11)

    def test_receipt_prefix(self):
        times = np.array([0,.25,.6,.4,1.6,2.1,2.4,2.7,3.1])
        a = np.column_stack([times,np.random.default_rng(1).normal(size=(len(times),3))])
        b = np.vstack(list(weda_blocks(a,a)))
        np.testing.assert_allclose(b[:,:3],reconstruct(a,6)[0],atol=1e-12)
        a[-2:,1:] += 50
        np.testing.assert_array_equal(np.vstack(list(weda_blocks(a,a)))[:100],b[:100])

    def test_no_future_or_endpoint(self):
        blocks = np.random.default_rng(7).normal(size=(11,25,6))*4
        blocks[:,:,2] += 10
        a = list(snapshots(blocks))
        blocks[8:] *= 4
        changed = list(snapshots(blocks))
        short = list(snapshots(blocks[:8]))
        for i in range(2):
            for j in range(2):
                np.testing.assert_array_equal(a[i][j][:5],short[i][j])
                np.testing.assert_array_equal(a[i][j][:5],changed[i][j][:5])

    def test_top3(self):
        v = np.zeros((5,20),dtype=float)
        v[:,0] = np.arange(5)
        v[:,1] = [6,7,7,6,5]
        self.assertEqual(top3(v)[0],1)
        self.assertEqual(top3(v[1:])[0],2)

    def test_live_all_paths(self):
        d = self.data
        i = d.ids((d.ds=='W')&d.y)[0]
        raw = joblib.load(PRIOR/'w_raw.joblib')[d.m.key[i]]
        blocks = list(weda_blocks(*raw))
        for rate in RATES:
            r = Replay(d,rate)
            sl = slice(r.start[i],r.start[i]+r.n[i])
            for path in PATHS:
                cfg = self.config[(self.config.fold==d.fold[i])&(self.config.cell==rate+'-'+path)].iloc[0]
                model = joblib.load(cfg.model)['model']
                live = Detector(rate,path,model,cfg.cut)
                scores = np.full(len(r.single),-1.)
                x = r.single if path=='single' else r.rolling
                scores[sl] = model.predict_proba(x[sl])[:,1]
                expected = r.evidence(scores,path)[2][sl]
                out = [live.push(b) for b in blocks]
                self.assertFalse(any(z['ready'] for z in out[:3]))
                np.testing.assert_allclose([z['evidence'] for z in out[3:]],expected,atol=1e-12)

    def test_confirmation_reset_and_firmware(self):
        class Constant:
            def predict_proba(self,x):
                return np.array([[.1,.9]])
        live = SampleFeed(Detector('wide50','confirm',Constant(),.7))
        sample = np.array([22.,0,0,0,0,0])
        for i in range(99):
            self.assertTrue(live.push(sample,True)['issued'])
        self.assertFalse(live.push(sample)['issued'])
        for i in range(24):
            self.assertFalse(live.push(sample)['edge'])
        self.assertTrue(live.push(sample)['edge'])
        for i in range(25):
            self.assertFalse(live.push(sample)['edge'])

    def test_profile_rules(self):
        e = pd.read_csv(OUT/'enrollment.csv')
        self.assertFalse(e.duplicated(['user','rate','pool','category']).any())
        self.assertEqual(set(e.key),set(self.data.m.key.iloc[list(candidates(self.data))]))
        self.assertTrue(set(e.key).isdisjoint(self.pred.key))
        np.testing.assert_array_equal(e.accepted,e.physical_ok & admissible(e.score,e.score))
        self.assertTrue(e['shift'].between(0,.020001).all())
        p = self.pred.pivot(index=['cell','id'],columns='rule',values='cut')
        self.assertTrue(((p.P<=p.G)&(p.P>.35)).all())

    def test_coverage(self):
        self.assertEqual(len(self.pred),2884*20)
        self.assertTrue((self.pred.groupby('id').selected.sum()==2).all())
        self.assertFalse((self.pred.alarm & ~self.pred.passed).any())
        self.assertFalse((self.pred.passed & ~self.pred.triggered).any())
        a = json.loads((OUT/'verification.json').read_text())
        self.assertEqual((a['trials'],a['mismatches']),(2884,0))
        self.assertEqual(a['hops'],self.pred.query("selected and rule=='P'").ticks.sum())


