"""Run after the diagnostics to check the delivered experiment."""
import unittest
import numpy as np
import pandas as pd
from phase2.signal import NAMES
from .build import DEST, MAP, integrity, stretch
from .scores import RUN


def read(name):
    return pd.read_csv(DEST/(name+'.csv'),low_memory=False)


class Diagnostics(unittest.TestCase):
    def test_prior_lock(self):
        integrity()

    def test_rates(self):
        x = np.repeat(np.arange(3),20*6).reshape(-1,6)
        np.testing.assert_array_equal(stretch(x),np.repeat(np.arange(3),25*6).reshape(-1,6))

    def test_identity_isolation(self):
        d = read('identity_split')
        self.assertEqual(len(d),2884)
        for field in ['user','component','key']:
            self.assertEqual(d.groupby(field).identity_fold.nunique().max(),1)
        for _,g in d.groupby(['dataset','identity_fold']):
            self.assertEqual(set(g.shared.dropna()),set(MAP))
        s = read('signals')
        enrolled = s[s.enroll]
        self.assertFalse(enrolled.fall.any())
        self.assertFalse(set(enrolled.component)&set(d.component))
        self.assertEqual(set(enrolled.user),set(d.user))

    def test_replay(self):
        original = read('replay').query("mode=='original'")
        prior = pd.read_csv('results_v3/predictions.csv')
        ext = pd.read_csv('results_v4/external/joined.csv')
        for (ds,k),g in original.groupby(['dataset','fold']):
            self.assertEqual(set(g.model),set(RUN))
            self.assertTrue((g.groupby('key').size()==3).all())
            for name,v in g.groupby('model'):
                if ds=='W':
                    truth = prior[(prior.fold==k)&(prior.run==RUN[name])].set_index('key').anywhere
                else:
                    truth = ext[(ext.fold==k)&(ext.run==name)].set_index('key').alarm
                self.assertEqual(set(truth.index),set(v.key))
                np.testing.assert_array_equal(v.margin>=0,truth.loc[v.key])
        self.assertEqual(len(original),3*(280+2*2132))

    def test_all_features(self):
        g = read('distributions')
        for _,v in g[g.scope!='physical'].groupby(['fall','scope']):
            self.assertEqual(set(v.feature),set(NAMES))
        self.assertTrue(g.KS.between(0,1+1e-10).all())
        p = read('paths')
        np.testing.assert_allclose(p.root+p[NAMES].sum(axis=1),p.score,atol=1e-10)

    def test_outputs(self):
        self.assertEqual(len(read('identity')),4*3*2*2)
        self.assertEqual(len(read('performance')),2*2*3*4)
        for name in ['features','discrimination','motion','identity']:
            self.assertEqual((DEST/(name+'.png')).read_bytes()[:8],bytes.fromhex('89504e470d0a1a0a'))

