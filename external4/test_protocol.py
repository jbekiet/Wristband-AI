import unittest
import numpy as np
import pandas as pd
from scipy.signal import freqz_sos
from .frozen import fresh,forests,FOLDS,AA,FILTER,windows,to50,OUT
from .infer import inputs,decisions,summarize
from .prepare import partition
from .stats import rates,counts,participant_draws


class Checks(unittest.TestCase):
    def test_split(self):
        w,s=partition()
        test=w.role=="test"
        self.assertEqual(len(w[~test]),383)
        self.assertFalse(set(w[test].component_1)&set(w[~test].component_1))
        self.assertTrue((w[w.role=="enroll"].groupby("component_1").size()==1).all())
        self.assertTrue((w.groupby("component_1").label.nunique()==1).all())
        prev=pd.read_csv(OUT/"custodian.csv")
        self.assertEqual(dict(zip(w.key,w.role)),dict(zip(prev.key,prev.role)))
        self.assertEqual(int(w[test].groupby("component_1").size().size),1200)
        a=participant_draws(w[test].assign(fall=w[test].label=="fall"))[1]
        self.assertTrue((a[:,:9].sum(1)==9).all() and (a[:,9:].sum(1)==4).all())

    def test_blind_arrays(self):
        w=pd.read_csv(OUT/"custodian.csv")
        for role,(_,t,u) in zip(["enroll","test"],inputs()):
            part=w[w.role==role]
            self.assertEqual(set(t),set(part.token))
            self.assertEqual(dict(zip(t,u)),dict(zip(part.token,part.wearer)))
            if role=="enroll":
                self.assertEqual(list(t),list(part.sort_values(["wearer","order"]).token))
                self.assertTrue((part.label=="ADL").all())

    def test_adapter_causal(self):
        x=np.random.default_rng(1).integers(-4096,4096,(4760,6))
        all_features=windows(x)
        for b in (4,5,17,39):
            early=x[:119*b]
            np.testing.assert_array_equal(to50(early),to50(x)[:25*b])
            np.testing.assert_allclose(windows(early),all_features[:b-3],atol=1e-6)
        self.assertEqual(all_features.shape,(37,20))

    def test_scale_and_filter(self):
        x=np.tile([0,0,4096,100,0,0],(4760,1))
        expected=[0,0,4096*.000244*9.81,7*np.pi/180,0,0]
        np.testing.assert_allclose(to50(x),np.tile(expected,(1000,1)),atol=1e-9)
        for hz,f in [(238,AA),(50,FILTER)]:
            _,response=freqz_sos(f,worN=[3,25 if hz==238 else 12.5],fs=hz)
            self.assertGreater(abs(response[0]),.99)
            self.assertLess(abs(response[1]),.01)

    def test_architectures(self):
        for k in FOLDS:
            forests(k)
            p=fresh(k)
            self.assertEqual(p.cut(0),p.base)
            self.assertEqual(p.cut(1),p.base)
            safe=dict(verified=True,firmware=False,suspected=False,pending=False)
            v,g=np.array([.3,.4]),np.array([0.,3.])
            for key,val in safe.items():
                self.assertFalse(p.commit(v,g,**{**safe,key:not val}))
            self.assertFalse(p.commit(np.array([p.base,.2]),g,**safe))
            self.assertTrue(p.commit(v,g,**safe))
            self.assertEqual(fresh(k).accepted,0)

    def test_mock_inference(self):
        class Dummy:
            def predict_proba(self,x):
                return np.column_stack((1-x[:,0],x[:,0]))
        x=np.zeros((3,37,20))
        x[:,5,0]=[.1,.9,.6]
        users=["x","y","x"]
        p={u:fresh(1) for u in users}
        a,b,c=decisions(1,[Dummy(),Dummy()],p,x,users)
        np.testing.assert_array_equal(a,c)
        self.assertEqual([summarize(v)["alarm"] for v in a],[0,1,0])
        self.assertTrue(all(not v.accepted for v in p.values()))

    def test_recording_metrics(self):
        m=np.full(37,-.5)
        m[[0,1,11,21,36]]=0
        s=summarize(m)
        self.assertEqual((s["alarm"],s["episodes"],s["central"]),(1,4,1))
        d=pd.DataFrame(dict(fall=[0,0,0,1,1],alarm=[0,1,1,1,0]))
        c=counts(d,np.array([1,.5,.5,1,1]))
        np.testing.assert_allclose(rates(c),.5)
        self.assertAlmostEqual(rates([2,1,3,4])[4],20/33)

