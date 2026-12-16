from .freeze import *
from .live import *
from .stress import change
from phase5c.stream import Native238
import unittest
from io import BytesIO

class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r=dataset()
        cls.b=joblib.load(M/'final.joblib')
        cls.x=joblib.load(E/'grid.bin',mmap_mode='r')[0]

    def test_hash(self): verify()
    def test_preservation(self): integrity()

    def test_partitions(self):
        d=self.r.d
        for dev,test,cf in partitions(d).values():
            for a,b,c in inner(d,dev,cf):
                d.check(a,b,c,test,dev&(d.fold==cf))
                self.assertTrue(np.array_equal(a|b|c,dev&(d.fold!=cf)))

    def test_overlap(self):
        m=self.r.d.m
        self.assertEqual(m.groupby('component').fold.nunique().max(),1)
        self.assertTrue(set(m.component[m.role=='test']).isdisjoint(m.component[m.role!='test']))

    def test_training(self):
        d=self.r.d
        x,y,w=matrix(self.r,d.fold!=0,self.b['config'],505)
        np.testing.assert_allclose(np.average(x,weights=w,axis=0),self.b['scale'].mean_)

    def test_calibration(self):
        d=self.r.d
        for name,(dev,test,cf) in partitions(d).items():
            b=joblib.load(M/(name+'.joblib'))
            d.check(dev&(d.fold==cf),test,dev&(d.fold!=cf))
            self.assertEqual(calibrate(self.r,b,dev&(d.fold==cf)),b['cut'])
        self.assertGreater(threshold(np.ones(8),np.ones(8)),1.)

    def test_order(self):
        self.assertRaises(ValueError,Detector,dict(self.b,order=self.b['order'][::-1]))
        np.testing.assert_allclose(vectors(filter_grid(self.x[:100])[None],self.b['rep'])[0],self.r.x['soft'][0],atol=1e-6)

    def test_parity(self):
        x=self.r.x['soft'][:500]
        np.testing.assert_allclose(forward(self.b,x),forward(self.b,x,'f4'),atol=1e-5)
        self.assertEqual(pd.read_csv(R/'numerical.csv').recordings.sum(),0)

    def test_repeat(self):
        f=BytesIO()
        joblib.dump(self.b,f)
        f.seek(0)
        x=self.r.x['soft'][:500]
        np.testing.assert_array_equal(predict(self.b,x),predict(joblib.load(f),x))

    def test_prefix(self):
        x=self.x[:300]
        t=np.arange(len(x))*.02
        for step in [100,200,250,500]:
            a=Detector(self.b,step)
            v=[u for j,y in enumerate(x) if (u:=a.push(t[j],y)) is not None]
            _,s,e,_,_=replay(self.b,[(x,t)],step)
            np.testing.assert_allclose(np.array(v)[:,:2],np.column_stack([s,e]),atol=2e-6)
            np.testing.assert_array_equal(np.array(v)[:,2],e>=self.b['cut'])
            _,u,_,_,_=replay(self.b,[(x[:225],t[:225])],step)
            np.testing.assert_allclose(s[:len(u)],u,atol=1e-6)

    def test_brackets(self):
        x=np.column_stack((np.arange(400)/49,self.x[:400,:3]))
        a,t=bracket(x[:199])
        b,w=bracket(x)
        np.testing.assert_array_equal(a,b[:len(a)])
        self.assertTrue(np.all(t>=np.arange(1,len(a)+1)/50))
        y,_=bracket(np.vstack([x[:20],x[40:]]))
        self.assertTrue(np.isnan(y).any())

    def test_native(self):
        x=np.arange(238*6).reshape(-1,6)
        a=Native()
        b=Native238()
        out=[v for row in x if (v:=a.push(row)) is not None]
        np.testing.assert_allclose(np.array([q for q,t in out]),np.vstack([b.push(z) for z in np.split(x,2)]),atol=1e-11)
        self.assertTrue(np.all(np.array([t for q,t in out])>=np.arange(1,51)/50))

    def test_reset(self):
        a=Detector(self.b)
        for j in range(99): self.assertIsNone(a.push(j/50,self.x[j]))
        self.assertIsNone(a.push(2.,self.x[100]))
        self.assertEqual(len(a.samples),1)
        a.push(2.02,np.full(6,np.nan))
        self.assertEqual(len(a.samples),0)
        for j in range(100): out=a.push(3+j/50,self.x[j])
        self.assertIsNotNone(out)

    def test_temporal(self):
        s=np.array([.2,.9,.3,.5])
        e=next(temporal(s,np.array([3,1]),['peak']))[1]
        np.testing.assert_allclose(e,[.2,.68*.9+.32*.55,.68*.9+.32*1.4/3,.5])

    def test_costs(self):
        b=self.b
        q=costs(b['config'])
        self.assertEqual(q['mac'],sum(x.size for x in b['model'].coefs_))
        self.assertEqual(q['storage'],4*q['params']+8*len(b['order'])+512)
        self.assertLess(q['ram'],8192)
        self.assertLess(q['storage'],65536)

    def test_clean(self):
        q=pd.read_csv(R/'pred.csv').set_index('id')
        t=pd.concat([pd.read_csv(R/f'pool{k}'/'clean.csv') for k in range(5)])
        np.testing.assert_array_equal(q.alarm.loc[t.id],t.alarm)
        self.assertEqual(t.id.nunique(),2884)

    def test_seeds(self):
        for tag in partitions(self.r.d):
            t=pd.read_csv(R/tag/'repeat.csv')
            self.assertTrue((t.groupby('model').seed.nunique()==2).all())
            self.assertEqual(joblib.load(M/(tag+'.joblib'))['seed'],505)

