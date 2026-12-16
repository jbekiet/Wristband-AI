from .evaluate import *
import unittest,tempfile,shutil
from unittest.mock import patch
from phase5b import prepare as old
from io import BytesIO

class Reliability(unittest.TestCase):
    def test_impossible(self):
        for t in [np.nan,np.inf,-1,0,1.00001]: self.assertFalse(valid_cut(t))
        self.assertTrue(valid_cut(1))

    def test_saturation(self):
        g=guard([0,1,1],[False,False,True],[1,1])
        self.assertFalse(g['valid'])
        self.assertIn('unattainable',g['reason'])
        self.assertIn('saturation',g['reason'])

    def test_invalid(self):
        for v in [np.nan,np.inf,-.1,1.1]:
            self.assertFalse(guard([.1,v,.9],[False,False,True],[1,1])['valid'])
        self.assertIn('degenerate',guard([.1,.1,.9],[False,False,True],[1,1])['reason'])
        self.assertIn('utility',guard([.1,.8,.6],[False,False,True],[1,1])['reason'])

    def test_guard(self):
        y=np.array([False]*20+[True])
        x=np.linspace(0,1,21)
        a=guard(x,y,np.ones(20))
        self.assertTrue(a['valid'])
        self.assertLessEqual(a['cal_fpr'],.05)
        self.assertEqual(a['cut'],np.nextafter(F(.9),F(np.inf)))

    def test_temporal(self):
        s=np.array([.2,.9,.4,.5],dtype='f4')
        n=np.array([3,1])
        np.testing.assert_allclose(evidence(s,n,'two3'),[0,.2,.4,0])
        np.testing.assert_allclose(evidence(s,n,'peak'),[.2,.68*.9+.32*.55,.68*.9+.32*.5,.5])
        for rule in POLICIES:
            np.testing.assert_array_equal(evidence(s,n,rule)[:2],evidence(s[:2],np.array([2]),rule))
            self.assertEqual(evidence(s,n,rule).dtype,np.float32)

    def test_hold(self):
        g=Gap(True)
        a=np.arange(6)
        g.tick(0,a)
        np.testing.assert_array_equal(g.tick(.02,None),a)
        self.assertEqual(g.state,'held')
        self.assertIsNone(g.tick(.04,None))
        self.assertEqual(g.state,'outage')
        self.assertIsNone(g.tick(.2,a))
        self.assertEqual(g.state,'clock_error')

    def test_outage(self):
        det=Live(joblib.load(MOD/'p7/model.joblib'))
        for j in range(200): det.tick(j*.02,np.ones(6))
        for j in range(200,275): det.tick(j*.02,None)
        self.assertEqual(len(det.ring),0)
        for j in range(275,374): self.assertIsNone(det.tick(j*.02,np.ones(6))[1])
        self.assertIsNotNone(det.tick(374*.02,np.ones(6))[1])

    def test_replay(self):
        grid=joblib.load(E/'grid.bin',mmap_mode='r')
        for parent in ['p6','p7']:
            b=joblib.load(MOD/parent/'model.joblib')
            for i in [2572,0]:
                for cond in ['clean','drop01','burst','long']:
                    det=Live(b)
                    val=[]
                    for j,x in enumerate(generate(grid[i],i,cond,False)):
                        _,a=det.tick(j*.02,x)
                        if a is not None: val.append(det.e)
                    seq=sequence(b,[i],cond,b['hold'])
                    np.testing.assert_array_equal(val,evidence(seq[2],seq[1],b['rule']))

    def test_repeat(self):
        b=joblib.load(MOD/'p7/model.joblib')
        x=data()[2][:250]
        self.assertEqual(x.dtype,F)
        np.testing.assert_array_equal(dense(b,x),np.concatenate([dense(b,x[:20]),dense(b,x[20:])]))

    def test_serialization(self):
        for p in ['p6','p7']:
            b=joblib.load(MOD/p/'model.joblib')
            f=BytesIO()
            joblib.dump(b,f)
            f.seek(0)
            np.testing.assert_array_equal(dense(b,data()[2][:50]),dense(joblib.load(f),data()[2][:50]))

    def test_splits(self):
        d=dataset().d
        for dev,test,cf in partitions(d).values():
            for a,c,v in inner(d,dev,cf):
                d.check(a,c,v,dev&(d.fold==cf),test)
                self.assertFalse(set(d.m.component[a])&set(d.m.component[c]))

    def test_calibration(self):
        d=dataset().d
        ids=d.ids(d.fold==0)
        for p in ['p6','p7']:
            b=joblib.load(MOD/p/'model.joblib')
            g=checkcal(d,ids,peaks(sequence(b,ids),b['rule']))
            self.assertTrue(g['valid'])
            self.assertEqual(g['cut'],b['cut'])
            self.assertEqual(read(MOD/p,'manifest')['fit'],'FW1234')

    def test_transfer(self):
        self.assertFalse(read(OUT/'Wout_p7','calibration')['decay']['valid'])
        self.assertTrue(read(OUT/'Wout_p7','decision')['valid'])

    def test_manifest(self):
        verify_new()
        for parent in ['p6','p7']:
            for p,h in read(MOD/parent,'manifest')['hashes'].items(): self.assertEqual(digest(p),h)
    def test_prior(self): prior()

if __name__=='__main__':
    modules='phase5a.test_analysis phase5b.test_phase5b phase5c.test_stream phase5d.test_events phase6.test_runner phase7.test_study'.split()
    suite=unittest.defaultTestLoader.loadTestsFromNames(modules)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(Reliability))
    with tempfile.TemporaryDirectory() as temp:
        for name in ['weda.csv','protocol.sha256']: shutil.copyfile(PRIOR/name,Path(temp)/name)
        with patch.object(old,'OUT',Path(temp)),(OUT/'tests.txt').open('w') as f:
            result=unittest.TextTestRunner(stream=f,verbosity=2).run(suite)
    print(result)
    prior()
    if not result.wasSuccessful(): sys.exit(1)
