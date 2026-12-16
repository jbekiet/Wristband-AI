"""Deployment reference. Time axis for inference is regular 20 ms SI ticks."""
from phase7.run import *
from phase6.stream import filter_grid
from scipy.special import expit
from phase5c.stream import Filter
from collections import deque

OUT=Path('results_v7_1')
MOD=Path('models_v7_1')
F=np.float32
POLICIES='immediate peak high two3 max3 weighted leaky preserve pair three5'.split()
CONDITIONS='clean drop001 drop01 burst long jitter'.split()
OPS=dict(zip(POLICIES,[6,7,6,4,2,7,3,8,1,10]))
def evidence(s,n,policy):
    s=np.asarray(s,dtype='f4')
    if len(s)!=sum(n) or not np.isfinite(s).all() or (s<0).any() or (s>1).any(): raise ValueError('scores')
    age=np.arange(len(s))-np.repeat(starts(n),n)
    a,b,c,d,e=[np.where(age>=j,np.roll(s,j),F(0)) for j in range(5)]
    vote=np.maximum(np.minimum(a,b),np.minimum(c,np.maximum(a,b)))
    mx=np.maximum(a,np.maximum(b,c))
    mean=(a+b+c)/np.minimum(3,age+1).astype('f4')
    if policy in ['leaky','decay']:
        out=np.zeros_like(s)
        first=starts(n)
        for j in range(max(n,default=0)):
            i=first[n>j]+j
            if policy=='leaky': out[i]=a[i] if j==0 else F(.55)*a[i]+F(.45)*out[i-1]
            else: out[i]=np.clip(a[i]-F(.12)+(F(.6)*out[i-1] if j else F(0)),0,1)
        return out
    if policy=='three5': return np.partition(np.stack((a,b,c,d,e)),2,axis=0)[2]
    return dict(immediate=np.maximum(F(.85)*a,vote),peak=F(.68)*mx+F(.32)*mean,
        high=np.maximum(F(.94)*a,vote),two3=vote,max3=mx,weighted=F(.85)*mx+F(.15)*mean,
        preserve=F(.9)*mx+F(.1)*vote,pair=np.minimum(a,b))[policy]

def valid_cut(c):
    return bool(np.isfinite(c) and 0<c<=1)

def guard(p,y,w):
    p=np.asarray(p,dtype='f4')
    y=np.asarray(y,bool)
    w=np.asarray(w,float)
    if not len(p) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        return dict(valid=False,reason='invalid evidence')
    a=p[~y]
    if not y.any() or len(a)!=len(w) or not len(w) or not np.isfinite(w).all() or (w<=0).any():
        return dict(valid=False,reason='invalid calibration sample')
    order=np.argsort(a)
    q=a[order[np.searchsorted(w[order].cumsum(),.95*w.sum())]]
    cut=max(F(.4),np.nextafter(q,F(np.inf)))
    sat=np.average(a==1,weights=w)
    fpr=np.average(a>=cut,weights=w)
    recall=(p[y]>=cut).mean()
    reasons=[label for ok,label in [(np.ptp(a)<=1e-6,'degenerate'),(sat>.05,'saturation'),
        (not valid_cut(cut),'unattainable'),(fpr>.05+1e-12,'FPR'),(recall<.1,'utility')] if ok]
    return dict(valid=not reasons,reason=', '.join(reasons),cut=float(cut),sat=sat,cal_fpr=fpr,cal_sens=recall)

def features(w):
    # Keep the inherited definitions. Replace integer and boolean divisions with float32.
    w=np.ascontiguousarray(w,dtype='f4')
    x=vectors(w,'soft')
    a=w[:,:,:3].copy()
    a*=(F(9.81)/np.maximum(np.sqrt((a*a).sum(2).mean(1)),F(1e-9)))[:,None,None]
    m=np.linalg.norm(a,axis=2)
    p=m.argmax(1)
    x[:,11]=p.astype('f4')/F(99)
    x[:,14]=(m>F(19.62)).sum(1,dtype='f4')/F(50)
    for k,mask in enumerate([np.arange(100)<p[:,None],np.arange(100)>p[:,None]]):
        n=np.maximum(F(1),mask.sum(1,dtype='f4'))
        x[:,16+k]=np.maximum(F(0),(m*m*mask).sum(1)/n-((m*mask).sum(1)/n)**2)
        if k: x[:,18]=(((m-F(9.81))**2)*mask).sum(1)/n
    x[:,[25,32,39,46]]=(m.reshape(-1,4,25)>F(14.715)).sum(2,dtype='f4')/F(50)
    return x

def dense(b,x,trace=False):
    if b['order']!=names('soft') or b['model'].activation!='relu': raise ValueError('wrong network')
    sc=b['scale']
    a=(x.astype('f4')-sc.mean_.astype('f4'))/sc.scale_.astype('f4')
    stages=[a]
    for w,v in zip(b['model'].coefs_,b['model'].intercepts_):
        z=np.broadcast_to(v.astype('f4'),(len(a),len(v))).copy()
        for j,row in enumerate(w.astype('f4')): z+=a[:,j,None]*row
        a=np.maximum(z,F(0)) if len(v)>1 else expit(z)
        stages.append(a)
    return stages if trace else a[:,0]

class Gap:
    """One tick of past-value substitution, then outage. Call at clock deadlines."""
    def __init__(self,hold):
        self.hold=hold
        self.last=self.time=None
        self.state='cold'
    def tick(self,t,x):
        if not np.isfinite(t) or (self.time is not None and abs(t-self.time-.02)>.009):
            self.last=None
            self.time=None
            self.state='clock_error'
            return None
        self.time=t
        if x is not None and np.shape(x)==(6,) and np.isfinite(x).all():
            self.last=np.array(x,dtype='f4')
            self.state='valid'
            return self.last
        prev=self.last
        self.last=None
        if prev is not None and self.hold:
            self.state='held'
            return prev
        self.state='outage'
        return None

class Live:
    def __init__(self,b):
        self.b=b
        self.gap=Gap(b['hold'])
        self.reset()
    def reset(self):
        self.ring=deque(maxlen=100)
        self.past=deque(maxlen=5)
        self.filt=Filter(WIDE.astype('f4'))
        self.count=0
        self.e=None
    def tick(self,t,x):
        y=self.gap.tick(t,x)
        if y is None:
            self.reset()
            return self.gap.state,None
        self.ring.append(self.filt.push(y[None])[0])
        self.count+=1
        if self.count<100 or self.count%25: return self.gap.state,None
        a=dense(self.b,features(np.array(self.ring)[None]))[0]
        self.past.append(a)
        rule=self.b['rule']
        if rule=='leaky' and self.e is not None: self.e=F(.55)*a+F(.45)*self.e
        else: self.e=evidence(self.past,np.array([len(self.past)]),rule)[-1]
        return self.gap.state,bool(self.e>=F(self.b['cut']))

def generate(x,i,condition,hold):
    rng=np.random.default_rng(731+int(i))
    a=x.astype('f4')
    bad=np.zeros(len(x),bool)
    if condition=='jitter':
        t=np.arange(len(a))*.02
        receipt=t+rng.uniform(-.004,.004,len(a))
        # Offline waveform synthesis only. Feed these observations in order, without interpolation at inference.
        a=np.column_stack([np.interp(receipt,t,v) for v in a.T]).astype('f4')
        assert np.max(abs(np.diff(receipt)-.02))<=.009
    elif condition.startswith('drop'): bad=rng.random(len(a))<(.001 if condition=='drop001' else .01)
    elif condition in ('burst','long'):
        size=5 if condition=='burst' else 75
        j=rng.integers(len(a)-size+1)
        bad[j:j+size]=True
    if hold:
        # previous actual tick only, including at onset of a long outage
        j=np.flatnonzero(bad & ~np.r_[True,bad[:-1]])
        a[j]=a[j-1]
        bad[j]=False
    a[bad]=np.nan
    return a

def cache(task):
    cond,hold=task
    name=cond+str(int(hold))
    f=OUT/'cache'/(name+'.bin')
    if f.exists(): return
    grid=joblib.load(E/'grid.bin',mmap_mode='r')
    d=Inputs()
    ids=[]; counts=[]; blocks=[]; acc=[]
    for i in d.ids(d.trial):
        a=generate(grid[i],i,cond,hold)
        good=np.isfinite(a).all(1)
        for left,right in np.flatnonzero(np.diff(np.r_[False,good,False])).reshape(-1,2):
            if right-left<100: continue
            z=filter_grid(a[left:right],True)
            w=z[np.arange(0,len(z)-99,25)[:,None]+np.arange(100)]
            ids.append(i); counts.append(len(w)); acc.append(w)
        if len(acc)>=32:
            blocks.append(features(np.vstack(acc)))
            acc=[]
    if acc: blocks.append(features(np.vstack(acc)))
    store(f,(np.asarray(ids),np.asarray(counts),np.vstack(blocks)))

@lru_cache(12)
def data(cond='clean',hold=False):
    if cond in ('clean','jitter'): hold=False
    return joblib.load(OUT/'cache'/(cond+str(int(hold))+'.bin'),mmap_mode='r')

def sequence(b,ids,cond='clean',hold=False):
    owners,n,x=data(cond,hold)
    mask=np.isin(owners,ids)
    return owners[mask],n[mask],dense(b,x[np.repeat(mask,n)])

def peaks(seq,rule):
    owners,n,s=seq
    v=evidence(s,n,rule)
    p=np.full(3190,-1.,dtype='f4')
    np.maximum.at(p,owners,np.maximum.reduceat(v,starts(n)))
    return p

