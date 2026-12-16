"""Bounded SI detector. Native adapters expose when each grid tick is actually available."""
from .design import *
from collections import deque
from scipy.special import expit
from phase6.stream import filter_grid
from phase5c.stream import Filter
from external4.frozen import AA,SCALE

def forward(b,x,dtype='f8'):
    t=b['scale']
    a=(x.astype(dtype)-getattr(t,'mean_',getattr(t,'center_',None)).astype(dtype))/t.scale_.astype(dtype)
    m=b['model']
    for i,(w,v) in enumerate(zip(m.coefs_,m.intercepts_)):
        a=a@w.astype(dtype)+v.astype(dtype)
        if i==len(m.coefs_)-1: return expit(a[:,0])
        a=np.maximum(a,0) if m.activation=='relu' else np.tanh(a)

class Detector:
    def __init__(self,b,step=500):
        if b['order']!=names(b['rep']) or step not in [100,200,250,500]: raise ValueError('schema')
        self.b,self.step=b,step
        self.size=history(b['rep'])
        self.reset()

    def reset(self):
        self.samples=deque(maxlen=self.size)
        self.past=deque(maxlen=5)
        self.clock=None
        self.due=self.size*20
        self.tick=0
        self.filter=Filter(WIDE)
        self.e=None
        self.active=False

    def push(self,t,x):
        if not np.isfinite(t) or not np.isfinite(x).all() or np.shape(x)!=(6,):
            self.reset()
            return
        if self.clock is not None:
            if t<=self.clock:
                self.reset()
                return
            if abs(t-self.clock-.02)>.009: self.reset()
        self.clock=t
        self.samples.append(self.filter.push(np.asarray(x,dtype=float)[None,:])[0])
        self.tick+=20
        if self.tick<self.due: return
        self.due+=self.step
        b=self.b
        row=vectors(np.array(self.samples)[None,:,:],b['rep'])
        a=float(predict(b,row)[0])
        self.past.append(a)
        rule=b['rule']
        if rule=='ewma':
            e=a if self.e is None else .55*a+.45*self.e
        elif rule=='decay':
            e=np.clip(a-.12+.6*(self.e or 0),0,1)
        else:
            e=next(temporal(np.array(self.past,dtype='f4' if b['model'].coefs_[0].dtype.itemsize==4 else 'f8'),
                np.array([len(self.past)]),[rule]))[1][-1]
        self.e=e
        self.active=bool(float(e)>=b['cut']*(.8 if self.active and rule=='hysteresis' else 1.))
        return a,e,self.active

def bracket(stream):
    """Monotone receipt envelope. Release only with both brackets in hand."""
    t=np.maximum.accumulate(stream[:,0])
    grid=np.arange(1,int(t[-1]*50)+1)/50
    j=np.searchsorted(t,grid)
    i=np.maximum(0,j-1)
    gap=t[j]-t[i]
    frac=(grid-t[i])/np.maximum(gap,1e-12)
    x=stream[i,1:]+frac[:,None]*(stream[j,1:]-stream[i,1:])
    x[(grid<t[i])|(gap>.16)]=np.nan
    return x,t[j]

def pair(a,g):
    x,at=bracket(a)
    y,gt=bracket(g)
    n=min(len(x),len(y))
    return np.column_stack([x[:n],y[:n]]),np.maximum(at[:n],gt[:n])

class Native:
    def __init__(self):
        self.aa=Filter(AA)
        self.k=self.j=0
        self.last=None

    def push(self,x):
        v=self.aa.push((np.asarray(x)*SCALE)[None,:])[0]
        self.k+=1
        need=119*(self.j+1)
        if self.k*25<need:
            self.last=v
            return
        self.j+=1
        y=v if need==self.k*25 else self.last+(need%25)/25*(v-self.last)
        self.last=v
        return y,self.k/238

def slices(x):
    good=np.isfinite(x).all(1)
    edges=np.flatnonzero(np.diff(np.r_[False,good,False]))
    return edges.reshape(-1,2)

def replay(b,streams,step=500,single=False):
    width=history(b['rep'])
    ix=[]; times=[]; windows=[]; counts=[]
    for i,(x,arrival) in enumerate(streams):
        for a,z in slices(x):
            if z-a<width: continue
            f=filter_grid(x[a:z],single)
            ends=width+(np.arange(0,(len(f)-width)*20+1,step)+19)//20
            windows.append(f[ends[:,None]+np.arange(-width,0)])
            counts.append(len(ends))
            ix.extend([i]*len(ends))
            times.extend(arrival[a+ends-1])
    n=np.asarray(counts,int)
    if not len(n): return np.full(len(streams),-1.),np.array([]),np.array([]),np.array([],int),np.array([])
    features=np.vstack([vectors(np.vstack(windows[k:k+32]),b['rep']) for k in range(0,len(windows),32)])
    s=forward(b,features,'f4') if single else predict(b,features)
    v=next(temporal(s,n,[b['rule']]))[1]
    p=np.full(len(streams),-1.)
    np.maximum.at(p,ix,v)
    return p,s,v,np.asarray(ix),np.asarray(times)

