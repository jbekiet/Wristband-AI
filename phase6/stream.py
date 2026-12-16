"""Live API: direct Wide50 SI samples. Never treat an incomplete window as a decision."""
from collections import deque
from copy import deepcopy
import numpy as np
from scipy.signal import sosfilt,sosfilt_zi
from phase5c.stream import WIDE
from phase5d.features import event
from phase2.signal import extract
from .data import history,scale,SCALES,ABLATE,names
from .models import predict


def vectors(w,rep):
    if rep=='multi':
        return np.hstack([scale(w[:,-k:]) for k in SCALES])
    if rep.startswith('ms'):
        return scale(w[:,-int(rep[2:]):])
    if rep=='physical':
        return extract(w,50)
    v = event(w,rep=='soft')[0]
    return np.delete(v,ABLATE[rep],axis=1) if rep in ABLATE else v


def filter_grid(x,single=False):
    if len(x)==0 or not np.isfinite(x).all():
        raise ValueError('Invalid sensor segment')
    dtype = 'f4' if single else 'f8'
    sos = WIDE.astype(dtype)
    zi = sosfilt_zi(sos).astype(dtype)[:,:,None]*x[0].astype(dtype)
    return sosfilt(sos,x.astype(dtype),axis=0,zi=zi)[0]


def rounded(b):
    """Coefficient precision probe. sklearn accumulators can still be double."""
    v = deepcopy(b)
    v['cut'] = np.float32(v['cut'])
    m,f = v['model'],v['family']
    if v['scale'] is not None:
        for a in ('mean_','scale_','var_'):
            setattr(v['scale'],a,getattr(v['scale'],a).astype('f4'))
    if f=='LR':
        m.coef_,m.intercept_ = m.coef_.astype('f4'),m.intercept_.astype('f4')
    elif f=='MLP':
        for group in [m.coefs_,m.intercepts_]:
            for i,x in enumerate(group):
                group[i] = x.astype('f4')
    elif f=='HGB':
        for p in m._predictors:
            for k in ['num_threshold','value']:
                p[0].nodes[k] = p[0].nodes[k].astype('f4')
    else:
        for t in np.asarray(m.estimators_,dtype=object).ravel():
            for x in [t.tree_.threshold,t.tree_.value]:
                x[:] = x.astype('f4')
    return v


class Stream:
    def __init__(self,bundle,shift=0):
        if bundle['order']!=names(bundle['rep']) or not 0<=shift<=.04:
            raise ValueError('bad feature order or profile')
        self.b = bundle
        self.cut = bundle['cut']-shift
        self.n = history(bundle['rep'])
        self.buffer = np.empty((self.n,6))
        self.block = np.empty((25,6))
        self.reset()

    def reset(self):
        self.i = self.head = self.seen = 0
        self.state = None
        self.h = deque(maxlen=3)
        self.active = False

    def push(self,x,firmware=False):
        if x is None or np.shape(x)!=(6,) or not np.isfinite(x).all():
            self.reset()
            return dict(status='invalid',decision=None,issued=bool(firmware))
        self.block[self.i] = x
        self.i += 1
        if self.i!=25:
            return dict(status='pending',decision=None,issued=bool(firmware))
        self.i = 0
        if self.state is None:
            self.state = sosfilt_zi(WIDE)[:,:,None]*self.block[0]
        y,self.state = sosfilt(WIDE,self.block,axis=0,zi=self.state)
        self.buffer[self.head:self.head+25] = y
        self.head = (self.head+25)%self.n
        self.seen = min(self.n,self.seen+25)
        if self.seen<self.n:
            return dict(status='warmup',decision=None,issued=bool(firmware))
        w = self.buffer[(np.arange(self.n)+self.head)%self.n]
        s = predict(self.b,vectors(w[None],self.b['rep']))[0]
        self.h.append(s)
        vote = sorted([0.,0.,*self.h])[-2]
        ev = {'single':s,'two3':vote,'peak':.68*max(self.h)+.32*np.mean(self.h),
              'immediate':max(.85*s,vote)}[self.b['rule']]
        high = ev>=self.cut
        rising,self.active = high and not self.active,high
        return dict(status='ready',score=s,evidence=ev,decision=bool(high),
                    issued=bool(firmware or high),edge=bool(rising))

