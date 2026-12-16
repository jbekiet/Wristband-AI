"""Label-free causal replay and incremental decisions. No end-of-stream action."""
from collections import deque
import numpy as np
from scipy.signal import sosfilt,sosfilt_zi
from external4.frozen import AA,SCALE,require
from phase2.signal import FILTER,extract
from phase5b.prepare import WIDE

PATHS = ('single','rolling','impact','motion','confirm')
RATES = ('low25','wide50')


class Filter:
    def __init__(self,sos):
        self.sos = sos
        self.state = None

    def push(self,x):
        if self.state is None:
            self.state = sosfilt_zi(self.sos)[:,:,None]*x[0]
        out,self.state = sosfilt(self.sos,x,axis=0,zi=self.state)
        return out


class Native238:
    def __init__(self):
        self.filter = Filter(AA)
        self.i,self.r = divmod(np.arange(1,26)*119,25)

    def push(self,raw):
        require(raw.shape==(119,6),'native block')
        x = self.filter.push(raw*SCALE)
        i,r = self.i,self.r
        return x[i-1]+(r[:,None]/25)*(x[i-1+(r>0)]-x[i-1])


class Receipt:
    """Append in receipt order. A backwards timestamp cannot release queued rows early."""
    def __init__(self):
        self.rows = []
        self.last = None

    def add(self,xyz):
        self.rows.append(xyz)

    def close(self):
        if self.rows:
            v = np.asarray(self.rows)
            self.last = v[-1]
            self.rows.clear()
            idx = np.linspace(0,1,25)*(len(v)-1)
            return np.column_stack([np.interp(idx,np.arange(len(v)),axis) for axis in v.T])
        require(self.last is not None,'empty initial block')
        return np.tile(self.last,(25,1))


def weda_blocks(a,g):
    # The simulator clock stops at common recorded support. No duration enters the detector.
    streams = (a,g)
    inputs = [Receipt(),Receipt()]
    pos = [0,0]
    tick = .5
    stop = min(a[:,0].max(),g[:,0].max())
    while tick<=stop:
        for j,rows in enumerate(streams):
            while pos[j]<len(rows) and rows[pos[j],0]<=tick:
                inputs[j].add(rows[pos[j],1:])
                pos[j] += 1
        yield np.column_stack([v.close() for v in inputs])
        tick += .5


class Ring:
    def __init__(self,rate):
        self.hz = 25 if rate=='low25' else 50
        self.filter = Filter(FILTER if self.hz==25 else WIDE)
        self.buffer = np.empty((2*self.hz,6))
        self.tick = 0
        self.head = 0

    def push(self,block):
        require(block.shape==(25,6) and np.isfinite(block).all(),'input')
        x = self.filter.push(block)
        if self.hz==25:
            x = x[self.tick%2::2]
        self.tick += 1
        n = len(self.buffer)
        self.buffer[(self.head+np.arange(len(x)))%n] = x
        self.head = (self.head+len(x))%n
        if self.tick>=4:
            return self.buffer[(self.head+np.arange(n))%n]


def top3(history):
    # Stable sort gives older windows priority on ties.
    x = np.asarray(history)
    return x[np.argsort(-x[:,1],kind='stable')[:3]].mean(0)


def gates(x,path):
    impact = x[...,1]>=17.658
    if path=='impact':
        return impact
    if path in ('motion','confirm'):
        return impact | (x[...,5]>=4) | ((x[...,9]>=.5)&(x[...,1]>=12))
    return np.ones_like(impact,dtype=bool)


def combine(firmware,addon):
    return bool(firmware or addon)


class Detector:
    """push accepts only a completed 0.5 second block and the independent firmware bit."""
    def __init__(self,rate,path,model,cut):
        require(rate in RATES and path in PATHS and cut>.35,'configuration')
        self.ring = Ring(rate)
        self.path,self.model,self.cut = path,model,cut
        self.history = deque(maxlen=5)
        self.prev = -1.
        self.above = False

    def push(self,block,firmware=False):
        w = self.ring.push(block)
        if w is None:
            return dict(issued=bool(firmware),edge=False,ready=False)
        x = extract(w[None],self.ring.hz)[0]
        self.history.append(x)
        trigger = bool(gates(x,self.path))
        v = x if self.path=='single' else top3(self.history)
        score = self.model.predict_proba(v[None])[0,1] if trigger else -1.
        evidence = min(score,self.prev) if self.path=='confirm' else score
        self.prev = score
        high = evidence>=self.cut
        edge,self.above = high and not self.above,high
        return dict(ready=True,trigger=trigger,evidence=evidence,edge=edge,
                    issued=combine(firmware,high))



class SampleFeed:
    """50 Hz device input. Forward firmware immediately even during warmup."""
    def __init__(self,detector):
        self.detector = detector
        self.block = np.empty((25,6))
        self.i = 0

    def push(self,sample,firmware=False):
        self.block[self.i] = sample
        self.i += 1
        if self.i==25:
            self.i = 0
            return self.detector.push(self.block,firmware)
        return dict(ready=False,issued=bool(firmware),edge=False)

