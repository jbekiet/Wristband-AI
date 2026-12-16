"""One score per recording, with gated per-user enrollment."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from external4.frozen import require
from .audit_w import OUT


def eligible(a,g,*,verified=False,pending=True,firmware=True,suspected=True):
    return (np.isfinite(a)&np.isfinite(g)&(a>=0)&(g>=0)&(a<24.525)&(g<8)
            & np.asarray(verified,dtype=bool) & ~np.asarray(pending,dtype=bool)
            & ~np.asarray(firmware,dtype=bool) & ~np.asarray(suspected,dtype=bool))


def balanced(d,classes=True):
    keys = ['ds','user']+(['fall'] if classes else [])
    w = 1/d.groupby(keys+['component']).key.transform('size')
    w /= d.groupby(keys).component.transform('nunique')
    if classes:
        w /= d.groupby('user').fall.transform('nunique')
    w /= d.groupby('ds').user.transform('nunique')
    return (w/w.mean()).to_numpy()


def global_cut(scores,w):
    require(len(scores)>0 and np.isfinite(scores).all(),'bad calibration')
    order = np.argsort(scores)
    j = np.searchsorted(np.cumsum(w[order]),.95*w.sum())
    return max(.40,float(np.nextafter(scores[order[j]],np.inf)))


def personal_shift(scores):
    n = len(scores)
    return float(.04*n/(n+4)*np.clip((.20-np.median(scores))/.20,0,1)) if n else 0.


def relative(x,med):
    return (x-med)/(abs(x)+abs(med)+1e-8)


class Inputs:
    def __init__(self):
        self.m = pd.read_csv(OUT/'inputs.csv')
        self.raw = {k:np.load(OUT/(k+'.npy')) for k in ('low25','wide50')}
        self.users = pd.factorize(self.m.user)[0]
        self.n = self.users.max()+1
        self.trial = (self.m.role=='test').to_numpy()
        self.y = self.m.fall.to_numpy()
        self.fold = self.m.fold.to_numpy()
        self.ds = self.m.ds.to_numpy()
        self.gates = {}
        for k in self.raw:
            self.gates[k] = (~self.trial & eligible(self.m[k].to_numpy(),self.m[k+'_gyro'].to_numpy(),
                verified=~self.y,pending=False,firmware=False,suspected=False))
        require(not self.y[~self.trial].any(),'enrollment must be ADL')

    def ids(self,mask):
        return np.flatnonzero(self.trial & mask)

    def check(self,*masks):
        for i,a in enumerate(masks):
            for b in masks[:i]:
                require(set(self.users[a]).isdisjoint(self.users[b]),'participant leak')
                require(set(self.m.component[a]).isdisjoint(self.m.component[b]),'overlap leak')


class Cell:
    def __init__(self,data,mode,pool,kind):
        self.d = data
        self.kind = kind
        self.key = '-'.join([mode,pool,kind])
        v = data.raw[mode][:,int(pool=='top3')]
        self.x = v[:,20:] if kind=='shape' else v[:,:20]
        self.gate = data.gates[mode]
        self.rel = kind=='relative'

    def vector(self,idx,med=None):
        x = self.x[idx]
        if not self.rel:
            return x
        delta = np.zeros_like(x)
        if med is not None:
            centers = med[self.d.users[idx]]
            ok = np.isfinite(centers).all(1)
            delta[ok] = relative(x[ok],centers[ok])
        return np.column_stack([x,delta])

    def centers(self,idx):
        if not self.rel:
            return None
        med = np.full((self.d.n,20),np.nan,dtype='f4')
        for u in np.unique(self.d.users[idx]):
            med[u] = np.median(self.x[idx[self.d.users[idx]==u]],axis=0)
        return med

    def prune(self,model,idx,med):
        if not len(idx):
            return np.array([]),np.zeros(0,bool)
        scores = model.predict_proba(self.vector(idx,med))[:,1]
        cold = model.predict_proba(self.vector(idx))[:,1] if self.rel else scores
        return scores,admissible(scores,cold)

    def train(self,mask):
        ids = self.d.ids(mask)
        weights = balanced(self.d.m.iloc[ids])
        idx = np.flatnonzero(mask & self.gate)
        while True:
            med = self.centers(idx)
            rf = RandomForestClassifier(n_estimators=16,max_depth=6,min_samples_leaf=2,
                max_features='sqrt',bootstrap=False,random_state=505,n_jobs=1)
            rf.fit(self.vector(ids,med),self.d.y[ids],sample_weight=weights)
            if not self.rel:
                return rf,med,idx
            _,keep = self.prune(rf,idx,med)
            if keep.all():
                return rf,med,idx
            idx = idx[keep]

    def enroll(self,model,mask):
        idx = np.flatnonzero(mask & self.gate)
        shift = np.zeros(self.d.n)
        while True:
            med = self.centers(idx)
            scores,keep = self.prune(model,idx,med)
            if keep.all():
                break
            idx = idx[keep]
        for u in np.unique(self.d.users[idx]):
            shift[u] = personal_shift(scores[self.d.users[idx]==u])
        return med,shift,idx,scores

    def calibrate(self,model,mask):
        med,_,_,_ = self.enroll(model,mask)
        ids = self.d.ids(mask & ~self.d.y)
        scores = model.predict_proba(self.vector(ids,med))[:,1]
        return global_cut(scores,balanced(self.d.m.iloc[ids],False))

    def predict(self,model,cut,mask):
        med,shift,idx,accepted = self.enroll(model,mask)
        ids = self.d.ids(mask)
        scores = model.predict_proba(self.vector(ids,med))[:,1]
        changes = shift[self.d.users[ids]]
        require(np.all(cut-changes>.35),'gate lower bound')
        return ids,scores,changes,med,idx,accepted



def admissible(scores,cold):
    """Preserve the inherited strict positive and below-alert guard."""
    return (scores>0)&(cold>0)&(scores<.35)&(cold<.35)&np.isfinite(scores+cold)
