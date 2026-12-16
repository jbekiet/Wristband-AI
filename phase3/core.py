"""RF training, calibration and fail-closed personal score thresholds."""
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from phase2.signal import SETS
from phase2.prepare import CACHE

OUT = Path("results_v3")
V2 = Path("results_v2")
QS = (.80,.85,.90,.925,.95,.975,.99)
OBJECTIVES = ("fp05","fp10","sens90")


def data():
    rows, batches = joblib.load(CACHE)
    return rows, batches["low25",2]


@dataclass(frozen=True)
class RF:
    trees: int = 16
    depth: int = 6
    features: str = "full"
    weight: float = 1.


MODELS = {"control":RF(), "trees12":RF(12), "trees24":RF(24),
          "depth4":RF(depth=4), "depth5":RF(depth=5), "depth7":RF(depth=7),
          "no_diff":RF(features="no_differences"), "no_seq":RF(features="no_sequence"),
          "weight075":RF(weight=.75), "weight150":RF(weight=1.5)}


@dataclass(frozen=True)
class Policy:
    kind: str = "general"
    prior: int = 4
    cap: float = .04
    param: float = 0.


POLICIES = {"general":Policy()}
for kind,params in [("mean",[0]),("median",[0]),("percentile",[.75,.9]),("context",[1,2])]:
    for param in params:
        for prior,cap in [(4,.04),(10,.08)]:
            POLICIES[f"{kind}-{param}-{prior}"] = Policy(kind,prior,cap,param)


def population(b, training, cfg):
    train = np.isin(b.groups,training)[b.idx]
    y = b.fall[b.idx]
    fit = train & (~y | b.strict)
    target = y[fit]
    counts = np.bincount(b.idx[fit],minlength=len(b.count))
    w = 1/counts[b.idx[fit]]
    for c in (True,False):
        w[target==c] *= len(w)/2/w[target==c].sum()
    w[target] *= cfg.weight
    model = RandomForestClassifier(n_estimators=cfg.trees,max_depth=cfg.depth,
              min_samples_leaf=8,random_state=42,n_jobs=1)
    return model.fit(b.x[:,SETS[cfg.features]][fit],target,sample_weight=w)


def resources(model):
    nodes = [t.tree_.node_count for t in model.estimators_]
    assert max(nodes)<=255
    storage = 8*sum(nodes)+len(nodes)+128
    # 6 axes x 50, block, biquads, 2 histories, feature and quantile scratch,
    # indices, accumulators and profile scalars. Flash-resident trees.
    ram = 1200+600+240+128+80+64+512
    if storage>65536 or ram>8192:
        raise ValueError("Budget exceeded")
    return dict(nodes=sum(nodes),storage=storage,ram=ram)


def location(values,p):
    if p.kind in ("median","percentile"):
        q = .5 if p.kind=="median" else p.param
        a = sorted(values)
        i = (len(a)-1)*q
        lo = int(i)
        return a[lo]+(i-lo)*(a[min(lo+1,len(a)-1)]-a[lo])
    return sum(values)/len(values)


def combined_alert(firmware,addon):
    return bool(firmware or addon)


class Profile:
    def __init__(self,policy,base,reference):
        self.p,self.base,self.reference = policy,base,reference
        self.history = [deque(maxlen=16),deque(maxlen=16)]
        self.accepted = 0

    def cut(self,c):
        c = c if self.p.kind=="context" else 0
        h = self.history[c]
        if not h or self.p.kind=="general":
            return self.base
        shift = (location(h,self.p)-self.reference[c])*len(h)/(len(h)+self.p.prior)
        return min(1.,max(0.,self.base+max(-self.p.cap,min(self.p.cap,shift))))

    def predict(self,scores,gyro):
        if self.p.kind=="context":
            return scores-np.where(gyro>=self.p.param,self.cut(1),self.cut(0))
        return scores-self.cut(0)

    def commit(self,scores,gyro,*,verified=False,firmware=True,suspected=True,pending=True):
        # Call once after the entire episode resolves. Reject even if a later
        # verification says normal when either the personal or global rule fired.
        if (self.p.kind=="general" or verified is not True or firmware is not False
                or suspected is not False or pending is not False or not len(scores)
                or scores.shape!=gyro.shape or not np.isfinite(gyro).all()
                or not np.isfinite(scores).all() or scores.min()<0 or scores.max()>1):
            return False
        i = scores.argmax()
        if not 0<scores[i]<self.base or (self.predict(scores,gyro)>=0).any():
            return False
        c = int(self.p.kind=="context" and gyro[i]>=self.p.param)
        self.history[c].append(float(scores[i]))
        self.accepted += 1
        return True


class Replay:
    def __init__(self,b,model,cfg,cal,val):
        self.b = b
        self.valid = (b.groups==val)&~b.enroll
        self.enroll = np.flatnonzero((b.groups==val)&b.enroll)
        self.cal = (b.groups==cal)&~b.fall
        self.users = np.unique(b.user[self.valid])
        self.gyro = b.x[:,4]
        mask = (self.cal | (b.groups==val))[b.idx]
        self.scores = np.zeros(len(b.idx))
        self.scores[mask] = model.predict_proba(b.x[:,SETS[cfg.features]][mask])[:,1]
        self.peaks = b.maxima(self.scores)[self.cal]
        self.contexts = np.array([self.gyro[sl][self.scores[sl].argmax()]
                                  for sl in map(self.span,np.flatnonzero(self.cal))])

    def span(self,i):
        return slice(self.b.begin[i],self.b.begin[i]+self.b.count[i])

    def enroll_profiles(self,q,p):
        base = float(np.quantile(self.peaks,q))
        ok = (self.peaks>0)&(self.peaks<base)
        reference = []
        for c in (0,1):
            take = ok & ((self.contexts>=p.param)==c) if p.kind=="context" else ok
            reference.append(location(self.peaks[take if take.any() else ok],p))
        profiles = {int(u):Profile(p,base,reference) for u in self.users}
        if p.kind!="general":
            for i in self.enroll:
                sl = self.span(i)
                profiles[self.b.user[i]].commit(self.scores[sl],self.gyro[sl],
                    verified=True,firmware=False,suspected=False,pending=False)
        return profiles

    def frozen(self,profiles):
        cuts = np.zeros((32,2))
        for u,p in profiles.items():
            cuts[u] = p.cut(0),p.cut(1)
        policy = next(iter(profiles.values())).p
        ctx = (self.gyro>=policy.param).astype(int) if policy.kind=="context" else 0
        return self.scores-cuts[self.b.user[self.b.idx],ctx]

    def sequential(self,profiles,seed):
        rng = np.random.default_rng(seed)
        margin = np.full(len(self.scores),-np.inf)
        log = []
        for u,profile in profiles.items():
            trials = np.flatnonzero(self.valid & (self.b.user==u))
            for step,i in enumerate(rng.permutation(trials)):
                sl = self.span(i)
                v,g = self.scores[sl],self.gyro[sl]
                before = profile.cut(0),profile.cut(1)
                margin[sl] = profile.predict(v,g)
                alarm = bool((margin[sl]>=0).any())
                # Ground truth feedback is released only after prediction.
                verified = not bool(self.b.fall[i])
                accepted = profile.commit(v,g,verified=verified,suspected=alarm,
                                          firmware=False,pending=False)
                log.append(dict(user=u,trial=i,step=step,verified=verified,alarm=alarm,
                                accepted=accepted,peak=max(v),base=profile.base,
                                quiet=before[0],active=before[1],
                                next_quiet=profile.cut(0),next_active=profile.cut(1)))
        return margin,log

