"""Participant splits, candidate fits, calibration and enrollment."""
from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from fallband.model import train
from .signal import SETS
from .profiles import Personal

QUANTILES = [.85,.90,.925,.95,.975,.99]
METHODS = ["mean","median","context"]


def splits(outer):
    dev = [(outer+j)%5 for j in range(1,5)]
    for j,valid in enumerate(dev):
        cal = dev[(j+1)%4]
        yield tuple(g for g in dev if g not in (cal,valid)), cal, valid


@dataclass(frozen=True)
class Spec:
    path: str
    seconds: int
    features: str
    family: str
    param: float = .1
    method: str = "none"

    @property
    def name(self):
        return f"{self.family}_{self.path}_{self.seconds}_{self.features}_{self.param:g}_{self.method}"


def candidates():
    yield Spec("legacy",2,"base","IF",64)
    yield Spec("legacy",2,"base","personal",64,"mean")
    yield Spec("legacy",2,"base","LR")
    for path in ("clock50","low25"):
        for sec in (1,2,3):
            for fs in (SETS if sec==2 else ("full",)):
                for c in (.1,1):
                    yield Spec(path,sec,fs,"LR",c)
        for depth in (4,6):
            yield Spec(path,2,"full","RF",depth)
        yield Spec(path,2,"base","IF",64)
        for method in METHODS:
            yield Spec(path,2,"base","personal",64,method)
            for c in (.1,1):
                yield Spec(path,2,"full","hybrid",c,method)


def adapt(b, iso, cal, enroll, valid, method, linear=None, legacy=False):
    peaks = b.maxima(iso)
    base = float(np.quantile(peaks[cal],.90))
    normal = cal & (peaks < base)
    active = (b.x[:,4] >= 1.5).astype(int)
    contexts = np.zeros(len(peaks),int)
    for i in np.flatnonzero(normal | enroll):
        j = b.begin[i]
        contexts[i] = active[j+iso[j:j+b.count[i]].argmax()]
    centers = [np.median(peaks[normal]) if method=="median" else peaks[normal].mean()]
    if method=="context":
        centers = [peaks[normal & (contexts==j)].mean() if np.any(normal & (contexts==j))
                   else peaks[normal].mean() for j in range(2)]
    profiles = {int(u):Personal(method,base,centers) for u in np.unique(b.user[valid])}
    # Protect all candidate operating points, including the most permissive.
    hybrid = linear is not None
    def score(index, threshold):
        margin = iso[index]-threshold
        return linear[index]+8*margin if hybrid else margin

    guard = np.quantile(b.maxima(score(slice(None),base))[cal],.9 if legacy else min(QUANTILES))
    for i in np.flatnonzero(enroll):
        p = profiles[b.user[i]]
        sl = slice(b.begin[i], b.begin[i]+b.count[i])
        thresholds = np.array([p.threshold(0),p.threshold(1)])[active[sl]]
        flagged = (np.any(iso[sl]>=thresholds) or
                   np.any(score(sl,thresholds)>=guard) or np.any(score(sl,base)>=guard))
        p.commit(float(peaks[i]),contexts[i],verified=True,suspected=bool(flagged),
                 firmware=False,pending=False)
    thresholds = np.full((32,2),base)
    for u,p in profiles.items():
        thresholds[u] = [p.threshold(0),p.threshold(1)]
    return score(slice(None),thresholds[b.user[b.idx],active]),profiles,base


class Fold:
    def __init__(self,batches,training,calibration,validation):
        self.batches = batches
        self.cache = {}
        b = next(iter(batches.values()))
        self.train = np.isin(b.groups,training)
        self.cal = (b.groups==calibration) & ~b.fall
        self.valid = (b.groups==validation) & ~b.enroll
        self.enroll = (b.groups==validation) & b.enroll
        self.use = self.cal | self.valid | self.enroll
        assert not np.any(self.train & self.use)

    def fit(self,b,s,kind):
        fields = SETS["base" if kind=="IF" else s.features]
        key = (s.path,s.seconds,tuple(fields),kind,64 if kind=="IF" else s.param)
        if key in self.cache:
            return self.cache[key]
        x = b.x[:,fields]
        fit = (self.train & ~b.fall)[b.idx]
        y = b.fall[b.idx]
        if kind=="IF":
            estimator = train(x[fit])
        else:
            fit |= self.train[b.idx] & y & b.strict
            # Equal recording mass per class, regardless of duration.
            counts = np.bincount(b.idx[fit],minlength=len(b.count))
            w = 1/counts[b.idx[fit]]
            target = y[fit]
            for c in (True,False):
                w[target==c] *= len(w)/2/w[target==c].sum()
            if kind=="LR":
                estimator = make_pipeline(StandardScaler(),LogisticRegression(alpha=1/s.param,max_iter=500))
                estimator.fit(x[fit],target,logisticregression__sample_weight=w)
            else:
                estimator = RandomForestClassifier(n_estimators=16,max_depth=int(s.param),
                    min_samples_leaf=8,random_state=42,n_jobs=1).fit(x[fit],target,sample_weight=w)
        scores = np.zeros(len(x))
        mask = self.use[b.idx]
        if kind=="IF":
            scores[mask] = -estimator.score_samples(x[mask])
        elif kind=="LR":
            scores[mask] = estimator.decision_function(x[mask])
        else:
            scores[mask] = estimator.predict_proba(x[mask])[:,1]
        self.cache[key] = estimator,scores
        return estimator,scores

    def predict(self,s):
        b = self.batches[s.path,s.seconds]
        models,profiles,base = {},{},None
        linear = None
        if s.family in ("LR","RF","hybrid"):
            kind = "RF" if s.family=="RF" else "LR"
            models[kind],linear = self.fit(b,s,kind)
            scores = linear
        if s.family in ("IF","personal","hybrid"):
            models["IF"],scores = self.fit(b,s,"IF")
            if s.method!="none":
                scores,profiles,base = adapt(b,scores,self.cal,self.enroll,self.valid,
                                              s.method,linear,s.path=="legacy")
        # Calibration users retain the global profile. No validation scores enter quantiles.
        thresholds = np.quantile(b.maxima(scores)[self.cal],QUANTILES)
        return b,scores,thresholds,dict(models=models,profiles=profiles,baseline=base)


def resources(s,bundle):
    trees = [t.tree_ for m in ("RF","IF") if m in bundle["models"]
             for t in bundle["models"][m].estimators_]
    nodes = sum(t.node_count for t in trees)
    # float32 fused LR scale and bias, 8 byte tree records plus per-tree count.
    storage = 8*nodes+len(trees)+64
    if "LR" in bundle["models"]:
        storage += 4*(len(SETS[s.features])+1)
    hz = 25 if s.path=="low25" else 50
    # 6 axes, block scratch, max 2 histories, SOS state, scalar scratch.
    ram = 6*hz*s.seconds*4 + 6*25*4 + 128 + 5*2*6*4 + 512
    assert storage<=65536 and ram<=8192
    return dict(nodes=nodes,model_bytes=storage,ram_bytes=ram)

