"""Fit-only bag processing. No outer or calibration users in the miner or seed RF."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from phase2.signal import ROOT
from phase5b.core import balanced
from phase5c.run import Replay
from external4.frozen import require
from .features import OUT

HARD = {'jump':['D08','A026','A027'],'jog':['D02','A024','A025'],
        'shake':['A011'],'table':['D09','A012']}


def activity(key):
    code = key.split('/')[0] if key.startswith(('D','F')) else key.split('_')[2]
    return next((k for k,codes in HARD.items() if code in codes),'')


class Events(Replay):
    def __init__(self,d):
        super().__init__(d,'wide50')
        with np.load(OUT/'events.npz') as a:
            np.testing.assert_array_equal(self.n,a['n'])
            self.x = dict(physical=self.single,sequence=a['sequence'],soft=a['soft'])
            self.prior = a['prior']
        self.ann = pd.read_csv(ROOT/'fall_timestamps.csv').set_index('filename')
        self.intensity = self.peak(self.single[:,1])
        self.spin = np.add.reduceat(self.single[:,4].astype(float),self.start)/self.n

    def bounds(self,fit):
        return np.quantile(self.intensity[self.d.ids(fit & self.d.y)],[1/3,2/3])

    def evidence(self,s,path):
        value = s
        if path=='confirm':
            value = np.minimum(s,np.r_[-1.,s[:-1]])
            value[self.initial] = -1.
        return np.ones_like(s,bool),s,value

    def infer(self,rf,kind,mask):
        take = mask[self.record]
        s = np.full(len(take),-1.)
        s[take] = rf.predict_proba(self.x[kind][take])[:,1]
        return s


def halves(d,fit):
    m = d.m[fit & d.trial]
    left = set()
    for _,t in m.groupby('ds'):
        flags = t.groupby('user').fall.any()
        for flag in [False,True]:
            left.update(sorted(flags[flags==flag].index)[::2])
    a = d.m.user.isin(left).to_numpy()
    return fit&a,fit&~a


class Bags:
    def __init__(self,r,fit):
        self.r,self.fit,d = r,fit,r.d
        self.ids = d.ids(fit)
        self.base = {}
        for i in self.ids:
            u = r.start[i]+np.arange(r.n[i])
            if d.y[i] and d.ds[i]=='W':
                a,b = r.ann.loc[d.m.key[i],['start_time','end_time']]
                center = 1.25+.5*r.tick[u]
                u = u[(center>=a)&(center<=b)]
                require(len(u)>0,'no training witness')
            seed = u[r.prior[u].argmax()]
            self.base[i] = np.array([seed]) if d.y[i] else np.unique(np.r_[seed,
                u[np.linspace(0,len(u)-1,min(5,len(u))).round().astype(int)]])

    def forest(self,kind,fit,mil=None,mine=None,weighted=False):
        r,d = self.r,self.r.d
        ids = d.ids(fit)
        weights = balanced(d.m.iloc[ids]).copy()
        if weighted:
            low = r.bounds(fit)[0]
            for user in np.unique(d.users[ids]):
                take = (d.users[ids]==user)&d.y[ids]
                if take.any():
                    total = weights[take].sum()
                    weights[take & (r.intensity[ids]<=low)] *= 2
                    weights[take] *= total/weights[take].sum()
        rows,mass = [],[]
        for i,w in zip(ids,weights):
            group = self.base[i] if not mil or i not in mil else [mil[i]]
            hard = mine is not None and i in mine
            rows.extend(group)
            mass.extend([w*(.5 if hard else 1)/len(group)]*len(group))
            if hard:
                rows.append(mine[i])
                mass.append(w*.5)
        idx = np.asarray(rows)
        require((fit & d.trial)[r.record[idx]].all(),'fit isolation')
        rf = RandomForestClassifier(n_estimators=16,max_depth=6,min_samples_leaf=2,
             bootstrap=False,max_features='sqrt',random_state=505,n_jobs=1)
        rf.fit(r.x[kind][idx],d.y[r.record[idx]],sample_weight=mass)
        return rf

    def crossfit(self,kind,log):
        r,d = self.r,self.r.d
        a,b = halves(d,self.fit)
        d.check(a,b)
        winners,negative,post,part = {},{}, {},{}
        for j,(train,held) in enumerate([(a,b),(b,a)]):
            seed = self.forest(kind,train)
            scores = r.infer(seed,kind,held&d.trial)
            for i in d.ids(held):
                cat = activity(d.m.key[i])
                if d.y[i] and d.ds[i]!='F' or not d.y[i] and not cat:
                    continue
                start = r.start[i]
                at = start+scores[start:start+r.n[i]].argmax()
                post[i],part[i] = scores[at],j
                if d.y[i]:
                    winners[i] = at
                else:
                    negative[i] = at
        hard = {}
        for cat in HARD:
            ids = [i for i in sorted(negative) if activity(d.m.key[i])==cat]
            for i in sorted(ids,key=lambda i:-post[i])[:(len(ids)+1)//2]:
                hard[i] = negative[i]
        for i,t in {**winners,**negative}.items():
            log.append(dict(id=i,kind=kind,half=part[i],category=activity(d.m.key[i]) or 'fall',
                score=post[i],hop=t-r.start[i],seed_hop=r.prior[r.start[i]:r.start[i]+r.n[i]].argmax(),
                used=i in hard or i in winners))
        return winners,hard

    def models(self,log):
        yield 'physical','physical',self.forest('physical',self.fit)
        for kind in ['sequence','soft']:
            mil,mine = self.crossfit(kind,log)
            if kind=='sequence':
                yield 'sequence',kind,self.forest(kind,self.fit)
                yield 'mil',kind,self.forest(kind,self.fit,mil)
                yield 'mining',kind,self.forest(kind,self.fit,mine=mine)
                yield 'weighted',kind,self.forest(kind,self.fit,mil,mine,True)
            yield ('both' if kind=='sequence' else 'soft'),kind,self.forest(kind,self.fit,mil,mine)


