"""Paired participant bootstrap on label-joined, already sealed outputs."""
import numpy as np
import pandas as pd
from .frozen import RUNS,FOLDS,require

FIELDS=("sensitivity","specificity","precision","f1","f2","fpr")


def rates(counts):
    tn,fp,fn,tp=np.moveaxis(np.asarray(counts,dtype=float),-1,0)
    with np.errstate(invalid="ignore",divide="ignore"):
        return np.stack([tp/(tp+fn),tn/(tn+fp),tp/(tp+fp),2*tp/(2*tp+fp+fn),
                        5*tp/(5*tp+4*fn+fp),fp/(tn+fp)],axis=-1)


def counts(d,w=None,alarm="alarm"):
    y=d.fall.to_numpy(int)
    return np.bincount(2*y+d[alarm].to_numpy(int),weights=w,minlength=4)


def metrics(c):
    return dict(zip(("tn","fp","fn","tp",*FIELDS),[*c,*rates(c)]))


def participant_draws(d):
    by=d.groupby("subject").fall.max()
    rng=np.random.default_rng(42)
    order=[]
    weights=[]
    for flag,n in [(True,9),(False,4)]:
        group=by[by==flag].index.tolist()
        require(len(group)==n,"Wearer stratum")
        order.extend(group)
        weights.append(rng.multinomial(n,np.ones(n)/n,size=5000))
    return order,np.vstack([np.ones(13),np.hstack(weights)])


def table(d):
    people,draws=participant_draws(d)
    estimates,intervals=[],[]
    for unit in ["recording","component"]:
        samples={}
        for model in RUNS:
            per_fold=[]
            for k in FOLDS:
                sub=d[(d.run==model)&(d.fold==k)]
                groups=dict(list(sub.groupby("subject")))
                c=np.stack([counts(groups[u],groups[u].weight if unit=="component" else None)
                            for u in people])
                total=draws@c
                vals=rates(total)
                estimates.append(dict(unit=unit,run=model,fold=k,**metrics(total[0])))
                per_fold.append(vals)
                samples[model,str(k)]=vals
            avg=np.mean(per_fold,axis=0)
            samples[model,"mean"]=avg
            estimates.append(dict(unit=unit,run=model,fold="mean",**dict(zip(FIELDS,avg[0]))))
        for (model,k),values in samples.items():
            for name,arr in [(model,values),(model+"-V2",values-samples["V2",k])]:
                if name=="V2-V2":
                    continue
                for key,v in zip(FIELDS,arr.T):
                    valid=v[1:][np.isfinite(v[1:])]
                    lo,hi=np.quantile(valid,[.025,.975]) if len(valid) else (np.nan,np.nan)
                    intervals.append(dict(unit=unit,fold=k,contrast=name,metric=key,
                                     estimate=v[0],lower=lo,upper=hi,draws=len(valid)))
    return pd.DataFrame(estimates),pd.DataFrame(intervals)

