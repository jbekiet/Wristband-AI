"""Descriptive estimates only. Nothing in this module selects a threshold."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from threadpoolctl import threadpool_limits
from phase2.report import summary
from .core import OUT

REFERENCE = "direct_general"
METRICS = ["sensitivity","specificity","precision","f1","f2","fpr","median_sec","p90_sec"]


def at(x,y,level,first=False):
    # Ordered empirical ROC segments, including verticals and horizontal ties.
    i = np.searchsorted(x,level,side="left" if first else "right")
    if i==len(x):
        return y[-1]
    if i==0 or x[i]==level:
        return y[i]
    if x[i-1]==level:
        return y[i-1]
    return y[i-1]+(level-x[i-1])*(y[i]-y[i-1])/(x[i]-x[i-1])


def matched(d,base):
    fp,tp,_ = roc_curve(d.fall,d.margin,drop_intermediate=False)
    return dict(sens_at_05=at(fp,tp,.05),sens_at_10=at(fp,tp,.10),
                sens_at_ref=at(fp,tp,base["fpr"]),fpr_at_90=at(tp,fp,.90,True),
                fpr_at_ref=at(tp,fp,base["sensitivity"],True))


def draws(users):
    # Preserve age strata and use identical draws across runs for paired differences.
    rng = np.random.default_rng(2026)
    return np.hstack([rng.multinomial(n,np.full(n,1/n),size=5000)
                      for n in (sum(users<21),sum(users>=21))])


def bootstrap(d,users,weights):
    y,a = d.fall,d.alarm
    person = np.searchsorted(users,d.user)
    tn,fp,fn,tp = [weights @ np.bincount(person[mask],minlength=len(users))
                   for mask in (~y&~a,~y&a,y&~a,y&a)]
    data = dict(sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),precision=tp/(tp+fp),
                f1=2*tp/(2*tp+fn+fp),f2=5*tp/(5*tp+4*fn+fp),fpr=fp/(tn+fp))
    # Weighted order statistics on detections only (same linear quantiles as pandas).
    ok = y&a
    values,ind = np.unique(d.latency[ok],return_inverse=True)
    table = np.zeros((len(users),len(values)),dtype=np.int64)
    np.add.at(table,(person[ok],ind),1)
    counts = np.cumsum(weights@table,axis=1)
    for q,name in [(.5,"median_sec"),(.9,"p90_sec")]:
        target = (tp-1)*q
        low = np.floor(target)
        lo = values[(counts<=low[:,None]).sum(1)]
        hi = values[(counts<=np.ceil(target)[:,None]).sum(1)]
        data[name] = lo+(hi-lo)*(target-low)
    return data


def main():
    d = pd.read_csv(OUT/"predictions.csv")
    users = np.sort(d.user.unique())
    weights = draws(users)
    ref = d[d.run==REFERENCE]
    base = summary(ref)
    reference = bootstrap(ref,users,weights)
    metrics,ci,match,groups = [],[],[],[]
    for run,g in d.groupby("run"):
        m = summary(g)
        metrics.append(dict(run=run,**m))
        if not run.endswith("_seq"):
            match.append(dict(run=run,**matched(g,base)))
        for name,v in bootstrap(g,users,weights).items():
            lo,hi = np.quantile(v,[.025,.975])
            dl,dh = np.quantile(v-reference[name],[.025,.975])
            ci.append(dict(run=run,metric=name,estimate=m[name],lower=lo,upper=hi,
                           delta=m[name]-base[name],delta_lo=dl,delta_hi=dh))
        for column in ["user","rate","activity","cohort","fold"]:
            for key,sub in g.groupby(column):
                groups.append(dict(run=run,dimension=column,group=key,**summary(sub)))
    seq = pd.read_csv(OUT/"sequential.csv")
    sim = [dict(run=run,seed=seed,**summary(g)) for (run,seed),g in seq.groupby(["run","seed"])]
    for name,items in [("metrics",metrics),("intervals",ci),("matched",match),
                       ("subgroups",groups),("orders",sim)]:
        pd.DataFrame(items).to_csv(OUT/(name+".csv"),index=False)
    print(pd.DataFrame(metrics).set_index("run")[["tp","fp","sensitivity","specificity","f2"]].round(4))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

