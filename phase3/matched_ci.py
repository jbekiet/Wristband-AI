"""Paired cluster uncertainty at fixed descriptive ROC coordinates."""
import numpy as np
import pandas as pd
from .core import OUT
from .report import draws,REFERENCE
from .figures import RUNS


def coordinate(x,y,p,first):
    target = p*x[:,-1]
    # For fixed sensitivity use the left end of a flat ROC segment.
    j = ((x < target[:,None]) if first else (x <= target[:,None])).sum(1)
    i = np.arange(len(x))
    low,high = x[i,j-1],x[i,j]
    frac = (target-low)/(high-low)
    return (y[i,j-1]+frac*(y[i,j]-y[i,j-1]))/y[:,-1]


def sample(d,users,weights):
    ordered = d.sort_values("margin",ascending=False)
    wearers = np.searchsorted(users,ordered.user)
    ends = np.flatnonzero(np.r_[np.diff(ordered.margin)!=0,True])
    y = ordered.fall.to_numpy()
    out = []
    for w in np.array_split(weights,max(1,len(weights)//250)):
        m = w[:,wearers]
        tp = np.column_stack([np.zeros(len(m)),np.cumsum(m*y,axis=1)[:,ends]])
        fp = np.column_stack([np.zeros(len(m)),np.cumsum(m*~y,axis=1)[:,ends]])
        out.append(np.column_stack([coordinate(fp,tp,.05,False),coordinate(fp,tp,.10,False),
                                    coordinate(tp,fp,.90,True)]))
    return np.vstack(out)


if __name__=="__main__":
    pred = pd.read_csv(OUT/"predictions.csv")
    point = pd.read_csv(OUT/"matched.csv").set_index("run")
    users = np.sort(pred.user.unique())
    w = draws(users)
    names = ["sens_at_05","sens_at_10","fpr_at_90"]
    records = []
    for run in RUNS+["mean","median","percentile","context"]:
        d = pred[pred.run==run]
        arr = sample(d,users,w)
        np.testing.assert_allclose(sample(d,users,np.ones((1,len(users)),int))[0],
                                   point.loc[run,names].to_numpy(float))
        if run==REFERENCE:
            ref = arr
        for j,metric in enumerate(names):
            low,high = np.quantile(arr[:,j],[.025,.975])
            dl,dh = np.quantile(arr[:,j]-ref[:,j],[.025,.975])
            records.append(dict(run=run,metric=metric,estimate=point.loc[run,metric],
                          lower=low,upper=high,delta=point.loc[run,metric]-point.loc[REFERENCE,metric],
                          delta_lo=dl,delta_hi=dh))
    pd.DataFrame(records).to_csv(OUT/"matched_intervals.csv",index=False)

