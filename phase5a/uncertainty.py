"""Conditional participant bootstrap, preserving matched external fold re-use."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from .build import DEST


def bootstrap(d,users,weights):
    # Precompute all fall vs normal pair credits within each person pair.
    y = d.fall.to_numpy()
    s = d.margin.to_numpy()
    group = (d.user.to_numpy()[:,None]==users[None,:]).astype(float)
    diff = s[y,None]-s[~y]
    credit = group[y].T @ ((diff>0)+.5*(diff==0)) @ group[~y]
    pos,neg = group[y].sum(0),group[~y].sum(0)
    np.testing.assert_allclose(credit.sum()/(pos.sum()*neg.sum()),roc_auc_score(y,s))
    auc = ((weights@credit)*weights).sum(1)/((weights@pos)*(weights@neg))
    sens = (weights@group[y & (s>=0)].sum(0))/(weights@pos)
    spec = (weights@group[~y & (s<0)].sum(0))/(weights@neg)
    return np.stack([auc,sens,spec])


def draws(d,rng):
    flags = d.groupby('user').fall.any()
    users = flags.index.to_numpy()
    w = np.zeros((5000,len(users)))
    for flag in [False,True]:
        mask = flags.to_numpy()==flag
        n = mask.sum()
        if n:
            w[:,mask] = rng.multinomial(n,np.full(n,1/n),size=len(w))
    return users,w


def main():
    d = pd.read_csv(DEST/'replay.csv',low_memory=False).query("mode=='original'")
    rng = np.random.default_rng(510)
    ext = draws(d[d.dataset=='F'],rng)
    dev = {k:draws(d[(d.dataset=='W')&(d.fold==k)],rng) for k in [1,4]}
    rows = []
    for name,g in d.groupby('model'):
        values = {}
        for ds,h in g.groupby('dataset'):
            values[ds] = np.mean([bootstrap(v,*(ext if ds=='F' else dev[k]))
                                  for k,v in h.groupby('fold')],axis=0)
        values['F-W'] = values['F']-values['W']
        for ds,val in values.items():
            for measure,a in zip(['auc','sensitivity','specificity'],val):
                lo,hi = np.quantile(a,[.025,.975])
                rows.append(dict(model=name,dataset=ds,metric=measure,lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(DEST/'intervals.csv',index=False)


if __name__=='__main__':
    main()

