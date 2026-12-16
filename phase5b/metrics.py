"""Equal recording and equal component results with paired participant resampling."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,roc_curve,precision_recall_curve
from .audit_w import OUT

NAMES = ['tn','fp','fn','tp','sens','spec','precision','f1','f2','fpr','auc','ap','tpr05','tpr10']


def samples(d):
    flags = d.groupby('user').fall.any()
    people = flags.index
    rng = np.random.default_rng(505)
    w = np.ones((2000,len(people)),dtype=np.float32)
    for ds in ['S','W']:
        for flag in [False,True]:
            take = people.str.startswith(ds)&(flags.to_numpy()==flag)
            n = take.sum()
            if n:
                w[:,take] = rng.multinomial(n,np.full(n,1/n),size=len(w))
    return people,w


def ratio(a,b):
    return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)


def metrics(g,people,draws,component=False):
    # One column per unique margin. A tie enters ROC and PR in a single step.
    score = g.margin.to_numpy()
    y = g.fall.to_numpy()
    user = people.get_indexer(g.user)
    weight = 1/g.groupby('component').fall.transform('size').to_numpy() if component else np.ones(len(y))
    distinct,ix = np.unique(-score,return_inverse=True)
    bins = []
    for mask in [y,~y]:
        mat = np.zeros((len(people),len(distinct)))
        np.add.at(mat,(user[mask],ix[mask]),weight[mask])
        bins.append(mat)
    blocks = []
    stop = (distinct<=0).sum()-1
    for start in range(0,len(draws),128):
        w = draws[start:start+128]
        pos,neg = [w@b for b in bins]
        a,b = pos.cumsum(1),neg.cumsum(1)
        p,n = a[:,-1],b[:,-1]
        tp,fp = (a[:,stop],b[:,stop]) if stop>=0 else (np.zeros(len(w)),np.zeros(len(w)))
        fn,tn = p-tp,n-fp
        auc = ((a-.5*pos)*neg).sum(1)/(p*n)
        ap = (ratio(a,a+b)*pos).sum(1)/p
        matched = [np.where(b<=n[:,None]*q+1e-10,a,0).max(1)/p for q in (.05,.10)]
        blocks.append(np.column_stack([tn,fp,fn,tp,tp/p,tn/n,ratio(tp,tp+fp),
            ratio(2*tp,2*tp+fp+fn),ratio(5*tp,5*tp+fp+4*fn),fp/n,auc,ap,*matched]))
    return np.vstack(blocks)


def groups(d):
    for name,g in d.groupby('cell'):
        yield name,g
    for a,g in d[d.chosen].groupby('architecture'):
        yield 'inner_'+a,g
    yield 'inner_all',d[d.primary]


def main():
    d = pd.read_csv(OUT/'predictions.csv',low_memory=False)
    results,intervals,curves,diffs = [],[],[],[]
    for scenario,t in d.groupby('scenario'):
        for source in (['both','F','W'] if scenario=='pool' else [t.ds.iloc[0]]):
            sub = t if source=='both' else t[t.ds==source]
            people,w = samples(sub.drop_duplicates('key'))
            draws = np.vstack([np.ones(len(people)),w])
            paired = {}
            for name,g in groups(sub):
                assert g.key.is_unique and len(g)==sub.key.nunique()
                info = dict(scenario=scenario,source=source,cell=name)
                stats = metrics(g,people,draws)
                np.testing.assert_allclose(stats[0,10:12],[roc_auc_score(g.fall,g.margin),
                                                          average_precision_score(g.fall,g.margin)])
                for scope,row in [('record',stats[0]),('component',metrics(g,people,draws[:1],True)[0])]:
                    results.append(dict(**info,unit=scope,**dict(zip(NAMES,row))))
                for j,metric in enumerate(NAMES[4:],4):
                    low,high = np.quantile(stats[1:,j],[.025,.975])
                    intervals.append(dict(**info,metric=metric,estimate=stats[0,j],lo=low,hi=high))
                paired[name] = stats
                f,s,_ = roc_curve(g.fall,g.margin)
                p,r,_ = precision_recall_curve(g.fall,g.margin)
                for kind,x,y in [('ROC',f,s),('PR',r,p)]:
                    curves.append(pd.DataFrame(dict(**info,kind=kind,x=x,y=y)))
            for prefix,baseline in [('inner_','inner_GG'),('low25-peak-','low25-peak-physical-G')]:
                for name,stats in paired.items():
                    if name.startswith(prefix) and name!=baseline:
                        delta = stats-paired[baseline]
                        for j,metric in enumerate(NAMES[4:],4):
                            lo,hi = np.quantile(delta[1:,j],[.025,.975])
                            diffs.append(dict(scenario=scenario,source=source,cell=name,reference=baseline,
                                metric=metric,estimate=delta[0,j],lo=lo,hi=hi))
            print(scenario,source,flush=True)
    for name,rows in [('metrics',results),('intervals',intervals),('paired',diffs)]:
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
    pd.concat(curves).to_csv(OUT/'curves.csv',index=False)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()

