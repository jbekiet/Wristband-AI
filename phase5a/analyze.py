"""Class-conditional distribution comparisons and source-only prediction."""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.ensemble import ExtraTreesClassifier
from phase2.signal import NAMES
from external4.frozen import require
from .build import DEST, integrity
from .scores import replay, summarize


def stats(x,w):
    i = np.argsort(x)
    x = x[i]
    c = w[i].cumsum()/w.sum()
    return x,c,x[np.searchsorted(c,[.05,.25,.5,.75,.95])]


def compare(name,scope,fall,x,ds,w):
    a,b = [stats(x[ds==j],w[ds==j]) for j in 'WF']
    def cdf(r,t):
        return np.r_[0,r[1]][np.searchsorted(r[0],t,side='right')]
    ks = max(abs(cdf(a,t)-cdf(b,t)).max() for t in [a[0],b[0]])
    out = dict(feature=name,scope=scope,fall=fall,KS=ks)
    for label,r in zip('WF',[a,b]):
        out.update({label+str(p):v for p,v in zip([5,25,50,75,95],r[2])})
    return out


def distributions(m,test):
    rows = []
    for fall,g in m.groupby('fall'):
        ix = g.index
        ds = g.dataset.to_numpy()
        weights = np.ones(len(g))
        for col in list(m.columns)[m.columns.get_loc('hz'):]:
            if col!='peak' and g[col].notna().all():
                rows.append(compare(col,'physical',fall,g[col].to_numpy(),ds,weights))
        x = np.vstack([test[i][1] for i in ix])
        n = g['count'].to_numpy()
        for j,name in enumerate(NAMES):
            rows.append(compare(name,'windows',fall,x[:,j],np.repeat(ds,n),np.repeat(1/n,n)))
            rows.append(compare(name,'peak',fall,x[(n.cumsum()-n)+g.peak.to_numpy(),j],ds,weights))
    pd.DataFrame(rows).to_csv(DEST/'distributions.csv',index=False)


def splits(m):
    # Balance number of fall-contributing wearers in each domain. No model selection.
    rng = np.random.default_rng(502)
    part = {}
    for ds,g in m.groupby('dataset'):
        users = g.groupby('user').fall.any()
        for flag in [True,False]:
            for i,user in enumerate(rng.permutation(users[users==flag].index)):
                part[user] = i%4
    return m.user.map(part).to_numpy()


def representations(data,test):
    def peak(r):
        return r[1][r[0]['peak']].astype(float)
    base = {}
    for r in data:
        if r[0]['enroll']:
            require(not r[0]['fall'],'enrollment label')
            base.setdefault(r[0]['user'],[]).append(peak(r))
    raw = np.stack([peak(r) for r in test])
    med = np.stack([np.median(base[r[0]['user']],axis=0) for r in test])
    # Bounded fractional deviation. Both zero maps to zero.
    relative = (raw-med)/(abs(raw)+abs(med)+1e-8)
    return dict(original=raw,shape=np.stack([r[2] for r in test]),relative=relative)


def identity(m,reps):
    folds = splits(m)
    m.assign(identity_fold=folds)[['dataset','user','component','key','fall','shared','identity_fold']].to_csv(
        DEST/'identity_split.csv',index=False)
    y = (m.dataset=='F').to_numpy()
    rows,signals = [],[]
    for name,x in reps.items():
        for scope in ['all','common']:
            take = (m.shared!='').to_numpy() if scope=='common' else np.ones(len(m),bool)
            # Each component contributes unit mass, split over its recordings.
            w = 1/m.groupby('component').fall.transform('size').to_numpy()
            if scope=='common':
                w /= pd.Series(w).groupby([m.dataset,m.shared]).transform('sum').to_numpy()
            for ds in 'WF':
                mask = take & (m.dataset==ds).to_numpy()
                for j,feature in enumerate(NAMES):
                    signals.append(dict(dataset=ds,scope=scope,representation=name,feature=feature,
                        auc=roc_auc_score(m.fall[mask],x[mask,j],sample_weight=w[mask])))
            for fall in [False,True]:
                use = take & (m.fall.to_numpy()==fall)
                for k in range(4):
                    train,valid = use & (folds!=k),use & (folds==k)
                    require(not set(m.user[train])&set(m.user[valid]),'participant leak')
                    require(not set(m.component[train])&set(m.component[valid]),'component leak')
                    weights = w.copy()
                    for mask in [train,valid]:
                        for ds in [False,True]:
                            ii = mask & (y==ds)
                            if scope=='common':
                                for cat in m.shared[ii].unique():
                                    jj = ii & (m.shared.to_numpy()==cat)
                                    weights[jj] /= weights[jj].sum()
                            weights[ii] /= weights[ii].sum()
                    # Only target is acquisition source. No fitted model is exported.
                    clf = ExtraTreesClassifier(n_estimators=100,min_samples_leaf=5,
                        max_depth=8,random_state=51,n_jobs=1)
                    clf.fit(x[train],y[train],sample_weight=weights[train])
                    p = clf.predict_proba(x[valid])[:,1]
                    rows.append(dict(representation=name,scope=scope,fold=k,fall=fall,
                        n=valid.sum(),wearers=m.user[valid].nunique(),
                        auc=roc_auc_score(y[valid],p,sample_weight=weights[valid]),
                        balanced=balanced_accuracy_score(y[valid],p>=.5,sample_weight=weights[valid])))
    pd.DataFrame(rows).to_csv(DEST/'identity.csv',index=False)
    pd.DataFrame(signals).to_csv(DEST/'single_feature_auc.csv',index=False)


def main():
    integrity()
    data = joblib.load(DEST/'diagnostics.joblib')
    test = [r for r in data if not r[0]['enroll']]
    m = pd.DataFrame([r[0] for r in test])
    require(m.groupby('dataset').size().to_dict()==dict(F=2132,W=752),'counts')
    from .paths import paths
    paths(data)
    summarize(replay(data))
    distributions(m,test)
    identity(m,representations(data,test))
    prior = pd.read_csv('results_v3/predictions.csv').query("run=='direct_personal'")
    prior.groupby(['rate','fall']).agg(n=('key','size'),users=('user','nunique'),
        strict=('alarm','mean'),whole=('anywhere','mean')).to_csv(DEST/'rate_groups.csv')


if __name__=='__main__':
    main()


