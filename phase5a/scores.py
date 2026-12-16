"""Read-only paired sensitivity probes on the four frozen forests."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from external4.frozen import OUT, forests, FIXED, require
from .build import DEST, MAP

RUN = dict(V2='direct_general',Depth7='control_depth7',Personal='direct_personal')


def replay(data):
    w = pd.read_csv('results_v3/predictions.csv')
    f = pd.read_csv(OUT/'joined.csv')
    wp = pd.read_csv('results_v3/profiles.csv').query("run=='direct_personal'").set_index('user')
    fp = pd.read_csv(OUT/'profiles.csv')
    frames = []
    for k in [1,4]:
        base,deep = forests(k)
        for ds in ['W','F']:
            rows = [r for r in data if not r[0]['enroll'] and r[0]['dataset']==ds
                    and r[0]['fold'] in [-1,k]]
            m = pd.DataFrame([r[0] for r in rows]).set_index('key')
            m['fold'] = k
            if ds=='W':
                p = wp.loc[m.user.str[1:].astype(int)]
            else:
                people = f.drop_duplicates('key').set_index('key').loc[m.index,'wearer']
                p = fp[fp.fold==k].set_index('wearer').loc[people]
            require((abs(p.base-FIXED[k]['base'])<1e-12).all(),'profile fold')
            ix = np.repeat(np.arange(len(m)),m['count'])
            start = np.cumsum(m['count'].to_numpy())-m['count'].to_numpy()
            for mode in ['original',*rows[0][3]]:
                x = np.vstack([r[1] if mode=='original' else r[3][mode] for r in rows])
                raw = base.predict_proba(x)[:,1]
                personal = np.where(x[:,4]>=2,p.active.to_numpy()[ix],p.quiet.to_numpy()[ix])
                for name,v,cut in [('V2',raw,FIXED[k]['base']),
                                   ('Depth7',deep.predict_proba(x)[:,1],FIXED[k]['deep']),
                                   ('Personal',raw,personal)]:
                    d = m[['dataset','fold','user','fall','activity','shared','component','hz','count']].copy()
                    d['mode'],d['model'] = mode,name
                    d['score'] = np.maximum.reduceat(v,start)
                    d['margin'] = np.maximum.reduceat(v-cut,start)
                    d['peak_margin'] = (v-cut)[start+m.peak.to_numpy()]
                    d['alarm'] = d.margin>=0
                    if mode=='original':
                        if ds=='W':
                            old = w[(w.run==RUN[name])&(w.fold==k)].set_index('key')
                            np.testing.assert_array_equal(d.alarm,old.loc[d.index,'anywhere'])
                        else:
                            old = f[(f.run==name)&(f.fold==k)].set_index('key')
                            np.testing.assert_allclose(d.margin,old.loc[d.index,'margin'],atol=1e-12)
                            np.testing.assert_array_equal(d.alarm,old.loc[d.index,'alarm'])
                        require(len(old)==len(d),'coverage')
                    frames.append(d.reset_index())
    result = pd.concat(frames,ignore_index=True)
    result.to_csv(DEST/'replay.csv',index=False)
    bridge = []
    for name,run in RUN.items():
        for folds in [[0,1,2,3,4],[1,4]]:
            r = w[(w.run==run)&w.fold.isin(folds)]
            for criterion in ['alarm','anywhere']:
                for k,g in list(r.groupby('fold'))+[('pooled',r)]:
                    bridge.append(dict(model=name,scope=len(folds),fold=k,criterion=criterion,
                        falls=g.fall.sum(),normal=(~g.fall).sum(),sensitivity=g[g.fall][criterion].mean(),
                        fpr=g[~g.fall][criterion].mean()))
    pd.DataFrame(bridge).to_csv(DEST/'bridge.csv',index=False)
    return result


def metrics(d,col,weights):
    y = d.fall.to_numpy()
    s = d[col].to_numpy()
    w = np.asarray(weights,dtype=float)
    eq = w/np.where(y,w[y].sum(),w[~y].sum())
    f,t,_ = roc_curve(y,s,sample_weight=w,drop_intermediate=False)
    pred = s>=0
    return dict(n=len(y),sensitivity=np.average(pred[y],weights=w[y]),
        specificity=np.average(~pred[~y],weights=w[~y]),
        auc=roc_auc_score(y,s,sample_weight=w),ap=average_precision_score(y,s,sample_weight=w),
        ap50=average_precision_score(y,s,sample_weight=eq),
        tpr_at_5=t[f<=.05].max(),fpr_at_90=f[t>=.90].min())


def summarize(df):
    res,changes,curves,cats,quant = [],[],[],[],[]
    for (ds,k,name),u in df.groupby(['dataset','fold','model']):
        meta = dict(dataset=ds,fold=k,model=name)
        d = u[u['mode']=='original'].set_index('key')
        sub = d[d.shared!='']
        require(set(sub.shared)==set(MAP),'missing shared category')
        for scope,g,col,w in [('full',d,'margin',np.ones(len(d))),
                              ('one_peak',d,'peak_margin',np.ones(len(d))),
                              ('component',d,'margin',1/d.groupby('component').fall.transform('size')),
                              ('common',sub,'margin',1/sub.groupby('shared').fall.transform('size'))]:
            res.append(dict(**meta,scope=scope,**metrics(g,col,w)))
        for code,g in sub.groupby('shared'):
            cats.append(dict(**meta,code=code,fall=g.fall.iloc[0],n=len(g),
                             rate=g.alarm.mean(),median=g.score.median()))
        for fall,g in d.groupby('fall'):
            for measure in ['score','margin','count']:
                quant.append(dict(**meta,fall=fall,measure=measure,**{
                    'p'+str(p):g[measure].quantile(p/100) for p in [5,25,50,75,95]}))
        f,t,_ = roc_curve(d.fall,d.margin)
        pr,rec,_ = precision_recall_curve(d.fall,d.margin)
        for curve,x,y in [('ROC',f,t),('PR',rec,pr)]:
            curves.append(pd.DataFrame(dict(**meta,curve=curve,x=x,y=y)))
        for mode,g in u.groupby('mode'):
            if mode=='original':
                continue
            v = g.set_index('key').loc[d.index]
            for fall,a in d.groupby('fall'):
                b = v.loc[a.index]
                diff = b.score-a.score
                changes.append(dict(**meta,mode=mode,fall=fall,n=len(a),original=a.alarm.mean(),
                    changed=b.alarm.mean(),up=(b.alarm&~a.alarm).sum(),down=(~b.alarm&a.alarm).sum(),
                    delta=diff.mean(),mae=diff.abs().mean(),p95_abs=diff.abs().quantile(.95)))
    pd.concat(curves).to_csv(DEST/'curves.csv',index=False)
    for file,rows in [('performance',res),('categories',cats),('sampling',changes),('scores',quant)]:
        pd.DataFrame(rows).to_csv(DEST/(file+'.csv'),index=False)

