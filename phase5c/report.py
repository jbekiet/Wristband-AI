"""Outcome joins after frozen inference. All intervals condition on existing forests."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,roc_curve
from threadpoolctl import threadpool_limits
from phase5b.metrics import samples,metrics,NAMES
from phase2.signal import ROOT,NAMES as FEATURES
from .prepare import OUT
from .stream import RATES


def annotation_hits(d):
    ann = pd.read_csv(ROOT/'fall_timestamps.csv').set_index('filename')
    assert len(ann)==350 and ann.index.is_unique
    times = pd.read_csv(OUT/'positive_hops.csv')
    meta = d[d.fall & (d.ds=='W')][['id','key','rule','cell']]
    z = times.merge(meta,on=['id','cell','rule'],validate='many_to_one').join(ann,on='key')
    hits = z[z.seconds.between(z.start_time,z.end_time)]
    key = ['id','cell','rule']
    for col,x in [('in_interval',hits),('on_edge',hits[hits.edge])]:
        d[col] = pd.MultiIndex.from_frame(d[key]).isin(pd.MultiIndex.from_frame(x[key]))
    return d


def stages(g):
    f = g[g.fall]
    a = g[~g.fall]
    w = f[f.ds=='W']
    return dict(falls=len(f),triggers=f.triggered.sum(),trigger_recall=f.triggered.mean(),
        classifier_given_trigger=f.passed.sum()/f.triggered.sum(),shadow_recall=f.shadow.mean(),
        no_trigger=(~f.triggered).sum(),no_pass=(f.triggered&~f.passed).sum(),
        gated_out=(f.shadow&~f.passed).sum(),unconfirmed=(f.passed&~f.alarm).sum(),
        detected=f.alarm.sum(),eligible_pair=f.eligible.sum(),
        active_ratio=g.active.sum()/g.ticks.sum(),normal=len(a),false_edges=a.episodes.sum(),
        false_trials=a.alarm.sum(),weda_interval=w.in_interval.sum(),weda_edge=w.on_edge.sum())


def diagnostics(d):
    rows = []
    for mode in RATES:
        with np.load(OUT/(mode+'.npz')) as z:
            x,n = z['x'],z['n']
        for i,(a,b) in enumerate(zip(n.cumsum()-n,n.cumsum())):
            f = x[a:b]
            v = f[f[:,1].argmax()]
            rows.append(dict(id=i,rate=mode,**dict(zip(FEATURES,v))))
    g = d[d.selected].copy()
    g['rate'] = g.cell.str.split('-').str[0]
    h = g.merge(pd.DataFrame(rows),on=['id','rate'],validate='many_to_one')
    h['turn_deg'] = np.degrees(np.arccos((1-h.gravity_turn).clip(-1,1)))
    h.groupby(['ds','rule','fall','alarm'])[FEATURES+['turn_deg']].median().to_csv(OUT/'movement.csv')
    h.to_csv(OUT/'selected.csv',index=False)


def main():
    d = annotation_hits(pd.read_csv(OUT/'predictions.csv'))
    diagnostics(d)
    results,ci,delta,loss,curves = [],[],[],[],[]
    for ds in ['both','W','F']:
        sub = d if ds=='both' else d[d.ds==ds]
        users,w = samples(sub.drop_duplicates('key'))
        draws = np.vstack([np.ones(len(users)),w])
        for cell,t in list(sub.groupby('cell'))+[('selected',sub[sub.selected])]:
            z = {}
            for rule,g in t.groupby('rule'):
                assert g.key.is_unique and len(g)==sub.key.nunique()
                info = dict(source=ds,cell=cell,rule=rule)
                loss.append(dict(**info,**stages(g)))
                vals = metrics(g,users,draws)
                np.testing.assert_allclose(vals[0,10],roc_auc_score(g.fall,g.margin))
                z[rule] = vals
                for unit,row in [('record',vals[0]),('component',metrics(g,users,draws[:1],True)[0])]:
                    results.append(dict(**info,unit=unit,**dict(zip(NAMES,row))))
                for j,name in enumerate(NAMES[4:],4):
                    lo,hi = np.quantile(vals[1:,j],[.025,.975])
                    ci.append(dict(**info,metric=name,estimate=vals[0,j],lo=lo,hi=hi))
                fp,tp,_ = roc_curve(g.fall,g.margin)
                curves.append(pd.DataFrame(dict(**info,fpr=fp,sensitivity=tp)))
            for j,name in enumerate(NAMES[4:],4):
                diff = z['P'][:,j]-z['G'][:,j]
                lo,hi = np.quantile(diff[1:],[.025,.975])
                delta.append(dict(source=ds,cell=cell,metric=name,estimate=diff[0],lo=lo,hi=hi))
    for file,rows in [('metrics',results),('intervals',ci),('paired',delta),('stages',loss)]:
        pd.DataFrame(rows).to_csv(OUT/(file+'.csv'),index=False)
    pd.concat(curves).to_csv(OUT/'roc.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()

