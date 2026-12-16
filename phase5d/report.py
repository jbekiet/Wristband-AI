"""Paired analysis. Group assignment and annotation joins are retrospective only."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,roc_curve
from threadpoolctl import threadpool_limits
from phase5b.metrics import samples,metrics,NAMES
from phase2.signal import ROOT
from external4.frozen import require
from .features import OUT,OLD
from .train import activity


def frames():
    d = pd.read_csv(OUT/'predictions.csv')
    c = pd.read_csv(OLD/'predictions.csv')
    s = pd.read_csv(OUT/'strata.csv')
    parts = [d,d[d.selected].assign(cell='selected'),c[c.selected].assign(cell='5C')]
    for k in ['wide50-single','wide50-confirm']:
        parts.append(c[c.cell==k].assign(cell='5C-'+k))
    z = pd.concat(parts,ignore_index=True)
    z = z.merge(s,on=['id','key','fold','ds','user','fall'],validate='many_to_one')
    require(len(z)==2884*36,'paired trial coverage')
    z['category'] = z.key.map(activity)
    return z


def interval(rows):
    return np.nanquantile(rows,[.025,.975],axis=0)


def comparisons(store,meta,arr,names):
    lo,hi = interval(arr[1:])
    for j,name in enumerate(names):
        store.append(dict(**meta,metric=name,estimate=arr[0,j],lo=lo[j],hi=hi[j]))


def group_rates(g,users,draws):
    # Recompute the overall empirical FPR-limited point in each resample, ties intact.
    scores = g.margin.to_numpy()
    y = g.fall.to_numpy()
    u = users.get_indexer(g.user)
    order,idx = np.unique(-scores,return_inverse=True)
    end = np.zeros((len(users),len(order)))
    np.add.at(end,(u[~y],idx[~y]),1)
    neg = (draws@end).cumsum(1)
    limit = (neg<=.05*neg[:,[-1]]+1e-10).sum(1)
    for field in ('impact','motion'):
        for value in sorted(set(g[field])-{'normal'}):
            take = (g[field]==value).to_numpy()
            fall,adl = take&y,take&~y
            n = draws[:,u[fall]].sum(1)
            tp = draws[:,u[fall & (scores>=0)]].sum(1)
            fp = draws[:,u[adl & (scores>=0)]].sum(1)
            denom = draws[:,u[adl]].sum(1)
            matched = ((idx[fall][None,:]<limit[:,None])*draws[:,u[fall]]).sum(1)
            with np.errstate(invalid='ignore'):
                stats = np.column_stack([tp/n,matched/n,fp/denom])
            yield field,value,stats,dict(falls=int(n[0]),normal=int(denom[0]),
                     people=g.user[take].nunique(),contributors=g.user[fall].nunique(),
                     tp=int(tp[0]),fp=int(fp[0]),matched_tp=int(matched[0]))


def annotations(d):
    ann = pd.read_csv(ROOT/'fall_timestamps.csv').set_index('filename')
    rows = []
    for root in [OLD,OUT]:
        v = pd.read_csv(root/'predictions.csv').query("selected and ds=='W' and fall")
        hits = pd.read_csv(root/'positive_hops.csv').merge(v[['id','cell','rule','key']],
            on=['id','cell','rule'],validate='many_to_one').join(ann,on='key')
        hits = hits[hits.seconds.between(hits.start_time,hits.end_time)]
        for rule,h in hits.groupby('rule'):
            rows.append(dict(phase=root.name,rule=rule,hits=h.key.nunique(),edge=h[h.edge].key.nunique()))
    pd.DataFrame(rows).to_csv(OUT/'interval_hits.csv',index=False)


def main():
    d = frames()
    stats,ci,paired,curves,subgroups,sgdiff = [],[],[],[],[],[]
    annotations(d)
    for source in ['both','F','W']:
        t = d if source=='both' else d[d.ds==source]
        users,weights = samples(t.drop_duplicates('id'))
        draws = np.vstack([np.ones(len(users)),weights])
        vals,groups = {},{}
        for (cell,rule),g in t.groupby(['cell','rule']):
            require(g.id.is_unique and len(g)==t.id.nunique(),'record count')
            info = dict(source=source,cell=cell,rule=rule)
            arr = metrics(g,users,draws)
            vals[cell,rule] = arr
            np.testing.assert_allclose(arr[0,10],roc_auc_score(g.fall,g.margin))
            comparisons(ci,info,arr,NAMES)
            for unit,row in [('record',arr[0]),('component',metrics(g,users,draws[:1],True)[0])]:
                stats.append(dict(**info,unit=unit,**dict(zip(NAMES,row)),
                    false_edges=int(g[~g.fall].episodes.sum()) if unit=='record' else np.nan))
            x,y,_ = roc_curve(g.fall,g.margin)
            curves.append(pd.DataFrame(dict(**info,fpr=x,tpr=y)))
            if source=='both' or cell in ('selected','5C'):
                for field,v,r,n in group_rates(g,users,draws):
                    groups[cell,rule,field,v] = r
                    for j,name in enumerate(['sens','tpr05','fpr']):
                        if np.isfinite(r[0,j]):
                            lo,hi = interval(r[1:,j])
                            subgroups.append(dict(**info,field=field,group=v,**n,metric=name,
                                estimate=r[0,j],lo=lo,hi=hi,valid=np.isfinite(r[1:,j]).sum()))
        for (cell,rule),a in vals.items():
            refs = [('5C',rule)] if cell!='5C' else []
            if rule=='P':
                refs.append((cell,'G'))
            for ref,policy in refs:
                info = dict(source=source,cell=cell,rule=rule,reference=ref,policy=policy)
                comparisons(paired,info,a-vals[ref,policy],NAMES)
                for (c,p,field,v),value in groups.items():
                    if c==cell and p==rule:
                        diff = value-groups[ref,policy,field,v]
                        for j,metric in enumerate(['sens','tpr05','fpr']):
                            if np.isfinite(diff[0,j]):
                                lo,hi = interval(diff[1:,j])
                                sgdiff.append(dict(**info,field=field,group=v,metric=metric,
                                    estimate=diff[0,j],lo=lo,hi=hi))
        for cell in ['selected','5C']:
            if all((cell,'P','motion',v) in groups for v in ['lower','higher']):
                a,b = [groups[cell,'P','motion',v]-groups[cell,'G','motion',v] for v in ['lower','higher']]
                for j,name in enumerate(['sens','tpr05','fpr']):
                    diff = (a-b)[:,j]
                    if np.isfinite(diff[0]):
                        lo,hi = interval(diff[1:])
                        sgdiff.append(dict(source=source,cell=cell,rule='P-G',reference=cell,
                            policy='P-G',field='interaction',group='lower-higher',metric=name,
                            estimate=diff[0],lo=lo,hi=hi))
        print(source,flush=True)
    for name,rows in [('metrics',stats),('intervals',ci),('paired',paired),
                      ('subgroups',subgroups),('subgroup_differences',sgdiff)]:
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
    pd.concat(curves).to_csv(OUT/'roc.csv',index=False)
    neg = d[(~d.fall)&(d.category!='')]
    neg.groupby(['cell','rule','category']).alarm.agg(['sum','size','mean']).to_csv(OUT/'hard_adls.csv')
    t = d[d.cell.isin(['selected','5C'])]
    t.pivot(index=['id','key','user','fold','ds','fall','impact','motion','rule'],
            columns='cell',values='alarm').to_csv(OUT/'transitions.csv')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()

