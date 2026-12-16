"""Unified recording-level inference statistics, including paired participant intervals."""
from .search import *
from phase5b.metrics import NAMES,metrics,samples
from phase5d.report import group_rates
from sklearn.metrics import precision_recall_curve,auc,roc_curve
from phase5d.train import activity
from phase5d.features import OLD
from phase5c.prepare import PRIOR


def populations():
    for root,label in [(OLD,'5C'),(D,'5D')]:
        q = pd.read_csv(root/'predictions.csv').query('selected')
        yield q.assign(name=label+'-'+q.rule,crossing=q.passed)
    t = pd.read_csv(E/'predictions.csv')
    yield t.assign(name='5E-'+t.cell)
    q = pd.read_csv(S/'pred.csv')
    q = q[q.tag.str.startswith('pool')]
    yield q.assign(name='6-'+q.cell+'-'+q.policy)
    z = pd.read_csv(PRIOR/'predictions.csv').query("scenario=='pool' and cell in ['low25-peak-relative-G','low25-peak-physical-G','low25-peak-relative-P','low25-peak-physical-P']")
    yield z.assign(name='5B-'+z.cell,alarm=z.margin>=0,episodes=np.nan,crossing=np.nan)


def table(g,info):
    y = g.fall.to_numpy()
    p = g.margin.to_numpy()
    tp = (y&(p>=0)).sum()
    fp = (~y&(p>=0)).sum()
    tn,fn = (~y).sum()-fp,y.sum()-tp
    res = dict(**info,tn=tn,fp=fp,fn=fn,tp=tp,recordings=len(g))
    for key,a,b in [('sens',tp,tp+fn),('spec',tn,tn+fp),('fpr',fp,tn+fp),('precision',tp,tp+fp),
                    ('f1',2*tp,2*tp+fp+fn),('f2',5*tp,5*tp+fp+4*fn)]:
        res[key] = a/b if b else np.nan
    if y.any() and not y.all():
        x,t,_ = roc_curve(y,p,drop_intermediate=False)
        prec,rec,_ = precision_recall_curve(y,p)
        res.update(auc=auc(x,t),pr_auc=auc(rec,prec),ap=-np.dot(np.diff(rec),prec[:-1]))
        for ceiling,key in zip([.01,.025,.05,.075,.10],['01','025','05','075','10']):
            res['tpr'+key] = t[x<=ceiling].max()
        for floor in [80,85,90,95]:
            res['spec'+str(floor)] = 1-x[t>=floor/100].min()
    for k in ['low','medium','high']:
        if 'impact' in g:
            res[k] = g.alarm[g.impact==k].mean()
    if 'episodes' in g:
        res['episodes'] = g.episodes[~g.fall].sum(min_count=1)
    if 'crossing' in g and g.crossing.notna().all():
        a = g.crossing.astype(bool)
        res.update(crossed=(a&g.fall).sum(),rejected=(a&g.fall&~g.alarm).sum(),
                   evidence_only=(~a&g.fall&g.alarm).sum())
    return res


def stats(root,df,scenario):
    record,persons,comp,activities,curves = [],[],[],[],[]
    for name,g in df.groupby('name'):
        require(g.key.is_unique and len(g)==df.key.nunique(),'paired coverage')
        require((g.alarm==(g.margin>=0)).all(),'cutoff')
        meta = dict(scenario=scenario,name=name)
        record.append(table(g,dict(**meta,source='both' if scenario=='pooled' else g.ds.iloc[0])))
        if scenario=='pooled':
            for tag,h in g.groupby('ds'):
                record.append(table(h,dict(**meta,source=tag)))
        for u,h in g.groupby('user'):
            persons.append(table(h,dict(**meta,user=u,source=h.ds.iloc[0])))
        for act,h in g.groupby('activity'):
            activities.append(dict(**meta,activity=act,n=len(h),fall=h.fall.iloc[0],
                                   errors=(h.alarm!=h.fall).sum(),alarm_rate=h.alarm.mean()))
        a,b,_ = roc_curve(g.fall,g.margin)
        p,r,_ = precision_recall_curve(g.fall,g.margin)
        for curve,x,y in [('ROC',a,b),('PR',r,p)]:
            curves.append(pd.DataFrame(dict(**meta,curve=curve,x=x,y=y)))
        users = pd.Index(g.user.unique())
        values = metrics(g,users,np.ones((1,len(users))),True)[0]
        comp.append(dict(**meta,**dict(zip(NAMES,values))))
    for name,rows in [('metrics',record),('participants',persons),('activity',activities),('components',comp)]:
        store(root/(name+'.csv'),pd.DataFrame(rows))
    store(root/'curves.csv',pd.concat(curves))
    people = pd.DataFrame(persons)
    store(root/'macro.csv',people.groupby('name')[['sens','spec','fpr','precision','f1','f2','auc','pr_auc']].mean().reset_index())


def intervals(root,df,scenario):
    ci,paired,groups,sgdiff = [],[],[],[]
    base = df.drop_duplicates('key')
    users,w = samples(base)
    rng = np.random.default_rng(506)
    flags = base.groupby('user').fall.any()
    extra = np.ones((3000,len(users)))
    for ds in ['W','S']:
        for flag in [True,False]:
            use = users.str.startswith(ds)&(flags.to_numpy()==flag)
            if use.any():
                extra[:,use] = rng.multinomial(use.sum(),np.full(use.sum(),1/use.sum()),size=3000)
    draws = np.vstack([np.ones(len(users)),w,extra])
    est,sub = {},{}
    focus = ['5C-G','5C-P','5D-G','5D-P','5E-selected','6-primary-G','6-primary-R','6-primary-P','6-RF-G']
    for name,g in df.groupby('name'):
        if name.startswith('5B') or (name.startswith('5E') and name not in focus and not name.startswith('5E-step')):
            continue
        z = draws if name in focus else draws[:2001]
        arr = metrics(g,users,z)
        est[name] = arr
        for j,k in enumerate(NAMES[4:],4):
            lo,hi = np.quantile(arr[1:,j],[.025,.975])
            ci.append(dict(name=name,metric=k,estimate=arr[0,j],lo=lo,hi=hi,reps=len(z)-1))
        if scenario=='pooled' and name in focus:
            for field,v,values,n in group_rates(g,users,z):
                sub[name,field,v] = values
                for i,k in enumerate(['sens','matched05','fpr']):
                    if np.isfinite(values[0,i]):
                        lo,hi = np.nanquantile(values[1:,i],[.025,.975])
                        groups.append(dict(name=name,field=field,group=v,metric=k,estimate=values[0,i],
                                           lo=lo,hi=hi,**n))
    for name,a in est.items():
        for ref in ['5C-G','5C-P','5D-G','5E-selected','6-RF-G','6-primary-G']:
            if ref not in est or name==ref:
                continue
            n = min(len(a),len(est[ref]))
            diff = a[:n]-est[ref][:n]
            for j,k in enumerate(NAMES[4:],4):
                lo,hi = np.quantile(diff[1:,j],[.025,.975])
                paired.append(dict(name=name,reference=ref,metric=k,change=diff[0,j],lo=lo,hi=hi,reps=n-1))
            changes = {}
            for (model,field,v),values in sub.items():
                if model==name and (ref,field,v) in sub:
                    changes[field,v] = values-sub[ref,field,v]
            if ('motion','lower') in changes and ('motion','higher') in changes:
                changes['interaction','lower-higher'] = changes['motion','lower']-changes['motion','higher']
            for (field,v),dd in changes.items():
                for j,k in enumerate(['sens','matched05','fpr']):
                    if np.isfinite(dd[0,j]):
                        lo,hi = np.nanquantile(dd[1:,j],[.025,.975])
                        sgdiff.append(dict(name=name,reference=ref,field=field,group=v,
                            metric=k,change=dd[0,j],lo=lo,hi=hi))
    for name,data in [('intervals',ci),('paired',paired),('groups',groups),('group_changes',sgdiff)]:
        if data:
            store(root/(name+'.csv'),pd.DataFrame(data))


def main():
    with threadpool_limits(limits=1):
        cols = ['name','key','ds','user','component','fall','margin','alarm','episodes','crossing']
        allp = pd.read_csv(S/'pred.csv')
        for scenario in ['pooled','Fout','Wout']:
            if done(S,'stats_'+scenario):
                continue
            if scenario=='pooled':
                df = pd.concat([g[cols] for g in populations()],ignore_index=True)
                df = df.merge(pd.read_csv(D/'strata.csv')[['key','impact','motion']],on='key',validate='many_to_one')
            else:
                df = allp[allp.tag==scenario].copy()
                df['name'] = '6-'+df.cell+'-'+df.policy
                r = dataset()
                dev,_,cf = cases(r.d)[scenario]
                low,hi = r.bounds(dev&(r.d.fold!=cf))
                df['impact'] = np.where(df.fall,np.array(['low','medium','high'])[np.searchsorted([low,hi],r.intensity[df.id])],'normal')
            df['activity'] = df.key.map(lambda k:k.split('_')[2] if k.startswith('S') else k[:3])
            root = S/scenario
            stats(root,df,scenario)
            intervals(root,df,scenario)
            if scenario=='pooled':
                for name in ['metrics','participants','macro','activity','components','intervals','paired']:
                    t = pd.read_csv(root/(name+'.csv'))
                    store(E/(name+'.csv'),t[t.name.str.startswith('5E')])
            mark(S,'stats_'+scenario)


if __name__=='__main__':
    main()


