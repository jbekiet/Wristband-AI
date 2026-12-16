from .freeze import verify
from .live import *
from phase6.analysis import populations,stats
from phase5b.metrics import metrics,NAMES
from phase5c.stream import gates
from sklearn.linear_model import LogisticRegression

REF=['5C-P','6-RF-G','6-primary-G','6-MLP-G']
NEW='7-selected'
def meta(d,ids):
    g=d.m.iloc[ids][['key','user','ds','component','fall','fold']].copy()
    g['id']=ids
    return g
def impact(r,ids,fit):
    return np.where(r.d.y[ids],np.array(['low','medium','high'])[np.searchsorted(r.bounds(fit),r.intensity[ids])],'normal')

def series(r,b,ids,gate='single'):
    j,n=r.segment(b['rep'],ids)
    s=predict(b,r.x[b['rep']][j])
    mask=gates(r.single[j],gate)
    v=next(temporal(np.where(mask,s,0.),n,[b['rule']]))[1]
    return s,n,v,np.maximum.reduceat(v,starts(n)).astype(float),mask.mean()

def validation():
    verify()
    r=dataset()
    d=r.d
    rows=[]; curves=[]; detail=[]; num=[]; comparisons=[]; transfer=[]
    for tag,(dev,test,cf) in cases(d).items():
        ids=d.ids(test)
        fit=dev&(d.fold!=cf)
        cal=d.ids(dev&~fit)
        d.check(fit,dev&~fit,test)
        labels=impact(r,ids,fit)
        b=joblib.load(M/(tag+'.joblib'))
        s,n,v,p,_=series(r,b,ids)
        out=outcome(s,v,n,np.full(len(ids),b['cut']),b['rule'])
        g=meta(d,ids).assign(**out,name=NEW,impact=labels,cut=b['cut'],tag=tag)
        if tag.endswith('out'):
            transfer.append(table(g,dict(tag=tag,model=b['model_id'],rule=b['rule'])))
            store(R/tag/'pred.csv',g)
            continue
        rows.append(g)
        store(R/tag/'trajectory.bin',(ids,n,s,v))
        cp=series(r,b,cal)[3]
        y=d.y[cal]
        w=balanced(d.m.iloc[cal[~y]],False)
        for level in LEVELS:
            for method,weight in [('balanced',w),('recording',np.ones_like(w))]:
                t=threshold(cp[~y],weight,level)
                if method=='balanced' and level==.05: require(abs(t-b['cut'])<1e-6,'calibration')
                curves.append(g.assign(method=method,target=level,margin=p-t,alarm=p>=t,cut=t))
        lr=LogisticRegression(alpha=1).fit(cp[:,None],y)
        prob=lr.predict_proba(p[:,None])[:,1]
        comparisons.append(dict(tag=tag,variant='platt',brier=np.mean((prob-d.y[ids])**2),
            raw_brier=np.mean((p-d.y[ids])**2),slope=lr.coef_[0,0],cut=b['cut']))
        for gate in ['impact','motion']:
            t=threshold(series(r,b,cal,gate)[3][~y],w)
            _,_,_,gp,fraction=series(r,b,ids,gate)
            comparisons.append(dict(tag=tag,variant=gate,cut=t,fraction=fraction,
                low_pass=(gp[labels=='low']>0).mean(),**table(g.assign(margin=gp-t,alarm=gp>=t),{})))
        base=joblib.load(pd.read_csv(S/'finalists.csv').query("tag==@tag and cell=='MLP'").file.iloc[0])
        for name,obj in [(NEW,b),('6-MLP-G',base)]:
            a,k,e,h,_=series(r,obj,ids)
            ix,_=r.segment(obj['rep'],ids)
            f=starts(k)
            for i,id in enumerate(ids):
                idx=slice(f[i],f[i]+k[i])
                j=ix[f[i]+a[idx].argmax()]
                detail.append(dict(name=name,id=id,impact=labels[i],key=d.m.key[id],cut=obj['cut'],peak=h[i],
                    raw=a[idx].max(),over=(a[idx].astype(float)>=obj['cut']).sum(),
                    result='alarm' if h[i]>=obj['cut'] else ('temporal' if float(a[idx].max())>=obj['cut'] else 'score'),
                    **dict(zip(names('sequence'),r.x['sequence'][j]))))
            if name==NEW:
                x=r.x[obj['rep']][ix]
                a64,a32=[forward(obj,x,t) for t in ['f8','f4']]
                u,l=[next(temporal(q,k,[obj['rule']]))[1] for q in (a64,a32)]
                h64,h32=[np.maximum.reduceat(q,f) for q in (u,l)]
                num.append(dict(tag=tag,windows=len(x),max_error=abs(a64-a32).max(),
                    decisions=((u>=obj['cut'])!=(l>=np.float32(obj['cut']))).sum(),
                    recordings=((h64>=obj['cut'])!=(h32>=np.float32(obj['cut']))).sum(),
                    warning=str(obj['log']['warning']),epochs=obj['log']['epochs'],**costs(obj['config'])))
    for k,a in [('numerical',num),('transfer',transfer),('diagnostics',comparisons),('events',detail)]:
        store(R/(k+'.csv'),pd.DataFrame(a))
    p=pd.concat(rows,ignore_index=True)
    store(R/'pred.csv',p)
    q=pd.concat(curves)
    store(R/'calibrated.csv',pd.DataFrame([table(g,dict(method=m,target=k)) for (m,k),g in q.groupby(['method','target'])]))
    store(R/'cuts.csv',q[['method','target','tag','cut']].drop_duplicates())
    cols='key ds user component fall margin alarm episodes crossing name'.split()
    ref=pd.concat([v.loc[v.name.isin(REF),cols] for v in populations() if v.name.isin(REF).any()])
    ref=ref.merge(pd.read_csv(D/'strata.csv')[['key','impact']],validate='many_to_one')
    paired=pd.concat([ref,p[cols+['impact']]],ignore_index=True)
    paired['activity']=paired.key.map(lambda k:k.split('_')[2] if k.startswith('S') else k[:3])
    stats(R,paired,'pooled')
    m=pd.read_csv(R/'metrics.csv')
    store(R/'metrics.csv',m.assign(fnr=1-m.sens))
    match=[]
    for name,g in paired.groupby('name'):
        neg=np.sort(g.margin[~g.fall])[::-1]
        for k in LEVELS:
            t=np.nextafter(neg[int(k*len(neg))],np.inf)
            match.append(table(g.assign(alarm=g.margin>=t,margin=g.margin-t),dict(name=name,target=k,delta=t)))
    store(R/'matched.csv',pd.DataFrame(match))
    bootstrap(paired)

def bootstrap(paired):
    rng=np.random.default_rng(707)
    users=pd.Index(sorted(paired.user.unique()))
    w=np.zeros((5000,len(users)))
    for src in ['W','S']:
        mask=users.str.startswith(src)
        k=mask.sum()
        w[:,mask]=rng.multinomial(k,np.full(k,1/k),size=len(w))
    a={}; ci=[]
    for name,g in paired.groupby('name'):
        v=metrics(g,users,w)
        lo=g[g.impact=='low'].groupby('user').alarm.agg(['sum','size']).reindex(users,fill_value=0)
        a[name]=np.column_stack((v,(w@lo['sum'].values)/(w@lo['size'].values)))
    for name in REF: a['delta_'+name]=a[NEW]-a[name]
    for name,v in a.items():
        for metric,z in zip([*NAMES,'low'],v.T):
            l,h,u,b=np.quantile(z,[.025,.975,.00625,.99375])
            ci.append(dict(name=name,metric=metric,lower=l,upper=h,adjusted_lower=u,adjusted_upper=b))
    store(R/'intervals.csv',pd.DataFrame(ci))

if __name__=='__main__':
    with threadpool_limits(1): validation()

