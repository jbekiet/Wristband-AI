from .select import *
from phase7.evaluate import meta,impact,bootstrap
from phase5b.metrics import metrics,NAMES
from phase7.live import forward
from phase6.analysis import table

def read(folder,k): return json.loads((folder/(k+'.json')).read_text())

def frame(r,ids,seq,rule,cut,fit):
    idx,n,s=seq
    p=peaks(seq,rule)[ids]
    raw=np.full(len(r.n),-1.,dtype='f4')
    np.maximum.at(raw,idx,np.maximum.reduceat(s,starts(n)))
    return meta(r.d,ids).assign(impact=impact(r,ids,fit),alarm=p>=F(cut),crossing=raw[ids]>=F(cut),
        invalid=p<0,margin=p.astype(float)-cut,cut=cut,rule=rule)

def summary(g,**attrs):
    res=table(g,attrs)
    y=g.fall
    low=g.impact=='low'
    neg=g.margin[~y].sort_values(ascending=False).to_numpy()
    hit=g.margin>neg[int(.05*len(neg))]
    return dict(**res,low_rejected=int((low&g.crossing&~g.alarm).sum()),matched_low=hit[low].mean(),
        matched_spec=1-hit[~y].mean(),unscorable=g.invalid.sum(),users=g.user.nunique())

def analyze(tag,parent):
    r=dataset()
    d=r.d
    folder=OUT/(tag+'_'+parent)
    choice=read(folder,'decision')
    if not choice['valid']: raise ValueError(choice)
    b,_=base(tag,parent)
    dev,test,cf=partitions(d)[tag]
    fit=dev&(d.fold!=cf)
    ids=d.ids(test if tag!='final' else (d.fold==0))
    seq=sequence(b,ids)
    q=frame(r,ids,seq,choice['rule'],choice['cut'],fit)
    z=[q.assign(mode='clean',condition='clean')]
    if tag!='Wout':
        for condition in CONDITIONS[1:]:
            for hold in ([False] if condition=='jitter' else [False,True]):
                s=sequence(b,ids,condition,hold)
                g=frame(r,ids,s,choice['rule'],choice['cut'],fit)
                z.append(g.assign(mode=('hold' if hold else 'reset'),condition=condition))
    store(folder/'stress.bin',pd.concat(z).assign(parent=parent,tag=tag))
    if tag.startswith('pool'):
        policies=[]
        for rule,guarded in read(folder,'calibration').items():
            if guarded['valid']:
                policies.append(frame(r,ids,seq,rule,guarded['cut'],fit))
        store(folder/'policies.bin',pd.concat(policies).assign(parent=parent,tag=tag))
        if parent=='p6':
            row=pd.read_csv(S/'finalists.csv').query("tag==@tag and cell=='MLP'").iloc[0]
            f=S/tag/'scores'/(row.choice+'.bin')
        else: f=R/tag/'trajectory.bin'
        i,n,old,v=joblib.load(f)
        np.testing.assert_array_equal(i,ids)
        np.testing.assert_array_equal(n,seq[1])
        new=evidence(seq[2],n,b['rule'])
        aa=v.astype(float)>=b['cut']
        bb=new.astype(float)>=b['cut']
        store(folder/'precision.json',dict(tag=tag,parent=parent,windows=len(v),max_score=np.max(abs(seq[2]-old)),
            max_evidence=np.max(abs(new-v)),window_flips=(aa!=bb).sum(),record_flips=(np.maximum.reduceat(aa,starts(n))!=np.maximum.reduceat(bb,starts(n))).sum(),
            repeat=np.array_equal(seq[2],sequence(b,ids)[2])))

def worker(item):
    tag,parent=item
    folder=OUT/(tag+'_'+parent)
    if not (folder/('precision.json' if tag.startswith('pool') else 'stress.bin')).exists(): analyze(tag,parent)

def intervals(g):
    users=pd.Index(sorted(g.user.unique()))
    rng=np.random.default_rng(710)
    w=np.zeros((5000,len(users)))
    for source in 'WS':
        mask=users.str.startswith(source)
        n=mask.sum()
        w[:,mask]=rng.multinomial(n,np.full(n,1/n),size=len(w))
    values={}; rows=[]
    for name,h in g.groupby('name'):
        u=h[h.impact=='low'].groupby('user').alarm.agg(['sum','size']).reindex(users,fill_value=0)
        values[name]=np.column_stack((metrics(h,users,w),(w@u['sum'].values)/(w@u['size'].values)))
    for p in ['p6','p7']:
        values['delta_'+p]=values['corrected_'+p]-values[p]
    for name,v in values.items():
        for metric,x in zip([*NAMES,'low'],v.T):
            l,h,a,b=np.quantile(x,[.025,.975,.05/12,1-.05/12])
            rows.append(dict(name=name,metric=metric,lower=l,upper=h,adjusted_low=a,adjusted_high=b))
    store(OUT/'intervals.csv',pd.DataFrame(rows))

def combine():
    folders=sorted(OUT.glob('pool*_*'))
    old=pd.read_csv(S/'pred.csv')
    old=old[old.tag.str.startswith('pool')&(old.cell=='MLP')&(old.policy=='G')]
    old=old.merge(pd.read_csv(D/'strata.csv')[['key','impact']],validate='one_to_one')
    refs=[old.assign(name='p6',invalid=False),pd.read_csv(R/'pred.csv').assign(name='p7',invalid=False)]
    pol=pd.concat([joblib.load(f/'policies.bin') for f in folders],ignore_index=True)
    store(OUT/'policies.csv',pd.DataFrame([summary(g,parent=p,policy=k,ops=OPS[k]) for (p,k),g in pol.groupby(['parent','rule'])]))
    stress=[]; paired=[]
    for kind,dirs in [('nested',folders),('calibration_replay',sorted(OUT.glob('final_*')))]:
        z=pd.concat([joblib.load(f/'stress.bin') for f in dirs],ignore_index=True)
        for (p,c,m),g in z.groupby(['parent','condition','mode']):
            a=summary(g,stage=kind,parent=p,condition=c,mode=m)
            stress.append(a)
            if kind=='nested' and c=='clean':
                refs.append(g.assign(name='corrected_'+p))
        for (p,c),g in z[z.condition.isin(['drop001','drop01','burst','long'])].groupby(['parent','condition']):
            left=g[g['mode']=='reset'].set_index('id')
            right=g[g['mode']=='hold'].set_index('id').loc[left.index]
            for label,h in [('falls',left.fall),('normal',~left.fall)]:
                paired.append(dict(stage=kind,parent=p,condition=c,label=label,
                    gained=(~left.alarm&right.alarm&h).sum(),lost=(left.alarm&~right.alarm&h).sum()))
    store(OUT/'stress.csv',pd.DataFrame(stress))
    store(OUT/'paired_gaps.csv',pd.DataFrame(paired))
    store(OUT/'precision.csv',pd.DataFrame([read(f,'precision') for f in folders]))
    transfer=joblib.load(OUT/'Wout_p7'/'stress.bin')
    store(OUT/'transfer.csv',pd.DataFrame([summary(transfer)]))
    g=pd.concat(refs,ignore_index=True)
    require(all(set(t.key)==set(old.key) and len(t)==2884 for _,t in g.groupby('name')),'pairing')
    g=g['id key user ds component fold fall impact name alarm crossing margin cut invalid'.split()]
    store(OUT/'predictions.csv',g)
    rows=[]
    for name,h in g.groupby('name'):
        for source,t in [('both',h),*h.groupby('ds')]:
            rows.append(summary(t,name=name,source=source))
    store(OUT/'metrics.csv',pd.DataFrame(rows))
    t=pd.concat([g,pol.assign(name=pol.parent+'_'+pol.rule)])
    t=t[~t.fall].copy()
    t['activity']=t.key.map(lambda k:k.split('_')[2] if k.startswith('S') else k[:3])
    store(OUT/'activities.csv',t.groupby(['name','activity']).alarm.agg(['sum','size','mean']).reset_index())
    intervals(g)
if __name__=='__main__':
    verify_new()
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(worker,[(t,p) for t in ['final',*[f'pool{k}' for k in range(5)]] for p in ['p6','p7']]+[('Wout','p7')]))
    combine()
