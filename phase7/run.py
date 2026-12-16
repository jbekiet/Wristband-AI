"""Run screening, lock finalists, fit and calibrate. No outer inference."""
from .design import *

def partitions(d):
    return {**cases(d),'final':(np.ones(len(d.y),bool),np.zeros(len(d.y),bool),0)}

def key(d,fit):
    return ''.join(sorted(set(d.ds[fit])))+''.join(map(str,sorted(set(d.fold[fit]))))

def path(k,c,seed):
    return R/'fits'/k/f'{c}_{seed}.bin'

def train_group(task):
    k,fit,jobs=task
    with threadpool_limits(1):
        r=dataset()
        for c,seed in jobs:
            f=path(k,c,seed)
            if not f.exists():
                store(f,fitnet(r,fit,panel()[c],seed))
    return k

def rank(t):
    return t.assign(excess=np.maximum(t.fpr-.05,0)).sort_values(
        ['excess','sens','low','dispersion','reset','mac','model','rule'],
        ascending=[True,False,False,True,False,True,True,True])

def screen(task):
    tag,short=task
    out=R/tag/('repeat.csv' if short else 'screen.csv')
    if out.exists(): return tag
    r=dataset()
    d=r.d
    dev,test,cf=partitions(d)[tag]
    parts={}
    with threadpool_limits(1):
        for fit,cal,val in inner(d,dev,cf):
            d.check(fit,cal,val,test,dev&(d.fold==cf))
            ids=d.ids((cal&~d.y)|val)
            good=val[ids]
            w=balanced(d.m.iloc[ids[~good]],False)
            lo=r.bounds(fit)[0]
            for c,seed in jobs(tag,short):
                b=joblib.load(path(key(d,fit),c,seed))
                s,n=score(r,b,ids)
                steps=history(b['rep'])
                rng=np.random.default_rng(713)
                lost=rng.random((len(n),int(n.max()+6)))<1-.999**25
                # Reset proxy. Null scores until window is valid again.
                age=np.arange(len(s))-np.repeat(starts(n),n)
                lost=np.lib.stride_tricks.sliding_window_view(lost,steps//25,axis=1).any(-1)
                z=np.where(lost[np.repeat(np.arange(len(n)),n),age],0,s)
                rules=[short[c]] if short else RULES
                for (rule,v),(_,u) in zip(temporal(s,n,rules),temporal(z,n,rules)):
                    p=np.maximum.reduceat(v,starts(n)).astype(float)
                    cut=threshold(p[~good],w)
                    reset=np.maximum.reduceat(u,starts(n)).astype(float)
                    parts.setdefault((c,seed,rule),[]).append((ids[good],p[good]-cut,
                        r.intensity[ids[good]]<=lo,reset[good]>=cut,cut))
    rows=[]
    for (c,seed,rule),a in parts.items():
        ids,m,low,reset=[np.concatenate(v) for v in list(zip(*a))[:4]]
        require(np.array_equal(np.sort(ids),d.ids(dev&(d.fold!=cf))),'inner coverage')
        y=d.y[ids]
        hit=m>=0
        low=low&y
        q=np.nextafter(np.sort(m[~y])[::-1][int((~y).sum()*.05)],np.inf)
        def spread(g):
            return np.std([hit[y&(g==j)].mean() for j in np.unique(g[y])])
        rows.append(dict(model=c,seed=seed,rule=rule,sens=hit[y].mean(),low=hit[low].mean(),
            fpr=hit[~y].mean(),reset=reset[y].mean(),dispersion=spread(d.users[ids])+spread(d.ds[ids]),
            matched=(m[y]>=q).mean(),matched_low=(m[low]>=q).mean(),cut_sd=np.std([v[-1] for v in a]),
            mac=costs(panel()[c])['mac']))
    store(out,rank(pd.DataFrame(rows)))
    return tag

def jobs(tag,short):
    if short: return [(k,s) for k in short for s in SEEDS[1:]]
    return [(k,505) for k in (['ref3','long','low','tanh'] if tag.endswith('out') else panel())]

def execute():
    lock()
    d=dataset().d
    split=partitions(d)
    groups={tag:None for tag in split}
    tasks=[]
    for tag,(dev,test,cf) in split.items():
        for i,(a,b,c) in enumerate(inner(d,dev,cf)):
            d.check(a,b,c,dev&(d.fold==cf),test)
            for name,mask in zip(['fit','cal','validation','reserved','outer'],[a,b,c,dev&(d.fold==cf),test]):
                tasks.append(dict(tag=tag,rotation=i,role=name,key=key(d,mask),users=' '.join(sorted(set(d.m.user[mask])))))
    store(R/'splits.csv',pd.DataFrame(tasks))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for stage in ['screen','repeat','refit']:
            train={}
            for tag,(dev,test,cf) in split.items():
                masks=[dev&(d.fold!=cf)] if stage=='refit' else [a for a,_,_ in inner(d,dev,cf)]
                for a in masks:
                    k=key(d,a)
                    todo=[(groups[tag][0],505)] if stage=='refit' else jobs(tag,groups[tag])
                    train.setdefault(k,(k,a,set()))[2].update(todo)
            futures=[pool.submit(train_group,(k,a,sorted(j))) for k,a,j in train.values()]
            for f in futures: print(stage,f.result(),flush=True)
            if stage=='refit': break
            for tag in pool.map(screen,groups.items()):
                x=pd.read_csv(R/tag/'screen.csv').drop_duplicates('model').head(2)
                groups[tag]=dict(zip(x.model,x.rule))
                if stage=='repeat':
                    allrows=pd.concat([x,pd.read_csv(R/tag/'repeat.csv')])
                    v=rank(allrows.groupby(['model','rule'],as_index=False).mean(numeric_only=True))
                    store(R/tag/'ranks.csv',v)
                    groups[tag]=(v.iloc[0].model,v.iloc[0].rule)
    store(R/'selected.json',groups)
    for tag,(c,rule) in groups.items():
        dev,test,cf=split[tag]
        fit=dev&(d.fold!=cf)
        cal=dev&~fit
        d.check(fit,cal,test)
        dest=M/(tag+'.joblib')
        if dest.exists(): continue
        b=joblib.load(path(key(d,fit),c,505))
        b.update(rule=rule,model_id=c,fit_key=key(d,fit),cal_key=key(d,cal))
        b['cut']=calibrate(dataset(),b,cal)
        store(dest,b)
    rows=[]
    for f in sorted((R/'fits').glob('*/*.bin')):
        b=joblib.load(f)
        rows.append(dict(part=f.parent.name,model=f.stem.rsplit('_',1)[0],seed=b['seed'],**b['log']))
    store(R/'training.csv',pd.DataFrame(rows))
    print(groups)
if __name__=='__main__': execute()
