from .live import *
from .freeze import verify

@lru_cache(None)
def inputs():
    return joblib.load(E/'grid.bin',mmap_mode='r'),joblib.load(PRIOR/'w_raw.joblib')

def source(i,d):
    grid,w=inputs()
    if d.ds[i]=='W': return pair(*w[d.m.key[i]])
    # Exact vectorized right-bracket Native238. Only expose each output at its upper sample.
    x=grid[i]
    return x,((np.arange(1,len(x)+1)*119+24)//25)/238

def timing(tag):
    r=dataset()
    d=r.d
    b=joblib.load(M/(tag+'.joblib'))
    dev,test,cf=cases(d)[tag]
    cal=dev&(d.fold==cf)&~d.y
    ids=d.ids(test|cal)
    w=balanced(d.m.iloc[ids[cal[ids]]],False)
    for step in [500,250,200,100]:
        path=R/tag/('step%d.csv'%step)
        if path.exists(): continue
        rows=[]
        for j in range(0,len(ids),32):
            block=ids[j:j+32]
            seq=[source(i,d) for i in block]
            mark=time.perf_counter()
            p,s,v,owner,t=replay(b,seq,step)
            sec=time.perf_counter()-mark
            for i,id in enumerate(block):
                z=t[owner==i]
                rows.append(dict(id=id,peak=p[i],hops=len(z),unique=len(np.unique(z)),seconds=sec/len(block),
                    first=z[0] if len(z) else np.nan,max_lag_ms=1000*np.max(seq[i][1]-np.arange(1,len(seq[i][0])+1)/50)))
        df=pd.DataFrame(rows)
        good=cal[ids]&(df.peak.to_numpy()>=0)
        cut=threshold(df.peak.to_numpy()[good],w[good[cal[ids]]])
        store(path,df[test[ids]].assign(cut=cut,alarm=df.peak>=cut,step=step))
    return tag

def summary_steps():
    df=pd.concat([pd.read_csv(R/f'pool{k}'/f'step{step}.csv') for k in range(5) for step in [100,200,250,500]])
    df=df.merge(pd.read_csv(D/'strata.csv'),on='id')
    rows=[]
    for step,g in df.groupby('step'):
        for src,h in [('both',g),*g.groupby('ds')]:
            rows.append(dict(step=step,source=src,sens=h.alarm[h.fall].mean(),spec=1-h.alarm[~h.fall].mean(),
                low=h.alarm[h.impact=='low'].mean(),hops=h.hops.sum(),releases=h.unique.sum(),failed=(h.hops==0).sum(),
                max_lag=h.max_lag_ms.max(),first=h['first'].median(),batch_seconds=h.seconds.sum()))
    store(R/'timing.csv',pd.DataFrame(rows))

if __name__=='__main__':
    verify()
    with ProcessPoolExecutor(max_workers=2) as pool:
        for t in pool.map(timing,[f'pool{i}' for i in range(5)]): print(t,flush=True)
    summary_steps()
