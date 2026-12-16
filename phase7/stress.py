from .live import *
from .freeze import verify

def change(x,kind,i):
    rng=np.random.default_rng(731+int(i))
    a=x.copy()
    t=np.arange(1,len(x)+1)*.02
    if kind=='acc': a[:,:3]+=rng.normal(0,.25,(len(x),3))
    if kind=='gyro': a[:,3:]+=rng.normal(0,.04,(len(x),3))
    if kind=='bias': a+=np.array([.3,-.3,.3,.05,-.05,.05])
    if kind=='quant':
        q=np.array([.01]*3+[.001]*3)
        a=np.rint(a/q)*q
    if kind=='rotate': a=a[:,[1,0,2,4,3,5]]*[-1,1,1,-1,1,1]
    if kind.startswith('drop') or kind.startswith('hold'):
        mask=rng.random(len(x))<(0.001 if kind.endswith('001') else .01)
        a[mask]=np.nan
        if kind.startswith('hold'):
            j=np.flatnonzero(mask & ~np.r_[True,mask[:-1]] & ~np.r_[mask[1:],True])
            # decisions are delayed until next arrival reveals an isolated missing tick
            a[j]=a[j-1]
            t[j]=t[j+1]
    if kind=='burst':
        j=rng.integers(len(a)-4)
        a[j:j+5]=np.nan
    if kind=='jitter' or kind.startswith('hz'):
        times=t+rng.uniform(-.004,.004,len(t)) if kind=='jitter' else np.arange(1,int(t[-1]*int(kind[2:]))+1)/int(kind[2:])
        # synthesize observations, then reconstruct only after both neighbors have arrived
        z=np.column_stack([np.interp(times,t,v) for v in a.T])
        return bracket(np.column_stack((times,z)))
    return a,t

CASES='clean f32 drop001 drop01 hold001 hold01 burst acc gyro bias quant rotate jitter hz45 hz55'.split()
def task(tag):
    r=dataset()
    d=r.d
    b=joblib.load(M/(tag+'.joblib'))
    final=tag=='final'
    dev,test,cf=cases(d)['pool0' if final else tag]
    ids=d.ids(test)
    grid=joblib.load(E/'grid.bin',mmap_mode='r')
    for kind in CASES:
        dest=R/tag/(kind+'.csv')
        if dest.exists(): continue
        blocks=[]
        for j in range(0,len(ids),64):
            ix=ids[j:j+64]
            seq=[change(grid[i],kind,i) for i in ix]
            p,s,v,owner,t=replay(b,seq,single=kind=='f32')
            cut=float(np.float32(b['cut'])) if kind=='f32' else b['cut']
            blocks.append(pd.DataFrame(dict(id=ix,peak=p,alarm=p>=cut,invalid=p<0,
                hops=np.bincount(owner,minlength=len(ix)),lost=[np.isnan(x[:,0]).sum() for x,_ in seq])))
        store(dest,pd.concat(blocks))
    return tag

def summarize():
    ref=pd.read_csv(D/'strata.csv').set_index('id')
    r=dataset()
    rows=[]
    for label,tags in [('nested',[f'pool{k}' for k in range(5)]),('final_calibration_only',['final'])]:
        for k in CASES:
            g=pd.concat([pd.read_csv(R/t/(k+'.csv')) for t in tags]).set_index('id').join(ref[['fall','impact']])
            if label.startswith('final'):
                g['impact']=np.where(g.fall & (r.intensity[g.index]<=r.bounds(r.d.fold!=0)[0]),'low','other')
            s=g.alarm[g.fall].mean()
            sp=1-g.alarm[~g.fall].mean()
            low=g.alarm[g.impact=='low'].mean()
            if k=='clean': a,c,l,base=s,sp,low,g
            rows.append(dict(group=label,kind=k,sens=s,spec=sp,low=low,loss_sens=a-s,loss_spec=c-sp,loss_low=l-low,
                failed=g.invalid.sum(),failure_rate=g.invalid.mean(),changes=(base.alarm!=g.alarm).sum(),
                hops=g.hops.sum(),lost=g.lost.sum(),max_peak_change=(base.peak-g.peak).abs().max()))
    store(R/'stress.csv',pd.DataFrame(rows))

if __name__=='__main__':
    verify()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for tag in pool.map(task,[f'pool{k}' for k in range(5)]+['final']): print(tag,flush=True)
    summarize()


