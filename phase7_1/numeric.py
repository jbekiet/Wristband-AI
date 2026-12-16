from .evaluate import *
from phase7.live import replay
from phase6.stream import vectors

def diagnostic():
    verify_new()
    r=dataset()
    grid=joblib.load(E/'grid.bin',mmap_mode='r')
    b=joblib.load(M/'final.joblib')
    i=2572
    x=grid[i]
    n=np.array([r.n[i]])
    def windows(x): return x[np.arange(0,len(x)-99,25)[:,None]+np.arange(100)]
    full=filter_grid(x)
    single=filter_grid(x,True)
    z=vectors(windows(full),'soft')
    q=vectors(windows(single),'soft')
    canonical=features(windows(single))
    sc=b['scale']
    ids0=r.d.ids(r.d.fold==0)
    offset=np.flatnonzero(ids0==i)[0]
    chunk=ids0[offset//64*64:offset//64*64+64]
    block=np.vstack([windows(filter_grid(grid[j])) for j in chunk])
    blk32=np.vstack([windows(filter_grid(grid[j],True)) for j in chunk])
    ix=np.repeat(chunk,r.n[chunk])==i
    zz=vectors(block,'soft')
    qq=vectors(blk32,'soft')
    orig=predict(b,zz)[ix]
    raw32=forward(b,qq,'f4')[ix]
    old=next(temporal(orig,n,['peak']))[1]
    peak=next(temporal(raw32,n,['peak']))[1]
    rows=[]
    for stage,s in [('original',orig),('isolated batch',predict(b,z)),('input rounded',predict(b,vectors(np.vstack([windows(filter_grid(grid[j].astype('f4').astype(float))) for j in chunk]),'soft'))[ix]),
            ('filter rounded then features double',predict(b,vectors(blk32.astype(float),'soft'))[ix]),
            ('features single',predict(b,qq)[ix]),('scale single',b['model'].predict_proba((qq-sc.mean_.astype('f4'))/sc.scale_.astype('f4'))[ix,1]),
            ('legacy full',raw32),('ordered float32',dense(b,canonical))]:
        v=next(temporal(s,n,['peak']))[1]
        e=evidence(s,n,'peak')
        rows.append(dict(stage=stage,raw_peak=s.max(),peak=float(v.max()),single_peak=float(e.max()),
            old_decision=float(v.max())>=b['cut'],rounded_decision=float(v.max())>=float(F(b['cut'])),
            new_decision=float(e.max())>=read(OUT/'final_p7','decision')['cut'],score_delta=abs(s-orig).max()))
    store(OUT/'boundary.csv',pd.DataFrame(rows))
    idx,cnt,fx=data()
    ix,_=r.segment('soft',idx)
    delta=np.abs(fx-r.x['soft'][ix])
    store(OUT/'features.csv',pd.DataFrame(dict(feature=names('soft'),maximum=delta.max(0),mean=delta.mean(0))))
    records=[]
    for parent in ['p6','p7']:
        b=joblib.load(MOD/parent/'model.joblib')
        ids=r.d.ids(r.d.fold==0)
        owners,num,s=sequence(b,ids)
        ii,_=r.segment('soft',ids)
        source=r.x['soft'][ii]
        prev=predict(b,source)
        v=next(temporal(prev,num,[b['rule']]))[1]
        u=evidence(s,num,b['rule'])
        a=F(b['cut'])
        before=v.astype(float)>=float(a)
        after=u>=a
        oldcut=joblib.load(M/'final.joblib')['cut'] if parent=='p7' else None
        records.append(dict(parent=parent,windows=len(v),max_score=abs(prev-s).max(),window_changes=(before!=after).sum(),
            trial_changes=(np.maximum.reduceat(before,starts(num))!=np.maximum.reduceat(after,starts(num))).sum(),
            repeat=np.array_equal(s,sequence(b,ids)[2]),legacy_cut=oldcut,canonical_cut=a.item()))
    store(OUT/'numeric_final.csv',pd.DataFrame(records))
    store(OUT/'trace.json',dict(id=i,max_input_delta=abs(x-x.astype('f4')).max(),filter_delta=abs(single-full).max(),
        feature_delta=abs(q-z).max(),normalization_delta=abs(sc.transform(q)-((q-sc.mean_.astype('f4'))/sc.scale_.astype('f4'))).max(),
        legacy_cut=joblib.load(M/'final.joblib')['cut'],legacy_peak=float(old.max()),legacy_single_peak=float(peak.max())))
if __name__=='__main__': diagnostic()
