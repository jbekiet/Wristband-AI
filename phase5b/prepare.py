"""Build only recording summaries. No learned statistics in the cache."""
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pandas as pd
import joblib
from scipy.signal import butter,sosfilt,sosfilt_zi,freqz_sos
from external4.frozen import OUT as PREV, to50, require, AA, digest
from phase2.signal import reconstruct, extract, FILTER
from phase5a.build import integrity
from .audit_w import OUT,components

WIDE = butter(10,12,fs=50,output='sos')


def lock():
    require(digest('phase5b/PROTOCOL.md')==(OUT/'protocol.sha256').read_text().strip().lower(),
            'protocol changed')


def metadata():
    w = pd.read_csv(OUT/'weda.csv')
    w['role'] = np.select([w.candidate,w.reserved],['enroll','reserved'],'test')
    w['ds'] = 'W'
    f = pd.read_csv(PREV/'custodian.csv').rename(columns={'subject':'user'})
    f['ds'] = 'F'
    f['fall'] = f.label=='fall'
    edges = pd.read_csv('results_v4/inventory/shared_segments.csv')
    f['component'] = components(f.key,edges)
    require(len(edges)==1680 and (f.component==f.component_1).all(),'external components')
    fields = ['key','ds','user','component','fall','role']
    m = pd.concat([f[fields],w[fields]],ignore_index=True)
    require(m.key.is_unique and m.groupby('component').user.nunique().max()==1,'group crossing')
    test = m.role=='test'
    require(set(m.component[test]).isdisjoint(m.component[~test]),'reserved overlap')
    require(len(m[test])==2884 and m.component[test].nunique()==1952,'eligible trials')
    e = m[m.role=='enroll']
    require(len(e)==306 and not e.fall.any() and e.component.is_unique,'enrollment')
    rng = np.random.default_rng(505)
    fold = {}
    for _,d in m[test].groupby('ds'):
        t = d.groupby('user').fall.any()
        for flag in [False,True]:
            for i,u in enumerate(rng.permutation(t[t==flag].index)):
                fold[u] = i%5
    m['fold'] = m.user.map(fold)
    require(m.fold.notna().all(),'unknown wearer')
    m.to_csv(OUT/'split.csv',index=False)
    return m[m.role!='reserved'].reset_index(drop=True)


def process(x,mode):
    low = mode=='low25'
    sos = FILTER if low else WIDE
    y = sosfilt(sos,x,axis=0,zi=sosfilt_zi(sos)[:,:,None]*x[0])[0]
    hz = 25 if low else 50
    ends = np.arange(4,len(x)//25+1)*25
    if low:
        y,ends = y[::2],(ends+1)//2
    w = y[ends[:,None]+np.arange(-2*hz,0)]
    feats = extract(w,hz)
    # Stable top-k is equivalent to a streaming buffer with earliest tie priority.
    idx = np.argsort(-feats[:,1],kind='stable')[:3]
    z = w[idx].copy()
    for sl,target in [(slice(0,3),9.81),(slice(3,6),1.)]:
        rms = np.sqrt((z[:,:,sl]**2).sum(2).mean(1))
        z[:,:,sl] *= (target/np.maximum(rms,1e-9))[:,None,None]
    both = np.hstack([feats[idx],extract(z,hz)])
    return both[0],both.mean(0),feats[:,1].max(),feats[:,5].max()


def main():
    lock()
    integrity()
    m = metadata()
    raw = joblib.load(OUT/'w_raw.joblib')
    rows = []
    arrays = {mode:[] for mode in ['low25','wide50']}
    archive = 'data/raw/FallAllD/archives/FallAllD__zip.zip'
    require(digest(archive)=='f7f739bd52e71c41db33e4f2a24c60b2d219ca897ab7aa87f9fc9064c2acbfe8','archive')
    with ZipFile(archive) as z:
        for r in m.itertuples():
            if r.ds=='F':
                q = np.column_stack([np.loadtxt(BytesIO(z.read(f'FallAllD/{r.key}_{s}.dat')),
                                     delimiter=',',dtype=np.int16) for s in ('A','G')])
                require(q.shape==(4760,6),'external length')
                x = to50(q)
                a = q[:,:3]*(.000244*9.81)
            else:
                ag = raw[r.key]
                n = int(2*min(v[:,0].max() for v in ag))
                x = np.column_stack([reconstruct(v,n)[0] for v in ag])
                a = ag[0][:,1:]
            rec = dict(raw=np.linalg.norm(a,axis=1).max(),grid=np.linalg.norm(x[:,:3],axis=1).max())
            for mode in arrays:
                one,three,amax,gmax = process(x,mode)
                rec[mode],rec[mode+'_gyro'] = amax,gmax
                arrays[mode].append([one,three])
            rows.append(rec)
    m = pd.concat([m,pd.DataFrame(rows)],axis=1)
    m.to_csv(OUT/'inputs.csv',index=False)
    for mode,values in arrays.items():
        require(np.isfinite(values).all(),mode)
        np.save(OUT/(mode+'.npy'),values)
    records = []
    for name,sos,rate,nyq in [('native',AA,238,25),('low25',FILTER,50,12.5),('wide50',WIDE,50,25)]:
        freq,h = freqz_sos(sos,worN=np.linspace(0,rate/2,4097),fs=rate)
        records.append(pd.DataFrame(dict(stage=name,hz=freq,db=20*np.log10(np.maximum(abs(h),1e-12)),
                                         output_nyquist=nyq)))
    pd.concat(records).to_csv(OUT/'filters.csv',index=False)
    print(m.groupby(['ds','role','fall']).size())


if __name__=='__main__':
    main()

