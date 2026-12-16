from .run import *
import importlib.metadata as md
from sklearn.neighbors import NearestNeighbors

def duplicate_check():
    r=dataset()
    d=r.d
    grid=joblib.load(E/'filtered.bin',mmap_mode='r')
    # 128 evenly spaced six-axis readings across each trial, physical scales.
    x=np.stack([(a[np.linspace(0,len(a)-1,128).round().astype(int)]/[10,10,10,2,2,2]).ravel() for a in grid])
    dist,ix=NearestNeighbors(n_neighbors=2).fit(x).kneighbors(x)
    pairs=[]
    for i in range(len(x)):
        z=np.flatnonzero(ix[i]!=i)[0]
        j=ix[i,z]
        gap=dist[i,z]/np.sqrt(x.shape[1])
        pairs.append((i,j,gap))
    store(R/'neighbors.csv',pd.DataFrame(pairs,columns=['id','nearest','rms']))
    from scipy.spatial.distance import cdist
    for i in range(0,len(x),128):
        a,b=np.where(cdist(x[i:i+128],x)<.005*np.sqrt(x.shape[1]))
        require((d.users[a+i]==d.users[b]).all(),'near duplicate across participants')

def verify():
    f=M/'manifest.json'
    require(digest(f)==(M/'manifest.sha256').read_text().strip(),'manifest')
    for p,h in json.loads(f.read_text())['hashes'].items(): require(digest(p)==h,p)

def freeze():
    if (M/'manifest.sha256').exists(): return verify()
    lock()
    duplicate_check()
    b=joblib.load(M/'final.joblib')
    sc=b['scale']
    m=b['model']
    spec=dict(version='Wristband-AI-P7.0',features=b['order'],fit=b['fit_key'],calibration=b['cal_key'],
        estimator=m.get_params(),configuration=b['config'],seeds=SEEDS,normal_quantile=.95,
        threshold=b['cut'],temporal=b['rule'],mean=getattr(sc,'mean_',getattr(sc,'center_',None)).tolist(),
        scale=sc.scale_.tolist(),units=['m/s2']*3+['rad/s']*3,rate=50,window=history(b['rep']),stride=25,
        filter_sos=WIDE.tolist(),initial='sosfilt_zi times first sample',reset='discard filter, history, temporal state on gap',
        primary='5C receipt blocks, no partial block flush. 50 Hz regular SI input for direct stream.',
        calibration_rule='balanced separate ADL maxima, float64 successor with .40 floor',
        datasets='WEDA-FALL and FallAllD as hashed by inherited 5B-6 manifests and grid fingerprint',
        budgets=costs(b['config']),dependencies={k:md.version(k) for k in ['numpy','scipy','scikit-learn','pandas','joblib','threadpoolctl','matplotlib']},
        python=sys.version)
    store(M/'spec.json',spec)
    files=list(M.glob('*.joblib'))+[M/'spec.json',R/'lock.json',R/'inventory.json',R/'selected.json',R/'splits.csv',
        PRIOR/'inputs.csv',E/'grid.bin',D/'events.npz',S/'delivery.sha256',PRIOR/'delivery.sha256']
    files+=list(map(Path,['phase7/PROTOCOL.md','phase7/design.py','phase7/live.py','phase7/run.py','phase7/freeze.py',
        'phase5d/features.py','phase2/signal.py','phase5c/stream.py','phase6/stream.py','phase6/data.py','phase5e/temporal.py','fallband/data.py']))
    spec.update(hashes={str(p):digest(p) for p in files})
    f=M/'manifest.json'
    store(f,spec)
    (M/'manifest.sha256').write_text(digest(f))
    verify()
    print('Frozen',b['model_id'],b['rule'],b['cut'])
if __name__=='__main__': freeze()
