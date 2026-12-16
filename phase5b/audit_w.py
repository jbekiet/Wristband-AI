"""Exact six-axis overlap on native WEDA pairs. Exclude derived vertical channels."""
import sys
from collections import defaultdict
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from phase5a.build import integrity, ROOT
from external4.frozen import require

OUT = Path('results_v5b')


def shared(signals):
    sys.path.insert(0,str(Path('phase4').resolve()))
    try:
        from overlap import find_shared
        matches = find_shared(signals)
    finally:
        sys.path.pop(0)
    prefix = defaultdict(list)
    for key,x in signals.items():
        prefix[x[:12]].append(key)
    for key,x in signals.items():
        for n in range(1,24):
            for other in prefix[x[-12*n:][:12]]:
                if other!=key and x[-12*n:]==signals[other][:12*n]:
                    matches.append(dict(first=key,second=other,start_first=len(x)//12-n,
                                        start_second=0,rows=n))
    return pd.DataFrame(matches,columns=['first','second','start_first','start_second','rows'])


def components(keys,edges):
    parent = {k:k for k in keys}

    def root(x):
        while parent[x]!=x:
            x = parent[x]
        return x

    for a,b in zip(edges['first'],edges['second']):
        lo,hi = sorted([root(a),root(b)])
        parent[hi] = lo
    return [root(k) for k in keys]


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    integrity()
    rows,_ = joblib.load('results_v2/windows.joblib')
    signals,raw,meta = {},{},[]
    for r in rows:
        k = r['key']
        a,g = [np.loadtxt(ROOT/'50Hz'/(k+'_'+s+'.csv'),delimiter=',',skiprows=1)
               for s in ('accel','gyro')]
        n = min(len(a),len(g))
        x = np.column_stack((a[:n,1:],g[:n,1:]))
        q = np.rint(10*x).astype('<i2')
        require(np.array_equal(q/10,x),'lossy encoding')
        signals[k] = q.tobytes()
        raw[k] = (a,g)
        meta.append(dict(key=k,user='W'+str(r['user']),fall=r['fall'],candidate=not r['fall']
                         and r['rep']==1,acc=len(a),gyro=len(g)))
    require(len(signals)==969,'WEDA coverage')
    edges = shared(signals)
    m = pd.DataFrame(meta)
    m['component'] = components(m.key,edges)
    m['reserved'] = m.groupby('component').candidate.transform('any')
    edges.to_csv(OUT/'weda_edges.csv',index=False)
    m.to_csv(OUT/'weda.csv',index=False)
    joblib.dump(raw,OUT/'w_raw.joblib')
    print(edges.rows.value_counts(),m.groupby(['reserved','fall']).size(),
          m.groupby('component').user.nunique().max(),(m.acc!=m.gyro).sum(),m.component.nunique())

