from pathlib import Path
import os,json,time
import numpy as np
import pandas as pd
import joblib
from phase5d.features import check as oldcheck,event
from phase5c.prepare import native,PRIOR
from phase5c.stream import weda_blocks,Filter,WIDE
from phase5b.core import Inputs,global_cut,balanced
from external4.frozen import digest,require
from sklearn.metrics import roc_auc_score
from zipfile import ZipFile

E,D,S = map(Path,('results_v5e','results_v5d','results_v6'))


def check():
    oldcheck()
    for line in (D/'delivery.sha256').read_text().splitlines():
        h,p = line.split('  ',1)
        require(digest(p)==h.lower(),p)
    for k,path in [('phase5e',E),('phase6',S)]:
        require(digest(k+'/PROTOCOL.md')==(path/'protocol.sha256').read_text().strip().lower(),'protocol')


def store(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    if path.suffix=='.csv':
        obj.to_csv(tmp,index=False)
    elif path.suffix=='.json':
        tmp.write_text(json.dumps(obj,indent=2,default=lambda x:x.item()))
    else:
        joblib.dump(obj,tmp)
    tmp.replace(path)


def mark(root,name,**details):
    store(root/'registry'/(name+'.json'),dict(batch=name,completed=time.time(),**details))
    print(name,flush=True)


def done(root,name):
    return (root/'registry'/(name+'.json')).exists()


def prepare():
    check()
    if done(E,'inputs'):
        return
    d = Inputs()
    require(d.trial.sum()==2884 and d.m.component[d.trial].nunique()==1952,'coverage')
    blocks = []
    if not (E/'grid.bin').exists():
        raw = joblib.load(PRIOR/'w_raw.joblib')
        with ZipFile('data/raw/FallAllD/archives/FallAllD__zip.zip') as z:
            for r in d.m.itertuples():
                b = native(z,r.key) if r.ds=='F' else weda_blocks(*raw[r.key])
                blocks.append(np.vstack(list(b)))
        store(E/'grid.bin',blocks)
    else:
        blocks = joblib.load(E/'grid.bin')
    with np.load(D/'events.npz') as a:
        slow = a['n']
        export = dict(sequence=a['sequence'],soft=a['soft'],n=slow)
        store(E/'500.bin',export)
    filtered = [Filter(WIDE).push(x) for x in blocks]
    store(E/'filtered.bin',filtered)
    for step in (250,100):
        if done(E,str(step)):
            continue
        stride = 500//step
        n = (slow-1)*stride+1
        arrays = {k:np.empty((n.sum(),60),dtype='f4') for k in ['sequence','soft']}
        pos = 0
        for j in range(0,len(blocks),24):
            ws = np.vstack([x[(100+np.ceil(np.arange(n[i])*step/20).astype(int))[:,None]+np.arange(-100,0)]
                        for i,x in enumerate(filtered[j:j+24],j)])
            for k in arrays:
                arrays[k][pos:pos+len(ws)] = event(ws,k=='soft')[0]
            pos += len(ws)
        for k in arrays:
            np.testing.assert_allclose(arrays[k][(np.arange(n.sum())-np.repeat(n.cumsum()-n,n))%stride==0],
                export[k],atol=1e-6)
        store(E/f'{step}.bin',dict(n=n,**arrays))
        mark(E,str(step),windows=int(pos))
    mark(E,'inputs')


def summary(y,m):
    high = m>=0
    tp = (high&y).sum()
    fp = (high&~y).sum()
    return dict(sens=tp/y.sum(),fpr=fp/(~y).sum(),f2=5*tp/(4*y.sum()+tp+fp),
                auc=roc_auc_score(y,m),pauc=roc_auc_score(y,m,max_fpr=.05))


def select(t,objective='sens'):
    feasible = t[(t.storage<65536)&(t.ram<8192)]
    require(len(feasible)>0,'no feasible candidate')
    ok = feasible[feasible.fpr<=.05]
    if ok.empty:
        ok = feasible[feasible.fpr<=feasible.fpr.min()+1e-12]
    q = ok[ok[objective]>=ok[objective].max()-.002]
    return q.sort_values(['storage','id']).iloc[0].id


def cutoff(d,cal,peaks):
    ids = d.ids(cal&~d.y)
    return global_cut(peaks[ids],balanced(d.m.iloc[ids],False))

