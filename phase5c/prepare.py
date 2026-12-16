"""Cache snapshots emitted by bounded rings. Never flush incomplete blocks."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import joblib
import numpy as np
import pandas as pd
from external4.frozen import digest,require
from phase5b.core import Inputs
from .stream import Native238,Ring,weda_blocks,extract,RATES,top3

OUT = Path('results_v5c')
PRIOR = Path('results_v5b')


def check():
    require(digest('phase5c/PROTOCOL.md')==(OUT/'protocol.sha256').read_text().strip().lower(),'protocol')
    for line in (PRIOR/'delivery.sha256').read_text().splitlines():
        h,p = line.split('  ',1)
        require(digest(p)==h.lower(),p)


def native(z,key):
    q = np.column_stack([np.loadtxt(BytesIO(z.read(f'FallAllD/{key}_{s}.dat')),
                        delimiter=',',dtype=np.int16) for s in ('A','G')])
    require(q.shape==(4760,6),'length')
    adapter = Native238()
    for block in q.reshape(-1,119,6):
        yield adapter.push(block)


def snapshots(blocks):
    rings = [Ring(rate) for rate in RATES]
    ready = [[],[]]
    for block in blocks:
        for j,r in enumerate(rings):
            w = r.push(block)
            if w is not None:
                ready[j].append(w)
    for j,r in enumerate(rings):
        # extract is row independent. Every row contains only a trailing snapshot.
        x = extract(np.stack(ready[j]),r.hz)
        yield x,np.stack([top3(x[max(0,t-4):t+1]) for t in range(len(x))])


def main():
    check()
    d = Inputs()
    require(d.trial.sum()==2884 and d.m.component[d.trial].nunique()==1952 and d.n==38,'coverage')
    raw = joblib.load(PRIOR/'w_raw.joblib')
    archive = 'data/raw/FallAllD/archives/FallAllD__zip.zip'
    require(digest(archive)=='f7f739bd52e71c41db33e4f2a24c60b2d219ca897ab7aa87f9fc9064c2acbfe8','archive')
    data = {k:[] for k in RATES}
    with ZipFile(archive) as z:
        for i,r in d.m.iterrows():
            blocks = native(z,r.key) if r.ds=='F' else weda_blocks(*raw[r.key])
            for mode,(x,v) in zip(RATES,snapshots(blocks),strict=True):
                check_features = np.stack([x[x[:,1].argmax()],top3(x)])
                np.testing.assert_allclose(check_features,d.raw[mode][i,:,:20],rtol=1e-5,atol=1e-5)
                data[mode].append((x,v))
    n = np.array([len(a) for a,b in data[RATES[0]]])
    require(n.min()>0 and (n[d.ds=='F']==37).all(),'window counts')
    for mode in RATES:
        x,v = map(np.vstack,zip(*data[mode]))
        require(len(x)==n.sum() and np.isfinite(x+v).all(),'alignment')
        np.savez(OUT/(mode+'.npz'),x=x,rolling=v,n=n)
    print('windows per rate',n.sum())


if __name__=='__main__':
    main()

