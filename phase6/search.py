"""Resumable per-partition screening and independent outer calibration."""
import os
for var in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[var]='1'
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json,sys
from threadpoolctl import threadpool_limits
from phase5b.run import inner,experiments
from phase5e.base import *
from phase5e.temporal import starts,temporal,outcome,SHORT
from .data import Dataset,anchors,training,prepare
from .models import grid,train,resource,predict,FAMILIES


@lru_cache(None)
def dataset():
    return Dataset()


def cases(d):
    return {(sc+str(k) if k>=0 else sc):(dev,test,cf) for sc,k,dev,test,cf in experiments(d)}


def build(r,fit,plan,c):
    idx,w = training(r,fit,plan,c)
    return train(c,r.x[c['rep']][idx],r.d.y[r.record[idx]],w)


def get_plan(r,fit):
    ids = '_'.join(map(str,np.unique(r.d.users[fit])))
    f = S/'plans'/(ids+'.bin')
    if not f.exists():
        # several outer jobs can share one fit-only training half
        tmp = f.with_name(ids+str(os.getpid())+'.bin')
        store(tmp,anchors(r,fit))
        try:
            os.link(tmp,f)
        except FileExistsError:
            pass
        tmp.unlink()
    return joblib.load(f)


def score(r,b,ids):
    idx,n = r.segment(b['rep'],ids)
    return predict(b,r.x[b['rep']][idx]),n


def cut(r,ids,cal,v,n):
    peaks = np.full(len(r.n),np.nan)
    peaks[ids] = np.maximum.reduceat(v,starts(n))
    return cutoff(r.d,cal,peaks)


def job(task):
    tag,phase,specs = task
    root = S/tag
    name = tag+'_'+phase
    if done(S,name):
        return
    with threadpool_limits(limits=1):
        r = dataset()
        d = r.d
        dev,test,cf = cases(d)[tag]
        splits = list(inner(d,dev,cf))
        for stage,(fit,cal,val) in enumerate(splits):
            d.check(fit,cal,val,dev&(d.fold==cf),test)
            plan = get_plan(r,fit)
            ids = d.ids((cal&~d.y)|val)
            valid = val[ids]
            items = list(specs.items())
            for j in range(0,len(items),6):
                dest = root/'screen'/f'{phase}_{stage}_{j}.bin'
                if dest.exists():
                    continue
                batch = {}
                for model,c in items[j:j+6]:
                    b = build(r,fit,plan,c)
                    s,n = score(r,b,ids)
                    res = resource(b)
                    results = {}
                    for rule,v in temporal(s,n,SHORT):
                        threshold = cut(r,ids,cal,v,n)
                        peak = np.maximum.reduceat(v,starts(n))[valid]
                        results[rule] = (threshold,peak-threshold)
                    batch[model] = (ids[valid],results,res,len(b['warnings']))
                store(dest,batch)
        combined = {}
        for f in sorted((root/'screen').glob(phase+'_*.bin')):
            for model,entry in joblib.load(f).items():
                combined.setdefault(model,[]).append(entry)
        table = []
        for model,parts in combined.items():
            require(len(parts)==len(splits),'missing stage')
            ids = np.concatenate([a[0] for a in parts])
            require(len(np.unique(ids))==len(ids) and set(ids)==set(d.ids(dev&(d.fold!=cf))),'inner coverage')
            for rule in SHORT:
                margins = np.concatenate([a[1][rule][1] for a in parts])
                table.append(dict(id=model+'_'+rule,model=model,rule=rule,**specs[model],
                    storage=max(a[2]['storage'] for a in parts),ram=max(a[2]['ram'] for a in parts),
                    warnings=sum(a[3] for a in parts),**summary(d.y[ids],margins)))
        store(root/(phase+'.csv'),pd.DataFrame(table))
        mark(S,name,configs=len(specs))


def expand(tag,base):
    t = pd.read_csv(S/tag/'rf.csv')
    extra = {}
    for i in range(3):
        leader = select(t).split('_')[0]
        t = t[t.model!=leader]
        c = base[leader].copy()
        c['leaf'] = 4 if c['leaf']!=4 else 2
        extra['expand'+str(i)] = c
    store(S/tag/'expanded.json',extra)
    return extra


def batch(kind):
    prepare()
    base = grid()
    store(S/'grid.json',base)
    tags = ['pool'+str(i) for i in range(5)]+['Fout','Wout']
    workers = min(3,max(1,(os.cpu_count() or 2)//3))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if kind=='rf':
            items = {k:c for k,c in base.items() if c['family']=='RF'}
            list(pool.map(job,[(t,'rf',items) for t in tags]))
            list(pool.map(job,[(t,'expand',expand(t,base)) for t in tags]))
        if kind=='alt':
            items = {k:c for k,c in base.items() if c['family']!='RF'}
            list(pool.map(job,[(t,'alt',items) for t in tags]))


if __name__=='__main__':
    batch(sys.argv[1])


