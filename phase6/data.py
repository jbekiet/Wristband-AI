"""Reusable bounded-scale summaries and fold-local bag sampling."""
import numpy as np
import pandas as pd
from phase5b.core import Inputs,balanced
from phase5d.train import Events,Bags,halves,activity
from phase5d.features import EXTRA
from phase2.signal import NAMES
from phase5e.base import E,S,store,done,mark,joblib,require
from phase5e.temporal import starts

SCALES = (25,50,100,150)
SUMMARY = 'min peak sd range jerk gyro gyro_peak turn duration prevar postvar energy_change relative_peak recovery'.split()
ABLATE = dict(no_angle=[9,48,49,50,51,52],no_duration=[14,25,32,39,46],
    no_energy=[12,13,15,16,17,18,55,56,58],no_peak=[1,19,21,28,35,42,57])
REPS = ['physical','sequence','soft','ms25','ms50','ms100','ms150','multi',*ABLATE]


def history(rep):
    return 150 if rep in ('multi','ms150') else 100


def names(rep):
    if rep=='multi':
        return [f'{n}_{s}' for n in SCALES for s in SUMMARY]
    if rep.startswith('ms'):
        return [f'{rep[2:]}_{s}' for s in SUMMARY]
    if rep=='physical':
        return NAMES
    return [v for j,v in enumerate(NAMES+EXTRA) if j not in ABLATE.get(rep,[])]


def scale(w):
    a = w[:,:,:3]
    m = np.linalg.norm(a,axis=2)
    g = np.linalg.norm(w[:,:,3:],axis=2)
    q = w.shape[1]//2
    x,y = m[:,:q],m[:,q:]
    u,v = a[:,:q].mean(1),a[:,q:].mean(1)
    turn = 1-(u*v).sum(1)/np.maximum(1e-9,np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1))
    s,t = x.var(1),y.var(1)
    return np.column_stack([m.min(1),m.max(1),m.std(1),np.ptp(m,axis=1),
        50*np.sqrt((np.diff(a,axis=1)**2).sum(2).mean(1)),g.mean(1),g.max(1),
        turn,(m>14.715).sum(1)/50,s,t,((y-9.81)**2).mean(1)-((x-9.81)**2).mean(1),
        m.max(1)/np.maximum(1e-6,m.mean(1)),(t-s)/(s+t+1e-8)]).astype('f4')


def prepare():
    require(done(E,'complete'),'run 5E first')
    if done(S,'features'):
        return
    grid = joblib.load(E/'filtered.bin',mmap_mode='r')
    for n in SCALES:
        arr = []
        for x in grid:
            ends = np.arange(100,len(x)+1,25)
            z = np.full((len(ends),len(SUMMARY)),np.nan,dtype='f4')
            mask = ends>=n
            z[mask] = scale(x[ends[mask,None]+np.arange(-n,0)])
            arr.append(z)
        store(S/f'ms{n}.bin',np.vstack(arr))
    store(S/'ordering.json',{k:names(k) for k in REPS})
    mark(S,'features')


class Dataset(Events):
    def __init__(self):
        super().__init__(Inputs())
        for n in SCALES:
            self.x[f'ms{n}'] = joblib.load(S/f'ms{n}.bin',mmap_mode='r')
        self.x['multi'] = np.hstack([self.x[f'ms{n}'] for n in SCALES])
        for rep,drop in ABLATE.items():
            self.x[rep] = np.delete(self.x['sequence'],drop,axis=1)

    def segment(self,rep,ids):
        skip = (history(rep)-100)//25
        n = self.n[ids]-skip
        require(n.min()>0,'incomplete trial')
        idx = np.repeat(self.start[ids]+skip-starts(n),n)+np.arange(n.sum())
        return idx,n


def anchors(r,fit):
    """Cross-fit only on training subjects. Additional activities are named before scoring."""
    d = r.d
    bags = Bags(r,fit)
    a,b = halves(d,fit)
    d.check(a,b)
    cache = {}
    for kind in ['sequence','soft']:
        best,labels,post = {},{},{}
        for train,held in [(a,b),(b,a)]:
            rf = bags.forest(kind,train)
            p = r.infer(rf,kind,held&d.trial)
            for i in d.ids(held):
                k = d.m.key[i]
                cat = activity(k)
                if k.startswith('D10') or '_A004_' in k or '_A002_' in k:
                    cat = 'clap'
                if '_A009_' in k or '_A010_' in k:
                    cat = 'hand'
                if d.y[i] and d.ds[i]=='F':
                    cat = 'mil'
                if cat:
                    start = r.start[i]
                    j = start+p[start:start+r.n[i]].argmax()
                    best[i],labels[i],post[i] = j,cat,p[j]
        use = {}
        for cat in sorted(set(labels.values())):
            ix = sorted((i for i in labels if labels[i]==cat),key=lambda i:(-post[i],i))
            for i in ix[:len(ix) if cat=='mil' else (len(ix)+1)//2]:
                use[i] = best[i]
        cache[kind] = use
    return bags.base,cache


def training(r,fit,plan,c):
    d = r.d
    base,extra = plan
    use = extra['soft' if c['rep']=='soft' else 'sequence']
    ids = d.ids(fit)
    m = d.m.iloc[ids]
    w = balanced(m)
    if c['balance']=='dataset':
        w = (1/m.groupby('ds').component.transform('nunique')/
             m.groupby('component').key.transform('size')).to_numpy()
    if c['balance']=='participant':
        w = w*m.groupby('ds').user.transform('nunique').to_numpy()
    lo = r.bounds(fit)[0]
    w = w*np.where(d.y[ids],c['positive'],1.)*np.where(d.y[ids]&(r.intensity[ids]<=lo),c['low'],1.)
    rows,mass = [],[]
    skip = int(history(c['rep'])==150)*2
    for i,v in zip(ids,w):
        first = r.start[i]+skip
        end = r.start[i]+r.n[i]
        if d.y[i]:
            t = max(first,use[i] if c['mil'] and i in use else base[i][0])
            group = [t]
            if c['expand'] and end-first>3:
                group = list(range(max(first,t-1),min(end,t+2)))
        else:
            group = np.unique(np.maximum(base[i],first))
        hard = not d.y[i] and c['mine'] and i in use
        mass.extend([v*(.5 if hard else 1)/len(group)]*len(group))
        rows.extend(group)
        if hard:
            rows.append(max(use[i],first))
            mass.append(v*.5)
    idx = np.array(rows)
    require((fit&d.trial)[r.record[idx]].all(),'training isolation')
    return idx,np.asarray(mass)/np.mean(mass)

