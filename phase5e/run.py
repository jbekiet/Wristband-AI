"""Restartable score-cached search. Use -m phase5e.run at the project root."""
from .base import *
from .temporal import RULES,starts,outcome,temporal
from phase5d.train import Events,Bags
from phase5b.run import inner

FAMILIES = ['physical','sequence','soft','weighted']
STEPS = [500,250,100]


def score_cache(d,r,fit,tag,k=None):
    path = E/'scores'/f'{tag}.bin'
    if path.exists():
        return joblib.load(path,mmap_mode='r')
    if k is None:
        models = {name:model for name,kind,model in Bags(r,fit).models([]) if name in FAMILIES}
    else:
        models = {name:joblib.load(D/'models'/f'{k}_{name}-single.joblib')['model'] for name in FAMILIES}
    pack = {}
    for step in STEPS:
        z = joblib.load(E/f'{step}.bin',mmap_mode='r')
        n = z['n']
        ids = np.flatnonzero(d.trial&~fit)
        take = np.repeat(d.trial&~fit,n)
        for name,m in models.items():
            x = z['soft' if name=='soft' else 'sequence']
            s = m.predict_proba(x[take,:m.n_features_in_])[:,1]
            pack[step,name] = (ids,n[ids],s,sum(t.tree_.node_count for t in m.estimators_)*12+512)
    store(path,pack)
    mark(E,'scores_'+tag)
    return pack


def peaks(d,r,fit,tag,outer=None):
    file = E/'peaks'/f'{tag}.bin'
    if file.exists():
        return joblib.load(file)
    t = {}
    for (step,name),(ids,n,s,size) in score_cache(d,r,fit,tag,outer).items():
        for rule,v in temporal(s,n):
            p = np.full(len(d.m),np.nan)
            p[ids] = np.maximum.reduceat(v,starts(n))
            t[f'{name}_{step}_{rule}'] = (p,size)
    store(file,t)
    mark(E,'evidence_'+tag)
    return t


def screen(d,r,k):
    import collections
    values = collections.defaultdict(list)
    for fit,cal,val in inner(d,d.fold!=k,(k+1)%5):
        d.check(fit,cal,val,d.fold==k,d.fold==(k+1)%5)
        idx = d.ids(val)
        for key,(p,size) in peaks(d,r,fit,'in'+str(d.fold[fit][0])).items():
            cut = cutoff(d,cal,p)
            values[key].append((idx,p[idx]-cut,size))
    rows = []
    for key,items in values.items():
        ids = np.concatenate([u[0] for u in items])
        m = np.concatenate([u[1] for u in items])
        name,step,rule = key.split('_')
        rows.append(dict(id=key,family=name,step=int(step),rule=rule,storage=max(u[2] for u in items),
                         ram=5760,**summary(d.y[ids],m)))
    return pd.DataFrame(rows)


def main():
    prepare()
    d = Inputs()
    r = Events(d)
    for k in range(5):
        tag = 'outer'+str(k)
        if done(E,tag):
            continue
        table = screen(d,r,k)
        store(E/f'inner{k}.csv',table)
        picks = {'selected':select(table)}
        for col in ['family','rule','step']:
            for v,g in table.groupby(col):
                picks[col+'_'+str(v)] = select(g)
        # Hold the RMS classifier fixed to isolate temporal rule and stride effects.
        for rule in RULES:
            for step in STEPS:
                picks[f'soft_{step}_{rule}'] = f'soft_{step}_{rule}'
        store(E/f'choices{k}.json',picks)
        test,cal = d.fold==k,d.fold==(k+1)%5
        fit = ~(cal|test)
        d.check(fit,cal,test)
        packs = score_cache(d,r,fit,tag,k)
        rows = []
        for (step,name),(ids,n,s,size) in packs.items():
            rules = [u for u in RULES if f'{name}_{step}_{u}' in picks.values()]
            if not rules:
                continue
            for rule,v in temporal(s,n,rules):
                key = f'{name}_{step}_{rule}'
                p = np.full(len(d.m),np.nan)
                p[ids] = np.maximum.reduceat(v,starts(n))
                cut = cutoff(d,cal,p)
                out = outcome(s,v,n,np.full(len(n),cut),rule,step)
                use = test[ids]
                g = d.m.iloc[ids[use]][['key','fold','user','ds','component','fall']].copy()
                for label,choice in picks.items():
                    if choice==key:
                        rows.append(g.assign(cell=label,choice=key,cut=cut,storage=size,
                            **{f:a[use] for f,a in out.items()}))
        store(E/f'pred{k}.csv',pd.concat(rows).rename_axis('id').reset_index())
        mark(E,tag)
    t = pd.concat([pd.read_csv(E/f'pred{k}.csv') for k in range(5)])
    store(E/'predictions.csv',t)
    low = pd.read_csv(D/'strata.csv').set_index('key').impact.eq('low')
    results = []
    for cell,g in t.groupby('cell'):
        require(g.key.is_unique and len(g)==2884,'coverage')
        a = g[g.fall]
        b = g[~g.fall]
        results.append(dict(cell=cell,crossings=a.crossing.sum(),confirmed=a.alarm.sum(),
            rejected=(a.crossing&~a.alarm).sum(),extra=(~a.crossing&a.alarm).sum(),
            false_trials=b.alarm.sum(),false_episodes=b.episodes.sum(),
            low=a.alarm[low.loc[a.key].to_numpy()].mean(),**summary(g.fall.to_numpy(),g.margin.to_numpy())))
    store(E/'summary.csv',pd.DataFrame(results))
    mark(E,'complete')


if __name__=='__main__':
    main()

