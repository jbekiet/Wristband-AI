"""Freeze inner choices and packed-size checks before opening outer results."""
from .search import *
from phase5b.core import admissible,personal_shift
from .data import names


def shortlist(tag):
    r = dataset()
    d = r.d
    dev,test,cf = cases(d)[tag]
    cal,fit = dev&(d.fold==cf),dev&(d.fold!=cf)
    d.check(fit,cal,test)
    root = S/tag
    table = pd.concat([pd.read_csv(root/(part+'.csv')) for part in ['rf','expand','alt']])
    store(root/'screen.csv',table)
    specs = {**grid(),**json.loads((root/'expanded.json').read_text())}
    plan = get_plan(r,fit)
    picks,models,rejected = {},{},[]
    # Size of the final fit can exceed inner-fold estimates. Remove it before any scoring.
    for label in ['primary','f2','pauc',*FAMILIES,'RF16']:
        q = table if label in ['primary','f2','pauc'] else (
            table[(table.family=='RF')&(table.trees==16)] if label=='RF16' else table[table.family==label])
        while True:
            t = q[~q.model.isin(rejected)]
            key = select(t,label if label in ['f2','pauc'] else 'sens')
            variant,rule = key.split('_')
            if variant not in models:
                b = build(r,fit,plan,specs[variant])
                res = resource(b)
                if res['ram']>=8192 or res['storage']>=65536:
                    rejected.append(variant)
                    continue
                models[variant] = b
            picks[label] = key
            break
    rows = []
    for key in sorted(set(picks.values())):
        variant,rule = key.split('_')
        b = models[variant]
        ids = d.ids(cal&~d.y)
        scores,n = score(r,b,ids)
        ev = next(temporal(scores,n,[rule]))[1]
        threshold = cut(r,ids,cal,ev,n)
        f = root/'models'/(key+'.joblib')
        store(f,dict(**b,cut=threshold,rule=rule,config=specs[variant],protocol=digest('phase6/PROTOCOL.md')))
        for label in [k for k,v in picks.items() if v==key]:
            rows.append(dict(tag=tag,cell=label,choice=key,rep=b['rep'],family=b['family'],
                rule=rule,cut=threshold,file=str(f),sha256=digest(f),warnings=' | '.join(b['warnings']),**resource(b)))
    store(root/'selection.json',dict(picks=picks,rejected_size=rejected))
    store(root/'finalists.csv',pd.DataFrame(rows))
    mark(S,tag+'_locked')


def profiles(r,b,test):
    d = r.d
    ids = np.flatnonzero(test&r.allowed)
    scores,n = score(r,b,ids)
    ev = next(temporal(scores,n,[b['rule']]))[1]
    p,v = [np.maximum.reduceat(x,starts(n)) for x in (scores,ev)]
    ok = d.gates['wide50'][ids]&admissible(p,p)&(v<.35)
    shifts = {key:np.zeros(d.n) for key in 'GPR'}
    for u in np.unique(d.users[test]):
        z = p[ok&(d.users[ids]==u)]
        if len(z):
            shifts['P'][u] = personal_shift(z)
            median = np.median(z)
            shifts['R'][u] = .5*personal_shift(z+np.median(abs(z-median)))
    logs = d.m.iloc[ids][['user','key']].assign(raw=p,evidence=v,accepted=ok,
        personal=shifts['P'][d.users[ids]],robust=shifts['R'][d.users[ids]])
    return shifts,logs


def evaluate(tag):
    r = dataset()
    d = r.d
    dev,test,cf = cases(d)[tag]
    ids = d.ids(test)
    root = S/tag
    cfg = pd.read_csv(root/'finalists.csv')
    rows = []
    for key,t in cfg.groupby('choice'):
        b = joblib.load(t.file.iloc[0])
        require(names(b['rep'])==b['order'],'feature order')
        rules = 'G'
        if 'primary' in t.cell.values:
            shifts,log = profiles(r,b,test)
            store(root/'enrollment.csv',log)
            rules = 'GPR'
        s,n = score(r,b,ids)
        value = next(temporal(s,n,[b['rule']]))[1]
        store(root/'scores'/(key+'.bin'),(ids,n,s,value))
        for rule in rules:
            cutoffs = np.full(len(ids),b['cut'])-(shifts[rule][d.users[ids]] if rule!='G' else 0)
            require(cutoffs.min()>.35,'veto')
            out = outcome(s,value,n,cutoffs,b['rule'])
            for cell in (t.cell if rule=='G' else ['primary']):
                g = d.m.iloc[ids][['key','ds','fold','fall','component','user']]
                rows.append(g.assign(tag=tag,cell=cell,choice=key,policy=rule,cut=cutoffs,**out))
    store(root/'pred.csv',pd.concat(rows).rename_axis('id').reset_index())
    mark(S,tag+'_scored')


def main():
    with threadpool_limits(limits=1):
        tags = list(cases(dataset().d))
        for tag in tags:
            if not done(S,tag+'_locked'):
                shortlist(tag)
        for tag in tags:
            if not done(S,tag+'_scored'):
                evaluate(tag)
        for f in ['pred','screen','finalists']:
            store(S/(f+'.csv'),pd.concat([pd.read_csv(S/t/(f+'.csv')).assign(tag=t) for t in tags]))
        mark(S,'finalists')


if __name__=='__main__':
    main()

