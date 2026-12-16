"""Nested development with the Phase 5C fold, decision and enrollment contracts."""
import json
from collections import defaultdict
import joblib
import numpy as np
import pandas as pd
from phase5b.core import Inputs,admissible
from phase5b.run import inner,utility
from phase5c.run import calibrate,decisions,margin
from external4.frozen import require,digest
from .features import OUT,check
from .train import Bags,Events

PATHS = ['single','confirm']


def choose(table):
    ok = table[table.fpr<=.05]
    cols = ['low','sens','auc','cell']
    if len(ok):
        return ok.sort_values(cols,ascending=[False,False,False,True]).iloc[0].cell
    return table.sort_values(['fpr',*cols],ascending=[True,False,False,False,True]).iloc[0].cell


def select(r,k,audits):
    d = r.d
    values = defaultdict(list)
    cf = (k+1)%5
    for stage,(fit,cal,val) in enumerate(inner(d,d.fold!=k,cf)):
        d.check(fit,cal,val,d.fold==cf,d.fold==k)
        bags = Bags(r,fit)
        low = r.bounds(fit)[0]
        log = []
        ids = d.ids(val)
        for name,kind,model in bags.models(log):
            s = r.infer(model,kind,d.trial & (val | (cal&~d.y)))
            for path in PATHS:
                cut = calibrate(r,s,path,cal)
                v = margin(r.peak(r.evidence(s,path)[2])[ids],cut)
                values[name+'-'+path].append((ids,v,r.intensity[ids]<=low))
        audits.append(pd.DataFrame(log).assign(outer=k,stage=stage))
    rows = []
    for cell,parts in values.items():
        ids,v,low = map(np.concatenate,zip(*parts))
        sens,fpr,auc = utility(d,ids,v)
        y = d.y[ids]
        ls = [(v[y & low & (d.ds[ids]==ds)]>=0).mean() for ds in 'WF']
        require(np.isfinite(ls).all(),'low stratum')
        rows.append(dict(cell=cell,low=np.mean(ls),sens=sens,fpr=fpr,auc=auc))
    table = pd.DataFrame(rows)
    table.to_csv(OUT/f'inner_{k}.csv',index=False)
    winner = choose(table)
    (OUT/f'choice_{k}.json').write_text(json.dumps(dict(fold=k,cell=winner)))
    return winner


def strata(r,fit,test,model):
    d = r.d
    ids = d.ids(test)
    bounds = r.bounds(fit)
    s = r.infer(model,'physical',(fit|test)&r.allowed)
    peaks = r.peak(s)
    ok = r.allowed & d.gates[r.rate] & admissible(peaks,peaks)
    u = np.full(d.n,np.nan)
    for j in np.unique(d.users[ok]):
        u[j] = np.median(r.spin[ok & (d.users==j)])
    threshold = np.nanmedian(u[np.unique(d.users[fit])])
    require(np.isfinite(threshold),'wearer cut')
    move = u[d.users[ids]]
    out = d.m.iloc[ids][['fold','user','key','ds','fall']].copy()
    out['motion'] = np.select([~np.isfinite(move),move<=threshold],['unknown','lower'],'higher')
    out['gyro'],out['gyro_cut'] = move,threshold
    out['peak'],out['lower'],out['upper'] = r.intensity[ids],*bounds
    out['impact'] = np.where(d.y[ids],np.array(['low','medium','high'])[np.searchsorted(bounds,r.intensity[ids])],'normal')
    return out


def main():
    check()
    d = Inputs()
    r = Events(d)
    folder = OUT/'models'
    folder.mkdir(exist_ok=True)
    predictions,profiles,marks,audits,config,groups = [],[],[],[],[],[]
    for k in range(5):
        test,cal = d.fold==k,d.fold==(k+1)%5
        fit = ~(test|cal)
        d.check(fit,cal,test)
        winner = select(r,k,audits)
        bags = Bags(r,fit)
        log = []
        for name,kind,rf in bags.models(log):
            if name=='physical':
                groups.append(strata(r,fit,test,rf))
            scores = r.infer(rf,kind,cal&d.trial&~d.y)
            cuts = {p:calibrate(r,scores,p,cal) for p in PATHS}
            e = r.infer(rf,kind,test&r.allowed)
            shift = r.shifts(e,test,name,profiles)
            s = r.infer(rf,kind,test&d.trial)
            nodes = sum(t.tree_.node_count for t in rf.estimators_)
            m = r.x[kind][(test&d.trial)[r.record]]
            work = sum(np.diff(t.decision_path(m).indptr)-1 for t in rf.estimators_)
            for path in PATHS:
                cell = name+'-'+path
                selected = cell==winner
                cut = cuts[path]
                file = folder/f'{k}_{cell}.joblib'
                joblib.dump(dict(model=rf,kind=kind,confirm=path=='confirm',cut=cut,
                                  protocol=digest('phase5d/PROTOCOL.md')),file)
                config.append(dict(fold=k,cell=cell,selected=selected,cut=cut,nodes=nodes,
                                  storage=nodes*12+512,features=rf.n_features_in_,hops=len(m),
                                  total_checks=work.sum(),max_checks=work.max(),model=str(file),sha256=digest(file)))
                for rule in 'GP':
                    t = np.full(len(d.m),cut)-(shift if rule=='P' else 0)
                    require(t.min()>.35,'enrollment veto')
                    x,h = decisions(r,s,path,test,t,rule,selected)
                    x['cell'],h['cell'] = cell,cell
                    predictions.append(x)
                    marks.append(h)
        audits.append(pd.DataFrame(log).assign(outer=k,stage=3))
        print('completed outer fold',k,flush=True)
    pd.concat(groups).rename_axis('id').to_csv(OUT/'strata.csv')
    pd.concat(predictions).rename_axis('id').to_csv(OUT/'predictions.csv')
    pd.concat(marks).to_csv(OUT/'positive_hops.csv',index=False)
    pd.concat(audits).to_csv(OUT/'mining.csv',index=False)
    pd.DataFrame(config).to_csv(OUT/'config.csv',index=False)
    pd.DataFrame(profiles).rename(columns={'pool':'variant'}).to_csv(OUT/'enrollment.csv',index=False)


if __name__=='__main__':
    main()

