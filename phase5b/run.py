"""Nested selection. Only source training and calibration data enter fitting."""
from itertools import product
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import ExtraTreesClassifier
from external4.frozen import require,digest
from .core import Inputs,Cell,balanced
from .audit_w import OUT
from .prepare import lock


def experiments(d):
    for k in range(5):
        yield 'pool',k,d.fold!=k,d.fold==k,(k+1)%5
    for ds in 'WF':
        yield ds+'out',-1,d.ds!=ds,d.ds==ds,0


def inner(d,dev,cal):
    avail = sorted(set(d.fold[dev])-{cal})
    for i,val in enumerate(avail):
        c = avail[(i+1)%len(avail)]
        rest = dev & (d.fold!=cal)
        yield rest & (d.fold!=val) & (d.fold!=c),rest & (d.fold==c),rest & (d.fold==val)


def utility(d,ids,margin):
    rows = []
    for ds in np.unique(d.ds[ids]):
        sel = d.ds[ids]==ds
        y,s = d.y[ids][sel],margin[sel]
        rows.append([(s[y]>=0).mean(),(s[~y]>=0).mean(),roc_auc_score(y,s)])
    return np.mean(rows,axis=0)


def arch(cell,rule):
    return ('P' if cell.rel else 'G')+rule


def choose(table):
    ok = table[table.fpr<=.05]
    order = ['sens','auc','cell']
    if ok.empty:
        return table.sort_values(['fpr']+order,ascending=[True,False,False,True]).iloc[0].cell
    return ok.sort_values(order,ascending=[False,False,True]).iloc[0].cell


def selection(d,cells,splits,info):
    rows = []
    for cell in cells:
        values = []
        for fit,cal,val in splits:
            rf,_,_ = cell.train(fit)
            cut = cell.calibrate(rf,cal)
            ids,s,delta,*_ = cell.predict(rf,cut,val)
            values.append((ids,s-cut,delta))
        ids,margins,delta = [np.concatenate(v) for v in zip(*values)]
        for rule in 'GP':
            sens,fpr,auc = utility(d,ids,margins+(delta if rule=='P' else 0))
            rows.append(dict(**info,cell=cell.key+'-'+rule,architecture=arch(cell,rule),
                             sens=sens,fpr=fpr,auc=auc))
    table = pd.DataFrame(rows)
    winners = {name:choose(g) for name,g in table.groupby('architecture')}
    winners['all'] = choose(table)
    return table,winners


def probe(cell,rf,fit,test,med,profile):
    d = cell.d
    rows = []
    for fall in (False,True):
        a,b = [d.ids(mask & (d.y==fall)) for mask in (fit,test)]
        train = cell.vector(a,med)
        valid = cell.vector(b,profile)
        clf = ExtraTreesClassifier(n_estimators=100,max_depth=8,min_samples_leaf=5,random_state=505)
        clf.fit(train,d.ds[a]=='F',sample_weight=balanced(d.m.iloc[a],False))
        est = clf.predict_proba(valid)[:,1]
        rows.append(dict(cell=cell.key,fall=fall,fold=d.fold[b[0]],
            auc=roc_auc_score(d.ds[b]=='F',est,sample_weight=balanced(d.m.iloc[b],False))))
    return rows


def main():
    lock()
    d = Inputs()
    cells = [Cell(d,*v) for v in product(['low25','wide50'],['peak','top3'],
                                          ['physical','shape','relative'])]
    folder = OUT/'models'
    folder.mkdir(exist_ok=True)
    predictions,probes,logs,sizes,partitions = [],[],[],[],[]
    for scenario,k,dev,test,cf in experiments(d):
        info = dict(scenario=scenario,outer=k)
        tag = f'{scenario}_{k}'
        cal,fit = dev & (d.fold==cf),dev & (d.fold!=cf)
        d.check(fit,cal,test)
        splits = list(inner(d,dev,cf))
        for j,parts in enumerate([*splits,(fit,cal,test)]):
            if j<len(splits):
                d.check(*parts,cal,test)
            for role,mask in zip(['fit','cal','score'],parts):
                for u in np.unique(d.m.user[mask]):
                    partitions.append(dict(**info,stage=j if j<len(splits) else 'final',role=role,user=u))
        table,winners = selection(d,cells,splits,info)
        table.to_csv(OUT/(tag+'_inner.csv'),index=False)
        (OUT/(tag+'_choices.json')).write_text(json.dumps(winners,indent=2))
        for cell in cells:
            rf,med,training = cell.train(fit)
            cut = cell.calibrate(rf,cal)
            model_path = folder/(tag+'_'+cell.key+'.joblib')
            joblib.dump(dict(model=rf,cut=cut,features=cell.key,
                protocol=digest('phase5b/PROTOCOL.md'),choices=winners),model_path)
            nodes = sum(t.tree_.node_count for t in rf.estimators_)
            # 6 float32 channels, per-section delays, two norm arrays, two 40-feature
            # scratch vectors, top-3, enrollment summaries (11), and control/stack allowance.
            n = 50 if cell.key.startswith('low25') else 100
            ram = 4*(6*n+2*5*6+2*n+80+3*40+11*20+20+11)+1024
            storage = 12*nodes+512
            require(storage<=65536 and ram<=8192,'embedded estimate')
            sizes.append(dict(**info,cell=cell.key,nodes=nodes,storage=storage,ram=ram,
                              cut=cut,sha256=digest(model_path)))
            ids,s,delta,profile,idx,accepted = cell.predict(rf,cut,test)
            for u in np.unique(d.users[test]):
                take = d.users[idx]==u
                logs.append(dict(**info,cell=cell.key,user=d.m.user.iloc[np.flatnonzero(d.users==u)[0]],
                    offered=int(((d.users==u)&~d.trial).sum()),accepted=int(take.sum()),
                    peak=accepted[take].max() if take.any() else np.nan,
                    shift=delta[d.users[ids]==u][0],keys='|'.join(d.m.key.iloc[idx[take]])))
            if scenario=='pool':
                probes.extend(probe(cell,rf,fit,test,med,profile))
            for rule in 'GP':
                name = cell.key+'-'+rule
                a = arch(cell,rule)
                pred = d.m.iloc[ids][['ds','key','component','user','fall']].copy()
                pred = pred.assign(**info,cell=name,architecture=a,score=s,
                    cut=cut-(delta if rule=='P' else 0),chosen=name==winners[a],
                    primary=name==winners['all'])
                pred['margin'] = pred.score-pred.cut
                predictions.append(pred)
        print('completed',tag,flush=True)
    pd.concat(predictions).to_csv(OUT/'predictions.csv',index=False)
    for name,rows in [('identity',probes),('profiles',logs),('resources',sizes),('partitions',partitions)]:
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)


if __name__=='__main__':
    main()

