"""Nested selection, paired scoring, and audit logs. Never use endpoints for inference."""
from collections import defaultdict
import json
import joblib
import numpy as np
import pandas as pd
from phase5b.core import Inputs,Cell,balanced,global_cut,personal_shift,admissible
from phase5b.run import inner,choose,utility
from external4.frozen import require,digest
from .prepare import OUT,PRIOR,check
from .stream import gates,RATES,PATHS

MATCH = {'walk':['D01','A020','A022'],'stairs':['D03','A030','A033'],
         'clap':['D10','A002'],'sit':['D04','A013','A014']}


def candidates(d):
    offered = {}
    for i in np.flatnonzero(~d.trial):
        key = d.m.key[i]
        code = key.split('/')[0] if d.ds[i]=='W' else key.split('_')[2]
        for label,codes in MATCH.items():
            if code in codes:
                tag = (d.users[i],label)
                offered[tag] = min(offered.get(tag,(99,-1)),(codes.index(code),i))
    return {i:label for (_,label),(_,i) in offered.items()}


class Replay:
    def __init__(self,d,rate):
        self.d,self.rate = d,rate
        with np.load(OUT/(rate+'.npz')) as data:
            self.single,self.rolling,self.n = (data[k] for k in ['x','rolling','n'])
        self.start = self.n.cumsum()-self.n
        self.record = np.repeat(np.arange(len(self.n)),self.n)
        self.tick = np.arange(len(self.single))-self.start[self.record]
        self.initial = self.tick==0
        self.offered = candidates(d)
        self.allowed = np.isin(np.arange(len(self.n)),list(self.offered))

    def peak(self,x):
        return np.maximum.reduceat(x,self.start)

    def scores(self,model,pool,mask):
        ids = mask[self.record]
        z = np.full(len(ids),-1.)
        x = self.single if pool=='peak' else self.rolling
        z[ids] = model.predict_proba(x[ids])[:,1]
        return z

    def evidence(self,s,path):
        trigger = gates(self.single,path)
        first = np.where(trigger,s,-1.)
        out = first
        if path=='confirm':
            out = np.minimum(first,np.r_[-1.,first[:-1]])
            out[self.initial] = -1
        return trigger,first,out

    def shifts(self,s,test,pool,logs):
        d = self.d
        shift = np.zeros(d.n)
        top = self.peak(s)
        eligible = test & self.allowed & d.gates[self.rate] & admissible(top,top)
        for u in np.unique(d.users[test]):
            group = d.users==u
            a = group & eligible
            shift[u] = personal_shift(top[a])
            for i in np.flatnonzero(group & self.allowed):
                logs.append(dict(fold=d.fold[i],rate=self.rate,pool=pool,user=d.m.user[i],
                    key=d.m.key[i],category=self.offered[i],physical_ok=d.gates[self.rate][i],
                    score=top[i],accepted=eligible[i],shift=shift[u]))
        return shift[d.users]


def margin(value,cut):
    return np.where(value<0,-2.,value-cut)


def calibrate(r,s,path,cal):
    d = r.d
    ids = d.ids(cal & ~d.y)
    peaks = r.peak(r.evidence(s,path)[2])
    return global_cut(peaks[ids],balanced(d.m.iloc[ids],False))


def pool_paths():
    yield 'peak',PATHS[:1]
    yield 'top3',PATHS[1:]


def select(d,replays,k,dev,final_cal,test):
    values = defaultdict(list)
    for fit,cal,val in inner(d,dev,final_cal):
        d.check(fit,cal,val,test,dev&(d.fold==final_cal))
        for rate,r in replays.items():
            for pool,paths in pool_paths():
                model,_,_ = Cell(d,rate,pool,'physical').train(fit)
                s = r.scores(model,pool,(cal|val)&d.trial)
                ids = d.ids(val)
                for path in paths:
                    cut = calibrate(r,s,path,cal)
                    v = r.peak(r.evidence(s,path)[2])[ids]
                    values[rate+'-'+path].append((ids,margin(v,cut)))
    rows = []
    for cell,pairs in values.items():
        ids,m = map(np.concatenate,zip(*pairs))
        sens,fpr,auc = utility(d,ids,m)
        rows.append(dict(cell=cell,sens=sens,fpr=fpr,auc=auc))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/f'inner_{k}.csv',index=False)
    return choose(frame)


def decisions(r,s,path,test,cut,rule,selected):
    d = r.d
    ids = d.ids(test)
    trigger,first,evidence = r.evidence(s,path)
    high = evidence>=cut[r.record]
    edge = high & (r.initial | ~np.r_[False,high[:-1]])
    count = np.add.reduceat(edge.astype(int),r.start)
    x = d.m.iloc[ids][['user','key','fold','ds','component','fall']].copy()
    value = r.peak(evidence)[ids]
    x = x.assign(cell=r.rate+'-'+path,rule=rule,selected=selected,cut=cut[ids],
                 triggered=r.peak(trigger)[ids],eligible=r.peak(evidence)[ids]>=0,
                 shadow=r.peak(s)[ids]>=cut[ids],passed=r.peak(first)[ids]>=cut[ids],
                 margin=margin(value,cut[ids]),alarm=count[ids]>0,episodes=count[ids],
                 ticks=r.n[ids],active=np.add.reduceat(trigger.astype(int),r.start)[ids])
    require((x.alarm==(x.margin>=0)).all(),'edge consistency')
    # Store all hops above threshold, including sustained alerts. Annotations joined later.
    rec = r.record
    at = np.flatnonzero(high & (test&d.trial)[rec])
    marks = pd.DataFrame(dict(id=rec[at],seconds=2+.5*r.tick[at],edge=edge[at],rule=rule,
                              cell=r.rate+'-'+path))
    return x,marks


def main():
    check()
    d = Inputs()
    replays = {k:Replay(d,k) for k in RATES}
    outputs,marks,profiles,config = [],[],[],[]
    for k in range(5):
        test = d.fold==k
        dev = ~test
        cf = (k+1)%5
        fit,cal = dev&(d.fold!=cf),d.fold==cf
        d.check(fit,cal,test)
        winner = select(d,replays,k,dev,cf,test)
        (OUT/f'choice_{k}.json').write_text(json.dumps(dict(cell=winner,fold=k)))
        for rate,r in replays.items():
            for pool,paths in pool_paths():
                p = PRIOR/'models'/f'pool_{k}_{rate}-{pool}-physical.joblib'
                rf = joblib.load(p)['model']
                nodes = sum(t.tree_.node_count for t in rf.estimators_)
                train_check = Cell(d,rate,pool,'physical').train(fit)[0]
                for old,new in zip(rf.estimators_,train_check.estimators_,strict=True):
                    for attr in ['threshold','feature','value','children_left','children_right']:
                        np.testing.assert_array_equal(getattr(old.tree_,attr),getattr(new.tree_,attr))
                z = r.scores(rf,pool,cal&d.trial&~d.y)
                cuts = {path:calibrate(r,z,path,cal) for path in paths}
                e = r.scores(rf,pool,test&r.allowed)
                delta = r.shifts(e,test,pool,profiles)
                s = r.scores(rf,pool,test&d.trial)
                for path in paths:
                    cell = rate+'-'+path
                    cut = cuts[path]
                    config.append(dict(fold=k,cell=cell,model=str(p),sha256=digest(p),cut=cut,
                                       selected=cell==winner,nodes=nodes,bytes=512+12*nodes))
                    for rule in 'GP':
                        t = np.full(len(d.m),cut)-(delta if rule=='P' else 0)
                        require(t.min()>.35,'alarm veto')
                        x,m = decisions(r,s,path,test,t,rule,cell==winner)
                        outputs.append(x)
                        marks.append(m)
        print('completed fold',k,flush=True)
    pd.concat(outputs).rename_axis('id').to_csv(OUT/'predictions.csv')
    pd.concat(marks).to_csv(OUT/'positive_hops.csv',index=False)
    pd.DataFrame(profiles).to_csv(OUT/'enrollment.csv',index=False)
    pd.DataFrame(config).to_csv(OUT/'config.csv',index=False)


if __name__=='__main__':
    main()

