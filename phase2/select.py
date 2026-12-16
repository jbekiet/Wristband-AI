"""Run this stage before evaluation. Does not load V1 or V2 predictions."""
from concurrent.futures import ThreadPoolExecutor
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .prepare import CACHE, OUT
from .experiments import candidates,splits,Fold,QUANTILES,resources


def run_inner(args):
    outer,idx,parts,batches = args
    f = Fold(batches,*parts)
    records = []
    for s in candidates():
        if s.path=="legacy":
            continue
        b,scores,thresholds,bundle = f.predict(s)
        peaks = b.maxima(np.where(b.strict,scores,-np.inf))[f.valid]
        y = b.fall[f.valid]
        size = resources(s,bundle)["model_bytes"]
        for q,t in zip(QUANTILES,thresholds):
            alarms = peaks>=t
            records.append(dict(outer=outer,inner=idx,train=str(parts[0]),cal=parts[1],
                         validation=parts[2],family=s.family,name=s.name,q=q,threshold=t,
                         tp=int(alarms[y].sum()),fp=int(alarms[~y].sum()),pos=int(y.sum()),
                         neg=int((~y).sum()),storage=size))
    return records


def select(inner):
    agg = inner.groupby(["outer","family","name","q"],as_index=False).agg(
        tp=("tp","sum"),fp=("fp","sum"),pos=("pos","sum"),neg=("neg","sum"),
        storage=("storage","max"))
    agg["sensitivity"] = agg.tp/agg.pos
    agg["fpr"] = agg.fp/agg.neg
    agg["excess"] = (agg.fpr-.10).clip(lower=0)
    pick = agg.sort_values(["excess","sensitivity","fpr","storage","name","q"],
                           ascending=[True,False,True,True,True,True]).drop_duplicates(["outer","family"])
    return agg,pick


if __name__=="__main__":
    _,batches = joblib.load(CACHE)
    jobs = [(o,j,p,batches) for o in range(5) for j,p in enumerate(splits(o))]
    with threadpool_limits(limits=1), ThreadPoolExecutor(4) as executor:
        inner = pd.DataFrame([r for group in executor.map(run_inner,jobs) for r in group])
    agg,pick = select(inner)
    inner.to_csv(OUT/"inner.csv",index=False)
    agg.to_csv(OUT/"grid.csv",index=False)
    pick.to_csv(OUT/"locked.csv",index=False)
    print(pick.to_string(index=False))

