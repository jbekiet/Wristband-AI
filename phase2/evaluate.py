"""Outer replay of locked choices plus fixed, untuned controls."""
from dataclasses import asdict
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from .experiments import Fold, candidates, resources, QUANTILES
from .prepare import CACHE,OUT


def results(rows,b,scores,threshold,valid):
    margin = scores-threshold
    strict = b.maxima(np.where(b.strict,margin,-np.inf))
    late = b.maxima(np.where(b.late,margin,-np.inf))
    any_time = b.maxima(margin)
    detected = (margin>=0) & b.strict
    first = np.minimum.reduceat(np.where(detected,b.t,np.inf),b.begin)
    for i in np.flatnonzero(valid):
        r = rows[i]
        yield dict(key=r["key"],user=r["user"],activity=r["activity"],fall=r["fall"],
                  cohort="older" if r["user"]>=21 else "younger",
                  rate="below45" if min(r["accel_hz"],r["gyro_hz"])<45 else "45plus",
                  margin=strict[i],alarm=strict[i]>=0,extended=late[i]>=0,
                  anywhere=any_time[i]>=0,
                  latency=first[i]-r["start"] if r["fall"] and strict[i]>=0 else np.nan)


def main():
    rows,batches = joblib.load(CACHE)
    specs = {s.name:s for s in candidates()}
    locked = pd.read_csv(OUT/"locked.csv")
    out,settings,profiles = [],[],[]
    (OUT/"models").mkdir(exist_ok=True)
    for k in range(5):
        cal = (k+1)%5
        train = [i for i in range(5) if i not in (cal,k)]
        f = Fold(batches,train,cal,k)
        runs = [(r.family,specs[r.name],r.q) for r in locked[locked.outer==k].itertuples()]
        assert len(runs)==5
        for s in specs.values():
            if s.path=="legacy" and s.family!="LR":
                label = "V1-"+s.family
            elif s.param in (.1,64):
                label = "fixed-"+s.name
            else:
                continue
            runs.append((label,s,.90))
        for label,s,q in runs:
            b,scores,ts,bundle = f.predict(s)
            threshold = ts[QUANTILES.index(q)]
            if not label.startswith(("fixed","V1")):
                joblib.dump(dict(spec=asdict(s),threshold=threshold,**bundle),
                            OUT/"models"/f"{label}-{k}.joblib",compress=3)
            settings.append(dict(run=label,fold=k,training=str(train),calibration=cal,
                                 name=s.name,q=q,threshold=threshold,**resources(s,bundle)))
            for u,p in bundle["profiles"].items():
                profiles.append(dict(run=label,fold=k,user=u,method=p.method,baseline=p.baseline,
                                    quiet=p.threshold(0),active=p.threshold(1),
                                    accepted=sum(map(len,p.history))))
            out.extend(dict(run=label,fold=k,**r) for r in results(rows,b,scores,threshold,f.valid))
    pred = pd.DataFrame(out)
    assert not pred.duplicated(["run","key"]).any()
    assert (pred.groupby("run").size()==752).all()
    v1 = pd.read_csv("results/predictions.csv").set_index("key")
    for label,column in [("V1-IF","generalized"),("V1-personal","personalized")]:
        replay = pred[pred.run==label].set_index("key").loc[v1.index]
        assert (replay.alarm==v1[column]).all(),label
    pred.to_csv(OUT/"predictions.csv",index=False)
    pd.DataFrame(settings).to_csv(OUT/"settings.csv",index=False)
    pd.DataFrame(profiles).to_csv(OUT/"profiles.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

