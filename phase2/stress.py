"""Post hoc robustness diagnostic. Never used by select or evaluate."""
import numpy as np
import pandas as pd
import joblib
from .prepare import OUT,CACHE
from .signal import ROOT,filtered,reconstruct,extract


def score(bundle,x,user):
    models = bundle["models"]
    if "RF" in models:
        score = models["RF"].predict_proba(x)[:,1]
    else:
        p = bundle["profiles"][user]
        threshold = np.where(x[:,4]>=1.5,p.threshold(1),p.threshold(0))
        score = models["LR"].decision_function(x)+8*(-models["IF"].score_samples(x[:,:8])-threshold)
    return score.max()-bundle["threshold"]


def main():
    rows,batches = joblib.load(CACHE)
    b = batches["clock50",2]
    pred = pd.read_csv(OUT/"predictions.csv")
    records = []
    for fold in range(5):
        bundles = {run:joblib.load(OUT/"models"/f"{run}-{fold}.joblib") for run in ("RF","hybrid")}
        indices = np.flatnonzero((b.groups==fold)&~b.fall&~b.enroll)
        variants = []
        for i in indices:
            key = rows[i]["key"]
            # Keep original decision grid. Drop every fifth sample, keep receipt times.
            raw = [np.loadtxt(ROOT/"50Hz"/(key+"_"+s+".csv"),delimiter=",",skiprows=1)
                   for s in ("accel","gyro")]
            blocks = int(2*b.end[i])
            waves = []
            for stream in raw:
                keep = np.arange(len(stream))%5!=4
                waves.append(reconstruct(stream[keep],blocks)[0])
            variants.append(np.column_stack(waves))
        for run,bundle in bundles.items():
            spec = bundle["spec"]
            assert spec["features"]=="full" and spec["seconds"]==2
            ref = pred[pred.run==run].set_index("key")
            source = batches[spec["path"],2]
            for i,wave in zip(indices,variants):
                key,u = rows[i]["key"],rows[i]["user"]
                low = spec["path"]=="low25"
                y = filtered(wave) if low else wave
                end = (25*np.arange(4,len(wave)//25+1)+low)//(1+low)
                hz = 25 if low else 50
                x = extract(y[end[:,None]+np.arange(-2*hz,0)],hz)
                j = source.begin[i]
                base = score(bundle,source.x[j:j+source.count[i]],u)
                np.testing.assert_allclose(base,ref.loc[key,"margin"],atol=1e-6)
                reduced = score(bundle,x,u)
                records.append(dict(run=run,key=key,original=base,thinned=reduced,
                                    alarm=base>=0,thinned_alarm=reduced>=0))
    d = pd.DataFrame(records)
    d.to_csv(OUT/"density_stress.csv",index=False)
    print(d.groupby(["run","alarm","thinned_alarm"]).size())


if __name__=="__main__":
    main()

