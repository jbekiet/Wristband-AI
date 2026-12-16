"""Read the inner locks before accessing any outer predictions."""
from copy import deepcopy
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from phase2.evaluate import results
from phase2.prepare import CACHE
from .core import V2,OUT,MODELS,POLICIES,Replay,population,resources


def hybrid_replay(o,batches,rows,cal,val):
    bundle = joblib.load(V2/"models"/f"hybrid-{o}.joblib")
    spec = bundle["spec"]
    b = batches[spec["path"],2]
    mask = (cal|val)[b.idx]
    lin = np.zeros(len(b.t))
    iso = np.zeros_like(lin)
    lin[mask] = bundle["models"]["LR"].decision_function(b.x[mask])
    iso[mask] = -bundle["models"]["IF"].score_samples(b.x[mask,:8])
    base = bundle["baseline"]
    cuts = np.full((32,2),base)
    for u,p in bundle["profiles"].items():
        cuts[u] = [p.threshold(0),p.threshold(1)]
    personal = cuts[b.user[b.idx],(b.x[:,4]>=1.5).astype(int)]
    rules = {"hyb_LR":lin,"hyb_global":lin+8*(iso-base),
             "hyb_personal":lin+8*(iso-personal)}
    settings = pd.read_csv(V2/"settings.csv")
    q = settings[(settings.fold==o)&(settings.run=="hybrid")].q.item()
    for label,s in rules.items():
        t = np.quantile(b.maxima(s)[cal],q)
        for rec in results(rows,b,s,t,val):
            yield dict(run=label,fold=o,**rec)


def main():
    locks = pd.read_csv(OUT/"locked.csv")
    rows,batches = joblib.load(CACHE)
    b = batches["low25",2]
    prev = pd.read_csv(V2/"predictions.csv")
    settings,profiles,preds,sequences,events = [],[],[],[],[]
    models = OUT/"models"
    models.mkdir(exist_ok=True)
    for o in range(5):
        cal = (o+1)%5
        training = [i for i in range(5) if i not in (cal,o)]
        selection = locks[locks.outer==o]
        key = selection[selection.run=="direct_general"].model.item()
        reference = joblib.load(V2/"models"/f"RF-{o}.joblib")
        for name,cfg in MODELS.items():
            # Direct comparison really uses the archived V2 fitted weights.
            model = reference["models"]["RF"] if name==key else population(b,training,cfg)
            assert model.max_depth==cfg.depth and model.n_estimators==cfg.trees
            r = Replay(b,model,cfg,cal,o)
            sizes = resources(model)
            runs = [(row.run,row.policy,row.q) for row in selection[selection.model==name].itertuples()]
            if runs:
                joblib.dump(model,models/f"fold{o}-{name}.joblib",compress=3)
            runs.append(("control_"+name,"general",.925))
            for label,policy,q in runs:
                p = r.enroll_profiles(q,POLICIES[policy])
                base = next(iter(p.values())).base
                if label=="direct_general":
                    np.testing.assert_allclose(base,reference["threshold"],atol=1e-10)
                settings.append(dict(fold=o,run=label,model=name,policy=policy,q=q,
                                     base=base,train=str(training),cal=cal,**sizes))
                if policy!="general":
                    for u,profile in p.items():
                        profiles.append(dict(fold=o,run=label,user=u,policy=policy,base=base,
                              quiet=profile.cut(0),active=profile.cut(1),accepted=profile.accepted,
                              center0=profile.reference[0],center1=profile.reference[1]))
                margin = r.frozen(p)
                preds.extend(dict(run=label,fold=o,**d) for d in results(rows,b,margin,0,r.valid))
                if label in ("direct_personal","fp05_personal"):
                    for seed in range(20):
                        sim = label.replace("_personal","_seq")
                        margin,log = r.sequential(deepcopy(p),seed)
                        recs = [dict(run=sim,fold=o,**d) for d in results(rows,b,margin,0,r.valid)]
                        if seed==0:
                            preds.extend(recs)
                        sequences.extend(dict(seed=seed,**d) for d in recs)
                        events.extend(dict(run=sim,seed=seed,key=rows[v["trial"]]["key"],**v) for v in log)
        preds.extend(hybrid_replay(o,batches,rows,r.cal,r.valid))
    d = pd.DataFrame(preds)
    assert not d.duplicated(["run","key"]).any() and (d.groupby("run").size()==752).all()
    for run,old in [("direct_general","RF"),("hyb_personal","hybrid")]:
        ref = prev[prev.run==old].set_index("key")
        replay = d[d.run==run].set_index("key").loc[ref.index]
        assert (replay.alarm==ref.alarm).all()
        np.testing.assert_allclose(replay.margin,ref.margin,atol=1e-7)
    for file,table in [("predictions",d),("settings",settings),("profiles",profiles),
                       ("sequential",sequences),("feedback",events)]:
        pd.DataFrame(table).to_csv(OUT/(file+".csv"),index=False)
    print(d.shape,"V2 RF and hybrid decisions reproduced")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

