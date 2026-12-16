"""Only inner-fold results enter model, threshold and profile choices."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from phase2.experiments import splits
from .core import data, population, resources, MODELS, POLICIES, OBJECTIVES, OUT,V2,Replay,QS


def baseline(o):
    # Reconstruct V2 RF selection from inner grid only, including its tie rule.
    grid = pd.read_csv(V2/"grid.csv")
    g = grid[(grid.outer==o)&(grid.family=="RF")]
    r = g.sort_values(["excess","sensitivity","fpr","storage","name","q"],
                     ascending=[True,False,True,True,True,True]).iloc[0]
    name = r["name"]
    assert name in ("RF_low25_2_full_4_none","RF_low25_2_full_6_none")
    return ("depth4" if "_4_" in name else "control"),float(r.q)


def evaluate_inner(args):
    b,o,j,parts = args
    training,cal,val = parts
    out = []
    for name,cfg in MODELS.items():
        model = population(b,training,cfg)
        r = Replay(b,model,cfg,cal,val)
        size = resources(model)["storage"]
        y = b.fall[r.valid]
        for q in QS:
            peaks = b.maxima(np.where(b.strict,r.scores,-np.inf))[r.valid]
            a = peaks>=np.quantile(r.peaks,q)
            out.append(dict(outer=o,inner=j,training=str(training),cal=cal,val=val,
                     model=name,q=q,policy="general",tp=a[y].sum(),fp=a[~y].sum(),
                     pos=y.sum(),neg=(~y).sum(),storage=size))
    return out


def rank(df,goal):
    d = df.groupby(["model","q","policy"],sort=False,as_index=False).agg(
        tp=("tp","sum"),fp=("fp","sum"),pos=("pos","sum"),neg=("neg","sum"),
        storage=("storage","max"))
    d["sensitivity"] = d.tp/d.pos
    d["fpr"] = d.fp/d.neg
    if goal=="sens90":
        d["violation"] = (.9-d.sensitivity).clip(lower=0)
        return d.sort_values(["violation","fpr","sensitivity","storage"],ascending=[1,1,0,1])
    d["violation"] = (d.fpr-(.05 if goal=="fp05" else .10)).clip(lower=0)
    return d.sort_values(["violation","sensitivity","fpr","storage"],ascending=[1,0,1,1])


def profile_inner(args):
    b,o,j,parts,choices = args
    training,cal,val = parts
    out = []
    for name in sorted(set(m for m,q in choices)):
        cfg = MODELS[name]
        model = population(b,training,cfg)
        r = Replay(b,model,cfg,cal,val)
        size = resources(model)["storage"]
        y = b.fall[r.valid]
        for m,q in sorted(set(choices)):
            if m!=name:
                continue
            for method,p in POLICIES.items():
                if method=="general":
                    continue
                margin = r.frozen(r.enroll_profiles(q,p))
                a = b.maxima(np.where(b.strict,margin,-np.inf))[r.valid]>=0
                out.append(dict(outer=o,inner=j,training=str(training),cal=cal,val=val,
                           model=name,q=q,policy=method,tp=a[y].sum(),fp=a[~y].sum(),
                           pos=y.sum(),neg=(~y).sum(),storage=size))
    return out


def choose_models(grid,o):
    choices = {"direct":baseline(o)}
    for goal in OBJECTIVES:
        best = rank(grid[grid.outer==o],goal).iloc[0]
        choices[goal] = (best.model,float(best.q))
    return choices


def locks(grid,profiles,o,choices):
    for goal,(m,q) in choices.items():
        for general,frame in [(True,grid),(False,profiles)]:
            d = frame[(frame.outer==o)&(frame.model==m)&(frame.q==q)]
            ordered = rank(d,goal)
            suffix = "general" if general else "personal"
            yield dict(outer=o,run=goal+"_"+suffix,**ordered.iloc[0].to_dict())
            if not general and goal=="direct":
                for kind in ("mean","median","percentile","context"):
                    row = ordered[ordered.policy.str.startswith(kind+"-")].iloc[0]
                    yield dict(outer=o,run=kind,**row.to_dict())


def main():
    OUT.mkdir(exist_ok=True)
    _,b = data()
    jobs = [(b,o,j,parts) for o in range(5) for j,parts in enumerate(splits(o))]
    with threadpool_limits(limits=1),ThreadPoolExecutor(5) as pool:
        grid = pd.DataFrame([r for rows in pool.map(evaluate_inner,jobs) for r in rows])
        grid.to_csv(OUT/"inner_rf.csv",index=False)
        choices = [choose_models(grid,o) for o in range(5)]
        second = [(*job,list(choices[job[1]].values())) for job in jobs]
        profiles = pd.DataFrame([r for rows in pool.map(profile_inner,second) for r in rows])
    profiles.to_csv(OUT/"inner_profiles.csv",index=False)
    locked = pd.DataFrame([r for o in range(5) for r in locks(grid,profiles,o,choices[o])])
    locked.to_csv(OUT/"locked.csv",index=False)
    print(len(grid),len(profiles),len(locked))


if __name__=="__main__":
    main()

