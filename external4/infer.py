"""Label-blind execution. Only locked model files and blind inputs are needed."""
import csv,json
import numpy as np
from .frozen import OUT,FOLDS,RUNS,TIMES,require,forests,locked,fresh,digest


def inputs():
    bundles=[]
    for name,n in [("enroll",89),("test",2132)]:
        with np.load(OUT/(name+".npz"),allow_pickle=False) as d:
            require(set(d.files)=={"x","token","wearer"},"Unexpected input")
            x,token,u=d["x"],d["token"],d["wearer"]
            require(x.shape==(n,37,20) and x.dtype==np.float32 and np.isfinite(x).all(),"Input data")
            require(len(set(token))==len(token)==len(u)==n and len(set(u))==13,"IDs")
            bundles.append((x,token,u))
    require(set(bundles[0][2])==set(bundles[1][2]) and not set(bundles[0][1])&set(bundles[1][1]),"Overlap")
    return bundles


def score(model,x):
    result=model.predict_proba(x.reshape(-1,20))[:,1].reshape(x.shape[:2])
    require(np.isfinite(result).all() and result.min()>=0 and result.max()<=1,"Invalid RF output")
    return result


def enrollment(fold,model,inputs):
    x,token,users=inputs
    profiles={u:fresh(fold) for u in set(users)}
    rows=[]
    for t,u,v,g in zip(token,users,score(model,x),x[:,:,4]):
        p=profiles[u]
        suspect=bool((v>=p.base).any() or (p.predict(v,g)>=0).any())
        accepted=p.commit(v,g,verified=True,firmware=False,suspected=suspect,pending=False)
        rows.append(dict(fold=fold,token=t,wearer=u,peak=max(v),suspected=suspect,accepted=accepted))
    return profiles,rows


def decisions(fold,models,profiles,x,users):
    from .frozen import FIXED
    rule=FIXED[fold]
    prob=score(models[0],x)
    personal=np.stack([profiles[u].predict(v,g) for u,v,g in zip(users,prob,x[:,:,4])])
    return (prob-rule["base"],score(models[1],x)-rule["deep"],personal)


def summarize(m):
    mask=m>=0
    band=(TIMES>=7.5)&(TIMES<=12.5)
    return dict(margin=float(m.max()),alarm=int(mask.any()),central=int(mask[band].any()),
                episodes=int(mask[0])+int((mask[1:]&~mask[:-1]).sum()))


def write(name,rows):
    with (OUT/name).open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def snapshot(per_fold):
    return [dict(fold=k,wearer=u,base=p.base,accepted=p.accepted,quiet=p.cut(0),active=p.cut(1))
            for k,profiles in per_fold.items() for u,p in sorted(profiles.items())]


def main():
    locked()
    require(not any((OUT/p).exists() for p in ["predictions.csv","profiles.csv","enrollment.csv",
                                               "sealed.json","windows.npz"]),"Use a clean output directory")
    enroll,(x,ids,users)=inputs()
    models={k:forests(k) for k in FOLDS}
    profiles,log={},[]
    for k in FOLDS:
        profiles[k],rows=enrollment(k,models[k][0],enroll)
        log.extend(rows)
    before=snapshot(profiles)
    write("profiles.csv",before)
    write("enrollment.csv",log)
    rows,arrays=[],{}
    for k in FOLDS:
        for run,margin in zip(RUNS,decisions(k,models[k],profiles[k],x,users)):
            arrays[f"{run}_{k}"]=margin
            rows.extend(dict(token=t,fold=k,run=run,**summarize(v)) for t,v in zip(ids,margin))
    require(snapshot(profiles)==before,"Test update")
    np.savez(OUT/"windows.npz",token=ids,**arrays)
    write("predictions.csv",rows)
    with (OUT/"sealed.json").open("x") as f:
        json.dump({p:digest(OUT/p) for p in ["freeze.json","profiles.csv","enrollment.csv",
                 "predictions.csv","windows.npz"]},f,indent=2)
    print("Sealed blind decisions:",len(rows))


if __name__=="__main__":
    main()

