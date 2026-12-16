"""Unblind only after validating the freeze, prediction seal and cohort."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .frozen import OUT,RUNS,FOLDS,locked,check_hashes,require
from .stats import metrics,counts,table,FIELDS
from .prepare import INV
from .infer import summarize


def unblind():
    freeze=locked()
    check_hashes(freeze["custody"])
    seal=json.loads((OUT/"sealed.json").read_text())
    require(set(seal)=={"freeze.json","profiles.csv","enrollment.csv","windows.npz","predictions.csv"},"Seal")
    check_hashes({OUT/key:value for key,value in seal.items()})
    raw=pd.read_csv(OUT/"predictions.csv")
    keys=pd.read_csv(OUT/"custodian.csv").query("role=='test'").copy()
    keys["fall"]=keys.label=="fall"
    keys["weight"]=1/keys.groupby("component_1").key.transform("size")
    require(len(raw)==6*2132 and not raw.duplicated(["token","fold","run"]).any(),"Decision count")
    with np.load(OUT/"windows.npz",allow_pickle=False) as w:
        for run in RUNS:
            for k in FOLDS:
                one=raw[(raw.run==run)&(raw.fold==k)]
                require(set(one.token)==set(keys.token) and np.array_equal(one.token,w["token"]),"Cohort")
                expected=pd.DataFrame([summarize(v) for v in w[f"{run}_{k}"]])
                np.testing.assert_allclose(one[expected.columns],expected,atol=1e-14)
    return raw.merge(keys,on="token",validate="many_to_one")


def plots(result,ci):
    fig,axes=plt.subplots(2,3,figsize=(10,6),layout="constrained")
    names=["V2 general","V3 depth seven","V3 personal"]
    for j,run in enumerate(RUNS):
        for i,k in enumerate(FOLDS):
            ax=axes[i,j]
            item=result[(result.unit=="recording")&(result.fold==k)&(result.run==run)].iloc[0]
            a=item[["tn","fp","fn","tp"]].to_numpy(int).reshape(2,2)
            ax.imshow(a,cmap="Blues",vmin=0,vmax=1609)
            for (y,x),v in np.ndenumerate(a):
                ax.text(x,y,f"{v:,}",ha="center",va="center",fontsize=15,
                        color="white" if v>780 else "#11263d")
            ax.set(title=f"{names[j]}  /  fold {k}",xticks=[0,1],xticklabels=["Quiet","Alarm"],
                   yticks=[0,1],yticklabels=["ADL","Fall"])
    fig.savefig(OUT/"confusion.png",dpi=155)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,metric,target in zip(axes,["sensitivity","specificity"],[90,95]):
        ax.axvline(target,ls="--",color="#63747f")
        for i,run in enumerate(RUNS):
            for unit,color,dy in [("recording","#23587d",.09),("component","#bd5226",-.09)]:
                r=ci[(ci.unit==unit)&(ci.fold=="mean")&(ci.metric==metric)&(ci.contrast==run)].iloc[0]
                ax.plot([r.lower*100,r.upper*100],[-i+dy]*2,color=color,lw=2)
                ax.scatter(r.estimate*100,-i+dy,color=color,label=unit if not i else None)
        ax.set(yticks=[0,-1,-2],yticklabels=names,xlim=(0,101),ylim=(-2.55,.4),
               xlabel=metric.capitalize()+" (%)")
        ax.legend(loc="lower left",ncol=2,frameon=False,fontsize=9)
    fig.suptitle("FallAllD fold means with 95% wearer bootstrap intervals")
    fig.savefig(OUT/"comparison.png",dpi=155)
    plt.close(fig)


def main():
    d=unblind()
    result,ci=table(d)
    result.to_csv(OUT/"metrics.csv",index=False)
    ci.to_csv(OUT/"intervals.csv",index=False)
    acts=pd.read_csv(INV/"activities.csv")
    categories,people,diag=[],[],[]
    for (run,k),sub in d.groupby(["run","fold"]):
        for row in acts.itertuples():
            a=sub[sub.activity==row.activity]
            c=counts(a)
            categories.append(dict(run=run,fold=k,activity=row.activity,description=row.description,
                  category=row.category,available=row.D2,n=len(a),alarms=int(c[1]+c[3]),
                  alarm_rate=(c[1]+c[3])/len(a) if len(a) else np.nan))
        for u,g in sub.groupby("subject"):
            people.append(dict(run=run,fold=k,subject=u,**metrics(counts(g))))
        adl=sub[~sub.fall]
        diag.append(dict(run=run,fold=k,episodes=adl.episodes.sum(),hours=len(adl)/180,
                         episodes_per_hour=adl.episodes.sum()*180/len(adl),
                         **{"central_"+n:v for n,v in metrics(counts(sub,alarm="central")).items()}))
    a=pd.DataFrame(categories)
    a.to_csv(OUT/"activity_folds.csv",index=False)
    wide=a.pivot(index=["activity","category","description","available","n"],columns=["run","fold"],
                 values="alarm_rate")
    means=pd.DataFrame({run:wide[run].mean(axis=1) for run in RUNS}).reset_index()
    means.to_csv(OUT/"activity_rates.csv",index=False)
    pd.DataFrame(people).to_csv(OUT/"participants.csv",index=False)
    pd.DataFrame(diag).to_csv(OUT/"diagnostics.csv",index=False)
    d.to_csv(OUT/"joined.csv",index=False)
    plots(result,ci)
    print(result.round(4).to_string(index=False))


if __name__=="__main__":
    main()

