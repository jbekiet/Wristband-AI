"""Report frozen outer predictions only. No tuning or model fitting."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve,roc_auc_score,average_precision_score,precision_recall_curve
from .prepare import OUT

MAIN = ["V1-IF","V1-personal","IF","personal","LR","RF","hybrid"]
LABELS = ["V1 general","V1 personal","V2 general IF","V2 personal IF","Logistic","Random forest","Hybrid"]


def summary(d):
    y = d.fall.to_numpy()
    a = d.alarm.to_numpy()
    tn,fp,fn,tp = np.bincount(2*y.astype(int)+a,minlength=4)
    def div(n,m):
        return n/m if m else np.nan
    delay = d.latency.dropna()
    both = y.any() and (~y).any()
    return dict(tp=tp,fn=fn,tn=tn,fp=fp,sensitivity=div(tp,tp+fn),specificity=div(tn,tn+fp),
                fpr=div(fp,tn+fp),precision=div(tp,tp+fp),f1=div(2*tp,2*tp+fp+fn),
                f2=div(5*tp,5*tp+4*fn+fp),median_sec=delay.median() if len(delay) else np.nan,
                p90_sec=delay.quantile(.9) if len(delay) else np.nan,
                plus1_tp=int(d.extended[y].sum()),any_tp=int(d.anywhere[y].sum()),
                auc=roc_auc_score(y,d.margin) if both else np.nan,
                ap=average_precision_score(y,d.margin) if both else np.nan)


def plots(pred):
    fig,(ax,bx) = plt.subplots(1,2,figsize=(11,5.5))
    grid,axes = plt.subplots(2,4,figsize=(12,6),layout="constrained")
    for i,(run,label) in enumerate(zip(MAIN,LABELS)):
        d = pred[pred.run==run]
        m = summary(d)
        fpr,tpr,_ = roc_curve(d.fall,d.margin)
        p,r,_ = precision_recall_curve(d.fall,d.margin)
        style = "--" if i<2 else "-"
        c = ax.plot(fpr,tpr,style,label=label)[0].get_color()
        bx.plot(r,p,style,color=c)
        ax.scatter(m["fpr"],m["sensitivity"],color=c,s=28)
        bx.scatter(m["sensitivity"],m["precision"],color=c,s=28)
        sub = axes.flat[i]
        cm = np.array([[m["tn"],m["fp"]],[m["fn"],m["tp"]]])
        sub.imshow(cm,cmap="Blues",vmin=0,vmax=402)
        for (y,x),value in np.ndenumerate(cm):
            sub.text(x,y,str(value),ha="center",va="center",fontsize=15,
                     color="white" if value>210 else "#133047")
        sub.set(xticks=[0,1],xticklabels=["Quiet","Alarm"],yticks=[0,1],
                yticklabels=["ADL","Fall"],title=label)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0,.5,"752 held-out trials\n350 staged falls\n402 daily activities\n\nStrict interval scoring",
                       transform=axes.flat[-1].transAxes,va="center",fontsize=12)
    grid.savefig(OUT/"confusion.png",dpi=160)
    ax.plot([0,1],[0,1],":",color="grey")
    ax.set(xlabel="False positive rate per ADL trial",ylabel="Sensitivity",title="ROC")
    bx.set(xlabel="Recall",ylabel="Precision",title="Precision and recall")
    fig.legend(*ax.get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False)
    fig.suptitle("WEDA-FALL development folds   /   dots show locked operating points")
    fig.tight_layout(rect=(0,.12,1,.95))
    fig.savefig(OUT/"curves.png",dpi=160)
    plt.close("all")


def bootstrap(pred):
    # Paired cluster bootstrap over wearers. Conditional on the fitted folds.
    rng = np.random.default_rng(42)
    records = []
    for fall in (True,False):
        d = pred[pred.fall==fall]
        counts = d.pivot_table(index="user",columns="run",values="alarm",aggfunc="sum")
        n = d[d.run=="hybrid"].groupby("user").size().loc[counts.index].to_numpy()
        draws = rng.integers(len(n),size=(5000,len(n)))
        for run in MAIN:
            delta = (counts[run]-counts["V1-personal"]).to_numpy()
            sample = delta[draws].sum(1)/n[draws].sum(1)
            lo,hi = np.quantile(sample,[.025,.975])
            records.append(dict(run=run,metric="sensitivity" if fall else "fpr",
                                delta=delta.sum()/n.sum(),lower=lo,upper=hi))
    pd.DataFrame(records).to_csv(OUT/"paired.csv",index=False)


if __name__=="__main__":
    pred = pd.read_csv(OUT/"predictions.csv")
    res = pd.DataFrame([dict(run=k,**summary(d)) for k,d in pred.groupby("run")]).set_index("run")
    res.to_csv(OUT/"metrics.csv")
    print(res.loc[MAIN].round(4).to_string())
    groups = [dict(run=k,dimension=col,group=g,**summary(d))
              for col in ("user","activity","rate","cohort","fold")
              for (k,g),d in pred.groupby(["run",col])]
    pd.DataFrame(groups).to_csv(OUT/"subgroups.csv",index=False)
    plots(pred)
    bootstrap(pred)

