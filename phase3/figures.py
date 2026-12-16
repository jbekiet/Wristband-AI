import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from .core import OUT

RUNS = ["direct_general","direct_personal","fp05_general","fp05_personal",
        "fp10_general","fp10_personal","sens90_general","sens90_personal"]
NAMES = ["V2 reference","V2 + personal","5% general","5% personal",
         "10% general","10% personal","90% general","90% personal"]
COLORS = ["#38527a","#bd542b"]*4


def main():
    d = pd.read_csv(OUT/"intervals.csv")
    fig,axes = plt.subplots(1,2,figsize=(11,5.3),sharey=True)
    for ax,metric,target in zip(axes,["sensitivity","specificity"],[90,95]):
        vals = d[d.metric==metric].set_index("run").loc[RUNS]
        ax.axvline(target,color="#567769",ls="--",lw=1.3)
        for j,row in enumerate(vals.itertuples()):
            ax.plot([row.lower*100,row.upper*100],[-j,-j],lw=2,color=COLORS[j])
            ax.scatter(row.estimate*100,-j,color=COLORS[j],zorder=4)
            ax.text(row.upper*100+.5,-j,f"{row.estimate:.1%}",va="center",fontsize=9)
        ax.set(yticks=-np.arange(len(RUNS)),yticklabels=NAMES,xlim=(65,102) if target==90 else (83,101),
               xlabel=metric.capitalize()+" (%)")
        ax.grid(axis="x",alpha=.15)
        ax.spines[["top","right","left"]].set_visible(False)
    fig.suptitle("Random Forest operating points on WEDA-FALL",fontsize=16)
    fig.text(.5,.885,"95% wearer bootstrap intervals   /   dashed lines mark the research targets",ha="center")
    fig.tight_layout(rect=(0,0,1,.90))
    fig.savefig(OUT/"comparison.png",dpi=150)
    plt.close(fig)
    m = pd.read_csv(OUT/"metrics.csv").set_index("run")
    fig,axes = plt.subplots(2,4,figsize=(12,6),layout="constrained")
    for ax,run,name in zip(axes.flat,RUNS,NAMES):
        r = m.loc[run]
        cm = np.array([[r.tn,r.fp],[r.fn,r.tp]],int)
        ax.imshow(cm,vmin=0,vmax=402,cmap="Blues")
        for (i,j),value in np.ndenumerate(cm):
            ax.text(j,i,str(value),ha="center",va="center",fontsize=15,
                    color="white" if value>220 else "#163148")
        ax.set(xticks=[0,1],xticklabels=["Quiet","Alarm"],yticks=[0,1],
               yticklabels=["ADL","Fall"],title=name)
    fig.savefig(OUT/"confusion.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    main()

