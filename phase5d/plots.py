"""Paired and subgroup diagnostics from saved estimates."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .features import OUT
colors = ['#17648b','#b8481a','#2e8477']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10,
                     'axes.titleweight':'bold'})


def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=160,bbox_inches='tight')
    plt.close(fig)


def main():
    sub = pd.read_csv(OUT/'subgroups.csv').query("source=='both'")
    m = pd.read_csv(OUT/'metrics.csv').query("source=='both' and unit=='record'")
    fig,axes = plt.subplots(1,2,figsize=(11,4.8),layout='constrained',sharey=True)
    for ax,groups,title in zip(axes,[['low','medium','high'],['lower','higher']],
                             ['Filtered peak intensity','Enrollment movement level']):
        for j,(cell,rule,name) in enumerate([('5C','P','5C personal'),('selected','G','5D general'),
                                              ('selected','P','5D personal')]):
            g = sub.query("metric=='sens' and cell==@cell and rule==@rule").set_index('group').loc[groups]
            y = g.estimate.to_numpy()
            ax.errorbar(np.arange(len(groups))+.18*(j-1),100*y,
                yerr=100*np.array([y-g.lo,g.hi-y]),fmt='o',capsize=4,label=name,color=colors[j])
        ax.set(xticks=range(len(groups)),xticklabels=groups,xlim=(-.5,len(groups)-.5),ylim=(0,103),title=title)
        ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Sensitivity (%)')
    axes[1].legend(frameon=False,loc='lower right')
    fig.suptitle('Held-out fall recordings   /   95% participant intervals',weight='bold',size=14)
    save(fig,'groups')
    variants = ['physical','sequence','mil','mining','both','soft','weighted']
    labels = ['Physical','Sequence','MIL','Mining','MIL + mining','RMS + both','Weighted + both']
    fig,axes = plt.subplots(1,3,figsize=(12,4.8),sharey=True,layout='constrained')
    for j,path in enumerate(['single','confirm']):
        keys = [v+'-'+path for v in variants]
        a = m.query("rule=='P'").set_index('cell')
        b = sub.query("rule=='P' and metric=='tpr05' and group=='low'").set_index('cell')
        for ax,s,title in zip(axes,[a.sens,a.tpr05,b.estimate],
                            ['Sensitivity','At FPR <= 5%','Low impact at FPR <= 5%']):
            y = np.arange(len(labels))
            ax.scatter(s.loc[keys]*100,y+.14*(2*j-1),color=colors[j],label=['Single hop','Two consecutive'][j])
            if not j:
                ax.axvline(100*s['5C'],ls='--',lw=1,color='black',label='5C personal')
            ax.set(yticks=y,yticklabels=labels,title=title,xlabel='Percent',ylim=(7.9,-.7))
            ax.grid(axis='x',alpha=.2)
    axes[2].legend(ncol=2,loc='lower left',fontsize=8,frameon=False)
    fig.suptitle('Fixed experiments with personalized cutoffs   /   no outer selection',weight='bold',size=14)
    save(fig,'experiments')
    roc = pd.read_csv(OUT/'roc.csv').query("source=='both'")
    fig,(a,b) = plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    for j,(cell,rule,label) in enumerate([('5C','P','5C personal'),('selected','G','5D general'),('selected','P','5D personal')]):
        g = roc.query('cell==@cell and rule==@rule')
        a.plot(100*g.fpr,100*g.tpr,color=colors[j],label=label,ls='--' if j==2 else '-')
    a.axvline(5,ls=':',color='gray')
    a.set(xlabel='False positive rate (%)',ylabel='Sensitivity (%)',xlim=(0,16),ylim=(0,100),title='Paired ROC curves')
    a.legend(loc='lower right',frameon=False)
    d = pd.read_csv(OUT/'predictions.csv').query("selected and rule=='P' and fall")
    for j,ds in enumerate(['W','F']):
        g = d[d.ds==ds]
        values = [len(g),g.passed.sum(),g.alarm.sum()]
        x = np.arange(3)+.36*(j-.5)
        bars = b.bar(x,values,width=.36,color=colors[j],label=['WEDA','FallAllD'][j])
        b.bar_label(bars)
    b.set(xticks=range(3),xticklabels=['Falls','RF pass','Final alarm'],ylim=(0,600),title='5D personal   /   recording counts')
    b.legend(frameon=False)
    save(fig,'decisions')


if __name__=='__main__':
    main()

