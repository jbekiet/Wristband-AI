"""Comparisons of fixed and nested procedures."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .prepare import OUT
from .stream import PATHS

colors = ['#11658a','#cc581b']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10,
                     'axes.titleweight':'bold'})


def read(k):
    return pd.read_csv(OUT/(k+'.csv'))


def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=155,bbox_inches='tight')
    plt.close(fig)


def comparison():
    g = read('metrics').query("source=='both' and unit=='record'")
    order = [r+'-'+p for r in ['low25','wide50'] for p in PATHS]+['selected']
    y = np.arange(len(order))
    fig,axes = plt.subplots(1,3,figsize=(11,6),layout='constrained',sharey=True)
    for ax,col,title in zip(axes,['sens','spec','tpr05'],['Sensitivity','Specificity','Sensitivity at FPR <= 5%']):
        a,b = [g[g.rule==rule].set_index('cell').loc[order,col].to_numpy()*100 for rule in 'GP']
        ax.hlines(y,a,b,color='grey',lw=2)
        ax.scatter(a,y,color=colors[0],label='General',s=45)
        ax.scatter(b,y,color=colors[1],label='Personal',s=23)
        ax.set(title=title,yticks=y,yticklabels=order,xlabel='Percent',ylim=(10.6,-.6))
        ax.grid(axis='x',alpha=.2)
        for v in [4.5,9.5]:
            ax.axhline(v,color='silver',lw=.7)
    axes[0].legend(loc='lower left',frameon=False)
    fig.suptitle('Paired thresholds on identical forests   /   Held-out recordings',size=15,weight='bold')
    save(fig,'comparison')


def errors():
    d = read('stages').query("cell=='selected' and rule=='P'").set_index('source')
    fig,(a,b) = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for i,ds in enumerate(['W','F']):
        v = d.loc[ds]
        parts = [v.falls-v.triggers,v.falls-v.no_trigger-v.no_pass,v.detected]
        vals = [v.triggers,parts[1],parts[2]]
        a.bar(np.arange(3)+.37*(i-.5),np.array(vals)*100/v.falls,width=.36,color=colors[i],
              label=['WEDA','FallAllD'][i])
        for x,n in enumerate(vals):
            a.text(x+.37*(i-.5),100*n/v.falls-8,str(int(n)),ha='center',color='white')
    a.set(xticks=range(3),xticklabels=['Trigger','RF pass','Final alarm'],ylabel='Percent of fall recordings',
          title='Personal rule   /   counts inside bars',ylim=(0,110))
    a.legend(loc='lower left')
    roc = read('roc').query("cell=='selected' and source=='both'")
    for j,rule in enumerate('GP'):
        t = roc[roc.rule==rule]
        b.plot(t.fpr*100,t.sensitivity*100,color=colors[j],ls=['-','--'][j],label=['General','Personal'][j])
    b.axvline(5,ls=':',color='#444444')
    b.set(xlim=(0,15),ylim=(0,100),xlabel='Recording false positive rate (%)',
          ylabel='Sensitivity (%)',title='Paired ROC curves   /   lower FPR range')
    b.legend(loc='lower right',frameon=False)
    save(fig,'stages')


if __name__=='__main__':
    comparison()
    errors()

