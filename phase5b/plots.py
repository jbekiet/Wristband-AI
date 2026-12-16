"""Reproduce dashboard figures from the saved outer evaluation only."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .audit_w import OUT

COLORS = ['#125b82','#ce5c25','#269582','#795297','#202938']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titleweight':'bold','font.size':10})


def read(name):
    return pd.read_csv(OUT/(name+'.csv'))


def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=155,bbox_inches='tight')
    plt.close(fig)


def curves():
    d = read('curves')
    fig,axes = plt.subplots(2,2,figsize=(11,8),layout='constrained')
    for j,kind in enumerate(['ROC','PR']):
        for i,a in enumerate(['GG','PG','GP','PP','all']):
            g = d[(d.source=='both')&(d.cell=='inner_'+a)&(d.kind==kind)]
            axes[0,j].plot(g.x,g.y,label=a if i<4 else 'Joint selection',color=COLORS[i])
        for i,(scenario,source,name) in enumerate([('pool','F','Pooled on F'),('Fout','F','W to F'),
                                                 ('pool','W','Pooled on W'),('Wout','W','F to W')]):
            g = d[(d.scenario==scenario)&(d.source==source)&(d.cell=='inner_all')&(d.kind==kind)]
            axes[1,j].plot(g.x,g.y,color=COLORS[i],label=name)
        for ax in axes[:,j]:
            ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='False positive rate' if j==0 else 'Recall',
                   ylabel='Sensitivity' if j==0 else 'Precision')
            if not j:
                ax.axvline(.05,ls=':',color='gray')
                ax.legend(loc='lower right',frameon=False)
        axes[0,j].set_title('Architecture comparison   /   '+kind)
        axes[1,j].set_title('Source transfer   /   '+kind)
    fig.suptitle('Recording-level discrimination on held-out participants',weight='bold',size=16)
    save(fig,'discrimination')


def grid():
    metrics = read('metrics').query("source=='both' and unit=='record'").set_index('cell')
    probe = read('identity').groupby(['cell','fall']).auc.mean().unstack()
    rows = []
    labels = []
    for key,g in probe.iterrows():
        labels.append(key.replace('-','  '))
        a,b = metrics.loc[key+'-G'],metrics.loc[key+'-P']
        rows.append([a.sens,b.sens,a.spec,b.spec,a.tpr05,b.tpr05,a.auc,g[False],g[True]])
    data = np.array(rows)
    fig,ax = plt.subplots(figsize=(12,6),layout='constrained')
    ax.imshow(data,aspect='auto',cmap='Blues',vmin=.50,vmax=1)
    ax.set(yticks=np.arange(len(labels)),yticklabels=labels,
           xticks=np.arange(9),xticklabels=['Sens G','Sens P','Spec G','Spec P','5% G','5% P',
                                            'Fall AUC G','ID ADLs','ID falls'])
    ax.xaxis.tick_top()
    for (y,x),val in np.ndenumerate(data):
        ax.text(x,y,f'{val:.3f}',ha='center',va='center',color='white' if val>.82 else '#132136')
    for y in [2.5,5.5,8.5]:
        ax.axhline(y,color='white',linewidth=2)
    ax.axvline(6.5,color='white',linewidth=3)
    ax.set_title('Pooled fixed comparisons   /   Higher ID AUC means easier source identification',pad=18)
    ax.set_xlabel('G and P denote global and personal thresholds. 5% columns show sensitivity at FPR at most 5%.',labelpad=12)
    save(fig,'grid')


def filters():
    d = read('inputs').query("role=='test'")
    response = read('filters')
    fig,axes = plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for i,(stage,h) in enumerate(response.groupby('stage')):
        axes[0].plot(h.hz,h.db,label=stage,color=COLORS[i])
    axes[0].set(xlim=(0,26),ylim=(-90,2),title='Individual causal filters',xlabel='Frequency (Hz)',ylabel='Gain (dB)')
    axes[0].legend(frameon=False)
    for ax,fall in zip(axes[1:],[False,True]):
        for j,ds in enumerate(['W','F']):
            g = d[(d.ds==ds)&(d.fall==fall)]
            y = g[['raw','grid','low25','wide50']].median()
            ax.bar(np.arange(4)+.35*(j-.5),y,width=.35,color=COLORS[j],label=['WEDA','FallAllD'][j])
        ax.set(xticks=range(4),xticklabels=['Raw','Grid','Low25','Wide50'],
               title='Falls' if fall else 'Daily activities',ylabel='Median peak (m/s^2)')
        ax.legend(frameon=False)
    save(fig,'filters')


def intervals():
    d = read('intervals').query("cell=='inner_all'")
    fig,axes = plt.subplots(1,3,figsize=(11,3.6),layout='constrained',sharey=True)
    order = [('pool','both'),('pool','W'),('Wout','W'),('pool','F'),('Fout','F')]
    for ax,metric,label in zip(axes,['sens','spec','auc'],['Sensitivity','Specificity','ROC-AUC']):
        for j,(s,ds) in enumerate(order):
            v = d[(d.metric==metric)&(d.scenario==s)&(d.source==ds)].iloc[0]
            ax.plot([v.lo,v.hi],[j,j],color=COLORS[j],lw=2)
            ax.scatter(v.estimate,j,color=COLORS[j])
        ax.set(yticks=range(5),yticklabels=['Pooled','Pooled on WEDA','FallAllD to WEDA',
                 'Pooled on FallAllD','WEDA to FallAllD'],title=label,ylim=(4.5,-.5))
        ax.grid(axis='x',alpha=.2)
    fig.suptitle('Joint inner selection   /   95% participant bootstrap intervals',weight='bold',size=14)
    save(fig,'intervals')


if __name__=='__main__':
    curves()
    grid()
    filters()
    intervals()

