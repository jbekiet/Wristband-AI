"""Render Phase 5A tables as static diagnostics."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .build import DEST
from phase2.signal import NAMES

COLORS = ['#126484','#c9472b']
LABELS = ['WEDA-FALL','FallAllD']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titleweight':'bold','font.size':10,'axes.labelcolor':'#263248'})


def read(name):
    return pd.read_csv(DEST/(name+'.csv'),low_memory=False)


def save(fig,name):
    fig.savefig(DEST/(name+'.png'),dpi=165,bbox_inches='tight')
    plt.close(fig)


def diagnostics():
    curves = read('curves').query("model=='Personal'")
    df = read('replay').query("mode=='original' and model=='Personal'")
    fig,axes = plt.subplots(2,2,figsize=(11,8),layout='constrained')
    fig.suptitle('Personalized forest   /   Recording-level discrimination',weight='bold',size=16)
    for j,(ds,label,c) in enumerate(zip('WF',LABELS,COLORS)):
        for k,ls in [(1,'-'),(4,'--')]:
            d = curves[(curves.dataset==ds)&(curves.fold==k)]
            for ax,curve in zip(axes[0],['ROC','PR']):
                a = d[d.curve==curve]
                ax.plot(a.x,a.y,color=c,ls=ls,label=f'{label}   {k}')
                ax.set(xlim=(0,1),ylim=(0,1.02))
        ax = axes[1,j]
        for fall,color in zip([False,True],['#607286','#d17512']):
            g = df[(df.dataset==ds)&(df.fall==fall)]
            weights = .5/g.groupby('fold').margin.transform('size')
            ax.hist(g.margin,weights=weights,bins=np.arange(-.91,.301,.025),color=color,
                    alpha=.68,label='Falls' if fall else 'Daily activities')
        ax.axvline(0,color='#151b26',ls='--')
        ax.set(title=label,xlim=(-.85,.26),xlabel='Maximum signed margin   /   alarm at zero',
               ylabel='Fraction within class')
        ax.legend(loc='upper left',frameon=False)
    axes[0,0].set(xlabel='False positive rate',ylabel='Sensitivity',title='ROC')
    axes[0,0].plot([0,1],[0,1],ls=':',color='grey')
    axes[0,0].legend(title='Dataset and fold',loc='lower right',frameon=False)
    axes[0,1].set(xlabel='Recall',ylabel='Precision',title='Precision and recall at observed prevalence')
    save(fig,'discrimination')


def shifts():
    d = read('distributions')
    fig,axes = plt.subplots(1,2,figsize=(11,8),layout='constrained',sharey=True)
    fig.suptitle('Feature distribution distance between datasets',weight='bold',size=16)
    for ax,scope in zip(axes,['windows','peak']):
        for j,fall in enumerate([False,True]):
            g = d[(d.scope==scope)&(d.fall==fall)].set_index('feature').loc[NAMES]
            ax.barh(np.arange(20)+.37*(j-.5),g.KS,height=.35,color=COLORS[j],
                    label='Falls' if fall else 'Daily activities')
        ax.set(yticks=range(20),yticklabels=NAMES,xlim=(0,.62),xlabel='Weighted KS distance',
               title='All windows, equal recording mass' if scope=='windows' else 'One peak window per recording')
        ax.grid(axis='x',alpha=.15)
    axes[0].invert_yaxis()
    axes[0].legend(loc='upper right',frameon=False)
    save(fig,'features')
    s = read('signals').query('~enroll')
    fig,axes = plt.subplots(2,3,figsize=(12,7),layout='constrained')
    fig.suptitle('Per-recording motion distributions',weight='bold',size=16)
    for ax,col,title in zip(axes.flat,['raw_amax','a50max','a25max','g2595','jerk2595','turn_deg'],
           ['Raw peak (m/s\u00b2)','50 Hz peak (m/s\u00b2)','25 Hz peak (m/s\u00b2)',
            '25 Hz angular speed, p95 (rad/s)','25 Hz jerk, p95 (m/s\u00b3)','Peak window turn proxy (degrees)']):
        for ds,label,c in zip('WF',LABELS,COLORS):
            for fall,ls in [(True,'-'),(False,'--')]:
                v = np.sort(s.loc[(s.dataset==ds)&(s.fall==fall),col])
                ax.plot(v,np.arange(1,len(v)+1)/len(v),ls=ls,color=c,
                        label=label+(' falls' if fall else ' ADLs'))
        ax.set(title=title,ylabel='Cumulative fraction',ylim=(0,1.02))
    axes[0,0].legend(frameon=False,loc='lower right',fontsize=8)
    save(fig,'motion')


def probes():
    fig,axes = plt.subplots(1,2,figsize=(11,4.5),layout='constrained',sharey=True)
    d = read('identity')
    for ax,scope in zip(axes,['all','common']):
        for j,fall in enumerate([False,True]):
            g = d[(d.scope==scope)&(d.fall==fall)].groupby('representation').auc
            for i,name in enumerate(['original','shape','relative']):
                a = g.get_group(name).to_numpy()
                x = i+.22*(j-.5)
                ax.scatter(np.full(len(a),x),a,color=COLORS[j],s=18,alpha=.45)
                ax.scatter(x,a.mean(),color=COLORS[j],marker='_',s=450,linewidth=3,
                           label=('Falls' if fall else 'ADLs') if i==0 else None)
        ax.axhline(.5,ls=':',color='grey')
        ax.set(xticks=range(3),xticklabels=['Original','RMS shape','Relative'],xlim=(-.5,2.5),
               ylim=(.45,1),title='All activities' if scope=='all' else 'Shared categories, balanced')
    axes[0].legend(frameon=False)
    axes[0].set_ylabel('Source ROC-AUC   /   fold and mean')
    fig.suptitle('Can the 20 features identify the dataset for unseen wearers?',weight='bold',size=14)
    save(fig,'identity')


if __name__=='__main__':
    diagnostics()
    shifts()
    probes()


