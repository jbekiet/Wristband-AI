"""Figures from immutable choices and held-out tables."""
from .search import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'axes.spines.right':False,'axes.spines.top':False,'axes.titleweight':'bold','font.size':10})
colors = ['#526173','#c06028','#138377','#104e84','#8b60a6','#d99510']


def save(fig,path):
    fig.savefig(path,dpi=155,bbox_inches='tight')
    plt.close(fig)


def main():
    t = pd.read_csv(S/'pooled/metrics.csv').query("source=='both'").set_index('name')
    curves = pd.read_csv(S/'pooled/curves.csv')
    names = ['5C-G','5D-G','5E-selected','6-primary-G','6-MLP-G','6-RF-G']
    labels = ['5C','5D','5E','6 joint','6 MLP','6 RF']
    fig,axes = plt.subplots(1,3,figsize=(14,4.6),layout='constrained')
    for j,key in enumerate(names):
        for i,curve in enumerate(['ROC','PR','ROC']):
            z = curves[(curves.name==key)&(curves.curve==curve)]
            axes[i].plot(z.x if i!=2 else 1-z.x,z.y,color=colors[j],label=labels[j],lw=1.6)
    for ax,x,y,title in zip(axes,['False positive rate','Recall','Specificity'],['Sensitivity','Precision','Sensitivity'],
                             ['ROC','Precision and recall','High-specificity region']):
        ax.set(xlabel=x,ylabel=y,title=title,ylim=(0,1.02))
        ax.grid(alpha=.18)
    axes[0].legend(frameon=False,loc='lower right')
    axes[2].set(xlim=(.85,1.001),ylim=(.25,1.01))
    axes[2].axvline(.95,ls=':',color='black')
    fig.suptitle('Generalized procedures   /   held-out recording scores',weight='bold',size=15)
    save(fig,S/'curves.png')
    fig,axes = plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for j,col in enumerate(['low','medium','high']):
        x = np.arange(len(names))+(j-1)*.22
        axes[0].bar(x,t.loc[names,col]*100,width=.215,color=colors[j],label=col.capitalize())
    axes[0].set(xticks=range(len(names)),xticklabels=labels,title='Sensitivity by wrist impact',ylabel='Percent')
    axes[0].legend(loc='lower right',frameon=False)
    policies = ['6-primary-'+v for v in 'GPR']
    for j,key in enumerate(policies):
        axes[1].plot(np.arange(4),t.loc[key,['sens','spec','tpr05','f1']].astype(float)*100,
            marker='o',ls=['-','--',':'][j],color=colors[j],label=['General','Personal','Conservative'][j])
    axes[1].set(xticks=range(4),xticklabels=['Sensitivity','Specificity','Sens at 5%','F1'],
                title='Same classifier, three cutoffs',ylabel='Percent',ylim=(81,97))
    axes[1].legend(frameon=False,ncol=3,loc='lower center')
    save(fig,S/'subgroups.png')
    a = pd.read_csv(S/'screen.csv')
    fig,ax = plt.subplots(figsize=(9,5),layout='constrained')
    for j,(fam,g) in enumerate(a[a.tag.str.startswith('pool')].groupby('family')):
        ax.scatter(g.storage/1024,100*g.sens,s=8,alpha=.45,label=fam)
    ax.axvline(64,color='black',ls=':')
    ax.set(xlabel='Maximum inner packed estimate (KiB)',ylabel='Sensitivity (%)',
           title='Inner validation only   /   all screened rules and folds')
    ax.legend(ncol=4,frameon=False)
    save(fig,S/'size.png')
    z = t.loc[[k for k in t.index if k.startswith('5E-soft_')]].copy()
    z[['family','stride','rule']] = z.index.to_series().str.split('_',expand=True)
    fig,axes = plt.subplots(1,2,figsize=(11,6),layout='constrained',sharey=True)
    for ax,col,title in zip(axes,['tpr05','rejected'],['Sensitivity at <=5% FPR (%)','Rejected fall crossings']):
        for i,(step,g) in enumerate(z.groupby('stride')):
            ax.scatter(g[col]*(100 if col=='tpr05' else 1),g.rule,color=colors[i],label=step+' ms',s=28)
        ax.set_title(title)
        ax.grid(alpha=.15)
    axes[1].legend(frameon=False)
    fig.suptitle('Same RMS forests at three replay strides   /   500 ms release',weight='bold',size=14)
    save(fig,E/'rules.png')


if __name__=='__main__':
    main()

