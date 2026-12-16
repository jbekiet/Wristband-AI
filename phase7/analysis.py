from .evaluate import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(k): return pd.read_csv(R/(k+'.csv'))
def summarize():
    verify()
    r=dataset()
    d=r.d
    t=read('training')
    t['warned']=t.warning.notna()
    z=t[t.part.isin(['FW'+str(j) for j in range(5)])&(t.seed==505)]
    u=z.groupby('model').agg(epochs=('epochs','mean'),warnings=('warned','sum'),loss=('loss','mean'),seconds=('seconds','sum'))
    screening=pd.concat([read(f'pool{k}/screen').assign(tag=k) for k in range(5)])
    cols='sens low fpr matched matched_low reset cut_sd'.split()
    pooled=screening.groupby(['model','rule'])[cols].mean().reset_index()
    store(R/'controls.csv',pooled.merge(u.reset_index(),on='model'))
    a=[]
    for tag in [f'pool{k}' for k in range(5)]+['final','Wout','Fout']:
        short=read(tag+'/screen').drop_duplicates('model').head(2)
        q=pd.concat([short,read(tag+'/repeat')])
        for name,g in q.groupby('model'):
            a.append(dict(tag=tag,model=name,rule=g.rule.iloc[0],sensitivity_sd=g.sens.std(),low_sd=g.low.std(),
                fpr_sd=g.fpr.std(),mean_sens=g.sens.mean(),mean_fpr=g.fpr.mean()))
    store(R/'stability.csv',pd.DataFrame(a))
    q=read('events')
    store(R/'low_profiles.csv',q[q.impact=='low'].groupby(['name','result']).median(numeric_only=True).reset_index())
    names_a=pd.read_csv('results_v4/inventory/activities.csv')
    mapping=dict(zip(names_a.activity.map(lambda x:f'A{x:03d}'),names_a.description))
    for line in Path('data/raw/WEDA-FALL-main/README.md').read_text(encoding='utf-8').splitlines():
        fields=line.split('|')
        if len(fields)>3 and fields[1].strip().startswith(('D','F')): mapping[fields[1].strip()]=fields[2].strip()
    q=read('activity')
    store(R/'normal.csv',q[~q.fall].assign(description=q.activity.map(mapping)).sort_values(['name','errors'],ascending=False))
    b=joblib.load(M/'final.joblib')
    ids=d.ids(d.fold==0)
    j,n=r.segment(b['rep'],ids)
    x=r.x[b['rep']][j]
    rows=[]
    for dt in ['f4','f8']:
        s=forward(b,x,dt)
        v=next(temporal(s,n,[b['rule']]))[1]
        p=np.maximum.reduceat(v,starts(n))
        rows.append(pd.DataFrame(dict(id=ids,peak=p,alarm=p>=np.dtype(dt).type(b['cut']),dtype=dt)))
    store(R/'final_precision.csv',pd.concat(rows))
    z=read('final/clean').merge(read('final/f32'),on='id',suffixes=('_default','_float32'))
    store(R/'boundary.csv',z[z.alarm_default!=z.alarm_float32].assign(cut=b['cut'],rounded=np.float32(b['cut']).item()))
    # Schedule costs for direct regular 50 Hz input. Deliberately budget 25k simple arithmetic per extraction.
    rows=[]
    for tag in [f'pool{k}' for k in range(5)]+['final']:
        b=joblib.load(M/(tag+'.joblib'))
        for step in [100,200,250,500]:
            q=costs(b['config'])
            rate=1000/step
            rows.append(dict(tag=tag,step=step,**q,mac_s=q['mac']*rate,filter_mac_s=7500,
                rough_ops_s=50*6*5*9+(25000+2*q['mac']+400)*rate))
    store(R/'compute.csv',pd.DataFrame(rows))
    traj=[]
    for k in range(5):
        tag=f'pool{k}'
        g=read('events')
        for name in ['6-MLP-G',NEW]:
            if name==NEW: file=R/tag/'trajectory.bin'
            else:
                choice=pd.read_csv(S/'finalists.csv').query("tag==@tag and cell=='MLP'").choice.iloc[0]
                file=S/tag/'scores'/(choice+'.bin')
            ix,n,s,v=joblib.load(file)
            h=g[(g.name==name)&(g.impact=='low')].set_index('id')
            for i,j,c in zip(ix,starts(n),n):
                if i not in h.index: continue
                u=s[j:j+c]
                for lag in range(-4,5):
                    t=u.argmax()+lag
                    if 0<=t<c: traj.append((name,i,h.result[i],lag,u[t],v[j+t],h.cut[i]))
    store(R/'trajectories.csv',pd.DataFrame(traj,columns='name id result hop raw evidence cut'.split()))
    plots()

def plots():
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,kind in zip(axes[0],['ROC','PR']):
        for name,g in read('curves').query('curve==@kind').groupby('name'):
            ax.plot(g.x,g.y,label=name,linewidth=2 if name==NEW else 1)
        ax.set(xlabel='False-positive rate' if kind=='ROC' else 'Recall',ylabel='Sensitivity' if kind=='ROC' else 'Precision',
            title=kind+' | pooled recording margins')
        if kind=='ROC': ax.set_xlim(0,.2)
        ax.legend(fontsize=8)
    ax=axes[1,0]
    for name,g in read('trajectories').query("name=='7-selected'").groupby('result'):
        ax.plot(g.groupby('hop').raw.median(),marker='.',label=name)
    ax.set(title='Low-impact falls | median raw score',xlabel='Half-second hops from score maximum',ylabel='Score')
    ax.legend()
    ax=axes[1,1]
    g=read('stress').query("group=='nested'")
    ax.bar(g.kind,100*g.loss_sens,color='#047e88')
    ax.tick_params(axis='x',rotation=55)
    ax.set(title='Simulated sensitivity loss',ylabel='Percentage points')
    fig.savefig(R/'comparison.png',dpi=155)
    plt.close(fig)
    fig,axes=plt.subplots(1,5,figsize=(13,3),layout='constrained')
    for ax,row in zip(axes,read('metrics').query("source=='both'").itertuples()):
        x=np.array([[row.tn,row.fp],[row.fn,row.tp]])
        ax.imshow(x,cmap='Blues',vmin=0,vmax=2000)
        for i,j in np.ndindex(2,2): ax.text(j,i,str(x[i,j]),ha='center',va='center',color='white' if x[i,j]>1000 else 'black')
        ax.set(title=row.name,xticks=[0,1],yticks=[0,1],xticklabels=['ADL','Fall'],yticklabels=['ADL','Fall'],xlabel='Predicted')
    axes[0].set_ylabel('Recording label')
    fig.savefig(R/'confusion.png',dpi=150)
    plt.close(fig)
if __name__=='__main__': summarize()
