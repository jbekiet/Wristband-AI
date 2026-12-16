from phase6.search import *
from phase6.analysis import table
R,M=Path('results_v7'),Path('models_v7')
def integrity():
    check()
    for line in (S/'delivery.sha256').read_text().splitlines():
        h,p=line.split('  ',1)
        require(digest(p)==h.lower(),p)

def audit():
    integrity()
    r=dataset()
    q=pd.read_csv(S/'pred.csv')
    rows=[]
    for t in pd.read_csv(S/'finalists.csv').query("cell=='MLP'").itertuples():
        if not t.tag.startswith('pool'): continue
        b=joblib.load(t.file)
        a=b['model']
        ids,n,s,v=joblib.load(S/t.tag/'scores'/(t.choice+'.bin'))
        p,k=score(r,b,ids)
        e=next(temporal(p,k,[t.rule]))[1]
        m=outcome(p,e,k,np.full(len(k),t.cut),t.rule)
        g=q[(q.tag==t.tag)&(q.cell=='MLP')&(q.policy=='G')].set_index('id').loc[ids]
        require(np.allclose(p,s) and np.allclose(e,v) and np.array_equal(g.alarm,m['alarm']),t.tag)
        rows.append(dict(fold=t.tag,choice=t.choice,config=str(b['config']),params=str(a.get_params()),iterations=a.n_iter_,loss=a.loss_,last10gain=a.loss_curve_[-11]-a.loss_,warnings=str(b['warnings']),cut=t.cut,err=max(abs(s-p)),storage=t.storage,ram=t.ram))
    print(rows[0],flush=True)
    ref=pd.read_csv(S/'pooled/metrics.csv').query("source=='both'").set_index('name')
    for c in ['primary','MLP','RF']:
        g=q[q.tag.str.startswith('pool')&(q.cell==c)&(q.policy=='G')].merge(pd.read_csv(D/'strata.csv')[['key','impact']])
        u=table(g,{})
        for k in ['tp','fp','fn','tn','sens','spec','low','f1','auc','tpr05']:
            require(np.isclose(u[k],ref.loc['6-'+c+'-G',k]),k)
    store(R/'audit.csv',pd.DataFrame(rows))
    print(pd.DataFrame(rows).drop(columns=['params','config']).to_string(index=False))
if __name__=='__main__': audit()
