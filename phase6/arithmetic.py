"""Software evaluator with explicit arithmetic types for both classical and neural finalists."""
from .search import *
from scipy.special import expit


def descend(x,feat,thr,left,right,leaf,values,dt):
    idx = np.zeros(len(x),int)
    t = thr.astype(dt)
    while True:
        rows = np.flatnonzero(~leaf[idx])
        if not len(rows):
            return values[idx].astype(dt)
        j = idx[rows]
        idx[rows] = np.where(x[rows,feat[j]]<=t[j],left[j],right[j])


def forward(b,x,dt):
    m,f = b['model'],b['family']
    x = x.astype(dt)
    if b['scale'] is not None:
        x = (x-b['scale'].mean_.astype(dt))/b['scale'].scale_.astype(dt)
    if f=='LR':
        return expit(x@m.coef_.astype(dt).ravel()+dt(m.intercept_[0]))
    if f=='MLP':
        for i,(w,c) in enumerate(zip(m.coefs_,m.intercepts_)):
            x = x@w.astype(dt)+c.astype(dt)
            if i<len(m.coefs_)-1:
                x = np.maximum(x,dt(0))
        return expit(x[:,0])
    out = np.zeros(len(x),dtype=dt)
    if f=='HGB':
        out += dt(m._baseline_prediction.item())
        for pred in m._predictors:
            a = pred[0].nodes
            out += descend(x,a['feature_idx'],a['num_threshold'],a['left'],a['right'],
                            a['is_leaf'].astype(bool),a['value'],dt)
        return expit(out)
    if f=='GB':
        out += dt(m._raw_predict_init(x[:1].astype('f4')).item())
    trees = np.asarray(m.estimators_,dtype=object).ravel()
    for i,tree in enumerate(trees):
        t = tree.tree_
        if f=='GB':
            v = t.value[:,0,0]
        elif f=='ADA':
            v = np.where(t.value[:,0].argmax(1)==1,1.,-1.)
        else:
            v = t.value[:,0,1]/t.value[:,0].sum(1)
        leaf = descend(x,t.feature,t.threshold,t.children_left,t.children_right,t.children_left<0,v,dt)
        if f=='GB':
            out += dt(m.learning_rate)*leaf
        elif f=='ADA':
            out += dt(m.estimator_weights_[i])*leaf
        else:
            out += leaf
    if f=='GB':
        return expit(out)
    if f=='ADA':
        return expit(dt(2)*out/m.estimator_weights_.astype(dt).sum())
    return out/dt(len(trees))


def compare(b,x,n,dt):
    s = forward(b,x,dt)
    age = np.arange(len(s))-np.repeat(starts(n),n)
    a,c = [np.where(age>=j,np.roll(s,j),dt(0)) for j in [1,2]]
    vote = np.maximum(np.minimum(s,a),np.minimum(np.maximum(s,a),c))
    rule = b['rule']
    if rule=='single':
        ev = s
    elif rule=='immediate':
        ev = np.maximum(dt(.85)*s,vote)
    elif rule=='two3':
        ev = vote
    else:
        ev = dt(.68)*np.maximum(s,np.maximum(a,c))+dt(.32)*((s+a+c)/np.minimum(3,age+1).astype(dt))
    return s,ev>=dt(b['cut'])


def main():
    r = dataset()
    results = []
    with threadpool_limits(limits=1):
        for file,g in pd.read_csv(S/'finalists.csv').groupby('file'):
            row = g.iloc[0]
            b = joblib.load(file)
            ids,n,s,v = joblib.load(S/row.tag/'scores'/(row.choice+'.bin'))
            idx,_ = r.segment(b['rep'],ids)
            x = r.x[b['rep']][idx]
            a,u = compare(b,x,n,np.float64)
            c,t = compare(b,x,n,np.float32)
            require(np.max(abs(a-s))<.001,'arithmetic reference '+file)
            h = starts(n)
            for label in g.cell:
                results.append(dict(tag=row.tag,cell=label,choice=row.choice,
                    max64_reference_error=np.max(abs(a-s)),mean_abs_error=np.mean(abs(a-c)),
                    hop_agreement=(u==t).mean(),record_agreement=(np.maximum.reduceat(u,h)==np.maximum.reduceat(t,h)).mean(),
                    changed=int((np.maximum.reduceat(u,h)!=np.maximum.reduceat(t,h)).sum()),n=len(n)))
        store(S/'arithmetic.csv',pd.DataFrame(results))


if __name__=='__main__':
    main()

