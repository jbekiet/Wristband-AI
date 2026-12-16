"""Exact path accounting for peak raw scores. Descriptive, order dependent."""
import numpy as np
import pandas as pd
from phase2.signal import NAMES
from external4.frozen import forests
from .build import DEST


def explain(model,x):
    values = np.zeros((len(x),len(NAMES)))
    base = 0.
    for estimator in model.estimators_:
        tree = estimator.tree_
        v = tree.value[:,0,1]/tree.value[:,0].sum(axis=1)
        base += v[0]
        effect = np.zeros((len(v),len(NAMES)))
        parents = np.flatnonzero(tree.children_left>=0)
        for child in [tree.children_left[parents],tree.children_right[parents]]:
            effect[child,tree.feature[parents]] = v[child]-v[parents]
        values += estimator.decision_path(x) @ effect
    n = len(model.estimators_)
    np.testing.assert_allclose((base+values.sum(1))/n,model.predict_proba(x)[:,1],atol=1e-10)
    return base/n, values/n


def paths(data):
    frames = []
    for k in [1,4]:
        test = [r for r in data if not r[0]['enroll'] and r[0]['fold'] in [k,-1]]
        m = pd.DataFrame([r[0] for r in test])
        x = np.vstack([r[1] for r in test])
        start = m['count'].cumsum()-m['count']
        for label,model in zip(['V2','Depth7'],forests(k)):
            scores = model.predict_proba(x)[:,1]
            peak = [a+scores[a:a+n].argmax() for a,n in zip(start,m['count'])]
            base,effect = explain(model,x[peak])
            f = m[['dataset','fall','key','shared']].copy()
            f['fold'],f['model'],f['root'],f['score'] = k,label,base,scores[peak]
            frames.append(pd.concat([f,pd.DataFrame(effect,columns=NAMES)],axis=1))
    pd.concat(frames).to_csv(DEST/'paths.csv',index=False)

