"""Deterministic coverage screen, bounded native estimators, packed estimates."""
import warnings
import numpy as np
from sklearn.ensemble import (RandomForestClassifier,ExtraTreesClassifier,GradientBoostingClassifier,
    HistGradientBoostingClassifier,AdaBoostClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from .data import REPS,history,names

FAMILIES = ['RF','LR','ET','GB','HGB','ADA','MLP']


def grid():
    rng = np.random.default_rng(506)
    out = {}
    for i in range(48):
        c = dict(family='RF',trees=[8,16,24,32,48,64][i%6],
            depth=[4,5,6,7,8,10][(i+i//6)%6],leaf=int(rng.choice([1,2,4,8])),
            subset=['sqrt',.3,.6][int(rng.integers(3))],rep=REPS[(i*5+i//12)%len(REPS)],
            positive=float(rng.choice([1,1.4,2])),balance=['both','participant','dataset','both'][i//12],
            low=float(rng.choice([1,1.5,2])),mil=bool(i%4),mine=bool(i%3),expand=bool((i//2)%2))
        out[f'RF{i:02}'] = c
    for j,rep in enumerate(['physical','sequence','soft','soft','multi','sequence']):
        out[f'RF{j:02}'] = dict(family='RF',trees=16,depth=6,leaf=2,subset='sqrt',rep=rep,
            positive=1.,balance='both',low=2. if j==5 else 1.,mil=j>=2,mine=j>=2,expand=j>=3)
    for j,rep in enumerate(REPS):
        out[f'RF{j+6:02}'].update(rep=rep,trees=16,depth=6,leaf=2,subset='sqrt',balance='both',
                                    low=1.,positive=1.,mil=True,mine=True,expand=True)
    for fam in FAMILIES[1:]:
        for j in range(5):
            c = dict(out[f'RF{[0,1,2,3,4][j]:02}'],family=fam,index=j)
            out[fam+str(j)] = c
    return out


def estimator(c):
    f = c['family']
    j = c.get('index',0)
    if f in ('RF','ET'):
        cls = RandomForestClassifier if f=='RF' else ExtraTreesClassifier
        return cls(n_estimators=c['trees'] if f=='RF' else [16,24,32,24,16][j],
            max_depth=c['depth'] if f=='RF' else [6,6,5,7,7][j],min_samples_leaf=c['leaf'],
            max_features=c['subset'],bootstrap=False,random_state=505,n_jobs=1)
    if f=='LR':
        return LogisticRegression(alpha=[1.,2.,.5,2.,1.][j],max_iter=350)
    if f=='GB':
        return GradientBoostingClassifier(n_estimators=[24,32,32,40,36][j],max_depth=[2,3,2,3,3][j],
            min_samples_leaf=5,learning_rate=.12,random_state=505)
    if f=='HGB':
        return HistGradientBoostingClassifier(max_iter=[24,32,32,40,36][j],
            max_leaf_nodes=[7,12,12,15,10][j],max_depth=5,early_stopping=False,random_state=505)
    if f=='ADA':
        return AdaBoostClassifier(n_estimators=[24,32,40,48,36][j],learning_rate=.6,random_state=505)
    return MLPClassifier(hidden_layer_sizes=[(8,),(12,),(16,),(16,8),(12,)][j],
        alpha=.01,max_iter=90,learning_rate_init=.005,random_state=505)


def train(c,x,y,w):
    clf = estimator(c)
    scale = None
    if c['family'] in ['LR','MLP']:
        scale = StandardScaler().fit(x,sample_weight=w)
        x = scale.transform(x)
    with warnings.catch_warnings(record=True) as warnings_seen:
        warnings.simplefilter('always',ConvergenceWarning)
        clf.fit(x,y,sample_weight=w)
    return dict(model=clf,scale=scale,rep=c['rep'],family=c['family'],order=names(c['rep']),
                warnings=[str(a.message) for a in warnings_seen])


def predict(b,x):
    if not np.isfinite(x).all() or x.shape[1]!=len(b['order']):
        raise ValueError('Invalid sensor features')
    if b['scale'] is not None:
        x = b['scale'].transform(x)
    s = b['model'].predict_proba(x)[:,1]
    if not np.isfinite(s).all():
        raise ValueError('Invalid probabilities')
    return s


def resource(b):
    m,f = b['model'],b['family']
    k = m.n_features_in_
    nodes=trees=depth=params=0
    if f in ('RF','ET','ADA','GB'):
        ts = list(np.asarray(m.estimators_,dtype=object).ravel())
        trees = len(ts)
        depth = max(t.tree_.max_depth for t in ts)
        nodes = sum(t.tree_.node_count for t in ts)
    elif f=='HGB':
        ts = [p[0].nodes for p in m._predictors]
        nodes,trees,depth = sum(map(len,ts)),len(ts),int(max(t['depth'].max() for t in ts))
    elif f=='LR':
        params = k+1
    else:
        params = sum(a.size for a in m.coefs_+m.intercepts_)
    size = 512+12*nodes+4*trees+4*params+(8*k if params else 0)
    roll = 24*history(b['rep'])
    ram = roll+600+240+8*history(b['rep'])+4*k+240+128+1024+64+(128 if f=='MLP' else 0)
    return dict(storage=size,ram=ram,buffer=roll,trees=trees,nodes=nodes,params=params,
                features=k,depth=depth,ops=depth*trees if trees else params,frequency=2)

