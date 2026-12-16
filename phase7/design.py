from phase7.audit import *
from phase6.data import names,history
from phase6.stream import vectors
from phase5d.train import halves,Bags
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler,RobustScaler
import warnings
RULES='immediate single pair two3 three5 mean peak graded ewma decay hysteresis'.split()
SEEDS=[505,705,905]
LEVELS=[.01,.025,.05,.075,.10]
def panel():
    base=dict(shape=(16,8),rep='soft',positive=1.,balance='both',low=1.,mil=True,mine=True,expand=True,
              alpha=.01,lr=.005,batch='auto',limit=180,tol=.0001,act='relu',solver='adam')
    g={}
    def add(key,**kw): g[key]={**base,**kw}
    add('ref2',shape=(16,),limit=90,expand=False)
    add('ref3',limit=90)
    add('long')
    add('long2',shape=(16,),expand=False)
    for shape in [(8,),(16,),(24,),(32,),(48,),(64,),(24,8),(32,16),(32,16,8),(48,24),(64,32)]:
        add('h'+'x'.join(map(str,shape)),shape=shape)
    add('tanh',act='tanh')
    for k in (8,24,48):
        add(f'tanh{k}',shape=(k,),act='tanh')
    for k in (8,16):
        add(f'lb{k}',shape=(k,),solver='lbfgs')
    for k in (.001,.0025,.01): add(f'lr{k}',lr=k)
    for k in (.0001,.001,.1,1.): add(f'l2_{k}',alpha=k)
    for k in (64,128,384): add(f'b{k}',batch=k)
    add('tight',tol=1e-5)
    add('early',early=True)
    add('low',low=2.)
    add('lower',low=1.5)
    add('equal',equal=True)
    add('hard',hard=True)
    add('nomine',mine=False)
    add('nomil',mil=False)
    add('singleWitness',expand=False)
    add('robust',robust=True)
    add('pos',positive=1.6)
    add('neg',positive=.65)
    add('augment',augment=True)
    add('augLow',augment=True,low=1.5)
    for rep in ['physical','sequence','multi','no_angle','no_duration','no_peak','no_energy']:
        add(rep,rep=rep)
    return g

def costs(c):
    layers=[len(names(c['rep'])),*c['shape'],1]
    mac=sum(a*b for a,b in zip(layers,layers[1:]))
    bias=sum(layers[1:])
    n=history(c['rep'])
    d=dict(ring=24*n,filter=240,input=4*layers[0],hidden=8*max(c['shape']),temporal=64,
           scratch=8*n+1024,receipt=600,control=128)
    return dict(**d,ram=sum(d.values()),mac=mac,params=mac+bias,weights=4*mac,biases=4*bias,
                scaling=8*layers[0],storage=4*(mac+bias)+8*layers[0]+512)

def lock():
    pins={str(p):digest(p) for p in map(Path,['phase7/design.py','phase7/PROTOCOL.md','phase7/run.py','results_v6/delivery.sha256'])}
    path=R/'lock.json'
    if path.exists(): require(json.loads(path.read_text())==pins,'frozen design changed')
    else:
        integrity()
        store(R/'inventory.json',panel())
        t=pd.DataFrame([dict(config=k,**costs(c)) for k,c in panel().items()])
        require(t.ram.max()<8192 and t.storage.max()<65536,'limits')
        store(R/'budget.csv',t)
        store(path,pins)

def plan(r,fit):
    key='_'.join(map(str,np.unique(r.d.users[fit])))+'.bin'
    for root in (S,R):
        f=root/'plans'/key
        if f.exists(): return joblib.load(f)
    a=anchors(r,fit)
    store(f,a)
    return a

def matrix(r,fit,c,seed):
    d=r.d
    idx,w=training(r,fit,plan(r,fit),c)
    ids=r.record[idx]
    x,y=r.x[c['rep']][idx],d.y[ids]
    if c.get('hard'):
        bags=Bags(r,fit)
        a,b=halves(d,fit)
        h=np.zeros(len(x))
        for tr,va in [(a,b),(b,a)]:
            mask=va[ids]&y
            h[mask]=bags.forest('soft',tr).predict_proba(x[mask])[:,1]
        w[y&(h<np.median(h[y]))]*=2
    if c.get('equal'):
        q=np.digitize(r.intensity[ids],r.bounds(fit),right=True)
        mass=w[y].sum()
        for j in range(3):
            z=y&(q==j)
            w[z]*=mass/(3*w[z].sum())
    if c.get('augment'):
        rng=np.random.default_rng(seed+991)
        raw=joblib.load(E/'filtered.bin',mmap_mode='r')
        z=np.array([raw[i][25*(j-r.start[i]):25*(j-r.start[i])+100] for i,j in zip(ids,idx)])
        z+=rng.normal(size=z.shape)*([.12]*3+[.02]*3)
        z+=rng.normal(size=(len(x),1,6))*([.15]*3+[.025]*3)
        x=np.vstack((x,vectors(z,c['rep'])))
        y,w=np.tile(y,2),np.tile(w,2)
    return x,y,w/w.mean()

def fitnet(r,fit,c,seed):
    start=time.perf_counter()
    d=r.d
    def net(n):
        return MLPClassifier(hidden_layer_sizes=c['shape'],alpha=c['alpha'],learning_rate_init=c['lr'],
            batch_size=c['batch'],max_iter=n,tol=c['tol'],activation=c['act'],solver=c['solver'],random_state=seed)
    n=c['limit']
    pilot=[]
    if c.get('early'):
        sub=d.m[fit & d.trial & d.y].groupby('ds').user.first()
        b=fit & d.m.user.isin(sub).to_numpy()
        a=fit & ~b
        d.check(a,b)
        if all((z & d.trial & d.y).any() for z in halves(d,a)):
            x,y,w=matrix(r,a,c,seed)
        else:
            empty={'soft':{},'sequence':{}}
            j,w=training(r,a,(Bags(r,a).base,empty),c)
            x,y=r.x[c['rep']][j],d.y[r.record[j]]
        sc=StandardScaler().fit(x,sample_weight=w)
        x=sc.transform(x)
        m=net(n)
        ids=d.ids(b)
        j,num=r.segment(c['rep'],ids)
        z=sc.transform(r.x[c['rep']][j])
        for t in range(1,n+1):
            m.partial_fit(x,y,classes=[False,True],sample_weight=w)
            if t%10==0:
                p=np.maximum.reduceat(m.predict_proba(z)[:,1],starts(num))
                pilot.append(float(np.mean((d.y[ids]-p)**2)))
                if len(pilot)>np.argmin(pilot)+4: break
        n=10*(int(np.argmin(pilot))+1)
    x,y,w=matrix(r,fit,c,seed)
    sc=RobustScaler().fit(x) if c.get('robust') else StandardScaler().fit(x,sample_weight=w)
    m=net(n)
    with warnings.catch_warnings(record=True) as msgs:
        warnings.simplefilter('always')
        m.fit(sc.transform(x),y,sample_weight=w)
    return dict(model=m,scale=sc,rep=c['rep'],order=names(c['rep']),family='MLP',config=c,seed=seed,
        log=dict(seconds=time.perf_counter()-start,epochs=m.n_iter_,limit=n,loss=m.loss_,pilot=pilot,
            curve=getattr(m,'loss_curve_',[]),warning=' '.join(str(v.message) for v in msgs)))

def threshold(p,w,level=.05):
    order=np.argsort(p)
    j=np.searchsorted(np.cumsum(w[order]),(1-level)*w.sum())
    return max(.4,np.nextafter(float(p[order[j]]),np.inf))

def calibrate(r,b,mask,level=.05):
    ids=r.d.ids(mask&~r.d.y)
    s,n=score(r,b,ids)
    v=next(temporal(s,n,[b['rule']]))[1]
    return threshold(np.maximum.reduceat(v,starts(n)),balanced(r.d.m.iloc[ids],False),level)



