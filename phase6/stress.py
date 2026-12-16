"""Reproducible software perturbations at the 50 Hz grid. No endpoint alarms."""
from .search import *
from .stream import rounded,filter_grid,vectors,history
from phase5e.temporal import release

CASES = ['reference','float32','noise','jitter','missing','quantized','offset','rotation']


def disturb(x,kind,seed):
    rng = np.random.default_rng(9900+int(seed))
    a = x.copy()
    if kind=='noise':
        a += rng.normal(size=x.shape)*np.array([.15]*3+[.025]*3)
    elif kind=='jitter':
        frac = rng.uniform(0,.25,(len(x)-1,1))
        a[1:] += frac*(x[:-1]-x[1:])
    elif kind=='quantized':
        a = np.rint(a/.1)*.1
    elif kind=='offset':
        a += np.array([.2,-.15,.1,.025,-.02,.015])
    elif kind=='rotation':
        c,s = np.cos(.73),np.sin(.73)
        a = (a.reshape(-1,3)@np.array([[c,s,0],[-s,c,0],[0,0,1]])).reshape(-1,6)
    elif kind=='missing':
        a[rng.random(len(x))<.001] = np.nan
    return a


def pieces(x,n):
    good = np.isfinite(x).all(1)
    starts = np.flatnonzero(good & ~np.r_[False,good[:-1]])
    ends = 1+np.flatnonzero(good & ~np.r_[good[1:],False])
    return [(i,j) for i,j in zip(starts,ends) if j-i>=n]


def test_case(kind):
    if done(S,'stress_'+kind):
        return
    with threadpool_limits(limits=1):
        grid = joblib.load(E/'grid.bin',mmap_mode='r')
        cfg = pd.read_csv(S/'finalists.csv').query("cell=='primary' and tag.str.startswith('pool')",engine='python')
        p = pd.read_csv(S/'pred.csv')
        out = []
        for row in cfg.itertuples():
            b = joblib.load(row.file)
            single = kind=='float32'
            if single:
                b = rounded(b)
            n = history(b['rep'])
            g = p[(p.tag==row.tag)&(p.cell=='primary')&(p.policy=='G')]
            ids,counts,vectors_list,bad = [],[],[],{}
            for i in g.id:
                x = disturb(grid[i],kind,i)
                bad[i] = int((~np.isfinite(x).all(1)).sum())
                for a,end in pieces(x,n):
                    y = filter_grid(x[a:end],single)
                    windows = y[np.arange(n,len(y)+1,25)[:,None]+np.arange(-n,0)]
                    vectors_list.append(windows)
                    counts.append(len(windows))
                    ids.append(i)
            fx = np.vstack([vectors(np.vstack(vectors_list[i:i+20]),b['rep'])
                            for i in range(0,len(counts),20)])
            z = predict(b,fx)
            if single:
                z = z.astype('f4')
            counts = np.array(counts)
            ev = next(temporal(z,counts,[row.rule]))[1]
            if single:
                ev = ev.astype('f4')
            raw = joblib.load(S/row.tag/'scores'/(row.choice+'.bin'))
            if kind=='reference':
                np.testing.assert_array_equal(ids,raw[0])
                np.testing.assert_allclose(z,raw[2],atol=1e-11)
            result = pd.DataFrame(dict(id=ids,peak=np.maximum.reduceat(ev,starts(counts)),
                hops=counts,changes=np.add.reduceat(((ev>=b['cut'])!=(raw[3]>=row.cut)).astype(int),
                    starts(counts)) if kind!='missing' else 0)).groupby('id').agg(
                peak=('peak','max'),changes=('changes','sum'),hops=('hops','sum'))
            q = g[['id','key','user','ds','fall','alarm','margin']].join(result,on='id')
            q['bad'] = q.id.map(bad)
            q['status'] = np.select([q.peak.isna(),q.bad>0],['unavailable','gap'],'complete')
            q['new'] = (q.peak>=b['cut']).astype('boolean').mask(q.peak.isna())
            q['newmargin'] = q.peak-b['cut']
            out.append(q.assign(case=kind))
        store(S/'stress'/(kind+'.csv'),pd.concat(out))
        mark(S,'stress_'+kind)


def main():
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(test_case,CASES))
    rows = []
    for c in CASES:
        a = pd.read_csv(S/'stress'/(c+'.csv'))
        v = a[a.status!='unavailable']
        rows.append(dict(case=c,trials=len(a),usable=len(v),gaps=(a.bad>0).sum(),
            sens=v.new[v.fall].mean(),spec=1-v.new[~v.fall].mean(),
            agreement=(v.new==v.alarm).mean(),hops=v.hops.sum(),
            hop_agreement=1-v.changes.sum()/v.hops.sum() if c!='missing' else np.nan,
            mae=(v.margin-v.newmargin).abs().mean(),auc=roc_auc_score(v.fall,v.newmargin)))
    store(S/'stress.csv',pd.DataFrame(rows))


if __name__=='__main__':
    main()

