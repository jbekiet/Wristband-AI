"""Rounded coefficient comparison on cached features, paired by recording."""
from .search import *
from .stream import rounded


def main():
    with threadpool_limits(limits=1):
        r = dataset()
        rows = []
        for row in pd.read_csv(S/'finalists.csv').itertuples():
            b = rounded(joblib.load(row.file))
            ids,n,s,v = joblib.load(S/row.tag/'scores'/(row.choice+'.bin'))
            approx,_ = score(r,b,ids)
            z = next(temporal(approx.astype('f4'),n,[row.rule]))[1].astype('f4')
            exact = joblib.load(row.file)['cut']
            change = (z>=b['cut'])!=(v>=exact)
            peaks = np.maximum.reduceat(z,starts(n))
            orig = np.maximum.reduceat(v,starts(n))
            rows.append(dict(tag=row.tag,cell=row.cell,choice=row.choice,hops=len(s),
                hop_agreement=1-change.mean(),record_agreement=((peaks>=b['cut'])==(orig>=exact)).mean(),
                mae=np.abs(s-approx).mean(),maximum=np.abs(s-approx).max()))
        store(S/'precision.csv',pd.DataFrame(rows))
        mark(S,'precision')


if __name__=='__main__':
    main()

