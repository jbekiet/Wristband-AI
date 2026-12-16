"""Pointwise verification for all primary held-out predictions."""
from .search import *
from .stream import Stream


def main():
    with threadpool_limits(limits=1):
        g = joblib.load(E/'grid.bin',mmap_mode='r')
        rows = []
        for row in pd.read_csv(S/'finalists.csv').query("cell=='primary'").itertuples():
            target = S/row.tag/'live.json'
            if target.exists():
                rows.append(json.loads(target.read_text()))
                continue
            b = joblib.load(row.file)
            ids,n,s,v = joblib.load(S/row.tag/'scores'/(row.choice+'.bin'))
            trial,ev,scores = [],[],[]
            for i in ids:
                stream = Stream(b)
                h = []
                for x in g[i]:
                    q = stream.push(x)
                    if q['status']=='ready':
                        scores.append(q['score'])
                        ev.append(q['evidence'])
                        h.append(q['decision'])
                trial.append(any(h))
            error = np.abs(v-np.array(ev))
            high = np.asarray(ev)>=b['cut']
            require(np.array_equal(high,v>=b['cut']),'hop discrepancy')
            require(np.array_equal(trial,np.maximum.reduceat(v,starts(n))>=b['cut']),'record discrepancy')
            info = dict(tag=row.tag,windows=len(v),trials=len(trial),max_error=error.max(),
                score_error=np.max(np.abs(s-scores)),changed=0)
            rows.append(info)
            store(target,info)
            print(info,flush=True)
        store(S/'live.csv',pd.DataFrame(rows))
        mark(S,'live')


if __name__=='__main__':
    main()

