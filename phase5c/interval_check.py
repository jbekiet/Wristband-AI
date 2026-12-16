"""Post hoc WEDA interval coverage. No latency inference or threshold changes."""
import numpy as np
import pandas as pd
import joblib
from phase2.signal import ROOT
from phase5b.core import Inputs
from .run import Replay
from .prepare import OUT
from .stream import RATES


def main():
    d = Inputs()
    replays = {rate:Replay(d,rate) for rate in RATES}
    meta = pd.read_csv(OUT/'selected.csv').query("ds=='W' and fall")
    ann = pd.read_csv(ROOT/'fall_timestamps.csv').set_index('filename')
    rows = []
    for config in pd.read_csv(OUT/'config.csv').query('selected').itertuples():
        rate,path = config.cell.split('-')
        r = replays[rate]
        mask = (d.fold==config.fold)&(d.ds=='W')&d.trial
        s = r.scores(joblib.load(config.model)['model'],'peak' if path=='single' else 'top3',mask)
        t,first,evidence = r.evidence(s,path)
        for v in meta[meta.fold==config.fold].itertuples():
            a,b = ann.loc[v.key,['start_time','end_time']]
            idx = r.start[v.id]+np.arange(r.n[v.id])
            times = 2+.5*r.tick[idx]
            inside = idx[(times>=a)&(times<=b)]
            high = evidence[inside]>=v.cut
            assert high.any()==v.in_interval
            rows.append(dict(key=v.key,rule=v.rule,cell=config.cell,hops=len(inside),
                trigger=t[inside].any(),pass_inside=(first[inside]>=v.cut).any(),
                positive=high.any(),edge=v.on_edge))
    pd.DataFrame(rows).to_csv(OUT/'weda_intervals.csv',index=False)


if __name__=='__main__':
    main()

