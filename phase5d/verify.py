"""Independent one-sample verification of every selected outer RF."""
from zipfile import ZipFile
import json
import joblib
import numpy as np
import pandas as pd
from phase5c.prepare import native,PRIOR
from phase5c.stream import SampleFeed,weda_blocks
from external4.frozen import require
from .features import Live,OUT,check


def main():
    check()
    config = pd.read_csv(OUT/'config.csv').query('selected')
    models = {c.fold:joblib.load(c.model) for c in config.itertuples()}
    p = pd.read_csv(OUT/'predictions.csv').query('selected')
    hops = pd.read_csv(OUT/'positive_hops.csv')
    lookup = {k:list(zip(g.seconds,g.edge)) for k,g in hops.groupby(['id','cell','rule'])}
    raw = joblib.load(PRIOR/'w_raw.joblib')
    trials = samples = ticks = 0
    with ZipFile('data/raw/FallAllD/archives/FallAllD__zip.zip') as z:
        for i,g in p.groupby('id'):
            a,b = g.sort_values('rule').itertuples(index=False)
            require(a.cell==b.cell and a.rule=='G' and b.rule=='P','pair')
            live = SampleFeed(Live(models[a.fold],a.cut-b.cut))
            blocks = native(z,a.key) if a.ds=='F' else weda_blocks(*raw[a.key])
            last = False
            gen,personal,values = [],[],[]
            for block in blocks:
                for sample in block:
                    result = live.push(sample)
                    samples += 1
                    if result['ready']:
                        t = 2+len(values)*.5
                        values.append(result['evidence'])
                        if result['issued']:
                            personal.append((t,result['edge']))
                        above = result['evidence']>=a.cut
                        if above:
                            gen.append((t,not last))
                        last = above
            require(len(values)==a.ticks,'ticks')
            for row,out in [(a,gen),(b,personal)]:
                require(out==lookup.get((i,a.cell,row.rule),[]),'edge '+a.key)
                np.testing.assert_allclose(row.margin,max(values)-row.cut if max(values)>=0 else -2,atol=1e-12)
            ticks += len(values)
            trials += 1
            if trials%500==0:
                print(trials,flush=True)
    require(trials==2884,'coverage')
    summary = dict(trials=trials,samples=samples,hops=ticks,mismatches=0)
    (OUT/'verification.json').write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=='__main__':
    main()

