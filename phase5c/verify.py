"""Cross-check every selected positive hop against an incremental sample feed."""
from zipfile import ZipFile
import json
import pandas as pd
import numpy as np
import joblib
from external4.frozen import require
from .stream import Detector,SampleFeed,weda_blocks
from .prepare import OUT,PRIOR,native,check


def main():
    check()
    cfg = pd.read_csv(OUT/'config.csv').query('selected')
    predicted = pd.read_csv(OUT/'predictions.csv').query('selected')
    pos = pd.read_csv(OUT/'positive_hops.csv')
    truth = {k:list(zip(g.seconds,g.edge)) for k,g in pos.groupby(['id','cell','rule'])}
    models = {r.fold:joblib.load(r.model)['model'] for r in cfg.itertuples()}
    raw = joblib.load(PRIOR/'w_raw.joblib')
    trials = samples = ticks = active = 0
    with ZipFile('data/raw/FallAllD/archives/FallAllD__zip.zip') as z:
        for i,g in predicted.groupby('id'):
            a,b = g.sort_values('rule').itertuples(index=False)
            require(a.cell==b.cell and a.rule=='G' and b.rule=='P','pair')
            rate,path = a.cell.split('-')
            live = SampleFeed(Detector(rate,path,models[a.fold],b.cut))
            blocks = native(z,a.key) if a.ds=='F' else weda_blocks(*raw[a.key])
            previous = False
            gen,personal = [],[]
            values = []
            for block in blocks:
                for sample in block:
                    result = live.push(sample)
                    samples += 1
                    if not result['ready']:
                        continue
                    active += int(result['trigger'])
                    tick = 2+len(values)*.5
                    values.append(result['evidence'])
                    if result['issued']:
                        personal.append((tick,result['edge']))
                    high = result['evidence']>=a.cut
                    if high:
                        gen.append((tick,not previous))
                    previous = high
            require(len(values)==a.ticks,'ticks')
            require(personal==truth.get((i,a.cell,'P'),[]),'personal replay '+a.key)
            require(gen==truth.get((i,a.cell,'G'),[]),'global replay '+a.key)
            for row in [a,b]:
                np.testing.assert_allclose(row.margin,max(values)-row.cut if max(values)>=0 else -2,
                                           atol=1e-12)
            ticks += len(values)
            trials += 1
            if trials%500==0:
                print(trials,flush=True)
    require(trials==2884,'coverage')
    audit = dict(trials=trials,samples=samples,hops=ticks,active=active,mismatches=0)
    (OUT/'verification.json').write_text(json.dumps(audit,indent=2))
    print(audit)


if __name__=='__main__':
    main()

