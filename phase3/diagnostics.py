"""Frozen score diagnostics. Never imported by the training stages."""
import joblib
import numpy as np
import pandas as pd
from phase2.signal import ROOT,SETS,NAMES,reconstruct,filtered,extract
from .core import OUT,MODELS,POLICIES,data,Replay

FOCUS = ["direct_general","direct_personal","fp05_general","fp05_personal"]


def thin(key,seconds):
    blocks = int(2*seconds)
    axes = []
    for s in ("accel","gyro"):
        raw = np.loadtxt(ROOT/"50Hz"/(key+"_"+s+".csv"),delimiter=",",skiprows=1)
        keep = np.arange(len(raw))%5!=4
        axes.append(reconstruct(raw[keep],blocks)[0])
    y = filtered(np.column_stack(axes))
    end = (25*np.arange(4,blocks+1)+1)//2
    return extract(y[end[:,None]+np.arange(-50,0)],25)


def main():
    rows,b = data()
    settings = pd.read_csv(OUT/"settings.csv")
    pred = pd.read_csv(OUT/"predictions.csv")
    errors,stress = [],[]
    for o in range(5):
        tests = np.flatnonzero((b.groups==o)&~b.enroll)
        reduced = {i:thin(rows[i]["key"],b.end[i]) for i in tests if not b.fall[i]}
        for label in FOCUS:
            s = settings[(settings.run==label)&(settings.fold==o)].iloc[0]
            cfg = MODELS[s.model]
            model = joblib.load(OUT/"models"/f"fold{o}-{s.model}.joblib")
            r = Replay(b,model,cfg,(o+1)%5,o)
            people = r.enroll_profiles(s.q,POLICIES[s.policy])
            expected = pred[pred.run==label].set_index("key")
            for i in tests:
                key = rows[i]["key"]
                p = people[b.user[i]]
                sl = r.span(i)
                margin = p.predict(r.scores[sl],r.gyro[sl])
                point = np.where(b.strict[sl],margin,-np.inf).argmax()
                peak = margin[point]
                np.testing.assert_allclose(expected.loc[key,"margin"],peak,atol=1e-7)
                if not b.fall[i]:
                    x = reduced[i]
                    thinned = model.predict_proba(x[:,SETS[cfg.features]])[:,1]
                    after = p.predict(thinned,x[:,4]).max()
                    stress.append(dict(run=label,key=key,original=peak,thinned=after,
                                       alarm=peak>=0,thinned_alarm=after>=0))
                if key[:3] in ("D02","D08","F05","F06","F07","F08"):
                    errors.append(dict(run=label,user=b.user[i],key=key,activity=key[:3],
                         error=bool((peak>=0)!=b.fall[i]),margin=peak,
                         active_windows=int(((margin>=0)&b.strict[sl]).sum()),
                         score=r.scores[sl][point],cutoff=r.scores[sl][point]-peak,
                         **dict(zip(NAMES,b.x[sl][point]))))
    df = pd.DataFrame(errors)
    df.to_csv(OUT/"error_windows.csv",index=False)
    df.groupby(["run","activity","error"]).median(numeric_only=True).to_csv(OUT/"error_medians.csv")
    sd = pd.DataFrame(stress)
    sd.to_csv(OUT/"density.csv",index=False)
    assert (sd.groupby("run").size()==402).all()
    print(sd.groupby("run")[["alarm","thinned_alarm"]].sum())
    paired = pred.pivot(index=["key","user","activity","fall"],columns="run",values="alarm")
    pairs = []
    for a,c in [("direct_general","direct_personal"),("fp05_general","fp05_personal"),
                ("hyb_LR","hyb_global"),("hyb_global","hyb_personal"),("direct_general","hyb_LR")]:
        subset = paired[[a,c]].reset_index()
        for (fall,first,second),group in subset.groupby(["fall",a,c]):
            pairs.append(dict(first=a,second=c,fall=fall,first_alarm=first,second_alarm=second,
                              trials=len(group),people=group.user.nunique()))
    pd.DataFrame(pairs).to_csv(OUT/"transitions.csv",index=False)


if __name__=="__main__":
    main()

