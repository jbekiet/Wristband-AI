"""Custodian only. Verify data and form blind arrays without model inference."""
from pathlib import Path
from collections import defaultdict
import csv,json,sys
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pandas as pd
from .frozen import OUT,FIXED,WEIGHTS,check_hashes,require,digest,sha256,windows,forests

INV=Path("results_v4/inventory")
ARCHIVE=Path("data/raw/FallAllD/archives/FallAllD__zip.zip")
ORDER=[2,13,14,20,22,28,30,33]
KNOWN={
 "results_v4/inventory/inventory.sha256":"549305435452278cabd2726d2e5de2d2a2743c0b6006f3ea3cdd15c3cd566fb2",
 "results_v3/settings.csv":"7ea3068d2c517758ec7a684c81f6027e4d47d551e4f003e4c56ccc06e8ff6a49",
 "results_v3/profiles.csv":"247f501be44bfa92c95c8982106ddad416e68732b7c328128425ed1c78010f23",
 "phase2/signal.py":"8464b5372b95b8ee170a5e2020441e581be6c38672d5c7cc495f26c7d51e8350",
 "phase3/core.py":"244b454254d8e14a42f5b93aed9d5a29c5f362d79afcc54eecc645281fb2e1e1",
 "fallband/data.py":"2cb34b78c5fc03c89970c3b6f7d9f35adbaa07cb6b1fc17b879c3db886a84576"}


def verify_sources():
    check_hashes({**KNOWN,**WEIGHTS})
    for name in ("inventory","sources"):
        for line in (INV/(name+".sha256")).read_text().splitlines():
            h,p=line.split("  ",1)
            check_hashes({p:h})
    settings=pd.read_csv("results_v3/settings.csv",dtype=str)
    profiles=pd.read_csv("results_v3/profiles.csv",dtype=str)
    for k,f in FIXED.items():
        forests(k)
        for run,col in [("direct_personal","base"),("control_depth7","deep")]:
            v=settings[(settings.fold==str(k))&(settings.run==run)]
            require(float(v.base.item())==f[col],"Frozen threshold mismatch")
        g=profiles[(profiles.fold==str(k))&(profiles.run=="direct_personal")]
        require(len(g)==5 and set(g.policy)=={f["policy"]},"Profile rule")
        for r in g.itertuples():
            require([float(r.center0),float(r.center1)]==f["centers"],"Profile centers")


def partition():
    w=pd.read_csv(INV/"wrist_components.csv")
    s=pd.read_csv(INV/"shared_segments.csv")
    require(len(w)==w.key.nunique()==2515 and len(s)==1680,"Inventory size")
    require(((w.device=="D2")&(w.A_rows==4760)&(w.G_rows==4760)&w.missing.isna()).all(),"Incomplete D2")
    require(((w.activity.between(1,44)&(w.label=="ADL")) |
             (w.activity.between(101,135)&(w.label=="fall"))).all(),"Invalid class")
    graph=defaultdict(set)
    for a,b in zip(s["first"],s["second"]):
        graph[a].add(b)
        graph[b].add(a)
    found={}
    for key in sorted(w.key):
        if key in found:
            continue
        todo=[key]
        while todo:
            v=todo.pop()
            if v not in found:
                found[v]=key
                todo.extend(graph[v])
    require(len(found)==2515 and (w.key.map(found)==w.component_1).all(),"Connectivity mismatch")
    require(w.groupby("component_1")[["subject","label"]].nunique().max().max()==1,"Mixed group")
    w["order"]=w.activity.map({a:j for j,a in enumerate(ORDER)}).fillna(99).astype(int)
    choices=w[w.order<99].sort_values(["subject","order","trial"]).drop_duplicates(["subject","activity"])
    selected=choices.drop_duplicates("component_1")
    require(len(choices)==99 and len(selected)==89 and (choices.label=="ADL").all(),"Enrollment mismatch")
    w["candidate"]=w.key.isin(choices.key)
    w["role"]=np.where(w.component_1.isin(choices.component_1),"reserved","test")
    w.loc[w.key.isin(selected.key),"role"]="enroll"
    test=w[w.role=="test"]
    require(test.label.value_counts().to_dict()=={"ADL":1609,"fall":523} and
            len(test)==2132 and test.subject.nunique()==13 and test.component_1.nunique()==1200
            and test[test.label=="fall"].subject.nunique()==9,"Projected test inventory differs")
    require(w.groupby("component_1").role.apply(lambda g:("test" in g.values) and
            (g!="test").any()).sum()==0 and not test.candidate.any(),"Split overlap")
    require(set(selected.subject)==set(test.subject),"Missing wearer")
    return w,s


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    require(not (OUT/"freeze.json").exists(),"Already frozen")
    verify_sources()
    w,s=partition()
    with (INV/"files.csv").open() as file:
        hashes={r["file"]:r["sha256"] for r in csv.DictReader(file) if r["device"]=="D2"}
    signals={}
    with ZipFile(ARCHIVE) as z:
        require(len(z.namelist())==26420,"Unexpected archive")
        for r in w.itertuples():
            require(r.key==f"{r.subject}_D2_A{r.activity:03}_T{r.trial:02}","Key mismatch")
            parts=[]
            for k in ("A","G"):
                name=r.key+"_"+k+".dat"
                raw=z.read("FallAllD/"+name)
                require(sha256(raw).hexdigest()==hashes[name],"Raw sensor mismatch")
                x=np.loadtxt(BytesIO(raw),delimiter=",",dtype=np.int32,comments=None)
                require(x.shape==(4760,3) and x.min()>=-32768 and x.max()<=32767,"Sensor bounds")
                parts.append(x)
            signals[r.key]=np.column_stack(parts).astype("<i2")
    for a,b,i,j,n in s.itertuples(index=False,name=None):
        require(np.array_equal(signals[a][i:i+n],signals[b][j:j+n]),"Shared samples mismatch")
    w["token"]=[sha256(x.tobytes()).hexdigest() for x in signals.values()]
    require(w.token.nunique()==2515,"Duplicate recording")
    w["wearer"]=w.subject.map(lambda u:sha256(("external-"+u).encode()).hexdigest()[:16])
    require(w.wearer.nunique()==13,"Wearer collision")
    w.to_csv(OUT/"custodian.csv",index=False)
    for role in ("enroll","test"):
        part=w[w.role==role].sort_values(["wearer","order"] if role=="enroll" else ["token"])
        x=np.stack([windows(signals[k]) for k in part.key])
        require(x.shape==(len(part),37,20) and np.isfinite(x).all(),"Feature geometry")
        np.savez(OUT/(role+".npz"),x=x,token=part.token.to_numpy(str),wearer=part.wearer.to_numpy(str))
    print(w.groupby(["role","label"]).size())
    print("Validated source hashes, graph, archive rows, split, blind windows and model identity.")


if __name__=="__main__":
    main()

