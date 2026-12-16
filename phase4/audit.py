"""FallAllD inventory only. No model dependencies, feature extraction or inference."""
import csv
import re
from collections import Counter,defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from ingest import MAIN,ROOT,OUT

HZ = dict(A=238,G=238,M=80,B=10)
SCALES = dict(A=.000244*9.81,G=.07*np.pi/180)
PLAN = [2,13,14,20,22,28,30,33]
LABELS = set(range(1,45)) | set(range(101,136))
PAT = re.compile(r"(S\d{2})_(D[123])_A(\d{3})_T(\d{2})_([AGMB])\.dat")


def save(name,rows,cols=None):
    with (OUT/(name+".csv")).open("w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f,fieldnames=cols or list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def examine(raw,k):
    d = dict(bytes=len(raw),sha256=sha256(raw).hexdigest())
    x = np.loadtxt(BytesIO(raw),delimiter=",",ndmin=2,comments=None)
    n,c = x.shape
    if c!=(2 if k=="B" else 3) or n==0 or not np.isfinite(x).all():
        raise ValueError("bad geometry or non-finite")
    if len(raw.splitlines())!=n:
        raise ValueError("blank lines")
    if k!="B" and (x.min() < -32768 or x.max()>32767 or not np.equal(x,np.trunc(x)).all()):
        raise ValueError("not signed 16-bit integers")
    d.update(rows=n,columns=c,hz_nominal=HZ[k],seconds_nominal=n/HZ[k],
             raw_min=x.min(),raw_max=x.max(),zero_axes=int(np.all(x==0,axis=0).sum()))
    if k in SCALES:
        same = (x[1:]==x[:-1]).all(axis=1)
        run = np.diff(np.r_[0,1+np.flatnonzero(~same),n]).max()
        d.update(rail_rows=int(((x==-32768)|(x==32767)).any(axis=1).sum()),
                 zero_rows=int((x==0).all(axis=1).sum()),max_identical_run=int(run),
                 constant_axes=int((np.ptp(x,axis=0)==0).sum()),
                 si_median_norm=float(np.median(np.linalg.norm(x,axis=1))*SCALES[k]),
                 canonical_sha256=sha256(x.astype("<i2").tobytes()).hexdigest())
    return d


def audit():
    label_script=(ROOT/"official_scripts/scripts/ActivityID2Str.m").read_text()
    labels={int(i):s for i,s in re.findall(r"case\s+(\d+)\s+res=\s*\[res\s*'([^']+)",label_script)}
    assert set(labels)==LABELS
    issues,entries,recordings,gaps=[],[],{},[]
    groups = defaultdict(dict)
    same = defaultdict(list)
    def note(key,kind,reason,detail):
        issues.append(dict(key=key,level=kind,reason=reason,detail=detail))
    hashes = {Path(path).name:h for h,path in (line.split("  ",1) for line in
              (OUT/"extracted.sha256").read_text().splitlines()) if path.endswith(".dat")}
    assert {f.name for f in (ROOT/"recordings/FallAllD").iterdir()}==set(hashes)
    with ZipFile(ROOT/"archives"/MAIN) as z:
        for i,info in enumerate(z.infolist(),1):
            name = Path(info.filename).name
            raw = z.read(info)
            assert hashes[name]==sha256(raw).hexdigest()
            match = PAT.fullmatch(name)
            if not match:
                note(name,"error","filename","unrecognized")
                continue
            u,dev,a,t,k = match.groups()
            a,t=int(a),int(t)
            key = name[:-6]
            entry = dict(key=key,subject=u,device=dev,activity=a,trial=t,sensor=k,file=name)
            if not (1<=int(u[1:])<=15 and a in LABELS and t>0):
                note(name,"error","metadata","invalid subject, activity or trial")
            if k in groups[key]:
                raise ValueError("duplicate key "+key)
            groups[key][k] = entry
            entries.append(entry)
            try:
                entry.update(examine(raw,k))
            except ValueError as e:
                note(name,"error","malformed",str(e)[:150])
                continue
            if entry["rows"]!=20*HZ[k]:
                note(name,"length","nonstandard length",entry["rows"])
            if k=="G" and max(abs(entry["raw_min"]),abs(entry["raw_max"]))*0.07>2000:
                note(name,"review","above nominal gyro range","peak dps "+str(round(max(abs(entry["raw_min"]),abs(entry["raw_max"]))*0.07,2)))
            if k in SCALES:
                same[k,entry["canonical_sha256"]].append(name)
                for field,limit in [("rail_rows",1),("constant_axes",1),("max_identical_run",HZ[k])]:
                    if entry[field]>=limit:
                        note(name,"review",field,entry[field])
            if i%5000==0:print(i,flush=True)
    for (k,h),names in same.items():
        if len(names)>1:
            for name in names:
                note(name,"review","same sensor values"," ".join(names))
    duplicates = defaultdict(list)
    for row in entries:
        if "sha256" in row:
            duplicates[row["sha256"]].append(row["file"])
    for names in duplicates.values():
        if len(names)>1:
            note(names[0],"review","byte-identical files"," ".join(names))
    save("files",entries)
    seen = defaultdict(set)
    pairs = defaultdict(list)
    for key,g in sorted(groups.items()):
        first = next(iter(g.values()))
        u,dev,a,t = [first[k] for k in ("subject","device","activity","trial")]
        seen[u,dev,a].add(t)
        miss = "".join(sorted(set(HZ)-g.keys()))
        if miss:
            note(key,"error","missing sensors",miss)
        r = dict(key=key,subject=u,device=dev,activity=a,trial=t,label="fall" if a>=101 else "ADL",
                 missing=miss,**{k+"_rows":g.get(k,{}).get("rows") for k in HZ})
        recordings[key]=r
        if r["A_rows"]!=r["G_rows"]:
            note(key,"error","unequal A/G rows",str((r["A_rows"],r["G_rows"])))
        if all("canonical_sha256" in g.get(k,{}) for k in "AG"):
            pairs[tuple(g[k]["canonical_sha256"] for k in "AG")].append(key)
    for names in pairs.values():
        if len(names)>1:
            for name in names:
                note(name,"review","same A/G pair"," ".join(names))
    save("recordings",list(recordings.values()))
    save("issues",issues,["key","level","reason","detail"])
    for (u,dev,a),ts in sorted(seen.items()):
        for t in sorted(set(range(1,max(ts)+1))-ts):
            gaps.append(dict(subject=u,device=dev,activity=a,absent_trial=t))
    save("trial_gaps",gaps,["subject","device","activity","absent_trial"])
    users,coverage=[],[]
    for n in range(1,16):
        u = f"S{n:02}"
        def count(dev,activities):
            return sum(len(seen[u,dev,a]) for a in activities)
        users.append(dict(subject=u,neck=count("D1",LABELS),waist=count("D3",LABELS),
           wrist=count("D2",LABELS),wrist_ADL=count("D2",range(1,45)),wrist_fall=count("D2",range(101,136)),
           absent_planned_ids=" ".join(f"A{a:03}" for a in PLAN if not seen[u,"D2",a])))
        for a in sorted(LABELS):
            coverage.append(dict(subject=u,activity=a,description=labels[a],
                       **{d:len(seen[u,d,a]) for d in ("D1","D2","D3")}))
    save("subjects",users)
    save("coverage",coverage)
    save("activities",[dict(activity=a,description=labels[a],category="fall" if a>=101 else "ADL",
                          **{d:sum(r[d] for r in coverage if r["activity"]==a) for d in ("D1","D2","D3")})
                       for a in sorted(LABELS)])
    print("issues",Counter(i["reason"] for i in issues))
    print("row counts",Counter((r["sensor"],r.get("rows")) for r in entries).most_common(20))


if __name__=="__main__":
    audit()

