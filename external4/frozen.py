"""Fixed transfer functions. No external metadata used in model decisions."""
from pathlib import Path
from hashlib import sha256,file_digest
import json
import joblib
import numpy as np
from scipy.signal import butter,sosfilt,sosfilt_zi
from phase2.signal import FILTER,filtered,extract,NAMES
from phase3.core import Profile,POLICIES

OUT=Path("results_v4/external")
FOLDS=(1,4)
RUNS=("V2","Depth7","Personal")
AA=butter(10,14,fs=238,output="sos")
SCALE=np.array([.000244*9.81]*3+[.07*np.pi/180]*3)
TIMES=np.arange(4,41)*.5
FIXED={
    1:dict(base=.8057133758818131,deep=.8185240368525581,policy="context-2-10",
           centers=[.4840326176173009,.619192994322501],nodes=[1520,2238]),
    4:dict(base=.879124538671959,deep=.8429508240561819,policy="percentile-0.9-4",
           centers=[.7513959518345569,.7513959518345569],nodes=[1532,2338])}
WEIGHTS={
 "results_v2/models/RF-1.joblib":"3c5996cf75f964e2c3fc6d1e4965bb4101c715374fad8d6c0dde58097168c2f6",
 "results_v2/models/RF-4.joblib":"8f69f805fba40ff0ee768ae9e9e18e27bd410c2f9d97c96fe858300bb77e8210",
 "results_v3/models/fold1-depth7.joblib":"c0f14834bfee641566349d01b8c42926dc31af5065fb7b5cc1ba4902fb16f193",
 "results_v3/models/fold4-depth7.joblib":"a28d26c9291d0588991ab85f5c879f359ae9142846f14ebcc65d75fc5a54b275"}


def require(condition,msg):
    if not condition:
        raise ValueError(msg)


def digest(p):
    with Path(p).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def check_hashes(mapping):
    for p,h in mapping.items():
        require(digest(p)==h,"Hash mismatch "+str(p))


def forests(fold):
    a=f"results_v2/models/RF-{fold}.joblib"
    b=f"results_v3/models/fold{fold}-depth7.joblib"
    check_hashes({p:WEIGHTS[p] for p in (a,b)})
    original=joblib.load(a)
    require(original["threshold"]==FIXED[fold]["base"],"Original threshold")
    models=original["models"]["RF"],joblib.load(b)
    for m,depth,n in zip(models,(6,7),FIXED[fold]["nodes"]):
        require(m.n_features_in_==20 and m.classes_.tolist()==[False,True]
                and m.max_depth==depth and len(m.estimators_)==16 and
                sum(t.tree_.node_count for t in m.estimators_)==n,"Model structure")
    return models


def fresh(fold):
    f=FIXED[fold]
    return Profile(POLICIES[f["policy"]],f["base"],tuple(f["centers"]))


def to50(raw):
    # Sample n arrives at n/238 (one-based). Emit only completed half-second blocks.
    require(raw.ndim==2 and raw.shape[1]==6 and len(raw)>=119,"Input shape")
    blocks=len(raw)//119
    si=raw[:119*blocks]*SCALE
    x=sosfilt(AA,si,axis=0,zi=sosfilt_zi(AA)[:,:,None]*si[0])[0]
    # At output k/50 use its bracketing input samples, both available at block close.
    i,r=divmod(np.arange(1,25*blocks+1)*119,25)
    return x[i-1]+(r[:,None]/25)*(x[i-1+(r>0)]-x[i-1])


def windows(raw):
    y=to50(raw)
    low=filtered(y)
    ends=(np.arange(4,len(y)//25+1)*25+1)//2
    return extract(low[ends[:,None]+np.arange(-50,0)],25)


def lock_payload():
    return dict(models=WEIGHTS,parameters=FIXED,features=NAMES,scale=SCALE.tolist(),
                first_filter=AA.tolist(),second_filter=FILTER.tolist(),decisions=TIMES.tolist())


def locked():
    file=OUT/"freeze.json"
    require(digest(file)==(OUT/"freeze.sha256").read_text().strip(),"Freeze checksum")
    lock=json.loads(file.read_text())
    require(lock["config"]==json.loads(json.dumps(lock_payload())),"Changed settings")
    check_hashes(lock["hashes"])
    return lock

