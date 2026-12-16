"""Reconstruct signals from archives and verify the original feature matrices."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import joblib
import numpy as np
import pandas as pd
from scipy.signal import sosfilt, sosfilt_zi, butter
from external4.frozen import OUT, AA, SCALE, locked, digest, require
from phase2.signal import ROOT, reconstruct, filtered, extract
from phase3.core import Profile, POLICIES

DEST = Path('results_v5a')
MAP = dict(F01=[103], F03=[107], F04=[101], F05=[117], F06=[129],
           F07=[130], F08=[131], D01=[20,22], D02=[24,25], D03=[30,33],
           D05=[15], D07=[23], D08=[26], D09=[12], D10=[2])
REV = {i:k for k,v in MAP.items() for i in v}


def integrity():
    locked()
    for line in (OUT/'delivery.sha256').read_text().splitlines():
        h, path = line.split(maxsplit=1)
        require(digest(path)==h, path)


def grid(x, hz):
    # Identical pre-filtered signal, sample at 40 or 50, then emulate receipt blocks.
    i,r = divmod(np.arange(1,len(x)//119*hz//2+1)*119,hz//2)
    return x[i-1]+(r[:,None]/(hz//2))*(x[i-1+(r>0)]-x[i-1])


def stretch(x):
    j = np.linspace(0,19,25)
    z = x.reshape(-1,20,6)
    a = z[:,j.astype(int)]
    return (a+(j%1)[:,None]*(z[:,np.ceil(j).astype(int)]-a)).reshape(-1,6)


def windows(x):
    y = filtered(x)
    ends = (np.arange(4,len(x)//25+1)*25+1)//2
    return y, y[ends[:,None]+np.arange(-50,0)]


def features(x):
    return extract(windows(x)[1],25)


def record(info,a,g,x,ref,variants):
    y,w = windows(x)
    f = extract(w,25)
    np.testing.assert_allclose(f,ref,rtol=1e-6,atol=1e-6)
    peak = f[:,1].argmax()
    # One shape-only representation, invariant to separate constant sensor gains.
    u = w[[peak]].copy()
    for sl,target in [(slice(0,3),9.81),(slice(3,6),1.)]:
        u[:,:,sl] *= target/max(1e-9,np.sqrt((u[:,:,sl]**2).sum(2).mean()))
    for name,z in [('raw_a',a),('raw_g',g),('a50',x[:,:3]),('a25',y[:,:3]),('g25',y[:,3:]),
                   ('jerk25',25*np.diff(y[:,:3],axis=0))]:
        mag = np.linalg.norm(z,axis=1)
        for suffix,v in zip(['50','95','max'],np.quantile(mag,[.5,.95,1])):
            info[name+suffix] = v
    for name,z in [('acc',a),('gyro',g)]:
        info[name+'_tenths'] = (abs(z*10-np.rint(z*10))<1e-7).mean()
    info.update(count=len(w),peak=peak,turn_deg=np.degrees(np.arccos(
        np.clip(1-f[peak,9],-1,1))))
    return info,f,extract(u,25)[0],{k:features(v) for k,v in variants.items()}


def weda():
    rows,batches = joblib.load('results_v2/windows.joblib')
    b = batches['low25',2]
    profiles = pd.read_csv('results_v3/profiles.csv')
    profiles = profiles.query("run=='direct_personal'").set_index('user')
    accepted = {}
    for k,group in profiles.groupby('fold'):
        model = joblib.load(f'results_v2/models/RF-{k}.joblib')['models']['RF']
        for user,p in group.iterrows():
            profile = Profile(POLICIES[p.policy],p.base,(p.center0,p.center1))
            for i in np.flatnonzero((b.user==user)&b.enroll):
                v = b.x[b.begin[i]:b.begin[i]+b.count[i]]
                accepted[i] = profile.commit(model.predict_proba(v)[:,1],v[:,4],
                    verified=True,firmware=False,suspected=False,pending=False)
            require(profile.accepted==p.accepted,'enrollment')
            np.testing.assert_allclose([profile.cut(0),profile.cut(1)],[p.quiet,p.active])
    for i,r in enumerate(rows):
        if b.enroll[i] and not accepted[i]:
            continue
        a,g = [np.loadtxt(ROOT/'50Hz'/(r['key']+'_'+s+'.csv'),delimiter=',',skiprows=1)
               for s in ['accel','gyro']]
        n = int(2*min(r['accel_seconds'],r['gyro_seconds']))
        x = np.column_stack([reconstruct(z,n)[0] for z in (a,g)])
        variants = {}
        if b.groups[i] in (1,4) and not b.enroll[i]:
            # Retrospective regular order, ignoring packet boundaries and jitter.
            variants['uniform'] = np.column_stack([
                np.interp(np.arange(25*n)/50,np.arange(len(z))*z[-1,0]/(len(z)-1),axis)
                for z in (a,g) for axis in z[:,1:].T])
        info = dict(dataset='W',key=r['key'],user='W'+str(r['user']),fold=b.groups[i],
            activity=r['activity'],shared=r['activity'] if r['activity'] in MAP else '',
            fall=r['fall'],enroll=b.enroll[i],component=r['key'],hz=r['accel_hz'],gyro_hz=r['gyro_hz'])
        yield record(info,a[:,1:],g[:,1:],x,b.x[b.begin[i]:b.begin[i]+b.count[i]],variants)


def external():
    c = pd.read_csv(OUT/'custodian.csv').set_index('token')
    require(not set(c[c.role=='test'].component_1)&set(c[c.role!='test'].component_1),'overlap')
    ok = pd.read_csv(OUT/'enrollment.csv').groupby('token').accepted.all()
    with ZipFile('data/raw/FallAllD/archives/FallAllD__zip.zip') as z:
        for role in ['enroll','test']:
            cache = np.load(OUT/(role+'.npz'))
            for token,ref in zip(cache['token'],cache['x'],strict=True):
                r = c.loc[token]
                require(r.role==role,'split')
                if role=='enroll' and not ok[token]:
                    continue
                raw = np.column_stack([np.loadtxt(BytesIO(z.read(f'FallAllD/{r.key}_{s}.dat')),
                                        delimiter=',',dtype=np.int16) for s in ('A','G')])
                si = raw*SCALE
                y = sosfilt(AA,si,axis=0,zi=sosfilt_zi(AA)[:,:,None]*si[0])[0]
                x = grid(y,50)
                v = grid(y,40)
                variants = dict(rate40=stretch(v),rounded=x.round(1),
                                both=stretch(v.round(1))) if role=='test' else {}
                info = dict(dataset='F',key=r.key,user=r.subject,fold=-1,
                    activity=r.activity,shared=REV.get(r.activity,''),fall=r.label=='fall',
                    enroll=role=='enroll',component=r.component_1,hz=238,gyro_hz=238)
                if role=='test':
                    direct = butter(10,8,fs=238,output='sos')
                    alt = sosfilt(direct,si[:,:3],axis=0,zi=sosfilt_zi(direct)[:,:,None]*si[0,:3])[0]
                    info.update(aa_peak=np.linalg.norm(y[:,:3],axis=1).max(),
                                direct8_peak=np.linalg.norm(alt,axis=1).max())
                yield record(info,si[:,:3],si[:,3:],x,ref,variants)


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    integrity()
    data = list(weda())
    print('WEDA verified',len(data),flush=True)
    data.extend(external())
    meta = pd.DataFrame([r[0] for r in data])
    print(meta.groupby(['dataset','enroll','fall']).size())
    meta.to_csv(DEST/'signals.csv',index=False)
    joblib.dump(data,DEST/'diagnostics.joblib')


