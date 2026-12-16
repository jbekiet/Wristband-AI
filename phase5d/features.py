"""Incremental Wide50 event detector and replay cache. No annotation dependencies."""
from pathlib import Path
from zipfile import ZipFile
import joblib
import numpy as np
from phase2.signal import extract,NAMES
from phase5c.prepare import check as previous_check,native,PRIOR
from phase5c.stream import Ring,combine,weda_blocks
from phase5b.core import Inputs
from external4.frozen import digest,require

OUT = Path('results_v5d')
OLD = Path('results_v5c')
BLOCK = ['min','max','std','gyro_avg','gyro_max','duration','step']
EXTRA = [f'q{i}_{name}' for i in range(4) for name in BLOCK]+[
    'turn01','turn12','turn23','turn13','turn03','gyro_rise','gyro_drop','std_rise',
    'std_drop','center_contrast','recovery_ratio','unload_ratio']


def check():
    previous_check()
    for line in (OLD/'delivery.sha256').read_text().splitlines():
        h,p = line.split('  ',1)
        require(digest(p)==h.lower(),p)
    require((OUT/'protocol.sha256').read_text().strip().lower()==digest('phase5d/PROTOCOL.md'),'protocol')


def event(w,soft=False):
    """Rows are independent trailing 100 x 6 samples. q2 is the putative event."""
    if soft:
        w = w.copy()
        rms = np.sqrt((w[:,:,:3]**2).sum(2).mean(1))
        w[:,:,:3] *= (9.81/np.maximum(rms,1e-9))[:,None,None]
    physical = extract(w,50)
    q = w.reshape(-1,4,25,6)
    a = q[:,:,:,:3]
    m = np.linalg.norm(a,axis=3)
    g = np.linalg.norm(q[:,:,:,3:],axis=3)
    lo,hi,dev,angular = m.min(2),m.max(2),m.std(2),g.mean(2)
    duration = (m>14.715).mean(2)*.5
    step = np.abs(np.diff(m,axis=2)).mean(2)
    blocks = np.stack([lo,hi,dev,angular,g.max(2),duration,step],axis=2)
    u = a.mean(2)
    u /= np.maximum(np.linalg.norm(u,axis=2,keepdims=True),1e-9)
    angles = [1-(u[:,i]*u[:,j]).sum(1) for i,j in [(0,1),(1,2),(2,3),(1,3),(0,3)]]
    diffs = [angular[:,2]-angular[:,1],angular[:,3]-angular[:,2],
             dev[:,2]-dev[:,1],dev[:,3]-dev[:,2],
             (hi[:,2]-lo[:,2])/(hi[:,2]+lo[:,2]+1e-6),
             (dev[:,3]-dev[:,1])/(dev[:,3]+dev[:,1]+1e-6),
             (lo[:,1]-lo[:,2])/(lo[:,1]+lo[:,2]+1e-6)]
    v = np.column_stack([physical,blocks.reshape(len(w),-1),*angles,*diffs]).astype('f4')
    # Smooth bounded training prior. No veto based on any individual cue.
    excursion = np.abs(m[:,2]-9.81).max(1)
    salience = excursion/(excursion+9.81)+angular[:,2]/(angular[:,2]+2)+angles[3]/2
    return v,salience


class Live:
    def __init__(self,bundle,shift=0.):
        self.ring = Ring('wide50')
        self.model = bundle['model']
        self.kind,self.confirm = bundle['kind'],bundle['confirm']
        self.cut = bundle['cut']-shift
        require(0<=shift<=.04 and self.cut>.35,'unsafe cutoff')
        self.last,self.active = -1.,False

    def push(self,block,firmware=False):
        w = self.ring.push(block)
        if w is None:
            return dict(ready=False,edge=False,issued=bool(firmware))
        if self.kind=='physical':
            v = extract(w[None],50)
        else:
            v = event(w[None],self.kind=='soft')[0]
        score = self.model.predict_proba(v)[0,1]
        evidence = min(self.last,score) if self.confirm else score
        self.last = score
        high = evidence>=self.cut
        edge,self.active = high and not self.active,high
        return dict(ready=True,issued=combine(firmware,high),edge=edge,evidence=evidence)


def main():
    check()
    d = Inputs()
    raw = joblib.load(PRIOR/'w_raw.joblib')
    archive = 'data/raw/FallAllD/archives/FallAllD__zip.zip'
    require(digest(archive)=='f7f739bd52e71c41db33e4f2a24c60b2d219ca897ab7aa87f9fc9064c2acbfe8','archive')
    seq,soft,prior,n = [],[],[],[]
    with ZipFile(archive) as z:
        for r in d.m.itertuples():
            blocks = native(z,r.key) if r.ds=='F' else weda_blocks(*raw[r.key])
            ring = Ring('wide50')
            w = np.stack([a for b in blocks if (a:=ring.push(b)) is not None])
            v,p = event(w)
            seq.append(v)
            soft.append(event(w,True)[0])
            prior.append(p)
            n.append(len(w))
    x,u = np.vstack(seq),np.vstack(soft)
    with np.load(OLD/'wide50.npz') as prev:
        np.testing.assert_array_equal(n,prev['n'])
        np.testing.assert_array_equal(x[:,:20],prev['x'])
    require(np.isfinite(x+u).all() and x.shape[1]==len(NAMES+EXTRA),'features')
    np.savez(OUT/'events.npz',sequence=x,soft=u,prior=np.concatenate(prior),n=n)
    (OUT/'features.txt').write_text('\n'.join(NAMES+EXTRA))
    print(x.shape)


if __name__=='__main__':
    main()

