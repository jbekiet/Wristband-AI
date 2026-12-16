"""Causal receipt-block reconstruction and trailing-window features."""
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi
from fallband.data import ROOT, FEATURES, features
from fallband.model import group

FILTER = butter(10, 8, fs=50, output="sos")
EXTRA = ["vector_jerk", "gravity_turn", "periodicity", "peak_phase",
         "early_var", "late_var", "impact_seconds", "tail_energy", "pre_var",
         "post_var", "post_energy", "peak_contrast"]
NAMES = FEATURES + EXTRA
SETS = {"base": list(range(8)), "full": list(range(20)),
        "no_motion": list(range(8)) + list(range(11,20)),
        "no_sequence": list(range(11)),
        "no_differences": [i for i in range(20) if i not in (3,7,8)]}


def reconstruct(raw, blocks):
    # Receipt times can reverse. Never release later rows before preceding rows.
    edges = np.arange(1, blocks+1)*.5
    cut = np.searchsorted(np.maximum.accumulate(raw[:,0]), edges, side="right")
    starts = np.r_[0, cut[:-1]]
    counts = cut - starts
    # Uniform sample order within each completed block. Hold last for empty block.
    j = starts[:,None] + np.maximum(0, counts-1)[:,None]*np.linspace(0,1,25)
    j[counts == 0] -= 1
    return np.column_stack([np.interp(j.ravel(), np.arange(len(raw)), axis)
                            for axis in raw[:,1:].T]), int(sum(counts == 0))


def filtered(x):
    initial = sosfilt_zi(FILTER)[:,:,None] * x[0]
    return sosfilt(FILTER, x, axis=0, zi=initial)[0][::2]


def extract(w, hz):
    # w shape (windows, trailing samples, 6). No absolute positions or clocks.
    a = w[:,:,:3]
    g = np.linalg.norm(w[:,:,3:], axis=2)
    m = np.linalg.norm(a, axis=2)
    n = m.shape[1]
    q = n//4
    jerk = hz*np.sqrt((np.diff(a,axis=1)**2).sum(2).mean(1))
    u,v = a[:,:q].mean(1), a[:,-q:].mean(1)
    turn = 1-(u*v).sum(1)/np.maximum(1e-8,np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1))
    z = m - m.mean(1,keepdims=True)
    periodic = np.max([2*(z[:,:-k]*z[:,k:]).sum(1) /
                       ((z[:,:-k]**2+z[:,k:]**2).sum(1)+1e-8)
                       for k in range(round(.28*hz), min(n//2,round(.8*hz))+1,
                                      max(1,round(.08*hz)))], axis=0)
    peak = m.argmax(1)
    ix = np.arange(n)[None,:]
    before, after = ix < peak[:,None], ix > peak[:,None]

    def avg(values, mask):
        return (values*mask).sum(1)/np.maximum(mask.sum(1),1)

    def variance(mask):
        return np.maximum(0, avg(m*m,mask)-avg(m,mask)**2)

    energy = (m-9.81)**2
    extra = [jerk, turn, periodic, peak/(n-1), m[:,:q].var(1), m[:,-q:].var(1),
             (m>19.62).sum(1)/hz, energy[:,-q:].mean(1), variance(before),
             variance(after), avg(energy,after), m.max(1)-m.mean(1)]
    return np.column_stack([features(m,g), *extra]).astype("f4")


def build(rows, legacy, times):
    data = {("legacy",2): list(zip(legacy,times))}
    audit = []
    for r in rows:
        raw = [np.loadtxt(ROOT/"50Hz"/(r["key"]+"_"+s+".csv"), delimiter=",",skiprows=1)
               for s in ("accel","gyro")]
        blocks = int(2*min(r["accel_seconds"],r["gyro_seconds"]))
        (a, na),(g, ng) = [reconstruct(x,blocks) for x in raw]
        x = np.column_stack((a,g))
        for name,hz,y in [("clock50",50,x),("low25",25,filtered(x))]:
            peak = np.linalg.norm(y[:,:3],axis=1).argmax()
            # Diagnostic only. Time at which the peak's block is available.
            pt = ((2*peak)//hz+1)*.5
            audit.append(dict(key=r["key"], path=name, fall=r["fall"], start=r["start"],
                              end=r["end"], peak_available=pt, inside=r["start"]<=pt<=r["end"],
                              empty_acc=na,empty_gyro=ng))
            for sec in (1,2,3):
                b = np.arange(sec*2,blocks+1)
                end = (25*b + (hz==25))//(50//hz)
                w = y[end[:,None]+np.arange(-sec*hz,0)]
                data.setdefault((name,sec),[]).append((extract(w,hz), b*.5))
    return {k: Batch(rows,v) for k,v in data.items()},audit


class Batch:
    def __init__(self,rows,pairs):
        self.x = np.vstack([a for a,t in pairs])
        self.t = np.concatenate([t for a,t in pairs])
        self.count = np.array([len(t) for a,t in pairs])
        self.begin = np.cumsum(self.count)-self.count
        self.idx = np.repeat(np.arange(len(rows)),self.count)
        for field in ("start","end","fall","user","rep"):
            setattr(self,field,np.array([r[field] for r in rows]))
        self.groups = np.array([group(u) for u in self.user])
        self.enroll = ~self.fall & (self.rep==1)
        self.strict = (self.t>=self.start[self.idx]) & (self.t<=self.end[self.idx])
        self.late = (self.t>=self.start[self.idx]) & (self.t<=self.end[self.idx]+1)
        assert np.isfinite(self.x).all() and self.count.min()>0

    def maxima(self,scores):
        return np.maximum.reduceat(scores,self.begin)

