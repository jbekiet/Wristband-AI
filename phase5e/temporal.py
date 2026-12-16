"""Pure causal temporal maps. Boundaries reset history. No end padding."""
import numpy as np
from scipy.signal import lfilter

RULES = ['single','pair','two3','two4','three5','maximum','mean','ewma',
         'decay','hysteresis','immediate','peak','graded']
SHORT = ['single','two3','peak','immediate']


def starts(n):
    return n.cumsum()-n


def temporal(s,n,want=RULES):
    first = starts(n)
    age = np.arange(len(s))-np.repeat(first,n)
    h = [s]+[np.where(age>=j,np.roll(s,j),0.) for j in range(1,5)]
    a,b,c,h3,h4 = h
    pair = np.minimum(a,b)
    two = np.maximum(pair,np.minimum(c,np.maximum(a,b)))
    peak = np.maximum(np.maximum(a,b),c)
    mean = (a+b+c)/np.minimum(age+1,3)
    for rule in want:
        if rule in ['single','hysteresis']:
            v = a
        elif rule=='pair':
            v = pair
        elif rule=='two3':
            v = two
        elif rule=='two4':
            v = np.maximum(two,np.minimum(h3,peak))
        elif rule=='three5':
            v = np.partition(np.stack(h),2,axis=0)[2]
        elif rule=='maximum':
            v = peak
        elif rule=='mean':
            v = mean
        elif rule=='ewma':
            y = lfilter([.55],[1,-.45],s)
            v = y+np.repeat(s[first]-y[first],n)*(.45**age)
        elif rule=='decay':
            # Saturating leaky sum. Low scores erase evidence.
            v = np.empty(len(s))
            for j in range(n.max()):
                idx = first[n>j]+j
                v[idx] = np.clip(s[idx]-.12+(.6*v[idx-1] if j else 0),0,1)
        elif rule=='immediate':
            v = np.maximum(.85*a,two)
        elif rule=='peak':
            v = .68*peak+.32*mean
        elif rule=='graded':
            v = np.maximum.reduce([.8*a,.93*np.sqrt(peak*two),mean])
        else:
            raise KeyError(rule)
        yield rule,np.clip(v,0,1)


def release(s,n,step):
    if step==500:
        return s,n
    k = 500//step
    begin = starts(n)
    age = np.arange(len(s))-np.repeat(begin,n)
    # t=2 then bins (2,2.5], (2.5,3], ...
    return np.maximum.reduceat(s,np.flatnonzero((age==0)|((age-1)%k==0))),1+(n-1)//k


def outcome(raw,v,n,cut,rule,step=500):
    value,num = release(v,n,step)
    first = starts(num)
    threshold = np.repeat(cut,num)
    above = value>=threshold
    if rule=='hysteresis':
        decisive = above | (value<.8*threshold)
        decisive[first] = True
        above = above[np.maximum.accumulate(np.where(decisive,np.arange(len(value)),0))]
    edges = above & ~np.roll(above,1)
    edges[first] = above[first]
    peaks = np.maximum.reduceat(value,first)
    return dict(margin=peaks-cut,alarm=peaks>=cut,episodes=np.add.reduceat(edges.astype(int),first),
                crossing=np.maximum.reduceat(raw,starts(n))>=cut)

