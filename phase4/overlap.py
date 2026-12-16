"""Audit exact, contiguous six-axis reuse within the wrist data, without model code."""
import csv
from collections import defaultdict
from io import BytesIO
from zipfile import ZipFile
import numpy as np
from audit import save
from ingest import ROOT,OUT,MAIN

STEP=12
WIDTH=12


def find_shared(signals):
    # Every common interval of >=24 rows contains one complete aligned
    # 12-row block of its first file. Search all offsets of every later file.
    anchors = defaultdict(list)
    shared = []
    for key,x in signals.items():
        ends = {}
        for i in range(0,len(x)-(STEP-1)*WIDTH,WIDTH):
            hits = anchors.get(x[i:i+WIDTH])
            if not hits:
                continue
            for prev,j in hits:
                pair = (prev,i-j)
                if i<ends.get(pair,0):
                    continue
                y = signals[prev]
                if x[i:i+STEP*WIDTH]!=y[j:j+STEP*WIDTH]:
                    continue
                left,right = 0,STEP*WIDTH
                while left<min(i,j) and x[i-left-WIDTH:i-left]==y[j-left-WIDTH:j-left]:
                    left+=WIDTH
                while right<min(len(x)-i,len(y)-j) and x[i+right:i+right+WIDTH]==y[j+right:j+right+WIDTH]:
                    right+=WIDTH
                ends[pair]=i+right
                n=(left+right)//WIDTH
                if n>=24:
                    shared.append(dict(first=prev,second=key,start_first=(j-left)//WIDTH,
                                      start_second=(i-left)//WIDTH,rows=n))
        for j in range(0,len(x)-(STEP-1)*WIDTH,STEP*WIDTH):
            anchors[x[j:j+WIDTH]].append((key,j))
    return shared


if __name__=="__main__":
    signals={}
    with (OUT/"recordings.csv").open() as file, ZipFile(ROOT/"archives"/MAIN) as z:
        for r in csv.DictReader(file):
            if r["device"]!="D2" or r["A_rows"]!="4760" or r["G_rows"]!="4760":
                continue
            key = r["key"]
            axes = [np.loadtxt(BytesIO(z.read(f"FallAllD/{key}_{k}.dat")),delimiter=",",dtype="<i2")
                    for k in ("A","G")]
            signals[key]=np.column_stack(axes).tobytes()
    overlap = find_shared(signals)
    # Also check all shorter suffix-prefix matches, even single frames.
    prefix = defaultdict(list)
    for key,x in signals.items():
        prefix[x[:WIDTH]].append(key)
    for key,x in signals.items():
        for n in range(1,24):
            for other in prefix.get(x[-n*WIDTH:][:WIDTH],[]):
                if other!=key and x[-n*WIDTH:]==signals[other][:n*WIDTH]:
                    overlap.append(dict(first=key,second=other,start_first=len(x)//WIDTH-n,
                                        start_second=0,rows=n))
    save("shared_segments",overlap,["first","second","start_first","start_second","rows"])
    print("Wrist pairs scanned",len(signals),"shared segments",len(overlap))

