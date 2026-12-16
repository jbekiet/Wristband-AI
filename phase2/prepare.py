from pathlib import Path
import joblib
import pandas as pd
from fallband.data import load
from .signal import build

OUT = Path("results_v2")
CACHE = OUT/"windows.joblib"

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rows,x,t = load()
    batches,audit = build(rows,x,t)
    pd.DataFrame(audit).to_csv(OUT/"alignment.csv",index=False)
    joblib.dump((rows,batches),CACHE)
    for k,b in batches.items():
        print(k,len(b.t),sum(b.maxima(b.strict)==0))

