from .core import *
from phase7.freeze import verify

def prior():
    verify()
    integrity()
    for line in (R/'delivery.sha256').read_text().splitlines():
        h,p=line.split('  ',1)
        require(digest(p)==h,p)

def pin(name,files):
    hashes={p:digest('phase7_1/'+p) for p in files}
    f=OUT/(name+'.json')
    if f.exists(): require(hashes==json.loads(f.read_text()),'lock mismatch')
    else: store(f,hashes)

def main():
    prior()
    pin('lock',['PROTOCOL.md','core.py','prepare.py'])
    tasks=[(c,h) for c in CONDITIONS for h in [False,True] if not h or c not in ['clean','jitter']]
    with ProcessPoolExecutor(max_workers=3) as pool: list(pool.map(cache,tasks))
if __name__=='__main__': main()
