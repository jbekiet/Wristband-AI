"""Run from project root. Reuse immutable completed stages."""
from .audit import *
from .freeze import verify
import subprocess

def main():
    R.mkdir(exist_ok=True)
    M.mkdir(exist_ok=True)
    integrity()
    if (M/'manifest.sha256').exists(): verify()
    for stage,output in [('audit','audit.csv'),('run','training.csv'),('freeze',None),('evaluate','intervals.csv'),
                         ('stress','stress.csv'),('timing','timing.csv'),('analysis','confusion.png'),('tests',None)]:
        if output and (R/output).is_file(): continue
        subprocess.run([sys.executable,'-B','-m','phase7.'+stage],check=True)
    verify()
    print('All Phase 7 stages complete')

if __name__=='__main__': main()
