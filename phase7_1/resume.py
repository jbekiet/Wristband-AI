"""Resume in project root using existing environment. Verify before and after."""
from .select import *

def main():
    import subprocess
    OUT.mkdir(exist_ok=True)
    MOD.mkdir(exist_ok=True)
    prior()
    pin('lock',['PROTOCOL.md','core.py','prepare.py'])
    pin('selection_lock',['select.py'])
    if (MOD/'freeze.json').exists(): verify_new()
    for stage,done in [('prepare',None),('select','freeze.json'),('evaluate','intervals.csv'),('numeric','trace.json'),('tests',None)]:
        if done and ((MOD if stage=='select' else OUT)/done).exists(): continue
        subprocess.run([sys.executable,'-B','-m','phase7_1.'+stage],check=True)
    verify_new()
    prior()
    print('Verified Phase 7.1')
if __name__=='__main__': main()
