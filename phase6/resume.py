"""One-command Windows-compatible restart. Only start in the project root."""
from pathlib import Path
import os,subprocess,sys


def main():
    for name in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[name]='1'
    out = Path('results_v6')
    reg = out/'registry'
    def run(cmd):
        subprocess.run([sys.executable,'-B','-m',*cmd.split()],check=True)

    run('phase5e.run')
    for part in ['rf','alt']:
        run('phase6.search '+part)
    run('phase6.finalize')
    run('phase6.analysis')
    if not (out/'stress.csv').exists():
        run('phase6.stress')
    for filename,step in [('precision.csv','precision'),('arithmetic.csv','arithmetic'),('live.csv','live_check')]:
        if not (out/filename).exists():
            run('phase6.'+step)
    run('phase6.plots')
    run('phase6.deliver')
    with (out/'tests.txt').open('w') as f:
        subprocess.run([sys.executable,'-B','-m','unittest','-v','phase6.test_runner','phase5d.test_events',
                         'phase5c.test_stream','phase5a.test_analysis'],stdout=f,stderr=subprocess.STDOUT,check=True)
    print('Completed and verified. See results_v6/tests.txt.')


if __name__=='__main__':
    main()

