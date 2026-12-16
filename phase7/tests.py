from .audit import *
import unittest, tempfile,shutil
from unittest.mock import patch
from phase5b import prepare as old

if __name__=='__main__':
    # The old 5B metadata test writes its split file. Confine that write to scratch.
    modules='phase5a.test_analysis phase5b.test_phase5b phase5c.test_stream phase5d.test_events phase6.test_runner phase7.test_study'.split()
    suite=unittest.defaultTestLoader.loadTestsFromNames(modules)
    with tempfile.TemporaryDirectory() as temp:
        shutil.copyfile(PRIOR/'weda.csv',Path(temp)/'weda.csv')
        shutil.copyfile(PRIOR/'protocol.sha256',Path(temp)/'protocol.sha256')
        with patch.object(old,'OUT',Path(temp)):
            with (R/'tests.txt').open('w') as f:
                result=unittest.TextTestRunner(stream=f,verbosity=2).run(suite)
    print(result)
    integrity()
    if not result.wasSuccessful(): sys.exit(1)
