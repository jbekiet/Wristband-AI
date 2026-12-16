"""Seal the inputs only after all preflight tests succeed."""
import json,sys,unittest,platform
from pathlib import Path
import sklearn,numpy,scipy,pandas
from . import test_protocol
from .prepare import verify_sources,INV
from .frozen import OUT,WEIGHTS,digest,lock_payload,require,locked

if __name__=="__main__":
    require(not (OUT/"freeze.json").exists(),"Freeze already exists")
    verify_sources()
    suite=unittest.defaultTestLoader.loadTestsFromModule(test_protocol)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    require(result.wasSuccessful() and result.testsRun==7 and not result.skipped,"Preflight tests")
    files=[*Path("external4").glob("*.py"),Path("external4/PROTOCOL.md"),
           Path("phase2/signal.py"),Path("phase3/core.py"),Path("fallband/data.py"),
           Path("fallband/model.py"),OUT/"test.npz",OUT/"enroll.npz"]
    meta=[OUT/"custodian.csv",INV/"inventory.sha256",INV/"activities.csv",
          Path("results_v3/settings.csv"),Path("results_v3/profiles.csv")]
    obj=dict(config=lock_payload(),hashes={**WEIGHTS,**{p.as_posix():digest(p) for p in files}},
             custody={p.as_posix():digest(p) for p in meta},tests=result.testsRun,
             python=platform.python_version(),versions={m.__name__:m.__version__ for m in [sklearn,numpy,scipy,pandas]})
    path=OUT/"freeze.json"
    path.write_text(json.dumps(obj,indent=2,allow_nan=False))
    (OUT/"freeze.sha256").write_text(digest(path))
    locked()
    print("Locked",digest(path))

