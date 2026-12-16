# Reproduction guide

[Overview](../README.md) · [Data setup](data.md) · [Experimental history](history.md)

## Check the public snapshot

Use CPython 3.14.7, the version used for the local checks. The manifest and link checks use only the Python standard library. Run from the root in PowerShell.

```powershell
python -B publication/check.py
```

To exercise the research code, use a fresh environment in a clean checkout. If a suitable environment already exists, use its Python executable and skip creation and installation.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r phase5b/requirements.txt
.\.venv\Scripts\python.exe -B publication/check.py --tests
```

On Linux or macOS the interpreter path is `.venv/bin/python`. The historical experiment scripts assume Windows paths in several locks and inventories. Cross-platform research replay has not been established.

The [checker](../publication/check.py) verifies SHA-256 entries and local Markdown destinations. With `--git` it also compares the manifest with tracked and unignored files. Use that option in a Git working tree before release. With `--tests` it copies only the listed Python files into a temporary directory and runs six named [Phase 7.1 tests](../phase7_1/tests.py) in an isolated interpreter.

| Synthetic check | Behavior under test |
| --- | --- |
| impossible | Reject thresholds outside the score domain |
| saturation | Detect a cutoff beyond the score ceiling |
| invalid | Reject invalid, degenerate and ineffective calibrations |
| guard | Check the weighted quantile and float32 successor |
| temporal | Check voting, peak evidence, causal prefixes and data type |
| hold | Permit one held sample and detect outages and clock errors |

Success means six passing tests. No data, weights, hardware, fitting or complete experiment runner is involved. Unrestricted discovery includes private-data tests. The full Phase 7.1 test entry point also writes local outputs.

## Dependency sets

| Research stage | Requirements | Notes |
| --- | --- | --- |
| Baseline | [requirements.txt](../requirements.txt) | NumPy 2.5.5, scikit-learn 1.10.0, matplotlib 3.11.2, joblib 1.6.0 |
| Phases 2–4 and early diagnostics | [requirements-v2.txt](../requirements-v2.txt) | Includes the baseline and adds SciPy 1.18.1, pandas 3.1.2 and threadpoolctl 3.6.0 |
| Phase 5B through 7.1 and synthetic checks | [phase5b/requirements.txt](../phase5b/requirements.txt) | Same scientific stack with threadpoolctl 3.8.0 |

Use separate environments for different pins. Install each set with `python -m pip install -r` followed by the relevant path. These are historical requirements, not an exhaustive lock of transitive dependencies. The inventory ingestion script uses Python 3.14's buffered executor mapping.

## Historical replay with authorized materials

The following is a reconstruction map, not a command to run against a frozen archive. Some stages train models, overwrite outputs or refuse existing runs. Work in a separate private copy. Obtain the [source datasets](data.md) and any required matching historical deliveries through authorized channels. Only load trusted joblib files. Stop if a prerequisite or checksum fails.

Run each module as `python -B -m package.module` in the order shown. Phase 4 inventory scripts use file paths instead because of their local imports.

| Stage | Order and prerequisites |
| --- | --- |
| Baseline | With WEDA-FALL present, run `fallband` to generate the initial results. |
| 2 | Run `phase2.prepare`, then `phase2.select`, `phase2.evaluate`, `phase2.report` and `phase2.stress`. Retain the window cache and fitted forests. |
| 3 | With Phase 2 intact, run `phase3.select`, `phase3.evaluate`, `phase3.report`, `phase3.diagnostics`, `phase3.figures` and `phase3.matched_ci`. |
| 4 inventory | Run `python -B phase4/ingest.py`, then the scripts `audit.py`, `overlap.py`, `coverage_audit.py` and `verify.py` in that same folder from the project root. |
| 4 evaluation | With matching earlier models and inventory, start with a fresh external output location. Run `external4.prepare`, `external4.freeze`, `external4.infer` and `external4.report`. The original delivery also contains manually prepared material. |
| 5A | Requires the verified Phase 4 delivery. Run `phase5a.build`, `phase5a.analyze`, `phase5a.uncertainty` and `phase5a.plots`. |
| 5B | Run `phase5b.audit_w`, `phase5b.prepare`, `phase5b.run`, `phase5b.metrics` and `phase5b.plots`. Preserve the corrected protocol lock and overlap partitions. |
| 5C | Run `phase5c.prepare`, `phase5c.run`, `phase5c.report`, `phase5c.interval_check`, `phase5c.verify` and `phase5c.plots`. |
| 5D | Run `phase5d.features`, `phase5d.run`, `phase5d.report`, `phase5d.resources`, `phase5d.verify` and `phase5d.plots`. |
| 5E and 6 | With previous deliveries and protocol hashes, `phase6.resume` includes the temporal study and the subsequent search, evaluation and checks. |
| 7 | With the verified earlier chain, run `phase7.resume` and `phase7.tests`. Retain fits, calibration outputs, selection locks and delivery inventories. |
| 7.1 | Requires verified Phase 5B–7 deliveries and the Phase 7 freeze. In a separate copy with fresh 7.1 output directories, use `phase7_1.resume` and then `phase7_1.tests`. |

### Why the historical chain cannot be rebuilt from this checkout alone

The private inventory includes enrollment and split records, model files, delivery hashes, original reports and intermediate trial caches. Some programs expect preexisting `protocol.sha256` or `delivery.sha256` files in the corresponding results directories. A new local hash does not prove a historical freeze. Do not bypass these checks. Exact replay requires the matching authorized archive. If the archive cannot be provided, the public source supports inspection and synthetic checks only for those stages. Timings, floating-point reductions and serialization may vary between environments.

The public [manifest](../PUBLICATION.sha256) covers the proposed files except itself. It excludes local datasets and historical inventories. The [line-ending policy](../.gitattributes) uses LF for new documentation and preserves historical source, requirements and protocol bytes. After deliberate changes, review the file list and regenerate the sorted SHA-256 inventory before relying on it. A checksum detects differences from a known snapshot but does not authenticate the publisher.
