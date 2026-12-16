# Data access, provenance and attribution

[Reproduction guide](reproduction.md) · [Evaluation methods](methods.md)

Data access is unnecessary for the six lightweight checks. For authorized research, obtain each dataset directly from its provider, retain the original terms and record the version, retrieval date and SHA-256 of each download. Use a private working copy. Do not place records or personal access information in issue reports.

## WEDA-FALL

J. Marques and P. Moreno, [Online Fall Detection Using Wrist Devices](https://www.mdpi.com/1424-8220/23/3/1146), Sensors 23(3), 1146 (2023). Obtain the main-branch archive from the [WEDA-FALL repository](https://github.com/joaojtmarques/WEDA-FALL). Extract the repository under `data/raw/` and preserve its layout.

```text
data/raw/WEDA-FALL-main/
    LICENSE
    README.md
    dataset/
        50Hz/
        fall_timestamps.csv
```

Keep all original sensor folders. The [loader](../fallband/data.py) expects the exact dataset path. The study used 969 paired recordings from 14 younger and 11 older participants. The older participants contributed only activities of daily living.

The supplied README and license identify [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/) and request citation of the paper. Preserve attribution and review the applicable database, content and privacy conditions before any separate release. This repository omits all recordings and participant-level derivatives.

## FallAllD

M. Saleh and R. Le Bouquin Jeannès, [FallAllD dataset, IEEE DataPort](https://doi.org/10.21227/bnya-mn34) (2020). See the [dataset paper](https://doi.org/10.1109/JSEN.2020.3018335). The study used the wrist subset from 13 wearers. Other sensor placements are outside the detector input.

Obtain the original files under the provider's terms. The historical [ingestion script](../phase4/ingest.py) reads these exact names from the current user's `Downloads` directory.

```text
FallAllD__zip.zip
scripts.zip
simulated falls and ADLs- list.pdf
```

In a separate research workspace run `python -B phase4/ingest.py` from the root. It copies the archives and PDF, checks digests, extracts sensor files and official scripts and writes local inventory hashes. Expected locations include the following.

```text
data/raw/FallAllD/
    archives/
    documentation/
    recordings/FallAllD/
    official_scripts/scripts/
results_v4/inventory/
```

The archived external-evaluation guide cites CC BY 4.0. The local distribution did not contain a confirming grant, and the version-specific provider terms could not be verified during publication preparation. Treat redistribution as unresolved. Confirm the rights for recordings, provider scripts, derived tables, trained models and exported parameters before releasing them. Access to a download alone does not resolve those questions.

## Public boundary

The publication contains aggregate findings in prose and tables. Raw data, file-level inventories, enrollment records, trial predictions, traces, checkpoints, historical reports, result exports, binaries and model JSON files stay local. Do not reconstruct participant identities from public summaries. Request any additional materials from the project maintainer only where authorization, privacy conditions and the providers' terms allow. Availability is not guaranteed.
