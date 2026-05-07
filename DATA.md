# DATA.md — large artifacts not bundled in the public repo

The public repo ships **source code, paper sources, audit specs, and small
JSON/CSV/TeX evidence files**. Heavy binaries (HDF5 forecasts, model
checkpoints, ARCO climatology mirrors, per-IC prediction tensors) are
**deliberately excluded** because (a) they regenerate deterministically
from public data sources via `./reproduce_audit.sh` and (b) they exceed
GitHub's per-file size budget.

This file lists every category of excluded artifact and where it comes
from, so a reviewer or replicator can rebuild the full evaluation tree
from a clean clone.

---

## What is excluded (and why it is safe to exclude)

| Path glob                           | Type                                    | How to regenerate                                                                                                  |
|-------------------------------------|-----------------------------------------|--------------------------------------------------------------------------------------------------------------------|
| `data/global/test/*.h5`             | OneForecast 2020 global test split      | Download from the upstream OneForecast release; or run `python -m boundary_audit.fetch_official_global`            |
| `data/global/train/*.h5`            | OneForecast global training split       | Upstream release; not needed for audit, only for re-training                                                       |
| `data/regional/test/*.h5`           | OneForecast regional test split (gap!)  | **Not publicly released by the upstream authors** — this is the asset-boundary headline finding (`asset-incomplete`)|
| `data/regional/train/*.h5`          | OneForecast regional training split     | Same — upstream-private                                                                                            |
| `runs/**/*.h5`                      | Per-run prediction tensors              | `./reproduce_audit.sh` (CPU, < 30 min) regenerates everything cited in the paper                                   |
| `runs/**/*.tar`                     | Model checkpoints                       | `runs/official_global_assets/best_ckpt.tar` is the released global checkpoint; download from upstream OneForecast  |
| `exp/**/*.h5`, `exp/**/*.tar`       | Earlier experiment trees (pre-paper)    | Not required for paper reproduction; included for completeness in the local working tree only                      |
| `data/wb2_aux/*.zarr`, `*.zarr/`    | WeatherBench-2 cached subsets           | Pulled live from `gs://weatherbench2/...` by `scripts/fetch_*.py`; no local cache needed                           |
| `data/era5_real_slices/*.h5`        | Real ERA5 121x240 city windows          | `python scripts/fetch_real_era5_slices.py` (pulls from the public ARCO mirror)                                     |
| `data/chaosbench_official_logs/`    | ChaosBench S2S evaluation logs          | `python scripts/fetch_chaosbench_logs.py` (pulls from the public ChaosBench S3 bucket)                             |

## What IS included in the public repo

* `boundary_audit/` — Python package (spec schema, audit driver, claim ladder, bootstrap)
* `boundary_audit/specs/` — five reference YAML specs (OneForecast, WB2, ChaosBench, HELM-Lite, Robustbench ImageNet-C)
* `scripts/` — every figure/table/fetch script cited in the paper
* `sections/`, `main.tex`, `main.pdf`, `references.bib`, `neurips_2026.sty`
* `figs/` — final PDF/PNG figures used in the paper
* `runs/audits/*.json` — claim-status JSONs (per benchmark) — small, reviewer-facing
* `runs/qualitative_fields/qualitative_fields_2020_07_10d.npz` — single small NPZ powering the qualitative panels
* `runs/*.json`, `runs/*.csv` — bootstrap-CI summaries and intermediate evidence
* `tests/` — pytest suite for the spec schema + audit-driver failure modes
* `croissant.json`, `DATASHEET.md`, `REPRODUCIBILITY.md`
* `reproduce_audit.sh` — one-command CPU reproduction script (< 30 min)
* `data/global/mean.npy`, `data/global/std.npy` — per-channel normalization stats (680 bytes each)

## End-to-end reproduction from a clean clone

```bash
git clone <ANONYMIZED_REPO_URL>.git conditional-conclusions
cd conditional-conclusions

# Recreate the conda env (CPU sufficient for audit + bootstrap)
conda env create -f environment.yml
conda activate boundary-audit

# Re-fetch any large artifacts you need (most reviewers will not need these)
python scripts/fetch_real_era5_slices.py        # ARCO -> data/era5_real_slices/
python scripts/fetch_chaosbench_logs.py         # public S3 -> data/chaosbench_official_logs/
python scripts/fetch_robustbench_imagenetc.py   # writes runs/robustbench_imagenetc/
python scripts/fetch_helm_lite.py               # writes runs/helm_lite/

# Reproduce every numerical claim cited in the paper
bash reproduce_audit.sh
```

The `boundary_audit` driver also runs **without** the heavy artifacts
above: every spec in `boundary_audit/specs/` is parseable, every
claim-status JSON in `runs/audits/` is regenerable from the on-disk
evidence pointed to in the spec, and every figure script in `scripts/`
loads only the small JSON/CSV/NPZ files that ARE in the repo.
