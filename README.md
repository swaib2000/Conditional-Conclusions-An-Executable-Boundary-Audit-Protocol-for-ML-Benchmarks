# Benchmark Boundary Audits

**A Reproducible Protocol for Asset- and Metric-Sensitive Forecasting Claims.**
NeurIPS 2026 Evaluations & Datasets Track submission (anonymous double-blind review).

This repository contains:
- `boundary_audit/`     — the released Python package implementing the audit protocol.
- `boundary_audit/specs/` — reference YAML specs for OneForecast, WeatherBench~2, and ChaosBench.
- `scripts/`            — data fetch, evaluation, plotting, and reproduction scripts.
- `runs/`, `data/`      — released artifact JSONs and HDF5 evaluation slices.
- `figs/`               — paper figures (regenerable from `runs/`).
- `sections/`, `main.tex` — the LaTeX source of the submitted paper.
- `DATASHEET.md`, `REPRODUCIBILITY.md` — datasheet (Gebru et al.) and per-table reproducibility scorecard.
- `LICENSE`             — license for the released audit package and artifacts.
- `README_UPSTREAM_ONEFORECAST.md` — preserved upstream OneForecast README.

> **Anonymity note.** This is the anonymous-review version. Author identities, institutional affiliations, and an external repository URL will be added at camera-ready.

## Reviewer quickstart

The fastest reviewer path reproduces every numerical claim in the paper from
the released JSON evidence in **under 30 minutes on CPU**, without re-running
upstream long jobs:

```bash
# (1) Create an environment matching environment.yml.
conda env create -f environment.yml
conda activate neuripsP1   # or whatever you named it

# (2) Run the full reproduction.
PYTHON=$(which python) ./reproduce_audit.sh
```

That script:
- runs the boundary audit on each of the three reference specs,
- recomputes paired-bootstrap CIs and permutation tests on the controlled OneForecast subset,
- regenerates every `\input` table under `runs/audits/tex/`,
- prints a one-line summary of headline findings.

## Optional: pull live ERA5 + foundation-model evidence

To additionally pull the seven real ERA5 windows from WB2 ARCO and the
GraphCast / Pangu / HRES forecasts on the same windows (network required;
~10 minutes total):

```bash
./reproduce_audit.sh --with-era5
```

## Regenerating figures

Figures are produced from the released JSONs by `scripts/plot_*.py`:

```bash
python scripts/plot_claim_ladder_status.py
python scripts/plot_lead_time_bound.py
python scripts/plot_expanded_panel_forest.py
python scripts/plot_cross_slice_panel_comparison.py
python scripts/plot_scaling_sweep_with_ci.py
python scripts/plot_provenance_map.py
python scripts/render_latex_tables.py     # rebuild LaTeX-formatted tables
```

Each script reads `runs/.../*.json` and writes `figs/*.pdf`.

## What is *not* in this repository

We do not redistribute upstream benchmark assets. The relevant URLs are
documented in the corresponding YAML spec under `boundary_audit/specs/`:

- OneForecast checkpoints and global test split: see upstream OneForecast release.
- WeatherBench~2 ARCO ERA5: `gs://weatherbench2/datasets/era5/...`
- WB2 foundation-model forecasts (GraphCast, Pangu, HRES): `gs://weatherbench2/datasets/{graphcast,pangu,hres}/...`
- ChaosBench evaluation logs: see upstream ChaosBench release.

The deterministic local OneForecast regional proxy in `data/regional/test/`
is **not** an official benchmark substitute; it is a feasibility-only
artifact and is labelled as such in both the paper and the audit JSON.

## Citation

A bibtex entry will be provided at camera-ready. For the anonymous-review
version, please cite the paper title and the NeurIPS 2026 submission
identifier.

## License

See `LICENSE`. Upstream assets retain their own licenses.
