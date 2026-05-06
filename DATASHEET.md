# Datasheet for the Released Audit Artifacts

This datasheet follows the structure proposed by Gebru et al. (2018,
*Datasheets for Datasets*) and documents every artifact released alongside this
paper. The released artifacts are: (i) the `boundary_audit/` Python package,
(ii) the OneForecast / WB2 / ChaosBench reference specs, (iii) the seven real
ERA5 cross-slice HDF5 windows, (iv) the deterministic local proxy slice
constructed from the official OneForecast global benchmark file, and (v) the
JSON / CSV evidence files in `runs/audits/` and `runs/era5_real_slices/`.

We do **not** redistribute upstream benchmark assets (OneForecast checkpoints
and global test split, WB2 ARCO ERA5 zarr, ChaosBench evaluation logs). Those
are referenced by URL in the relevant spec under `boundary_audit/specs/`.

---

## Motivation

- **For what purpose was the artifact created?**
  To make benchmark *boundary* claims (asset availability, metric sensitivity,
  slice stability, execution boundary) programmatically auditable rather than
  buried in prose. The artifact was created to support the NeurIPS 2026
  Datasets & Benchmarks submission *Benchmark Boundary Audits*.
- **Who created the artifact and on behalf of which entity?**
  Anonymous (institution information will be added at camera-ready). No external funding.
- **Who funded the creation?**
  Internal departmental resources; no commercial sponsorship.

## Composition

- **What do the instances represent?**
  Six artifact types:
  1. *Python package* (`boundary_audit/`): assets / metrics / slices /
     claim-ladder / rank / bootstrap modules + three reference specs.
  2. *Boundary-audit JSONs* (`runs/audits/*_audit.json`): per-benchmark audit
     reports.
  3. *Real ERA5 slices* (`data/era5_real_slices/*.h5`): 7 local 121x240 windows
     pulled from the public WB2 ARCO mirror at u10 / msl, repo HDF5 schema.
  4. *Deterministic local proxy* (`data/regional/test/real_subset.h5`):
     a constructed regional proxy used only for pipeline validation.
  5. *Cross-slice and bootstrap evidence* (`runs/audits/*.json`,
     `runs/bootstrap_ci_summary.json`,
     `runs/era5_real_slices/era5_real_slices_summary.json`): aggregate metric
     rows and per-IC bootstrap CIs.
  6. *Expanded model panel* (`runs/expanded_model_panel/*.json`): six-model
     panel including GraphCast / Pangu / HRES on the two WB2 windows.
- **How many instances are there in total?**
  - Specs: 3 YAML files.
  - Audit JSONs: 3 (one per benchmark) + 4 derived (bootstrap, rank, expanded
    panel, extended metrics).
  - Real ERA5 slices: 7 HDF5 files of shape `(60, 69, 121, 240)` each, with
    `u10` and `msl` populated and other channels zeroed.
  - Boot/perm rows: 15 per-seed rows + 5 pooled-by-fraction blocks for
    OneForecast; 7 per-slice rows for the cross-slice family.
- **Does the artifact contain all possible instances?**
  No. The protocol is intentionally extensible to additional benchmarks; the
  three reference specs are illustrative.
- **What data does each instance consist of?**
  ERA5 slice files: float32 fields for `u10` and `msl` on the WB2 240x121
  conservative grid, time axis at 6h cadence. JSONs: machine-readable metric
  rows, claim-ladder status, and asset hashes (sha256, byte size).

## Collection Process

- **How was the data acquired?**
  Real ERA5 slices: read from the public WB2 ARCO ERA5 zarr
  `gs://weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721.zarr` via
  `gcsfs` + `xarray`. Local proxy: deterministic construction from the
  upstream OneForecast global test file `2020.h5`; no external sampling.
- **Over what time frame?**
  All ERA5 windows are within 2020 to align with the upstream OneForecast
  global benchmark split. Foundation-model forecasts are pulled from the same
  WB2 GCS bucket at the corresponding 6-hour leads.
- **Were any ethical-review processes involved?**
  No. The artifacts are derived from public weather observations and public
  numerical-weather-prediction outputs; no human-subjects data is involved.

## Preprocessing / Cleaning / Labelling

- **Was the data preprocessed?**
  ERA5 slices are subset to a 121x240 local crop centered on each city and
  written into the repository's existing 69-channel HDF5 schema. Channels not
  used by the auxiliary evaluation (u10 = slot 65, msl = slot 68) are zeroed
  to keep the files small and unambiguous. The deterministic proxy is built
  by `scripts/build_regional_proxy_from_global.py` and is documented as such
  in both the paper and the audit JSON.
- **Is the raw data also released?**
  No. Raw ERA5 is publicly available from ECMWF and from the WB2 mirror; we
  do not redistribute it. The exact commands used to pull each slice are
  reproducible from `scripts/fetch_era5_real_slices.py`.

## Uses

- **What tasks has the artifact been used for?**
  Benchmark-boundary auditing: asset availability, claim-ladder evaluation,
  metric-rank correlation, paired bootstrap confidence intervals,
  metric-sensitivity stress testing. All worked cases in the released paper
  are weather and climate forecasting benchmarks (OneForecast, WeatherBench~2,
  ChaosBench).
- **Are there tasks for which the artifact should not be used?**
  Yes. The deterministic local proxy is **not** a benchmark substitute. It is
  a feasibility / claim-boundary stress-test object only. The seven real
  ERA5 slices are evaluation slices, not training data, and should not be
  used to calibrate or fine-tune any model that would later be evaluated on
  WB2. The boundary-audit spec format and driver are domain-neutral by
  construction, but the protocol's portability to non-forecasting
  benchmarks (LLM evaluation, vision, RL) is not validated empirically in
  this release; users applying it to those domains should treat the audit
  output as exploratory until cross-domain validation is added.

## Distribution

- **How will the artifact be distributed?**
  Source repository alongside the camera-ready PDF. The boundary-audit
  package is released under the same license as the rest of the repository.
- **Will the artifact be available under a copyright or license?**
  See the repository `LICENSE` file. The upstream assets retain their
  original licenses (OneForecast, WB2, ChaosBench).

## Maintenance

- **Who will maintain the artifact?**
  The corresponding author. Issues / pull requests via the repository.
- **How can users contact the maintainer?**
  Email address listed on the title page of the paper.
- **Will the artifact be updated?**
  Patch-level updates may be issued to fix bugs in the audit driver; the
  released spec files are versioned (`schema_version: boundary_audit/v1`) so
  reviewers can pin to a specific version.

## Spec Schema and Failure-Mode Tests

The boundary-audit spec format is now formally typed: `boundary_audit/spec.py`
defines pydantic v2 models (`BenchmarkSpec`, `Asset`, `Claim`,
`SliceEvidenceRow`, with closed enums for availability / metric family /
slice provenance). The corresponding JSON Schema (Draft 2020-12) is released
as `boundary_audit/spec.schema.json` for use by external spec authors.

A `python -m boundary_audit validate <spec.yaml>` CLI returns exit code 0/1
with field-level errors; this is wired into `./reproduce_audit.sh` as a
precondition before any audit driver runs.

`tests/test_spec_robustness.py` contains eight tests covering four runtime
failure modes the audit driver catches: asset SHA-256 integrity mismatch,
missing required evidence, empty / unparseable evidence files (JSON, CSV),
and mixed missing-plus-valid claims. All tests pass under pytest and the
file's standalone runner.

## Croissant Metadata

A Croissant ML metadata descriptor (Croissant 1.0 JSON-LD) for the released
artifacts is provided in `croissant.json` at the repository root. It records,
per file: `name`, `description`, `contentUrl`, `encodingFormat`, `sha256`, and
`contentSize`, plus `recordSet` schemas for the ERA5 cross-slice tensor, the
audit-claim row schema, and the controlled-sweep bootstrap row schema. Upstream
assets (WB2 ARCO ERA5 zarr, OneForecast release) are referenced by URL in the
same descriptor but not redistributed.
