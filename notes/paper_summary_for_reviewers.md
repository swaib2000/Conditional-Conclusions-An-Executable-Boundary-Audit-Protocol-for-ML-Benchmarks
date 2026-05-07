# Paper Summary For Reviewers

## What This Paper Is

- A benchmark-boundary audit paper.
- A controlled evaluation paper and worked forecasting case study.
- Not a new architecture paper.
- Not a state-of-the-art claim.

## Method / Benchmark Contribution

The paper contributes a reusable benchmark boundary audit protocol:

- audit public versus missing benchmark assets;
- separate official, fallback, checkpoint-wired, and derived proxy execution paths;
- compare aggregate and tail/physics-oriented metric families;
- stress-test slice dependence across seeds, fractions, seasons, and source-location shifts;
- report runtime and feasibility constraints;
- state supported, infrastructure-only, and unsupported claims.

OneForecast is the worked case study, not the whole contribution.

## Main Question

- In a controlled local data-scaling setup in this repository, and under the available official/proxy execution paths, when does coarse upsampling understate or overstate the benefit of explicit regional modeling?

## Main Evidence

Real-data evidence exists at:

- `10%`, `25%`, `50%`, `75%`, and `100%` local scaling fractions
- seeds `0/1/2` at every fraction

The fraction labels are defined over the available initial conditions in the 24-sample real subset.

Mean $\pm$ std across seeds:

- `10%`
  - full: `rmse = 3.6544 +/- 0.3723`
  - coarse: `rmse = 4.4886 +/- 0.5443`
  - full: `extreme_rmse = 8.0736 +/- 0.5628`
  - coarse: `extreme_rmse = 9.0292 +/- 0.7771`

- `25%`
  - full: `rmse = 3.9008 +/- 0.3702`
  - coarse: `rmse = 4.6302 +/- 0.4807`
  - full: `extreme_rmse = 8.6756 +/- 0.5680`
  - coarse: `extreme_rmse = 9.6175 +/- 0.7246`

- `50%`
  - full: `rmse = 3.7195 +/- 0.3413`
  - coarse: `rmse = 4.3293 +/- 0.4190`
  - full: `extreme_rmse = 8.4876 +/- 0.5337`
  - coarse: `extreme_rmse = 9.2993 +/- 0.6804`

- `75%`
  - full: `rmse = 3.5890 +/- 0.2205`
  - coarse: `rmse = 3.9268 +/- 0.2775`
  - full: `extreme_rmse = 8.3911 +/- 0.4979`
  - coarse: `extreme_rmse = 8.9966 +/- 0.6265`

- `100%`
  - full: `rmse = 3.6824 +/- 0.1140`
  - coarse: `rmse = 3.8105 +/- 0.1280`
  - full: `extreme_rmse = 8.4437 +/- 0.3701`
  - coarse: `extreme_rmse = 8.8431 +/- 0.5035`

## Core Claim

- Under the current controlled local scaling evaluation, coarse upsampling consistently underestimates the gains of explicit regional modeling in both accuracy and stability.
- The underestimation is strongest in the lower-data part of the scaling sweep and remains positive at `100%`.
- This does not generalize to every slice or proxy. The cross-slice result flips aggregate RMSE, and the completed checkpoint-wired official-DGL regional proxy long run favors coarse upsampling on both aggregate and extreme-event RMSE.

## Official-DGL Regional Proxy Long Run

- Environment: DGL `2.2.0+cu121` on `NVIDIA RTX A6000`.
- Full regional modeling: `1420` initial conditions, RMSE `131.251943`, extreme-event RMSE `389.116185`.
- Coarse upsampling: `1420` initial conditions, RMSE `127.343073`, extreme-event RMSE `381.627084`.
- Interpretation: this is not an official benchmark substitute because the regional HDF5 target is a deterministic local proxy, but it is strong evidence that the official regional path is executable and that broad regional-superiority claims are unsafe.

## Expanded Cross-Slice Evidence

- Added `7` deterministic cross-slices at `25%`, seed `0`.
- Same-location New York City seasonal slices:
  - full improves extreme-event RMSE in `4/4` seasons.
  - full improves aggregate RMSE in `3/4` seasons.
- Out-of-location proxy slices:
  - Miami summer, Denver winter, and Seattle autumn favor coarse upsampling on both metrics.
- Interpretation: the clean pattern is a boundary condition, not universal superiority. Full regional modeling is more robust on same-location seasonal tail metrics, while source-location shift can reverse both metrics.

## Additional Validation Axis

- Per-variable RMSE at `10%`, `seed=0`:
  - `u10`: full `2.6648`, coarse `5.5045`
  - `msl`: full `3.5891`, coarse `3.7309`

This is a narrow robustness check, not a second full experiment grid.

## What We Explicitly Do Not Claim

- We do not claim state of the art.
- We do not claim broad generalization to the full benchmark.
- We do not claim the regional proxy is an official benchmark substitute.
- We do not claim transfer from the controlled local slice to the official-DGL regional proxy preserves the same ordering.

## Main Limitations

- Exact official regional reproduction remains blocked by missing upstream regional HDF5 files.
- The official-DGL regional proxy long run is negative for full regional modeling on both metrics.
- The real-data subset is very small and structured.
- The fractions are local scaling fractions over available initial conditions, not a broad corpus-level scaling study.
- The additional variable-wise axis uses one fraction and one seed only.
