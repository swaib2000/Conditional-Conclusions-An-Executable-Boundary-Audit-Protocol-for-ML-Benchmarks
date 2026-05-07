# Paper Evidence Summary

## Scope of Available Evidence

This repository supports a **controlled evaluation paper**, not a new-method paper.

The strongest directly supported evidence now comes from:

- `runs/results.csv`
- `runs/real_validation_seed0.json`
- `runs/real_validation_seed1.json`
- `runs/real_validation_seed2.json`
- `runs/real_validation_25_seed0.json`
- `runs/real_validation_25_seed1.json`
- `runs/real_validation_25_seed2.json`
- `runs/real_validation_50_seed0.json`
- `runs/real_validation_50_seed1.json`
- `runs/real_validation_50_seed2.json`
- `runs/real_validation_75_seed0.json`
- `runs/real_validation_75_seed1.json`
- `runs/real_validation_75_seed2.json`
- `runs/real_validation_100_seed0.json`
- `runs/real_validation_100_seed1.json`
- `runs/real_validation_100_seed2.json`
- `runs/real_data_scaling_summary.json`
- `runs/additional_axis_variable_seed0.csv`
- `notes/research_log.md`

The evidence covers two regimes:

1. **Smoke-mode infrastructure validation**
2. **Real-data local scaling validation on a minimal structured subset**

## Evidence 1: Smoke-Mode Controlled Sweeps

Smoke-mode results exist for:

- data fractions: `5%, 10%, 25%, 50%, 100%`
- variants: `full`, `coarse_upsample`
- seeds: `0, 1, 2`

Observed pattern from `runs/results.csv` and `notes/research_log.md`:

- `full` consistently outperforms `coarse_upsample`
- the smoke gap is large and stable
- smoke runs validate the queue, metric, and comparison machinery

Important caveat:

- these runs are **not scientific weather evidence**
- they should be used for infrastructure validation, not for core paper claims

## Evidence 2: Real-Data Scaling Sweep

Real-data validation now exists at:

- `10%`, seeds `0,1,2`
- `25%`, seeds `0,1,2`
- `50%`, seeds `0,1,2`
- `75%`, seeds `0,1,2`
- `100%`, seeds `0,1,2`

The fraction labels are defined over the available initial conditions in the local 24-sample subset. In the executed setup this corresponds to `3, 6, 11, 16, 21` initial conditions respectively.

Aggregate metrics from `runs/real_data_scaling_summary.json`:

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

## Evidence 3: Scaling Trend

Interpretation directly supported by the files:

- `full` is better than `coarse_upsample` at all five real-data fractions
- `full` has lower variance across seeds at all five fractions
- the gap is largest in the lower-data part of the scaling sweep and shrinks toward `100%`
- the gain does **not** disappear at `100%`, but it is smaller there

Effect sizes from `runs/real_data_scaling_summary.json`:

- RMSE relative gain: `18.59%, 15.75%, 14.08%, 8.60%, 3.36%` for `10/25/50/75/100`
- extreme-event RMSE relative gain: `10.58%, 9.79%, 8.73%, 6.73%, 4.52%`

This supports a more precise core message than before:

> In this controlled local scaling setup, coarse upsampling underestimates regional gains across the whole sweep, and the underestimation is strongest at lower fractions.

## Evidence 4: Additional Validation Axis

From `runs/additional_axis_variable_seed0.csv`, using the `10%`, `seed=0` predictions:

- `u10`
  - full: `2.6648`
  - coarse: `5.5045`
  - relative gain: `51.59%`

- `msl`
  - full: `3.5891`
  - coarse: `3.7309`
  - relative gain: `3.80%`

Interpretation supported by the files:

- the direction of improvement is positive for both predicted variables
- the effect size is highly variable across variables
- this makes the result more general than a single aggregate metric, but still only weakly so because the axis uses one fraction and one seed

## Evidence 5: Runtime / Reproducibility Context

From logs and notes:

- the original DGL-dependent model stack could not run directly in the current environment
- inference was made executable via pure-PyTorch fallback models when DGL import failed
- official checkpoints were unavailable, so the real-data validation used randomly initialized fallback models
- the real-data subset was created from a small public structured weather source and reshaped to the repository format

This means:

- the paper must clearly frame the study as a **controlled local evaluation under constrained execution conditions**
- the paper must **not** imply pretrained OneForecast reproduction

## Strongest Defensible Core Message

The most defensible paper message is:

> In a controlled local data-scaling evaluation built on this repository's regional pipeline, coarse upsampling consistently underestimates the gains of explicit regional modeling in both average error and extreme-event error, with the strongest underestimation at lower fractions and lower variance for the full path across seeds.

## Major Limitations That Must Be Explicit

- no pretrained official checkpoints were available locally
- the DGL-based production model stack was not executable as-is in the environment
- the real-data validation used a minimal 24-sample structured subset rather than the full released benchmark dataset
- the fraction labels are local scaling fractions over available initial conditions, not fractions of a large benchmark corpus
- the extra validation axis is single-seed and should be treated only as a narrow robustness check
- conclusions are therefore about **controlled local evaluation**, not full-scale operational weather forecasting
